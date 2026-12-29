"""Reference fused Triton forward/backward kernel for SCILU with PyTorch fallback.

When running on Linux/CUDA with Triton installed, ``scilu_fused`` executes a
single-pass fused Triton kernel with zero intermediate tensor materialization.
When Triton or CUDA is unavailable (e.g. CPU dev machines or Windows without
Triton), it seamlessly falls back to SCILU's closed-form PyTorch autograd kernel.
"""

from __future__ import annotations

import torch

from scilu.activations import scilu_analytic_forward

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = torch.cuda.is_available()
except ImportError:
    triton = None
    tl = None
    TRITON_AVAILABLE = False


if triton is not None:

    @triton.jit
    def _scilu_fwd_kernel(
        x_ptr,
        out_ptr,
        n_elements,
        ap,
        an,
        tau,
        delta,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        pos_mask = x > 0.0
        xp = tl.maximum(x, 0.0)
        pos_val = (ap * tau * xp * xp) / (tau + xp) + an * xp

        xn = tl.minimum(x, 0.0)
        u = tl.maximum(1.0 + x / delta, 0.0)
        neg_val = an * xn * u * u

        y = tl.where(pos_mask, pos_val, neg_val)
        tl.store(out_ptr + offs, y, mask=mask)

    @triton.jit
    def _scilu_bwd_kernel(
        x_ptr,
        dout_ptr,
        dx_ptr,
        dap_ptr,
        dan_ptr,
        dtau_ptr,
        ddelta_ptr,
        n_elements,
        ap,
        an,
        tau,
        delta,
        COMPUTE_PARAM_GRADS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dout = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        pos_mask = x > 0.0
        neg_mask = (x <= 0.0) & (x > -delta)

        xp = tl.maximum(x, 0.0)
        denom = tau + xp
        inv_denom = 1.0 / denom
        ratio = tau * inv_denom
        df_dx_pos = ap * tau * (1.0 - ratio * ratio) + an

        xn = tl.minimum(x, 0.0)
        r = xn / delta
        u = tl.maximum(1.0 + r, 0.0)
        df_dx_neg = an * u * (1.0 + 3.0 * r)

        df_dx = tl.where(pos_mask, df_dx_pos, tl.where(neg_mask, df_dx_neg, 0.0))
        tl.store(dx_ptr + offs, dout * df_dx, mask=mask)

        if COMPUTE_PARAM_GRADS:
            df_dap = tl.where(pos_mask, (tau * xp * xp) * inv_denom, 0.0)
            df_dan = tl.where(pos_mask, xp, tl.where(neg_mask, xn * u * u, 0.0))
            df_dtau = tl.where(pos_mask, ap * xp * xp * xp * inv_denom * inv_denom, 0.0)
            df_ddelta = tl.where(neg_mask, -2.0 * an * xn * xn * u / (delta * delta), 0.0)
            tl.atomic_add(dap_ptr, tl.sum(dout * df_dap, axis=0))
            tl.atomic_add(dan_ptr, tl.sum(dout * df_dan, axis=0))
            tl.atomic_add(dtau_ptr, tl.sum(dout * df_dtau, axis=0))
            tl.atomic_add(ddelta_ptr, tl.sum(dout * df_ddelta, axis=0))

    class _SCILUTritonFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, ap, an, tau, delta):
            x_contig = x.contiguous()
            out = torch.empty_like(x_contig)
            n = x_contig.numel()
            BLOCK_SIZE = 1024
            grid = (triton.cdiv(n, BLOCK_SIZE),)
            _scilu_fwd_kernel[grid](
                x_contig,
                out,
                n,
                float(ap.item()),
                float(an.item()),
                float(tau.item()),
                float(delta.item()),
                BLOCK_SIZE=BLOCK_SIZE,
            )
            ctx.save_for_backward(x_contig, ap, an, tau, delta)
            return out

        @staticmethod
        def backward(ctx, grad_output):
            x_contig, ap, an, tau, delta = ctx.saved_tensors
            dout = grad_output.contiguous()
            dx = torch.empty_like(x_contig)
            compute_pg = any(ctx.needs_input_grad[1:])
            dap = torch.zeros((), dtype=torch.float32, device=x_contig.device)
            dan = torch.zeros((), dtype=torch.float32, device=x_contig.device)
            dtau = torch.zeros((), dtype=torch.float32, device=x_contig.device)
            ddelta = torch.zeros((), dtype=torch.float32, device=x_contig.device)
            n = x_contig.numel()
            BLOCK_SIZE = 1024
            grid = (triton.cdiv(n, BLOCK_SIZE),)
            _scilu_bwd_kernel[grid](
                x_contig,
                dout,
                dx,
                dap,
                dan,
                dtau,
                ddelta,
                n,
                float(ap.item()),
                float(an.item()),
                float(tau.item()),
                float(delta.item()),
                COMPUTE_PARAM_GRADS=compute_pg,
                BLOCK_SIZE=BLOCK_SIZE,
            )
            return (
                dx,
                dap.to(ap.dtype) if ctx.needs_input_grad[1] else None,
                dan.to(an.dtype) if ctx.needs_input_grad[2] else None,
                dtau.to(tau.dtype) if ctx.needs_input_grad[3] else None,
                ddelta.to(delta.dtype) if ctx.needs_input_grad[4] else None,
            )


def scilu_fused(
    x: torch.Tensor,
    alpha_p: torch.Tensor,
    alpha_n: torch.Tensor,
    tau: torch.Tensor,
    delta: torch.Tensor,
    prefer_triton: bool = True,
) -> torch.Tensor:
    """Run fused Triton SCILU kernel if available on CUDA, else analytic PyTorch fallback."""
    if prefer_triton and TRITON_AVAILABLE and x.is_cuda:
        return _SCILUTritonFn.apply(x, alpha_p, alpha_n, tau, delta)
    return scilu_analytic_forward(x, alpha_p, alpha_n, tau, delta)
