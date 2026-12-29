"""PyTorch activation modules for SCILU and 2024-2026 research baselines.

Note on parameterization:
    All positive SCILU scalars (alpha_p, alpha_n, tau, delta) are stored in
    inverse-softplus space so that `F.softplus(raw_param)` equals the exact
    requested initial value (avoiding the ~0.974 / ~0.826 shift that happens
    if raw scalars are initialized directly without inverse-softplus).
"""

from __future__ import annotations

import math
from typing import Iterable, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _inv_softplus(value: float) -> float:
    """Numerically stable inverse of softplus(y) = log(1 + exp(y)) for value > 0."""
    if value <= 0.0:
        raise ValueError(f"Expected strictly positive value for softplus init, got {value}")
    if value > 20.0:
        return float(value)
    return float(math.log(math.expm1(value)))


def scilu_functional(
    x: torch.Tensor,
    alpha_p: float | torch.Tensor = 0.5,
    alpha_n: float | torch.Tensor = 0.25,
    tau: float | torch.Tensor = 4.0,
    delta: float | torch.Tensor = 1.5,
) -> torch.Tensor:
    """Functional SCILU (zero transcendentals, globally C^1 smooth).

    SCILU(x) =
        (alpha_p * tau * x^2) / (tau + x) + alpha_n * x,   x > 0
        alpha_n * x * (1 + x / delta)^2,                   -delta < x <= 0
        0,                                                 x <= -delta
    """
    xp = F.relu(x)
    pos = (alpha_p * tau * (xp * xp)) / (tau + xp) + alpha_n * xp

    u = (1.0 + x / delta).clamp_min(0.0)
    neg = alpha_n * x.clamp_max(0.0) * (u * u)

    return torch.where(x > 0.0, pos, neg)


class _SCILUAnalyticFn(torch.autograd.Function):
    """Custom autograd function using SCILU's exact closed-form derivatives."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        ap: torch.Tensor,
        an: torch.Tensor,
        tau: torch.Tensor,
        delta: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(x, ap, an, tau, delta)
        xp = F.relu(x)
        pos = (ap * tau * xp * xp) / (tau + xp) + an * xp
        u = (1.0 + x / delta).clamp_min(0.0)
        neg = an * x.clamp_max(0.0) * u * u
        return torch.where(x > 0.0, pos, neg)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, ap, an, tau, delta = ctx.saved_tensors
        pos_mask = x > 0.0
        neg_mask = (x <= 0.0) & (x > -delta)

        xp = x.clamp_min(0.0)
        denom = tau + xp
        inv_denom = 1.0 / denom
        ratio = tau * inv_denom
        ratio2 = ratio * ratio

        # Negative region auxiliary variable u = 1 + x / delta in (0, 1]
        xn = x.clamp_max(0.0)
        r = xn / delta
        u = (1.0 + r).clamp_min(0.0)

        # df/dx
        df_dx_pos = ap * tau * (1.0 - ratio2) + an
        df_dx_neg = an * u * (1.0 + 3.0 * r)
        df_dx = torch.where(pos_mask, df_dx_pos, torch.where(neg_mask, df_dx_neg, torch.zeros_like(x)))
        grad_x = grad_output * df_dx

        grad_ap = None
        grad_an = None
        grad_tau = None
        grad_delta = None

        if ctx.needs_input_grad[1]:
            df_dap = torch.where(pos_mask, (tau * xp * xp) * inv_denom, torch.zeros_like(x))
            grad_ap = (grad_output * df_dap).sum().reshape(ap.shape)

        if ctx.needs_input_grad[2]:
            df_dan_pos = xp
            df_dan_neg = xn * u * u
            df_dan = torch.where(pos_mask, df_dan_pos, torch.where(neg_mask, df_dan_neg, torch.zeros_like(x)))
            grad_an = (grad_output * df_dan).sum().reshape(an.shape)

        if ctx.needs_input_grad[3]:
            # d/d(tau) [ap * tau * x^2 / (tau + x)] = ap * x^3 / (tau + x)^2
            df_dtau = torch.where(pos_mask, ap * xp * xp * xp * inv_denom * inv_denom, torch.zeros_like(x))
            grad_tau = (grad_output * df_dtau).sum().reshape(tau.shape)

        if ctx.needs_input_grad[4]:
            # d/d(delta) [an * x * (1 + x/delta)^2] = -2 * an * x^2 * (1 + x/delta) / delta^2
            df_ddelta = torch.where(
                neg_mask,
                -2.0 * an * xn * xn * u / (delta * delta),
                torch.zeros_like(x),
            )
            grad_delta = (grad_output * df_ddelta).sum().reshape(delta.shape)

        return grad_x, grad_ap, grad_an, grad_tau, grad_delta


def scilu_analytic_forward(
    x: torch.Tensor,
    alpha_p: torch.Tensor,
    alpha_n: torch.Tensor,
    tau: torch.Tensor,
    delta: torch.Tensor,
) -> torch.Tensor:
    """Apply SCILU using its custom closed-form autograd function."""
    return _SCILUAnalyticFn.apply(x, alpha_p, alpha_n, tau, delta)


class SCILU(nn.Module):
    """Sparse Capped Integral Linear Unit (zero transcendentals, globally C^1).

    Disable weight decay on SCILU parameters via ``get_param_groups_no_wd``.

    Args:
        alpha_p: Initial positive quadratic curvature scalar (> 0).
        alpha_n: Initial slope at origin / negative lobe scale (> 0).
        tau: Initial quadratic-to-linear transition scale (> 0).
        delta: Initial negative sparsity cutoff (> 0); exact zeros for x <= -delta.
        learn_delta: Whether delta is trainable.
        learn_params: Whether alpha_p, alpha_n, tau are trainable.
        use_analytic_grad: Use custom closed-form backward pass.
    """

    def __init__(
        self,
        alpha_p: float = 0.5,
        alpha_n: float = 0.25,
        tau: float = 4.0,
        delta: float = 1.5,
        learn_delta: bool = False,
        learn_params: bool = True,
        use_analytic_grad: bool = True,
        use_cuda_kernel: bool = True,
    ):
        super().__init__()
        self.use_analytic_grad = use_analytic_grad
        self.use_cuda_kernel = use_cuda_kernel
        self.learn_delta = learn_delta
        self.learn_params = learn_params

        raw_ap = torch.tensor(_inv_softplus(alpha_p), dtype=torch.float32)
        raw_an = torch.tensor(_inv_softplus(alpha_n), dtype=torch.float32)
        raw_t = torch.tensor(_inv_softplus(tau), dtype=torch.float32)
        raw_d = torch.tensor(_inv_softplus(delta), dtype=torch.float32)

        if learn_params:
            self.raw_alpha_p = nn.Parameter(raw_ap)
            self.raw_alpha_n = nn.Parameter(raw_an)
            self.raw_tau = nn.Parameter(raw_t)
        else:
            self.register_buffer("raw_alpha_p", raw_ap)
            self.register_buffer("raw_alpha_n", raw_an)
            self.register_buffer("raw_tau", raw_t)

        if learn_delta:
            self.raw_delta = nn.Parameter(raw_d)
        else:
            self.register_buffer("raw_delta", raw_d)

    @property
    def alpha_p(self) -> torch.Tensor:
        return F.softplus(self.raw_alpha_p)

    @property
    def alpha_n(self) -> torch.Tensor:
        return F.softplus(self.raw_alpha_n)

    @property
    def tau(self) -> torch.Tensor:
        return F.softplus(self.raw_tau)

    @property
    def delta(self) -> torch.Tensor:
        return F.softplus(self.raw_delta)

    @property
    def lipschitz_constant(self) -> float:
        """Exact global Lipschitz constant L = alpha_p * tau + alpha_n."""
        return float((self.alpha_p * self.tau + self.alpha_n).detach().cpu().item())

    def parameter_snapshot(self) -> dict[str, float]:
        return {
            "alpha_p": float(self.alpha_p.detach().cpu().item()),
            "alpha_n": float(self.alpha_n.detach().cpu().item()),
            "tau": float(self.tau.detach().cpu().item()),
            "delta": float(self.delta.detach().cpu().item()),
            "lipschitz": self.lipschitz_constant,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ap = F.softplus(self.raw_alpha_p).to(dtype=x.dtype, device=x.device)
        an = F.softplus(self.raw_alpha_n).to(dtype=x.dtype, device=x.device)
        tau = F.softplus(self.raw_tau).to(dtype=x.dtype, device=x.device)
        delta = F.softplus(self.raw_delta).to(dtype=x.dtype, device=x.device)

        if self.use_cuda_kernel and x.is_cuda and x.dtype == torch.float32:
            from scilu.cuda_kernel import CUDA_KERNEL_AVAILABLE, scilu_cuda_forward

            if CUDA_KERNEL_AVAILABLE:
                return scilu_cuda_forward(x, ap, an, tau, delta)

        if self.use_analytic_grad:
            return scilu_analytic_forward(x, ap, an, tau, delta)
        return scilu_functional(x, ap, an, tau, delta)

    def extra_repr(self) -> str:
        s = self.parameter_snapshot()
        return (
            f"alpha_p={s['alpha_p']:.3f}, alpha_n={s['alpha_n']:.3f}, "
            f"tau={s['tau']:.3f}, delta={s['delta']:.3f}, "
            f"learn_delta={self.learn_delta}, analytic={self.use_analytic_grad}"
        )


class ReLUSquared(nn.Module):
    """ReLU^2(x) = max(0, x)^2 (arXiv:2402.03804; Nemotron-H / Nano 2)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = F.relu(x)
        return r * r


class TeLU(nn.Module):
    """TeLU(x) = x * tanh(exp(x)) (arXiv:2412.20269v2), overflow-safe."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # For x > 20, tanh(exp(x)) == 1.0 in float32/float64; clamping prevents inf/NaN backward.
        x_safe = x.clamp_max(20.0)
        return torch.where(x > 20.0, x, x * torch.tanh(torch.exp(x_safe)))


class XIELU(nn.Module):
    """xIELU (arXiv:2411.13010v3):
    xIELU(x) = alpha_p * x^2 + beta * x,                         x > 0
               alpha_n * (exp(x) - 1) - alpha_n * x + beta * x,  x <= 0
    """

    def __init__(self, alpha_p: float = 0.8, alpha_n: float = 0.8, beta: float = 0.5, eps: float = -1e-6):
        super().__init__()
        self.beta = float(beta)
        self.eps = float(eps)
        self.raw_alpha_p = nn.Parameter(torch.tensor(_inv_softplus(alpha_p), dtype=torch.float32))
        self.raw_alpha_n = nn.Parameter(torch.tensor(_inv_softplus(alpha_n), dtype=torch.float32))

    @property
    def alpha_p(self) -> torch.Tensor:
        return F.softplus(self.raw_alpha_p)

    @property
    def alpha_n(self) -> torch.Tensor:
        return F.softplus(self.raw_alpha_n)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ap = F.softplus(self.raw_alpha_p).to(dtype=x.dtype, device=x.device)
        an = F.softplus(self.raw_alpha_n).to(dtype=x.dtype, device=x.device)
        pos = ap * x * x + self.beta * x
        neg = an * (torch.expm1(x.clamp_max(0.0))) - an * x + self.beta * x
        return torch.where(x > 0.0, pos, neg)


class S4(nn.Module):
    """S4 activation (arXiv:2507.22090):
    S4(x) = alpha(x) * softsign(x) + (1 - alpha(x)) * sigmoid(x), alpha(x) = sigmoid(k * x)
    """

    def __init__(self, k: float = 5.0):
        super().__init__()
        self.k = float(k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = torch.sigmoid(self.k * x)
        softsign = x / (1.0 + x.abs())
        return alpha * softsign + (1.0 - alpha) * torch.sigmoid(x)


ACTIVATION_REGISTRY = {
    "scilu": lambda **kw: SCILU(**kw),
    "scilu_fixed": lambda **kw: SCILU(learn_params=False, learn_delta=False, **kw),
    "scilu_sparse": lambda **kw: SCILU(delta=0.5, learn_delta=True, **kw),
    "gelu": lambda **kw: nn.GELU(),
    "silu": lambda **kw: nn.SiLU(),
    "relu2": lambda **kw: ReLUSquared(),
    "telu": lambda **kw: TeLU(),
    "xielu": lambda **kw: XIELU(**kw),
    "s4": lambda **kw: S4(**kw),
}

GLU_ACTIVATIONS = {"swiglu", "geglu", "singlu"}


def build_activation(name: str, **kwargs) -> nn.Module:
    key = name.lower()
    if key not in ACTIVATION_REGISTRY:
        raise ValueError(f"Unknown activation '{name}'. Valid: {sorted(ACTIVATION_REGISTRY.keys())}")
    return ACTIVATION_REGISTRY[key](**kwargs)


def get_param_groups_no_wd(
    model: nn.Module,
    weight_decay: float = 0.1,
    extra_no_wd_keywords: Tuple[str, ...] = (
        "bias",
        "norm",
        "raw_alpha_p",
        "raw_alpha_n",
        "raw_tau",
        "raw_delta",
    ),
) -> list[dict]:
    """Split model parameters into weight-decayed and no-decay groups.

    Ensures SCILU/xIELU learnable scalars, norms, and biases never suffer weight decay.
    """
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or any(k in name for k in extra_no_wd_keywords):
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
