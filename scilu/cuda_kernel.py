"""Zero-MSVC fused CUDA C++ kernel for SCILU compiled at runtime via NVRTC.

Uses the ``nvrtc64_*.dll`` (or ``libnvrtc.so`` on Linux) already bundled inside
PyTorch and the NVIDIA driver's ``nvcuda.dll`` / ``libcuda.so`` CUDA Driver API.
No ``nvcc``, no Visual Studio / MSVC, and no external Python packages required!

Features:
    - Vectorized ``float4`` memory loads/stores for peak memory bandwidth.
    - Reads ``(alpha_p, alpha_n, tau, delta)`` directly from GPU device pointers
      so there are ZERO host-device synchronization stalls (no ``.item()``).
    - Warp-shuffle + single-per-block ``atomicAdd`` parameter-gradient reduction.
    - Only saves ``x`` for backward (1 tensor vs ~8-10 eager intermediates),
      cutting peak VRAM by 3-4x on large FFN tensors.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional

import torch

_CUDA_SOURCE = r"""
extern "C" {

__device__ __forceinline__ float scilu_fwd_scalar(
    float x, float ap, float an, float tau, float delta, float inv_delta
) {
    float xp = fmaxf(x, 0.0f);
    float pos = (ap * tau * xp * xp) / (tau + xp) + an * xp;

    float xn = fminf(x, 0.0f);
    float u = fmaxf(1.0f + x * inv_delta, 0.0f);
    float neg = an * xn * u * u;

    return (x > 0.0f) ? pos : neg;
}

__device__ __forceinline__ void scilu_bwd_scalar(
    float x, float dout,
    float ap, float an, float tau, float inv_delta, float inv_delta2,
    float &dx, float &dap, float &dan, float &dtau, float &ddelta
) {
    if (x > 0.0f) {
        float denom = tau + x;
        float inv_d = 1.0f / denom;
        float ratio = tau * inv_d;
        float df_dx = ap * tau * (1.0f - ratio * ratio) + an;
        dx = dout * df_dx;
        dap += dout * (tau * x * x) * inv_d;
        dan += dout * x;
        dtau += dout * (ap * x * x * x * inv_d * inv_d);
    } else {
        float r = x * inv_delta;
        if (r > -1.0f) {
            float u = 1.0f + r;
            float df_dx = an * u * (1.0f + 3.0f * r);
            dx = dout * df_dx;
            dan += dout * (x * u * u);
            ddelta += dout * (-2.0f * an * x * x * u * inv_delta2);
        } else {
            dx = 0.0f;
        }
    }
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__global__ void scilu_fwd_f32_vec4(
    const float4* __restrict__ x_ptr,
    float4* __restrict__ out_ptr,
    const float* __restrict__ ap_ptr,
    const float* __restrict__ an_ptr,
    const float* __restrict__ tau_ptr,
    const float* __restrict__ delta_ptr,
    long long n_vec4
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vec4) return;
    float ap = *ap_ptr;
    float an = *an_ptr;
    float tau = *tau_ptr;
    float delta = *delta_ptr;
    float inv_delta = 1.0f / delta;
    float4 v = x_ptr[idx];
    float4 o;
    o.x = scilu_fwd_scalar(v.x, ap, an, tau, delta, inv_delta);
    o.y = scilu_fwd_scalar(v.y, ap, an, tau, delta, inv_delta);
    o.z = scilu_fwd_scalar(v.z, ap, an, tau, delta, inv_delta);
    o.w = scilu_fwd_scalar(v.w, ap, an, tau, delta, inv_delta);
    out_ptr[idx] = o;
}

__global__ void scilu_fwd_f32(
    const float* __restrict__ x_ptr,
    float* __restrict__ out_ptr,
    const float* __restrict__ ap_ptr,
    const float* __restrict__ an_ptr,
    const float* __restrict__ tau_ptr,
    const float* __restrict__ delta_ptr,
    long long n
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float ap = *ap_ptr;
    float an = *an_ptr;
    float tau = *tau_ptr;
    float delta = *delta_ptr;
    float inv_delta = 1.0f / delta;
    out_ptr[idx] = scilu_fwd_scalar(x_ptr[idx], ap, an, tau, delta, inv_delta);
}

__global__ void scilu_bwd_dx_only_f32_vec4(
    const float4* __restrict__ x_ptr,
    const float4* __restrict__ dout_ptr,
    float4* __restrict__ dx_ptr,
    const float* __restrict__ ap_ptr,
    const float* __restrict__ an_ptr,
    const float* __restrict__ tau_ptr,
    const float* __restrict__ delta_ptr,
    long long n_vec4
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vec4) return;
    float ap = *ap_ptr;
    float an = *an_ptr;
    float tau = *tau_ptr;
    float delta = *delta_ptr;
    float inv_delta = 1.0f / delta;

    float4 xv = x_ptr[idx];
    float4 gv = dout_ptr[idx];
    float4 dv;
    float tmp = 0.0f;

    #define DO_DX(X, G, OUT) do { \
        if ((X) > 0.0f) { \
            float denom = tau + (X); \
            float ratio = tau / denom; \
            (OUT) = (G) * (ap * tau * (1.0f - ratio * ratio) + an); \
        } else { \
            float r = (X) * inv_delta; \
            if (r > -1.0f) { \
                (OUT) = (G) * (an * (1.0f + r) * (1.0f + 3.0f * r)); \
            } else { \
                (OUT) = 0.0f; \
            } \
        } \
    } while (0)
    (void)tmp;
    DO_DX(xv.x, gv.x, dv.x);
    DO_DX(xv.y, gv.y, dv.y);
    DO_DX(xv.z, gv.z, dv.z);
    DO_DX(xv.w, gv.w, dv.w);
    #undef DO_DX

    dx_ptr[idx] = dv;
}

__global__ void scilu_bwd_f32_vec4(
    const float4* __restrict__ x_ptr,
    const float4* __restrict__ dout_ptr,
    float4* __restrict__ dx_ptr,
    float* __restrict__ pgrads_ptr,
    const float* __restrict__ ap_ptr,
    const float* __restrict__ an_ptr,
    const float* __restrict__ tau_ptr,
    const float* __restrict__ delta_ptr,
    long long n_vec4
) {
    float ap = *ap_ptr;
    float an = *an_ptr;
    float tau = *tau_ptr;
    float delta = *delta_ptr;
    float inv_delta = 1.0f / delta;
    float inv_delta2 = inv_delta * inv_delta;

    float dap = 0.0f, dan = 0.0f, dtau = 0.0f, ddelta = 0.0f;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;

    for (long long i = idx; i < n_vec4; i += stride) {
        float4 xv = x_ptr[i];
        float4 gv = dout_ptr[i];
        float4 dv;
        scilu_bwd_scalar(xv.x, gv.x, ap, an, tau, inv_delta, inv_delta2, dv.x, dap, dan, dtau, ddelta);
        scilu_bwd_scalar(xv.y, gv.y, ap, an, tau, inv_delta, inv_delta2, dv.y, dap, dan, dtau, ddelta);
        scilu_bwd_scalar(xv.z, gv.z, ap, an, tau, inv_delta, inv_delta2, dv.z, dap, dan, dtau, ddelta);
        scilu_bwd_scalar(xv.w, gv.w, ap, an, tau, inv_delta, inv_delta2, dv.w, dap, dan, dtau, ddelta);
        dx_ptr[i] = dv;
    }

    // Warp reduction
    dap = warp_reduce_sum(dap);
    dan = warp_reduce_sum(dan);
    dtau = warp_reduce_sum(dtau);
    ddelta = warp_reduce_sum(ddelta);

    // Block reduction (max 32 warps per block = 1024 threads)
    __shared__ float smem[4][32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int n_warps = (blockDim.x + 31) >> 5;

    if (lane == 0) {
        smem[0][warp] = dap;
        smem[1][warp] = dan;
        smem[2][warp] = dtau;
        smem[3][warp] = ddelta;
    }
    __syncthreads();

    if (warp == 0) {
        float s0 = (lane < n_warps) ? smem[0][lane] : 0.0f;
        float s1 = (lane < n_warps) ? smem[1][lane] : 0.0f;
        float s2 = (lane < n_warps) ? smem[2][lane] : 0.0f;
        float s3 = (lane < n_warps) ? smem[3][lane] : 0.0f;
        s0 = warp_reduce_sum(s0);
        s1 = warp_reduce_sum(s1);
        s2 = warp_reduce_sum(s2);
        s3 = warp_reduce_sum(s3);
        if (lane == 0) {
            atomicAdd(&pgrads_ptr[0], s0);
            atomicAdd(&pgrads_ptr[1], s1);
            atomicAdd(&pgrads_ptr[2], s2);
            atomicAdd(&pgrads_ptr[3], s3);
        }
    }
}

__global__ void scilu_bwd_f32(
    const float* __restrict__ x_ptr,
    const float* __restrict__ dout_ptr,
    float* __restrict__ dx_ptr,
    float* __restrict__ pgrads_ptr,
    const float* __restrict__ ap_ptr,
    const float* __restrict__ an_ptr,
    const float* __restrict__ tau_ptr,
    const float* __restrict__ delta_ptr,
    long long n
) {
    float ap = *ap_ptr;
    float an = *an_ptr;
    float tau = *tau_ptr;
    float delta = *delta_ptr;
    float inv_delta = 1.0f / delta;
    float inv_delta2 = inv_delta * inv_delta;

    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float dx = 0.0f, dap = 0.0f, dan = 0.0f, dtau = 0.0f, ddelta = 0.0f;
    scilu_bwd_scalar(x_ptr[idx], dout_ptr[idx], ap, an, tau, inv_delta, inv_delta2, dx, dap, dan, dtau, ddelta);
    dx_ptr[idx] = dx;
    if (pgrads_ptr != nullptr) {
        if (dap != 0.0f) atomicAdd(&pgrads_ptr[0], dap);
        if (dan != 0.0f) atomicAdd(&pgrads_ptr[1], dan);
        if (dtau != 0.0f) atomicAdd(&pgrads_ptr[2], dtau);
        if (ddelta != 0.0f) atomicAdd(&pgrads_ptr[3], ddelta);
    }
}

} // extern "C"
"""


class _NVRTCKernelManager:
    """Loads NVRTC + CUDA Driver API via ctypes and compiles SCILU kernels once per GPU arch."""

    def __init__(self) -> None:
        self.available = False
        self.error: Optional[str] = None
        self._modules: dict[int, tuple[ctypes.c_void_p, dict[str, ctypes.c_void_p]]] = {}
        self._nvrtc = None
        self._cu = None

        if not torch.cuda.is_available():
            self.error = "CUDA not available"
            return

        try:
            self._load_libs()
            self.available = True
        except Exception as exc:
            self.error = repr(exc)
            self.available = False

    def _find_nvrtc(self) -> ctypes.CDLL:
        torch_lib = Path(torch.__file__).resolve().parent / "lib"
        if os.name == "nt":
            candidates = sorted(torch_lib.glob("nvrtc64_*.dll"), reverse=True)
            for c in candidates:
                return ctypes.CDLL(str(c))
            return ctypes.CDLL("nvrtc64_120_0.dll")
        candidates = sorted(torch_lib.glob("libnvrtc.so*"), reverse=True)
        for c in candidates:
            return ctypes.CDLL(str(c))
        return ctypes.CDLL("libnvrtc.so")

    def _load_libs(self) -> None:
        self._nvrtc = self._find_nvrtc()
        if os.name == "nt":
            self._cu = ctypes.WinDLL("nvcuda.dll")
        else:
            self._cu = ctypes.CDLL("libcuda.so.1")

        # NVRTC signatures
        self._nvrtc.nvrtcCreateProgram.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.POINTER(ctypes.c_char_p),
        ]
        self._nvrtc.nvrtcCreateProgram.restype = ctypes.c_int
        self._nvrtc.nvrtcCompileProgram.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
        ]
        self._nvrtc.nvrtcCompileProgram.restype = ctypes.c_int
        self._nvrtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        self._nvrtc.nvrtcGetPTXSize.restype = ctypes.c_int
        self._nvrtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self._nvrtc.nvrtcGetPTX.restype = ctypes.c_int
        self._nvrtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        self._nvrtc.nvrtcGetProgramLogSize.restype = ctypes.c_int
        self._nvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self._nvrtc.nvrtcGetProgramLog.restype = ctypes.c_int
        self._nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self._nvrtc.nvrtcDestroyProgram.restype = ctypes.c_int

        # CUDA Driver signatures
        self._cu.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self._cu.cuModuleLoadData.restype = ctypes.c_int
        self._cu.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        self._cu.cuModuleGetFunction.restype = ctypes.c_int
        self._cu.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,  # function
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,  # grid
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,  # block
            ctypes.c_uint,    # sharedMemBytes
            ctypes.c_void_p,  # hStream
            ctypes.POINTER(ctypes.c_void_p),  # kernelParams
            ctypes.POINTER(ctypes.c_void_p),  # extra
        ]
        self._cu.cuLaunchKernel.restype = ctypes.c_int

    def _compile_for_device(self, dev_idx: int) -> dict[str, ctypes.c_void_p]:
        if dev_idx in self._modules:
            return self._modules[dev_idx][1]

        # Ensure PyTorch has initialized the CUDA context on this device
        torch.cuda.set_device(dev_idx)
        _ = torch.empty(1, device=f"cuda:{dev_idx}")
        major, minor = torch.cuda.get_device_capability(dev_idx)

        prog = ctypes.c_void_p()
        src = _CUDA_SOURCE.encode("utf-8")
        res = self._nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, b"scilu_kernels.cu", 0, None, None)
        if res != 0:
            raise RuntimeError(f"nvrtcCreateProgram failed with code {res}")

        opts = [
            f"--gpu-architecture=compute_{major}{minor}".encode("utf-8"),
            b"--fmad=true",
        ]
        opt_arr = (ctypes.c_char_p * len(opts))(*opts)
        res = self._nvrtc.nvrtcCompileProgram(prog, len(opts), opt_arr)
        if res != 0:
            log_sz = ctypes.c_size_t()
            self._nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
            log_buf = ctypes.create_string_buffer(log_sz.value)
            self._nvrtc.nvrtcGetProgramLog(prog, log_buf)
            self._nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            raise RuntimeError(f"NVRTC compile failed ({res}):\n{log_buf.value.decode('utf-8', 'replace')}")

        ptx_sz = ctypes.c_size_t()
        self._nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
        ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
        self._nvrtc.nvrtcGetPTX(prog, ptx_buf)
        self._nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

        mod = ctypes.c_void_p()
        res = self._cu.cuModuleLoadData(ctypes.byref(mod), ptx_buf)
        if res != 0:
            raise RuntimeError(f"cuModuleLoadData failed with code {res}")

        names = [
            "scilu_fwd_f32_vec4",
            "scilu_fwd_f32",
            "scilu_bwd_dx_only_f32_vec4",
            "scilu_bwd_f32_vec4",
            "scilu_bwd_f32",
        ]
        funcs: dict[str, ctypes.c_void_p] = {}
        for name in names:
            fn = ctypes.c_void_p()
            res = self._cu.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode("utf-8"))
            if res != 0:
                raise RuntimeError(f"cuModuleGetFunction({name}) failed with code {res}")
            funcs[name] = fn

        self._modules[dev_idx] = (mod, funcs)
        return funcs

    def launch(self, dev_idx: int, name: str, grid_x: int, block_x: int, params: list) -> None:
        funcs = self._compile_for_device(dev_idx)
        fn = funcs[name]
        stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(dev_idx).cuda_stream)
        c_params = (ctypes.c_void_p * len(params))(*[ctypes.cast(ctypes.byref(p), ctypes.c_void_p) for p in params])
        res = self._cu.cuLaunchKernel(
            fn,
            int(grid_x), 1, 1,
            int(block_x), 1, 1,
            0,
            stream_ptr,
            c_params,
            None,
        )
        if res != 0:
            raise RuntimeError(f"cuLaunchKernel({name}) failed with code {res}")


_MANAGER = _NVRTCKernelManager()
CUDA_KERNEL_AVAILABLE = _MANAGER.available
CUDA_KERNEL_ERROR = _MANAGER.error


def _can_vec4(*ptrs: int, numel: int) -> bool:
    return (numel >= 4) and (numel % 4 == 0) and all((p % 16) == 0 for p in ptrs)


class _SCILUCudaFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        ap: torch.Tensor,
        an: torch.Tensor,
        tau: torch.Tensor,
        delta: torch.Tensor,
    ) -> torch.Tensor:
        x_c = x.contiguous()
        out = torch.empty_like(x_c)
        n = x_c.numel()
        dev_idx = x_c.device.index or 0

        # Ensure scalar params are contiguous float32 tensors on the same GPU
        ap_c = ap.detach().contiguous().float().reshape(())
        an_c = an.detach().contiguous().float().reshape(())
        tau_c = tau.detach().contiguous().float().reshape(())
        delta_c = delta.detach().contiguous().float().reshape(())

        p_x = ctypes.c_uint64(x_c.data_ptr())
        p_out = ctypes.c_uint64(out.data_ptr())
        p_ap = ctypes.c_uint64(ap_c.data_ptr())
        p_an = ctypes.c_uint64(an_c.data_ptr())
        p_tau = ctypes.c_uint64(tau_c.data_ptr())
        p_delta = ctypes.c_uint64(delta_c.data_ptr())

        block = 256
        if _can_vec4(x_c.data_ptr(), out.data_ptr(), numel=n):
            n_v4 = n // 4
            grid = (n_v4 + block - 1) // block
            c_n = ctypes.c_longlong(n_v4)
            _MANAGER.launch(dev_idx, "scilu_fwd_f32_vec4", grid, block, [p_x, p_out, p_ap, p_an, p_tau, p_delta, c_n])
        else:
            grid = (n + block - 1) // block
            c_n = ctypes.c_longlong(n)
            _MANAGER.launch(dev_idx, "scilu_fwd_f32", grid, block, [p_x, p_out, p_ap, p_an, p_tau, p_delta, c_n])

        ctx.save_for_backward(x_c, ap_c, an_c, tau_c, delta_c)
        ctx.param_dtypes = (ap.dtype, an.dtype, tau.dtype, delta.dtype)
        ctx.param_shapes = (ap.shape, an.shape, tau.shape, delta.shape)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_c, ap_c, an_c, tau_c, delta_c = ctx.saved_tensors
        dout_c = grad_output.contiguous()
        dx = torch.empty_like(x_c)
        n = x_c.numel()
        dev_idx = x_c.device.index or 0

        need_pg = any(ctx.needs_input_grad[1:])

        p_x = ctypes.c_uint64(x_c.data_ptr())
        p_dout = ctypes.c_uint64(dout_c.data_ptr())
        p_dx = ctypes.c_uint64(dx.data_ptr())
        p_ap = ctypes.c_uint64(ap_c.data_ptr())
        p_an = ctypes.c_uint64(an_c.data_ptr())
        p_tau = ctypes.c_uint64(tau_c.data_ptr())
        p_delta = ctypes.c_uint64(delta_c.data_ptr())

        block = 256
        if _can_vec4(x_c.data_ptr(), dout_c.data_ptr(), dx.data_ptr(), numel=n):
            n_v4 = n // 4
            if not need_pg:
                grid = (n_v4 + block - 1) // block
                c_n = ctypes.c_longlong(n_v4)
                _MANAGER.launch(
                    dev_idx,
                    "scilu_bwd_dx_only_f32_vec4",
                    grid,
                    block,
                    [p_x, p_dout, p_dx, p_ap, p_an, p_tau, p_delta, c_n],
                )
                return dx, None, None, None, None
            else:
                pgrads = torch.zeros(4, dtype=torch.float32, device=x_c.device)
                p_pg = ctypes.c_uint64(pgrads.data_ptr())
                # Cap grid to SM count * 16 to saturate SMs while minimizing atomic contention
                sm_count = torch.cuda.get_device_properties(dev_idx).multi_processor_count
                grid = min((n_v4 + block - 1) // block, max(sm_count * 16, 64))
                c_n = ctypes.c_longlong(n_v4)
                _MANAGER.launch(
                    dev_idx,
                    "scilu_bwd_f32_vec4",
                    grid,
                    block,
                    [p_x, p_dout, p_dx, p_pg, p_ap, p_an, p_tau, p_delta, c_n],
                )
        else:
            pgrads = torch.zeros(4, dtype=torch.float32, device=x_c.device) if need_pg else None
            p_pg = ctypes.c_uint64(pgrads.data_ptr() if pgrads is not None else 0)
            grid = (n + block - 1) // block
            c_n = ctypes.c_longlong(n)
            _MANAGER.launch(
                dev_idx,
                "scilu_bwd_f32",
                grid,
                block,
                [p_x, p_dout, p_dx, p_pg, p_ap, p_an, p_tau, p_delta, c_n],
            )
            if not need_pg:
                return dx, None, None, None, None

        dt = ctx.param_dtypes
        sh = ctx.param_shapes
        return (
            dx,
            pgrads[0].to(dt[0]).reshape(sh[0]) if ctx.needs_input_grad[1] else None,
            pgrads[1].to(dt[1]).reshape(sh[1]) if ctx.needs_input_grad[2] else None,
            pgrads[2].to(dt[2]).reshape(sh[2]) if ctx.needs_input_grad[3] else None,
            pgrads[3].to(dt[3]).reshape(sh[3]) if ctx.needs_input_grad[4] else None,
        )


def scilu_cuda_forward(
    x: torch.Tensor,
    alpha_p: torch.Tensor,
    alpha_n: torch.Tensor,
    tau: torch.Tensor,
    delta: torch.Tensor,
) -> torch.Tensor:
    """Apply fused NVRTC CUDA C++ SCILU kernel (float32 CUDA tensors)."""
    if not CUDA_KERNEL_AVAILABLE:
        raise RuntimeError(f"CUDA NVRTC kernel unavailable: {CUDA_KERNEL_ERROR}")
    if not x.is_cuda or x.dtype != torch.float32:
        raise ValueError(f"scilu_cuda_forward requires CUDA float32 tensor, got {x.device} {x.dtype}")
    return _SCILUCudaFn.apply(x, alpha_p, alpha_n, tau, delta)
