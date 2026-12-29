"""Forward + backward wall-clock latency & throughput benchmark.

Compares SCILU (analytic autograd, functional, fused Triton if available),
GELU, SiLU, ReLU^2, TeLU, xIELU, S4, and SwiGLU (elementwise gate * up).
Runs gracefully on CPU and automatically uses CUDA events on GPU.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch
import torch.nn.functional as F

from scilu.activations import SCILU, S4, ReLUSquared, TeLU, XIELU
from scilu.cuda_kernel import CUDA_KERNEL_AVAILABLE, scilu_cuda_forward
from scilu.triton_kernel import TRITON_AVAILABLE, scilu_fused


def _bench_op(fn, x: torch.Tensor, warmup: int = 5, iters: int = 25) -> dict[str, float]:
    is_cuda = x.is_cuda
    if is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    for _ in range(warmup):
        xg = x.detach().requires_grad_(True)
        y = fn(xg)
        y.sum().backward()
    if is_cuda:
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            xg = x.detach().requires_grad_(True)
            y = fn(xg)
            y.sum().backward()
        end.record()
        torch.cuda.synchronize()
        total_ms = start.elapsed_time(end)
        peak_vram_mb = round(torch.cuda.max_memory_allocated() / 1e6, 2)
    else:
        t0 = time.perf_counter()
        for _ in range(iters):
            xg = x.detach().requires_grad_(True)
            y = fn(xg)
            y.sum().backward()
        total_ms = (time.perf_counter() - t0) * 1000.0
        peak_vram_mb = 0.0

    ms_per_iter = total_ms / iters
    gb_per_s = (x.numel() * x.element_size() * 3) / (ms_per_iter * 1e-3) / 1e9  # read x, write y, grad x/y approx
    return {
        "ms_per_iter": round(ms_per_iter, 4),
        "eff_gb_per_s": round(gb_per_s, 3),
        "peak_vram_mb": peak_vram_mb,
    }


def run_speed_benchmark(
    out_json_dir: Path | None = None,
    batch_tokens: int | None = None,
    hidden_dim: int | None = None,
    iters: int = 20,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if batch_tokens is None:
        batch_tokens = 4096 if device.type == "cuda" else 1024
    if hidden_dim is None:
        hidden_dim = 4096 if device.type == "cuda" else 1024

    x = torch.randn(batch_tokens, hidden_dim, device=device, dtype=torch.float32)
    x_gate = torch.randn(batch_tokens, hidden_dim, device=device, dtype=torch.float32)

    scilu_an = SCILU(use_analytic_grad=True).to(device)
    scilu_auto = SCILU(use_analytic_grad=False).to(device)
    scilu_fx_ap = scilu_an.alpha_p.detach()
    scilu_fx_an = scilu_an.alpha_n.detach()
    scilu_fx_tau = scilu_an.tau.detach()
    scilu_fx_del = scilu_an.delta.detach()
    xielu_m = XIELU().to(device)
    relu2_m = ReLUSquared().to(device)
    telu_m = TeLU().to(device)
    s4_m = S4().to(device)

    ops = {
        "GELU": lambda t: F.gelu(t),
        "SiLU": lambda t: F.silu(t),
        "ReLU2": lambda t: relu2_m(t),
        "TeLU": lambda t: telu_m(t),
        "xIELU": lambda t: xielu_m(t),
        "S4": lambda t: s4_m(t),
        "SwiGLU_elem": lambda t: F.silu(t) * x_gate,
        "SCILU_autograd": lambda t: scilu_auto(t),
        "SCILU_analytic": lambda t: scilu_an(t),
    }
    if CUDA_KERNEL_AVAILABLE and device.type == "cuda":
        ops["SCILU_cuda_train"] = lambda t: scilu_cuda_forward(
            t, scilu_an.alpha_p, scilu_an.alpha_n, scilu_an.tau, scilu_an.delta
        )
        ops["SCILU_cuda_dx"] = lambda t: scilu_cuda_forward(
            t, scilu_fx_ap, scilu_fx_an, scilu_fx_tau, scilu_fx_del
        )
    if TRITON_AVAILABLE and device.type == "cuda":
        ops["SCILU_triton"] = lambda t: scilu_fused(
            t, scilu_an.alpha_p, scilu_an.alpha_n, scilu_an.tau, scilu_an.delta, prefer_triton=True
        )

    rows = []
    for name, fn in ops.items():
        m = _bench_op(fn, x, warmup=4, iters=iters)
        rows.append({"op": name, **m})

    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    results = {
        "device": str(device),
        "device_name": device_name,
        "cuda_kernel_available": CUDA_KERNEL_AVAILABLE,
        "triton_available": TRITON_AVAILABLE,
        "shape": [batch_tokens, hidden_dim],
        "iters": iters,
        "rows": rows,
    }
    if out_json_dir is not None:
        out_json_dir.mkdir(parents=True, exist_ok=True)
        (out_json_dir / "speed_benchmark.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    res = run_speed_benchmark(Path("results/json"))
    print(f"Device: {res['device_name']} | Shape: {res['shape']} | CUDA kernel: {res['cuda_kernel_available']} | Triton: {res['triton_available']}")
    for r in sorted(res["rows"], key=lambda x: x["ms_per_iter"]):
        print(f"  {r['op']:18s} | {r['ms_per_iter']:8.4f} ms | ~{r['eff_gb_per_s']:6.2f} GB/s | VRAM {r['peak_vram_mb']:7.1f} MB")
