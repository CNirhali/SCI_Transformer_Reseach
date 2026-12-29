"""Full-scale GTX 1050 Ti (4.79M-param, ~20M total tokens) GPU ablation suite.

Features:
    - Peak-MFU config for Pascal SM 6.1 (d=256, L=6, H=4, T=256, B=32, fused AdamW).
    - 100% GPU-resident TinyShakespeare dataset (zero CPU->GPU transfer bottleneck).
    - Parameter-matched comparison: scilu, scilu_sparse (delta=0.5, learnable),
      swiglu, relu2, xielu, gelu.
    - Real trained-LM live activation quantization evaluation (INT8 per-tensor,
      INT8 per-channel, FP8-E4M3, MXFP4 block-32) measuring actual PPL degradation
      (dPPL), activation RMSE, and exact-zero crushing across all 6 MLP layers.
    - Saves JSON, CSV, and a multi-panel publication figure.
"""

from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from benchmarks.bench_tiny_gpt import _load_or_create_corpus
from scilu.activations import SCILU, get_param_groups_no_wd
from scilu.cuda_kernel import CUDA_KERNEL_AVAILABLE
from scilu.model import LlamaStyleConfig, LlamaStyleLM


# ---- Fast GPU-side fake quantizers for live LM activation evaluation ----

def _fq_int8_per_tensor(h: torch.Tensor) -> torch.Tensor:
    amax = h.abs().amax().clamp_min(1e-12)
    scale = amax / 127.0
    return (h / scale).round().clamp(-127.0, 127.0) * scale


def _fq_int8_per_channel(h: torch.Tensor) -> torch.Tensor:
    amax = h.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    scale = amax / 127.0
    return (h / scale).round().clamp(-127.0, 127.0) * scale


_FP4_LEVELS_CACHE: dict[torch.device, torch.Tensor] = {}


def _fq_mxfp4_block32(h: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    dev = h.device
    if dev not in _FP4_LEVELS_CACHE:
        _FP4_LEVELS_CACHE[dev] = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=dev, dtype=torch.float32
        )
    levels = _FP4_LEVELS_CACHE[dev]
    orig_shape = h.shape
    flat = h.reshape(-1)
    pad = (-flat.numel()) % block_size
    if pad:
        flat = F.pad(flat, (0, pad))
    blocks = flat.view(-1, block_size)
    amax = blocks.abs().amax(dim=1, keepdim=True)
    exp = torch.floor(torch.log2(amax.clamp_min(1e-30))) - 2.0
    scale = torch.where(amax > 0, torch.exp2(exp), torch.ones_like(amax))
    scaled = blocks / scale
    sgn = torch.sign(scaled)
    mag = scaled.abs().unsqueeze(-1)
    # Nearest level lookup
    idx = (mag - levels).abs().argmin(dim=-1)
    qmag = levels[idx]
    out = torch.where(amax > 0, sgn * qmag * scale, torch.zeros_like(blocks))
    return out.reshape(-1)[: h.numel()].reshape(orig_shape)


def _fq_fp8_e4m3_fast(h: torch.Tensor) -> torch.Tensor:
    """Fast GPU approximation of FP8 E4M3FN dynamic-scaled quantization (448 max, 3 mantissa bits)."""
    amax = h.abs().amax().clamp_min(1e-12)
    scale = amax / 448.0
    xs = h / scale
    sgn = torch.sign(xs)
    mag = xs.abs()
    # Normal range floor for E4M3 is 2^-6; subnormals step by 2^-9
    sub_mask = mag < (2.0 ** -6)
    q_sub = (mag * (2.0 ** 9)).round().clamp(0.0, 8.0) / (2.0 ** 9)
    exp = torch.floor(torch.log2(mag.clamp_min(2.0 ** -6))).clamp(-6.0, 8.0)
    step = torch.exp2(exp - 3.0)
    q_norm = (mag / step).round() * step
    q_norm = q_norm.clamp_max(448.0)
    return sgn * torch.where(sub_mask, q_sub, q_norm) * scale


LIVE_QUANTIZERS = {
    "int8_per_tensor": _fq_int8_per_tensor,
    "int8_per_channel": _fq_int8_per_channel,
    "fp8_e4m3": _fq_fp8_e4m3_fast,
    "mxfp4_b32": _fq_mxfp4_block32,
}


@torch.no_grad()
def evaluate_live_quantization(
    model: LlamaStyleLM,
    val_data: torch.Tensor,
    batch_size: int,
    seq_len: int,
    eval_batches: int = 8,
    base_loss: float = 0.0,
) -> dict[str, dict[str, float]]:
    """Hook every MLP activation output and measure real LM PPL drop + crushing."""
    device = val_data.device
    model.eval()
    results: dict[str, dict[str, float]] = {}

    for q_name, q_fn in LIVE_QUANTIZERS.items():
        sq_err_sum = 0.0
        n_elem_sum = 0
        crushed_num = 0
        crushed_den = 0
        loss_sum = 0.0

        def _make_hook(fn):
            def _hook(_mod, _inp, out):
                nonlocal sq_err_sum, n_elem_sum, crushed_num, crushed_den
                q = fn(out)
                sq_err_sum += float((out - q).pow(2).sum().item())
                n_elem_sum += out.numel()
                nz = out.abs() > 1e-12
                crushed_den += int(nz.sum().item())
                crushed_num += int((q[nz].abs() <= 1e-12).sum().item())
                return q
            return _hook

        handles = []
        for blk in model.blocks:
            mlp = blk.mlp
            # Register on w_down pre-hook so it catches BOTH standard MLP and GLU activations!
            def _pre_hook(_mod, args, fn=q_fn):
                nonlocal sq_err_sum, n_elem_sum, crushed_num, crushed_den
                h = args[0]
                q = fn(h)
                sq_err_sum += float((h - q).pow(2).sum().item())
                n_elem_sum += h.numel()
                nz = h.abs() > 1e-12
                crushed_den += int(nz.sum().item())
                crushed_num += int((q[nz].abs() <= 1e-12).sum().item())
                return (q,) + args[1:]

            handles.append(mlp.w_down.register_forward_pre_hook(_pre_hook))

        try:
            vg = torch.Generator(device=device).manual_seed(2026)
            for _ in range(eval_batches):
                ix = torch.randint(0, val_data.size(0) - seq_len - 1, (batch_size,), generator=vg, device=device)
                # Gather contiguous chunks on GPU
                offs = torch.arange(seq_len, device=device).unsqueeze(0)
                vx = val_data[ix.unsqueeze(1) + offs]
                vy = val_data[ix.unsqueeze(1) + offs + 1]
                _, vloss = model(vx, vy)
                loss_sum += float(vloss.item())
        finally:
            for h in handles:
                h.remove()

        q_loss = loss_sum / eval_batches
        base_ppl = math.exp(min(base_loss, 20.0))
        q_ppl = math.exp(min(q_loss, 20.0))
        results[q_name] = {
            "quant_val_loss": round(q_loss, 5),
            "quant_val_ppl": round(q_ppl, 4),
            "delta_loss": round(q_loss - base_loss, 5),
            "delta_ppl": round(q_ppl - base_ppl, 4),
            "act_rmse": round(math.sqrt(sq_err_sum / max(n_elem_sum, 1)), 5),
            "crushed_to_zero_pct": round(100.0 * crushed_num / max(crushed_den, 1), 3),
        }

    return results


def _make_figure(results: dict, out_path: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 160,
        }
    )
    pal = {
        "scilu": "#D62728",
        "scilu_sparse": "#FF6B6B",
        "swiglu": "#1F77B4",
        "relu2": "#FF7F0E",
        "xielu": "#9467BD",
        "gelu": "#2CA02C",
    }

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Panel (a): Validation loss curves
    for name, hist in results["histories"].items():
        lw = 2.5 if name.startswith("scilu") else 1.5
        ls = "--" if name == "scilu_sparse" else "-"
        axes[0].plot(
            hist["eval_steps"],
            hist["val_losses"],
            label=name,
            color=pal.get(name, "#555"),
            lw=lw,
            linestyle=ls,
        )
    axes[0].set_title(f"(a) {results['approx_params_m']:.1f}M LM Val Loss (3.3M tok/act)")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Validation Cross-Entropy Loss")
    axes[0].legend(fontsize=8)

    # Panel (b): Live trained-LM INT8 per-tensor ΔPPL vs MXFP4 ΔPPL
    acts = [r["activation"] for r in results["summary"]]
    x = np.arange(len(acts))
    w = 0.27
    d_i8 = [r["live_quant"]["int8_per_tensor"]["delta_ppl"] for r in results["summary"]]
    d_fp8 = [r["live_quant"]["fp8_e4m3"]["delta_ppl"] for r in results["summary"]]
    d_m4 = [r["live_quant"]["mxfp4_b32"]["delta_ppl"] for r in results["summary"]]
    axes[1].bar(x - w, d_i8, width=w, color="#D62728", label="INT8 per-tensor ΔPPL")
    axes[1].bar(x, d_m4, width=w, color="#1F77B4", label="MXFP4 b32 ΔPPL")
    axes[1].bar(x + w, d_fp8, width=w, color="#2CA02C", label="FP8 E4M3 ΔPPL")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(acts, rotation=18, fontsize=8.5)
    axes[1].set_ylabel("Live Perplexity Drop (ΔPPL, lower is better)")
    axes[1].set_title("(b) Live Post-Training Quantization ΔPPL")
    axes[1].legend(fontsize=7.8)

    # Panel (c): Throughput (k tok/s) vs Peak |act|
    for r in results["summary"]:
        name = r["activation"]
        tx = r["tokens_per_sec"] / 1000.0
        pk = r["peak_train_act"]
        axes[2].scatter([tx], [pk], s=180 if name.startswith("scilu") else 110, color=pal.get(name, "#555"), edgecolor="black", lw=0.9, zorder=5)
        axes[2].annotate(
            f"{name}\n({r['val_exact_zero_pct']:.0f}% zero)",
            xy=(tx, pk),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=7.8,
        )
    axes[2].set_xlabel("Throughput (k tok/s, higher is better →)")
    axes[2].set_ylabel("Peak Training |act| (lower is better ↓)")
    axes[2].set_title("(c) GPU Throughput vs. Outlier Peak")

    fig.suptitle(
        f"Full-Scale GPU Ablation — {results['device_name']} ({results['approx_params_m']:.2f}M params, {results['total_tokens_m']:.1f}M total tokens)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def run_full_scale(
    d_model: int = 256,
    n_layers: int = 6,
    n_heads: int = 4,
    seq_len: int = 256,
    batch_size: int = 32,
    steps: int = 400,
    eval_every: int = 50,
    eval_batches: int = 12,
    lr: float = 8e-4,
    seed: int = 42,
    activations: tuple[str, ...] = ("scilu", "scilu_sparse", "swiglu", "relu2", "xielu", "gelu"),
) -> dict:
    assert torch.cuda.is_available(), "CUDA GPU required for full-scale run"
    device = torch.device("cuda")
    device_name = torch.cuda.get_device_name(0)
    torch.backends.cuda.matmul.allow_tf32 = True

    text, corpus_name = _load_or_create_corpus(ROOT_DIR / "data")
    tokens_cpu = torch.tensor(list(text.encode("utf-8")), dtype=torch.long)
    tokens_gpu = tokens_cpu.to(device)
    split = int(0.9 * tokens_gpu.numel())
    train_data = tokens_gpu[:split]
    val_data = tokens_gpu[split:]
    offs = torch.arange(seq_len, device=device).unsqueeze(0)

    summary = []
    histories = {}

    print(f"=== FULL-SCALE GPU ABLATION: {device_name} | CUDA kernel={CUDA_KERNEL_AVAILABLE} ===")
    print(f"    d={d_model}, L={n_layers}, H={n_heads}, T={seq_len}, B={batch_size}, steps={steps} ({batch_size*seq_len*steps/1e6:.2f}M tok/act)")

    for act in activations:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(seed)
        np.random.seed(seed)

        cfg = LlamaStyleConfig(
            vocab_size=256,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            max_seq_len=seq_len,
            activation=act,
            dropout=0.0,
        )
        model = LlamaStyleLM(cfg).to(device)
        n_params = model.count_parameters()
        opt = torch.optim.AdamW(
            get_param_groups_no_wd(model, weight_decay=0.05),
            lr=lr,
            betas=(0.9, 0.95),
            fused=True,
        )

        def get_lr(s: int) -> float:
            warmup = max(1, steps // 10)
            if s < warmup:
                return lr * (s + 1) / warmup
            prog = (s - warmup) / max(1, steps - warmup)
            return lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))

        train_g = torch.Generator(device=device).manual_seed(seed)
        val_losses = []
        eval_steps = []
        peak_act = 0.0
        max_gn = 0.0
        last_ez = 0.0
        last_nz = 0.0
        last_cf = 0.0
        total_tok = 0

        # Warmup kernel compile before timing
        model.train()
        ix0 = torch.randint(0, train_data.size(0) - seq_len - 1, (batch_size,), generator=train_g, device=device)
        _, _ = model(train_data[ix0.unsqueeze(1) + offs], train_data[ix0.unsqueeze(1) + offs + 1])
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for step in range(steps):
            for pg in opt.param_groups:
                pg["lr"] = get_lr(step)
            ix = torch.randint(0, train_data.size(0) - seq_len - 1, (batch_size,), generator=train_g, device=device)
            xb = train_data[ix.unsqueeze(1) + offs]
            yb = train_data[ix.unsqueeze(1) + offs + 1]

            # Collect activation stats on eval steps + periodic steps to avoid Python overhead every step
            collect = (step % 25 == 0 or step == steps - 1)
            model.set_collect_stats(collect)
            opt.zero_grad(set_to_none=True)
            _, loss = model(xb, yb)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            max_gn = max(max_gn, gn)
            opt.step()
            total_tok += batch_size * seq_len

            if collect:
                st = model.aggregate_mlp_stats()
                if st:
                    peak_act = max(peak_act, st["peak_abs"])

            if step == 0 or (step + 1) % eval_every == 0 or step == steps - 1:
                model.eval()
                model.set_collect_stats(True)
                vl_sum = ez_sum = nz_sum = cf_sum = 0.0
                with torch.no_grad():
                    vg = torch.Generator(device=device).manual_seed(999)
                    for _ in range(eval_batches):
                        vix = torch.randint(0, val_data.size(0) - seq_len - 1, (batch_size,), generator=vg, device=device)
                        vx = val_data[vix.unsqueeze(1) + offs]
                        vy = val_data[vix.unsqueeze(1) + offs + 1]
                        _, vloss = model(vx, vy)
                        vl_sum += float(vloss.item())
                        vs = model.aggregate_mlp_stats()
                        ez_sum += vs.get("mean_exact_zero_pct", 0.0)
                        nz_sum += vs.get("mean_near_zero_pct", 0.0)
                        cf_sum += vs.get("mean_crest_factor", 0.0)
                val_losses.append(vl_sum / eval_batches)
                eval_steps.append(step + 1)
                last_ez = ez_sum / eval_batches
                last_nz = nz_sum / eval_batches
                last_cf = cf_sum / eval_batches
                model.train()

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        tps = total_tok / max(elapsed, 1e-6)
        gflops = 6.0 * n_params * tps / 1e9
        peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9
        final_vl = val_losses[-1]

        # Live quantization eval on trained weights (no training stats overhead)
        model.set_collect_stats(False)
        live_q = evaluate_live_quantization(model, val_data, batch_size, seq_len, eval_batches=8, base_loss=final_vl)

        entry = {
            "activation": act,
            "is_glu": bool(model.blocks[0].mlp.is_glu),
            "mlp_hidden_dim": int(model.blocks[0].mlp.hidden_dim),
            "n_params": int(n_params),
            "tokens_seen": int(total_tok),
            "elapsed_sec": round(elapsed, 2),
            "tokens_per_sec": round(tps, 1),
            "est_gflops": round(gflops, 1),
            "peak_vram_gb": round(peak_vram_gb, 3),
            "final_val_loss": round(final_vl, 5),
            "best_val_loss": round(min(val_losses), 5),
            "final_val_ppl": round(math.exp(min(final_vl, 20.0)), 4),
            "peak_train_act": round(peak_act, 3),
            "val_crest_factor": round(last_cf, 3),
            "val_exact_zero_pct": round(last_ez, 2),
            "val_near_zero_pct": round(last_nz, 2),
            "max_grad_norm": round(max_gn, 3),
            "live_quant": live_q,
        }
        if act.startswith("scilu"):
            entry["learned_scilu"] = [
                b.mlp.act.parameter_snapshot() for b in model.blocks if isinstance(b.mlp.act, SCILU)
            ]
        summary.append(entry)
        histories[act] = {"eval_steps": eval_steps, "val_losses": val_losses}

        print(
            f"[{act:12s}] {n_params/1e6:.2f}M | val={final_vl:.4f} (ppl={entry['final_val_ppl']:.2f}) | "
            f"peak={peak_act:.2f} | zero={last_ez:.1f}% | INT8 dPPL={live_q['int8_per_tensor']['delta_ppl']:+.3f} "
            f"| MXFP4 dPPL={live_q['mxfp4_b32']['delta_ppl']:+.3f} | {tps:,.0f} tok/s ({gflops:.0f} GF/s) | {peak_vram_gb:.2f} GB",
            flush=True,
        )
        del model, opt
        torch.cuda.empty_cache()

    results = {
        "device_name": device_name,
        "corpus": corpus_name,
        "cuda_kernel_available": CUDA_KERNEL_AVAILABLE,
        "config": dict(d_model=d_model, n_layers=n_layers, n_heads=n_heads, seq_len=seq_len, batch_size=batch_size, steps=steps, lr=lr, seed=seed),
        "approx_params_m": round(summary[0]["n_params"] / 1e6, 2),
        "total_tokens_m": round(sum(r["tokens_seen"] for r in summary) / 1e6, 2),
        "summary": summary,
        "histories": histories,
    }

    json_path = ROOT_DIR / "results" / "json" / "gpu_full_scale.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    csv_path = ROOT_DIR / "results" / "csv" / "gpu_full_scale.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    flat_rows = []
    for r in summary:
        flat = {k: v for k, v in r.items() if k not in ("live_quant", "learned_scilu")}
        for qk, qv in r["live_quant"].items():
            flat[f"{qk}_dppl"] = qv["delta_ppl"]
            flat[f"{qk}_rmse"] = qv["act_rmse"]
            flat[f"{qk}_crushed_pct"] = qv["crushed_to_zero_pct"]
        flat_rows.append(flat)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(flat_rows[0].keys()))
        w.writeheader()
        w.writerows(flat_rows)

    fig_path = ROOT_DIR / "results" / "figures" / "gpu_full_scale_ablation.png"
    _make_figure(results, fig_path)
    print(f"\nSaved: {json_path}\n       {csv_path}\n       {fig_path}")
    return results


if __name__ == "__main__":
    run_full_scale()
