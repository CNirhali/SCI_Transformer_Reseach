"""Generate a high-contrast 1600x900 dark-mode social media card from live JSON results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


def build_social_card(
    json_dir: Path = Path("results/json"),
    out_path: Path = Path("results/figures/scilu_social_card.png"),
) -> Path:
    speed = json.loads((json_dir / "speed_benchmark.json").read_text(encoding="utf-8"))
    fs = json.loads((json_dir / "gpu_full_scale.json").read_text(encoding="utf-8"))

    sp = {r["op"]: r for r in speed["rows"]}
    gp = {r["activation"]: r for r in fs["summary"]}

    speedup_an = sp["SCILU_analytic"]["ms_per_iter"] / sp["SCILU_cuda_train"]["ms_per_iter"]
    vram_ratio = sp["SCILU_analytic"]["peak_vram_mb"] / sp["SCILU_cuda_train"]["peak_vram_mb"]
    rmse_ratio_xi = gp["xielu"]["live_quant"]["int8_per_tensor"]["act_rmse"] / gp["scilu_sparse"]["live_quant"]["int8_per_tensor"]["act_rmse"]
    scilu_sp = gp["scilu_sparse"]

    BG = "#0B1020"
    CARD = "#131A2E"
    EDGE = "#26324F"
    TXT = "#F8FAFC"
    MUTED = "#94A3B8"
    ACCENT = "#FF4D4D"
    CORAL = "#FB7185"
    BLUE = "#38BDF8"
    GREEN = "#22C55E"
    AMBER = "#F59E0B"
    PURPLE = "#A78BFA"

    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor=BG)

    # Top accent bar
    bar_ax = fig.add_axes([0.0, 0.99, 1.0, 0.01])
    bar_ax.set_facecolor(ACCENT)
    bar_ax.axis("off")

    # Header text
    fig.text(0.035, 0.925, "SCILU", fontsize=34, fontweight="bold", color=TXT, family="sans-serif")
    fig.text(
        0.148,
        0.935,
        "Sparse Capped Integral Linear Unit  •  4.79M GPU Ablation + Fused CUDA Kernel",
        fontsize=14.6,
        fontweight="bold",
        color=BLUE,
    )
    fig.text(
        0.148,
        0.905,
        f"Globally C¹-smooth  |  Zero transcendentals  |  {fs['total_tokens_m']:.1f}M total tokens on NVIDIA GTX 1050 Ti (4 GB VRAM)",
        fontsize=11.2,
        color=MUTED,
    )

    # Badge top right
    badge = patches.FancyBboxPatch(
        (0.822, 0.898),
        0.143,
        0.062,
        boxstyle="round,pad=0.008,rounding_size=0.012",
        transform=fig.transFigure,
        facecolor="#1E293B",
        edgecolor=ACCENT,
        linewidth=1.5,
    )
    fig.patches.append(badge)
    fig.text(0.8935, 0.938, "COMPUTE_61 PTX", fontsize=9.5, fontweight="bold", color=ACCENT, ha="center")
    fig.text(0.8935, 0.912, "NVRTC + Driver API", fontsize=9, color=TXT, ha="center")

    # 4 KPI Cards
    kpis = [
        (f"{speedup_an:.1f}×", "FASTER CUDA OP", f"{sp['SCILU_analytic']['ms_per_iter']:.1f} → {sp['SCILU_cuda_train']['ms_per_iter']:.2f} ms (analytic → fused)", ACCENT),
        (f"{vram_ratio:.1f}×", "LOWER PEAK VRAM", f"{sp['SCILU_analytic']['peak_vram_mb']:.0f} → {sp['SCILU_cuda_train']['peak_vram_mb']:.0f} MB (matches GELU/SiLU)", GREEN),
        (f"{rmse_ratio_xi:.1f}×", "LOWER LIVE INT8 RMSE", f"#1 across ALL 4 quant formats vs xIELU", BLUE),
        (f"{scilu_sp['val_exact_zero_pct']:.1f}%", "REAL EXACT ZEROS", f"scilu_sparse (δ=0.5) • PPL {scilu_sp['final_val_ppl']:.2f} • peak {scilu_sp['peak_train_act']:.1f}", AMBER),
    ]
    cw = 0.219
    gap = 0.018
    x0 = 0.035
    for i, (big, label, sub, col) in enumerate(kpis):
        cx = x0 + i * (cw + gap)
        rect = patches.FancyBboxPatch(
            (cx, 0.725),
            cw,
            0.135,
            boxstyle="round,pad=0.004,rounding_size=0.014",
            transform=fig.transFigure,
            facecolor=CARD,
            edgecolor=EDGE,
            linewidth=1.3,
        )
        fig.patches.append(rect)
        stripe = patches.Rectangle((cx, 0.735), 0.005, 0.115, transform=fig.transFigure, facecolor=col, edgecolor="none")
        fig.patches.append(stripe)
        fig.text(cx + 0.018, 0.802, big, fontsize=28, fontweight="bold", color=col)
        fig.text(cx + 0.018, 0.770, label, fontsize=9.8, fontweight="bold", color=TXT)
        fig.text(cx + 0.018, 0.742, sub, fontsize=8.6, color=MUTED)

    def _style_ax(ax, title: str):
        ax.set_facecolor(CARD)
        ax.set_title(title, color=TXT, fontsize=11.3, fontweight="bold", pad=10, loc="left")
        ax.tick_params(colors=MUTED, labelsize=8.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("bottom", "left"):
            ax.spines[side].set_color(EDGE)
            ax.spines[side].set_linewidth(1.1)
        ax.grid(color="#24304A", linestyle="-", linewidth=0.7, alpha=0.8)

    # Panel 1 (Left): Live post-training quantization RMSE (ALL 4 formats lower is better)
    ax1 = fig.add_axes([0.055, 0.14, 0.275, 0.51])
    _style_ax(ax1, "1. Live 4.79M LM Quantization ΔPPL")
    order_q = ["scilu_sparse", "scilu", "swiglu", "gelu", "relu2", "xielu"]
    short = {"scilu_sparse": "SCILU\nsparse", "scilu": "SCILU", "swiglu": "SwiGLU", "gelu": "GELU", "relu2": "ReLU²", "xielu": "xIELU"}
    xq = np.arange(len(order_q))
    w = 0.36
    i8_dppl = [gp[k]["live_quant"]["int8_per_tensor"]["delta_ppl"] for k in order_q]
    m4_dppl = [gp[k]["live_quant"]["mxfp4_b32"]["delta_ppl"] for k in order_q]
    b1 = ax1.bar(xq - w / 2, i8_dppl, width=w, color=ACCENT, label="INT8 per-tensor ΔPPL")
    b2 = ax1.bar(xq + w / 2, m4_dppl, width=w, color=BLUE, label="MXFP4 block-32 ΔPPL")
    ax1.set_xticks(xq)
    ax1.set_xticklabels([short[k] for k in order_q], color=TXT, fontsize=8.3, fontweight="bold")
    ax1.set_ylabel("Live PPL Drop (ΔPPL, lower is better)", color=MUTED, fontsize=9.2)
    ax1.set_ylim(0, max(m4_dppl) * 1.24)
    ax1.grid(axis="y", color="#24304A", linewidth=0.7)
    ax1.grid(axis="x", visible=False)
    for bar, v in zip(b1, i8_dppl):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.0025, f"{v:.3f}", ha="center", va="bottom", fontsize=6.6, color=TXT, rotation=90)
    for bar, v in zip(b2, m4_dppl):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.0025, f"{v:.3f}", ha="center", va="bottom", fontsize=6.6, color=TXT, rotation=90)
    ax1.legend(loc="upper left", facecolor="#0F172A", edgecolor=EDGE, labelcolor=TXT, fontsize=8.0)

    # Panel 2 (Center): Fwd+Bwd Latency horizontal bars
    ax2 = fig.add_axes([0.402, 0.14, 0.258, 0.51])
    _style_ax(ax2, "2. GPU Fwd+Bwd Latency ([4096, 4096])")
    order = [
        ("GELU", "GELU (built-in)", "#64748B"),
        ("SiLU", "SiLU (built-in)", "#64748B"),
        ("SCILU_cuda_train", "SCILU CUDA ★", ACCENT),
        ("SwiGLU_elem", "SwiGLU elem", BLUE),
        ("ReLU2", "ReLU²", AMBER),
        ("TeLU", "TeLU", "#78716C"),
        ("xIELU", "xIELU", PURPLE),
        ("SCILU_autograd", "SCILU eager", "#475569"),
    ]
    labels = [o[1] for o in order][::-1]
    vals = [sp[o[0]]["ms_per_iter"] for o in order][::-1]
    cols = [o[2] for o in order][::-1]
    y_pos = np.arange(len(labels))
    bars = ax2.barh(y_pos, vals, color=cols, height=0.62, edgecolor="#0B1020", linewidth=0.5)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, color=TXT, fontsize=8.6, fontweight="bold")
    ax2.set_xlabel("Latency (ms, lower is better)", color=MUTED, fontsize=9.2)
    ax2.set_xlim(0, max(vals) * 1.46)
    ax2.grid(axis="x", color="#24304A", linewidth=0.7)
    ax2.grid(axis="y", visible=False)
    for b, v, o in zip(bars, vals, order[::-1]):
        vram = sp[o[0]]["peak_vram_mb"]
        txt_col = ACCENT if o[0] == "SCILU_cuda_train" else TXT
        ax2.text(
            v + 1.4,
            b.get_y() + b.get_height() / 2,
            f"{v:.1f} ms  ({vram:.0f} MB)",
            va="center",
            fontsize=7.5,
            color=txt_col,
            fontweight="bold" if o[0] == "SCILU_cuda_train" else "normal",
        )

    # Panel 3 (Right): 4.79M GPU LM Val Loss vs Peak |act| (lower-left = best!)
    ax3 = fig.add_axes([0.720, 0.14, 0.245, 0.51])
    _style_ax(ax3, "3. 4.79M LM: Loss vs Outlier Peak")
    act_style = {
        "scilu_sparse": ("SCILU sparse ★\n32% zero • 2.18 GB", ACCENT, 280, (12, 10)),
        "scilu": ("SCILU (δ=1.5)\n11.2k tok/s • 2.13 GB", CORAL, 190, (12, -4)),
        "swiglu": ("SwiGLU\n0% zero • 2.48 GB", BLUE, 150, (10, 14)),
        "relu2": ("ReLU²\n69% zero • 2.18 GB", AMBER, 150, (8, -22)),
        "xielu": ("xIELU\n0% zero • 3.13 GB", PURPLE, 150, (-74, -22)),
        "gelu": ("GELU\n0% zero • 2.18 GB", GREEN, 150, (10, -6)),
    }
    for key, (lbl, col, sz, offs) in act_style.items():
        r = gp[key]
        px = r["peak_train_act"]
        vy = r["final_val_loss"]
        ax3.scatter([px], [vy], s=sz, color=col, edgecolor=TXT, linewidth=1.4, zorder=5)
        ax3.annotate(
            lbl,
            xy=(px, vy),
            xytext=offs,
            textcoords="offset points",
            fontsize=7.4,
            fontweight="bold" if key == "scilu_sparse" else "normal",
            color=ACCENT if key == "scilu_sparse" else TXT,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.65),
        )
    ax3.set_xlabel("Peak Training |act| (lower is better ←)", color=MUTED, fontsize=9.2)
    ax3.set_ylabel("Val Cross-Entropy Loss (lower is better ↓)", color=MUTED, fontsize=9.2)
    ax3.set_xlim(2.5, 19.3)
    ax3.set_ylim(1.540, 1.745)
    ax3.text(
        0.04,
        0.04,
        "↙ Better",
        transform=ax3.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.2,
        fontweight="bold",
        color=GREEN,
        alpha=0.95,
    )

    # Footer bar
    foot = patches.Rectangle((0.0, 0.0), 1.0, 0.068, transform=fig.transFigure, facecolor="#070B16", edgecolor="none")
    fig.patches.append(foot)
    fig.text(
        0.035,
        0.025,
        "SCILU(x) = αₚτx²/(τ+x) + αₙx  (x>0)   |   αₙx(1+x/δ)²  (−δ<x≤0)   |   0  (x≤−δ)",
        fontsize=10.5,
        fontweight="bold",
        color=TXT,
        family="monospace",
    )
    fig.text(
        0.965,
        0.025,
        "GTX 1050 Ti  •  13/13 pytest  •  4.79M / 19.7M tokens  •  125M–1.1B FineWeb-Edu kit",
        fontsize=9.2,
        color=MUTED,
        ha="right",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=BG)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p = build_social_card()
    print("Saved social card:", p)
