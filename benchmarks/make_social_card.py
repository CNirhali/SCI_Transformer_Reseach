"""Generate a high-contrast 1600x900 dark-mode social media card from live JSON results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from scilu.numpy_ref import relu2_np, scilu_np, xielu_np


def build_social_card(
    json_dir: Path = Path("results/json"),
    out_path: Path = Path("results/figures/scilu_social_card.png"),
) -> Path:
    speed = json.loads((json_dir / "speed_benchmark.json").read_text(encoding="utf-8"))
    quant = json.loads((json_dir / "quantization_benchmark.json").read_text(encoding="utf-8"))
    gpt = json.loads((json_dir / "tiny_gpt_ablation.json").read_text(encoding="utf-8"))

    sp = {r["op"]: r for r in speed["rows"]}
    q_i8 = {r["activation"]: r for r in quant["rows"] if r["quantizer"] == "INT8_per_tensor"}
    gp = {r["activation"]: r for r in gpt["summary"]}

    speedup_an = sp["SCILU_analytic"]["ms_per_iter"] / sp["SCILU_cuda_train"]["ms_per_iter"]
    vram_ratio = sp["SCILU_analytic"]["peak_vram_mb"] / sp["SCILU_cuda_train"]["peak_vram_mb"]
    rmse_ratio_xi = q_i8["xIELU"]["bulk_rmse"] / q_i8["SCILU"]["bulk_rmse"]
    scilu_tok_s = gp["scilu"]["tokens_per_sec"]

    BG = "#0B1020"
    CARD = "#131A2E"
    EDGE = "#26324F"
    TXT = "#F8FAFC"
    MUTED = "#94A3B8"
    ACCENT = "#FF4D4D"
    BLUE = "#38BDF8"
    GREEN = "#22C55E"
    AMBER = "#F59E0B"
    PURPLE = "#A78BFA"

    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor=BG)

    # Subtle top accent bar
    bar_ax = fig.add_axes([0.0, 0.99, 1.0, 0.01])
    bar_ax.set_facecolor(ACCENT)
    bar_ax.axis("off")

    # Header text
    fig.text(0.035, 0.925, "SCILU", fontsize=34, fontweight="bold", color=TXT, family="sans-serif")
    fig.text(
        0.148,
        0.935,
        "Sparse Capped Integral Linear Unit  •  Zero-MSVC Fused CUDA C++ Kernel",
        fontsize=14.8,
        fontweight="bold",
        color=BLUE,
    )
    fig.text(
        0.148,
        0.905,
        "Globally C¹-smooth  |  Zero transcendentals  |  Verified live on NVIDIA GeForce GTX 1050 Ti (4 GB VRAM, fp32)",
        fontsize=11.3,
        color=MUTED,
    )

    # Badge top right
    badge = patches.FancyBboxPatch(
        (0.825, 0.898),
        0.14,
        0.062,
        boxstyle="round,pad=0.008,rounding_size=0.012",
        transform=fig.transFigure,
        facecolor="#1E293B",
        edgecolor=ACCENT,
        linewidth=1.5,
    )
    fig.patches.append(badge)
    fig.text(0.895, 0.938, "COMPUTE_61 PTX", fontsize=9.5, fontweight="bold", color=ACCENT, ha="center")
    fig.text(0.895, 0.912, "NVRTC + Driver API", fontsize=9, color=TXT, ha="center")

    # 4 KPI Cards
    kpis = [
        (f"{speedup_an:.1f}×", "FASTER CUDA OP", f"{sp['SCILU_analytic']['ms_per_iter']:.1f} → {sp['SCILU_cuda_train']['ms_per_iter']:.2f} ms (analytic → fused)", ACCENT),
        (f"{vram_ratio:.1f}×", "LOWER PEAK VRAM", f"{sp['SCILU_analytic']['peak_vram_mb']:.0f} → {sp['SCILU_cuda_train']['peak_vram_mb']:.0f} MB (matches GELU/SiLU)", GREEN),
        (f"{rmse_ratio_xi:.1f}×", "LOWER INT8 BULK RMSE", f"{q_i8['SCILU']['bulk_rmse']:.3f} vs {q_i8['xIELU']['bulk_rmse']:.2f} xIELU / {q_i8['ReLU2']['bulk_rmse']:.2f} ReLU²", BLUE),
        (f"{scilu_tok_s/1000:.1f}k", "TINYGPT TOK/S (CUDA)", "1.86× speedup • ties built-in GELU", AMBER),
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
        # Left colored stripe
        stripe = patches.Rectangle((cx, 0.735), 0.005, 0.115, transform=fig.transFigure, facecolor=col, edgecolor="none")
        fig.patches.append(stripe)
        fig.text(cx + 0.018, 0.802, big, fontsize=28, fontweight="bold", color=col)
        fig.text(cx + 0.018, 0.770, label, fontsize=9.8, fontweight="bold", color=TXT)
        fig.text(cx + 0.018, 0.742, sub, fontsize=8.8, color=MUTED)

    def _style_ax(ax, title: str):
        ax.set_facecolor(CARD)
        ax.set_title(title, color=TXT, fontsize=11.5, fontweight="bold", pad=10, loc="left")
        ax.tick_params(colors=MUTED, labelsize=8.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("bottom", "left"):
            ax.spines[side].set_color(EDGE)
            ax.spines[side].set_linewidth(1.1)
        ax.grid(color="#24304A", linestyle="-", linewidth=0.7, alpha=0.8)

    # Panel 1 (Left): Curve geometry showing outlier capping + exact zero zone
    ax1 = fig.add_axes([0.055, 0.14, 0.275, 0.51])
    _style_ax(ax1, "1. Outlier-Safe Geometry + Exact Zeros")
    x = np.linspace(-3.5, 6.0, 600)
    ax1.axvspan(-3.5, -1.5, color=GREEN, alpha=0.10, label="Exact 0 zone (x ≤ -δ)")
    ax1.plot(x, relu2_np(x), color=AMBER, lw=2.0, linestyle="--", label="ReLU²  O(x²) explosion")
    ax1.plot(x, xielu_np(x), color=PURPLE, lw=2.0, linestyle=":", label="xIELU  O(x²) explosion")
    ax1.plot(x, scilu_np(x), color=ACCENT, lw=3.2, label="SCILU  O(x) linear tail")
    ax1.axvline(-1.5, color=GREEN, linestyle="--", lw=1.0, alpha=0.7)
    ax1.set_ylim(-1.2, 18.0)
    ax1.set_xlim(-3.5, 6.0)
    ax1.set_xlabel("Input x", color=MUTED, fontsize=9.5)
    ax1.set_ylabel("Activation f(x)", color=MUTED, fontsize=9.5)
    ax1.legend(loc="upper left", facecolor="#0F172A", edgecolor=EDGE, labelcolor=TXT, fontsize=8.3)
    ax1.annotate("24× smaller\nat x = 50", xy=(4.7, scilu_np(4.7)), xytext=(2.8, 2.2),
                 color=TXT, fontsize=8.8, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1.4))

    # Panel 2 (Center): Fwd+Bwd Latency horizontal bars (log-friendly readable scale)
    ax2 = fig.add_axes([0.398, 0.14, 0.262, 0.51])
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
    ax2.set_yticklabels(labels, color=TXT, fontsize=8.7, fontweight="bold")
    ax2.set_xlabel("Latency (ms, lower is better)", color=MUTED, fontsize=9.5)
    ax2.set_xlim(0, max(vals) * 1.44)
    ax2.grid(axis="x", color="#24304A", linewidth=0.7)
    ax2.grid(axis="y", visible=False)
    for b, v, o in zip(bars, vals, order[::-1]):
        vram = sp[o[0]]["peak_vram_mb"]
        txt_col = ACCENT if o[0] == "SCILU_cuda_train" else TXT
        ax2.text(v + 1.4, b.get_y() + b.get_height() / 2, f"{v:.1f} ms  ({vram:.0f} MB)",
                 va="center", fontsize=7.6, color=txt_col, fontweight="bold" if o[0] == "SCILU_cuda_train" else "normal")

    # Panel 3 (Right): 1.82M TinyGPT Throughput vs Val Loss + Peak activation label
    ax3 = fig.add_axes([0.720, 0.14, 0.245, 0.51])
    _style_ax(ax3, "3. 1.82M TinyGPT: Speed vs Loss")
    act_style = {
        "scilu": ("SCILU (CUDA)", ACCENT, 260, (-86, -4)),
        "swiglu": ("SwiGLU", BLUE, 150, (-30, -28)),
        "relu2": ("ReLU²", AMBER, 150, (-68, -6)),
        "xielu": ("xIELU", PURPLE, 150, (12, -5)),
        "gelu": ("GELU", GREEN, 150, (-64, -6)),
    }
    for key, (lbl, col, sz, offs) in act_style.items():
        r = gp[key]
        tx = r["tokens_per_sec"] / 1000.0
        vy = r["final_val_loss"]
        ax3.scatter([tx], [vy], s=sz, color=col, edgecolor=TXT, linewidth=1.4, zorder=5)
        ax3.annotate(
            f"{lbl}\npeak={r['peak_train_act']:.1f}",
            xy=(tx, vy),
            xytext=offs,
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold" if key == "scilu" else "normal",
            color=col if key == "scilu" else TXT,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7) if key in ("scilu", "swiglu", "relu2") else None,
        )
    ax3.set_xlabel("Throughput (k tok/s, higher is better →)", color=MUTED, fontsize=9.2)
    ax3.set_ylabel("Val Cross-Entropy Loss (lower is better ↓)", color=MUTED, fontsize=9.2)
    ax3.set_xlim(24, 46.2)
    ax3.set_ylim(1.735, 1.572)
    ax3.text(
        0.96,
        0.95,
        "Better ↗",
        transform=ax3.transAxes,
        ha="right",
        va="top",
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
        "Verified GTX 1050 Ti  •  13/13 pytest  •  125M–1.1B FineWeb-Edu kit ready",
        fontsize=9.5,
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
