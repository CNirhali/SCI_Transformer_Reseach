"""Generate publication-quality multi-panel figures from saved benchmark JSONs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scilu.numpy_ref import NUMPY_ACTIVATIONS

PALETTE = {
    "SCILU": "#D62728",
    "scilu": "#D62728",
    "SwiGLU": "#1F77B4",
    "swiglu": "#1F77B4",
    "xIELU": "#9467BD",
    "xielu": "#9467BD",
    "ReLU2": "#FF7F0E",
    "relu2": "#FF7F0E",
    "GELU": "#2CA02C",
    "gelu": "#2CA02C",
    "SiLU": "#17BECF",
    "silu": "#17BECF",
    "TeLU": "#8C564B",
    "telu": "#8C564B",
    "S4 (k=5)": "#7F7F7F",
    "s4": "#7F7F7F",
}


def _style():
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 160,
        }
    )


def generate_all_figures(json_dir: Path = Path("results/json"), fig_dir: Path = Path("results/figures")) -> list[str]:
    _style()
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # Figure 1: Core SCILU comparison (curves, derivatives, heavy-tail INT8 bulk RMSE, sparsity)
    quant = json.loads((json_dir / "quantization_benchmark.json").read_text(encoding="utf-8"))
    acts = json.loads((json_dir / "activation_benchmarks.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.6))
    x = np.linspace(-4.0, 6.0, 1200)
    for name in ["GELU", "SiLU", "ReLU2", "TeLU", "xIELU", "S4 (k=5)", "SCILU"]:
        fn, gfn = NUMPY_ACTIVATIONS[name]
        lw = 2.6 if name == "SCILU" else 1.4
        alpha = 1.0 if name == "SCILU" else 0.85
        axes[0, 0].plot(x, fn(x), label=name, color=PALETTE[name], linewidth=lw, alpha=alpha)
        axes[0, 1].plot(x, gfn(x), label=name, color=PALETTE[name], linewidth=lw, alpha=alpha)

    axes[0, 0].set_title("(a) Activation Curves f(x)")
    axes[0, 0].set_xlabel("x")
    axes[0, 0].set_ylabel("f(x)")
    axes[0, 0].set_ylim(-1.2, 16.0)
    axes[0, 0].axvline(-1.5, color="#D62728", linestyle=":", linewidth=1.0, alpha=0.6)
    axes[0, 0].legend(fontsize=8, ncol=2, loc="upper left")

    axes[0, 1].set_title("(b) Exact Derivatives f'(x) (Lipschitz Bound L=2.25)")
    axes[0, 1].set_xlabel("x")
    axes[0, 1].set_ylabel("f'(x)")
    axes[0, 1].set_ylim(-0.6, 10.5)
    axes[0, 1].axhline(2.25, color="#D62728", linestyle="--", linewidth=1.0, alpha=0.6, label="SCILU L=2.25")
    axes[0, 1].legend(fontsize=8, ncol=2, loc="upper left")

    # Panel (c): INT8 per-tensor Bulk RMSE on heavy-tailed distribution
    int8_rows = [r for r in quant["rows"] if r["quantizer"] == "INT8_per_tensor" and r["activation"] != "S4 (k=5)"]
    int8_rows.sort(key=lambda r: r["bulk_rmse"])
    labels = [r["activation"] for r in int8_rows]
    vals = [r["bulk_rmse"] for r in int8_rows]
    colors = [PALETTE.get(n, "#555555") for n in labels]
    bars = axes[1, 0].bar(labels, vals, color=colors, edgecolor="black", linewidth=0.5)
    for b, r in zip(bars, int8_rows):
        axes[1, 0].text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.015,
            f"{r['bulk_rmse']:.3f}\n({r['bulk_crushed_to_zero_pct']:.0f}% zeroed)",
            ha="center",
            va="bottom",
            fontsize=7.2,
        )
    axes[1, 0].set_title("(c) Heavy-Tailed INT8 Bulk RMSE (Lower is Better)")
    axes[1, 0].set_ylabel("Bulk RMSE (normal tokens)")
    axes[1, 0].set_ylim(0, max(vals) * 1.28)

    # Panel (d): Sparsity on N(0,1)
    sp_rows = acts["summary_table"]
    sp_labels = [r["activation"] for r in sp_rows]
    ex_z = [r["exact_zero_pct"] for r in sp_rows]
    nr_z = [r["near_zero_pct"] for r in sp_rows]
    idx = np.arange(len(sp_labels))
    w = 0.38
    axes[1, 1].bar(idx - w / 2, ex_z, width=w, label="Exact Zero (f=0)", color="#D62728", alpha=0.9)
    axes[1, 1].bar(idx + w / 2, nr_z, width=w, label="Near Zero (|f|<0.05)", color="#4C78A8", alpha=0.85)
    axes[1, 1].set_xticks(idx)
    axes[1, 1].set_xticklabels(sp_labels, rotation=18, fontsize=8.5)
    axes[1, 1].set_ylabel("Percent of N(0,1) Activations (%)")
    axes[1, 1].set_title("(d) Exact & Near-Zero Sparsity on N(0,1)")
    axes[1, 1].legend(fontsize=8)

    fig.suptitle("SCILU: Geometry, Gradients, Heavy-Tailed Quantization, and Sparsity", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p1 = fig_dir / "scilu_overview_benchmark.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(str(p1))

    # Figure 2: Quantization outlier sweep + Delta/Tau ablations
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    sweep = quant["outlier_std_sweep"]
    for name in ["GELU", "SiLU", "ReLU2", "xIELU", "SCILU"]:
        pts = [r for r in sweep if r["activation"] == name]
        axes[0].plot(
            [p["outlier_std"] for p in pts],
            [p["bulk_rmse"] for p in pts],
            marker="o",
            linewidth=2.4 if name == "SCILU" else 1.4,
            color=PALETTE[name],
            label=name,
        )
    axes[0].set_title("(a) INT8 Bulk RMSE vs. Outlier Scale")
    axes[0].set_xlabel("Outlier std (0.5% of tokens)")
    axes[0].set_ylabel("Bulk RMSE")
    axes[0].set_yscale("log")
    axes[0].legend(fontsize=8)

    ds = acts["delta_sweep"]
    ax_d = axes[1]
    ax_d.plot([r["delta"] for r in ds], [r["exact_zero_pct"] for r in ds], "o-", color="#D62728", lw=2, label="Exact Zero %")
    ax_d.plot([r["delta"] for r in ds], [r["near_zero_pct"] for r in ds], "s--", color="#1F77B4", lw=1.8, label="Near Zero %")
    ax_d.set_title("(b) Sparsity Cutoff δ Ablation")
    ax_d.set_xlabel("Sparsity cutoff δ")
    ax_d.set_ylabel("Sparsity on N(0,1) (%)")
    ax_d.legend(fontsize=8)

    ts = acts["tau_sweep"]
    axes[2].plot([r["tau"] for r in ts], [r["f_50"] for r in ts], "o-", color="#D62728", lw=2, label="f(50) outlier output")
    axes[2].axhline(2500.0, color="#FF7F0E", linestyle="--", lw=1.2, label="ReLU² f(50)=2500")
    axes[2].axhline(2025.0, color="#9467BD", linestyle=":", lw=1.2, label="xIELU f(50)=2025")
    axes[2].set_title("(c) Tail Cap τ Ablation (f(50))")
    axes[2].set_xlabel("Transition scale τ")
    axes[2].set_ylabel("Output at x = 50 (log scale)")
    axes[2].set_yscale("log")
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    p2 = fig_dir / "scilu_ablations.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(str(p2))

    # Figure 3: 3-seed RMSNorm-MLP training + Peak Activation
    mlp = json.loads((json_dir / "mlp_seeds_benchmark.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    es = mlp["eval_steps"]
    for name, c in mlp["curves"].items():
        m = np.array(c["mean"])
        s = np.array(c["std"])
        lw = 2.6 if name == "scilu" else 1.3
        axes[0].plot(es, m, label=name, color=PALETTE.get(name, "#555"), lw=lw)
        if name in ("scilu", "relu2", "swiglu", "xielu"):
            axes[0].fill_between(es, m - s, m + s, color=PALETTE.get(name, "#555"), alpha=0.12)
    axes[0].set_title("(a) 3-Seed Residual RMSNorm-MLP Val MSE")
    axes[0].set_xlabel("Training Step")
    axes[0].set_ylabel("Validation MSE (mean ± std)")
    axes[0].legend(fontsize=8, ncol=2)

    msum = sorted(mlp["summary"], key=lambda r: r["peak_act_mean"])
    names = [r["activation"] for r in msum]
    peaks = [r["peak_act_mean"] for r in msum]
    axes[1].bar(names, peaks, color=[PALETTE.get(n, "#555") for n in names], edgecolor="black", linewidth=0.5)
    for i, v in enumerate(peaks):
        axes[1].text(i, v + 0.25, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    axes[1].set_title("(b) Peak Training Activation Magnitude")
    axes[1].set_ylabel("Max |activation| during training")
    axes[1].tick_params(axis="x", rotation=18)

    fig.tight_layout()
    p3 = fig_dir / "mlp_seeds_training.png"
    fig.savefig(p3)
    plt.close(fig)
    saved.append(str(p3))

    # Figure 4: Token-matched TinyGPT LM Ablation
    gpt_path = json_dir / "tiny_gpt_ablation.json"
    if gpt_path.exists():
        gpt = json.loads(gpt_path.read_text(encoding="utf-8"))
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
        for name, hist in gpt["histories"].items():
            lw = 2.6 if name == "scilu" else 1.5
            axes[0].plot(
                hist["eval_steps"],
                hist["val_losses"],
                marker="o",
                markersize=4,
                lw=lw,
                color=PALETTE.get(name, "#555"),
                label=name,
            )
        axes[0].set_title(f"(a) Parameter-Matched TinyGPT ({gpt['corpus']})")
        axes[0].set_xlabel("Training Step")
        axes[0].set_ylabel("Validation Cross-Entropy Loss")
        axes[0].legend(fontsize=8)

        gsum = gpt["summary"]
        gn = [r["activation"] for r in gsum]
        gp = [r["peak_train_act"] for r in gsum]
        gez = [r["val_exact_zero_pct"] for r in gsum]
        xidx = np.arange(len(gn))
        ax2 = axes[1].twinx()
        b1 = axes[1].bar(xidx - 0.19, gp, width=0.38, color="#4C78A8", label="Peak |act| (train)")
        b2 = ax2.bar(xidx + 0.19, gez, width=0.38, color="#D62728", alpha=0.85, label="Exact Zero % (val)")
        axes[1].set_xticks(xidx)
        axes[1].set_xticklabels(gn)
        axes[1].set_ylabel("Peak |activation|", color="#4C78A8")
        ax2.set_ylabel("Exact-Zero Sparsity (%)", color="#D62728")
        axes[1].set_title("(b) LM Activation Peaks vs. Exact-Zero Sparsity")
        lines = [b1, b2]
        axes[1].legend(lines, [l.get_label() for l in lines], fontsize=8, loc="upper left")

        fig.tight_layout()
        p4 = fig_dir / "tiny_gpt_ablation.png"
        fig.savefig(p4)
        plt.close(fig)
        saved.append(str(p4))

    return saved


if __name__ == "__main__":
    print("Generated figures:", generate_all_figures())
