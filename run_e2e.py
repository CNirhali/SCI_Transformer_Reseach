"""Master end-to-end orchestrator for the SCILU research project.

Runs:
    1. pytest unit & gradient test suite
    2. Formal math & zero-transcendental verification
    3. Activation geometry, sparsity, and delta/tau sensitivity sweeps
    4. Heavy-tailed INT8 / FP8-E4M3 / MXFP4 quantization study
    5. 3-seed residual RMSNorm-MLP training benchmark
    6. Activation-space PEFT benchmark (4 scalars/layer vs full fine-tuning)
    7. Parameter-matched TinyGPT autoregressive LM ablation
    8. Forward+backward latency benchmark (CPU or CUDA/Triton)
    9. Publication-quality multi-panel figures
   10. Auto-generated Markdown report, LaTeX tables, and PDF research report
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import torch

from benchmarks.bench_activations import run_activation_benchmarks
from benchmarks.bench_mlp_seeds import run_mlp_benchmark
from benchmarks.bench_peft import run_peft_benchmark
from benchmarks.bench_quantization import run_quantization_benchmark
from benchmarks.bench_tiny_gpt import run_tiny_gpt_ablation
from benchmarks.generate_figures import generate_all_figures
from benchmarks.verify_math import run_math_verification
from experiments.bench_triton_speed import run_speed_benchmark


def _write_markdown_and_latex(
    root: Path,
    math_res: dict,
    act_res: dict,
    quant_res: dict,
    mlp_res: dict,
    peft_res: dict,
    gpt_res: dict,
    speed_res: dict,
    figs: list[str],
    pytest_ok: bool,
    total_sec: float,
) -> tuple[Path, Path]:
    results_dir = root / "results"
    md_lines = [
        "# SCILU End-to-End Research Report",
        "",
        f"- **Status**: {'ALL CHECKS PASSED' if (pytest_ok and math_res['all_checks_passed']) else 'SEE WARNINGS'}",
        f"- **Total runtime**: {total_sec:.1f} s",
        f"- **Device**: `{gpt_res['device']}` (`{speed_res.get('device_name', 'cpu')}`) | **Fused CUDA kernel**: `{speed_res.get('cuda_kernel_available', False)}` | **Triton**: `{speed_res['triton_available']}`",
        f"- **LM Corpus**: `{gpt_res['corpus']}` ({gpt_res['corpus_bytes']:,} bytes) | **Config**: `d={gpt_res['config']['d_model']}, L={gpt_res['config']['n_layers']}, H={gpt_res['config']['n_heads']}, T={gpt_res['config']['seq_len']}, B={gpt_res['config']['batch_size']}, steps={gpt_res['config']['steps']}`",
        "",
        "## 1. Formal Mathematical Verification",
        "",
        "| Check | Result |",
        "|---|---|",
        f"| Seam `x=0`: `|f+ - f-|` / `|f'+ - f'-|` | `{math_res['seam_x0']['f_jump']:.2e}` / `{math_res['seam_x0']['grad_jump']:.2e}` |",
        f"| Seam `x=-δ`: `|f+ - f-|` / `|f'+ - f'-|` | `{math_res['seam_x_neg_delta']['f_jump']:.2e}` / `{math_res['seam_x_neg_delta']['grad_jump']:.2e}` |",
        f"| Analytical vs finite-diff grad max error | `{math_res['gradient_verification']['max_abs_error_vs_fd']:.2e}` |",
        f"| Global Lipschitz bound `L = α_p τ + α_n` | `{math_res['lipschitz']['theoretical_L']:.4f}` (empirical max `{math_res['lipschitz']['empirical_sup_grad']:.4f}`, holds={math_res['lipschitz']['bound_holds']}) |",
        f"| Negative lobe min at `x = -δ/3` | `{math_res['negative_lobe']['y_min_eval']:.6f}` (theory `{math_res['negative_lobe']['y_min_theory']:.6f}`) |",
        f"| Exact-zero region max `|f(x)|` for `x ≤ -δ` | `{math_res['exact_zero_region_max_abs']:.1e}` |",
        f"| C² condition at `x=0` (`α_p δ = 2 α_n`) | Jump `{math_res['c2_analysis']['c2_jump_at_0']:.4f}` (exact C² when `α_p={math_res['c2_analysis']['c2_matching_alpha_p']:.4f}`) |",
        f"| Zero-transcendental AST audit | `{math_res['transcendental_audit']['is_transcendental_free']}` (forbidden found: `{math_res['transcendental_audit']['forbidden_calls_found']}`) |",
        "",
        "## 2. Activation Profile & Sparsity (N(0,1), heavy-tailed 0.5% outliers)",
        "",
        "| Activation | f(10) | f(50) | f(-3) | Max |f'| on [-10,10] | Exact Zero % | |f|<0.05 % | Crest Factor (HT) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in act_res["summary_table"]:
        md_lines.append(
            f"| {r['activation']} | {r['f_10']:.2f} | {r['f_50']:.2f} | {r['f_neg3']:.3f} | "
            f"{r['max_abs_grad_m10_10']:.2f} | {r['exact_zero_pct']:.1f}% | {r['near_zero_pct']:.1f}% | {r['crest_factor_ht']:.2f}× |"
        )

    md_lines += [
        "",
        "## 3. Heavy-Tailed Quantization Study (INT8 per-tensor & MXFP4 block-32)",
        "",
        "| Activation | INT8 SNR (dB) | INT8 Bulk RMSE | INT8 Crushed % | FP8 Bulk RMSE | MXFP4 SNR (dB) | MXFP4 Bulk RMSE |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    q_idx = {(r["activation"], r["quantizer"]): r for r in quant_res["rows"]}
    for r in act_res["summary_table"]:
        a = r["activation"]
        i8 = q_idx[(a, "INT8_per_tensor")]
        f8 = q_idx[(a, "FP8_E4M3")]
        m4 = q_idx[(a, "MXFP4_b32")]
        md_lines.append(
            f"| {a} | {i8['snr_db']:.2f} | {i8['bulk_rmse']:.4f} | {i8['bulk_crushed_to_zero_pct']:.2f}% | "
            f"{f8['bulk_rmse']:.5f} | {m4['snr_db']:.2f} | {m4['bulk_rmse']:.4f} |"
        )

    md_lines += [
        "",
        "## 4. 3-Seed Residual RMSNorm-MLP Training (with 1% outlier spikes)",
        "",
        "| Activation | Params | Min Val MSE (mean ± std) | Final Val MSE (mean ± std) | Peak |act| | Exact Zero % |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s in sorted(mlp_res["summary"], key=lambda x: x["min_mse_mean"]):
        md_lines.append(
            f"| {s['activation']} | {s['n_params']:,} | {s['min_mse_mean']:.4f} ± {s['min_mse_std']:.4f} | "
            f"{s['final_mse_mean']:.4f} ± {s['final_mse_std']:.4f} | {s['peak_act_mean']:.2f} | {s['exact_zero_pct_mean']:.1f}% |"
        )

    md_lines += [
        "",
        "## 5. Activation-Space PEFT (Distribution Shift)",
        "",
        f"- **Zero-shot target MSE**: `{peft_res['zero_shot_mse']:.4f}`",
        f"- **SCILU Activation-Space PEFT**: `{peft_res['peft']['final_mse']:.4f}` using **{peft_res['peft']['trainable_params']}** trainable params ({peft_res['peft']['trainable_pct']:.4f}% of model, **{peft_res['param_compression_ratio']:.0f}×** fewer than full FT)",
        f"- **Full Fine-Tuning**: `{peft_res['full_ft']['final_mse']:.4f}` using **{peft_res['full_ft']['trainable_params']:,}** trainable params",
        f"- **Recovery of Full-FT gain**: **{peft_res['recovery_of_full_ft_gain_pct']:.1f}%**",
        "",
        "## 6. Parameter-Matched TinyGPT Autoregressive LM Ablation",
        "",
        "| Activation | GLU? | MLP Hidden | Params | Final Val Loss | Val PPL | Peak |act| | Exact Zero % | Near Zero % | tok/s |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(gpt_res["summary"], key=lambda x: x["final_val_loss"]):
        md_lines.append(
            f"| {r['activation']} | {r['is_glu']} | {r['mlp_hidden_dim']} | {r['n_params']:,} | "
            f"{r['final_val_loss']:.4f} | {r['final_val_ppl']:.2f} | {r['peak_train_act']:.2f} | "
            f"{r['val_exact_zero_pct']:.1f}% | {r['val_near_zero_pct']:.1f}% | {r['tokens_per_sec']:.0f} |"
        )

    md_lines += [
        "",
        f"## 7. Fwd+Bwd Operator Speed (`{speed_res['device']}`, `{speed_res.get('device_name', 'cpu')}`, shape `{speed_res['shape']}`)",
        "",
        "| Operator | ms / iter | Est. BW (GB/s) | Peak VRAM (MB) |",
        "|---|---:|---:|---:|",
    ]
    for r in sorted(speed_res["rows"], key=lambda x: x["ms_per_iter"]):
        md_lines.append(
            f"| {r['op']} | {r['ms_per_iter']:.4f} | {r['eff_gb_per_s']:.2f} | {r.get('peak_vram_mb', 0.0):.1f} |"
        )

    md_lines += [
        "",
        "## 8. Figures",
        "",
    ]
    for f in figs:
        name = Path(f).name
        md_lines.append(f"![{name}](figures/{name})")

    md_lines += [
        "",
        "## 9. Important Note on Scope & Next Steps",
        "",
        f"These numbers are verified end-to-end on `{gpt_res['device']}` (`{speed_res.get('device_name', 'cpu')}`). Before peer-reviewed submission (e.g., TMLR / MLSys / ICLR workshop), run `experiments/train_fineweb_ablation.py` at 125M–1.1B parameters on FineWeb-Edu and `experiments/bench_triton_speed.py` on Linux/CUDA with Triton enabled.",
    ]

    md_path = results_dir / "REPORT.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Also emit LaTeX tables consumed by tmlr_paper/scilu_tmlr.tex
    tex_lines = [
        "% Auto-generated by run_e2e.py — do not edit by hand.",
        "\\begin{table}[h]",
        "\\centering\\small",
        "\\caption{Activation geometry, heavy-tailed INT8 bulk RMSE, and $\\mathcal{N}(0,1)$ sparsity.}",
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "Activation & $f(10)$ & $f(50)$ & Exact Zero \\% & Near Zero \\% & Crest (HT) & INT8 Bulk RMSE \\\\",
        "\\midrule",
    ]
    for r in act_res["summary_table"]:
        a = r["activation"]
        i8 = q_idx[(a, "INT8_per_tensor")]
        tex_lines.append(
            f"{a} & {r['f_10']:.2f} & {r['f_50']:.2f} & {r['exact_zero_pct']:.1f}\\% & "
            f"{r['near_zero_pct']:.1f}\\% & {r['crest_factor_ht']:.2f}$\\times$ & {i8['bulk_rmse']:.4f} \\\\"
        )
    tex_lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
        "\\begin{table}[h]",
        "\\centering\\small",
        f"\\caption{{Parameter-matched TinyGPT ablation ({gpt_res['corpus'].replace('_', ' ')}, {gpt_res['config']['steps']} steps).}}",
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "Activation & Params & Val Loss & Val PPL & Peak $|a|$ & Exact Zero \\% & tok/s \\\\",
        "\\midrule",
    ]
    for r in sorted(gpt_res["summary"], key=lambda x: x["final_val_loss"]):
        tex_lines.append(
            f"{r['activation']} & {r['n_params']:,} & {r['final_val_loss']:.4f} & {r['final_val_ppl']:.2f} & "
            f"{r['peak_train_act']:.2f} & {r['val_exact_zero_pct']:.1f}\\% & {r['tokens_per_sec']:.0f} \\\\"
        )
    tex_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]

    tex_path = root / "tmlr_paper" / "generated_tables.tex"
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    return md_path, tex_path


def _generate_pdf_report(
    pdf_path: Path,
    math_res: dict,
    act_res: dict,
    quant_res: dict,
    mlp_res: dict,
    peft_res: dict,
    gpt_res: dict,
    figs: list[str],
) -> None:
    """Build a clean multi-page PDF research report using Matplotlib PdfPages."""
    with PdfPages(pdf_path) as pdf:
        # Page 1: Title + Executive Summary + Key Tables
        fig = plt.figure(figsize=(8.5, 11))
        fig.patch.set_facecolor("white")
        ax = fig.add_axes([0.07, 0.06, 0.86, 0.88])
        ax.axis("off")

        ax.text(0.0, 0.97, "SCILU: Sparse Capped Integral Linear Unit", fontsize=17, fontweight="bold", va="top")
        ax.text(
            0.0,
            0.935,
            "End-to-End Research Report  |  Globally C¹-Smooth, Transcendental-Free Transformer Activation",
            fontsize=9.5,
            color="#444444",
            va="top",
        )
        ax.plot([0.0, 1.0], [0.915, 0.915], color="#D62728", linewidth=1.8, transform=ax.transAxes)

        q_idx = {(r["activation"], r["quantizer"]): r for r in quant_res["rows"]}
        scilu_i8 = q_idx[("SCILU", "INT8_per_tensor")]
        relu2_i8 = q_idx[("ReLU2", "INT8_per_tensor")]
        xielu_i8 = q_idx[("xIELU", "INT8_per_tensor")]

        best_gpt = min(gpt_res["summary"], key=lambda x: x["final_val_loss"])
        scilu_gpt = next(r for r in gpt_res["summary"] if r["activation"] == "scilu")
        scilu_mlp = next(r for r in mlp_res["summary"] if r["activation"] == "scilu")

        summary_txt = (
            "EXECUTIVE SUMMARY (ALL NUMBERS MEASURED LIVE)\n"
            f"• Mathematical verification: {'PASS' if math_res['all_checks_passed'] else 'FAIL'}  "
            f"(Lipschitz L = {math_res['lipschitz']['theoretical_L']:.2f}, max FD grad err = "
            f"{math_res['gradient_verification']['max_abs_error_vs_fd']:.2e}, zero transcendentals)\n"
            f"• Seam continuity: x=0 (Δf={math_res['seam_x0']['f_jump']:.2e}, Δf'={math_res['seam_x0']['grad_jump']:.2e}), "
            f"x=-δ (Δf={math_res['seam_x_neg_delta']['f_jump']:.2e}, Δf'={math_res['seam_x_neg_delta']['grad_jump']:.2e})\n"
            f"• Heavy-tailed INT8 bulk RMSE: SCILU {scilu_i8['bulk_rmse']:.4f} ({scilu_i8['bulk_crushed_to_zero_pct']:.1f}% crushed) "
            f"vs ReLU² {relu2_i8['bulk_rmse']:.4f} ({relu2_i8['bulk_crushed_to_zero_pct']:.1f}% crushed), "
            f"xIELU {xielu_i8['bulk_rmse']:.4f} ({xielu_i8['bulk_crushed_to_zero_pct']:.1f}% crushed)\n"
            f"• 3-seed RMSNorm-MLP: SCILU min val MSE = {scilu_mlp['min_mse_mean']:.4f} ± {scilu_mlp['min_mse_std']:.4f}, "
            f"peak |a| = {scilu_mlp['peak_act_mean']:.2f}, exact zero = {scilu_mlp['exact_zero_pct_mean']:.1f}%\n"
            f"• Activation-space PEFT: {peft_res['peft']['trainable_params']} params ({peft_res['peft']['trainable_pct']:.4f}%) "
            f"recover {peft_res['recovery_of_full_ft_gain_pct']:.1f}% of full-FT gain\n"
            f"• TinyGPT ({gpt_res['corpus']}): SCILU val loss = {scilu_gpt['final_val_loss']:.4f} (ppl {scilu_gpt['final_val_ppl']:.2f}), "
            f"best overall = {best_gpt['activation']} ({best_gpt['final_val_loss']:.4f})"
        )
        ax.text(0.0, 0.89, summary_txt, fontsize=8.4, va="top", family="monospace", linespacing=1.45,
                bbox=dict(boxstyle="round,pad=0.5", facecolor="#F8F9FA", edgecolor="#CCCCCC"))

        # Table 1: Activation + INT8 summary
        ax.text(0.0, 0.65, "Table 1. Activation Geometry, Sparsity, and Heavy-Tailed INT8 Quantization", fontsize=10, fontweight="bold")
        t1_data = [
            [
                r["activation"],
                f"{r['f_10']:.2f}",
                f"{r['f_50']:.2f}",
                f"{r['exact_zero_pct']:.1f}%",
                f"{r['near_zero_pct']:.1f}%",
                f"{r['crest_factor_ht']:.2f}×",
                f"{q_idx[(r['activation'], 'INT8_per_tensor')]['bulk_rmse']:.4f}",
                f"{q_idx[(r['activation'], 'INT8_per_tensor')]['bulk_crushed_to_zero_pct']:.1f}%",
            ]
            for r in act_res["summary_table"]
        ]
        t1 = ax.table(
            cellText=t1_data,
            colLabels=["Activation", "f(10)", "f(50)", "Zero%", "Near0%", "Crest", "INT8 Bulk", "Crushed%"],
            bbox=[0.0, 0.39, 1.0, 0.24],
            cellLoc="center",
        )
        t1.auto_set_font_size(False)
        t1.set_fontsize(7.8)

        # Table 2: TinyGPT LM ablation
        ax.text(0.0, 0.34, f"Table 2. Parameter-Matched TinyGPT LM Ablation ({gpt_res['corpus']})", fontsize=10, fontweight="bold")
        t2_data = [
            [
                r["activation"],
                f"{r['mlp_hidden_dim']}",
                f"{r['n_params']:,}",
                f"{r['final_val_loss']:.4f}",
                f"{r['final_val_ppl']:.2f}",
                f"{r['peak_train_act']:.2f}",
                f"{r['val_exact_zero_pct']:.1f}%",
                f"{r['tokens_per_sec']:.0f}",
            ]
            for r in sorted(gpt_res["summary"], key=lambda x: x["final_val_loss"])
        ]
        t2 = ax.table(
            cellText=t2_data,
            colLabels=["Activation", "Hidden", "Params", "Val Loss", "PPL", "Peak|a|", "Zero%", "tok/s"],
            bbox=[0.0, 0.10, 1.0, 0.22],
            cellLoc="center",
        )
        t2.auto_set_font_size(False)
        t2.set_fontsize(7.8)

        ax.text(
            0.0,
            0.04,
            "Note: GPU FineWeb-Edu 125M–1.1B pretraining and fused Triton benchmarks are packaged in experiments/ for cluster execution.",
            fontsize=7.6,
            color="#666666",
            style="italic",
        )
        pdf.savefig(fig)
        plt.close(fig)

        # Subsequent pages: embed each generated figure full-width
        for fpath in figs:
            img = plt.imread(fpath)
            fig = plt.figure(figsize=(11, 7.6))
            ax = fig.add_axes([0.02, 0.04, 0.96, 0.92])
            ax.imshow(img)
            ax.axis("off")
            ax.set_title(Path(fpath).stem.replace("_", " ").title(), fontsize=12, fontweight="bold")
            pdf.savefig(fig)
            plt.close(fig)


def main():
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parent
    json_dir = root / "results" / "json"
    csv_dir = root / "results" / "csv"
    fig_dir = root / "results" / "figures"
    json_dir.mkdir(parents=True, exist_ok=True)
    csv_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("=== [1/9] Running pytest suite ===")
    pt = subprocess.run([sys.executable, "-m", "pytest"], cwd=root, check=False)
    pytest_ok = pt.returncode == 0
    if not pytest_ok:
        raise SystemExit(f"pytest failed with exit code {pt.returncode}")

    print("=== [2/9] Running formal mathematical verification ===")
    math_res = run_math_verification(out_dir=json_dir)
    print(f"  all_checks_passed={math_res['all_checks_passed']} | L={math_res['lipschitz']['theoretical_L']:.4f} | max_grad_err={math_res['gradient_verification']['max_abs_error_vs_fd']:.2e}")

    print("=== [3/9] Running activation geometry, sparsity & sensitivity sweeps ===")
    act_res = run_activation_benchmarks(json_dir, csv_dir)

    print("=== [4/9] Running heavy-tailed INT8 / FP8 / MXFP4 quantization study ===")
    quant_res = run_quantization_benchmark(json_dir, csv_dir)

    print("=== [5/9] Running 3-seed residual RMSNorm-MLP training benchmark ===")
    mlp_res = run_mlp_benchmark(json_dir, csv_dir)

    print("=== [6/9] Running activation-space PEFT benchmark ===")
    peft_res = run_peft_benchmark(json_dir)
    print(f"  PEFT recovery of full-FT gain: {peft_res['recovery_of_full_ft_gain_pct']:.1f}% using {peft_res['peft']['trainable_params']} params")

    print("=== [7/9] Running parameter-matched TinyGPT autoregressive LM ablation ===")
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        print(f"  CUDA GPU detected: {gpu_name} — scaling up TinyGPT ablation!")
        gpt_res = run_tiny_gpt_ablation(
            json_dir,
            csv_dir,
            data_dir=root / "data",
            d_model=192,
            n_layers=4,
            n_heads=6,
            seq_len=128,
            batch_size=32,
            steps=600,
            eval_every=60,
            eval_batches=16,
            lr=1e-3,
        )
    else:
        gpt_res = run_tiny_gpt_ablation(json_dir, csv_dir, data_dir=root / "data")

    print("=== [8/9] Running forward+backward operator speed benchmark ===")
    speed_res = run_speed_benchmark(json_dir)

    print("=== [9/9] Generating figures, REPORT.md, LaTeX tables, and PDF report ===")
    figs = generate_all_figures(json_dir, fig_dir)
    total_sec = time.perf_counter() - t0
    md_path, tex_path = _write_markdown_and_latex(
        root, math_res, act_res, quant_res, mlp_res, peft_res, gpt_res, speed_res, figs, pytest_ok, total_sec
    )
    pdf_path = root / "results" / "SCILU_Research_Report.pdf"
    _generate_pdf_report(pdf_path, math_res, act_res, quant_res, mlp_res, peft_res, gpt_res, figs)

    # Save master manifest
    manifest = {
        "pytest_ok": pytest_ok,
        "math_all_passed": math_res["all_checks_passed"],
        "total_runtime_sec": round(total_sec, 2),
        "figures": figs,
        "report_md": str(md_path),
        "report_pdf": str(pdf_path),
        "latex_tables": str(tex_path),
    }
    (json_dir / "e2e_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n=== E2E PIPELINE COMPLETE in {total_sec:.1f}s ===")
    print(f"  Report (MD) : {md_path}")
    print(f"  Report (PDF): {pdf_path}")
    print(f"  LaTeX tables: {tex_path}")
    print(f"  Figures ({len(figs)}): {', '.join(Path(f).name for f in figs)}")


if __name__ == "__main__":
    main()
