"""Activation profile, sparsity, Lipschitz, and delta/tau sensitivity benchmarks."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from scilu.numpy_ref import NUMPY_ACTIVATIONS, scilu_grad_np, scilu_np


def run_activation_benchmarks(
    out_json_dir: Path | None = None,
    out_csv_dir: Path | None = None,
    seed: int = 42,
    n_samples: int = 200_000,
) -> dict:
    rng = np.random.default_rng(seed)
    x_norm = rng.standard_normal(n_samples)
    # Heavy-tailed distribution: 99.5% N(0,1), 0.5% outliers ~ N(0, 12^2)
    outlier_mask = rng.random(n_samples) < 0.005
    x_ht = x_norm.copy()
    x_ht[outlier_mask] = rng.normal(loc=0.0, scale=12.0, size=int(outlier_mask.sum()))
    x_grid = np.linspace(-10.0, 10.0, 20001)

    rows = []
    for name, (fn, gfn) in NUMPY_ACTIVATIONS.items():
        y_norm = fn(x_norm)
        y_ht = fn(x_ht)
        g_grid = gfn(x_grid)
        rms_ht = float(np.sqrt(max(np.mean(y_ht ** 2), 1e-30)))
        crest = float(np.max(np.abs(y_ht)) / rms_ht)

        row = {
            "activation": name,
            "f_10": float(fn(np.array(10.0))),
            "f_50": float(fn(np.array(50.0))),
            "f_neg3": float(fn(np.array(-3.0))),
            "max_abs_grad_m10_10": float(np.max(np.abs(g_grid))),
            "exact_zero_pct": float(100.0 * np.mean(y_norm == 0.0)),
            "near_zero_pct": float(100.0 * np.mean(np.abs(y_norm) < 0.05)),
            "crest_factor_ht": crest,
            "peak_ht": float(np.max(np.abs(y_ht))),
            "mean_norm": float(np.mean(y_norm)),
            "std_norm": float(np.std(y_norm)),
        }
        rows.append(row)

    # Delta sparsity sweep (alpha_p=0.5, alpha_n=0.25, tau=4.0)
    deltas = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
    delta_sweep = []
    for d in deltas:
        y = scilu_np(x_norm, alpha_p=0.5, alpha_n=0.25, tau=4.0, delta=d)
        y_ht = scilu_np(x_ht, alpha_p=0.5, alpha_n=0.25, tau=4.0, delta=d)
        rms_ht = float(np.sqrt(max(np.mean(y_ht ** 2), 1e-30)))
        delta_sweep.append(
            {
                "delta": d,
                "exact_zero_pct": float(100.0 * np.mean(y == 0.0)),
                "near_zero_pct": float(100.0 * np.mean(np.abs(y) < 0.05)),
                "neg_lobe_min": float(-(4.0 / 27.0) * 0.25 * d),
                "crest_factor_ht": float(np.max(np.abs(y_ht)) / rms_ht),
            }
        )

    # Tau outlier-capping sweep (alpha_p=0.5, alpha_n=0.25, delta=1.5)
    taus = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    tau_sweep = []
    for t in taus:
        y_ht = scilu_np(x_ht, alpha_p=0.5, alpha_n=0.25, tau=t, delta=1.5)
        rms_ht = float(np.sqrt(max(np.mean(y_ht ** 2), 1e-30)))
        tau_sweep.append(
            {
                "tau": t,
                "f_10": float(scilu_np(10.0, 0.5, 0.25, t, 1.5)),
                "f_50": float(scilu_np(50.0, 0.5, 0.25, t, 1.5)),
                "lipschitz_L": float(0.5 * t + 0.25),
                "crest_factor_ht": float(np.max(np.abs(y_ht)) / rms_ht),
                "max_grad_m10_10": float(np.max(np.abs(scilu_grad_np(x_grid, 0.5, 0.25, t, 1.5)))),
            }
        )

    results = {
        "seed": seed,
        "n_samples": n_samples,
        "summary_table": rows,
        "delta_sweep": delta_sweep,
        "tau_sweep": tau_sweep,
    }

    if out_json_dir is not None:
        out_json_dir.mkdir(parents=True, exist_ok=True)
        (out_json_dir / "activation_benchmarks.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    if out_csv_dir is not None:
        out_csv_dir.mkdir(parents=True, exist_ok=True)
        with (out_csv_dir / "activation_summary.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        with (out_csv_dir / "delta_sweep.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(delta_sweep[0].keys()))
            writer.writeheader()
            writer.writerows(delta_sweep)
        with (out_csv_dir / "tau_sweep.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(tau_sweep[0].keys()))
            writer.writeheader()
            writer.writerows(tau_sweep)

    return results


if __name__ == "__main__":
    res = run_activation_benchmarks(Path("results/json"), Path("results/csv"))
    for r in res["summary_table"]:
        print(
            f"{r['activation']:9s} | f(10)={r['f_10']:7.2f} | f(50)={r['f_50']:7.2f} "
            f"| max|f'|={r['max_abs_grad_m10_10']:5.2f} | zero={r['exact_zero_pct']:5.1f}% "
            f"| near0={r['near_zero_pct']:5.1f}% | crest={r['crest_factor_ht']:6.2f}x"
        )
