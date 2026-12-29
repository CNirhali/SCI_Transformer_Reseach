"""Heavy-tailed INT8, FP8-E4M3, and MXFP4 quantization benchmark."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from scilu.numpy_ref import NUMPY_ACTIVATIONS
from scilu.quantization import (
    quantization_metrics,
    quantize_fp8_e4m3_sim,
    quantize_int8_per_channel,
    quantize_int8_per_tensor,
    quantize_mxfp4_sim,
)


def run_quantization_benchmark(
    out_json_dir: Path | None = None,
    out_csv_dir: Path | None = None,
    seed: int = 42,
    n_tokens: int = 2048,
    dim: int = 128,
    outlier_frac: float = 0.005,
    outlier_std: float = 12.0,
) -> dict:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n_tokens, dim))
    outlier_mask = rng.random((n_tokens, dim)) < outlier_frac
    x[outlier_mask] = rng.normal(loc=0.0, scale=outlier_std, size=int(outlier_mask.sum()))

    quantizers = {
        "INT8_per_tensor": quantize_int8_per_tensor,
        "INT8_per_channel": lambda a: quantize_int8_per_channel(a, axis=-1),
        "FP8_E4M3": quantize_fp8_e4m3_sim,
        "MXFP4_b32": lambda a: quantize_mxfp4_sim(a, block_size=32),
    }

    rows = []
    for act_name, (fn, _) in NUMPY_ACTIVATIONS.items():
        y = fn(x)
        for q_name, q_fn in quantizers.items():
            yq = q_fn(y)
            m = quantization_metrics(y, yq, outlier_mask)
            rows.append({"activation": act_name, "quantizer": q_name, **m})

    # Outlier sweep for INT8_per_tensor: bulk RMSE vs outlier magnitude
    outlier_stds = [3.0, 6.0, 10.0, 15.0, 20.0, 30.0]
    sweep_rows = []
    focus_acts = ["GELU", "SiLU", "ReLU2", "TeLU", "xIELU", "SCILU"]
    for ostd in outlier_stds:
        xs = rng.standard_normal((1024, dim))
        om = rng.random((1024, dim)) < outlier_frac
        xs[om] = rng.normal(loc=0.0, scale=ostd, size=int(om.sum()))
        for act_name in focus_acts:
            y = NUMPY_ACTIVATIONS[act_name][0](xs)
            yq = quantize_int8_per_tensor(y)
            m = quantization_metrics(y, yq, om)
            sweep_rows.append(
                {
                    "outlier_std": ostd,
                    "activation": act_name,
                    "bulk_rmse": m["bulk_rmse"],
                    "bulk_crushed_to_zero_pct": m["bulk_crushed_to_zero_pct"],
                    "snr_db": m["snr_db"],
                    "crest_factor": m["crest_factor"],
                }
            )

    results = {
        "seed": seed,
        "shape": [n_tokens, dim],
        "outlier_frac": outlier_frac,
        "outlier_std": outlier_std,
        "rows": rows,
        "outlier_std_sweep": sweep_rows,
    }

    if out_json_dir is not None:
        out_json_dir.mkdir(parents=True, exist_ok=True)
        (out_json_dir / "quantization_benchmark.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    if out_csv_dir is not None:
        out_csv_dir.mkdir(parents=True, exist_ok=True)
        with (out_csv_dir / "quantization_benchmark.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    return results


if __name__ == "__main__":
    res = run_quantization_benchmark(Path("results/json"), Path("results/csv"))
    print("=== INT8 per-tensor ===")
    for r in res["rows"]:
        if r["quantizer"] == "INT8_per_tensor":
            print(
                f"{r['activation']:9s} | SNR={r['snr_db']:6.2f} dB | bulk_RMSE={r['bulk_rmse']:.4f} "
                f"| crushed={r['bulk_crushed_to_zero_pct']:6.2f}% | crest={r['crest_factor']:6.2f}x"
            )
