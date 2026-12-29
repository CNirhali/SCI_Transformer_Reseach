# SCILU: Sparse Capped Integral Linear Unit

End-to-end research codebase, reproducible benchmark suite, GPU FineWeb-Edu ablation harness, and double-blind TMLR paper scaffold for **SCILU** — a globally $C^1$-smooth, transcendental-free Transformer activation function designed to unify expressivity near zero, exact-zero sparsity, and outlier-safe linear tails for INT8/FP8/MXFP4 quantization.

## Mathematical Formulation

$$
\operatorname{SCILU}(x) = \begin{cases}
\dfrac{\alpha_p \tau x^2}{\tau + x} + \alpha_n x, & x > 0 \\
\alpha_n x \left(1 + \dfrac{x}{\delta}\right)^2, & -\delta < x \le 0 \\
0, & x \le -\delta
\end{cases}
$$

Default parameters (per layer, stored in inverse-softplus space with **weight decay disabled**):
`alpha_p=0.5`, `alpha_n=0.25`, `tau=4.0`, `delta=1.5` (exact global Lipschitz constant `L = alpha_p * tau + alpha_n = 2.25`).

> **Note**: Unlike naive softplus wrapping where initializing raw parameters directly to `(0.5, 0.25)` silently shifts effective values to `(0.974, 0.826)`, `scilu.SCILU` initializes *all four* scalars in inverse-softplus space so `F.softplus(raw_param)` equals the exact intended value.

## Project Layout

- `scilu/` — Installable PyTorch/NumPy package:
  - `activations.py`: `SCILU` (exact closed-form analytic autograd + functional path), `XIELU`, `TeLU`, `ReLUSquared`, `S4`, `get_param_groups_no_wd`
  - `numpy_ref.py`: Pure NumPy references & analytical derivatives
  - `triton_kernel.py`: Fused Triton forward/backward kernel with automatic PyTorch fallback
  - `quantization.py`: Symmetric INT8 (per-tensor & per-channel), FP8-E4M3FN, and MXFP4 (E2M1 block-32) emulators
  - `model.py`: Llama-style Transformer (`RMSNorm`, RoPE, causal SDPA, parameter-matched 2-matrix MLP vs 3-matrix GLU) with `tiny-cpu`, `small-cpu`, `125m`, `350m`, `1.1b` presets
  - `peft.py`: Activation-space PEFT (freeze backbone weights, tune only SCILU's 4 scalars per layer)
- `benchmarks/` — Formal math audit, activation/sparsity/ablation sweeps, quantization study, 3-seed RMSNorm-MLP training, activation-space PEFT, parameter-matched TinyGPT LM ablation, and figure generator
- `experiments/` — GPU scale-up kit: streaming FineWeb-Edu DDP/bf16 trainer (`train_fineweb_ablation.py`), fwd+bwd speed benchmark (`bench_triton_speed.py`), and `run_all_ablations.sh`
- `tests/` — Pytest suite (float64 `gradcheck`, math continuity, parameter matching, quantization invariants, PEFT freezing, Triton fallback parity)
- `tmlr_paper/` — Double-blind TMLR LaTeX paper (`scilu_tmlr.tex`, auto-generated `generated_tables.tex`, `refs.bib`, `TMLR_SUBMISSION_CHECKLIST.md`)
- `run_e2e.py` — One-command end-to-end orchestrator generating `results/REPORT.md`, `results/SCILU_Research_Report.pdf`, CSVs, JSONs, and figures

## Quick Start

```bash
# Run the complete end-to-end pipeline (tests -> benchmarks -> TinyGPT -> figures -> reports)
python run_e2e.py

# Run only unit tests
pytest

# Smoke-test the FineWeb-Edu DDP harness locally (synthetic tokens)
python experiments/train_fineweb_ablation.py --preset tiny-cpu --activation scilu --max-steps 5 --synthetic

# Scale up on GPU cluster (125M / 350M / 1.1B)
PRESET=125m MAX_STEPS=5000 NGPU=8 bash experiments/run_all_ablations.sh
```
