# SCILU End-to-End Research Report

- **Status**: ALL CHECKS PASSED
- **Total runtime**: 473.2 s
- **Device**: `cuda` (`NVIDIA GeForce GTX 1050 Ti`) | **Fused CUDA kernel**: `True` | **Triton**: `False`
- **LM Corpus**: `tinyshakespeare` (1,115,394 bytes) | **Config**: `d=192, L=4, H=6, T=128, B=32, steps=600`

## 1. Formal Mathematical Verification

| Check | Result |
|---|---|
| Seam `x=0`: `|f+ - f-|` / `|f'+ - f'-|` | `5.00e-09` / `1.67e-08` |
| Seam `x=-δ`: `|f+ - f-|` / `|f'+ - f'-|` | `1.67e-17` / `3.33e-09` |
| Analytical vs finite-diff grad max error | `4.98e-09` |
| Global Lipschitz bound `L = α_p τ + α_n` | `2.2500` (empirical max `2.2500`, holds=True) |
| Negative lobe min at `x = -δ/3` | `-0.055556` (theory `-0.055556`) |
| Exact-zero region max `|f(x)|` for `x ≤ -δ` | `0.0e+00` |
| C² condition at `x=0` (`α_p δ = 2 α_n`) | Jump `0.3333` (exact C² when `α_p=0.3333`) |
| Zero-transcendental AST audit | `True` (forbidden found: `[]`) |

## 2. Activation Profile & Sparsity (N(0,1), heavy-tailed 0.5% outliers)

| Activation | f(10) | f(50) | f(-3) | Max |f'| on [-10,10] | Exact Zero % | |f|<0.05 % | Crest Factor (HT) |
|---|---:|---:|---:|---:|---:|---:|---:|
| GELU | 10.00 | 50.00 | -0.004 | 1.13 | 0.0% | 10.7% | 54.96× |
| SiLU | 10.00 | 50.00 | -0.142 | 1.10 | 0.0% | 8.0% | 57.69× |
| ReLU2 | 100.00 | 2500.00 | 0.000 | 20.00 | 50.1% | 58.9% | 185.33× |
| TeLU | 10.00 | 50.00 | -0.149 | 1.06 | 0.0% | 5.3% | 51.56× |
| xIELU | 85.00 | 2025.00 | 0.140 | 16.50 | 0.0% | 8.8% | 182.23× |
| S4 (k=5) | 0.91 | 0.98 | 0.047 | 0.33 | 0.0% | 0.2% | 2.64× |
| SCILU | 16.79 | 105.09 | -0.000 | 2.09 | 6.8% | 43.4% | 82.47× |

## 3. Heavy-Tailed Quantization Study (INT8 per-tensor & MXFP4 block-32)

| Activation | INT8 SNR (dB) | INT8 Bulk RMSE | INT8 Crushed % | FP8 Bulk RMSE | MXFP4 SNR (dB) | MXFP4 Bulk RMSE |
|---|---:|---:|---:|---:|---:|---:|
| GELU | 17.81 | 0.1138 | 61.25% | 0.01724 | 16.48 | 0.1067 |
| SiLU | 18.26 | 0.1031 | 29.44% | 0.01579 | 16.50 | 0.0987 |
| ReLU2 | 20.44 | 1.1640 | 99.41% | 0.03277 | 16.84 | 0.2785 |
| TeLU | 20.40 | 0.0899 | 19.08% | 0.01907 | 16.57 | 0.1153 |
| xIELU | 18.38 | 1.2196 | 99.32% | 0.03522 | 17.60 | 0.3095 |
| S4 (k=5) | 44.39 | 0.0022 | 0.00% | 0.01003 | 18.28 | 0.0447 |
| SCILU | 18.97 | 0.1409 | 73.13% | 0.01543 | 16.72 | 0.1081 |

## 4. 3-Seed Residual RMSNorm-MLP Training (with 1% outlier spikes)

| Activation | Params | Min Val MSE (mean ± std) | Final Val MSE (mean ± std) | Peak |act| | Exact Zero % |
|---|---:|---:|---:|---:|---:|
| silu | 102,656 | 0.2638 ± 0.0011 | 0.2638 ± 0.0011 | 3.30 | 0.0% |
| telu | 102,656 | 0.2642 ± 0.0009 | 0.2642 ± 0.0009 | 3.27 | 0.0% |
| gelu | 102,656 | 0.2699 ± 0.0011 | 0.2699 ± 0.0011 | 3.32 | 0.0% |
| s4 | 102,656 | 0.2768 ± 0.0037 | 0.2771 ± 0.0040 | 0.86 | 0.0% |
| scilu | 102,665 | 0.2771 ± 0.0015 | 0.2771 ± 0.0015 | 4.64 | 2.1% |
| xielu | 102,662 | 0.2801 ± 0.0011 | 0.2801 ± 0.0011 | 10.97 | 0.0% |
| relu2 | 102,656 | 0.3028 ± 0.0025 | 0.3029 ± 0.0025 | 12.43 | 47.4% |
| swiglu | 101,120 | 0.3195 ± 0.0026 | 0.3196 ± 0.0025 | 10.05 | 0.0% |

## 5. Activation-Space PEFT (Distribution Shift)

- **Zero-shot target MSE**: `2.0484`
- **SCILU Activation-Space PEFT**: `1.9664` using **16** trainable params (0.0118% of model, **8469×** fewer than full FT)
- **Full Fine-Tuning**: `0.9985` using **135,500** trainable params
- **Recovery of Full-FT gain**: **7.8%**

## 6. Parameter-Matched TinyGPT Autoregressive LM Ablation

| Activation | GLU? | MLP Hidden | Params | Final Val Loss | Val PPL | Peak |act| | Exact Zero % | Near Zero % | tok/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| swiglu | True | 512 | 1,820,352 | 1.5969 | 4.94 | 12.86 | 0.0% | 54.1% | 42064 |
| relu2 | False | 768 | 1,820,352 | 1.5985 | 4.95 | 14.88 | 71.0% | 84.6% | 36068 |
| scilu | False | 768 | 1,820,364 | 1.6457 | 5.18 | 6.37 | 2.4% | 70.2% | 42274 |
| xielu | False | 768 | 1,820,360 | 1.7039 | 5.50 | 20.36 | 0.0% | 14.9% | 27606 |
| gelu | False | 768 | 1,820,352 | 1.7114 | 5.54 | 4.23 | 0.0% | 14.0% | 42405 |

## 7. Fwd+Bwd Operator Speed (`cuda`, `NVIDIA GeForce GTX 1050 Ti`, shape `[4096, 4096]`)

| Operator | ms / iter | Est. BW (GB/s) | Peak VRAM (MB) |
|---|---:|---:|---:|
| GELU | 3.8758 | 51.94 | 335.6 |
| SiLU | 3.9266 | 51.27 | 335.6 |
| SCILU_cuda_dx | 5.0008 | 40.26 | 335.6 |
| SCILU_cuda_train | 5.0290 | 40.03 | 335.6 |
| SwiGLU_elem | 7.7790 | 25.88 | 402.7 |
| ReLU2 | 10.6033 | 18.99 | 402.7 |
| TeLU | 27.6085 | 7.29 | 620.8 |
| S4 | 51.6111 | 3.90 | 805.3 |
| xIELU | 62.2881 | 3.23 | 738.2 |
| SCILU_autograd | 84.9883 | 2.37 | 1090.5 |
| SCILU_analytic | 98.5336 | 2.04 | 1442.9 |

## 8. Figures

![scilu_overview_benchmark.png](figures/scilu_overview_benchmark.png)
![scilu_ablations.png](figures/scilu_ablations.png)
![mlp_seeds_training.png](figures/mlp_seeds_training.png)
![tiny_gpt_ablation.png](figures/tiny_gpt_ablation.png)

## 9. Important Note on Scope & Next Steps

These numbers are verified end-to-end on `cuda` (`NVIDIA GeForce GTX 1050 Ti`). Before peer-reviewed submission (e.g., TMLR / MLSys / ICLR workshop), run `experiments/train_fineweb_ablation.py` at 125M–1.1B parameters on FineWeb-Edu and `experiments/bench_triton_speed.py` on Linux/CUDA with Triton enabled.
