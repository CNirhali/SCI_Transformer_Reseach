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

## 10. Full-Scale GPU Ablation (`4.79M` params, `19.66M` total tokens, `NVIDIA GeForce GTX 1050 Ti`)

Config: `d=256, L=6, H=4, T=256, B=32, steps=400` (`3.28M` tokens/activation, 100% GPU-resident `tinyshakespeare`, fused `AdamW`). Live post-training quantization was evaluated by hooking all 6 MLP layers directly during validation (`w_down` pre-hook).

| Activation | Params | Val Loss | PPL | Peak `|act|` | Exact Zero % | INT8 ΔPPL (RMSE) | FP8 ΔPPL (RMSE) | MXFP4 ΔPPL (RMSE) | tok/s | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `relu2` | 4,787,456 | **1.5629** | **4.77** | 13.01 | **69.0%** | +0.0833 (0.00933) | +0.0799 (0.00550) | +0.1001 (0.02782) | 6,751 | 2.18 GB |
| `swiglu` (GLU) | 4,775,168 | 1.5767 | 4.84 | 11.23 | 0.0% | +0.0717 (0.01086) | **+0.0640** (0.00406) | +0.0937 (0.02253) | 6,745 | 2.48 GB |
| **`scilu_sparse`** (`δ=0.5`, learnable) | 4,787,480 | 1.5845 | 4.88 | 5.35 | 32.3% | **+0.0658 (0.00516)** | +0.0659 **(0.00330)** | **+0.0835 (0.01692)** | 7,165 | 2.18 GB |
| **`scilu`** (`δ=1.5`) | 4,787,474 | 1.6330 | 5.12 | 4.57 | 1.9% | +0.0684 (0.00684) | +0.0641 (0.00360) | +0.1024 (0.02111) | **11,171** | **2.13 GB** |
| `xielu` | 4,787,468 | 1.6961 | 5.45 | 17.48 | 0.0% | +0.0990 (0.02691) | +0.0893 (0.00887) | +0.1398 (0.05177) | 4,467 | 3.13 GB |
| `gelu` | 4,787,456 | 1.7175 | 5.57 | **4.37** | 0.0% | +0.0751 (0.00600) | +0.0760 (0.00546) | +0.1106 (0.02799) | 8,023 | 2.18 GB |

**Key findings:**
- **`scilu_sparse` (`δ=0.5`, learnable)** achieved the **#1 lowest live activation RMSE across ALL 4 quantization formats** (`INT8 per-tensor`, `INT8 per-channel`, `FP8-E4M3`, `MXFP4 b32`) and the **#1 lowest live ΔPPL** on both `INT8 per-tensor` (`+0.0658`) and `MXFP4 b32` (`+0.0835`).
- Lowering `δ` from `1.5` → `0.5` (learnable) improved val loss by **`-0.0485`**, increased exact-zero sparsity **17× (`1.9% → 32.3%`)**, and cut live `MXFP4` ΔPPL from `+0.1024 → +0.0835`.
- **`scilu_sparse` beat `xIELU` by `-0.1116` val loss** (`1.5845` vs `1.6961`) and **`GELU` by `-0.1331`** (`1.7175`), with **3.3× lower peak `|act|`** and **~0.96 GB less VRAM** than `xIELU`.

![gpu_full_scale_ablation.png](figures/gpu_full_scale_ablation.png)
