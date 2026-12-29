# TMLR Submission Checklist for SCILU

> **Status**: Scaffold ready — CPU benchmarks verified & reproducible; GPU LLM-scale pretraining required before submission.

## 1. Empirical Evidence Still Required for Peer Review
- [ ] Run `experiments/train_fineweb_ablation.py` at **125M–350M** (ideally **1.1B**) tokens-matched on `HuggingFaceFW/fineweb-edu` (`sample-10BT`) comparing `scilu`, `swiglu`, `xielu`, `relu2`, and `gelu`.
- [ ] Report validation loss, perplexity, peak activation traces, exact-zero sparsity, and gradient spikes across at least 2–3 seeds (or confidence intervals).
- [ ] Run `experiments/bench_triton_speed.py` on Linux/CUDA (A100/H100) with Triton enabled and compare `SCILU_triton` vs `SCILU_analytic`, fused `SwiGLU`, and `torch.compile`.
- [ ] Evaluate real FP8 / MXFP4 low-precision training stability (e.g., Transformer Engine or custom fake-quant training loop) rather than post-hoc quantization alone.
- [ ] Add downstream zero-shot evaluations (e.g., HellaSwag, ARC-Easy, PIQA, WinoGrande) on pretrained checkpoints.

## 2. Citation & Writing Verification
- [ ] Verify every author list, title, and arXiv version in `tmlr_paper/refs.bib` directly against arXiv/OpenReview (replace placeholders marked `Anonymous`).
- [ ] Ensure double-blind anonymity (no GitHub URLs, author names, or institutional headers in the manuscript or supplementary zip).
- [ ] Review and rewrite the draft carefully around real GPU findings (per TMLR policy, papers must reflect substantive human authorship and rigorous empirical verification).
- [ ] Include **Broader Impact Statement** and **Reproducibility Statement** (already drafted in `scilu_tmlr.tex`).
- [ ] Confirm all active OpenReview profiles and submit once TMLR submissions reopen (January 4, 2027).

## 3. Reproducibility Commands
```bash
# Full local E2E suite (CPU/GPU auto-detected)
python run_e2e.py

# GPU FineWeb-Edu 125M ablation
PRESET=125m MAX_STEPS=5000 NGPU=1 bash experiments/run_all_ablations.sh

# Multi-GPU DDP 1.1B run
torchrun --standalone --nproc_per_node=8 experiments/train_fineweb_ablation.py \
    --preset 1.1b --activation scilu --max-steps 20000 --bf16
```
