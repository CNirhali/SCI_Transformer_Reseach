#!/usr/bin/env bash
set -euo pipefail

PRESET="${PRESET:-125m}"
MAX_STEPS="${MAX_STEPS:-5000}"
NGPU="${NGPU:-1}"
OUT_DIR="${OUT_DIR:-results/fineweb}"

echo "=== SCILU FineWeb-Edu Ablation Suite (preset=${PRESET}, steps=${MAX_STEPS}, ngpu=${NGPU}) ==="

for ACT in scilu swiglu xielu relu2 gelu; do
  echo "--- Running activation: ${ACT} ---"
  if [ "${NGPU}" -gt 1 ]; then
    torchrun --standalone --nproc_per_node="${NGPU}" \
      experiments/train_fineweb_ablation.py \
      --preset "${PRESET}" --activation "${ACT}" --max-steps "${MAX_STEPS}" \
      --bf16 --out-dir "${OUT_DIR}"
  else
    python experiments/train_fineweb_ablation.py \
      --preset "${PRESET}" --activation "${ACT}" --max-steps "${MAX_STEPS}" \
      --bf16 --out-dir "${OUT_DIR}"
  fi
done

echo "=== Running Triton / PyTorch Fwd+Bwd Speed Benchmark ==="
python experiments/bench_triton_speed.py
echo "=== Done. Results saved under ${OUT_DIR} and results/json/ ==="
