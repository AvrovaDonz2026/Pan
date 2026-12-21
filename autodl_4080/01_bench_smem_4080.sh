#!/usr/bin/env bash
set -euo pipefail

# Pan DeepThinNMT — RTX 4080 SMEM-Fused Triton + L2 Pinning + CUDA Graph Benchmark
# Usage: bash 01_bench_smem_4080.sh [optional_checkpoint.pt]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ROOT_DIR="$(cd "${REPO_DIR}/.." && pwd)"
OUT_DIR="${ROOT_DIR}/results_4080/bench_smem"
mkdir -p "${OUT_DIR}"

CKPT="${1:-${ROOT_DIR}/checkpoints/best_weights_only.pt}"

echo "================================================================"
echo " [1/3] Running Triton SMEM + Ada L2 Pinning + CUDA Graph Bench"
echo "       Checkpoint: ${CKPT}"
echo "================================================================"
python3 "${REPO_DIR}/bench_ada_smem.py" \
  --checkpoint "${CKPT}" \
  --use_ema \
  --batches 1,8,16,32,64,128 \
  --src_len 64 \
  --decode_steps 48 \
  --shortlist_k 512 \
  --dtype fp16 \
  --warmup 5 \
  --iters 30 \
  --output_json "${OUT_DIR}/bench_ada_smem_fp16.json"

echo ""
echo "================================================================"
echo " [2/3] Running Ada Static W8A8/FP8 L2 Residency Audit (4080 vs 4070M)"
echo "================================================================"
python3 "${REPO_DIR}/export_ada_trt.py" \
  --checkpoint "${CKPT}" \
  --use_ema \
  --gpu_profile 4080 \
  --precision fp8 \
  --output_dir "${OUT_DIR}/ada_4080_fp8_trt"

python3 "${REPO_DIR}/export_ada_trt.py" \
  --checkpoint "${CKPT}" \
  --use_ema \
  --gpu_profile 4070m \
  --precision int8 \
  --skip_onnx \
  --output_dir "${OUT_DIR}/ada_4070m_int8_audit"

echo ""
echo "================================================================"
echo " [3/3] Optional: Run Nsight Compute (ncu) to measure real L1/L2 Hit Rate:"
echo "   ncu --metrics l1tex__t_sector_hit_rate.pct,lts__t_sector_hit_rate.pct,dram__bytes.sum \\"
echo "       --kernel-name-base demangled \\"
echo "       python3 ${REPO_DIR}/bench_ada_smem.py --checkpoint ${CKPT} --use_ema --batches 64 --decode_steps 16 --iters 2 --warmup 1"
echo "================================================================"
echo "Reports saved under: ${OUT_DIR}"
