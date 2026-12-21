#!/usr/bin/env bash
set -euo pipefail

# Pan DeepThinNMT — AutoDL RTX 4080 (AD103, 64 MiB L2, 76 SMs) One-Click Setup
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

echo "================================================================"
echo " [Pan AutoDL RTX 4080 Setup] Checking GPU & PyTorch/Triton..."
echo "================================================================"
nvidia-smi --query-gpu=name,memory.total,driver_version,power.limit --format=csv,noheader || true

python3 - << 'EOF'
import torch
print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()} | CUDA: {torch.version.cuda}")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"GPU: {p.name} | SMs: {p.multi_processor_count} | L2: {getattr(p, 'L2_cache_size', 0)/(1024**2):.1f} MiB | BF16: {torch.cuda.is_bf16_supported()}")
try:
    import triton
    print(f"Triton: {triton.__version__} (READY for SMEM-fused SSRU kernels)")
except Exception as e:
    print(f"Triton: NOT available ({e}) — will use PyTorch/CUDA Graph fallback")
EOF

echo ""
echo "[1/2] Installing Python dependencies (sentencepiece, sacrebleu, onnx, onnxscript)..."
pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple \
  sentencepiece sacrebleu onnx onnxscript || \
pip install -q sentencepiece sacrebleu onnx onnxscript

echo ""
echo "[2/2] Verifying dataset, tokenizer, shortlist, and starter checkpoint..."
for f in \
  "${ROOT_DIR}/data/train_full_97k.tsv" \
  "${ROOT_DIR}/data/valid_balanced_2k.tsv" \
  "${ROOT_DIR}/data/eval_slice_a_ui.tsv" \
  "${ROOT_DIR}/data/eval_slice_b_hard_long.tsv" \
  "${ROOT_DIR}/data/eval_slice_c_entities.tsv" \
  "${ROOT_DIR}/data/pan_16k.model" \
  "${ROOT_DIR}/data/shortlist_k512.json" \
  "${ROOT_DIR}/checkpoints/best_weights_only.pt"; do
  if [[ -f "${f}" ]]; then
    printf "  [OK] %s (%s)\n" "$(basename "${f}")" "$(du -h "${f}" | cut -f1)"
  else
    printf "  [MISSING] %s\n" "${f}"
  fi
done

echo ""
echo "Setup complete! Next steps:"
echo "  1) Run Ada SMEM/L2/CUDA-Graph kernel benchmark (~1 min):"
echo "       bash ${SCRIPT_DIR}/01_bench_smem_4080.sh"
echo "  2) Run full-convergence 10L+1L SSRU + QAT GPU training (~10-15 min on 4080):"
echo "       bash ${SCRIPT_DIR}/02_train_full_4080.sh"
