#!/usr/bin/env bash
set -euo pipefail

# Pan DeepThinNMT — AutoDL RTX 4080 Local vLLM Batched LLM-as-a-Judge Dataset Filter
# Screens any parallel TSV (default: train_full_97k.tsv or expanded corpus) at ~150-300 pairs/s.
#
# Usage:
#   # Filter existing 97k dataset (~6-8 min on RTX 4080):
#   bash pan_repo/autodl_4080/05_llm_filter_4080.sh
#
#   # Filter expanded 550k dataset with strict gold thresholds (acc>=4, flu>=4):
#   INPUT_TSV=results_4080/dataset_expansion/train_expanded_full.tsv MIN_ACC=4 MIN_FLU=4 \
#     bash pan_repo/autodl_4080/05_llm_filter_4080.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ROOT_DIR="$(cd "${REPO_DIR}/.." && pwd)"

INPUT_TSV="${INPUT_TSV:-${ROOT_DIR}/data/train_full_97k.tsv}"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/results_4080/llm_filtered}"
mkdir -p "${OUT_DIR}"

JUDGE_MODEL="${JUDGE_MODEL:-Qwen/Qwen2.5-14B-Instruct-AWQ}"
VLLM_PORT="${VLLM_PORT:-8001}"
MIN_ACC="${MIN_ACC:-4}"
MIN_FLU="${MIN_FLU:-4}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

BASE_NAME="$(basename "${INPUT_TSV%.*}")"
EXTRA_FLAGS=""
if [[ "${JUDGE_MODEL}" == *"Qwen3"* ]]; then
  EXTRA_FLAGS="--disable_thinking"
fi

echo "================================================================"
echo " [Pan LLM Dataset Filter on RTX 4080]"
echo "   Input TSV   : ${INPUT_TSV}"
echo "   Judge Model : ${JUDGE_MODEL} (local vLLM, port ${VLLM_PORT})"
echo "   Thresholds  : acc >= ${MIN_ACC}, flu >= ${MIN_FLU}, clean == 1"
echo "================================================================"

pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple vllm || pip install -q vllm

# Reuse running vLLM if already listening on VLLM_PORT, otherwise launch locally
VLLM_PID=""
if ! curl -sf "http://127.0.0.1:${VLLM_PORT}/v1/models" >/dev/null 2>&1; then
  echo "[1/2] Launching local vLLM Judge server on port ${VLLM_PORT}..."
  vllm serve "${JUDGE_MODEL}" \
    --host 127.0.0.1 \
    --port "${VLLM_PORT}" \
    --gpu-memory-utilization 0.90 \
    --max-model-len 4096 \
    --enable-prefix-caching \
    > "${OUT_DIR}/vllm_judge.log" 2>&1 &
  VLLM_PID=$!
  trap 'if [[ -n "${VLLM_PID}" ]]; then kill "${VLLM_PID}" 2>/dev/null || true; fi' EXIT

  for i in $(seq 1 120); do
    if curl -sf "http://127.0.0.1:${VLLM_PORT}/v1/models" >/dev/null 2>&1; then
      echo "vLLM Judge server is READY!"
      break
    fi
    sleep 3
  done
else
  echo "[1/2] Reusing existing vLLM server on port ${VLLM_PORT}."
fi

echo "[2/2] Running batched LLM-as-a-Judge screening (batch=16, concurrency=16, resumable)..."
python3 "${REPO_DIR}/filter_with_llm.py" \
  --input "${INPUT_TSV}" \
  --output_kept_tsv "${OUT_DIR}/${BASE_NAME}_kept_acc${MIN_ACC}_flu${MIN_FLU}.tsv" \
  --output_scores_jsonl "${OUT_DIR}/${BASE_NAME}_scores.jsonl" \
  --output_rejected_jsonl "${OUT_DIR}/${BASE_NAME}_rejected.jsonl" \
  --report_json "${OUT_DIR}/${BASE_NAME}_filter_report.json" \
  --resume \
  --api_base "http://127.0.0.1:${VLLM_PORT}/v1" \
  --api_key "local-vllm" \
  --model "${JUDGE_MODEL}" \
  --batch_size 16 \
  --concurrency 16 \
  --min_acc "${MIN_ACC}" \
  --min_flu "${MIN_FLU}" \
  ${EXTRA_FLAGS}

echo ""
echo "[DONE] Clean TSV : ${OUT_DIR}/${BASE_NAME}_kept_acc${MIN_ACC}_flu${MIN_FLU}.tsv"
echo "       Rejected  : ${OUT_DIR}/${BASE_NAME}_rejected.jsonl (spot-check 20 lines!)"
echo "       Report    : ${OUT_DIR}/${BASE_NAME}_filter_report.json"
