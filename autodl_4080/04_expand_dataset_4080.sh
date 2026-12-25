#!/usr/bin/env bash
set -euo pipefail

# Pan DeepThinNMT — AutoDL RTX 4080 Zero-Attribution Dataset Expansion Pipeline (97k -> 550k+)
# Uses strictly Public Domain / CC0 English sources + local vLLM Apache-2.0 Teacher (SeqKD + chrF-MBR + Q12).
#
# Usage:
#   TARGET_NEW=450000 TEACHER_MODEL=Qwen/Qwen2.5-14B-Instruct-AWQ bash 04_expand_dataset_4080.sh
#   (For faster throughput on 16GB 4080, you can also set TEACHER_MODEL=Qwen/Qwen3-8B-AWQ)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ROOT_DIR="$(cd "${REPO_DIR}/.." && pwd)"

DATA_DIR="${ROOT_DIR}/data"
EXP_DIR="${ROOT_DIR}/results_4080/dataset_expansion"
mkdir -p "${EXP_DIR}"

TARGET_NEW="${TARGET_NEW:-450000}"
TEACHER_MODEL="${TEACHER_MODEL:-Qwen/Qwen2.5-14B-Instruct-AWQ}"
VLLM_PORT="${VLLM_PORT:-8000}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

echo "================================================================"
echo " [Pan Dataset Expansion on RTX 4080]"
echo "   Target new pairs : ${TARGET_NEW} (strictly PD/CC0 EN sources)"
echo "   Teacher model    : ${TEACHER_MODEL} (Apache-2.0, local vLLM)"
echo "   HF mirror        : ${HF_ENDPOINT}"
echo "================================================================"

echo "[1/5] Installing datasets + vllm (if missing)..."
pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple datasets vllm || \
pip install -q datasets vllm

SRC_JSONL="${EXP_DIR}/pd_sources_${TARGET_NEW}.jsonl"
if [[ ! -f "${SRC_JSONL}" ]]; then
  echo "[2/5] Streaming & cleaning strictly Public Domain / CC0 English sources..."
  python3 "${REPO_DIR}/expand_pd_sources.py" \
    --target_total "${TARGET_NEW}" \
    --ratios "0.40,0.35,0.25" \
    --existing_train "${DATA_DIR}/train_full_97k.tsv" \
    --decontam_files \
      "${DATA_DIR}/valid_balanced_2k.tsv" \
      "${DATA_DIR}/eval_slice_a_ui.tsv" \
      "${DATA_DIR}/eval_slice_b_hard_long.tsv" \
      "${DATA_DIR}/eval_slice_c_entities.tsv" \
    --output_jsonl "${SRC_JSONL}"
else
  echo "[2/5] Reusing existing source pool: ${SRC_JSONL}"
fi

echo "[3/5] Starting local vLLM server on RTX 4080 (port ${VLLM_PORT})..."
vllm serve "${TEACHER_MODEL}" \
  --host 127.0.0.1 \
  --port "${VLLM_PORT}" \
  --gpu-memory-utilization 0.90 \
  --max-model-len 4096 \
  --enable-prefix-caching \
  > "${EXP_DIR}/vllm_server.log" 2>&1 &
VLLM_PID=$!
trap 'kill ${VLLM_PID} 2>/dev/null || true' EXIT

echo "Waiting for vLLM server to become ready..."
for i in $(seq 1 120); do
  if curl -sf "http://127.0.0.1:${VLLM_PORT}/v1/models" >/dev/null 2>&1; then
    echo "vLLM server is READY!"
    break
  fi
  sleep 3
done

echo "[4/5] Running SeqKD distillation (chrf_mbr + Q12 anchor guard + resumable checkpoint)..."
DISTILL_TSV="${EXP_DIR}/distilled_new_${TARGET_NEW}.tsv"
DISTILL_JSONL="${EXP_DIR}/distilled_new_${TARGET_NEW}.jsonl"
python3 "${REPO_DIR}/distill_pipeline.py" \
  --input "${SRC_JSONL}" \
  --input_format jsonl \
  --output_tsv "${DISTILL_TSV}" \
  --output_jsonl "${DISTILL_JSONL}" \
  --resume \
  --api_base "http://127.0.0.1:${VLLM_PORT}/v1" \
  --api_key "local-vllm" \
  --model "${TEACHER_MODEL}" \
  --src_lang "English" \
  --tgt_lang "Simplified Chinese" \
  --num_candidates 2 \
  --batch_sentences 16 \
  --concurrency 16 \
  --temperature 0.3 \
  --max_tokens 2048 \
  --scorer chrf_mbr \
  --check_must_preserve \
  --decontam_files \
    "${DATA_DIR}/valid_balanced_2k.tsv" \
    "${DATA_DIR}/eval_slice_a_ui.tsv" \
    "${DATA_DIR}/eval_slice_b_hard_long.tsv" \
    "${DATA_DIR}/eval_slice_c_entities.tsv" \
  --report_json "${EXP_DIR}/distill_audit_report.json"

echo "[5/5] Merging with train_full_97k.tsv (exact dedup) + rebuilding shortlist_k512..."
MERGED_TSV="${EXP_DIR}/train_expanded_full.tsv"
python3 - << EOF
from pathlib import Path
import hashlib

seen = set()
out_lines = []
for p in [Path("${DATA_DIR}/train_full_97k.tsv"), Path("${DISTILL_TSV}")]:
    if not p.exists():
        continue
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            src, tgt = parts[0].strip(), parts[1].strip()
            if not src or not tgt:
                continue
            h = hashlib.sha256((src.lower() + "\t" + tgt).encode("utf-8")).hexdigest()
            if h not in seen:
                seen.add(h)
                out_lines.append(f"{src}\t{tgt}\n")

Path("${MERGED_TSV}").write_text("".join(out_lines), encoding="utf-8")
print(f"[MERGED] Wrote {len(out_lines):,} unique EN-ZH pairs -> ${MERGED_TSV}")
EOF

SPM_PATH="${DATA_DIR}/pan_16k.model" MERGED_PATH="${MERGED_TSV}" IDS_PATH="${EXP_DIR}/merged_ids.tsv" python3 - << 'SPMEOF'
import os, sentencepiece as spm
from pathlib import Path
sp = spm.SentencePieceProcessor(model_file=os.environ["SPM_PATH"])
with Path(os.environ["MERGED_PATH"]).open("r", encoding="utf-8") as fin, \
     Path(os.environ["IDS_PATH"]).open("w", encoding="utf-8") as fout:
    for line in fin:
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 2:
            continue
        s_ids = " ".join(map(str, sp.encode(parts[0], out_type=int)))
        t_ids = " ".join(map(str, sp.encode(parts[1], out_type=int)))
        if s_ids and t_ids:
            fout.write(f"{s_ids}\t{t_ids}\n")
SPMEOF
python3 "${REPO_DIR}/shortlist_and_quant.py" \
  --mode shortlist \
  --parallel_tsv "${EXP_DIR}/merged_ids.tsv" \
  --shortlist_out "${EXP_DIR}/shortlist_expanded_k512.json" \
  --shortlist_top_k 32 \
  --global_top_k 512 || true

echo ""
echo "[DONE] Expanded corpus ready at: ${MERGED_TSV}"
echo "Launch full 40k-step training on RTX 4080:"
echo "  python3 ${REPO_DIR}/train.py --mode train --train_data ${MERGED_TSV} \\"
echo "    --valid_data ${DATA_DIR}/valid_balanced_2k.tsv --spm_model ${DATA_DIR}/pan_16k.model \\"
echo "    --decoder ssru --d_model 256 --n_heads 4 --d_ff 512 --enc_layers 10 --dec_layers 1 \\"
echo "    --max_len 128 --batch_size 128 --max_steps 40000 --lr 5e-4 --warmup_steps 1200 \\"
echo "    --ema --qat --qat_start_ratio 0.80 --save_dir ${ROOT_DIR}/results_4080/run_expanded_40k"
