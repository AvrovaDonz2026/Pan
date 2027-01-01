#!/usr/bin/env bash
set -euo pipefail

# Pan DeepThinNMT v3 — Two-Stage Training & 5+3 Domain Evaluation (V=12,288 clean + d_ff=768)
# Architecture: 10L+1L Unshared SSRU (d=256, n_heads=4, qk_norm, d_ff=768, V=12,288 Unigram, High-Recall Shortlist)
#   Budget: ~12.66M unique params / ~12.07 MiB INT8 (Embed ~24.9%, 11x SwiGLU FFN ~51.3% [+50%], 1L-Dec ~0.94 MiB)
#   Stage 1 (Lexical Warmup): 395k mix, 6,000 steps, lr=5e-4, WSD + EMA
#   Stage 2a (Natural Main + Late QAT): pure natural sentences, 24,000 steps, --reset_scheduler, lr=3e-4, Late QAT (0.90) + EMA
#   Stage 2b (Optional Low-LR Polish): RUN_STAGE2B_POLISH=1 for +4,000 steps at lr=1e-4 (QAT active from step 0)
#   Optional extra train.py flags via EXTRA_TRAIN_ARGS (e.g., "--compile --depth_scaled_init --unshared_enc_norms")

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_DIR="${ROOT_DIR}/data"
REPO_DIR="${ROOT_DIR}"

RUN_NAME="${1:-run_v3_12k_dff768_two_stage_ssru_qat}"
STAGE1_DIR="${ROOT_DIR}/results_4080/${RUN_NAME}_stage1_lex"
STAGE2_DIR="${ROOT_DIR}/results_4080/${RUN_NAME}_stage2_natural"
STAGE2B_DIR="${ROOT_DIR}/results_4080/${RUN_NAME}_stage2b_polish"
mkdir -p "${STAGE1_DIR}" "${STAGE2_DIR}"

SPM_MODEL="${SPM_MODEL:-${DATA_DIR}/pan_12k_v3.model}"
SHORTLIST_JSON="${SHORTLIST_JSON:-${DATA_DIR}/shortlist_k512_12k_v3.json}"

EXTRA_ARGS=()
if [[ -n "${EXTRA_TRAIN_ARGS:-}" ]]; then
  read -r -a EXTRA_ARGS <<< "${EXTRA_TRAIN_ARGS}"
fi

echo "================================================================"
echo " [1/4] Stage 1: Lexical Warmup (V=12,288, d_ff=768, 6,000 steps)"
echo "       SPM     : ${SPM_MODEL}"
echo "       Save dir: ${STAGE1_DIR}"
echo "================================================================"
python3 "${REPO_DIR}/train.py" \
  --mode train \
  --train_data "${DATA_DIR}/train_v2_stage1_lex_warmup.tsv" \
  --valid_data "${DATA_DIR}/valid_balanced_clean.tsv" \
  --spm_model "${SPM_MODEL}" \
  --decoder ssru \
  --d_model 256 \
  --n_heads 4 \
  --qk_norm \
  --d_ff 768 \
  --enc_layers 10 \
  --dec_layers 1 \
  --max_len 192 \
  --dropout 0.05 \
  --batch_size 128 \
  --max_tokens "${MAX_TOKENS:-4096}" \
  --grad_accum 1 \
  --epochs 5 \
  --max_steps 6000 \
  --lr 5e-4 \
  --lr_schedule wsd --wsd_decay_ratio 0.4 --decoder_lr_scale 0.5 \
  --warmup_steps 500 \
  --min_lr_ratio 0.2 \
  --weight_decay 0.01 \
  --label_smoothing 0.1 \
  --grad_clip 1.0 \
  --ema \
  --ema_decay 0.999 \
  --save_dir "${STAGE1_DIR}" \
  --save_every 3000 \
  --log_every 100 \
  --num_workers 4 \
  --seed 42 \
  "${EXTRA_ARGS[@]}" \
  2>&1 | tee "${STAGE1_DIR}/train_stage1.log"

STAGE1_CKPT="${STAGE1_DIR}/best.pt"
if [[ ! -f "${STAGE1_CKPT}" ]]; then
  STAGE1_CKPT="${STAGE1_DIR}/latest.pt"
fi
if [[ ! -f "${STAGE1_CKPT}" ]]; then
  echo "[ERROR] Missing best.pt and latest.pt in ${STAGE1_DIR}" >&2
  exit 1
fi

echo ""
echo "================================================================"
echo " [2/4] Stage 2a: Pure Natural Main + Late QAT (V=12,288, d_ff=768, 24k steps)"
echo "       Resume  : ${STAGE1_CKPT} (--reset_scheduler, lr=3e-4)"
echo "       Save dir: ${STAGE2_DIR}"
echo "================================================================"
python3 "${REPO_DIR}/train.py" \
  --mode train \
  --train_data "${DATA_DIR}/train_v2_stage2_natural.tsv" \
  --valid_data "${DATA_DIR}/valid_balanced_clean.tsv" \
  --spm_model "${SPM_MODEL}" \
  --resume "${STAGE1_CKPT}" \
  --reset_scheduler \
  --decoder ssru \
  --d_model 256 \
  --n_heads 4 \
  --qk_norm \
  --d_ff 768 \
  --enc_layers 10 \
  --dec_layers 1 \
  --max_len 192 \
  --dropout 0.05 \
  --batch_size 128 \
  --max_tokens "${MAX_TOKENS:-4096}" \
  --grad_accum 1 \
  --epochs 15 \
  --max_steps 24000 \
  --lr 3e-4 \
  --lr_schedule wsd --wsd_decay_ratio 0.4 --decoder_lr_scale 0.5 \
  --warmup_steps 600 \
  --min_lr_ratio 0.05 \
  --weight_decay 0.01 \
  --label_smoothing 0.1 \
  --grad_clip 1.0 \
  --ema \
  --ema_decay 0.999 \
  --qat \
  --qat_start_ratio 0.90 \
  --save_dir "${STAGE2_DIR}" \
  --save_every 4000 \
  --log_every 100 \
  --num_workers 4 \
  --seed 43 \
  "${EXTRA_ARGS[@]}" \
  2>&1 | tee "${STAGE2_DIR}/train_stage2a.log"

BEST_CKPT="${STAGE2_DIR}/best.pt"
EVAL_DIR="${STAGE2_DIR}"

if [[ "${RUN_STAGE2B_POLISH:-0}" == "1" ]]; then
  mkdir -p "${STAGE2B_DIR}"
  echo ""
  echo "================================================================"
  echo " [2b/4] Stage 2b: Low-LR QAT Final Polish (+4,000 steps, lr=1e-4)"
  echo "================================================================"
  python3 "${REPO_DIR}/train.py" \
    --mode train \
    --train_data "${DATA_DIR}/train_v2_stage2_natural.tsv" \
    --valid_data "${DATA_DIR}/valid_balanced_clean.tsv" \
    --spm_model "${SPM_MODEL}" \
    --resume "${BEST_CKPT}" \
    --reset_scheduler \
    --decoder ssru \
    --d_model 256 \
    --n_heads 4 \
    --qk_norm \
    --d_ff 768 \
    --enc_layers 10 \
    --dec_layers 1 \
    --max_len 192 \
    --dropout 0.05 \
    --batch_size 128 \
    --max_tokens "${MAX_TOKENS:-4096}" \
    --epochs 5 \
    --max_steps 4000 \
    --lr 1e-4 \
    --lr_schedule wsd --wsd_decay_ratio 0.4 --decoder_lr_scale 0.5 \
    --warmup_steps 150 \
    --min_lr_ratio 0.05 \
    --weight_decay 0.01 \
    --label_smoothing 0.1 \
    --grad_clip 1.0 \
    --ema \
    --ema_decay 0.999 \
    --qat \
    --qat_start_ratio 0.0 \
    --save_dir "${STAGE2B_DIR}" \
    --save_every 2000 \
    --log_every 100 \
    --num_workers 4 \
    --seed 44 \
    "${EXTRA_ARGS[@]}" \
    2>&1 | tee "${STAGE2B_DIR}/train_stage2b.log"
  BEST_CKPT="${STAGE2B_DIR}/best.pt"
  EVAL_DIR="${STAGE2B_DIR}"
fi

echo ""
echo "================================================================"
echo " [3/4] Evaluating on 5 Domain Monitoring Slices (CUDA + Shortlist)"
echo "================================================================"
for s in valid_slice_1_ui valid_slice_2_chat valid_slice_3_ent_cli valid_slice_4_biz_legal_pd valid_slice_5_arxiv; do
  echo "--- Eval 5-Domain Slice: ${s} ---"
  python3 "${REPO_DIR}/eval.py" \
    --checkpoint "${BEST_CKPT}" \
    --use_ema \
    --spm_model "${SPM_MODEL}" \
    --shortlist "${SHORTLIST_JSON}" \
    --input_tsv "${DATA_DIR}/valid_slices/${s}.tsv" \
    --device cuda \
    --max_new_tokens 192 \
    --show_samples 3 \
    --report_json "${EVAL_DIR}/eval_${s}_cuda_sl.json"
done

echo ""
echo "================================================================"
echo " [4/4] Evaluating on 3 Stress Slices (CUDA + CPU INT8 T=1)"
echo "================================================================"
for slice in a_ui b_hard_long c_entities; do
  echo "--- Eval (CUDA, Shortlist): eval_slice_${slice} ---"
  python3 "${REPO_DIR}/eval.py" \
    --checkpoint "${BEST_CKPT}" \
    --use_ema \
    --spm_model "${SPM_MODEL}" \
    --shortlist "${SHORTLIST_JSON}" \
    --input_tsv "${DATA_DIR}/eval_slice_${slice}.tsv" \
    --device cuda \
    --max_new_tokens 192 \
    --show_samples 3 \
    --report_json "${EVAL_DIR}/eval_${slice}_cuda_sl.json"

  echo "--- Eval (CPU INT8, num_threads=1, Shortlist): eval_slice_${slice} ---"
  python3 "${REPO_DIR}/eval.py" \
    --checkpoint "${BEST_CKPT}" \
    --use_ema \
    --int8 \
    --num_threads 1 \
    --spm_model "${SPM_MODEL}" \
    --shortlist "${SHORTLIST_JSON}" \
    --input_tsv "${DATA_DIR}/eval_slice_${slice}.tsv" \
    --device cpu \
    --max_new_tokens 192 \
    --show_samples 2 \
    --report_json "${EVAL_DIR}/eval_${slice}_cpu_int8_sl.json"
done

echo "All Pan v3 (V=12,288, d_ff=768) Two-Stage training & 5+3 evaluations complete! Reports: ${EVAL_DIR}"
