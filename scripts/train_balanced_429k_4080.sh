#!/usr/bin/env bash
set -euo pipefail

# Pan DeepThinNMT — Balanced 429k RTX 4080 Training & 5+3 Domain Slice Evaluation
# Architecture: 10L+1L Unshared SSRU (d=256, n_heads=4, d_ff=512, V=16,384, high-recall shortlist)
# Stage 1: 320k balanced epoch (arXiv=21.16%), 25,000 steps, max_len=192, Late QAT (0.90) + EMA
# Stage 2 (optional): 260k anneal epoch (arXiv=12.00%), +5,000 steps fresh low-LR schedule (--reset_scheduler)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_DIR="${ROOT_DIR}/data"
REPO_DIR="${ROOT_DIR}"

RUN_NAME="${1:-run_balanced_429k_10l1l_ssru_qat}"
SAVE_DIR="${ROOT_DIR}/results_4080/${RUN_NAME}"
STAGE2_DIR="${ROOT_DIR}/results_4080/${RUN_NAME}_stage2_anneal"
mkdir -p "${SAVE_DIR}"

echo "================================================================"
echo " [1/3] Stage 1 Training: Balanced 320k (arXiv=21.16%), 25k steps"
echo "       Save dir: ${SAVE_DIR}"
echo "================================================================"
python3 "${REPO_DIR}/train.py" \
  --mode train \
  --train_data "${DATA_DIR}/train_balanced_stage1_320k.tsv" \
  --valid_data "${DATA_DIR}/valid_balanced_clean.tsv" \
  --spm_model "${DATA_DIR}/pan_16k_balanced.model" \
  --decoder ssru \
  --d_model 256 \
  --n_heads 4 \
  --qk_norm \
  --d_ff 512 \
  --enc_layers 10 \
  --dec_layers 1 \
  --max_len 192 \
  --dropout 0.05 \
  --batch_size 128 \
  --max_tokens "${MAX_TOKENS:-4096}" \
  --grad_accum 1 \
  --epochs 15 \
  --max_steps 25000 \
  --lr 5e-4 \
  --lr_schedule wsd --wsd_decay_ratio 0.4 --decoder_lr_scale 0.5 \
  --warmup_steps 1000 \
  --min_lr_ratio 0.05 \
  --weight_decay 0.01 \
  --label_smoothing 0.1 \
  --grad_clip 1.0 \
  --ema \
  --ema_decay 0.999 \
  --qat \
  --qat_start_ratio 0.90 \
  --save_dir "${SAVE_DIR}" \
  --save_every 5000 \
  --log_every 100 \
  --num_workers 4 \
  --seed 42 \
  2>&1 | tee "${SAVE_DIR}/train.log"

BEST_CKPT="${SAVE_DIR}/best.pt"

if [[ "${RUN_STAGE2_ANNEAL:-0}" == "1" ]]; then
  mkdir -p "${STAGE2_DIR}"
  echo ""
  echo "================================================================"
  echo " [1b/3] Stage 2 Anneal: 260k (arXiv=12.00%), +5k steps fresh LR"
  echo "================================================================"
  python3 "${REPO_DIR}/train.py" \
    --mode train \
    --train_data "${DATA_DIR}/train_balanced_stage2_anneal_260k.tsv" \
    --valid_data "${DATA_DIR}/valid_balanced_clean.tsv" \
    --spm_model "${DATA_DIR}/pan_16k_balanced.model" \
    --resume "${BEST_CKPT}" \
    --reset_scheduler \
    --decoder ssru \
    --d_model 256 \
    --n_heads 4 \
    --d_ff 512 \
    --enc_layers 10 \
    --dec_layers 1 \
    --max_len 192 \
    --dropout 0.05 \
    --batch_size 128 \
    --max_tokens "${MAX_TOKENS:-4096}" \
    --epochs 10 \
    --max_steps 5000 \
    --lr 1e-4 \
    --lr_schedule wsd --wsd_decay_ratio 0.4 --decoder_lr_scale 0.5 \
    --warmup_steps 200 \
    --min_lr_ratio 0.05 \
    --weight_decay 0.01 \
    --label_smoothing 0.1 \
    --grad_clip 1.0 \
    --ema \
    --ema_decay 0.999 \
    --qat \
    --qat_start_ratio 0.0 \
    --save_dir "${STAGE2_DIR}" \
    --save_every 2500 \
    --log_every 100 \
    --num_workers 4 \
    --seed 43 \
    2>&1 | tee "${STAGE2_DIR}/train_stage2.log"
  BEST_CKPT="${STAGE2_DIR}/best.pt"
  SAVE_DIR="${STAGE2_DIR}"
fi

echo ""
echo "================================================================"
echo " [2/3] Evaluating on 5 Domain Monitoring Slices (CUDA + Shortlist)"
echo "================================================================"
for s in valid_slice_1_ui valid_slice_2_chat valid_slice_3_ent_cli valid_slice_4_biz_legal_pd valid_slice_5_arxiv; do
  echo "--- Eval 5-Domain Slice: ${s} ---"
  python3 "${REPO_DIR}/eval.py" \
    --checkpoint "${BEST_CKPT}" \
    --use_ema \
    --spm_model "${DATA_DIR}/pan_16k_balanced.model" \
    --shortlist "${DATA_DIR}/shortlist_k512_balanced.json" \
    --input_tsv "${DATA_DIR}/valid_slices/${s}.tsv" \
    --device cuda \
    --max_new_tokens 192 \
    --show_samples 3 \
    --report_json "${SAVE_DIR}/eval_${s}_cuda_sl.json"
done

echo ""
echo "================================================================"
echo " [3/3] Evaluating on 3 Legacy Stress Slices (CUDA + CPU INT8 T=1)"
echo "================================================================"
for slice in a_ui b_hard_long c_entities; do
  echo "--- Eval (CUDA, Shortlist): eval_slice_${slice} ---"
  python3 "${REPO_DIR}/eval.py" \
    --checkpoint "${BEST_CKPT}" \
    --use_ema \
    --spm_model "${DATA_DIR}/pan_16k_balanced.model" \
    --shortlist "${DATA_DIR}/shortlist_k512_balanced.json" \
    --input_tsv "${DATA_DIR}/eval_slice_${slice}.tsv" \
    --device cuda \
    --max_new_tokens 192 \
    --show_samples 3 \
    --report_json "${SAVE_DIR}/eval_${slice}_cuda_sl.json"

  echo "--- Eval (CPU INT8, num_threads=1, Shortlist): eval_slice_${slice} ---"
  python3 "${REPO_DIR}/eval.py" \
    --checkpoint "${BEST_CKPT}" \
    --use_ema \
    --int8 \
    --num_threads 1 \
    --spm_model "${DATA_DIR}/pan_16k_balanced.model" \
    --shortlist "${DATA_DIR}/shortlist_k512_balanced.json" \
    --input_tsv "${DATA_DIR}/eval_slice_${slice}.tsv" \
    --device cpu \
    --max_new_tokens 192 \
    --show_samples 2 \
    --report_json "${SAVE_DIR}/eval_${slice}_cpu_int8_sl.json"
done

echo "All training & 5+3 slice evaluations complete! Reports saved under: ${SAVE_DIR}"
