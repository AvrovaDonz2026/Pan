#!/usr/bin/env bash
set -euo pipefail

# Pan DeepThinNMT — Optional Ablation: 2x Shared-Encoder 10L+1L SSRU (8.01 MiB W8A8)
# Tests whether 8.01 MiB (25% of 4070M L2) matches 11.19 MiB quality at full 15k-step convergence.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ROOT_DIR="$(cd "${REPO_DIR}/.." && pwd)"

DATA_DIR="${ROOT_DIR}/data"
SAVE_DIR="${ROOT_DIR}/results_4080/run_shared_10l1l_ssru_qat_15k"
mkdir -p "${SAVE_DIR}"

python3 "${REPO_DIR}/train.py" \
  --mode train \
  --train_data "${DATA_DIR}/train_full_97k.tsv" \
  --valid_data "${DATA_DIR}/valid_balanced_2k.tsv" \
  --spm_model "${DATA_DIR}/pan_16k.model" \
  --decoder ssru \
  --share_enc_layers \
  --d_model 256 \
  --n_heads 4 \
  --d_ff 512 \
  --enc_layers 10 \
  --dec_layers 1 \
  --max_len 128 \
  --dropout 0.05 \
  --batch_size 128 \
  --max_tokens "${MAX_TOKENS:-4096}" \
  --grad_accum 1 \
  --max_steps 15000 \
  --lr 5e-4 \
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
  --save_dir "${SAVE_DIR}" \
  --save_every 3000 \
  --log_every 100 \
  --num_workers 4 \
  --seed 42 \
  2>&1 | tee "${SAVE_DIR}/train.log"

for slice in a_ui b_hard_long c_entities; do
  python3 "${REPO_DIR}/eval.py" \
    --checkpoint "${SAVE_DIR}/best.pt" \
    --use_ema \
    --spm_model "${DATA_DIR}/pan_16k.model" \
    --shortlist "${DATA_DIR}/shortlist_k512.json" \
    --input_tsv "${DATA_DIR}/eval_slice_${slice}.tsv" \
    --device cuda \
    --max_new_tokens 96 \
    --report_json "${SAVE_DIR}/eval_${slice}_cuda_sl512.json"
done

echo "[DONE] Shared-Encoder 8.01 MiB ablation saved in: ${SAVE_DIR}"
