#!/usr/bin/env bash
set -euo pipefail

# Pan DeepThinNMT — Full Convergence RTX 4080 Training (Winning 10L+1L Unshared SSRU + Late QAT + Warmup EMA)
# Dataset: 97,044 pairs (53,044 Public Domain manual-aligned + 44,000 zero-attribution synth)
# Expected runtime on RTX 4080 (BF16 AMP, batch=128, 15,000 steps ~20 epochs): ~10-15 minutes.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ROOT_DIR="$(cd "${REPO_DIR}/.." && pwd)"

DATA_DIR="${ROOT_DIR}/data"
SAVE_DIR="${ROOT_DIR}/results_4080/run_unshared_10l1l_ssru_qat_15k"
mkdir -p "${SAVE_DIR}"

echo "================================================================"
echo " [1/3] Training Pan 10L+1L Unshared SSRU + Late QAT (0.75) + EMA"
echo "       Save dir: ${SAVE_DIR}"
echo "================================================================"
python3 "${REPO_DIR}/train.py" \
  --mode train \
  --train_data "${DATA_DIR}/train_full_97k.tsv" \
  --valid_data "${DATA_DIR}/valid_balanced_2k.tsv" \
  --spm_model "${DATA_DIR}/pan_16k.model" \
  --decoder ssru \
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

BEST_CKPT="${SAVE_DIR}/best.pt"
echo ""
echo "================================================================"
echo " [2/3] Evaluating best.pt (EMA) across all 3 Stress Eval Slices"
echo "================================================================"
for slice in a_ui b_hard_long c_entities; do
  echo "--- Eval (CUDA FP16/BF16, full 500 samples): ${slice} ---"
  python3 "${REPO_DIR}/eval.py" \
    --checkpoint "${BEST_CKPT}" \
    --use_ema \
    --spm_model "${DATA_DIR}/pan_16k.model" \
    --shortlist "${DATA_DIR}/shortlist_k512.json" \
    --input_tsv "${DATA_DIR}/eval_slice_${slice}.tsv" \
    --device cuda \
    --max_new_tokens 96 \
    --show_samples 3 \
    --report_json "${SAVE_DIR}/eval_${slice}_cuda_sl512.json"

  echo "--- Eval (CPU 1-Thread Dynamic INT8 + Shortlist k=512, 100 samples): ${slice} ---"
  python3 "${REPO_DIR}/eval.py" \
    --checkpoint "${BEST_CKPT}" \
    --use_ema \
    --int8 \
    --num_threads 1 \
    --spm_model "${DATA_DIR}/pan_16k.model" \
    --shortlist "${DATA_DIR}/shortlist_k512.json" \
    --input_tsv "${DATA_DIR}/eval_slice_${slice}.tsv" \
    --device cpu \
    --max_samples 100 \
    --max_new_tokens 96 \
    --report_json "${SAVE_DIR}/eval_${slice}_cpu_int8_sl512.json"
done

echo ""
echo "================================================================"
echo " [3/3] Exporting Static W8A8/FP8 ONNX + TRT Scripts (4080 & 4070M)"
echo "================================================================"
python3 "${REPO_DIR}/export_ada_trt.py" \
  --checkpoint "${BEST_CKPT}" \
  --use_ema \
  --gpu_profile 4070m \
  --precision int8 \
  --calib_tsv "${DATA_DIR}/valid_balanced_2k.tsv" \
  --spm_model "${DATA_DIR}/pan_16k.model" \
  --output_dir "${SAVE_DIR}/export_4070m_int8"

python3 "${REPO_DIR}/export_ada_trt.py" \
  --checkpoint "${BEST_CKPT}" \
  --use_ema \
  --gpu_profile 4080 \
  --precision fp8 \
  --calib_tsv "${DATA_DIR}/valid_balanced_2k.tsv" \
  --spm_model "${DATA_DIR}/pan_16k.model" \
  --output_dir "${SAVE_DIR}/export_4080_fp8"

echo ""
echo "[DONE] Full 15k-step training, 3-slice eval, and Ada exports saved in: ${SAVE_DIR}"
