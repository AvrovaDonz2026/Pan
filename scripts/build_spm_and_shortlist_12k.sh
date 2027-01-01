#!/usr/bin/env bash
set -euo pipefail

# Build clean V=12,288 Shared SentencePiece (Unigram, NFKC) & High-Recall k=512 Shortlist for Pan v3 (d_ff=768)
# Trains the tokenizer on STAGE2_TSV (pure natural parallel sentences, 0 bare dictionary glosses)
# while keeping legacy data/pan_16k_v2.* and data/shortlist_k512_v2.json untouched.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_DIR="${ROOT_DIR}/data"
REPO_DIR="${ROOT_DIR}"

STAGE1_TSV="${1:-${DATA_DIR}/train_v2_stage1_lex_warmup.tsv}"
STAGE2_TSV="${2:-${DATA_DIR}/train_v2_stage2_natural.tsv}"
SPM_PREFIX="${3:-${DATA_DIR}/pan_12k_v3}"
SHORTLIST_OUT="${4:-${DATA_DIR}/shortlist_k512_12k_v3.json}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
read -r -a PY_CMD <<< "${PYTHON_BIN}"

echo "================================================================"
echo " [1/2] Training Clean V=12,288 Shared SentencePiece (Unigram, NFKC)"
echo "       Input : ${STAGE2_TSV} (natural parallel sentences)"
echo "       Prefix: ${SPM_PREFIX}"
echo "================================================================"
"${PY_CMD[@]}" "${REPO_DIR}/train_spm.py" \
  --input "${STAGE2_TSV}" \
  --input_mode tsv \
  --src_col 0 \
  --tgt_col 1 \
  --model_prefix "${SPM_PREFIX}" \
  --vocab_size 12288 \
  --model_type unigram \
  --character_coverage 0.9995 \
  --max_sentencepiece_length 12 \
  --clean_vocab_noise \
  --normalization_rule_name nmt_nfkc \
  --pad_id 0 --bos_id 1 --eos_id 2 --unk_id 3

echo ""
echo "================================================================"
echo " [2/2] Encoding Stage1+Stage2 Union & Building High-Recall Shortlist"
echo "       Output: ${SHORTLIST_OUT}"
echo "================================================================"
TMP_IDS="$(mktemp /tmp/pan_v3_12k_tokids_XXXXXX.tsv)"
trap 'rm -f "${TMP_IDS}"' EXIT

"${PY_CMD[@]}" - "${STAGE1_TSV}" "${STAGE2_TSV}" "${SPM_PREFIX}.model" "${TMP_IDS}" << 'EOF'
import sys, sentencepiece as spm
s1, s2, spm_model, out_ids = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
sp = spm.SentencePieceProcessor(model_file=spm_model)
seen = set()
cnt = 0
with open(out_ids, "w", encoding="utf-8") as fout:
    for path in (s1, s2):
        with open(path, "r", encoding="utf-8") as fin:
            for line in fin:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) < 2:
                    continue
                key = (parts[0], parts[1])
                if key in seen:
                    continue
                seen.add(key)
                s_ids = sp.encode(parts[0], out_type=int)
                t_ids = sp.encode(parts[1], out_type=int)
                if s_ids and t_ids:
                    fout.write(" ".join(map(str, s_ids)) + "\t" + " ".join(map(str, t_ids)) + "\n")
                    cnt += 1
print(f"Encoded {cnt:,} unique parallel pairs -> {out_ids}")
EOF

"${PY_CMD[@]}" "${REPO_DIR}/shortlist_and_quant.py" \
  --mode shortlist \
  --parallel_tsv "${TMP_IDS}" \
  --shortlist_out "${SHORTLIST_OUT}" \
  --vocab_size 12288 \
  --shortlist_top_k 64 \
  --global_top_k 256 \
  --scoring pmi_cond

echo "Done! Artifacts ready: ${SPM_PREFIX}.model, ${SPM_PREFIX}.vocab, ${SHORTLIST_OUT}"
