#!/usr/bin/env python3
"""
Build Pan v2.1 Two-Stage Training Datasets (~494k surgically cleaned pool):
  - Stage 1 (train_v2_stage1_lex_warmup.tsv): ~395k rows (13.9% lexical anchors + 86.1% balanced natural sentences)
  - Stage 2 (train_v2_stage2_natural.tsv):    ~380k rows (100% natural sentences, 31.6% Chat/Spoken incl. 3x zero-AI spoken)
  - Guarantees 0 overlap with valid_balanced_clean.tsv, valid_slices/*, and eval_slice_*.tsv.
"""
import hashlib
import json
import os
import random
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
SRC = os.path.join(DATA, 'sources')

CTRL_RE = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]')
EDIT_PREFIX_RE = re.compile(r'^(?:将|把|请将|请把|应将|建议将|改为|替换为|修改为|修正为)')
EDIT_VERB_RE = re.compile(r'(?:改为|替换为|修改为|修正为|删去)')
EN_REVISE_PREFIX_RE = re.compile(r'^(?:revise\s+to\s+read|amend|replace)\b', re.IGNORECASE)


def is_edit_instruction_leak(en: str, zh: str) -> bool:
    """Detect leaked LLM edit-instruction targets without dropping genuine revisions."""
    return bool(
        EDIT_PREFIX_RE.search(zh)
        and EDIT_VERB_RE.search(zh)
        and len(zh) < 0.25 * len(en)
        and not EN_REVISE_PREFIX_RE.search(en.strip())
    )


def norm_key(s: str) -> str:
    return hashlib.md5(re.sub(r'[^a-z0-9]+', ' ', s.lower().strip()).strip().encode('utf-8')).hexdigest()


def load_2col(path: str, src_col: int = 0, tgt_col: int = 1) -> list:
    rows = []
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = CTRL_RE.sub('', line).strip()
            if not line:
                continue
            parts = line.split('\t')
            if len(parts) <= max(src_col, tgt_col):
                continue
            en, zh = parts[src_col].strip(), parts[tgt_col].strip()
            if en and zh:
                rows.append((en, zh))
    return rows


def load_eval_blacklist() -> set:
    bl = set()
    eval_files = [
        os.path.join(DATA, 'valid_balanced_clean.tsv'),
        os.path.join(DATA, 'eval_slice_a_ui.tsv'),
        os.path.join(DATA, 'eval_slice_b_hard_long.tsv'),
        os.path.join(DATA, 'eval_slice_c_entities.tsv'),
    ]
    vs_dir = os.path.join(DATA, 'valid_slices')
    if os.path.isdir(vs_dir):
        for fn in os.listdir(vs_dir):
            if fn.endswith('.tsv'):
                eval_files.append(os.path.join(vs_dir, fn))
    for p in eval_files:
        if os.path.exists(p):
            for en, _ in load_2col(p):
                bl.add(norm_key(en))
    return bl


def filter_leak(rows: list, bl: set) -> list:
    return [(en, zh) for en, zh in rows if norm_key(en) not in bl and not is_edit_instruction_leak(en, zh)]


def sample_n(rows: list, n: int, rng: random.Random) -> list:
    if not rows or n <= 0:
        return []
    out = []
    full_reps = n // len(rows)
    rem = n % len(rows)
    for _ in range(full_reps):
        out.extend(rows)
    if rem > 0:
        out.extend(rng.sample(rows, rem))
    return out


def main():
    rng = random.Random(42)
    bl = load_eval_blacklist()
    print(f'[init] eval blacklist keys: {len(bl):,}')

    # Load all 10 cleaned source pools (0 leakage against eval/valid)
    s_ui_97k = filter_leak(load_2col(os.path.join(SRC, 'train_97k_cleaned.tsv')), bl)
    s_chat_50k = filter_leak(load_2col(os.path.join(SRC, 'cc0_chat_social_50k.tsv')), bl)
    s_pd_100k = filter_leak(load_2col(os.path.join(SRC, 'pd_balanced_100k.tsv')), bl)
    s_arxiv_201k = filter_leak(load_2col(os.path.join(SRC, 'cc0_en_zh_201k.tsv')), bl)

    s_chat_v2 = filter_leak(load_2col(os.path.join(SRC, 'chat_v2_wave1_10k.tsv')), bl)
    s_spoken_v21 = filter_leak(load_2col(os.path.join(SRC, 'chat_v2_1_spoken_10k.tsv')), bl)
    s_dict_sent = filter_leak(load_2col(os.path.join(SRC, 'pan_stage1_dict_sent_10k.tsv')), bl)
    s_long_news = filter_leak(load_2col(os.path.join(SRC, 'pan_pd_long_news_w2_17k.tsv')), bl)

    # Stage 1 lexical anchors
    s_dict_gloss = filter_leak(load_2col(os.path.join(SRC, 'pan_stage1_dict_gloss_10k.tsv')), bl)
    s_dict_seed = filter_leak(load_2col(os.path.join(SRC, 'pan_pd_cc0_bilingual_dict_seed.tsv'), src_col=1, tgt_col=2), bl)
    s_lex_all = s_dict_gloss + s_dict_seed

    print(f'[sources] ui_97k={len(s_ui_97k):,}, chat_50k={len(s_chat_50k):,}, pd_100k={len(s_pd_100k):,}, arxiv_201k={len(s_arxiv_201k):,}')
    print(f'[sources] chat_v2={len(s_chat_v2):,}, spoken_v21={len(s_spoken_v21):,}, dict_sent={len(s_dict_sent):,}, long_news={len(s_long_news):,}, lex_anchors={len(s_lex_all):,}')

    # Stage 1: Lexical Warmup + Broad Foundation (~395,000 rows)
    stage1_mix = {
        'lex_anchors_18k': 55080,       # 3.0x (13.9%)
        'spoken_v21_11k': 21862,        # 2.0x (5.5%)
        'chat_v2_10k': 19996,           # 2.0x (5.1%)
        'dict_sent_10k': 19992,         # 2.0x (5.1%)
        'long_news_17k': 33660,         # 2.0x (8.5%)
        'chat_social_50k': 50661,       # 1.0x (12.8%)
        'pd_balanced_100k': 93749,      # 0.94x (23.7%)
        'ui_ent_cli_97k': 55000,        # 0.71x (13.9%)
        'arxiv_201k': 45000,            # 0.22x (11.4%)
    }
    stage1 = (
        sample_n(s_lex_all, stage1_mix['lex_anchors_18k'], rng)
        + sample_n(s_spoken_v21, stage1_mix['spoken_v21_11k'], rng)
        + sample_n(s_chat_v2, stage1_mix['chat_v2_10k'], rng)
        + sample_n(s_dict_sent, stage1_mix['dict_sent_10k'], rng)
        + sample_n(s_long_news, stage1_mix['long_news_17k'], rng)
        + sample_n(s_chat_50k, stage1_mix['chat_social_50k'], rng)
        + sample_n(s_pd_100k, stage1_mix['pd_balanced_100k'], rng)
        + sample_n(s_ui_97k, stage1_mix['ui_ent_cli_97k'], rng)
        + sample_n(s_arxiv_201k, stage1_mix['arxiv_201k'], rng)
    )
    rng.shuffle(stage1)

    # Stage 2: Pure Natural Sentences (~380,000 rows, ZERO bare dictionary glosses)
    # Chat/Spoken total = 120,000 (31.6%), led by zero-AI spoken_v21 (3.0x)
    stage2_mix = {
        'spoken_v21_11k': 32793,        # 3.0x (8.6%)
        'chat_v2_10k': 24995,           # 2.5x (6.6%)
        'chat_social_50k': 62212,       # 1.23x (16.4%) -> total Chat/Spoken = 31.6%
        'long_news_17k': 42075,         # 2.5x (11.1%)
        'dict_sent_10k': 22925,         # 2.29x (6.0%)  -> total Long/News/Context = 17.1%
        'pd_balanced_100k': 95000,      # 0.96x (25.0%)
        'ui_ent_cli_97k': 55000,        # 0.71x (14.5%)
        'arxiv_201k': 45000,            # 0.22x (11.8%)
    }
    stage2 = (
        sample_n(s_spoken_v21, stage2_mix['spoken_v21_11k'], rng)
        + sample_n(s_chat_v2, stage2_mix['chat_v2_10k'], rng)
        + sample_n(s_chat_50k, stage2_mix['chat_social_50k'], rng)
        + sample_n(s_long_news, stage2_mix['long_news_17k'], rng)
        + sample_n(s_dict_sent, stage2_mix['dict_sent_10k'], rng)
        + sample_n(s_pd_100k, stage2_mix['pd_balanced_100k'], rng)
        + sample_n(s_ui_97k, stage2_mix['ui_ent_cli_97k'], rng)
        + sample_n(s_arxiv_201k, stage2_mix['arxiv_201k'], rng)
    )
    rng.shuffle(stage2)

    p_s1 = os.path.join(DATA, 'train_v2_stage1_lex_warmup.tsv')
    p_s2 = os.path.join(DATA, 'train_v2_stage2_natural.tsv')
    with open(p_s1, 'w', encoding='utf-8') as f:
        for en, zh in stage1:
            f.write(f'{en}\t{zh}\n')
    with open(p_s2, 'w', encoding='utf-8') as f:
        for en, zh in stage2:
            f.write(f'{en}\t{zh}\n')

    cfg = {
        'version': 'pan-clean-v5-v2-mix-filtered',
        'stage1_total': len(stage1),
        'stage1_mix': stage1_mix,
        'stage2_total': len(stage2),
        'stage2_mix': stage2_mix,
        'eval_blacklist_size': len(bl),
    }
    with open(os.path.join(DATA, 'sampling_config_v2.json'), 'w', encoding='utf-8') as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
        f.write('\n')

    print(f'[done] Stage 1: {len(stage1):,} rows -> {p_s1}')
    print(f'[done] Stage 2: {len(stage2):,} rows -> {p_s2}')


if __name__ == '__main__':
    main()
