#!/usr/bin/env python3
"""
Build Pan v2.1 / v3 Two-Stage Training Datasets from pan-clean-v6.1 sources:
  - Stage 1 (train_v2_stage1_lex_warmup.tsv): 395k rows (lexical anchors + balanced natural sentences)
  - Stage 2 (train_v2_stage2_natural.tsv):    380k rows (100% natural sentences, 31.6% Chat/Spoken incl. colloquial_en_zh)
  - Guarantees 0 exact EN/ZH overlap, 0 13-word EN / 20-CJK ZH n-gram overlap against
    valid_balanced_clean.tsv, valid_slices/*, and eval_slice_*.tsv, and 0 cross-file EN duplicates.
"""
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
SRC = os.path.join(DATA, 'sources')

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from prepare_corpus import (
    clean_text_q02,
    is_decontaminated_hit,
    load_decontam_ngrams,
    normalized_dedup_key,
)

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


def get_eval_files() -> list[str]:
    eval_files = [
        os.path.join(DATA, 'valid_balanced_clean.tsv'),
        os.path.join(DATA, 'eval_slice_a_ui.tsv'),
        os.path.join(DATA, 'eval_slice_b_hard_long.tsv'),
        os.path.join(DATA, 'eval_slice_c_entities.tsv'),
    ]
    vs_dir = os.path.join(DATA, 'valid_slices')
    if os.path.isdir(vs_dir):
        for fn in sorted(os.listdir(vs_dir)):
            if fn.endswith('.tsv'):
                eval_files.append(os.path.join(vs_dir, fn))
    return [p for p in eval_files if os.path.exists(p)]


def load_eval_blacklist() -> set:
    bl = set()
    for p in get_eval_files():
        for en, _ in load_2col(p):
            bl.add(norm_key(en))
    return bl


def load_eval_filters():
    eval_files = get_eval_files()
    held_en = set()
    held_zh = set()
    for p in eval_files:
        for en, zh in load_2col(p):
            held_en.add(norm_key(en))
            held_zh.add(normalized_dedup_key(zh))
    ngrams = load_decontam_ngrams([Path(p) for p in eval_files])
    return held_en, held_zh, ngrams, eval_files


def filter_leak(rows: list, bl: set) -> list:
    return [(en, zh) for en, zh in rows if norm_key(en) not in bl and not is_edit_instruction_leak(en, zh)]


def filter_pool(
    rows: list,
    held_en: set,
    held_zh: set,
    ngrams,
    seen_en: set,
    stats: dict,
    name: str,
) -> list:
    c = Counter()
    kept = []
    for en, zh in rows:
        ek = norm_key(en)
        if ek in held_en:
            c['held_en'] += 1
        elif normalized_dedup_key(zh) in held_zh:
            c['held_zh'] += 1
        elif is_edit_instruction_leak(en, zh):
            c['edit_leak'] += 1
        elif (
            is_decontaminated_hit(clean_text_q02(en, 'en'), *ngrams)
            or is_decontaminated_hit(clean_text_q02(zh, 'zh'), *ngrams)
        ):
            c['ngram_leak'] += 1
        elif ek in seen_en:
            c['cross_dup'] += 1
        else:
            seen_en.add(ek)
            kept.append((en, zh))
    c['input'] = len(rows)
    c['kept'] = len(kept)
    stats[name] = dict(c)
    return kept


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
    held_en, held_zh, ngrams, eval_files = load_eval_filters()
    print(f'[init] eval files={len(eval_files)}, en_keys={len(held_en):,}, zh_keys={len(held_zh):,}')

    seen_en = set()
    filter_stats = {}

    # Load all source pools in priority order (0 exact EN/ZH, 0 n-gram leak, 0 cross-file EN dup)
    s_spoken_v21 = filter_pool(
        load_2col(os.path.join(SRC, 'chat_v2_1_spoken_10k.tsv')),
        held_en, held_zh, ngrams, seen_en, filter_stats, 'spoken_v21',
    )
    s_chat_v2 = filter_pool(
        load_2col(os.path.join(SRC, 'chat_v2_wave1_10k.tsv')),
        held_en, held_zh, ngrams, seen_en, filter_stats, 'chat_v2',
    )
    s_colloquial = filter_pool(
        load_2col(os.path.join(DATA, 'parallel', 'colloquial_en_zh.tsv')),
        held_en, held_zh, ngrams, seen_en, filter_stats, 'colloquial_en_zh',
    )
    s_chat_50k = filter_pool(
        load_2col(os.path.join(SRC, 'cc0_chat_social_50k.tsv')),
        held_en, held_zh, ngrams, seen_en, filter_stats, 'chat_50k',
    )
    s_long_news = filter_pool(
        load_2col(os.path.join(SRC, 'pan_pd_long_news_w2_17k.tsv')),
        held_en, held_zh, ngrams, seen_en, filter_stats, 'long_news_w2',
    )
    s_dict_sent = filter_pool(
        load_2col(os.path.join(SRC, 'pan_stage1_dict_sent_10k.tsv')),
        held_en, held_zh, ngrams, seen_en, filter_stats, 'dict_sent',
    )
    s_pd_100k = filter_pool(
        load_2col(os.path.join(SRC, 'pd_balanced_100k.tsv')),
        held_en, held_zh, ngrams, seen_en, filter_stats, 'pd_100k',
    )
    s_ui_97k = filter_pool(
        load_2col(os.path.join(SRC, 'train_97k_cleaned.tsv')),
        held_en, held_zh, ngrams, seen_en, filter_stats, 'ui_97k',
    )
    s_arxiv_201k = filter_pool(
        load_2col(os.path.join(SRC, 'cc0_en_zh_201k.tsv')),
        held_en, held_zh, ngrams, seen_en, filter_stats, 'arxiv_201k',
    )

    # Stage 1 lexical anchors
    s_dict_gloss = load_2col(os.path.join(SRC, 'pan_stage1_dict_gloss_10k.tsv'))
    s_dict_seed = load_2col(os.path.join(SRC, 'pan_pd_cc0_bilingual_dict_seed.tsv'), src_col=1, tgt_col=2)
    s_lex_all = filter_pool(
        s_dict_gloss + s_dict_seed,
        held_en, held_zh, ngrams, seen_en, filter_stats, 'lex_anchors',
    )

    print(
        f'[sources] ui_97k={len(s_ui_97k):,}, chat_50k={len(s_chat_50k):,}, '
        f'pd_100k={len(s_pd_100k):,}, arxiv_201k={len(s_arxiv_201k):,}'
    )
    print(
        f'[sources] chat_v2={len(s_chat_v2):,}, spoken_v21={len(s_spoken_v21):,}, '
        f'colloquial={len(s_colloquial):,}, dict_sent={len(s_dict_sent):,}, '
        f'long_news={len(s_long_news):,}, lex_anchors={len(s_lex_all):,}'
    )
    for k, v in filter_stats.items():
        dropped = v['input'] - v['kept']
        if dropped:
            print(f'[filter] {k:18s}: {v}')

    # Stage 1: Lexical Warmup + Broad Foundation (395,000 rows)
    stage1_mix = {
        'lex_anchors_18k': 55080,
        'spoken_v21_11k': 21862,
        'chat_v2_10k': 19996,
        'dict_sent_10k': 19992,
        'long_news_17k': 28000,
        'chat_social_50k': 50661,
        'pd_balanced_100k': 93749,
        'ui_ent_cli_97k': 55000,
        'arxiv_201k': 50660,
    }
    assert sum(stage1_mix.values()) == 395000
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

    # Stage 2: Pure Natural Sentences (380,000 rows, ZERO bare dictionary glosses)
    # Chat/Spoken total = 120,000 (31.6%), incorporating colloquial_en_zh at 1.0x
    colloquial_n = min(len(s_colloquial), 6947)
    stage2_mix = {
        'spoken_v21_11k': 32793,
        'chat_v2_10k': 24995,
        'colloquial_en_zh': colloquial_n,
        'chat_social_50k': 62212 - colloquial_n,
        'long_news_17k': 28000,
        'dict_sent_10k': 22925,
        'pd_balanced_100k': 97000,
        'ui_ent_cli_97k': 55000,
        'arxiv_201k': 57075,
    }
    assert sum(stage2_mix.values()) == 380000
    stage2 = (
        sample_n(s_spoken_v21, stage2_mix['spoken_v21_11k'], rng)
        + sample_n(s_chat_v2, stage2_mix['chat_v2_10k'], rng)
        + sample_n(s_colloquial, stage2_mix['colloquial_en_zh'], rng)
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
        'version': 'pan-clean-v6.1-v2-mix-filtered',
        'stage1_total': len(stage1),
        'stage1_mix': stage1_mix,
        'stage2_total': len(stage2),
        'stage2_mix': stage2_mix,
        'eval_blacklist_size': len(held_en),
        'eval_zh_blacklist_size': len(held_zh),
        'filter_stats': filter_stats,
    }
    with open(os.path.join(DATA, 'sampling_config_v2.json'), 'w', encoding='utf-8') as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
        f.write('\n')

    print(f'[done] Stage 1: {len(stage1):,} rows -> {p_s1}')
    print(f'[done] Stage 2: {len(stage2):,} rows -> {p_s2}')


if __name__ == '__main__':
    main()
