#!/usr/bin/env python3
"""
Build Pan Next-Gen Balanced Two-Stage Training Datasets (pan-v7-nextgen):
  - Incorporates clean-v6.1 sources, W3, colloquial_en_zh, 8 synthetic_en_zh pools,
    and bible_en_zh_clean (21 total pools).
  - Stage 1 (train_v2_stage1_lex_warmup.tsv): 560,000 rows (9.8% lexical anchors + 90.2% natural)
  - Stage 2 (train_v2_stage2_natural.tsv):    540,000 rows (100% natural, max oversampling <= 1.50x)
  - Also writes identical data/mix/stage2.tsv and data/mix/mix.json.
  - Guarantees 0 exact EN/ZH overlap and 0 13-word EN / 20-CJK ZH n-gram overlap against
    valid_balanced_clean.tsv, valid_slices/*, and eval_slice_*.tsv.
"""
import hashlib
import json
import os
import random
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
SRC = os.path.join(DATA, 'sources')
PAR = os.path.join(DATA, 'parallel')
SYN = os.path.join(PAR, 'synthetic_en_zh')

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
ASCII_ALPHA_RE = re.compile(r'[A-Za-z]')
CJK_RE = re.compile(r'[\u4e00-\u9fff]')
MAX_TOK_LEN = 192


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


def load_optional_spm():
    spm_path = os.path.join(DATA, 'pan_12k_v3.model')
    if not os.path.exists(spm_path):
        return None
    try:
        import sentencepiece as spm
        return spm.SentencePieceProcessor(model_file=spm_path)
    except Exception:
        return None


def filter_leak(rows: list, bl: set) -> list:
    return [(en, zh) for en, zh in rows if norm_key(en) not in bl and not is_edit_instruction_leak(en, zh)]


def filter_pool(
    rows: list,
    held_en: set,
    held_zh: set,
    ngrams,
    seen: set,
    stats: dict,
    name: str,
    sp=None,
    dedup_by_pair: bool = False,
) -> list:
    c = Counter()
    kept = []
    for en, zh in rows:
        if not ASCII_ALPHA_RE.search(en) or not CJK_RE.search(zh):
            c['bad_script'] += 1
            continue
        if '占位文本' in zh and 'placeholder' not in en.lower():
            c['placeholder'] += 1
            continue
        if is_edit_instruction_leak(en, zh):
            c['edit_leak'] += 1
            continue
        ek = norm_key(en)
        zk = normalized_dedup_key(zh)
        if ek in held_en:
            c['held_en'] += 1
            continue
        if zk in held_zh:
            c['held_zh'] += 1
            continue
        if (
            is_decontaminated_hit(clean_text_q02(en, 'en'), *ngrams)
            or is_decontaminated_hit(clean_text_q02(zh, 'zh'), *ngrams)
        ):
            c['ngram_leak'] += 1
            continue
        dedup_key = (ek, zk) if dedup_by_pair else ek
        if dedup_key in seen:
            c['cross_dup'] += 1
            continue
        seen.add(dedup_key)
        kept.append((en, zh))

    if sp is not None and kept:
        filtered = []
        chunk_size = 4096
        for i in range(0, len(kept), chunk_size):
            chunk = kept[i:i + chunk_size]
            texts = [t for en, zh in chunk for t in (en, zh)]
            encoded = sp.encode(texts, out_type=int, num_threads=4)
            for (en, zh), x, y in zip(chunk, encoded[::2], encoded[1::2]):
                if not x or not y or len(x) > MAX_TOK_LEN or len(y) + 1 > MAX_TOK_LEN:
                    c['overlong'] += 1
                else:
                    filtered.append((en, zh))
        kept = filtered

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


def compute_avg_tgt_tokens(pools: dict, sp) -> dict:
    if sp is None:
        return {}
    avg = {}
    for name, rows in pools.items():
        if not rows:
            avg[name] = 0.0
            continue
        tot = 0
        chunk_size = 4096
        for i in range(0, len(rows), chunk_size):
            zhs = [zh for _, zh in rows[i:i + chunk_size]]
            enc = sp.encode(zhs, out_type=int, num_threads=4)
            tot += sum(len(y) + 1 for y in enc)
        avg[name] = tot / len(rows)
    return avg


def main():
    rng = random.Random(42)
    held_en, held_zh, ngrams, eval_files = load_eval_filters()
    sp = load_optional_spm()
    print(
        f'[init] eval files={len(eval_files)}, en_keys={len(held_en):,}, '
        f'zh_keys={len(held_zh):,}, spm={"pan_12k_v3" if sp else "none"}'
    )

    seen_en = set()
    seen_lex_pair = set()
    filter_stats = {}

    pool_specs = [
        # Spoken/Chat
        ('chat_v2_1_spoken', os.path.join(SRC, 'chat_v2_1_spoken_10k.tsv'), 0, 1),
        ('chat_v2_wave1',    os.path.join(SRC, 'chat_v2_wave1_10k.tsv'), 0, 1),
        ('colloquial_v2',    os.path.join(PAR, 'colloquial_en_zh.tsv'), 0, 1),
        ('syn_daily',        os.path.join(SYN, 'daily.tsv'), 0, 1),
        ('syn_social',       os.path.join(SYN, 'social.tsv'), 0, 1),
        ('syn_travel',       os.path.join(SYN, 'travel.tsv'), 0, 1),
        ('cc0_chat_social',  os.path.join(SRC, 'cc0_chat_social_50k.tsv'), 0, 1),
        # News/Long/Complex/Literary
        ('syn_news',         os.path.join(SYN, 'news.tsv'), 0, 1),
        ('syn_complex',      os.path.join(SYN, 'complex.tsv'), 0, 1),
        ('long_news_w2',     os.path.join(SRC, 'pan_pd_long_news_w2_17k.tsv'), 0, 1),
        ('long_news_w3',     os.path.join(SRC, 'pan_pd_long_news_w3_17k.tsv'), 0, 1),
        ('bible_web',        os.path.join(SRC, 'bible_en_zh_clean.tsv'), 0, 1),
        # General PD & Examples
        ('dict_sent',        os.path.join(SRC, 'pan_stage1_dict_sent_10k.tsv'), 0, 1),
        ('pd_balanced',      os.path.join(SRC, 'pd_balanced_100k.tsv'), 0, 1),
        # Business/UI/Format/Legal/IT
        ('syn_ui',           os.path.join(SYN, 'ui.tsv'), 0, 1),
        ('syn_format',       os.path.join(SYN, 'format.tsv'), 0, 1),
        ('syn_business',     os.path.join(SYN, 'business.tsv'), 0, 1),
        ('train_97k',        os.path.join(SRC, 'train_97k_cleaned.tsv'), 0, 1),
        # Academic STEM
        ('arxiv_201k',       os.path.join(SRC, 'cc0_en_zh_201k.tsv'), 0, 1),
    ]

    pools = {}
    for name, path, sc, tc in pool_specs:
        pools[name] = filter_pool(
            load_2col(path, src_col=sc, tgt_col=tc),
            held_en, held_zh, ngrams, seen_en, filter_stats, name, sp=sp, dedup_by_pair=False,
        )

    # Stage 1 lexical anchors: dedup by (norm_en, norm_zh) to preserve polysemous senses
    s_dict_gloss = load_2col(os.path.join(SRC, 'pan_stage1_dict_gloss_10k.tsv'))
    s_dict_seed = load_2col(os.path.join(SRC, 'pan_pd_cc0_bilingual_dict_seed.tsv'), src_col=1, tgt_col=2)
    s_lex_all = filter_pool(
        s_dict_gloss + s_dict_seed,
        held_en, held_zh, ngrams, seen_lex_pair, filter_stats, 'lex_anchors', sp=sp, dedup_by_pair=True,
    )

    print(f'[sources] total unique natural pairs={sum(len(v) for v in pools.values()):,}, lex_anchors={len(s_lex_all):,}')
    for k, v in filter_stats.items():
        dropped = v['input'] - v['kept']
        print(f'[pool] {k:18s}: kept={v["kept"]:7d} / {v["input"]:7d} (dropped={dropped:5d})')

    # Stage 1: Lexical Warmup + Broad Foundation (560,000 rows)
    s1_spoken_fixed = {
        'chat_v2_1_spoken': len(pools['chat_v2_1_spoken']),
        'chat_v2_wave1': len(pools['chat_v2_wave1']),
        'colloquial_v2': len(pools['colloquial_v2']),
        'syn_daily': len(pools['syn_daily']),
        'syn_social': len(pools['syn_social']),
        'syn_travel': len(pools['syn_travel']),
    }
    s1_news_fixed = {
        'syn_news': len(pools['syn_news']),
        'syn_complex': len(pools['syn_complex']),
        'bible_web': len(pools['bible_web']),
        'long_news_w2': min(16000, len(pools['long_news_w2'])),
    }
    s1_biz_fixed = {
        'syn_ui': len(pools['syn_ui']),
        'syn_format': len(pools['syn_format']),
        'syn_business': len(pools['syn_business']),
    }
    stage1_mix = {
        'lex_anchors': 55000,
        **s1_spoken_fixed,
        'cc0_chat_social': 160000 - sum(s1_spoken_fixed.values()),
        **s1_news_fixed,
        'long_news_w3': 65000 - sum(s1_news_fixed.values()),
        'dict_sent': len(pools['dict_sent']),
        'pd_balanced': 105000 - len(pools['dict_sent']),
        **s1_biz_fixed,
        'train_97k': 100000 - sum(s1_biz_fixed.values()),
        'arxiv_201k': 75000,
    }
    assert sum(stage1_mix.values()) == 560000, sum(stage1_mix.values())
    assert all(v >= 0 for v in stage1_mix.values()), stage1_mix

    stage1 = sample_n(s_lex_all, stage1_mix['lex_anchors'], rng)
    for name, count in stage1_mix.items():
        if name != 'lex_anchors':
            stage1.extend(sample_n(pools[name], count, rng))
    rng.shuffle(stage1)

    # Stage 2: Pure Natural Sentences (540,000 rows, ZERO bare dictionary glosses)
    s2_spoken_fixed = {
        'chat_v2_1_spoken': 13000,
        'chat_v2_wave1': 12000,
        'colloquial_v2': len(pools['colloquial_v2']),
        'syn_daily': len(pools['syn_daily']),
        'syn_social': len(pools['syn_social']),
        'syn_travel': len(pools['syn_travel']),
    }
    s2_news_fixed = {
        'syn_news': 22000,
        'syn_complex': 14000,
        'long_news_w2': 19500,
        'bible_web': 3500,
    }
    s2_biz_fixed = {
        'syn_ui': len(pools['syn_ui']),
        'syn_format': 12000,
        'syn_business': 13000,
    }
    stage2_mix = {
        **s2_spoken_fixed,
        'cc0_chat_social': 175000 - sum(s2_spoken_fixed.values()),
        **s2_news_fixed,
        'long_news_w3': 80000 - sum(s2_news_fixed.values()),
        'dict_sent': 10000,
        'pd_balanced': 97000,
        **s2_biz_fixed,
        'train_97k': 100000 - sum(s2_biz_fixed.values()),
        'arxiv_201k': 78000,
    }
    assert sum(stage2_mix.values()) == 540000, sum(stage2_mix.values())
    assert all(v >= 0 for v in stage2_mix.values()), stage2_mix

    print('\n[stage2 oversampling check]')
    for name, count in stage2_mix.items():
        ratio = count / len(pools[name])
        print(f'  {name:18s}: {count:6d} / {len(pools[name]):6d} ({ratio:.3f}x)')
        assert ratio <= 1.50, f'Oversampling exceeded 1.50x for {name}: {ratio:.3f}x'

    stage2 = []
    for name, count in stage2_mix.items():
        stage2.extend(sample_n(pools[name], count, rng))
    rng.shuffle(stage2)
    stage2_unique = len(set(stage2))

    # Domain summary for Stage 2 (row share + target-token share)
    domain_groups = {
        'spoken_chat': ['chat_v2_1_spoken', 'chat_v2_wave1', 'colloquial_v2', 'syn_daily', 'syn_social', 'syn_travel', 'cc0_chat_social'],
        'news_long_complex_lit': ['syn_news', 'syn_complex', 'long_news_w2', 'long_news_w3', 'bible_web'],
        'general_pd': ['dict_sent', 'pd_balanced'],
        'biz_ui_format_legal': ['syn_ui', 'syn_format', 'syn_business', 'train_97k'],
        'academic_stem': ['arxiv_201k'],
    }
    avg_tgt = compute_avg_tgt_tokens(pools, sp)
    tot_est_tgt_tok = sum(stage2_mix[n] * avg_tgt[n] for n in stage2_mix) if avg_tgt else 0.0
    stage2_domain_summary = {}
    print('\n[stage2 domain summary]')
    for dom, members in domain_groups.items():
        dom_rows = sum(stage2_mix[n] for n in members)
        dom_row_pct = 100.0 * dom_rows / len(stage2)
        entry = {'rows': dom_rows, 'row_pct': round(dom_row_pct, 2)}
        if tot_est_tgt_tok > 0:
            dom_tok = sum(stage2_mix[n] * avg_tgt[n] for n in members)
            entry['est_tgt_tokens'] = int(round(dom_tok))
            entry['tgt_token_pct'] = round(100.0 * dom_tok / tot_est_tgt_tok, 2)
            print(f'  {dom:22s}: {dom_rows:6d} rows ({dom_row_pct:5.2f}%) | est_tgt_tok={entry["est_tgt_tokens"]:10,d} ({entry["tgt_token_pct"]:5.2f}%)')
        else:
            print(f'  {dom:22s}: {dom_rows:6d} rows ({dom_row_pct:5.2f}%)')
        stage2_domain_summary[dom] = entry

    p_s1 = os.path.join(DATA, 'train_v2_stage1_lex_warmup.tsv')
    p_s2 = os.path.join(DATA, 'train_v2_stage2_natural.tsv')
    with open(p_s1, 'w', encoding='utf-8') as f:
        for en, zh in stage1:
            f.write(f'{en}\t{zh}\n')
    with open(p_s2, 'w', encoding='utf-8') as f:
        for en, zh in stage2:
            f.write(f'{en}\t{zh}\n')

    # Write identical data/mix/stage2.tsv and data/mix/mix.json
    mix_dir = os.path.join(DATA, 'mix')
    os.makedirs(mix_dir, exist_ok=True)
    p_mix_s2 = os.path.join(mix_dir, 'stage2.tsv')
    shutil.copyfile(p_s2, p_mix_s2)
    mix_meta = {
        'version': 'pan-v7-nextgen-stage2',
        'total_rows': len(stage2),
        'distinct_pairs': stage2_unique,
        'seed': 42,
        'counts': stage2_mix,
        'domain_summary': stage2_domain_summary,
    }
    with open(os.path.join(mix_dir, 'mix.json'), 'w', encoding='utf-8') as f:
        json.dump(mix_meta, f, indent=2, ensure_ascii=False)
        f.write('\n')

    cfg = {
        'version': 'pan-v7-nextgen-balanced',
        'stage1_total': len(stage1),
        'stage1_unique_pairs': len(set(stage1)),
        'stage1_mix': stage1_mix,
        'stage2_total': len(stage2),
        'stage2_unique_pairs': stage2_unique,
        'stage2_mix': stage2_mix,
        'stage2_domain_summary': stage2_domain_summary,
        'eval_blacklist_size': len(held_en),
        'eval_zh_blacklist_size': len(held_zh),
        'max_tok_len': MAX_TOK_LEN,
        'filter_stats': filter_stats,
    }
    with open(os.path.join(DATA, 'sampling_config_v2.json'), 'w', encoding='utf-8') as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
        f.write('\n')

    print(f'\n[done] Stage 1: {len(stage1):,} rows ({len(set(stage1)):,} distinct) -> {p_s1}')
    print(f'[done] Stage 2: {len(stage2):,} rows ({stage2_unique:,} distinct) -> {p_s2}')
    print(f'[done] Mix S2 : {len(stage2):,} rows -> {p_mix_s2}')


if __name__ == '__main__':
    main()
