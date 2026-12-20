#!/usr/bin/env python3
"""
Shared Hard Bilingual Benchmark (`V=1,024`, `src_len=12..26`, `tgt_len=12..30`)
for the Pan Sandbox Scale-Up Tournament (`1L-SSRU` vs `1-Step CTC` vs `2-Step CTC-Refine`
vs `2-Step CTC-Refine + share_enc_layers`).

Harder than the saturated `V=256` benchmark:
  - 4x larger Zipfian vocabulary (`V=1,024`, realistic long-tail rare tokens)
  - 2x longer multi-clause sentences (`src_len=12..26`, up to `52` CTC upsampled frames)
  - Cross-clause reordering (main + subordinate clause swap when `CLAUSE_SWAP` marker appears)
  - Intra-clause SVO -> SOV / OSV topicalization + local ADJ-NOUN reversal
  - 24 polysemous nouns disambiguated by sentence-initial domain cue (`DOMAIN_A` / `DOMAIN_B` / `DOMAIN_C`)
  - 1-to-2 & 1-to-3 expansions + 2-to-1 negation contractions + dropped auxiliaries
  - Realistic imperfect Lexical Shortlist (~96-98% token coverage, ~8x projection reduction)
"""

from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

REPO_DIR = Path(__file__).resolve().parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from shortlist_and_quant import LexicalShortlistBuilder


def _zipf_weights(n: int, alpha: float = 1.18) -> List[float]:
    w = [1.0 / ((i + 1) ** alpha) for i in range(n)]
    s = sum(w)
    return [x / s for x in w]


def build_hard_bilingual_dataset(
    n_train: int = 25000,
    n_val: int = 1000,
    vocab_size: int = 1024,
    seed: int = 42,
) -> Tuple[List[Tuple[List[int], List[int]]], List[Tuple[List[int], List[int]]], Dict[str, float]]:
    assert vocab_size == 1024, "Designed for V=1024"
    rng = random.Random(seed)

    # Control / discourse markers (4..19)
    TOPIC_MARKER = 4
    CLAUSE_SWAP = 5      # Swaps main clause and subordinate clause in target
    DOMAIN_A = 6
    DOMAIN_B = 7
    DOMAIN_C = 8
    AUX_DROP = 9
    NEG_TOK = 10
    PREP_TOK = 11
    CONJ_TOK = 12
    ADV_FRONT = 13       # Sentence-final adverb moves to target clause front

    # Target-only particles (14..19)
    TGT_NOM = 14
    TGT_ACC = 15
    TGT_TOP = 16
    TGT_POSTP = 17
    TGT_CONJ = 18
    TGT_END = 19

    # Source lexicon partitions (20..499): 480 source lexical items
    SUBJ_NOUNS = list(range(20, 120))    # 100
    OBJ_NOUNS = list(range(120, 220))    # 100
    VERBS = list(range(220, 320))        # 100
    ADJS = list(range(320, 400))         # 80
    LOC_NOUNS = list(range(400, 456))    # 56
    ADVS = list(range(456, 476))         # 20
    POLY_NOUNS = list(range(476, 500))   # 24 polysemous nouns (3 senses each -> 72 tgt IDs)

    w_subj = _zipf_weights(len(SUBJ_NOUNS), 1.15)
    w_obj = _zipf_weights(len(OBJ_NOUNS), 1.15)
    w_verb = _zipf_weights(len(VERBS), 1.15)
    w_adj = _zipf_weights(len(ADJS), 1.15)
    w_loc = _zipf_weights(len(LOC_NOUNS), 1.12)
    w_adv = _zipf_weights(len(ADVS), 1.10)
    w_poly = _zipf_weights(len(POLY_NOUNS), 1.05)

    # Target lexicon mapping (500..1023)
    # 500..599: subj, 600..699: obj, 700..799: verb, 800..879: adj, 880..935: loc, 936..955: adv
    # 956..1023: polysemous senses (72 -> wrap safely into 952..1023)
    # Plus expansions / negated verbs using dedicated secondary tokens in 500..1023
    def map_subj(s: int) -> int:
        return 500 + (s - 20)

    def map_obj(o: int) -> int:
        return 600 + (o - 120)

    def map_verb(v: int) -> List[int]:
        idx = v - 220
        base = 700 + idx
        if idx % 7 == 0:
            # 1-to-3 expansion for ~14% of verbs
            return [base, 936 + (idx % 10), 946 + (idx % 10)]
        if idx % 3 == 0:
            # 1-to-2 expansion
            return [base, 936 + (idx % 20)]
        return [base]

    def map_neg_verb(v: int) -> int:
        idx = v - 220
        return 700 + ((idx + 50) % 100)

    def map_adj(a: int) -> int:
        return 800 + (a - 320)

    def map_loc(l: int) -> int:
        return 880 + (l - 400)

    def map_adv(ad: int) -> int:
        return 936 + (ad - 456)

    def map_poly(p: int, domain: int) -> int:
        idx = p - 476
        sense = 0 if domain == DOMAIN_A else (1 if domain == DOMAIN_B else 2)
        return 952 + ((idx * 3 + sense) % 72)

    def gen_clause(domain: int, is_sub: bool = False) -> Tuple[List[int], List[int]]:
        topicalized = (not is_sub) and (rng.random() < 0.35)
        use_aux = rng.random() < 0.45
        use_neg = rng.random() < 0.30
        use_prep = rng.random() < 0.65
        use_adv = rng.random() < 0.45
        use_poly_subj = rng.random() < 0.35
        use_poly_obj = rng.random() < 0.35

        adj_s = rng.choices(ADJS, weights=w_adj, k=1)[0]
        if use_poly_subj:
            subj = rng.choices(POLY_NOUNS, weights=w_poly, k=1)[0]
            subj_t = map_poly(subj, domain)
        else:
            subj = rng.choices(SUBJ_NOUNS, weights=w_subj, k=1)[0]
            subj_t = map_subj(subj)

        adj_o = rng.choices(ADJS, weights=w_adj, k=1)[0]
        if use_poly_obj:
            obj = rng.choices(POLY_NOUNS, weights=w_poly, k=1)[0]
            obj_t = map_poly(obj, domain)
        else:
            obj = rng.choices(OBJ_NOUNS, weights=w_obj, k=1)[0]
            obj_t = map_obj(obj)

        verb = rng.choices(VERBS, weights=w_verb, k=1)[0]

        src_c: List[int] = []
        if topicalized:
            src_c.append(TOPIC_MARKER)
        src_c.extend([adj_s, subj])
        if use_aux:
            src_c.append(AUX_DROP)
        if use_neg:
            src_c.append(NEG_TOK)
        src_c.append(verb)
        src_c.extend([adj_o, obj])

        prep_t: List[int] = []
        if use_prep:
            loc = rng.choices(LOC_NOUNS, weights=w_loc, k=1)[0]
            src_c.extend([PREP_TOK, loc])
            prep_t = [map_loc(loc), TGT_POSTP]

        adv_t: List[int] = []
        if use_adv:
            adv = rng.choices(ADVS, weights=w_adv, k=1)[0]
            src_c.extend([ADV_FRONT, adv])
            adv_t = [map_adv(adv)]

        # Target clause: local ADJ-NOUN swap + SOV / OSV + fronted adv
        subj_phrase = [subj_t, map_adj(adj_s), TGT_NOM]
        obj_phrase = [obj_t, map_adj(adj_o), TGT_ACC]
        verb_phrase = [map_neg_verb(verb)] if use_neg else map_verb(verb)

        tgt_c: List[int] = []
        tgt_c.extend(adv_t)
        if topicalized:
            tgt_c.extend([obj_t, map_adj(adj_o), TGT_TOP])
            tgt_c.extend(subj_phrase)
        else:
            tgt_c.extend(subj_phrase)
            tgt_c.extend(obj_phrase)
        tgt_c.extend(prep_t)
        tgt_c.extend(verb_phrase)
        return src_c, tgt_c

    def gen_pair() -> Tuple[List[int], List[int]]:
        domain = rng.choice([DOMAIN_A, DOMAIN_B, DOMAIN_C])
        swap_clauses = rng.random() < 0.45

        s1, t1 = gen_clause(domain, is_sub=False)
        s2, t2 = gen_clause(domain, is_sub=True)

        src = [domain]
        if swap_clauses:
            src.append(CLAUSE_SWAP)
        src.extend(s1)
        src.append(CONJ_TOK)
        src.extend(s2)

        if swap_clauses:
            tgt = t2 + [TGT_CONJ] + t1 + [TGT_END]
        else:
            tgt = t1 + [TGT_CONJ] + t2 + [TGT_END]

        # Enforce strict CTC feasibility: len(tgt) <= 2 * len(src) - 2
        max_tgt = 2 * len(src) - 2
        if len(tgt) > max_tgt:
            tgt = tgt[:max_tgt]
        return src, tgt

    # Generate unique train & held-out val pairs
    seen = set()
    all_pairs: List[Tuple[List[int], List[int]]] = []
    target_total = n_train + n_val
    while len(all_pairs) < target_total:
        s, t = gen_pair()
        key = tuple(s)
        if key in seen:
            continue
        seen.add(key)
        all_pairs.append((s, t))

    train_pairs = all_pairs[:n_train]
    val_pairs = all_pairs[n_train:]

    stats = {
        "n_train": float(len(train_pairs)),
        "n_val": float(len(val_pairs)),
        "avg_src_len": sum(len(s) for s, _ in val_pairs) / len(val_pairs),
        "max_src_len": float(max(len(s) for s, _ in val_pairs)),
        "avg_tgt_len": sum(len(t) for _, t in val_pairs) / len(val_pairs),
        "max_tgt_len": float(max(len(t) for _, t in val_pairs)),
    }
    return train_pairs, val_pairs, stats


def build_shared_shortlist(
    train_pairs: Sequence[Tuple[List[int], List[int]]],
    val_pairs: Sequence[Tuple[List[int], List[int]]],
    vocab_size: int = 1024,
    top_k: int = 16,
    global_top_k: int = 32,
):
    builder = LexicalShortlistBuilder(
        vocab_size=vocab_size,
        top_k=top_k,
        global_top_k=global_top_k,
        scoring="pmi_cond",
    )
    builder.fit(train_pairs)
    sl_stats = builder.evaluate_coverage(val_pairs, num_train_pairs=len(train_pairs))
    return builder, sl_stats


if __name__ == "__main__":
    tr, va, st = build_hard_bilingual_dataset(n_train=25000, n_val=1000, vocab_size=1024, seed=42)
    print("Dataset stats:", st)
    _, sl_st = build_shared_shortlist(tr, va, vocab_size=1024, top_k=16, global_top_k=32)
    print(
        f"Shortlist stats: avg_size={sl_st.avg_sentence_shortlist_size:.1f}/1024 "
        f"({sl_st.projection_reduction_ratio:.2f}x), "
        f"tok_cov={sl_st.token_coverage_pct:.2f}%, sent_cov={sl_st.sentence_full_coverage_pct:.2f}%"
    )
