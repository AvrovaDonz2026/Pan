#!/usr/bin/env python3
"""
CPU PoC #1: 2-Step CTC-Refine + Lexical Shortlist Recall vs Latency Curve

Tasks:
  1. CPU INT8 batch=1 Latency Curve (k = 64, 128, 256, 512, 1024, Full)
     - DeepThinNMT (decoder_type="ctc_refine", 10L Enc + 1L CTC + 1L Refine,
       d_model=256, n_heads=8, d_ff=512, ctc_upsample=2)
     - torch.set_num_threads(2), dynamic INT8 quantization on nn.Linear
     - V = 16,384 (src_len=24, T_up=48) and V = 32,768 (src_len=21, T_up=42)
     - Warmup 10 runs, time 40 runs.

  2. Shortlist Target-Token Coverage (Recall) & OOV Rate Curve
     - LexicalShortlistBuilder from shortlist_and_quant.py
     - 20,000 synthetic Zipfian EN-ZH parallel pairs (18k train / 2k test)
       with 1-to-many lexical ambiguity, idioms, shared function words/punct,
       local reordering, and realistic BPE Zipfian distribution for V=16k and V=32k.
     - Sweep target budgets around avg_k ≈ 64, 128, 256, 512, 1024.
     - Measure avg_k, P95_k, token recall %, OOV %, 100%-sentence coverage %,
       and pure Python shortlist build latency (ms/sent).
"""

from __future__ import annotations

import os
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

REPO_DIR = Path(__file__).resolve().parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from model import DeepThinNMT, NMTConfig, estimate_model_size
from shortlist_and_quant import LexicalShortlistBuilder, quantize_model_dynamic_int8


# ---------------------------------------------------------------------------
# Task 1: CPU INT8 batch=1 Latency Curve
# ---------------------------------------------------------------------------

def benchmark_ctc_refine_latency_curve(
    vocab_size: int,
    src_len: int,
    k_values: Sequence[Optional[int]] = (64, 128, 256, 512, 1024, None),
    warmup: int = 10,
    iters: int = 40,
    num_threads: int = 2,
    seed: int = 42,
) -> Tuple[Dict[str, float], List[Dict[str, object]]]:
    torch.manual_seed(seed)
    torch.set_num_threads(num_threads)

    cfg = NMTConfig(
        vocab_size=vocab_size,
        d_model=256,
        n_heads=8,
        d_ff=512,
        enc_layers=10,
        dec_layers=1,
        decoder_type="ctc_refine",
        ctc_upsample=2,
        ctc_refine_layers=1,
    )
    model = DeepThinNMT(cfg)
    size_info = estimate_model_size(model)
    q_model = quantize_model_dynamic_int8(model)

    src_ids = torch.randint(4, min(1024, vocab_size - 1), (1, src_len), dtype=torch.long)

    rows: List[Dict[str, object]] = []
    for k in k_values:
        if k is None:
            sl_ids = None
        else:
            # Force blank_id=0 in shortlist, exact length = k
            non_blank = torch.arange(4, 4 + (k - 1), dtype=torch.long)
            sl_ids = torch.cat([torch.tensor([0], dtype=torch.long), non_blank], dim=0)
            assert sl_ids.numel() == k

        for _ in range(warmup):
            q_model.translate_ctc_refine_greedy(src_ids, shortlist_ids=sl_ids)

        enc_ms_list: List[float] = []
        dec_ms_list: List[float] = []
        tot_ms_list: List[float] = []
        for _ in range(iters):
            _, t_enc, t_dec = q_model.translate_ctc_refine_greedy(src_ids, shortlist_ids=sl_ids)
            enc_ms = t_enc * 1000.0
            dec_ms = t_dec * 1000.0
            enc_ms_list.append(enc_ms)
            dec_ms_list.append(dec_ms)
            tot_ms_list.append(enc_ms + dec_ms)

        avg_enc = float(np.mean(enc_ms_list))
        avg_dec = float(np.mean(dec_ms_list))
        avg_tot = float(np.mean(tot_ms_list))
        p50_tot = float(np.median(tot_ms_list))
        sent_per_sec = 1000.0 / avg_tot

        rows.append(
            {
                "k": k,
                "k_label": "Full" if k is None else str(k),
                "enc_ms": avg_enc,
                "dec_ms": avg_dec,
                "total_ms": avg_tot,
                "p50_ms": p50_tot,
                "sent_per_sec": sent_per_sec,
            }
        )

    full_ms = next(r["total_ms"] for r in rows if r["k"] is None)
    for r in rows:
        r["speedup_vs_full"] = float(full_ms) / float(r["total_ms"])

    return size_info, rows


# ---------------------------------------------------------------------------
# Task 2: Realistic Zipfian Bilingual Parallel Corpus & Shortlist Recall Curve
# ---------------------------------------------------------------------------

def generate_realistic_en_zh_zipf_corpus(
    n_pairs: int = 20000,
    vocab_size: int = 16384,
    mean_src_len: int = 24,
    seed: int = 42,
) -> List[Tuple[List[int], List[int]]]:
    """
    Generate a realistic Zipfian EN-ZH parallel subword corpus with:
      - Shared high-frequency function words & punctuation (IDs 4..67),
        including target-side particles/punctuation insertions (e.g. 的/了/，/。)
        and source-side article drops (e.g. a/an/the).
      - BPE-calibrated Zipfian content vocabulary across IDs 68..V-1.
      - 1-to-many lexical translation ambiguity (polysemous head words have up
        to 6 senses; mid words 4 senses; tail words 2 senses).
      - Multi-word non-compositional idioms (250 bigram idioms).
      - Local EN-ZH phrase reordering (adjacent swaps and 3-token inversions).
    """
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    # Reserved special tokens: 0 (pad/blank), 1 (bos), 2 (eos), 3 (unk)
    func_start = 4
    n_func = 64  # 4..67: punctuation, particles, determiners, prepositions
    content_start = func_start + n_func
    n_content = vocab_size - content_start

    # Function word Zipf weights
    func_ranks = np.arange(1, n_func + 1, dtype=np.float64)
    func_probs = 1.0 / np.power(func_ranks, 1.15)
    func_probs /= func_probs.sum()

    # BPE-calibrated Zipfian content weights (32k BPE has a heavier tail than 16k BPE)
    zipf_alpha = 1.28 if vocab_size <= 16384 else 1.22
    content_ranks = np.arange(1, n_content + 1, dtype=np.float64)
    content_probs = 1.0 / np.power(content_ranks, zipf_alpha)
    content_probs /= content_probs.sum()

    # Combined source token distribution (~28% function words/punct, ~72% content)
    all_probs = np.concatenate([0.28 * func_probs, 0.72 * content_probs])
    all_probs /= all_probs.sum()
    n_vocab_usable = n_func + n_content

    # Build 1-to-many bilingual lexicon
    lexicon_cands: Dict[int, List[int]] = {}
    lexicon_cumprobs: Dict[int, List[float]] = {}

    for s in range(func_start, content_start):
        c0 = func_start + ((s * 17 + 3) % n_func)
        c1 = func_start + ((s * 31 + 11) % n_func)
        c2 = func_start + ((s * 47 + 19) % n_func)
        c3 = content_start + ((s * 131 + 7) % min(400, n_content))
        cands = list(dict.fromkeys([c0, c1, c2, c3]))
        base_p = [0.60, 0.23, 0.11, 0.06][: len(cands)]
        s_p = sum(base_p)
        cum = []
        acc = 0.0
        for p in base_p:
            acc += p / s_p
            cum.append(acc)
        cum[-1] = 1.0
        lexicon_cands[s] = cands
        lexicon_cumprobs[s] = cum

    for offset in range(n_content):
        s = content_start + offset
        if offset < 800:
            n_senses = 6
            weights = [0.48, 0.22, 0.13, 0.08, 0.06, 0.03]
        elif offset < 4000:
            n_senses = 4
            weights = [0.62, 0.21, 0.11, 0.06]
        else:
            n_senses = 2
            weights = [0.82, 0.18]

        cands = []
        primes = (37, 73, 101, 149, 197, 251)
        for idx in range(n_senses):
            if idx == 0:
                t_off = (offset * 13 + 7) % min(n_content, max(128, int(offset * 1.35) + 64))
            else:
                band = min(n_content, max(256, int(offset * 2.0) + 256))
                t_off = (offset * primes[idx] + idx * 97 + 19) % band
            cands.append(content_start + t_off)
        cands = list(dict.fromkeys(cands))
        w_slice = weights[: len(cands)]
        w_sum = sum(w_slice)
        cum = []
        acc = 0.0
        for w in w_slice:
            acc += w / w_sum
            cum.append(acc)
        cum[-1] = 1.0
        lexicon_cands[s] = cands
        lexicon_cumprobs[s] = cum

    # Multi-word idioms: 250 frequent content bigrams -> non-compositional target pairs
    idiom_map: Dict[Tuple[int, int], Tuple[int, int]] = {}
    for i in range(250):
        s1 = content_start + rng.randint(0, 500)
        s2 = content_start + rng.randint(0, 500)
        t1 = content_start + ((i * 53 + 311) % min(2500, n_content))
        t2 = content_start + ((i * 89 + 733) % min(2500, n_content))
        idiom_map[(s1, s2)] = (t1, t2)

    zh_particles = [func_start + i for i in range(12)]
    en_drop_set = {func_start + 0, func_start + 1, func_start + 2}

    min_len = max(8, mean_src_len - 8)
    max_len = mean_src_len + 8

    lengths = np_rng.integers(min_len, max_len + 1, size=n_pairs)
    total_src_tokens = int(lengths.sum())
    all_src_draws = (func_start + np_rng.choice(n_vocab_usable, size=total_src_tokens, p=all_probs)).tolist()

    idiom_keys = list(idiom_map.keys())

    pairs: List[Tuple[List[int], List[int]]] = []
    cursor = 0
    for length in lengths:
        src = all_src_draws[cursor : cursor + length]
        cursor += length

        if length >= 5 and rng.random() < 0.12:
            pos = rng.randint(0, length - 2)
            ik = idiom_keys[rng.randrange(len(idiom_keys))]
            src[pos], src[pos + 1] = ik[0], ik[1]

        tgt: List[int] = []
        i = 0
        while i < length:
            if i + 1 < length and (src[i], src[i + 1]) in idiom_map:
                t1, t2 = idiom_map[(src[i], src[i + 1])]
                tgt.append(t1)
                tgt.append(t2)
                i += 2
                continue

            s_tok = src[i]
            if s_tok in en_drop_set and rng.random() < 0.50:
                i += 1
                continue

            r = rng.random()
            if r < 0.997:
                cands = lexicon_cands[s_tok]
                cums = lexicon_cumprobs[s_tok]
                chosen = cands[-1]
                for c, cp in zip(cands, cums):
                    if r <= cp * 0.997:
                        chosen = c
                        break
                tgt.append(chosen)
            else:
                tgt.append(content_start + rng.randrange(min(3000, n_content)))

            if rng.random() < 0.06:
                tgt.append(zh_particles[rng.randrange(len(zh_particles))])

            i += 1

        if not tgt:
            tgt.append(zh_particles[0])

        if len(tgt) >= 6:
            idx = rng.randint(1, len(tgt) - 3)
            tgt[idx], tgt[idx + 1] = tgt[idx + 1], tgt[idx]
        if len(tgt) >= 12 and rng.random() < 0.35:
            idx = rng.randint(2, len(tgt) - 5)
            tgt[idx : idx + 3] = tgt[idx : idx + 3][::-1]

        pairs.append((src, tgt))

    return pairs


def calibrate_and_evaluate_shortlist_curve(
    vocab_size: int,
    mean_src_len: int,
    target_avg_ks: Sequence[int] = (64, 128, 256, 512, 1024),
    n_total_pairs: int = 20000,
    n_train: int = 18000,
    seed: int = 42,
) -> Tuple[float, List[Dict[str, object]]]:
    print(f"[Corpus] Generating {n_total_pairs:,} Zipfian EN-ZH pairs for V={vocab_size:,} (mean_src_len={mean_src_len})...", flush=True)
    t_gen0 = time.perf_counter()
    pairs = generate_realistic_en_zh_zipf_corpus(
        n_pairs=n_total_pairs,
        vocab_size=vocab_size,
        mean_src_len=mean_src_len,
        seed=seed,
    )
    train_pairs = pairs[:n_train]
    eval_pairs = pairs[n_train:]
    t_gen = time.perf_counter() - t_gen0
    avg_src = float(np.mean([len(s) for s, _ in eval_pairs]))
    avg_tgt = float(np.mean([len(t) for _, t in eval_pairs]))
    print(f"[Corpus] Done in {t_gen:.2f}s | train={len(train_pairs):,}, eval={len(eval_pairs):,} | eval avg src={avg_src:.1f}, tgt={avg_tgt:.1f}", flush=True)

    # Fit once with generous upper bounds; slicing table[:k] and global_top_ids[:g]
    # is mathematically identical to re-fitting LexicalShortlistBuilder for each (g, k).
    max_top_k = 200
    max_global_k = 1024
    print(f"[Fit] Running LexicalShortlistBuilder.fit() on {len(train_pairs):,} pairs (max_top_k={max_top_k}, max_global_k={max_global_k})...", flush=True)
    t_fit0 = time.perf_counter()
    master_builder = LexicalShortlistBuilder(
        vocab_size=vocab_size,
        top_k=max_top_k,
        global_top_k=max_global_k,
        special_ids=(0, 1, 2, 3),
        scoring="pmi_cond",
        position_decay=2.0,
    ).fit(train_pairs)
    t_fit = time.perf_counter() - t_fit0
    print(f"[Fit] Done in {t_fit:.2f}s | table entries={len(master_builder.table):,}", flush=True)

    # Wide (global_top_k, top_k_per_src) grid to hit avg_k ≈ 64, 128, 256, 512, 1024 tightly
    candidate_configs: Dict[int, List[Tuple[int, int]]] = {
        64: [(24, 2), (24, 3), (32, 2), (32, 3), (32, 4), (40, 2), (40, 3)],
        128: [(48, 6), (48, 8), (64, 6), (64, 8), (64, 10), (80, 6), (80, 8), (96, 6)],
        256: [(96, 16), (128, 16), (128, 20), (128, 24), (160, 16), (160, 20), (192, 14), (192, 16)],
        512: [(256, 36), (256, 48), (256, 64), (320, 40), (320, 48), (384, 32), (384, 40), (384, 48), (448, 32)],
        1024: [(512, 96), (512, 128), (640, 80), (640, 96), (768, 64), (768, 80), (768, 96), (896, 48), (896, 64), (896, 80), (960, 48)],
    }

    def make_sliced_builder(g_k: int, s_k: int) -> LexicalShortlistBuilder:
        b = LexicalShortlistBuilder(
            vocab_size=vocab_size,
            top_k=s_k,
            global_top_k=g_k,
            special_ids=(0, 1, 2, 3),
            scoring="pmi_cond",
            position_decay=2.0,
        )
        b.global_top_ids = master_builder.global_top_ids[:g_k]
        b.table = {sid: cands[:s_k] for sid, cands in master_builder.table.items()}
        return b

    cal_srcs = [s for s, _ in eval_pairs[:400]]
    all_srcs = [s for s, _ in eval_pairs]

    results: List[Dict[str, object]] = []
    for target_k in target_avg_ks:
        best_cfg = None
        best_diff = float("inf")
        for g_k, s_k in candidate_configs[target_k]:
            b = make_sliced_builder(g_k, s_k)
            sizes = [len(b.build_sentence_shortlist(s)) for s in cal_srcs]
            avg_sz = float(np.mean(sizes))
            diff = abs(avg_sz - target_k)
            if diff < best_diff:
                best_diff = diff
                best_cfg = (g_k, s_k)

        assert best_cfg is not None
        g_k, s_k = best_cfg
        builder = make_sliced_builder(g_k, s_k)

        # Full evaluation on all 2,000 held-out test pairs
        sl_sizes: List[int] = []
        total_tgt_tokens = 0
        covered_tgt_tokens = 0
        full_cov_sentences = 0

        for src_seq, tgt_seq in eval_pairs:
            sl = builder.build_sentence_shortlist(src_seq)
            assert 0 in sl, "blank_id=0 must be forced in shortlist!"
            sl_set = set(sl)
            sl_sizes.append(len(sl))
            hits = sum(1 for t in tgt_seq if t in sl_set)
            total_tgt_tokens += len(tgt_seq)
            covered_tgt_tokens += hits
            if hits == len(tgt_seq):
                full_cov_sentences += 1

        avg_k = float(np.mean(sl_sizes))
        p95_k = float(np.percentile(sl_sizes, 95))
        recall_pct = 100.0 * covered_tgt_tokens / max(1, total_tgt_tokens)
        oov_pct = 100.0 - recall_pct
        sent_full_cov_pct = 100.0 * full_cov_sentences / max(1, len(eval_pairs))

        # Pure Python shortlist build latency (ms/sent) across 3 passes of 2,000 test sentences
        for s in all_srcs[:200]:
            builder.build_sentence_shortlist(s)

        n_passes = 3
        t0 = time.perf_counter()
        for _ in range(n_passes):
            for s in all_srcs:
                builder.build_sentence_shortlist(s)
        t_lookup_total = time.perf_counter() - t0
        lookup_ms_per_sent = (t_lookup_total * 1000.0) / (n_passes * len(all_srcs))

        results.append(
            {
                "target_k": target_k,
                "global_top_k": g_k,
                "top_k_per_src": s_k,
                "avg_k": avg_k,
                "p95_k": p95_k,
                "recall_pct": recall_pct,
                "oov_pct": oov_pct,
                "sent_100_cov_pct": sent_full_cov_pct,
                "lookup_ms": lookup_ms_per_sent,
            }
        )

    return t_fit, results


# ---------------------------------------------------------------------------
# Markdown Formatting & Main Entry Point
# ---------------------------------------------------------------------------

def print_latency_table(title: str, size_info: Dict[str, float], rows: List[Dict[str, object]]) -> None:
    print(f"\n### {title}")
    print(
        f"Unique Params: {size_info['unique_params']:,} ({size_info['unique_params']/1e6:.2f}M) | "
        f"Est. INT8: {size_info['int8_mb']:.2f} MB\n"
    )
    print("| Shortlist `k` | Enc (ms) | Dec (ms) | Total (ms/sent) | P50 (ms) | Throughput (sent/s) | Speedup vs Full |")
    print("|:---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['k_label']} | {r['enc_ms']:.2f} | {r['dec_ms']:.2f} | {r['total_ms']:.2f} | "
            f"{r['p50_ms']:.2f} | {r['sent_per_sec']:.1f} | {r['speedup_vs_full']:.2f}x |"
        )


def print_recall_table(
    title: str,
    recall_rows: List[Dict[str, object]],
    lat_rows: List[Dict[str, object]],
) -> None:
    lat_by_k = {r["k"]: r for r in lat_rows}
    full_lat = lat_by_k[None]["total_ms"]

    print(f"\n### {title}\n")
    print(
        "| Target `k` | Config (`global`, `per_src`) | Actual `avg_k` | P95 `k` | Token Recall (%) | "
        "OOV Rate (%) | 100%-Cov Sent (%) | Lookup (ms/sent) | INT8 Model (ms) | E2E Total (ms/sent) | E2E Speedup vs Full |"
    )
    print("|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in recall_rows:
        tk = r["target_k"]
        model_ms = float(lat_by_k[tk]["total_ms"])
        e2e_ms = model_ms + float(r["lookup_ms"])
        e2e_speedup = float(full_lat) / e2e_ms
        print(
            f"| {tk} | `({r['global_top_k']}, {r['top_k_per_src']})` | {r['avg_k']:.1f} | {r['p95_k']:.0f} | "
            f"{r['recall_pct']:.2f}% | {r['oov_pct']:.2f}% | {r['sent_100_cov_pct']:.2f}% | "
            f"{r['lookup_ms']:.3f} | {model_ms:.2f} | {e2e_ms:.2f} | {e2e_speedup:.2f}x |"
        )
    print(
        f"| Full | `N/A` | — | — | 100.00% | 0.00% | 100.00% | 0.000 | {float(full_lat):.2f} | {float(full_lat):.2f} | 1.00x |"
    )


def main() -> int:
    warnings.filterwarnings("ignore")
    print("==========================================================================")
    print("CPU PoC #1: 2-Step CTC-Refine + Lexical Shortlist Recall vs Latency Curve")
    print(f"PyTorch {torch.__version__} | num_threads=2 | logical CPUs={os.cpu_count()}")
    print("==========================================================================")

    # Task 1: Latency curves
    print("\n[Task 1] Benchmarking CPU INT8 batch=1 latency curves (warmup=10, iters=40)...", flush=True)
    size_16k, lat_16k = benchmark_ctc_refine_latency_curve(
        vocab_size=16384, src_len=24, warmup=10, iters=40, num_threads=2, seed=42
    )
    size_32k, lat_32k = benchmark_ctc_refine_latency_curve(
        vocab_size=32768, src_len=21, warmup=10, iters=40, num_threads=2, seed=42
    )

    print_latency_table("Task 1A: V = 16,384 (16k), src_len=24, T_up=48", size_16k, lat_16k)
    print_latency_table("Task 1B: V = 32,768 (32k), src_len=21, T_up=42", size_32k, lat_32k)

    # Task 2: Shortlist Recall & Lookup Overhead curves
    print("\n[Task 2] Running Lexical Shortlist Recall & Lookup Overhead curves...", flush=True)
    _, rec_16k = calibrate_and_evaluate_shortlist_curve(
        vocab_size=16384, mean_src_len=24, n_total_pairs=20000, n_train=18000, seed=42
    )
    _, rec_32k = calibrate_and_evaluate_shortlist_curve(
        vocab_size=32768, mean_src_len=21, n_total_pairs=20000, n_train=18000, seed=42
    )

    print_recall_table("Task 2A: V = 16,384 (16k) Shortlist Recall & E2E Cost (18k train / 2k test)", rec_16k, lat_16k)
    print_recall_table("Task 2B: V = 32,768 (32k) Shortlist Recall & E2E Cost (18k train / 2k test)", rec_32k, lat_32k)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
