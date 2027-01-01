#!/usr/bin/env python3
"""Rebuild Pan balanced EN->ZH training TSVs from the 4 leak-free zero-attribution sources."""
import argparse, json, os, random
from pathlib import Path

def load_pairs(path: Path):
    pairs = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) >= 2 and parts[0].strip() and parts[1].strip():
                pairs.append((parts[0].strip(), parts[1].strip()))
    return pairs

def sample_n(pairs, n: int, seed: int):
    rng = random.Random(seed)
    if n <= len(pairs):
        return rng.sample(pairs, n)
    q, r = divmod(n, len(pairs))
    return pairs * q + rng.sample(pairs, r)

def main():
    p = argparse.ArgumentParser(description="Build a custom mixture from the clean-v5 balanced sources")
    p.add_argument("--sources_dir", type=Path, default=Path("data/429k/sources"))
    p.add_argument("--out_tsv", type=Path, default=Path("data/train_balanced_custom.tsv"))
    p.add_argument("--total_rows", type=int, default=320000)
    p.add_argument("--w_chat", type=float, default=0.236, help="Weight for cc0_chat_social_50k")
    p.add_argument("--w_pd", type=float, default=0.310, help="Weight for pd_balanced_100k")
    p.add_argument("--w_97k", type=float, default=0.243, help="Weight for train_97k_cleaned")
    p.add_argument("--w_arxiv", type=float, default=0.211, help="Weight for cc0_en_zh_201k (keep <=0.25)")
    p.add_argument("--seed", type=int, default=202601)
    args = p.parse_args()

    w_sum = args.w_chat + args.w_pd + args.w_97k + args.w_arxiv
    counts = {
        "cc0_chat_social_50k.tsv": int(round(args.total_rows * args.w_chat / w_sum)),
        "pd_balanced_100k.tsv": int(round(args.total_rows * args.w_pd / w_sum)),
        "train_97k_cleaned.tsv": int(round(args.total_rows * args.w_97k / w_sum)),
    }
    counts["cc0_en_zh_201k.tsv"] = args.total_rows - sum(counts.values())

    rows = []
    for idx, (fname, n) in enumerate(counts.items()):
        pool = load_pairs(args.sources_dir / fname)
        sampled = sample_n(pool, n, args.seed + idx)
        rows.extend(sampled)
        print(f"  {fname:26s}: pool={len(pool):7d} -> sampled={len(sampled):7d} ({len(sampled)/args.total_rows*100:.2f}%)")

    random.Random(args.seed + 99).shuffle(rows)
    args.out_tsv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_tsv.open("w", encoding="utf-8") as f:
        for en, zh in rows:
            f.write(f"{en}\t{zh}\n")
    print(f"Wrote {len(rows)} rows -> {args.out_tsv}")

if __name__ == "__main__":
    main()
