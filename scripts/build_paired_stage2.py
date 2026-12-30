#!/usr/bin/env python3
"""Build Pan Stage 2 mixes from existing sources, optionally adding reviewed pairs."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prepare_corpus import (
    clean_text_q02,
    is_decontaminated_hit,
    load_decontam_ngrams,
    normalized_dedup_key,
)
from scripts.rebuild_v2_two_stage import norm_key

# Source name -> (rows, replacement pool). Keep the academic slice fixed across arms.
MAIN = {
    "chat_v2_1_spoken_10k": (16_500, "chat"),
    "chat_v2_wave1_10k": (13_500, "chat"),
    "cc0_chat_social_50k": (60_000, "chat"),
    "pan_pd_long_news_w2_17k": (26_000, "long"),
    "pan_stage1_dict_sent_10k": (10_000, "examples"),
    "pd_balanced_100k": (110_000, "general"),
    "train_97k_cleaned": (64_000, "mixed"),
    "cc0_en_zh_201k": (100_000, "academic"),
}
# Match scarce long and formatted examples first. Within each length pair prefer
# related domains, with general prose as a fallback. Never relax the token lengths.
SYNTHETIC = {
    "complex": (9_000, ("long", "general")),
    "news": (19_000, ("long", "general")),
    "format": (9_000, ("mixed", "examples", "general")),
    "ui": (18_000, ("mixed", "examples", "general")),
    "business": (11_000, ("mixed", "examples", "general")),
    "travel": (10_000, ("chat", "examples", "general")),
    "social": (18_000, ("chat", "examples", "general")),
    "daily": (26_000, ("chat", "examples", "general")),
}
MAX_LEN = 192


class Pair(NamedTuple):
    source: str
    line: int
    en: str
    zh: str
    lengths: tuple[int, int]  # SentencePiece lengths before EOS


def tsv(path):
    with path.open(encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) < 2:
                raise ValueError(f"{path}:{i} requires two TSV columns")
            yield i, cols[0].strip(), cols[1].strip()


def sha256(path):
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class Pools:
    """Share exclusion and source deduplication across all files, main sources first."""

    def __init__(self, sp, held_out):
        self.sp = sp
        self.held = set()
        self.held_text = set()
        for path in held_out:
            for _, en, zh in tsv(path):
                self.held.add(norm_key(en))
                self.held_text.update((normalized_dedup_key(en), normalized_dedup_key(zh)))
        self.ngrams = load_decontam_ngrams(held_out)
        self.seen = set()
        self.stats = {}

    def read(self, path):
        rows = []
        rejected = Counter()
        templates = Counter()
        stream = tsv(path)
        while chunk := list(islice(stream, 4096)):
            texts = [text for _, en, zh in chunk for text in (en, zh)]
            encoded = self.sp.encode(texts, out_type=int, num_threads=4)
            for (i, en, zh), x, y in zip(chunk, encoded[::2], encoded[1::2], strict=True):
                key = norm_key(en)
                if (not re.search("[a-zA-Z]", en) or not re.search("[一-鿿]", zh)
                        or "�" in en + zh or ("占位文本" in zh and "placeholder" not in en.lower())):
                    rejected["text"] += 1
                # The older pools contain clipped translations and editing notes.
                # This heuristic also drops valid terse captions in the reviewed set.
                elif path.stem in MAIN and len(zh) < 0.1 * len(en):
                    rejected["short_translation"] += 1
                elif not x or not y or len(x) > MAX_LEN or len(y) + 1 > MAX_LEN:
                    rejected["length"] += 1
                elif len(y) + sum(a == b for a, b in zip(y, y[1:])) > 2 * len(x):
                    rejected["ctc_frames"] += 1
                elif (key in self.held or normalized_dedup_key(en) in self.held_text
                      or normalized_dedup_key(zh) in self.held_text):
                    rejected["held_out"] += 1
                elif key in self.seen:
                    rejected["duplicate_source"] += 1
                elif any(is_decontaminated_hit(clean_text_q02(text, "any"), *self.ngrams)
                         for text in (en, zh)):
                    rejected["held_out_ngram"] += 1
                else:
                    if path.stem == "train_97k_cleaned" and re.search(r"\d", en):
                        shape = re.sub(r"[^a-z]+", " ", en.lower()).strip()
                        templates[shape] += 1
                        if templates[shape] > 3:
                            rejected["numeric_template"] += 1
                            continue
                    self.seen.add(key)
                    rows.append(Pair(path.stem, i, en, zh, (len(x), len(y))))
        self.stats[path.stem] = {"eligible": len(rows), "rejected": rejected, "sha256": sha256(path)}
        print(f"{path.name}  eligible={len(rows):,}", flush=True)
        return rows


def sample_main(pool, count, rng):
    """Cover the pool before replaying, with an absolute limit of two visits."""
    if count > 2 * len(pool):
        raise ValueError(f"Cannot draw {count} rows from {len(pool)} pairs with at most two visits")
    rng.shuffle(pool)
    if count <= len(pool):
        return pool[:count]
    return pool + pool[:count - len(pool)]


def match_rows(main, candidates, plan):
    # The input order is already shuffled. Each matching position can be used once.
    counts = Counter((row.source, row.line) for row in main)
    positions = defaultdict(list)
    for i, row in enumerate(main):
        group = MAIN[row.source][1]
        if counts[row.source, row.line] == 1 and group != "academic":
            positions[group, row.lengths].append(i)
    paired = main.copy()
    changes = {}
    for domain, (quota, groups) in plan.items():
        stats = Counter()
        remaining = quota
        for row in candidates[domain]:
            for group in groups:
                slots = positions.get((group, row.lengths))
                if slots:
                    pos = slots.pop()
                    paired[pos] = row
                    stats[main[pos].source] += 1
                    remaining -= 1
                    break
            if remaining == 0:
                break
        if remaining:
            raise ValueError(f"{domain} lacks {remaining} exact length matches for quota {quota}")
        changes[domain] = stats
    return paired, changes


def expand_rows(paired, candidates, rng):
    """Keep the original rows shared by the two matched sets and use each new pair once."""
    expanded = [row for row in paired if row.source in MAIN]
    for pool in candidates.values():
        expanded.extend(pool)
    rng.shuffle(expanded)
    return expanded


def write_split(path, rows):
    counts, target_counts = Counter(), Counter()
    path.parent.mkdir(parents=True, exist_ok=True)
    lineage = path.with_name("lineage.tsv")
    with path.open("w", encoding="utf-8", newline="\n") as f, lineage.open("w", encoding="utf-8") as meta:
        meta.write("source\tline\tsrc_tokens\ttgt_tokens_with_eos\n")
        for row in rows:
            f.write(f"{row.en}\t{row.zh}\n")
            meta.write(f"{row.source}\t{row.line}\t{row.lengths[0]}\t{row.lengths[1] + 1}\n")
            counts[row.source] += 1
            target_counts[row.source] += row.lengths[1] + 1
    synthetic_rows = sum(counts[k] for k in SYNTHETIC)
    synthetic_tokens = sum(target_counts[k] for k in SYNTHETIC)
    total_tokens = sum(target_counts.values())
    return {
        "rows": len(rows), "unique_pairs": len({(r.en, r.zh) for r in rows}),
        "src_tokens": sum(r.lengths[0] for r in rows),
        "tgt_tokens_with_eos": total_tokens,
        "rows_by_source": counts, "tgt_tokens_by_source": target_counts,
        "synthetic_rows": synthetic_rows, "synthetic_row_share": synthetic_rows / len(rows),
        "synthetic_tgt_tokens": synthetic_tokens, "synthetic_tgt_share": synthetic_tokens / total_tokens,
        "sha256": sha256(path), "lineage_sha256": sha256(lineage),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output_dir", type=Path, required=True, help="New or empty destination")
    parser.add_argument("--synthetic_dir", type=Path, help="Build expanded and synthetic30 from eight reviewed TSVs")
    parser.add_argument("--held_out", type=Path, action="append", default=[], help="Extra held-out TSV (repeatable)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    import sentencepiece as spm

    data, out = args.data_dir, args.output_dir
    if out.exists() and any(out.iterdir()):
        parser.error(f"Choose an empty output directory to avoid overwriting {out}")
    held_out = [
        data / "valid_balanced_clean.tsv", *sorted((data / "valid_slices").glob("*.tsv")),
        data / "eval_slice_a_ui.tsv", data / "eval_slice_b_hard_long.tsv",
        data / "eval_slice_c_entities.tsv", *args.held_out,
    ]
    model = data / "pan_16k_v2.model"
    pools = Pools(spm.SentencePieceProcessor(model_file=str(model)), held_out)
    rng = random.Random(args.seed)
    rows = []
    for name, (count, _) in MAIN.items():
        rows.extend(sample_main(pools.read(data / "sources" / f"{name}.tsv"), count, rng))
    rng.shuffle(rows)
    splits = {"main": rows}
    changes = {}
    if args.synthetic_dir:
        candidates = {}
        for domain in SYNTHETIC:
            pool = pools.read(args.synthetic_dir / f"{domain}.tsv")
            rng.shuffle(pool)
            candidates[domain] = pool

        paired, changes = match_rows(rows, candidates, SYNTHETIC)
        splits["expanded"] = expand_rows(paired, candidates, rng)
        splits["synthetic30"] = paired

    report = {
        "seed": args.seed, "max_len": MAX_LEN, "sentencepiece": spm.__version__,
        "tokenizer_sha256": sha256(model), "inputs": pools.stats,
        "held_out": [{"file": p.name, "sha256": sha256(p)} for p in held_out],
        "synthetic30_replacements_by_original_source": changes,
        "splits": {name: write_split(out / name / "stage2.tsv", split) for name, split in splits.items()},
    }
    (out / "mix.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["splits"], indent=2))


if __name__ == "__main__":
    main()
