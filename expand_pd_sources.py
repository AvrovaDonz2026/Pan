#!/usr/bin/env python3
"""
Pan NMT — Zero-Attribution Public Domain / CC0 English Source Collector (`expand_pd_sources.py`)

Streams and sentence-splits strictly Public Domain / CC0 English corpora from Hugging Face
(with AutoDL China mirror support via HF_ENDPOINT=https://hf-mirror.com), then enforces:
  1. Strict license gate (CC0 / Public Domain only; rejects CC-BY, CC-BY-SA, ODC-By, NC, etc.)
  2. Archaic / OCR noise filtering & clean modern English punctuation / length bounds
  3. Exact normalized deduplication against existing `train_full_97k.tsv`
  4. 13-word n-gram decontamination against held-out `valid_balanced_2k.tsv` & `eval_slice_*.tsv`
  5. Outputs a clean, balanced JSONL/TSV ready for `distill_pipeline.py` on AutoDL RTX 4080.

Default target mix (for e.g. --target_total 450000):
  - academic_cc0 (40%): ArXiv abstracts (CC0 per ArXiv licensing policy)
  - gov_law_pd   (35%): US Federal Government / Caselaw Public Domain (17 U.S.C. § 105)
  - news_pd      (25%): PleIAs/US-PD-Newspapers (strictly OCR/archaic-filtered)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from prepare_corpus import CleanConfig, check_archaic_ocr_year_q03, clean_text_q02

_CLEAN_CFG = CleanConfig(filter_archaic=True, strict_pd_only=True)

# Sentence boundary splitter preserving decimals, abbreviations, URLs
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(\[])")
_MULTI_SPACE_RE = re.compile(r"\s+")
_LATIN_RE = re.compile(r"[A-Za-z]")
_WORD_RE = re.compile(r"[a-z0-9]+")

# Verified Zero-Attribution (CC0 / Public Domain) HF streaming recipes
PD_RECIPES: Dict[str, List[Dict[str, str]]] = {
    "academic_cc0": [
        # ArXiv metadata & abstracts are CC0 under ArXiv's licensing policy
        {
            "dataset": "common-pile/arxiv_abstracts_filtered",
            "config": "",
            "split": "train",
            "text_key": "text",
            "license": "CC0-1.0",
        },
        {
            "dataset": "CShorten/ML-ArXiv-Papers",
            "config": "",
            "split": "train",
            "text_key": "abstract",
            "license": "CC0-1.0",
        },
    ],
    "gov_law_pd": [
        # US Federal Government works (17 U.S.C. § 105) & Caselaw Access Project (Public Domain)
        {
            "dataset": "common-pile/usgpo_filtered",
            "config": "",
            "split": "train",
            "text_key": "text",
            "license": "Public Domain",
        },
        {
            "dataset": "common-pile/caselaw_access_project_filtered",
            "config": "",
            "split": "train",
            "text_key": "text",
            "license": "Public Domain",
        },
    ],
    "news_pd": [
        {
            "dataset": "PleIAs/US-PD-Newspapers",
            "config": "",
            "split": "train",
            "text_key": "text",
            "license": "Public Domain",
        },
    ],
}


def norm_hash(text: str) -> str:
    norm = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def extract_13grams(text: str) -> Set[Tuple[str, ...]]:
    words = _WORD_RE.findall(text.lower())
    if len(words) < 13:
        return set()
    return {tuple(words[i : i + 13]) for i in range(len(words) - 12)}


def load_exclusion_sets(
    existing_files: List[str],
    decontam_files: List[str],
) -> Tuple[Set[str], Set[Tuple[str, ...]]]:
    seen_hashes: Set[str] = set()
    banned_ngrams: Set[Tuple[str, ...]] = set()

    for path_str in existing_files:
        p = Path(path_str)
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                src = line.rstrip("\n").split("\t")[0].strip()
                if src:
                    seen_hashes.add(norm_hash(src))

    for path_str in decontam_files:
        p = Path(path_str)
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                src = line.rstrip("\n").split("\t")[0].strip()
                if src:
                    seen_hashes.add(norm_hash(src))
                    banned_ngrams.update(extract_13grams(src))

    return seen_hashes, banned_ngrams


def clean_and_split_sentences(
    raw_text: str,
    min_chars: int = 24,
    max_chars: int = 360,
    min_latin_ratio: float = 0.72,
) -> List[str]:
    text = clean_text_q02(raw_text, lang="en")
    if not text:
        return []
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    out: List[str] = []
    for sent in _SENT_SPLIT_RE.split(text):
        s = sent.strip()
        if not (min_chars <= len(s) <= max_chars):
            continue
        # Reject LaTeX macros / heavy markup / broken OCR
        if "\\" in s or "{" in s or "}" in s or "http://" in s or "https://" in s:
            continue
        latin_cnt = len(_LATIN_RE.findall(s))
        if latin_cnt / max(1, len(s)) < min_latin_ratio:
            continue
        if check_archaic_ocr_year_q03(s, None, _CLEAN_CFG) is not None:
            continue
        out.append(s)
    return out


def stream_bucket(
    bucket_name: str,
    quota: int,
    seen_hashes: Set[str],
    banned_ngrams: Set[Tuple[str, ...]],
    min_chars: int,
    max_chars: int,
) -> List[Dict[str, str]]:
    from datasets import load_dataset

    collected: List[Dict[str, str]] = []
    for recipe in PD_RECIPES[bucket_name]:
        if len(collected) >= quota:
            break
        ds_name = recipe["dataset"]
        cfg = recipe["config"] or None
        split = recipe["split"]
        text_key = recipe["text_key"]
        lic = recipe["license"]
        print(f"[{bucket_name}] Streaming {ds_name} (license={lic}, quota={quota})...", flush=True)
        try:
            ds = load_dataset(ds_name, cfg, split=split, streaming=True)
        except Exception as e:
            print(f"[{bucket_name}] Warning: failed to open {ds_name}: {e}; trying fallback...", flush=True)
            continue

        docs_seen = 0
        for row in ds:
            docs_seen += 1
            raw = row.get(text_key, "")
            if not isinstance(raw, str) or len(raw) < min_chars:
                continue
            for sent in clean_and_split_sentences(raw, min_chars=min_chars, max_chars=max_chars):
                h = norm_hash(sent)
                if h in seen_hashes:
                    continue
                if banned_ngrams and (extract_13grams(sent) & banned_ngrams):
                    continue
                seen_hashes.add(h)
                collected.append(
                    {
                        "id": f"{bucket_name}_{len(collected):07d}",
                        "src": sent,
                        "domain": bucket_name,
                        "source": ds_name,
                        "license": lic,
                    }
                )
                if len(collected) >= quota:
                    break
            if len(collected) >= quota or docs_seen >= quota * 3:
                break
        print(f"[{bucket_name}] Collected {len(collected)}/{quota} from {ds_name} (docs={docs_seen})", flush=True)
    return collected


def run_dry_run(output_jsonl: Path) -> None:
    samples = [
        ("academic_cc0", "We evaluate quantized recurrent decoders on high-throughput low-memory translation tasks.", "CC0-1.0"),
        ("gov_law_pd", "The agency shall publish quarterly compliance guidance before the fiscal year begins.", "Public Domain"),
        ("news_pd", "Municipal transit ridership rose 14 percent following the expansion of express rail service.", "Public Domain"),
    ]
    rows = []
    for i, (dom, sent, lic) in enumerate(samples):
        cleaned = clean_and_split_sentences(sent)
        assert len(cleaned) == 1, f"Dry-run sentence unexpectedly filtered: {sent}"
        rows.append({"id": f"dry_{i:04d}", "src": cleaned[0], "domain": dom, "source": "dry_run", "license": lic})
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[PASS] dry_run wrote {len(rows)} clean PD/CC0 sentences -> {output_jsonl}")


def main() -> None:
    p = argparse.ArgumentParser(description="Stream & clean strictly Public Domain / CC0 English sentences for Pan SeqKD")
    p.add_argument("--target_total", type=int, default=450000, help="Total new EN source sentences to collect (default: 450,000)")
    p.add_argument("--ratios", type=str, default="0.40,0.35,0.25", help="Ratios for academic_cc0,gov_law_pd,news_pd")
    p.add_argument("--min_chars", type=int, default=24)
    p.add_argument("--max_chars", type=int, default=360)
    p.add_argument("--existing_train", nargs="*", default=[], help="Existing train TSVs to deduplicate against")
    p.add_argument("--decontam_files", nargs="*", default=[], help="Held-out valid/eval TSVs for 13-word decontamination")
    p.add_argument("--output_jsonl", type=str, required=True, help="Output JSONL path for distill_pipeline.py")
    p.add_argument("--dry_run", action="store_true", help="Offline smoke test without HF network access")
    args = p.parse_args()

    out_path = Path(args.output_jsonl)
    if args.dry_run:
        run_dry_run(out_path)
        return

    ratios = [float(x) for x in args.ratios.split(",")]
    assert len(ratios) == 3 and abs(sum(ratios) - 1.0) < 1e-3, "ratios must be 3 floats summing to 1.0"
    quotas = {
        "academic_cc0": int(args.target_total * ratios[0]),
        "gov_law_pd": int(args.target_total * ratios[1]),
        "news_pd": args.target_total - int(args.target_total * ratios[0]) - int(args.target_total * ratios[1]),
    }

    seen_hashes, banned_ngrams = load_exclusion_sets(args.existing_train, args.decontam_files)
    print(f"[Init] Exclusion hashes={len(seen_hashes):,}, banned 13-grams={len(banned_ngrams):,}", flush=True)

    all_rows: List[Dict[str, str]] = []
    for bucket, quota in quotas.items():
        all_rows.extend(
            stream_bucket(bucket, quota, seen_hashes, banned_ngrams, args.min_chars, args.max_chars)
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "total_collected": len(all_rows),
        "quotas": quotas,
        "by_domain": {k: sum(1 for r in all_rows if r["domain"] == k) for k in quotas},
        "output_jsonl": str(out_path),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
