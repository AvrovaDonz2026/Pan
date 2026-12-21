#!/usr/bin/env python3
"""
Pan NMT — High-Throughput Batched LLM-as-a-Judge Dataset Filter (`filter_with_llm.py`)

Screens EN-ZH parallel datasets (both existing `train_full_97k.tsv` and newly distilled corpora)
using a local vLLM OpenAI-compatible server (or any OpenAI-compatible endpoint) with:
  - Stage 1: Zero-cost deterministic pre-filter (empty, length ratio, script sanity, repetition)
  - Stage 2: Batched JSON LLM Judge (default 16 pairs/request x 16 concurrency, vLLM prefix-cached)
             scoring each pair on:
               * `acc`   (1-5): semantic accuracy, completeness, anchor/number fidelity
               * `flu`   (1-5): natural Simplified Chinese (penalizes stiff translationese / AI flavor)
               * `clean` (0/1): source sentence is clean modern English (0 = OCR/fragment/boilerplate)
               * `tag`        : ok | omission | hallucination | mistranslation | translationese | bad_source | anchor_err
  - Resumable incremental JSONL checkpointing (`--resume`)
  - Outputs clean kept TSV, rejected JSONL (for spot-checking), and structured audit report JSON.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_REPEAT_RE = re.compile(r"(.{4,20})\1{3,}")

JUDGE_SYSTEM_PROMPT = """You are a strict bilingual (English -> Simplified Chinese) translation quality auditor for NMT training data.
You will receive a JSON array of items: [{"id": int, "en": str, "zh": str}, ...].
For EVERY item, output a JSON object with exact keys:
- "id": integer matching input id
- "acc": integer 1-5 (5=exact meaning & all numbers/entities/clauses preserved; 4=minor nuance diff; 3=noticeable omission/imprecision; 2=major error; 1=hallucination/wrong)
- "flu": integer 1-5 (5=natural idiomatic Simplified Chinese; 4=clear & smooth; 3=stiff translationese; 2=awkward/broken; 1=gibberish)
- "clean": 1 if English source is a valid coherent sentence/clause, 0 if OCR garbage, broken fragment, or meaningless boilerplate
- "tag": one of "ok", "omission", "hallucination", "mistranslation", "translationese", "bad_source", "anchor_err"

Return ONLY a valid JSON array with the exact same length and ids. No markdown, no explanations."""


def pair_hash(src: str, tgt: str) -> str:
    return hashlib.sha256(f"{src}\t{tgt}".encode("utf-8")).hexdigest()


def fast_rule_prefilter(src: str, tgt: str) -> Optional[str]:
    """Return rejection reason tag if obviously broken, else None."""
    if not src or not tgt:
        return "empty"
    if src.strip().lower() == tgt.strip().lower():
        return "identical_copy"
    if len(src) < 4 or len(tgt) < 2:
        return "too_short"
    if len(src) > 2000 or len(tgt) > 2000:
        return "too_long"
    ratio = len(tgt) / max(1, len(src))
    if ratio < 0.10 or ratio > 3.0:
        return "bad_len_ratio"
    if len(_CJK_RE.findall(tgt)) == 0:
        return "no_cjk_in_tgt"
    if _REPEAT_RE.search(tgt):
        return "repetition_loop"
    return None


def load_pairs(input_path: Path, max_samples: int = 0) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    is_jsonl = input_path.suffix.lower() == ".jsonl"
    with input_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if is_jsonl:
                obj = json.loads(line)
                src = str(obj.get("src", "")).strip()
                tgt = str(obj.get("tgt", "")).strip()
            else:
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                src, tgt = parts[0].strip(), parts[1].strip()
            pairs.append((src, tgt))
            if max_samples > 0 and len(pairs) >= max_samples:
                break
    return pairs


def _extract_json_array(raw: str) -> List[Dict[str, Any]]:
    raw = raw.strip()
    # Strip optional <think>...</think> blocks if using Qwen3 thinking mode
    if "</think>" in raw:
        raw = raw.split("</think>", 1)[1].strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z]*\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw).strip()
    start = raw.find("[")
    end = raw.rfind("]")
    if start != -1 and end != -1 and end > start:
        raw = raw[start : end + 1]
    data = json.loads(raw)
    if not isinstance(data, list):
        raise ValueError("LLM judge output is not a JSON list")
    return data


def call_judge_batch(
    batch: List[Tuple[int, str, str]],
    api_base: str,
    api_key: str,
    model: str,
    temperature: float,
    max_tokens: int,
    timeout: int,
    dry_run: bool,
    disable_thinking: bool,
) -> Dict[int, Dict[str, Any]]:
    if dry_run:
        out: Dict[int, Dict[str, Any]] = {}
        for idx, src, tgt in batch:
            cjk = len(_CJK_RE.findall(tgt))
            ok = cjk >= 2 and len(src) >= 8
            out[idx] = {
                "id": idx,
                "acc": 5 if ok else 2,
                "flu": 4 if ok else 2,
                "clean": 1 if ok else 0,
                "tag": "ok" if ok else "bad_source",
            }
        return out

    payload_items = [{"id": idx, "en": src, "zh": tgt} for idx, src, tgt in batch]
    user_content = json.dumps(payload_items, ensure_ascii=False)
    if disable_thinking:
        user_content = "/no_think\n" + user_content

    body: Dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
    }
    url = api_base.rstrip("/") + "/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )

    last_err: Optional[Exception] = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                res = json.loads(resp.read().decode("utf-8"))
            content = res["choices"][0]["message"]["content"]
            arr = _extract_json_array(content)
            parsed: Dict[int, Dict[str, Any]] = {}
            for item in arr:
                if not isinstance(item, dict) or "id" not in item:
                    continue
                iid = int(item["id"])
                parsed[iid] = {
                    "id": iid,
                    "acc": int(item.get("acc", 0)),
                    "flu": int(item.get("flu", 0)),
                    "clean": int(item.get("clean", 0)),
                    "tag": str(item.get("tag", "parse_fallback")),
                }
            if len(parsed) >= max(1, int(len(batch) * 0.8)):
                return parsed
            last_err = ValueError(f"Incomplete judge batch: got {len(parsed)}/{len(batch)}")
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))

    # Fallback: mark missing items as judge_error so resume/retry can catch them later
    return {
        idx: {"id": idx, "acc": 0, "flu": 0, "clean": 0, "tag": f"judge_error:{type(last_err).__name__}"}
        for idx, _, _ in batch
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Pan NMT Batched LLM-as-a-Judge Dataset Filter")
    p.add_argument("--input", type=str, required=True, help="Input parallel TSV (src\\ttgt) or JSONL")
    p.add_argument("--output_kept_tsv", type=str, required=True, help="Output filtered clean TSV")
    p.add_argument("--output_scores_jsonl", type=str, required=True, help="Incremental resumable score log JSONL")
    p.add_argument("--output_rejected_jsonl", type=str, default=None, help="Optional rejected pairs JSONL for spot-check")
    p.add_argument("--report_json", type=str, default=None, help="Optional summary audit JSON")
    p.add_argument("--resume", action="store_true", help="Resume from existing --output_scores_jsonl")
    p.add_argument("--api_base", type=str, default="http://127.0.0.1:8000/v1")
    p.add_argument("--api_key", type=str, default="local-vllm")
    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-14B-Instruct-AWQ")
    p.add_argument("--batch_size", type=int, default=16, help="Pairs packed per LLM judge request")
    p.add_argument("--concurrency", type=int, default=16, help="Concurrent HTTP requests to vLLM")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max_tokens", type=int, default=1200)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--disable_thinking", action="store_true", help="Prepend /no_think for Qwen3 hybrid models")
    p.add_argument("--min_acc", type=int, default=4, help="Minimum accuracy score to keep (1-5, default: 4)")
    p.add_argument("--min_flu", type=int, default=4, help="Minimum fluency score to keep (1-5, default: 4)")
    p.add_argument("--require_clean", type=int, default=1, help="Require clean==1 (default: 1)")
    p.add_argument("--max_samples", type=int, default=0, help="Limit input pairs (0 = all)")
    p.add_argument("--dry_run", action="store_true", help="Offline smoke test without LLM server")
    args = p.parse_args()

    t0 = time.perf_counter()
    pairs = load_pairs(Path(args.input), max_samples=args.max_samples)
    print(f"[Load] Loaded {len(pairs):,} pairs from {args.input}", flush=True)

    scores_path = Path(args.output_scores_jsonl)
    scores_path.parent.mkdir(parents=True, exist_ok=True)

    # Load resume cache (skip already-scored hashes that did not fail with judge_error)
    cached: Dict[str, Dict[str, Any]] = {}
    if args.resume and scores_path.exists():
        with scores_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if not str(rec.get("tag", "")).startswith("judge_error"):
                    cached[rec["hash"]] = rec
        print(f"[Resume] Loaded {len(cached):,} previously scored pairs from {scores_path}", flush=True)

    # Stage 1: Deterministic pre-filter + queue pending pairs for LLM Judge
    pending: List[Tuple[int, str, str, str]] = []  # (idx, hash, src, tgt)
    new_records: List[Dict[str, Any]] = []

    for idx, (src, tgt) in enumerate(pairs):
        h = pair_hash(src, tgt)
        if h in cached:
            continue
        pre_tag = fast_rule_prefilter(src, tgt)
        if pre_tag is not None:
            rec = {"hash": h, "src": src, "tgt": tgt, "acc": 0, "flu": 0, "clean": 0, "tag": f"rule:{pre_tag}"}
            cached[h] = rec
            new_records.append(rec)
        else:
            pending.append((idx, h, src, tgt))

    print(f"[Stage 1] Rule-rejected={len(new_records):,}, queued for LLM Judge={len(pending):,}", flush=True)

    # Append Stage 1 rule rejections immediately
    if new_records:
        with scores_path.open("a", encoding="utf-8") as f:
            for r in new_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Stage 2: Batched concurrent LLM Judging
    batches: List[List[Tuple[int, str, str, str]]] = [
        pending[i : i + args.batch_size] for i in range(0, len(pending), args.batch_size)
    ]
    done_pairs = 0
    if batches:
        with scores_path.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            fut_map = {
                ex.submit(
                    call_judge_batch,
                    [(i, s, t) for (i, _, s, t) in b],
                    args.api_base,
                    args.api_key,
                    args.model,
                    args.temperature,
                    args.max_tokens,
                    args.timeout,
                    args.dry_run,
                    args.disable_thinking,
                ): b
                for b in batches
            }
            for fut in as_completed(fut_map):
                b = fut_map[fut]
                res_map = fut.result()
                for idx, h, src, tgt in b:
                    sc = res_map.get(idx, {"acc": 0, "flu": 0, "clean": 0, "tag": "judge_error:missing"})
                    rec = {
                        "hash": h,
                        "src": src,
                        "tgt": tgt,
                        "acc": int(sc["acc"]),
                        "flu": int(sc["flu"]),
                        "clean": int(sc["clean"]),
                        "tag": str(sc["tag"]),
                    }
                    cached[h] = rec
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                done_pairs += len(b)
                if done_pairs % max(1, args.batch_size * 20) == 0 or done_pairs == len(pending):
                    elapsed = max(1e-3, time.perf_counter() - t0)
                    print(
                        f"[Stage 2] Scored {done_pairs:,}/{len(pending):,} pairs "
                        f"({done_pairs / elapsed:.1f} pairs/s)",
                        flush=True,
                    )

    # Materialize kept TSV & rejected JSONL
    kept_path = Path(args.output_kept_tsv)
    kept_path.parent.mkdir(parents=True, exist_ok=True)
    rej_path = Path(args.output_rejected_jsonl) if args.output_rejected_jsonl else None
    if rej_path:
        rej_path.parent.mkdir(parents=True, exist_ok=True)

    kept_cnt = 0
    rej_cnt = 0
    tag_hist: Counter = Counter()
    acc_hist: Counter = Counter()
    flu_hist: Counter = Counter()
    seen_out: set = set()

    rej_f = rej_path.open("w", encoding="utf-8") if rej_path else None
    try:
        with kept_path.open("w", encoding="utf-8") as kept_f:
            for src, tgt in pairs:
                h = pair_hash(src, tgt)
                if h in seen_out:
                    continue
                seen_out.add(h)
                rec = cached.get(h)
                if rec is None:
                    continue
                tag_hist[rec["tag"]] += 1
                acc_hist[str(rec["acc"])] += 1
                flu_hist[str(rec["flu"])] += 1
                keep = (
                    rec["acc"] >= args.min_acc
                    and rec["flu"] >= args.min_flu
                    and (rec["clean"] >= args.require_clean)
                    and not str(rec["tag"]).startswith("judge_error")
                )
                if keep:
                    kept_f.write(f"{src}\t{tgt}\n")
                    kept_cnt += 1
                else:
                    rej_cnt += 1
                    if rej_f:
                        rej_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    finally:
        if rej_f:
            rej_f.close()

    total_unique = kept_cnt + rej_cnt
    report = {
        "input": str(args.input),
        "total_unique_pairs": total_unique,
        "kept_pairs": kept_cnt,
        "rejected_pairs": rej_cnt,
        "keep_rate_pct": round(100.0 * kept_cnt / max(1, total_unique), 2),
        "thresholds": {"min_acc": args.min_acc, "min_flu": args.min_flu, "require_clean": args.require_clean},
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "tag_distribution": dict(tag_hist.most_common()),
        "acc_distribution": dict(sorted(acc_hist.items())),
        "flu_distribution": dict(sorted(flu_hist.items())),
        "output_kept_tsv": str(kept_path),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.report_json:
        Path(args.report_json).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
