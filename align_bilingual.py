#!/usr/bin/env python3
"""
Pan Lightweight NMT — Multi-Threaded EN↔ZH Sentence Aligner (`align_bilingual.py`)

Zero-attribution, zero-external-model multi-threaded bilingual sentence alignment
tool built specifically for aligning Public Domain EN↔ZH documents (e.g., PRC laws
& official documents under Copyright Law Art. 5, government bilateral releases,
or paired EN/ZH corpora).

Features:
  - Multi-threaded document alignment via `ThreadPoolExecutor` (`--threads`).
  - EN↔ZH calibrated Gale-Church length-based DP supporting 1-1, 1-2, 2-1, 2-2,
    1-0, and 0-1 beads (effective character weighting: CJK ≈ 2.5× ASCII).
  - Strong anchor scoring on shared numbers (comma-normalized), currencies, URLs,
    ISO dates, and legal article numbers (`Article N` / `第N条`).
  - Built-in EN/ZH sentence splitter handling common English abbreviations.
  - Integrated Q07-Q12 quality & entity-preservation check (via `distill_pipeline.py`),
    exact/normalized deduplication, and 13-word EN / 20-CJK-char ZH decontamination.
  - Supports:
      * `--dry_run` offline verification on realistic EN↔ZH multi-paragraph documents
      * `--en_file` + `--zh_file` single aligned document pair
      * `--en_dir` + `--zh_dir` batch directory matching by filename stem
      * `--input_jsonl` rows with `{"doc_id", "en", "zh"}` (or `src_text` / `tgt_text`)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import threading
import time
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import distill_pipeline as dp
except ImportError:  # pragma: no cover
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import distill_pipeline as dp


# ---------------------------------------------------------------------------
# 1. Data Structures
# ---------------------------------------------------------------------------


@dataclass
class DocPair:
    doc_id: str
    en_text: str
    zh_text: str
    license: str = "Public Domain"
    domain: str = "general"
    source: str = "input"


@dataclass
class AlignedPair:
    doc_id: str
    en: str
    zh: str
    bead: str
    score: float
    anchor_hits: int
    license: str = "Public Domain"
    domain: str = "general"
    source: str = "input"


# ---------------------------------------------------------------------------
# 2. EN / ZH Sentence Splitters
# ---------------------------------------------------------------------------

_EN_ABBREVS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "v", "no", "nos",
    "sec", "art", "vol", "pp", "p", "eq", "fig", "ref", "et", "al", "inc", "ltd",
    "corp", "co", "u.s", "u.k", "e.g", "i.e", "cf", "etc", "jan", "feb", "mar",
    "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
}

_EN_BOUNDARY_RE = re.compile(r"([.!?]+(?:[\"”’\)\]]*))\s+")
_ZH_BOUNDARY_RE = re.compile(r"([。！？；]+(?:[”’」』）\)]*))")
_WS_RE = re.compile(r"\s+")

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![A-Za-z0-9_])")
_CURRENCY_RE = re.compile(r"[$€¥£]")
_URL_RE = re.compile(r"https?://[^\s<>\"')\]，。；：！？]+", re.IGNORECASE)
_EN_ARTICLE_RE = re.compile(r"\b(?:article|section|chapter)\s+(\d+)\b", re.IGNORECASE)
_ZH_ARTICLE_RE = re.compile(r"第\s*(\d+|[一二三四五六七八九十百千万]+)\s*[条章节]")

_ZH_NUM_MAP = {
    "零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}


def _zh_num_to_int(s: str) -> Optional[int]:
    if s.isdigit():
        return int(s)
    total = 0
    num = 0
    for ch in s:
        if ch in _ZH_NUM_MAP:
            num = _ZH_NUM_MAP[ch]
        elif ch == "十":
            total += (num if num != 0 else 1) * 10
            num = 0
        elif ch == "百":
            total += (num if num != 0 else 1) * 100
            num = 0
        elif ch == "千":
            total += (num if num != 0 else 1) * 1000
            num = 0
        elif ch == "万":
            total = (total + num) * 10000
            num = 0
        else:
            return None
    return total + num


def normalize_line(text: str) -> str:
    return _WS_RE.sub(" ", unicodedata.normalize("NFKC", text)).strip()


def split_en_sentences(text: str) -> List[str]:
    """Fast abbreviation-aware English sentence splitter."""
    out: List[str] = []
    for para in re.split(r"[\r\n]+", text):
        para = normalize_line(para)
        if not para:
            continue
        start = 0
        for m in _EN_BOUNDARY_RE.finditer(para):
            end = m.end(1)
            chunk = para[start:end].strip()
            # Avoid splitting on common abbreviations or single-letter initials
            prev_word_m = re.search(r"([A-Za-z\.]+)\.$", chunk)
            if prev_word_m:
                token = prev_word_m.group(1).lower()
                if token in _EN_ABBREVS or (len(token) == 1 and token.isalpha()):
                    continue
            if chunk:
                out.append(chunk)
            start = m.end()
        tail = para[start:].strip()
        if tail:
            out.append(tail)
    return out


def split_zh_sentences(text: str) -> List[str]:
    """Chinese sentence splitter preserving closing quotes and punctuation."""
    out: List[str] = []
    for para in re.split(r"[\r\n]+", text):
        para = normalize_line(para)
        if not para:
            continue
        parts = _ZH_BOUNDARY_RE.split(para)
        buf = ""
        for i, part in enumerate(parts):
            if i % 2 == 0:
                buf += part
            else:
                buf += part
                s = buf.strip()
                if s:
                    out.append(s)
                buf = ""
        tail = buf.strip()
        if tail:
            out.append(tail)
    return out


# ---------------------------------------------------------------------------
# 3. Anchor Extraction & EN↔ZH Length-Based Gale-Church DP
# ---------------------------------------------------------------------------


def effective_en_len(text: str) -> float:
    return max(1.0, float(len(re.sub(r"\s+", "", text))))


def effective_zh_len(text: str) -> float:
    """Scale CJK characters (~2.5× EN char info density) to match English length space."""
    no_ws = re.sub(r"\s+", "", text)
    cjk = len(_CJK_RE.findall(no_ws))
    other = len(no_ws) - cjk
    return max(1.0, other + 2.5 * cjk)


def extract_anchors(text: str, is_zh: bool = False) -> set[str]:
    t = unicodedata.normalize("NFKC", text)
    anchors: set[str] = set()
    for u in _URL_RE.findall(t):
        anchors.add("url:" + u.rstrip(".,;:!?").lower())
    t_no_url = _URL_RE.sub(" ", t)
    for c in _CURRENCY_RE.findall(t_no_url):
        anchors.add("cur:" + c)
    for n in _NUM_RE.findall(t_no_url):
        anchors.add("num:" + n.replace(",", ""))
    if is_zh:
        for m in _ZH_ARTICLE_RE.findall(t_no_url):
            val = _zh_num_to_int(m)
            if val is not None:
                anchors.add(f"art:{val}")
    else:
        for m in _EN_ARTICLE_RE.findall(t_no_url):
            anchors.add(f"art:{int(m)}")
    return anchors


def _bead_length_cost(en_len: float, zh_len: float, mean_ratio: float = 1.0, variance: float = 6.8) -> float:
    """Normalized Gale-Church quadratic cost (lower is better)."""
    if en_len <= 0 and zh_len <= 0:
        return 0.0
    if en_len <= 0 or zh_len <= 0:
        return 12.0  # insertion/deletion penalty
    expected = (en_len * mean_ratio + zh_len) * 0.5
    delta = (zh_len - en_len * mean_ratio) / math.sqrt(max(1.0, variance * expected))
    # Clamp extreme divergence softly while penalizing clearly mismatched lengths
    return 0.5 * delta * delta


# (de, dz, prior_cost)
_BEADS: Tuple[Tuple[int, int, float], ...] = (
    (1, 1, 0.0),    # 1-to-1 (preferred)
    (1, 2, 2.3),    # 1 EN split into 2 ZH
    (2, 1, 2.3),    # 2 EN merged into 1 ZH
    (2, 2, 4.4),    # 2-to-2 complex reorder
    (1, 0, 5.8),    # EN deletion / skip
    (0, 1, 5.8),    # ZH insertion / skip
)


def align_sentences_dp(
    en_sents: Sequence[str],
    zh_sents: Sequence[str],
    anchor_bonus: float = 2.6,
    window_band: int = 18,
) -> List[Tuple[str, str, str, float, int]]:
    """
    Align EN and ZH sentence lists using banded Gale-Church DP + anchor bonuses.

    Returns list of (en_merged, zh_merged, bead_label, confidence_score, anchor_hits).
    confidence_score is in (0, 1] where higher is better.
    """
    n = len(en_sents)
    m = len(zh_sents)
    if n == 0 or m == 0:
        return []

    en_lens = [effective_en_len(s) for s in en_sents]
    zh_lens = [effective_zh_len(s) for s in zh_sents]
    en_anchors = [extract_anchors(s, is_zh=False) for s in en_sents]
    zh_anchors = [extract_anchors(s, is_zh=True) for s in zh_sents]

    total_en = sum(en_lens)
    total_zh = sum(zh_lens)
    # Adaptive ratio bounded safely for noisy documents
    mean_ratio = max(0.55, min(1.85, total_zh / max(1.0, total_en)))

    # Banded DP keeps runtime fast even on long legal/policy documents
    band = max(window_band, abs(n - m) + 10)
    INF = 1e18
    dp_cost: Dict[Tuple[int, int], float] = {(0, 0): 0.0}
    back: Dict[Tuple[int, int], Tuple[int, int, int, int, float, int]] = {}

    for i in range(n + 1):
        expected_j = int(round(i * (m / max(1, n))))
        j_lo = max(0, expected_j - band)
        j_hi = min(m, expected_j + band)
        for j in range(j_lo, j_hi + 1):
            cur = dp_cost.get((i, j), INF)
            if cur >= INF:
                continue
            for de, dz, prior in _BEADS:
                ni, nj = i + de, j + dz
                if ni > n or nj > m:
                    continue
                if de == 0 and dz == 0:
                    continue
                el = sum(en_lens[i:ni]) if de > 0 else 0.0
                zl = sum(zh_lens[j:nj]) if dz > 0 else 0.0
                len_cost = _bead_length_cost(el, zl, mean_ratio=mean_ratio)

                # Anchor overlap bonus (strongly locks numbers, currencies, URLs, article IDs)
                hits = 0
                bonus = 0.0
                if de > 0 and dz > 0:
                    ea = set().union(*en_anchors[i:ni])
                    za = set().union(*zh_anchors[j:nj])
                    hits = len(ea & za)
                    if hits > 0:
                        bonus = min(8.0, hits * anchor_bonus)

                step_cost = prior + len_cost - bonus
                cand = cur + step_cost
                if cand < dp_cost.get((ni, nj), INF):
                    dp_cost[(ni, nj)] = cand
                    back[(ni, nj)] = (i, j, de, dz, max(0.0, len_cost + prior - bonus), hits)

    if (n, m) not in back:
        # Fallback direct monotonic 1-1 zip if extreme band mismatch occurred
        k = min(n, m)
        return [(en_sents[idx], zh_sents[idx], "1-1", 0.5, len(en_anchors[idx] & zh_anchors[idx])) for idx in range(k)]

    # Backtrack
    aligned: List[Tuple[str, str, str, float, int]] = []
    ci, cj = n, m
    while (ci, cj) != (0, 0):
        pi, pj, de, dz, local_cost, hits = back[(ci, cj)]
        if de > 0 and dz > 0:
            en_txt = " ".join(en_sents[pi:ci]).strip()
            zh_txt = "".join(zh_sents[pj:cj]).strip()
            # Map local DP cost into smooth confidence in (0, 1]
            conf = 1.0 / (1.0 + math.exp((local_cost - 2.2) * 0.65))
            if hits > 0:
                conf = min(0.9999, conf + 0.08 * min(hits, 3))
            aligned.append((en_txt, zh_txt, f"{de}-{dz}", round(conf, 4), hits))
        ci, cj = pi, pj
    aligned.reverse()
    return aligned


# ---------------------------------------------------------------------------
# 4. Multi-Threaded Document Processing Pipeline
# ---------------------------------------------------------------------------


def align_single_document(
    doc: DocPair,
    cleaner: dp.HeuristicFilter,
    decontam: Optional[dp.DecontamIndex],
    min_score: float,
    anchor_bonus: float,
) -> Tuple[List[AlignedPair], Counter]:
    stats: Counter = Counter()
    en_sents = split_en_sentences(doc.en_text)
    zh_sents = split_zh_sentences(doc.zh_text)
    stats["en_sentences"] += len(en_sents)
    stats["zh_sentences"] += len(zh_sents)

    raw_pairs = align_sentences_dp(en_sents, zh_sents, anchor_bonus=anchor_bonus)
    stats["raw_aligned_pairs"] += len(raw_pairs)

    kept: List[AlignedPair] = []
    for en, zh, bead, score, hits in raw_pairs:
        if score < min_score:
            stats["drop_low_align_score"] += 1
            continue
        res = cleaner.check(en, zh)
        if not res.passed:
            key = res.reason if res.reason.startswith("drop_") else f"drop_{res.reason}"
            stats[key] += 1
            continue
        if decontam is not None and (decontam.is_contaminated(en) or decontam.is_contaminated(zh)):
            stats["drop_decontam"] += 1
            continue
        kept.append(
            AlignedPair(
                doc_id=doc.doc_id,
                en=en,
                zh=zh,
                bead=bead,
                score=score,
                anchor_hits=hits,
                license=doc.license,
                domain=doc.domain,
                source=doc.source,
            )
        )
        stats[f"bead_{bead}"] += 1
    return kept, stats


def build_dry_run_docs() -> List[DocPair]:
    """Realistic offline EN↔ZH bilateral / legal / technical documents for verification."""
    return [
        DocPair(
            doc_id="prc_art5_demo",
            license="prc_art5",
            domain="legal",
            source="dry_run",
            en_text=(
                "Article 5 This Law shall not apply to laws, regulations, resolutions, decisions and orders of State organs.\n"
                "Official translations of legislative, administrative, and judicial documents are also excluded from copyright protection.\n"
                "Article 6 The State encourages technological innovation and protects legitimate rights and interests."
            ),
            zh_text=(
                "第五条 本法不适用于法律、法规，国家机关的决议、决定和命令。\n"
                "具有立法、行政、司法性质的文件，及其官方正式译文，同样不受著作权保护。\n"
                "第六条 国家鼓励技术创新。依法保护相关合法权益。"
            ),
        ),
        DocPair(
            doc_id="sec_finance_demo",
            license="17 U.S.C. § 105",
            domain="business",
            source="dry_run",
            en_text=(
                "Total quarterly revenue reached $6,678.12 million, an increase of 14.2% year over year.\n"
                "Operating expenses were kept below €1,250.00 million across all regions. Cash reserves remained strong at $9,400.50 million.\n"
                "NOISE HEADER UNMATCHED LINE 99999\n"
                "The updated filing is published at https://www.sec.gov/data-research for public inspection."
            ),
            zh_text=(
                "本季度总营收达到 $6,678.12 百万，同比增长 14.2%。\n"
                "各地区运营费用均控制在 €1,250.00 百万以下，现金储备维持在 $9,400.50 百万的稳健水平。\n"
                "更新后的申报文件已发布在 https://www.sec.gov/data-research 供公众查阅。"
            ),
        ),
        DocPair(
            doc_id="tech_b580_demo",
            license="self_synthesized",
            domain="tech",
            source="dry_run",
            en_text=(
                "Static W8A8 weights occupy 11.188 MiB inside the 18.0 MiB shared L2 cache.\n"
                "Enable layer sharing to shrink weights down to 8.009 MiB and fit batch 32×64 without spilling to VRAM.\n"
                "Check release v2.14.3 notes for OpenVINO GPU benchmark scripts and latency thresholds."
            ),
            zh_text=(
                "静态 W8A8 权重在 18.0 MiB 共享 L2 缓存中占用 11.188 MiB。\n"
                "开启跨层共享可将权重压至 8.009 MiB，使 32×64 批处理完整驻留缓存而无需溢出至显存。\n"
                "请查阅 v2.14.3 版本说明以获取 OpenVINO GPU 基准脚本和延迟阈值。"
            ),
        ),
    ]


def load_doc_pairs(args: argparse.Namespace) -> List[DocPair]:
    if args.dry_run:
        return build_dry_run_docs()

    docs: List[DocPair] = []
    if args.en_file and args.zh_file:
        docs.append(
            DocPair(
                doc_id=args.en_file.stem,
                en_text=args.en_file.read_text(encoding="utf-8"),
                zh_text=args.zh_file.read_text(encoding="utf-8"),
                license=args.license,
                domain=args.domain,
                source=str(args.en_file.name),
            )
        )
    elif args.en_dir and args.zh_dir:
        zh_map = {p.stem: p for p in args.zh_dir.glob("*.txt")}
        zh_map.update({p.stem: p for p in args.zh_dir.glob("*.zh")})
        for en_p in sorted(list(args.en_dir.glob("*.txt")) + list(args.en_dir.glob("*.en"))):
            if en_p.stem in zh_map:
                docs.append(
                    DocPair(
                        doc_id=en_p.stem,
                        en_text=en_p.read_text(encoding="utf-8"),
                        zh_text=zh_map[en_p.stem].read_text(encoding="utf-8"),
                        license=args.license,
                        domain=args.domain,
                        source=en_p.name,
                    )
                )
    elif args.input_jsonl:
        with args.input_jsonl.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                en_txt = str(obj.get("en") or obj.get("src_text") or obj.get("src") or "")
                zh_txt = str(obj.get("zh") or obj.get("tgt_text") or obj.get("tgt") or "")
                if en_txt and zh_txt:
                    docs.append(
                        DocPair(
                            doc_id=str(obj.get("doc_id") or obj.get("id") or f"doc_{idx:05d}"),
                            en_text=en_txt,
                            zh_text=zh_txt,
                            license=str(obj.get("license") or args.license),
                            domain=str(obj.get("domain") or args.domain),
                            source=str(obj.get("source") or args.input_jsonl.name),
                        )
                    )
    else:
        raise ValueError("Provide --dry_run, --en_file/--zh_file, --en_dir/--zh_dir, or --input_jsonl.")
    return docs


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    default_threads = max(2, (os.cpu_count() or 2) * 2)
    p = argparse.ArgumentParser(description="Pan NMT Multi-Threaded EN↔ZH Sentence Aligner")
    p.add_argument("--dry_run", action="store_true", help="Run offline verification on built-in EN-ZH documents")
    p.add_argument("--en_file", type=Path, default=None)
    p.add_argument("--zh_file", type=Path, default=None)
    p.add_argument("--en_dir", type=Path, default=None)
    p.add_argument("--zh_dir", type=Path, default=None)
    p.add_argument("--input_jsonl", type=Path, default=None)
    p.add_argument("--output_tsv", type=Path, default=Path("aligned_en_zh.tsv"))
    p.add_argument("--output_jsonl", type=Path, default=None)
    p.add_argument("--report_json", type=Path, default=None)
    p.add_argument("--include_score_col", action="store_true")
    p.add_argument("--threads", type=int, default=default_threads, help="Worker thread count (ThreadPoolExecutor)")
    p.add_argument("--min_score", type=float, default=0.35, help="Minimum alignment confidence score [0..1]")
    p.add_argument("--anchor_bonus", type=float, default=2.6, help="DP bonus per shared numeric/URL/article anchor")
    p.add_argument("--allow_entity_mismatch", action="store_true", help="Disable Q12 entity/number check")
    p.add_argument("--decontam_files", type=Path, nargs="*", default=[])
    p.add_argument("--license", type=str, default="Public Domain")
    p.add_argument("--domain", type=str, default="general")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()

    docs = load_doc_pairs(args)
    cleaner = dp.HeuristicFilter(dp.FilterConfig(check_must_preserve=not args.allow_entity_mismatch))
    decontam: Optional[dp.DecontamIndex] = None
    if args.decontam_files:
        decontam = dp.DecontamIndex()
        for df in args.decontam_files:
            decontam.load_file(df)

    all_kept: List[AlignedPair] = []
    agg_stats: Counter = Counter()
    threads = max(1, min(args.threads, max(1, len(docs))))

    if threads == 1:
        for d in docs:
            pairs, st = align_single_document(d, cleaner, decontam, args.min_score, args.anchor_bonus)
            all_kept.extend(pairs)
            agg_stats.update(st)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as pool:
            futs = [
                pool.submit(align_single_document, d, cleaner, decontam, args.min_score, args.anchor_bonus)
                for d in docs
            ]
            for fut in concurrent.futures.as_completed(futs):
                pairs, st = fut.result()
                all_kept.extend(pairs)
                agg_stats.update(st)

    # Global exact + normalized dedup
    seen_en: set[str] = set()
    final_pairs: List[AlignedPair] = []
    dup_dropped = 0
    for ap in all_kept:
        key = re.sub(r"[\W_]+", "", ap.en.lower())
        if key in seen_en:
            dup_dropped += 1
            continue
        seen_en.add(key)
        final_pairs.append(ap)

    # Deterministic output order
    final_pairs.sort(key=lambda x: (x.doc_id, x.en))

    args.output_tsv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_tsv.open("w", encoding="utf-8") as ft:
        for ap in final_pairs:
            s = ap.en.replace("\t", " ").replace("\n", " ")
            t = ap.zh.replace("\t", " ").replace("\n", " ")
            if args.include_score_col:
                ft.write(f"{s}\t{t}\t{ap.score:.4f}\n")
            else:
                ft.write(f"{s}\t{t}\n")

    if args.output_jsonl is not None:
        args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.output_jsonl.open("w", encoding="utf-8") as fj:
            for ap in final_pairs:
                fj.write(json.dumps(asdict(ap), ensure_ascii=False) + "\n")

    elapsed = time.perf_counter() - t0
    bead_dist = {k.replace("bead_", ""): v for k, v in sorted(agg_stats.items()) if k.startswith("bead_")}
    drop_dist = {k: v for k, v in sorted(agg_stats.items()) if k.startswith("drop_")}
    if dup_dropped:
        drop_dist["drop_dedup_norm"] = dup_dropped

    report = {
        "docs_processed": len(docs),
        "threads_used": threads,
        "en_sentences": agg_stats["en_sentences"],
        "zh_sentences": agg_stats["zh_sentences"],
        "raw_aligned_pairs": agg_stats["raw_aligned_pairs"],
        "kept_pairs": len(final_pairs),
        "bead_dist": bead_dist,
        "drop_reasons": drop_dist,
        "elapsed_sec": round(elapsed, 4),
        "pairs_per_sec": round(len(final_pairs) / max(1e-6, elapsed), 2),
    }

    print(f"=== Pan Multi-Threaded EN↔ZH Aligner ===")
    print(f"Docs / Threads  : {len(docs)} docs | {threads} threads | {elapsed:.4f}s")
    print(f"Sentences       : EN={report['en_sentences']} | ZH={report['zh_sentences']}")
    print(f"Aligned & Kept  : {len(final_pairs)} / {report['raw_aligned_pairs']} raw pairs ({report['pairs_per_sec']} pairs/s)")
    print(f"Bead Dist       : {json.dumps(bead_dist)}")
    print(f"Drop Breakdown  : {json.dumps(drop_dist, ensure_ascii=False)}")
    print(f"Output TSV      : {args.output_tsv}")

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Audit Report    : {args.report_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
