#!/usr/bin/env python3
"""
Pan Lightweight NMT — Multi-Process Public-Domain-Strict Corpus Cleaning Pipeline (`prepare_corpus.py`)

Upgraded Q01–Q05 + Eval Decontamination pipeline preserving full CLI backward
compatibility with the original Pan `prepare_corpus.py`.

Stages:
  - Q01 Hard License Gate (`--strict_pd_only` default True, `--allow_open_attrib`,
        `--license_key`, `--default_license`):
        Allows only Public Domain / CC0 / zero-attribution licenses in strict mode.
  - Q02 Public Domain & Noise Cleanup:
        Placeholder-safe stripping of Project Gutenberg headers/footers,
        SEC XBRL/HTML/script/style tags, subtitle `{\\an8}` & wiki `{{...}}` templates,
        Unicode NFKC normalization, zero-width/control-char stripping, whitespace
        collapse, mojibake detection, and exact + normalized deduplication.
  - Q03 Archaic & OCR Noise Filter (`--filter_archaic`, `--min_year`):
        Filters archaic English words (`thou`, `thee`, `thy`, `thine`, `hath`, `doth`,
        `wherefore`, `shalt`, `ere`), high-garbage OCR noise, and metadata `year < min_year`.
  - Q04 Domain-Aware Bounds & B580 Static Bucket Tagging (`--domain`):
        `ui` (1..16 est tokens, 2..128 chars), `hard_long` (64..256 est tokens),
        and default (`--min_chars`..`--max_chars`). Tags every kept record with a
        B580 static bucket (`32`, `64`, `128`, `256`) and reports distribution.
  - Q05 Placeholder Preservation, Script Ratio & Eval Decontamination (`--decontam_files`):
        Preserves `%s`, `%d`, `{count}`, `{name}`, `&File` placeholders; enforces script
        ratios (EN >= 0.70, or >= 0.45 for `ui`/`entities`; ZH >= 0.40 with optional
        `opencc` Hant->Hans conversion); drops any record sharing a 13-word (EN) or
        20-CJK-char (ZH) n-gram with held-out eval files.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import random
import re
import statistics
import sys
import time
import unicodedata
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple


# ---------------------------------------------------------------------------
# 1. Optional OpenCC (Traditional -> Simplified Chinese)
# ---------------------------------------------------------------------------

_OPENCC_CONVERTER: Any = None
try:
    from opencc import OpenCC as _OpenCC  # type: ignore

    _OPENCC_CONVERTER = _OpenCC("t2s")
except Exception:
    _OPENCC_CONVERTER = None


def maybe_convert_hant_to_hans(text: str, lang: str) -> str:
    """Convert Traditional Chinese to Simplified Chinese if `opencc` is available."""
    if _OPENCC_CONVERTER is not None and lang == "zh":
        try:
            return _OPENCC_CONVERTER.convert(text)
        except Exception:
            return text
    return text


# ---------------------------------------------------------------------------
# 2. Data Structures & Constants
# ---------------------------------------------------------------------------

@dataclass
class RawRecord:
    src: str
    tgt: Optional[str] = None
    source_tag: str = "input"
    license: Optional[str] = None
    year: Optional[int] = None


@dataclass
class CleanRecord:
    src: str
    tgt: Optional[str] = None
    bucket: str = "medium"
    b580_bucket: str = "32"
    char_len: int = 0
    est_tokens: int = 0


@dataclass
class CleanConfig:
    lang: str = "en"  # "en" | "zh" | "any"
    domain: str = "auto"
    min_chars: int = 8
    max_chars: int = 512
    min_lang_ratio: Optional[float] = None
    max_cjk_for_en: float = 0.15
    dedup_exact: bool = True
    dedup_normalized: bool = True
    short_max: int = 48
    medium_max: int = 128
    # Q01
    strict_pd_only: bool = True
    default_license: str = ""
    # Q03
    filter_archaic: bool = True
    min_year: Optional[int] = None
    # Q04
    min_est_tokens: Optional[int] = None
    max_est_tokens: Optional[int] = None
    # Parallelism
    workers: int = 1


# Allowed Public Domain / CC0 / zero-attribution normalized licenses (Q01)
ALLOWED_PD_LICENSES: FrozenSet[str] = frozenset({
    "public domain",
    "pd",
    "cc0",
    "cc0-1.0",
    "cc0 1.0",
    "17 u.s.c. 105",
    "17 u.s.c. § 105",
    "us_gov_pd",
    "prc_art5",
    "self_synthesized",
    "unlicense",
})

# Explicit reject markers in strict PD-only mode (Q01)
_STRICT_REJECT_SUBSTRINGS: Tuple[str, ...] = (
    "cc-by",
    "cc by",
    "odc-by",
    "odc by",
    "cc-by-sa",
    "mpl",
    "gpl",
    "lgpl",
    "agpl",
    "proprietary",
    "all rights reserved",
)
_STRICT_REJECT_TOKEN_RE = re.compile(r"(?:^|[\s\-_/.,;()])(nc|nd|by-nc|by-nd|sa)(?:$|[\s\-_/.,;()])", re.IGNORECASE)

# Allowed open-attribution license prefixes when --allow_open_attrib is set
_OPEN_ATTRIB_PREFIXES: Tuple[str, ...] = (
    "cc-by",
    "cc by",
    "odc-by",
    "odc by",
    "mit",
    "apache",
    "bsd",
    "mpl",
    "isc",
)

# Q02 cleaning regexes
_GUTENBERG_MARKER_RE = re.compile(
    r"\*{3}\s*(?:START|END)\s+OF\s+(?:THE|THIS)?\s*PROJECT\s+GUTENBERG.*?\*{3}",
    re.IGNORECASE | re.DOTALL,
)
_SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
# SEC XBRL / XML / HTML tags (matches <tag ...>, </tag>, <ix:nonNumeric ...>, <us-gaap:.../>)
_XBRL_HTML_TAG_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9_:\-]*\b[^>]*?/?>")
# ASS/SSA subtitle override tags such as {\an8}, {\pos(100,200)}, {\i1}
_SUBTITLE_TAG_RE = re.compile(r"\{\\[a-zA-Z]+[^}]*\}")
# MediaWiki template markup {{cite web|...}}
_WIKI_TEMPLATE_RE = re.compile(r"\{\{[^{}]*\}\}")
_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_ONLY_RE = re.compile(r"^[\W_]+$", re.UNICODE)
_NORM_STRIP_RE = re.compile(r"[\W_]+", re.UNICODE)
_LATIN_CHAR_RE = re.compile(r"[A-Za-z\u00c0-\u024f]")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_MOJIBAKE_RE = re.compile(r"(\ufffd|Ã[\x80-\xbf]|â€[\x90-\xbf]|ï»¿)")

# Q05 Placeholder preservation regexes (applied AFTER subtitle/wiki stripping, BEFORE tag/html stripping)
_PLACEHOLDER_PATTERNS: List[re.Pattern[str]] = [
    # printf-style: %s, %d, %.2f, %(name)s, %%
    re.compile(r"%(?:\([^)]+\))?[-+#0 ]*(?:\d+|\*)?(?:\.(?:\d+|\*))?[hlL]?[diouxXeEfFgGcrs%]"),
    # brace-style: {count}, {name}, {0}, {price:.2f}
    re.compile(r"\{[A-Za-z0-9_][A-Za-z0-9_.:!\-]*\}"),
    # UI accelerator mnemonics like &File, &Open (excluding HTML entities like &amp;, &lt;, &nbsp;, &#123;)
    re.compile(r"(?<![A-Za-z0-9_])&(?!(?:amp|lt|gt|quot|apos|nbsp|#\d+|#x[0-9a-fA-F]+);)[A-Za-z][A-Za-z0-9_]*"),
]
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")

# Q03 Archaic English & OCR noise regexes
_ARCHAIC_EN_RE = re.compile(
    r"\b(?:thou|thee|thy|thine|hath|doth|wherefore|shalt|ere)\b",
    re.IGNORECASE,
)
_OCR_GARBAGE_RUN_RE = re.compile(r"(?:\|{2,}|~{3,}|\^{3,}|`{3,}|_{4,}|[^\w\s.,;:!?\'\"()\[\]\-\u4e00-\u9fff\u3400-\u4dbf]{4,})")
_NORMAL_CHAR_RE = re.compile(
    r"[A-Za-z0-9\u00c0-\u024f\u4e00-\u9fff\u3400-\u4dbf\u3000-\u303f\uff00-\uffef\s.,;:!?\'\"()\[\]{}%&+=/\-–—_@#$^*<>]"
)

# Q04 Fast word + CJK token estimator
_EST_TOKEN_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]|[A-Za-z0-9_]+|[^\s\w]")

# Q05 Eval decontamination word tokenizer
_DECONTAM_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")
EN_DECONTAM_N = 13
ZH_DECONTAM_N = 20

# B580 static buckets
B580_BUCKETS: Tuple[str, ...] = ("32", "64", "128", "256")
VALID_DOMAINS: Tuple[str, ...] = (
    "auto",
    "news",
    "dialogue",
    "tech",
    "business",
    "academic",
    "ui",
    "hard_long",
    "entities",
)


# ---------------------------------------------------------------------------
# 3. Built-in Offline Dry-Run Corpus
# ---------------------------------------------------------------------------

_DRY_RUN_CORPUS: List[RawRecord] = [
    # --- Short clean English sentences (<= 48 chars) ---
    RawRecord("Restart the service after editing config.", license="public domain", year=2024),
    RawRecord("INT8 quantization cuts memory usage by 4x.", license="cc0-1.0", year=2024),
    RawRecord("Save the checkpoint before exiting.", license="self_synthesized", year=2025),
    RawRecord("Latency dropped below ten milliseconds.", license="us_gov_pd", year=2024),
    RawRecord("Enable byte fallback to avoid unknown tokens.", license="unlicense", year=2023),
    RawRecord("Shared vocabularies reduce embedding size.", license="pd", year=2024),
    # --- Medium clean English sentences (49..128 chars) ---
    RawRecord("Neural machine translation models can run directly on edge CPUs after INT8 quantization.", license="cc0", year=2024),
    RawRecord("Lexical shortlists restrict the decoder output projection to a small set of candidate tokens.", license="public domain", year=2023),
    RawRecord("Sequence-level knowledge distillation transfers the fluent output distribution of a large LLM teacher.", license="self_synthesized", year=2025),
    RawRecord("Deep and thin encoders allocate most parameters to source representation rather than decoding.", license="17 u.s.c. § 105", year=2024),
    RawRecord("Minimum Bayes Risk decoding selects the hypothesis with the highest expected utility across candidates.", license="cc0 1.0", year=2024),
    RawRecord("Pre-RMSNorm with RoPE and SwiGLU stabilizes deep-thin encoder training on consumer GPUs.", license="prc_art5", year=2024),
    # --- Long clean English sentences (> 128 chars) ---
    RawRecord(
        "By combining a ten-layer deep-thin encoder with a single-layer SSRU decoder and tied 16k SentencePiece "
        "embeddings, Pan keeps its INT8 footprint under twenty megabytes while sustaining high CPU throughput.",
        license="self_synthesized",
        year=2025,
    ),
    RawRecord(
        "During offline distillation, each source sentence is translated into multiple candidate hypotheses by "
        "a strong LLM teacher, filtered by heuristic checks, and reranked using character-level chrF MBR scoring.",
        license="public domain",
        year=2024,
    ),
    RawRecord(
        "Quantization-aware training applies symmetric per-channel INT8 fake quantization with straight-through "
        "estimators so that linear weights adapt smoothly before exporting the final compact edge runtime binary.",
        license="cc0-1.0",
        year=2024,
    ),
    RawRecord(
        "Iterative CTC refinement feeds the discrete first-pass draft embeddings back into a lightweight "
        "bidirectional layer, closing much of the quality gap with autoregressive decoding at parallel speed.",
        license="us_gov_pd",
        year=2024,
    ),
    RawRecord(
        "Stratified length sampling prevents the distillation corpus from being dominated by short UI strings "
        "or overly verbose web paragraphs, ensuring balanced exposure across short, medium, and long sequences.",
        license="self_synthesized",
        year=2025,
    ),
    RawRecord(
        "When serving batch-size-one translation requests on a four-core laptop CPU, caching encoder key-value "
        "projections and restricting the softmax to a lexical shortlist yields substantial decoding speedups.",
        license="17 u.s.c. 105",
        year=2024,
    ),
    # --- Dirty HTML / XBRL / Gutenberg / subtitle / NFKC / control-char samples (recoverable after cleaning) ---
    RawRecord(
        "<p>Edge <b>NMT</b> deployment &amp; CPU caching work seamlessly\u200b together.</p>",
        license="public domain",
        year=2024,
    ),
    RawRecord(
        "<div><script>alert('x')</script>Ｆｕｌｌｗｉｄｔｈ　ＮＦＫＣ　normalization\x07 cleans\tnoisy\x00 text.</div>",
        license="cc0-1.0",
        year=2024,
    ),
    RawRecord(
        "{\\an8}<ix:nonNumeric name=\"us-gaap:EntityName\">Quarterly revenue rose cleanly</ix:nonNumeric> in this filing {{cite web|url=x}}.",
        license="us_gov_pd",
        year=2024,
    ),
    RawRecord(
        "Click &File to export %d rows ({count} selected) using %s format.",
        license="self_synthesized",
        year=2025,
    ),
    # --- Gutenberg header marker (becomes empty -> dropped) ---
    RawRecord(
        "*** START OF THE PROJECT GUTENBERG EBOOK SAMPLE BOOK ***",
        license="public domain",
        year=1900,
    ),
    # --- Q01 License gate rejections ---
    RawRecord("This sentence has a CC-BY attribution license and must be blocked.", license="cc-by-4.0", year=2024),
    RawRecord("This sentence has an ODC-By license and must be blocked in strict mode.", license="odc-by", year=2024),
    RawRecord("This sentence has a non-commercial license and must be blocked.", license="cc-by-nc-4.0", year=2024),
    RawRecord("This sentence has no license metadata and must be blocked in strict mode.", license=None, year=2024),
    # --- Q03 Archaic & OCR noise rejections ---
    RawRecord("Wherefore hath thou forsaken thy old translation model?", license="public domain", year=1890),
    RawRecord("OCR garbage ||||| ~~~ ^^^^ ``` ### ¤¥¦§¨©ª«¬®¯°±²³´µ¶·¸¹º»¼½¾¿", license="public domain", year=1950),
    # --- Exact duplicates ---
    RawRecord("Restart the service after editing config.", license="public domain", year=2024),
    RawRecord("Neural machine translation models can run directly on edge CPUs after INT8 quantization.", license="cc0", year=2024),
    # --- Normalized duplicates (case / punctuation / extra spaces) ---
    RawRecord("  restart   the service after editing config!!!  ", license="public domain", year=2024),
    RawRecord("NEURAL MACHINE TRANSLATION MODELS CAN RUN DIRECTLY ON EDGE CPUS AFTER INT8 QUANTIZATION", license="cc0", year=2024),
    # --- Too short / empty / punctuation-only ---
    RawRecord("", license="public domain", year=2024),
    RawRecord("   !!! ??? ---   ", license="public domain", year=2024),
    RawRecord("OK.", license="public domain", year=2024),
    # --- HTML-only (becomes empty after stripping tags) ---
    RawRecord("<br/><div class='spacer'>&nbsp;</div>", license="public domain", year=2024),
    # --- Mojibake / garbled text ---
    RawRecord("Broken encoding sample \ufffd\ufffd\ufffd cannot be decoded properly.", license="public domain", year=2024),
    RawRecord("Garbled UTF-8 text Ã©Ã¨Ãª â€œbrokenâ€ string in crawl dump.", license="public domain", year=2024),
    # --- Non-target language samples (filtered when --lang en) ---
    RawRecord("神经机器翻译模型在经过INT8量化后可以直接在边缘CPU上运行。", license="public domain", year=2024),
    RawRecord("これは日本語のテスト文章であり、英語コーパスから除外されるべきです。", license="public domain", year=2024),
    RawRecord("Привет мир, это тестовое предложение на русском языке для проверки фильтра.", license="public domain", year=2024),
]


# ---------------------------------------------------------------------------
# 4. Q01–Q05 Logic & Eval Decontamination
# ---------------------------------------------------------------------------

def normalize_license(raw: Optional[str]) -> str:
    if raw is None:
        return ""
    s = unicodedata.normalize("NFKC", str(raw)).strip().lower()
    s = _WHITESPACE_RE.sub(" ", s)
    return s


def check_license_q01(raw_license: Optional[str], cfg: CleanConfig) -> bool:
    """Return True if the record's license passes Q01."""
    lic = normalize_license(raw_license)
    if not lic:
        lic = normalize_license(cfg.default_license)
    if not lic:
        return False

    if cfg.strict_pd_only:
        # Explicitly reject attribution/copyleft/NC/ND/proprietary markers first
        for bad in _STRICT_REJECT_SUBSTRINGS:
            if bad in lic:
                return False
        if _STRICT_REJECT_TOKEN_RE.search(lic):
            return False
        return lic in ALLOWED_PD_LICENSES

    # --allow_open_attrib mode: allow PD set plus open-attribution licenses (still reject NC/ND/proprietary)
    if lic in ALLOWED_PD_LICENSES:
        return True
    if _STRICT_REJECT_TOKEN_RE.search(lic) or "proprietary" in lic or "all rights reserved" in lic:
        return False
    return any(lic.startswith(pfx) for pfx in _OPEN_ATTRIB_PREFIXES)


def strip_control_chars(text: str) -> str:
    """Remove Unicode control/format/surrogate & zero-width chars."""
    s = _ZERO_WIDTH_RE.sub("", text)
    out: List[str] = []
    for ch in s:
        if ch in ("\t", "\n", "\r", " "):
            out.append(" ")
            continue
        cat = unicodedata.category(ch)
        if cat in ("Cc", "Cf", "Cs"):
            continue
        out.append(ch)
    return "".join(out)


def _mask_placeholders(text: str) -> Tuple[str, List[Tuple[str, str]]]:
    """Replace printf, brace, and UI accelerator placeholders with sentinel tokens."""
    masks: List[Tuple[str, str]] = []

    def _repl(match: re.Match[str]) -> str:
        token = f"\ue000PH{len(masks)}\ue001"
        masks.append((token, match.group(0)))
        return token

    s = text
    for pat in _PLACEHOLDER_PATTERNS:
        s = pat.sub(_repl, s)
    return s, masks


def _restore_placeholders(text: str, masks: List[Tuple[str, str]]) -> str:
    s = text
    for token, original in masks:
        s = s.replace(token, original)
    return s


def clean_text_q02(text: str, lang: str = "en") -> str:
    """
    Q02 cleanup with Q05 placeholder preservation:
      1. Strip Project Gutenberg header/footer markers, subtitle `{\\an8}` & wiki `{{...}}`
      2. Mask `%s`, `%d`, `{count}`, `{name}`, `&File` placeholders
      3. Strip `<script>`, `<style>`, SEC XBRL/XML/HTML tags & unescape HTML entities
      4. Restore placeholders verbatim
      5. Unicode NFKC normalization, zero-width/control char strip, whitespace collapse
      6. Optional `opencc` Hant->Hans conversion when `lang == "zh"`
    """
    s = _GUTENBERG_MARKER_RE.sub(" ", text)
    s = _SUBTITLE_TAG_RE.sub(" ", s)
    # Iteratively strip nested simple wiki templates (bounded)
    for _ in range(3):
        next_s = _WIKI_TEMPLATE_RE.sub(" ", s)
        if next_s == s:
            break
        s = next_s

    s, masks = _mask_placeholders(s)
    s = _SCRIPT_STYLE_RE.sub(" ", s)
    s = _XBRL_HTML_TAG_RE.sub(" ", s)
    s = html.unescape(s)
    s = unicodedata.normalize("NFKC", s)
    s = strip_control_chars(s)
    s = _restore_placeholders(s, masks)
    s = _WHITESPACE_RE.sub(" ", s).strip()
    s = maybe_convert_hant_to_hans(s, lang)
    return s


_NORMAL_PUNCT_SET = frozenset(".,;:!?'\"()[]{}%&+=/\\-–—_@#$^*<>。，、；：！？「」『』（）【】《》—…·“”‘’")


def is_ocr_garbage(text: str) -> bool:
    """Detect broken OCR symbol/garbage density (Unicode-letter aware)."""
    if _OCR_GARBAGE_RUN_RE.search(text):
        return True
    non_ws = [c for c in text if not c.isspace()]
    if not non_ws:
        return False
    weird = sum(1 for c in non_ws if not (c.isalnum() or c in _NORMAL_PUNCT_SET))
    ratio = weird / len(non_ws)
    if weird >= 3 and ratio > 0.15:
        return True
    if ratio > 0.35:
        return True
    return False


def check_archaic_ocr_year_q03(text: str, year: Optional[int], cfg: CleanConfig) -> Optional[str]:
    """Return drop reason key if Q03 rejects the record, else None."""
    if cfg.min_year is not None and year is not None and year < cfg.min_year:
        return "drop_q03_year"
    if cfg.filter_archaic and _ARCHAIC_EN_RE.search(text):
        return "drop_q03_archaic"
    if is_ocr_garbage(text):
        return "drop_q03_ocr_noise"
    return None


def estimate_tokens(text: str) -> int:
    """Fast regex word + CJK token estimator."""
    return len(_EST_TOKEN_RE.findall(text))


def assign_b580_bucket(est_tokens: int) -> str:
    if est_tokens <= 32:
        return "32"
    if est_tokens <= 64:
        return "64"
    if est_tokens <= 128:
        return "128"
    return "256"


def assign_bucket(char_len: int, short_max: int, medium_max: int) -> str:
    if char_len <= short_max:
        return "short"
    if char_len <= medium_max:
        return "medium"
    return "long"


def resolve_domain_bounds(
    domain: str,
    min_chars: int,
    max_chars: int,
) -> Tuple[int, int, Optional[int], Optional[int]]:
    """Return (eff_min_chars, eff_max_chars, min_est_tokens, max_est_tokens)."""
    if domain == "ui":
        return 2, 128, 1, 16
    if domain == "hard_long":
        return max(min_chars, 64), max(max_chars, 2048), 64, 256
    return min_chars, max_chars, None, None


def normalized_dedup_key(text: str) -> str:
    return _NORM_STRIP_RE.sub("", text.lower())


def script_ratios(text: str) -> Tuple[float, float]:
    """Return (latin_ratio, cjk_ratio) over non-whitespace characters."""
    non_ws = [c for c in text if not c.isspace()]
    total = len(non_ws)
    if total == 0:
        return 0.0, 0.0
    joined = "".join(non_ws)
    latin = len(_LATIN_CHAR_RE.findall(joined))
    cjk = len(_CJK_CHAR_RE.findall(joined))
    return latin / total, cjk / total


def check_language_q05(
    text: str,
    lang: str,
    domain: str,
    min_lang_ratio: Optional[float],
    max_cjk_for_en: float,
) -> Tuple[bool, Optional[str]]:
    if lang == "any":
        return True, None
    latin_r, cjk_r = script_ratios(text)
    if lang == "en":
        default_thresh = 0.45 if domain in ("ui", "entities") else 0.70
        thresh = default_thresh if min_lang_ratio is None else min_lang_ratio
        if cjk_r > max_cjk_for_en:
            return False, "drop_q05_lang_cjk_in_en"
        if latin_r < thresh:
            return False, "drop_q05_lang_low_latin"
        return True, None
    if lang == "zh":
        thresh = 0.40 if min_lang_ratio is None else min_lang_ratio
        if cjk_r < thresh:
            return False, "drop_q05_lang_low_cjk"
        return True, None
    return True, None


def extract_en_ngrams(text: str, n: int = EN_DECONTAM_N) -> List[str]:
    words = [w.lower() for w in _DECONTAM_WORD_RE.findall(text)]
    if len(words) < n:
        return []
    return [" ".join(words[i : i + n]) for i in range(len(words) - n + 1)]


def extract_zh_ngrams(text: str, n: int = ZH_DECONTAM_N) -> List[str]:
    chars = _CJK_CHAR_RE.findall(text)
    if len(chars) < n:
        return []
    joined = "".join(chars)
    return [joined[i : i + n] for i in range(len(joined) - n + 1)]


def load_decontam_ngrams(
    paths: Optional[Sequence[Path]],
    src_key: Optional[str] = None,
    tgt_key: Optional[str] = None,
) -> Tuple[Set[str], Set[str]]:
    """Load held-out eval TSV/TXT/JSONL files and build EN 13-word and ZH 20-CJK-char n-gram sets."""
    en_ngrams: Set[str] = set()
    zh_ngrams: Set[str] = set()
    if not paths:
        return en_ngrams, zh_ngrams

    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Decontam file not found: {path}")
        fmt = _detect_format(path, "auto")
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for raw_line in f:
                line = raw_line.rstrip("\r\n")
                if not line.strip():
                    continue
                texts: List[str] = []
                if fmt == "jsonl":
                    obj = json.loads(line)
                    for k in (src_key, tgt_key, "src", "source", "tgt", "target", "text", "en", "zh"):
                        if k and k in obj and obj[k]:
                            texts.append(str(obj[k]))
                elif fmt == "tsv":
                    texts.extend(p for p in line.split("\t") if p.strip())
                else:
                    texts.append(line)

                for t in texts:
                    cleaned = clean_text_q02(t, lang="any")
                    for ng in extract_en_ngrams(cleaned, EN_DECONTAM_N):
                        en_ngrams.add(ng)
                    for ng in extract_zh_ngrams(cleaned, ZH_DECONTAM_N):
                        zh_ngrams.add(ng)
    return en_ngrams, zh_ngrams


def is_decontaminated_hit(
    text: str,
    en_eval_ngrams: Set[str],
    zh_eval_ngrams: Set[str],
) -> bool:
    if en_eval_ngrams:
        for ng in extract_en_ngrams(text, EN_DECONTAM_N):
            if ng in en_eval_ngrams:
                return True
    if zh_eval_ngrams:
        for ng in extract_zh_ngrams(text, ZH_DECONTAM_N):
            if ng in zh_eval_ngrams:
                return True
    return False


# ---------------------------------------------------------------------------
# 5. Stateless Single-Record & Multi-Process Chunk Execution
# ---------------------------------------------------------------------------

_WORKER_CFG: Optional[CleanConfig] = None
_WORKER_EN_NGRAMS: Set[str] = set()
_WORKER_ZH_NGRAMS: Set[str] = set()


def _init_worker(
    cfg: CleanConfig,
    en_ngrams: Set[str],
    zh_ngrams: Set[str],
) -> None:
    global _WORKER_CFG, _WORKER_EN_NGRAMS, _WORKER_ZH_NGRAMS
    _WORKER_CFG = cfg
    _WORKER_EN_NGRAMS = en_ngrams
    _WORKER_ZH_NGRAMS = zh_ngrams


def _process_single_record(
    rec: RawRecord,
    cfg: CleanConfig,
    en_eval_ngrams: Set[str],
    zh_eval_ngrams: Set[str],
) -> Tuple[Optional[CleanRecord], Optional[str]]:
    # Q01: Hard License Gate
    if not check_license_q01(rec.license, cfg):
        return None, "drop_q01_license"

    # Q02: Detect mojibake on raw text before NFKC/control stripping
    if _MOJIBAKE_RE.search(rec.src) or (rec.tgt is not None and _MOJIBAKE_RE.search(rec.tgt)):
        return None, "drop_q02_mojibake"

    # Q02 + Q05 placeholder-safe text cleaning
    src_clean = clean_text_q02(rec.src, lang=cfg.lang)
    tgt_clean = clean_text_q02(rec.tgt, lang="any") if rec.tgt is not None else None

    if not src_clean or _PUNCT_ONLY_RE.match(src_clean):
        return None, "drop_q02_empty_or_punct"
    if tgt_clean is not None and (not tgt_clean or _PUNCT_ONLY_RE.match(tgt_clean)):
        return None, "drop_q02_empty_or_punct_target"

    # Q03: Archaic & OCR noise & min_year filter
    q03_drop = check_archaic_ocr_year_q03(src_clean, rec.year, cfg)
    if q03_drop is not None:
        return None, q03_drop

    # Q04: Domain-aware char & estimated token bounds
    n_chars = len(src_clean)
    if n_chars < cfg.min_chars:
        return None, "drop_q04_too_short"
    if n_chars > cfg.max_chars:
        return None, "drop_q04_too_long"

    est_tok = estimate_tokens(src_clean)
    if cfg.min_est_tokens is not None and est_tok < cfg.min_est_tokens:
        return None, "drop_q04_token_bounds"
    if cfg.max_est_tokens is not None and est_tok > cfg.max_est_tokens:
        return None, "drop_q04_token_bounds"

    # Q05: Script ratio check
    lang_ok, lang_reason = check_language_q05(
        src_clean, cfg.lang, cfg.domain, cfg.min_lang_ratio, cfg.max_cjk_for_en
    )
    if not lang_ok:
        return None, lang_reason or "drop_q05_lang_mismatch"

    # Q05: Eval decontamination (13-word EN / 20-CJK-char ZH)
    if is_decontaminated_hit(src_clean, en_eval_ngrams, zh_eval_ngrams):
        return None, "drop_q05_decontam"
    if tgt_clean is not None and is_decontaminated_hit(tgt_clean, en_eval_ngrams, zh_eval_ngrams):
        return None, "drop_q05_decontam"

    bucket = assign_bucket(n_chars, cfg.short_max, cfg.medium_max)
    b580_bucket = assign_b580_bucket(est_tok)
    return (
        CleanRecord(
            src=src_clean,
            tgt=tgt_clean,
            bucket=bucket,
            b580_bucket=b580_bucket,
            char_len=n_chars,
            est_tokens=est_tok,
        ),
        None,
    )


def _process_chunk_worker(chunk: List[RawRecord]) -> Tuple[List[CleanRecord], Dict[str, int]]:
    assert _WORKER_CFG is not None
    kept: List[CleanRecord] = []
    rejects: Counter[str] = Counter()
    for rec in chunk:
        clean_rec, drop_reason = _process_single_record(
            rec, _WORKER_CFG, _WORKER_EN_NGRAMS, _WORKER_ZH_NGRAMS
        )
        if clean_rec is None:
            rejects[drop_reason or "drop_unknown"] += 1
        else:
            kept.append(clean_rec)
    return kept, dict(rejects)


def _chunk_list(items: List[RawRecord], n_chunks: int) -> List[List[RawRecord]]:
    if not items:
        return []
    n_chunks = max(1, min(n_chunks, len(items)))
    chunk_size = (len(items) + n_chunks - 1) // n_chunks
    return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]


def clean_and_filter(
    records: Iterable[RawRecord],
    cfg: CleanConfig,
    en_eval_ngrams: Optional[Set[str]] = None,
    zh_eval_ngrams: Optional[Set[str]] = None,
) -> Tuple[List[CleanRecord], Dict[str, Any]]:
    en_ng = en_eval_ngrams or set()
    zh_ng = zh_eval_ngrams or set()

    raw_list = list(records)
    total_raw = len(raw_list)
    rejects: Counter[str] = Counter()

    # Use multi-process only when workers > 1 and input isn't tiny
    min_mp_rows = max(256, cfg.workers * 64)
    effective_workers = cfg.workers if (cfg.workers > 1 and total_raw >= min_mp_rows) else 1

    candidates: List[CleanRecord] = []
    if effective_workers > 1:
        chunks = _chunk_list(raw_list, effective_workers * 4)
        with ProcessPoolExecutor(
            max_workers=effective_workers,
            initializer=_init_worker,
            initargs=(cfg, en_ng, zh_ng),
        ) as ex:
            for chunk_kept, chunk_rejects in ex.map(_process_chunk_worker, chunks):
                candidates.extend(chunk_kept)
                rejects.update(chunk_rejects)
    else:
        for rec in raw_list:
            clean_rec, drop_reason = _process_single_record(rec, cfg, en_ng, zh_ng)
            if clean_rec is None:
                rejects[drop_reason or "drop_unknown"] += 1
            else:
                candidates.append(clean_rec)

    # Global exact + normalized deduplication (deterministic order)
    kept: List[CleanRecord] = []
    seen_exact: Set[str] = set()
    seen_norm: Set[str] = set()
    for r in candidates:
        exact_key = f"{r.src}\t{r.tgt}" if r.tgt is not None else r.src
        if cfg.dedup_exact and exact_key in seen_exact:
            rejects["drop_q02_dedup_exact"] += 1
            continue
        norm_key = normalized_dedup_key(r.src)
        if cfg.dedup_normalized and norm_key and norm_key in seen_norm:
            rejects["drop_q02_dedup_norm"] += 1
            continue
        seen_exact.add(exact_key)
        if norm_key:
            seen_norm.add(norm_key)
        kept.append(r)

    bucket_counts = Counter(r.bucket for r in kept)
    b580_counts = Counter(r.b580_bucket for r in kept)
    dropped = total_raw - len(kept)
    drop_rate = round(dropped / total_raw, 6) if total_raw > 0 else 0.0

    stats = {
        "total_raw": total_raw,
        "kept_after_clean": len(kept),
        "dropped_total": dropped,
        "drop_rate": drop_rate,
        "rejection_breakdown": dict(sorted(rejects.items())),
        "clean_buckets": {b: bucket_counts.get(b, 0) for b in ("short", "medium", "long")},
        "b580_bucket_dist": {b: b580_counts.get(b, 0) for b in B580_BUCKETS},
        "effective_workers": effective_workers,
    }
    return kept, stats


# ---------------------------------------------------------------------------
# 6. Length-Stratified Balanced Sampling
# ---------------------------------------------------------------------------

def stratified_sample(
    records: Sequence[CleanRecord],
    max_samples: int,
    seed: int = 42,
) -> Tuple[List[CleanRecord], Dict[str, int]]:
    """
    Balanced water-filling sampling across (short, medium, long) buckets.
    If max_samples <= 0 or >= len(records), returns all records (shuffled deterministically).
    """
    rng = random.Random(seed)
    buckets: Dict[str, List[CleanRecord]] = {"short": [], "medium": [], "long": []}
    for r in records:
        buckets[r.bucket].append(r)

    for b in buckets:
        rng.shuffle(buckets[b])

    if max_samples <= 0 or max_samples >= len(records):
        selected = buckets["short"] + buckets["medium"] + buckets["long"]
        rng.shuffle(selected)
        return selected, {b: len(buckets[b]) for b in ("short", "medium", "long")}

    remaining = max_samples
    taken: Dict[str, int] = {"short": 0, "medium": 0, "long": 0}
    active = [b for b in ("short", "medium", "long") if len(buckets[b]) > 0]

    while remaining > 0 and active:
        share = max(1, remaining // len(active))
        next_active: List[str] = []
        for b in active:
            if remaining <= 0:
                break
            avail = len(buckets[b]) - taken[b]
            give = min(avail, share, remaining)
            taken[b] += give
            remaining -= give
            if len(buckets[b]) - taken[b] > 0:
                next_active.append(b)
        active = next_active

    selected: List[CleanRecord] = []
    for b in ("short", "medium", "long"):
        selected.extend(buckets[b][: taken[b]])
    rng.shuffle(selected)
    return selected, taken


# ---------------------------------------------------------------------------
# 7. Input Loaders (TXT / TSV / JSONL / HuggingFace `datasets`) & TSV Export
# ---------------------------------------------------------------------------

def _detect_format(path: Path, explicit_fmt: str) -> str:
    if explicit_fmt != "auto":
        return explicit_fmt
    ext = path.suffix.lower()
    if ext in (".jsonl", ".json"):
        return "jsonl"
    if ext == ".tsv":
        return "tsv"
    return "txt"


def _parse_optional_year(val: Any) -> Optional[int]:
    if val is None or val == "":
        return None
    try:
        return int(str(val).strip()[:4])
    except ValueError:
        return None


def iter_file_records(
    paths: Sequence[Path],
    input_format: str = "auto",
    src_col: int = 0,
    tgt_col: Optional[int] = None,
    src_key: Optional[str] = None,
    tgt_key: Optional[str] = None,
    license_key: str = "license",
) -> Iterable[RawRecord]:
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")
        fmt = _detect_format(path, input_format)
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for raw_line in f:
                line = raw_line.rstrip("\r\n")
                if fmt == "jsonl":
                    if not line.strip():
                        yield RawRecord(src="", source_tag=path.name)
                        continue
                    obj = json.loads(line)
                    if src_key:
                        src = str(obj.get(src_key, ""))
                    else:
                        src = str(obj.get("src") or obj.get("source") or obj.get("text") or obj.get("en") or "")
                    tgt: Optional[str] = None
                    if tgt_key:
                        tgt = str(obj.get(tgt_key, ""))
                    elif "tgt" in obj or "target" in obj:
                        tgt = str(obj.get("tgt") or obj.get("target") or "")
                    lic = obj.get(license_key) if license_key else None
                    year = _parse_optional_year(obj.get("year") if "year" in obj else obj.get("pub_year"))
                    yield RawRecord(
                        src=src,
                        tgt=tgt,
                        source_tag=path.name,
                        license=str(lic) if lic is not None else None,
                        year=year,
                    )
                elif fmt == "tsv":
                    parts = line.split("\t")
                    src = parts[src_col] if src_col < len(parts) else ""
                    tgt = None
                    if tgt_col is not None:
                        tgt = parts[tgt_col] if tgt_col < len(parts) else ""
                    elif len(parts) >= 2 and src_col == 0:
                        tgt = parts[1]
                    yield RawRecord(src=src, tgt=tgt, source_tag=path.name)
                else:
                    yield RawRecord(src=line, tgt=None, source_tag=path.name)


def iter_hf_records(
    dataset_name: str,
    hf_config: Optional[str] = None,
    hf_split: str = "train",
    hf_streaming: bool = False,
    hf_limit: int = 0,
    src_key: Optional[str] = None,
    tgt_key: Optional[str] = None,
    license_key: str = "license",
) -> Iterable[RawRecord]:
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Loading HuggingFace datasets requires the `datasets` package. "
            "Install it via `pip install datasets`."
        ) from exc

    ds = load_dataset(dataset_name, hf_config, split=hf_split, streaming=hf_streaming)
    for idx, row in enumerate(ds):
        if hf_limit > 0 and idx >= hf_limit:
            break
        if isinstance(row, dict) and "translation" in row and isinstance(row["translation"], dict):
            tr = row["translation"]
            s_key = src_key or ("en" if "en" in tr else next(iter(tr.keys()), ""))
            src = str(tr.get(s_key, ""))
            tgt = str(tr.get(tgt_key, "")) if tgt_key else None
        else:
            if src_key:
                src = str(row.get(src_key, ""))
            else:
                src = str(row.get("src") or row.get("source") or row.get("text") or row.get("sentence") or "")
            tgt = str(row.get(tgt_key, "")) if tgt_key else None
        lic = row.get(license_key) if isinstance(row, dict) and license_key else None
        year = _parse_optional_year(row.get("year") if isinstance(row, dict) else None)
        yield RawRecord(
            src=src,
            tgt=tgt,
            source_tag=f"hf:{dataset_name}",
            license=str(lic) if lic is not None else None,
            year=year,
        )


def write_tsv(records: Sequence[CleanRecord], output_path: Path, force_single_col: bool = False) -> Tuple[int, int]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    has_tgt = (not force_single_col) and any(r.tgt is not None for r in records)
    cols = 2 if has_tgt else 1
    with output_path.open("w", encoding="utf-8") as f:
        for r in records:
            s = r.src.replace("\t", " ").replace("\n", " ")
            if has_tgt:
                t = (r.tgt or "").replace("\t", " ").replace("\n", " ")
                f.write(f"{s}\t{t}\n")
            else:
                f.write(f"{s}\n")
    return len(records), cols


# ---------------------------------------------------------------------------
# 8. CLI Entry Point
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    default_workers = max(1, os.cpu_count() or 1)
    p = argparse.ArgumentParser(
        description="Pan NMT Multi-Process Public-Domain-Strict Corpus Cleaning Pipeline (Q01-Q05 + Decontam)"
    )
    p.add_argument(
        "--input",
        type=Path,
        nargs="+",
        action="extend",
        default=None,
        help="Input file path(s) (TXT / TSV / JSONL; repeatable or space-separated)",
    )
    p.add_argument("--input_format", choices=["auto", "txt", "tsv", "jsonl"], default="auto")
    p.add_argument("--src_col", type=int, default=0, help="Source column index for TSV input (default: 0)")
    p.add_argument("--tgt_col", type=int, default=None, help="Optional target column index for bilingual TSV input")
    p.add_argument("--src_key", type=str, default=None, help="JSONL / HF dataset key for source text")
    p.add_argument("--tgt_key", type=str, default=None, help="Optional JSONL / HF dataset key for target text")

    # Optional HuggingFace datasets hook
    p.add_argument("--hf_dataset", type=str, default=None, help="Optional HuggingFace dataset name (requires `datasets`)")
    p.add_argument("--hf_config", type=str, default=None, help="Optional HuggingFace dataset config/subset name")
    p.add_argument("--hf_split", type=str, default="train", help="HuggingFace dataset split (default: train)")
    p.add_argument("--hf_streaming", action="store_true", help="Stream HuggingFace dataset without full download")
    p.add_argument("--hf_limit", type=int, default=0, help="Max raw rows to read from HF dataset (0 = unlimited)")

    # Cleaning & filtering options (backward compatible)
    p.add_argument("--lang", choices=["en", "zh", "any"], default="en", help="Target script filter for source text")
    p.add_argument("--min_chars", type=int, default=8, help="Minimum source character length after cleaning")
    p.add_argument("--max_chars", type=int, default=512, help="Maximum source character length after cleaning")
    p.add_argument("--min_lang_ratio", type=float, default=None, help="Override script ratio threshold (default: 0.70 en / 0.45 ui+entities / 0.40 zh)")
    p.add_argument("--no_norm_dedup", action="store_true", help="Disable case/punctuation-normalized deduplication")

    # Length-stratified sampling options
    p.add_argument("--short_max", type=int, default=48, help="Max chars for 'short' bucket (default: 48)")
    p.add_argument("--medium_max", type=int, default=128, help="Max chars for 'medium' bucket (default: 128)")
    p.add_argument("--max_samples", type=int, default=0, help="Max output samples after stratified sampling (0 = keep all)")
    p.add_argument("--seed", type=int, default=42, help="Random seed for stratified sampling")

    # Parallelism
    p.add_argument("--workers", type=int, default=default_workers, help=f"Worker processes for parallel cleaning (default: {default_workers})")

    # Q01 Hard License Gate
    p.add_argument("--strict_pd_only", action=argparse.BooleanOptionalAction, default=True, help="Enforce Public Domain / CC0 / zero-attribution only (default: True)")
    p.add_argument("--allow_open_attrib", action="store_true", help="Disable strict PD-only mode and allow open attribution licenses")
    p.add_argument("--license_key", type=str, default="license", help="Metadata key for license in JSONL/HF inputs (default: 'license')")
    p.add_argument("--default_license", type=str, default="", help="Fallback license when record metadata omits license")

    # Q03 Archaic & OCR filter
    p.add_argument("--filter_archaic", action=argparse.BooleanOptionalAction, default=True, help="Filter archaic English words & OCR garbage (default: True)")
    p.add_argument("--min_year", type=int, default=None, help="Optional minimum publication year metadata filter")

    # Q04 Domain-aware bounds
    p.add_argument("--domain", choices=list(VALID_DOMAINS), default="auto", help="Domain profile for length/token bounds & script ratio")

    # Q05 Eval decontamination
    p.add_argument(
        "--decontam_files",
        type=Path,
        nargs="+",
        action="extend",
        default=None,
        help="Held-out eval TSV/TXT/JSONL files for 13-word (EN) / 20-CJK-char (ZH) n-gram decontamination",
    )

    # Audit report
    p.add_argument("--report_json", type=Path, default=None, help="Optional output path for JSON audit report")

    # Output & dry-run
    p.add_argument("--output", type=Path, default=Path("src_clean.tsv"), help="Output TSV path for distill_pipeline.py")
    p.add_argument("--single_col", action="store_true", help="Force 1-column source-only TSV output even if input has 2 columns")
    p.add_argument("--dry_run", action="store_true", help="Run offline on built-in noisy + multi-length simulated corpus")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()

    if args.short_max >= args.medium_max:
        print(f"Error: --short_max ({args.short_max}) must be < --medium_max ({args.medium_max}).", file=sys.stderr)
        return 2

    if args.workers < 1:
        print(f"Error: --workers ({args.workers}) must be >= 1.", file=sys.stderr)
        return 2

    if args.dry_run:
        raw_iter: Iterable[RawRecord] = _DRY_RUN_CORPUS
        mode_label = "DRY-RUN (built-in simulated corpus)"
    elif args.input:
        raw_iter = iter_file_records(
            args.input,
            input_format=args.input_format,
            src_col=args.src_col,
            tgt_col=args.tgt_col,
            src_key=args.src_key,
            tgt_key=args.tgt_key,
            license_key=args.license_key,
        )
        mode_label = f"LOCAL FILES ({len(args.input)} file(s))"
    elif args.hf_dataset:
        try:
            raw_iter = iter_hf_records(
                dataset_name=args.hf_dataset,
                hf_config=args.hf_config,
                hf_split=args.hf_split,
                hf_streaming=args.hf_streaming,
                hf_limit=args.hf_limit,
                src_key=args.src_key,
                tgt_key=args.tgt_key,
                license_key=args.license_key,
            )
        except ImportError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        mode_label = f"HF DATASET ({args.hf_dataset}, split={args.hf_split})"
    else:
        print("Error: Provide --input <path...>, --hf_dataset <name>, or --dry_run.", file=sys.stderr)
        return 2

    eff_min_chars, eff_max_chars, min_est_tok, max_est_tok = resolve_domain_bounds(
        args.domain, args.min_chars, args.max_chars
    )
    strict_pd_only = bool(args.strict_pd_only) and not bool(args.allow_open_attrib)

    cfg = CleanConfig(
        lang=args.lang,
        domain=args.domain,
        min_chars=eff_min_chars,
        max_chars=eff_max_chars,
        min_lang_ratio=args.min_lang_ratio,
        dedup_exact=True,
        dedup_normalized=not args.no_norm_dedup,
        short_max=args.short_max,
        medium_max=args.medium_max,
        strict_pd_only=strict_pd_only,
        default_license=args.default_license,
        filter_archaic=bool(args.filter_archaic),
        min_year=args.min_year,
        min_est_tokens=min_est_tok,
        max_est_tokens=max_est_tok,
        workers=args.workers,
    )

    en_eval_ngrams, zh_eval_ngrams = load_decontam_ngrams(
        args.decontam_files, src_key=args.src_key, tgt_key=args.tgt_key
    )
    clean_records, stats = clean_and_filter(
        raw_iter, cfg, en_eval_ngrams=en_eval_ngrams, zh_eval_ngrams=zh_eval_ngrams
    )
    sampled, sampled_buckets = stratified_sample(clean_records, max_samples=args.max_samples, seed=args.seed)
    written, cols = write_tsv(sampled, args.output, force_single_col=args.single_col)
    elapsed = time.perf_counter() - t0
    rows_per_sec = round(stats["total_raw"] / elapsed, 2) if elapsed > 0 else 0.0

    report = {
        "raw_count": stats["total_raw"],
        "kept_count": stats["kept_after_clean"],
        "written_count": written,
        "dropped_total": stats["dropped_total"],
        "drop_rate": stats["drop_rate"],
        "drop_reasons": stats["rejection_breakdown"],
        "b580_bucket_dist": stats["b580_bucket_dist"],
        "clean_buckets": stats["clean_buckets"],
        "sampled_buckets": sampled_buckets,
        "domain": cfg.domain,
        "strict_pd_only": cfg.strict_pd_only,
        "filter_archaic": cfg.filter_archaic,
        "workers_requested": cfg.workers,
        "workers": stats["effective_workers"],
        "elapsed_sec": round(elapsed, 6),
        "rows_per_sec": rows_per_sec,
    }
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lengths = [r.char_len for r in sampled]
    if lengths:
        len_summary = (
            f"min={min(lengths)}, median={statistics.median(lengths):.1f}, "
            f"mean={statistics.mean(lengths):.1f}, max={max(lengths)}"
        )
    else:
        len_summary = "empty"

    print(f"=== Pan Corpus Preparation [{mode_label}] ===")
    print(
        f"Filter Config   : lang={cfg.lang}, domain={cfg.domain}, strict_pd_only={cfg.strict_pd_only}, "
        f"filter_archaic={cfg.filter_archaic}, chars=[{cfg.min_chars}, {cfg.max_chars}], "
        f"est_tok=[{cfg.min_est_tokens}, {cfg.max_est_tokens}], norm_dedup={cfg.dedup_normalized}"
    )
    print(
        f"Cleaning Result : {stats['kept_after_clean']}/{stats['total_raw']} kept "
        f"({stats['dropped_total']} dropped, drop_rate={stats['drop_rate']:.2%})"
    )
    print(f"Reject Breakdown: {json.dumps(stats['rejection_breakdown'], ensure_ascii=False)}")
    print(f"B580 Buckets    : {json.dumps(stats['b580_bucket_dist'], ensure_ascii=False)}")
    print(f"Clean Buckets   : {json.dumps(stats['clean_buckets'], ensure_ascii=False)}")
    print(
        f"Sampled Buckets : {json.dumps(sampled_buckets, ensure_ascii=False)} "
        f"(max_samples={args.max_samples or 'all'}, seed={args.seed})"
    )
    print(f"Char Length Dist: {len_summary}")
    print(
        f"Throughput      : workers={stats['effective_workers']} (requested={cfg.workers}) | "
        f"rows/s={rows_per_sec:.2f} | elapsed={elapsed:.4f}s"
    )
    if args.report_json is not None:
        print(f"Audit Report    : {args.report_json}")
    print(f"Output TSV      : {args.output} ({written} rows, {cols} col(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
