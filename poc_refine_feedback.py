#!/usr/bin/env python3
"""
CPU PoC #2: 2-Step CTC-Refine Step-2 Feedback Mechanism Comparison (`poc_refine_feedback.py`)

Evaluates Step-2 feedback mechanisms for `DeepThinNMT` (`ctc_refine` decoder):
  - Variant A (Current Baseline — Hard argmax Embed, detached):
      draft_ids = logits1.detach().argmax(-1)
      draft_emb = embed(draft_ids)
      h2 = refine_layers(refine_fuse(cat([h1, draft_emb])))
      logits2 = lm_head(refine_norm(h2))
  - Variant B-grad (Top-k Soft Probability Embed, k=4, grad-through logits1):
      vals, idx = topk(logits1, k=4)
      probs = softmax(vals, dim=-1)
      soft_emb = sum(probs * embed(idx))
      h2 = refine_layers(refine_fuse(cat([h1, soft_emb])))
      logits2 = lm_head(refine_norm(h2))
  - Variant B-det (Top-k Soft Probability Embed, k=4, logits1 detached):
      Same as B-grad, with `logits1.detach()` before top-k.
  - Variant C (Confidence-Gated Soft Refine, k=4):
      conf = softmax(logits1.detach(), dim=-1).amax(dim=-1, keepdim=True)
      h2_refined = refine_norm(refine_layers(refine_fuse(cat([h1, soft_emb]))))
      h2_final = conf * h1 + (1.0 - conf) * h2_refined
      logits2 = lm_head(h2_final)

Parts:
  1. Reproducible non-trivial synthetic bilingual sequence transduction benchmark (V=256,
     src_len 8..18, tgt_len 8..20, 4,000 train / 400 val) exposing CTC failure modes:
     SVO -> SOV / topicalized OSV reordering, local ADJ-NOUN swaps, 1-to-2 expansions,
     2-to-1 contractions, context-resolved lexical ambiguity, and length mismatch.
  2. Identical-budget CPU training & held-out validation comparison (4L Enc + 1L CTC + 1L Refine,
     d_model=128, n_heads=4, d_ff=256, ctc_upsample=2).
  3. Full-size production CPU INT8 batch=1 latency check (10L Enc + 1L CTC + 1L Refine,
     d_model=256, n_heads=8, d_ff=512, V=32,768, src_len=21, Shortlist k=256, 2 threads,
     10 warmup + 40 interleaved runs).
"""

from __future__ import annotations

import copy
import math
import random
import sys
import time
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Import existing repo model components without modifying any repo files
REPO_DIR = Path(__file__).resolve().parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from model import DeepThinNMT, NMTConfig, count_unique_parameters


# ---------------------------------------------------------------------------
# 1. Reproducible Non-Trivial Synthetic Bilingual Benchmark (V=256)
# ---------------------------------------------------------------------------

def _zipf_weights(n: int, alpha: float = 1.15) -> List[float]:
    w = [1.0 / ((i + 1) ** alpha) for i in range(n)]
    s = sum(w)
    return [x / s for x in w]


def build_synthetic_translation_dataset(
    n_train: int = 4000,
    n_val: int = 400,
    seed: int = 42,
) -> Tuple[List[Tuple[List[int], List[int]]], List[Tuple[List[int], List[int]]], Dict[str, float]]:
    """
    Structured Zipfian synthetic bilingual benchmark (V=256, pad/blank=0, bos=1, eos=2, unk=3)
    exposing non-autoregressive CTC failure modes:
      - Global reordering: SVO -> SOV (standard) or OSV (topicalized when TOPIC_MARKER=4)
      - Local reordering: [ADJ, NOUN] -> [NOUN_t, ADJ_t]
      - 1-to-2 expansions: selected source verbs/modifiers expand into 2 target tokens
      - 2-to-1 contractions: [NEG, VERB] contracts into 1 negated target verb
      - Context-resolved lexical ambiguity: 12 polysemous nouns whose translation depends
        on the sentence-initial domain cue (DOMAIN_A vs DOMAIN_B)
      - Length mismatch: target-only case particles (NOM/ACC/TOP/POSTP) and dropped source
        auxiliaries yield src_len in [8, 18], tgt_len in [8, 20] (always <= 2 * src_len - 1).
    """
    rng = random.Random(seed)

    # Control / context markers (4..15)
    TOPIC_MARKER = 4        # triggers OSV topicalization instead of SOV
    DOMAIN_A = 5            # context cue A (disambiguates polysemous words -> sense 0)
    DOMAIN_B = 6            # context cue B (disambiguates polysemous words -> sense 1)
    AUX_DROP = 7            # source-only auxiliary dropped in target (length shrink)
    NEG_TOK = 8             # contracts with following verb: [NEG, V] -> single negated target verb
    PREP_TOK = 9            # prepositional phrase marker -> postposition in target
    CONJ_TOK = 10           # clause connector

    # Target-only case / discourse particles (11..15)
    TGT_NOM = 11            # subject marker in SOV/OSV
    TGT_ACC = 12            # object marker in SOV/OSV
    TGT_TOP = 13            # topicalization particle
    TGT_POSTP = 14          # postposition corresponding to PREP_TOK
    TGT_CONJ = 15

    # Source lexicon partitions (16..135) — 120 source lexical items, Zipfian-weighted
    SUBJ_NOUNS = list(range(16, 40))       # 24 nouns (first 6 are polysemous)
    OBJ_NOUNS = list(range(40, 64))        # 24 nouns (first 6 are polysemous)
    ADJS = list(range(64, 88))             # 24 adjectives
    VERBS = list(range(88, 112))           # 24 verbs (first 8 expand 1-to-2; all contract with NEG)
    MOD_NOUNS = list(range(112, 136))      # 24 modifier nouns (first 8 expand 1-to-2)

    W24 = _zipf_weights(24, alpha=1.25)

    def map_noun_sense0(tok: int) -> int:
        return 136 + (tok - 16) % 48       # 136..183

    def map_noun_sense1(tok: int) -> int:
        return 184 + (tok - 16) % 24       # 184..207

    def map_adj(tok: int) -> int:
        return 208 + (tok - 64)            # 208..231

    def map_verb(tok: int) -> int:
        return 232 + (tok - 88)            # 232..255

    def map_neg_verb(tok: int) -> int:
        return 184 + ((tok - 88 + 11) % 24)

    def map_mod_noun(tok: int) -> int:
        return 136 + ((tok - 112 + 19) % 48)

    POLYSEMOUS_SUBJ = set(SUBJ_NOUNS[:6])
    POLYSEMOUS_OBJ = set(OBJ_NOUNS[:6])
    EXPAND_VERBS = set(VERBS[:8])
    EXPAND_MODS = set(MOD_NOUNS[:8])

    def gen_np(noun_pool: List[int], poly_set: set, domain_sense: int) -> Tuple[List[int], List[int]]:
        n_adjs = rng.choices([0, 1, 2], weights=[0.30, 0.55, 0.15])[0]
        adjs = rng.choices(ADJS, weights=W24, k=n_adjs)
        noun = rng.choices(noun_pool, weights=W24, k=1)[0]
        src_np = adjs + [noun]

        t_noun = map_noun_sense1(noun) if (noun in poly_set and domain_sense == 1) else map_noun_sense0(noun)
        tgt_np = [t_noun] + [map_adj(a) for a in reversed(adjs)]
        return src_np, tgt_np

    def gen_vp() -> Tuple[List[int], List[int]]:
        src_vp: List[int] = []
        tgt_vp: List[int] = []
        if rng.random() < 0.30:
            src_vp.append(AUX_DROP)
        is_neg = rng.random() < 0.30
        v = rng.choices(VERBS, weights=W24, k=1)[0]
        if is_neg:
            src_vp.extend([NEG_TOK, v])
            tgt_vp.append(map_neg_verb(v))
        else:
            src_vp.append(v)
            if v in EXPAND_VERBS:
                tgt_vp.extend([map_verb(v), 208 + (v % 8)])
            else:
                tgt_vp.append(map_verb(v))
        return src_vp, tgt_vp

    def gen_pp() -> Tuple[List[int], List[int]]:
        has_adj = rng.random() < 0.45
        src_pp = [PREP_TOK]
        tgt_pp: List[int] = []
        adj_t = None
        if has_adj:
            a = rng.choices(ADJS, weights=W24, k=1)[0]
            src_pp.append(a)
            adj_t = map_adj(a)
        m = rng.choices(MOD_NOUNS, weights=W24, k=1)[0]
        src_pp.append(m)
        if m in EXPAND_MODS:
            tgt_pp.extend([map_mod_noun(m), 216 + (m % 8)])
        else:
            tgt_pp.append(map_mod_noun(m))
        if adj_t is not None:
            tgt_pp.append(adj_t)
        tgt_pp.append(TGT_POSTP)
        return src_pp, tgt_pp

    seen_src = set()
    all_pairs: List[Tuple[List[int], List[int]]] = []
    total_needed = n_train + n_val

    while len(all_pairs) < total_needed:
        domain_sense = rng.randint(0, 1)
        domain_tok = DOMAIN_A if domain_sense == 0 else DOMAIN_B
        is_topicalized = rng.random() < 0.35
        has_pp = rng.random() < 0.65
        has_tail_clause = rng.random() < 0.30

        s_subj, t_subj = gen_np(SUBJ_NOUNS, POLYSEMOUS_SUBJ, domain_sense)
        s_vp, t_vp = gen_vp()
        s_obj, t_obj = gen_np(OBJ_NOUNS, POLYSEMOUS_OBJ, domain_sense)

        src: List[int] = [domain_tok]
        if is_topicalized:
            src.append(TOPIC_MARKER)
        src.extend(s_subj)
        src.extend(s_vp)
        src.extend(s_obj)

        t_pp: List[int] = []
        if has_pp:
            s_pp, t_pp = gen_pp()
            src.extend(s_pp)

        t_tail: List[int] = []
        if has_tail_clause:
            s_tail_vp, t_tail_vp = gen_vp()
            src.append(CONJ_TOK)
            src.extend(s_tail_vp)
            t_tail = [TGT_CONJ] + t_tail_vp

        tgt: List[int] = [domain_tok]
        if is_topicalized:
            tgt.extend(t_obj + [TGT_TOP] + t_subj + [TGT_NOM] + t_pp + t_vp + t_tail)
        else:
            tgt.extend(t_subj + [TGT_NOM] + t_pp + t_obj + [TGT_ACC] + t_vp + t_tail)

        if not (8 <= len(src) <= 18 and 8 <= len(tgt) <= 20 and len(tgt) <= 2 * len(src) - 1):
            continue

        key = tuple(src)
        if key in seen_src:
            continue
        seen_src.add(key)
        all_pairs.append((src, tgt))

    train_pairs = all_pairs[:n_train]
    val_pairs = all_pairs[n_train:]

    src_lens = [len(s) for s, _ in all_pairs]
    tgt_lens = [len(t) for _, t in all_pairs]
    len_diffs = [abs(len(t) - len(s)) for s, t in all_pairs]
    stats = {
        "src_len_min": min(src_lens),
        "src_len_max": max(src_lens),
        "src_len_avg": float(np.mean(src_lens)),
        "tgt_len_min": min(tgt_lens),
        "tgt_len_max": max(tgt_lens),
        "tgt_len_avg": float(np.mean(tgt_lens)),
        "avg_abs_len_diff": float(np.mean(len_diffs)),
    }
    return train_pairs, val_pairs, stats


# ---------------------------------------------------------------------------
# 2. Step-2 Feedback Variants Subclassing DeepThinNMT (Zero Repo Edits)
# ---------------------------------------------------------------------------

class CTCRefineVariantNMT(DeepThinNMT):
    """
    Subclass of `DeepThinNMT` (`decoder_type='ctc_refine'`) implementing:
      - variant='A'      : Hard argmax embed (detached) — current model.py baseline
      - variant='B_grad' : Top-k (k=4) soft probability embed, gradients flow through logits1
      - variant='B_det'  : Top-k (k=4) soft probability embed, logits1 detached
      - variant='C'      : Top-k (k=4) soft embed (grad-through) + Step-1 confidence residual gate
                           `h2_final = conf * h1 + (1 - conf) * h2_refined`
    """

    def __init__(self, cfg: NMTConfig, variant: str = "A", topk: int = 4):
        assert cfg.decoder_type == "ctc_refine"
        super().__init__(cfg)
        self.variant = variant
        self.topk = topk

    def _step2_feedback_emb(self, logits1: torch.Tensor) -> torch.Tensor:
        if self.variant == "A":
            draft_ids = logits1.detach().argmax(dim=-1)
            return self.embed(draft_ids)

        src_logits = logits1.detach() if self.variant == "B_det" else logits1
        k = min(self.topk, src_logits.size(-1))
        vals, idx = torch.topk(src_logits, k=k, dim=-1)          # [B, T_up, k]
        probs = F.softmax(vals, dim=-1)                          # [B, T_up, k]
        topk_emb = self.embed(idx)                               # [B, T_up, k, D]
        return (probs.unsqueeze(-1) * topk_emb).sum(dim=-2)      # [B, T_up, D]

    def forward_ctc_refine(
        self,
        src_ids: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        enc_out = self.encode(src_ids, src_mask=src_mask)
        h1, logits1, up_mask = self._ctc_step1(enc_out, src_mask=src_mask)

        fb_emb = self._step2_feedback_emb(logits1)
        h2 = self.refine_fuse(torch.cat([h1, fb_emb], dim=-1))

        rope = self._get_rope(h2.size(1), h2.device)
        for layer in self.refine_layers:
            h2 = layer(h2, src_mask=up_mask, rope=rope)
        h2_refined = self.refine_norm(h2)

        if self.variant == "C":
            conf = F.softmax(logits1.detach(), dim=-1).amax(dim=-1, keepdim=True)
            h2_final = conf * h1 + (1.0 - conf) * h2_refined
        else:
            h2_final = h2_refined

        logits2 = self.lm_head(h2_final)
        return logits1, logits2

    @torch.inference_mode()
    def translate_ctc_refine_greedy(
        self,
        src_ids: torch.Tensor,
        shortlist_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[List[int], float, float, float]:
        """
        Batch=1 greedy inference with shortlist support.
        Returns `(collapsed_tokens, t_enc_s, t_dec_s, t_fb_s)` where `t_fb_s` isolates
        the Step-2 feedback mechanism + optional confidence gate overhead.
        """
        t0 = time.perf_counter()
        enc_out = self.encode(src_ids, src_mask=None)
        t_enc = time.perf_counter() - t0

        t1 = time.perf_counter()
        sl_ids, sl_w = self._prepare_shortlist(shortlist_ids, ensure_blank=True)
        h1, _ = self._ctc_step1_hidden(enc_out, src_mask=None)

        if sl_w is not None and sl_ids is not None:
            logits1 = F.linear(h1, sl_w)
            t_fb0 = time.perf_counter()
            if self.variant == "A":
                rel_ids = logits1.argmax(dim=-1)
                fb_emb = F.embedding(rel_ids, sl_w)
            else:
                k = min(self.topk, logits1.size(-1))
                vals, rel_idx = torch.topk(logits1, k=k, dim=-1)
                probs = F.softmax(vals, dim=-1)
                topk_emb = F.embedding(rel_idx, sl_w)
                fb_emb = (probs.unsqueeze(-1) * topk_emb).sum(dim=-2)
            t_fb = time.perf_counter() - t_fb0
        else:
            logits1 = self.lm_head(h1)
            t_fb0 = time.perf_counter()
            if self.variant == "A":
                draft_ids = logits1.argmax(dim=-1)
                fb_emb = self.embed(draft_ids)
            else:
                k = min(self.topk, logits1.size(-1))
                vals, idx = torch.topk(logits1, k=k, dim=-1)
                probs = F.softmax(vals, dim=-1)
                topk_emb = self.embed(idx)
                fb_emb = (probs.unsqueeze(-1) * topk_emb).sum(dim=-2)
            t_fb = time.perf_counter() - t_fb0

        h2 = self.refine_fuse(torch.cat([h1, fb_emb], dim=-1))
        rope = self._get_rope(h2.size(1), h2.device)
        for layer in self.refine_layers:
            h2 = layer(h2, src_mask=None, rope=rope)
        h2_refined = self.refine_norm(h2)

        if self.variant == "C":
            t_g0 = time.perf_counter()
            conf = F.softmax(logits1, dim=-1).amax(dim=-1, keepdim=True)
            h2_final = conf * h1 + (1.0 - conf) * h2_refined
            t_fb += time.perf_counter() - t_g0
        else:
            h2_final = h2_refined

        if sl_w is not None and sl_ids is not None:
            logits2 = F.linear(h2_final, sl_w)
            raw_ids = sl_ids[logits2.argmax(dim=-1)[0]].tolist()
        else:
            logits2 = self.lm_head(h2_final)
            raw_ids = logits2.argmax(dim=-1)[0].tolist()

        collapsed = self.ctc_collapse(raw_ids, blank_id=self.cfg.pad_id)
        t_dec = time.perf_counter() - t1
        return collapsed, t_enc, t_dec, t_fb


# ---------------------------------------------------------------------------
# 3. Metrics & Batch Collation
# ---------------------------------------------------------------------------

def collate_pairs(batch: Sequence[Tuple[List[int], List[int]]], pad_id: int = 0):
    b = len(batch)
    max_s = max(len(s) for s, _ in batch)
    max_t = max(len(t) for _, t in batch)
    src = torch.full((b, max_s), pad_id, dtype=torch.long)
    tgt = torch.full((b, max_t), pad_id, dtype=torch.long)
    src_mask = torch.zeros((b, max_s), dtype=torch.bool)
    src_lens = torch.zeros(b, dtype=torch.long)
    tgt_lens = torch.zeros(b, dtype=torch.long)
    for i, (s, t) in enumerate(batch):
        src[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        tgt[i, : len(t)] = torch.tensor(t, dtype=torch.long)
        src_mask[i, : len(s)] = True
        src_lens[i] = len(s)
        tgt_lens[i] = len(t)
    return src, src_mask, tgt, src_lens, tgt_lens


def levenshtein_distance(a: Sequence[int], b: Sequence[int]) -> int:
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        ai = a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[m]


def count_adjacent_repeats(seq: Sequence[int]) -> int:
    return sum(1 for i in range(1, len(seq)) if seq[i] == seq[i - 1])


@dataclass
class EvalMetrics:
    loss1: float
    loss2: float
    loss_delta: float
    f1_s1: float
    f1_s2: float
    em_s1: float
    em_s2: float
    edit_acc_s1: float
    edit_acc_s2: float
    adj_rep_err_s1: float
    adj_rep_err_s2: float
    len_mae_s1: float
    len_mae_s2: float
    train_time_s: float


@torch.inference_mode()
def evaluate_model(
    model: CTCRefineVariantNMT,
    val_pairs: Sequence[Tuple[List[int], List[int]]],
    ctc_loss_fn: nn.CTCLoss,
    batch_size: int = 64,
) -> EvalMetrics:
    model.eval()
    total_loss1 = 0.0
    total_loss2 = 0.0
    n_samples = 0

    def _init_acc():
        return {
            "tp": 0,
            "pred_tot": 0,
            "gold_tot": 0,
            "em": 0,
            "edit_dist": 0,
            "excess_adj_rep": 0,
            "len_abs_err": 0,
        }

    s1_acc = _init_acc()
    s2_acc = _init_acc()

    for start in range(0, len(val_pairs), batch_size):
        batch = val_pairs[start : start + batch_size]
        src, src_mask, tgt, src_lens, tgt_lens = collate_pairs(batch, pad_id=model.cfg.pad_id)
        logits1, logits2 = model.forward_ctc_refine(src, src_mask=src_mask)

        in_lens = src_lens * model.cfg.ctc_upsample
        lp1 = F.log_softmax(logits1.float(), dim=-1)
        lp2 = F.log_softmax(logits2.float(), dim=-1)
        l1 = ctc_loss_fn(lp1.transpose(0, 1), tgt, in_lens, tgt_lens).item()
        l2 = ctc_loss_fn(lp2.transpose(0, 1), tgt, in_lens, tgt_lens).item()

        bs = len(batch)
        total_loss1 += l1 * bs
        total_loss2 += l2 * bs
        n_samples += bs

        raw1 = logits1.argmax(dim=-1)
        raw2 = logits2.argmax(dim=-1)

        for i, (_, gold) in enumerate(batch):
            valid_up = int(in_lens[i].item())
            p1 = DeepThinNMT.ctc_collapse(raw1[i, :valid_up].tolist(), blank_id=model.cfg.pad_id)
            p2 = DeepThinNMT.ctc_collapse(raw2[i, :valid_up].tolist(), blank_id=model.cfg.pad_id)
            gold_c = Counter(gold)
            gold_adj = count_adjacent_repeats(gold)

            for pred, acc in ((p1, s1_acc), (p2, s2_acc)):
                pred_c = Counter(pred)
                tp = sum((pred_c & gold_c).values())
                acc["tp"] += tp
                acc["pred_tot"] += len(pred)
                acc["gold_tot"] += len(gold)
                if pred == gold:
                    acc["em"] += 1
                acc["edit_dist"] += levenshtein_distance(pred, gold)
                pred_adj = count_adjacent_repeats(pred)
                acc["excess_adj_rep"] += max(0, pred_adj - gold_adj)
                acc["len_abs_err"] += abs(len(pred) - len(gold))

    def _finalize(acc: Dict[str, int]):
        prec = acc["tp"] / max(1, acc["pred_tot"])
        rec = acc["tp"] / max(1, acc["gold_tot"])
        f1 = (2.0 * prec * rec / max(1e-12, prec + rec)) * 100.0
        em = (acc["em"] / max(1, n_samples)) * 100.0
        edit_acc = (1.0 - acc["edit_dist"] / max(1, acc["gold_tot"])) * 100.0
        adj_rep_err = (acc["excess_adj_rep"] / max(1, acc["gold_tot"])) * 100.0
        len_mae = acc["len_abs_err"] / max(1, n_samples)
        return f1, em, edit_acc, adj_rep_err, len_mae

    f1_1, em_1, ed_1, rep_1, mae_1 = _finalize(s1_acc)
    f1_2, em_2, ed_2, rep_2, mae_2 = _finalize(s2_acc)
    avg_l1 = total_loss1 / max(1, n_samples)
    avg_l2 = total_loss2 / max(1, n_samples)
    return EvalMetrics(
        loss1=avg_l1,
        loss2=avg_l2,
        loss_delta=avg_l2 - avg_l1,
        f1_s1=f1_1,
        f1_s2=f1_2,
        em_s1=em_1,
        em_s2=em_2,
        edit_acc_s1=ed_1,
        edit_acc_s2=ed_2,
        adj_rep_err_s1=rep_1,
        adj_rep_err_s2=rep_2,
        len_mae_s1=mae_1,
        len_mae_s2=mae_2,
        train_time_s=0.0,
    )


# ---------------------------------------------------------------------------
# 4. Identical-Budget Training Loop
# ---------------------------------------------------------------------------

def train_variant(
    variant: str,
    cfg: NMTConfig,
    base_state_dict: Dict[str, torch.Tensor],
    train_batches: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    val_pairs: Sequence[Tuple[List[int], List[int]]],
    steps: int = 350,
    lr: float = 4e-3,
    warmup_steps: int = 30,
    seed: int = 42,
) -> EvalMetrics:
    torch.manual_seed(seed)
    model = CTCRefineVariantNMT(cfg, variant=variant, topk=4)
    model.load_state_dict(copy.deepcopy(base_state_dict), strict=True)
    assert model.lm_head.weight is model.embed.weight

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=0.01)
    ctc_loss_fn = nn.CTCLoss(blank=cfg.pad_id, reduction="mean", zero_infinity=True)

    t0 = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        if step <= warmup_steps:
            cur_lr = lr * (step / max(1, warmup_steps))
        else:
            prog = (step - warmup_steps) / max(1, steps - warmup_steps)
            cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        src, src_mask, tgt, src_lens, tgt_lens = train_batches[(step - 1) % len(train_batches)]
        logits1, logits2 = model.forward_ctc_refine(src, src_mask=src_mask)

        in_lens = src_lens * cfg.ctc_upsample
        l1 = ctc_loss_fn(F.log_softmax(logits1.float(), dim=-1).transpose(0, 1), tgt, in_lens, tgt_lens)
        l2 = ctc_loss_fn(F.log_softmax(logits2.float(), dim=-1).transpose(0, 1), tgt, in_lens, tgt_lens)
        loss = l1 + l2

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    train_time = time.perf_counter() - t0
    metrics = evaluate_model(model, val_pairs, ctc_loss_fn)
    metrics.train_time_s = train_time
    return metrics


# ---------------------------------------------------------------------------
# 5. Full-Size Production CPU INT8 Batch=1 Latency Check (Interleaved)
# ---------------------------------------------------------------------------

@dataclass
class LatencyResult:
    variant: str
    unique_params: int
    enc_p50_ms: float
    dec_p50_ms: float
    fb_p50_ms: float
    total_p50_ms: float
    total_mean_ms: float
    total_p95_ms: float
    tok_per_sec_p50: float


def benchmark_production_int8_interleaved(
    variants: Sequence[str],
    src_len: int = 21,
    shortlist_k: int = 256,
    warmup: int = 10,
    iters: int = 40,
    num_threads: int = 2,
    seed: int = 42,
) -> Dict[str, LatencyResult]:
    """
    Interleaved round-robin CPU INT8 batch=1 benchmark across variants so any host
    CPU jitter affects all variants equally.
    """
    torch.manual_seed(seed)
    torch.set_num_threads(num_threads)

    cfg = NMTConfig(
        vocab_size=32768,
        d_model=256,
        n_heads=8,
        d_ff=512,
        enc_layers=10,
        dec_layers=1,
        ctc_refine_layers=1,
        ctc_upsample=2,
        decoder_type="ctc_refine",
        dropout=0.0,
    )
    base_fp32 = CTCRefineVariantNMT(cfg, variant="A", topk=4).eval()
    n_params = count_unique_parameters(base_fp32)
    base_sd = copy.deepcopy(base_fp32.state_dict())

    q_models: Dict[str, nn.Module] = {}
    for v in variants:
        m = CTCRefineVariantNMT(cfg, variant=v, topk=4).eval()
        m.load_state_dict(copy.deepcopy(base_sd), strict=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            q_models[v] = torch.ao.quantization.quantize_dynamic(m, {nn.Linear}, dtype=torch.qint8)

    src_ids = torch.randint(4, 1024, (1, src_len), dtype=torch.long)
    non_blank = torch.arange(3, 3 + shortlist_k - 1, dtype=torch.long)
    sl_ids = torch.cat([torch.tensor([0], dtype=torch.long), non_blank], dim=0)

    # Warmup (interleaved)
    for _ in range(warmup):
        for v in variants:
            q_models[v].translate_ctc_refine_greedy(src_ids, shortlist_ids=sl_ids)

    enc_times: Dict[str, List[float]] = {v: [] for v in variants}
    dec_times: Dict[str, List[float]] = {v: [] for v in variants}
    fb_times: Dict[str, List[float]] = {v: [] for v in variants}
    tot_times: Dict[str, List[float]] = {v: [] for v in variants}

    # Timed runs (interleaved round-robin)
    for _ in range(iters):
        for v in variants:
            _, te, td, tfb = q_models[v].translate_ctc_refine_greedy(src_ids, shortlist_ids=sl_ids)
            enc_times[v].append(te * 1000.0)
            dec_times[v].append(td * 1000.0)
            fb_times[v].append(tfb * 1000.0)
            tot_times[v].append((te + td) * 1000.0)

    out: Dict[str, LatencyResult] = {}
    for v in variants:
        p50_tot = float(np.percentile(tot_times[v], 50))
        out[v] = LatencyResult(
            variant=v,
            unique_params=n_params,
            enc_p50_ms=float(np.percentile(enc_times[v], 50)),
            dec_p50_ms=float(np.percentile(dec_times[v], 50)),
            fb_p50_ms=float(np.percentile(fb_times[v], 50)),
            total_p50_ms=p50_tot,
            total_mean_ms=float(np.mean(tot_times[v])),
            total_p95_ms=float(np.percentile(tot_times[v], 95)),
            tok_per_sec_p50=(src_len / (p50_tot / 1000.0)) if p50_tot > 0 else 0.0,
        )
    return out


# ---------------------------------------------------------------------------
# 6. Main Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    torch.set_num_threads(2)
    SEED = 42
    STEPS = 350
    BATCH_SIZE = 48
    LR = 4e-3

    print("=" * 94)
    print("CPU PoC #2: 2-Step CTC-Refine Step-2 Feedback Mechanism Comparison")
    print("=" * 94)

    # 1. Build benchmark dataset
    train_pairs, val_pairs, ds_stats = build_synthetic_translation_dataset(
        n_train=4000, n_val=400, seed=SEED
    )
    print(
        f"[Dataset] Train={len(train_pairs)}, Val={len(val_pairs)}, V=256 (Zipfian) | "
        f"src_len={ds_stats['src_len_min']}..{ds_stats['src_len_max']} (avg {ds_stats['src_len_avg']:.2f}), "
        f"tgt_len={ds_stats['tgt_len_min']}..{ds_stats['tgt_len_max']} (avg {ds_stats['tgt_len_avg']:.2f}), "
        f"avg |len_tgt - len_src|={ds_stats['avg_abs_len_diff']:.2f}"
    )

    # Pre-collate fixed-order training batches
    rng = random.Random(SEED)
    indices = list(range(len(train_pairs)))
    train_batches = []
    while len(train_batches) < STEPS:
        rng.shuffle(indices)
        for i in range(0, len(indices) - BATCH_SIZE + 1, BATCH_SIZE):
            batch_pairs = [train_pairs[idx] for idx in indices[i : i + BATCH_SIZE]]
            train_batches.append(collate_pairs(batch_pairs, pad_id=0))
            if len(train_batches) >= STEPS:
                break

    # 2. Shared initial model state
    cfg_small = NMTConfig(
        vocab_size=256,
        d_model=128,
        n_heads=4,
        d_ff=256,
        enc_layers=4,
        dec_layers=1,
        ctc_refine_layers=1,
        ctc_upsample=2,
        decoder_type="ctc_refine",
        dropout=0.0,
    )
    torch.manual_seed(SEED)
    base_model = CTCRefineVariantNMT(cfg_small, variant="A", topk=4)
    base_state = copy.deepcopy(base_model.state_dict())
    print(
        f"[Backbone] 4L Enc + 1L CTC + 1L Refine | d_model=128, n_heads=4, d_ff=256, "
        f"ctc_upsample=2 | params={count_unique_parameters(base_model):,} | "
        f"steps={STEPS}, bs={BATCH_SIZE}, lr={LR}"
    )

    variants = [
        ("A", "Variant A (Baseline: Hard argmax, detached)"),
        ("B_grad", "Variant B-grad (Top-4 Soft Embed, grad-through)"),
        ("B_det", "Variant B-det (Top-4 Soft Embed, detached)"),
        ("C", "Variant C (Top-4 Soft + Conf-Gated Residual)"),
    ]

    results: Dict[str, EvalMetrics] = {}
    t_all = time.perf_counter()
    for code, label in variants:
        m = train_variant(
            variant=code,
            cfg=cfg_small,
            base_state_dict=base_state,
            train_batches=train_batches,
            val_pairs=val_pairs,
            steps=STEPS,
            lr=LR,
            warmup_steps=30,
            seed=SEED,
        )
        results[code] = m
        print(
            f"  Done {label:<47} | {m.train_time_s:5.1f}s | "
            f"L1={m.loss1:.4f} -> L2={m.loss2:.4f} (d={m.loss_delta:+.4f}) | "
            f"EM={m.em_s2:5.2f}% | EditAcc={m.edit_acc_s2:5.2f}% | F1={m.f1_s2:5.2f}%"
        )
    print(f"[Training Total Time] {time.perf_counter() - t_all:.1f}s across {len(variants)} variants")

    print("\n--- Validation Quality Table (400 Held-Out Sentences, Step 1 -> Step 2) ---")
    print(
        f"| {'Variant':<10} | {'L1 CTC':>7} | {'L2 CTC':>7} | {'ΔLoss':>7} | "
        f"{'F1 S1→S2 (%)':>14} | {'EM S1→S2 (%)':>14} | {'1-WER S1→S2 (%)':>15} | "
        f"{'AdjRepErr S1→S2 (%)':>19} | {'LenMAE S1→S2':>13} | {'Train(s)':>8} |"
    )
    print("|" + "-" * 12 + "|" + ("-" * 9 + "|") * 3 + "-" * 16 + "|" + "-" * 16 + "|" + "-" * 17 + "|" + "-" * 21 + "|" + "-" * 15 + "|" + "-" * 10 + "|")
    for code, _ in variants:
        m = results[code]
        print(
            f"| {code:<10} | {m.loss1:7.4f} | {m.loss2:7.4f} | {m.loss_delta:+7.4f} | "
            f"{m.f1_s1:5.2f} → {m.f1_s2:5.2f} | {m.em_s1:5.2f} → {m.em_s2:5.2f} | "
            f"{m.edit_acc_s1:6.2f} → {m.edit_acc_s2:6.2f} | "
            f"{m.adj_rep_err_s1:7.3f} → {m.adj_rep_err_s2:7.3f} | "
            f"{m.len_mae_s1:5.3f} → {m.len_mae_s2:5.3f} | {m.train_time_s:8.2f} |"
        )

    # 3. Full-size production CPU INT8 latency overhead check (interleaved)
    print("\n--- Production CPU INT8 Batch=1 Latency Check (Interleaved Round-Robin) ---")
    print(
        "Config: 10L Enc + 1L CTC + 1L Refine, d_model=256, n_heads=8, d_ff=512, "
        "V=32,768, src_len=21, Shortlist k=256, 2 threads, 10 warmup + 40 runs"
    )
    lat_variants = ["A", "B_grad", "C"]
    lat_results = benchmark_production_int8_interleaved(
        variants=lat_variants,
        src_len=21,
        shortlist_k=256,
        warmup=10,
        iters=40,
        num_threads=2,
        seed=SEED,
    )

    base_dec = lat_results["A"].dec_p50_ms
    base_tot = lat_results["A"].total_p50_ms
    base_fb = lat_results["A"].fb_p50_ms
    print(
        f"| {'Variant':<10} | {'Params':>10} | {'Enc p50':>8} | {'Dec p50':>8} | "
        f"{'FB-Op p50':>9} | {'ΔFB vs A':>9} | {'ΔDec vs A':>9} | {'Tot p50':>8} | {'Tot Mean':>9} | {'Tot p95':>8} | {'tok/s(p50)':>10} |"
    )
    print(
        "|" + "-" * 12 + "|" + "-" * 12 + "|" + ("-" * 10 + "|") * 2
        + ("-" * 11 + "|") * 3 + "-" * 10 + "|" + "-" * 11 + "|" + "-" * 10 + "|" + "-" * 12 + "|"
    )
    for code in lat_variants:
        r = lat_results[code]
        label = "B (Top-4)" if code == "B_grad" else code
        d_fb = r.fb_p50_ms - base_fb
        d_dec = r.dec_p50_ms - base_dec
        print(
            f"| {label:<10} | {r.unique_params:10,d} | {r.enc_p50_ms:6.2f}ms | {r.dec_p50_ms:6.2f}ms | "
            f"{r.fb_p50_ms:7.3f}ms | {d_fb:+7.3f}ms | {d_dec:+7.2f}ms | {r.total_p50_ms:6.2f}ms | "
            f"{r.total_mean_ms:7.2f}ms | {r.total_p95_ms:6.2f}ms | {r.tok_per_sec_p50:10.1f} |"
        )


if __name__ == "__main__":
    main()
