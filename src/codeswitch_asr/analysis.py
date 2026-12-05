"""Error analysis for the condition comparison (Whisper / A / A-noise / B) on one test set.

Everything here works on SAVED predictions (no model, no GPU):

1. Per-utterance error counts with the project's own normalization (``normalize.tokenize``)
   and jiwer alignment, so corpus MER = sum(errors) / sum(reference tokens) reproduces
   ``evaluate.compute_mer`` exactly.
2. Paired bootstrap over utterances: resample the SAME utterances for two conditions and
   look at the distribution of MER(cond1) - MER(cond2). Utterances from one conversation
   are not independent, so these intervals are, if anything, a little too narrow.
   A paired CLUSTER bootstrap (resample whole groups, the same groups for both
   conditions) is the sensitivity check; it is only reliable with enough groups.
3. Switch-point error rate: a switch point is a boundary between a Chinese token and an
   English token in the REFERENCE. Every reference error (substitution / deletion) is
   charged to its reference token; an insertion is charged to the gap where it happened.
   "Near" = within ``window`` tokens of a switch boundary; the near and far error rates
   add up to the utterance's MER numerator, so nothing is double counted.
4. Token-language error rate: substitution + deletion rate on Chinese vs English
   reference tokens (insertions have no reference token and are reported separately).
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import jiwer
import numpy as np

from codeswitch_asr.normalize import tokenize

_CJK_CHAR = re.compile(r"^[㐀-䶿一-鿿〇]$")
_LATIN = re.compile(r"[A-ZÀ-ÖØ-Þ]")


# ---- token language and switch points ------------------------------------------------

def token_language(token: str) -> str:
    """'CN' for one Chinese character, 'EN' for a word with Latin letters, else 'OTHER'."""
    if _CJK_CHAR.match(token):
        return "CN"
    if _LATIN.search(token):
        return "EN"
    return "OTHER"                              # digits only, e.g. "2025"


def switch_boundaries(tokens: list[str]) -> list[int]:
    """Gap indices b (between tokens b-1 and b) where the language flips CN <-> EN.

    OTHER tokens (digit strings) are skipped over: 我 2025 YEAR has a switch between
    2025 and YEAR, because the last language seen before YEAR is CN.
    """
    boundaries: list[int] = []
    last_lang = None
    for index, token in enumerate(tokens):
        lang = token_language(token)
        if lang == "OTHER":
            continue
        if last_lang is not None and lang != last_lang:
            boundaries.append(index)
        last_lang = lang
    return boundaries


def near_token_mask(n_tokens: int, boundaries: list[int], window: int) -> list[bool]:
    """Token i is near a switch if it is within `window` tokens of a boundary gap.

    window=0: only the two tokens touching the boundary; window=1: two on each side.
    """
    mask = [False] * n_tokens
    for b in boundaries:
        for i in range(max(0, b - 1 - window), min(n_tokens, b + window + 1)):
            mask[i] = True
    return mask


def near_gap(position: int, boundaries: list[int], window: int) -> bool:
    """An insertion at gap `position` (before reference token `position`) is near a switch
    if the gap is within `window` gaps of a boundary gap."""
    return any(abs(position - b) <= window for b in boundaries)


# ---- per-utterance scoring -------------------------------------------------------------

@dataclass
class UtteranceScore:
    """Errors of ONE hypothesis against ONE reference, charged to reference positions."""

    n_ref: int
    substitutions: int
    deletions: int
    insertions: int
    ref_tokens: list[str] = field(repr=False)
    token_errors: list[int] = field(repr=False)        # S+D charged to each reference token
    gap_insertions: dict[int, int] = field(repr=False)  # gap index -> inserted tokens

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions


def score_utterance(reference: str, hypothesis: str) -> UtteranceScore | None:
    """Score one pair with the project normalization; None if the reference is empty
    after normalization (compute_mer skips those too)."""
    ref = tokenize(reference)
    hyp = tokenize(hypothesis)
    if not ref:
        return None
    token_errors = [0] * len(ref)
    gap_insertions: dict[int, int] = {}
    s = d = i = 0
    if hyp:
        out = jiwer.process_words(" ".join(ref), " ".join(hyp))
        for chunk in out.alignments[0]:
            if chunk.type == "equal":
                continue
            if chunk.type in ("substitute", "delete"):
                for k in range(chunk.ref_start_idx, chunk.ref_end_idx):
                    token_errors[k] += 1
                count = chunk.ref_end_idx - chunk.ref_start_idx
                if chunk.type == "substitute":
                    s += count
                else:
                    d += count
            elif chunk.type == "insert":
                count = chunk.hyp_end_idx - chunk.hyp_start_idx
                gap_insertions[chunk.ref_start_idx] = gap_insertions.get(chunk.ref_start_idx, 0) + count
                i += count
    else:                                       # empty hypothesis: everything deleted
        token_errors = [1] * len(ref)
        d = len(ref)
    return UtteranceScore(len(ref), s, d, i, ref, token_errors, gap_insertions)


def switch_split(score: UtteranceScore, window: int) -> dict[str, int]:
    """Near / far reference tokens and errors for one utterance (near + far = all)."""
    boundaries = switch_boundaries(score.ref_tokens)
    mask = near_token_mask(score.n_ref, boundaries, window)
    out = {"near_tokens": 0, "near_errors": 0, "far_tokens": 0, "far_errors": 0}
    for is_near, errors in zip(mask, score.token_errors):
        key = "near" if is_near else "far"
        out[f"{key}_tokens"] += 1
        out[f"{key}_errors"] += errors
    for gap, count in score.gap_insertions.items():
        key = "near" if near_gap(gap, boundaries, window) else "far"
        out[f"{key}_errors"] += count
    out["n_switches"] = len(boundaries)
    return out


def language_split(score: UtteranceScore) -> dict[str, int]:
    """S+D errors and token counts on Chinese vs English reference tokens."""
    out = {"CN_tokens": 0, "CN_errors": 0, "EN_tokens": 0, "EN_errors": 0,
           "OTHER_tokens": 0, "OTHER_errors": 0}
    for token, errors in zip(score.ref_tokens, score.token_errors):
        lang = token_language(token)
        out[f"{lang}_tokens"] += 1
        out[f"{lang}_errors"] += errors
    out["insertions"] = score.insertions
    return out


# ---- loading saved predictions --------------------------------------------------------

def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def load_predictions(path: str | Path, column: str | None = None) -> dict[str, tuple[str, str]]:
    """{utterance id: (reference, hypothesis)} from a saved prediction file.

    Fine-tuned ``predictions.csv``: columns reference / hypothesis.
    Whisper ``hyps.csv``: columns ref / hyp_<variant>; pass column="hyp_raw" (default) or
    "hyp_nodigits".
    """
    rows = read_csv(path)
    if not rows:
        raise ValueError(f"{path}: no rows")
    if "hypothesis" in rows[0] and column is None:
        ref_col, hyp_col = "reference", "hypothesis"
    else:
        ref_col = "reference" if "reference" in rows[0] else "ref"
        hyp_col = column or "hyp_raw"
    for needed in ("id", ref_col, hyp_col):
        if needed not in rows[0]:
            raise ValueError(f"{path}: missing column {needed!r} (has {list(rows[0])})")
    out: dict[str, tuple[str, str]] = {}
    for row in rows:
        if row["id"] in out:
            raise ValueError(f"{path}: duplicate id {row['id']}")
        out[row["id"]] = (row[ref_col], row[hyp_col])
    return out


# ---- corpus-level aggregation and bootstrap -------------------------------------------

def corpus_mer(scores: Iterable[UtteranceScore | None]) -> dict[str, float]:
    kept = [s for s in scores if s is not None]
    n = sum(s.n_ref for s in kept)
    sub = sum(s.substitutions for s in kept)
    dele = sum(s.deletions for s in kept)
    ins = sum(s.insertions for s in kept)
    return {"mer": (sub + dele + ins) / n if n else float("nan"), "substitutions": sub,
            "deletions": dele, "insertions": ins, "n_ref_tokens": n, "n_utts": len(kept)}


def bootstrap_weights(n_items: int, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, n_items) resampling counts: each row is one bootstrap sample of utterances."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_items, np.full(n_items, 1.0 / n_items), size=n_boot)


def bootstrap_mer_ci(errors: np.ndarray, tokens: np.ndarray, weights: np.ndarray,
                     level: float = 0.95) -> tuple[float, float]:
    samples = (weights @ errors) / (weights @ tokens)
    lo, hi = np.quantile(samples, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def paired_bootstrap(errors_a: np.ndarray, errors_b: np.ndarray, tokens: np.ndarray,
                     weights: np.ndarray, level: float = 0.95) -> dict[str, float]:
    """MER(a) - MER(b) on the same utterances; negative = a is better.

    p is the usual bootstrap approximation: twice the share of resamples on the far
    side of zero (capped at 1).
    """
    denom = weights @ tokens
    diffs = (weights @ errors_a - weights @ errors_b) / denom
    observed = (errors_a.sum() - errors_b.sum()) / tokens.sum()
    lo, hi = np.quantile(diffs, [(1 - level) / 2, 1 - (1 - level) / 2])
    p = 2 * min(float(np.mean(diffs <= 0)), float(np.mean(diffs >= 0)))
    return {"diff": float(observed), "ci_low": float(lo), "ci_high": float(hi),
            "p_bootstrap": min(1.0, p), "n_boot": int(weights.shape[0]),
            "utts_a_better": int(np.sum(errors_a < errors_b)),
            "utts_b_better": int(np.sum(errors_a > errors_b)),
            "utts_tied": int(np.sum(errors_a == errors_b))}


MIN_RELIABLE_GROUPS = 10


def cluster_bootstrap_weights(groups: list[str], n_boot: int, seed: int) -> tuple[np.ndarray, int]:
    """(n_boot, n_items) weights that resample whole GROUPS with replacement.

    Every item gets the count of its group, so items of one group always move together,
    and passing the same weights to both conditions keeps the comparison paired.
    Returns (weights, number of groups).
    """
    labels = sorted(set(groups))
    index = {label: k for k, label in enumerate(labels)}
    member = np.array([index[g] for g in groups])
    rng = np.random.default_rng(seed)
    group_counts = rng.multinomial(len(labels), np.full(len(labels), 1.0 / len(labels)), size=n_boot)
    return group_counts[:, member], len(labels)


def contiguous_blocks(rows: list[dict[str, str]], block_size: int,
                      session_key: str = "session", order_key: str = "start") -> list[str]:
    """Group label per row: consecutive runs of `block_size` utterances within a session,
    in time order. Neighbouring utterances of one conversation share speakers, topic and
    acoustics, so a block bootstrap captures that local dependence (not the whole
    conversation's)."""
    if block_size < 1:
        raise ValueError("block_size must be >= 1")
    order = sorted(range(len(rows)), key=lambda k: (rows[k].get(session_key, ""),
                                                     float(rows[k].get(order_key) or 0)))
    labels = [""] * len(rows)
    position: dict[str, int] = {}
    for k in order:
        session = rows[k].get(session_key, "")
        n = position.get(session, 0)
        labels[k] = f"{session}#{n // block_size}"
        position[session] = n + 1
    return labels
