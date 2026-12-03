"""How much of Whisper's MER comes from fillers and English compound spacing?

Reads a hyps.csv written by scripts/run_whisper_zeroshot.py and re-scores it four ways:
  base       current normalize.py
  fillers    also drop filler words (嗯, 呃, UH, UM ...) from BOTH reference and hypothesis
  compounds  also join split English words when the other side writes them as one word
             (TIK TOK vs TIKTOK, SHOP SHOPS vs SHOPSHOPS)
  both       fillers + compounds

It only measures; it does not change normalize.py.

    uv run python scripts/analyze_norm_options.py outputs/zeroshot/whisper-large-v2_lang-auto_manifest/hyps.csv
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import jiwer

from codeswitch_asr.normalize import tokenize

# Filler words. Single Chinese characters are whole tokens after tokenize(), so they
# can be matched one by one. 啊/呀/吧 are left out on purpose: they are often real
# sentence particles, not hesitation sounds.
CN_FILLERS = {"嗯", "呃", "额", "哦", "噢", "喔", "哎", "唉", "诶", "欸", "哇", "嘿"}
EN_FILLERS = {"UH", "UM", "UHM", "UMM", "HMM", "MM", "MHM", "AH", "ER", "ERM", "EH", "OH"}
FILLERS = CN_FILLERS | EN_FILLERS

GROUPS = ("ALL", "<CN>", "<EN>", "<MIX>")
OPTIONS = ("base", "fillers", "compounds", "both")


def is_english(token: str) -> bool:
    return token[:1].isascii() and token[:1].isalpha()


def join_compounds(a: list[str], b: list[str], log: Counter) -> list[str]:
    """In token list `a`, join two neighbouring English words if `b` has them as one word."""
    b_words = {t for t in b if is_english(t)}
    out: list[str] = []
    i = 0
    while i < len(a):
        if (i + 1 < len(a) and is_english(a[i]) and is_english(a[i + 1])
                and a[i] + a[i + 1] in b_words):
            log[f"{a[i]} {a[i + 1]} -> {a[i] + a[i + 1]}"] += 1
            out.append(a[i] + a[i + 1])
            i += 2
        else:
            out.append(a[i])
            i += 1
    return out


def prepare(ref: str, hyp: str, option: str, log: Counter) -> tuple[list[str], list[str]]:
    r, h = tokenize(ref), tokenize(hyp)
    if option in ("fillers", "both"):
        r = [t for t in r if t not in FILLERS]
        h = [t for t in h if t not in FILLERS]
    if option in ("compounds", "both"):
        r = join_compounds(r, h, log)
        h = join_compounds(h, r, log)
    return r, h


def corpus_mer(pairs: list[tuple[list[str], list[str]]]) -> tuple[float, int]:
    kept = [(r, h) for r, h in pairs if r]
    out = jiwer.process_words([" ".join(r) for r, _ in kept], [" ".join(h) for _, h in kept])
    n = out.substitutions + out.deletions + out.hits
    return (out.substitutions + out.deletions + out.insertions) / n, n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("hyps_csv", type=Path)
    ap.add_argument("--variant", default="raw", help="which hyp column: raw or nodigits")
    args = ap.parse_args()

    with args.hyps_csv.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    col = f"hyp_{args.variant}"

    # ---- 1. MER under each option ------------------------------------------------------
    compound_log: Counter = Counter()
    table: dict[str, dict[str, tuple[float, int]]] = {}
    for option in OPTIONS:
        log = compound_log if option == "compounds" else Counter()
        pairs = {g: [] for g in GROUPS}
        for r in rows:
            pair = prepare(r["ref"], r[col], option, log)
            pairs["ALL"].append(pair)
            pairs[r["TAG"]].append(pair)
        table[option] = {g: corpus_mer(p) for g, p in pairs.items() if p}

    print(f"\n{len(rows)} utterances, hypothesis column: {col}\n")
    print(f"{'option':<11}" + "".join(f"{g:>10}" for g in GROUPS))
    for option in OPTIONS:
        print(f"{option:<11}" + "".join(
            f"{table[option][g][0] * 100:>9.2f}%" if g in table[option] else f"{'-':>10}"
            for g in GROUPS))
    print(f"{'ref tokens':<11}" + "".join(
        f"{table['base'][g][1]:>10}" if g in table["base"] else f"{'-':>10}" for g in GROUPS))

    # ---- 2. fillers: how many are in the references, and how many did Whisper write? -----
    ref_f, hyp_f = Counter(), Counter()
    for r in rows:
        ref_f.update(t for t in tokenize(r["ref"]) if t in FILLERS)
        hyp_f.update(t for t in tokenize(r[col]) if t in FILLERS)
    print("\nfillers   in references / in Whisper output")
    for word, n in ref_f.most_common():
        print(f"  {word:<6} {n:>4} / {hyp_f[word]}")
    print(f"  total  {sum(ref_f.values()):>4} / {sum(hyp_f.values())}")

    # ---- 3. compounds that were joined -------------------------------------------------
    print("\nEnglish compounds joined (count):")
    for pair, n in compound_log.most_common(20) or [("(none)", 0)]:
        print(f"  {pair}  x{n}")


if __name__ == "__main__":
    main()
