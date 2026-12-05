"""Compare saved predictions of several conditions on one manifest (e.g. our ESP32 test set).

No model or GPU: reads predictions.csv (fine-tuned) / hyps.csv (Whisper) and the manifest.

Example (repo root):
    uv run python scripts/analyze_conditions.py \
        --manifest recordings/ours/test_manifest.csv \
        --pred A=outputs/eval/ft_cs_dialogue_validated_best__test_manifest/predictions.csv \
        --pred A-noise=outputs/eval/ft_cs_dialogue_noise_best__test_manifest/predictions.csv \
        --pred B=outputs/eval/ft_cs_dialogue_noise_ours_best__test_manifest/predictions.csv \
        --pred Whisper=outputs/zeroshot/whisper-large-v2_lang-auto_test_manifest/hyps.csv:hyp_raw \
        --pair B:A-noise --pair A-noise:A --pair B:A --pair A:Whisper \
        --out outputs/analysis/esp32_test

Writes to --out (outputs/ is git-ignored):
    summary.json / summary.md   aggregate numbers only (safe for the report)
    per_utterance.csv           error counts per utterance and condition, no text
    examples_PRIVATE.md         references + hypotheses of selected utterances. Contains
                                participant speech: keep local, never commit or post.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from codeswitch_asr.analysis import (
    MIN_RELIABLE_GROUPS,
    bootstrap_mer_ci,
    bootstrap_weights,
    cluster_bootstrap_weights,
    contiguous_blocks,
    corpus_mer,
    UtteranceScore,
    language_split,
    load_predictions,
    paired_bootstrap,
    read_csv,
    score_utterance,
    switch_split,
)

TAGS = ("<CN>", "<EN>", "<MIX>")
WINDOWS = (0, 1, 2)


def parse_pred(spec: str) -> tuple[str, Path, str | None]:
    name, _, rest = spec.partition("=")
    if not name or not rest:
        raise SystemExit(f"--pred must be NAME=PATH[:COLUMN], got {spec!r}")
    path, column = rest, None
    if rest.count(":") == 1 and not Path(rest).exists():
        path, column = rest.split(":")
    return name, Path(path), column


def is_flagged(row: dict[str, str]) -> bool:
    return any(str(row.get(c, "")).strip() in ("1", "true", "True") for c in ("has_name", "has_overlap"))


def pct(x: float) -> str:
    return f"{100 * x:.2f}"


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--pred", action="append", required=True, help="NAME=PATH[:COLUMN]")
    parser.add_argument("--pair", action="append", default=[], help="NAME1:NAME2 -> MER(1) - MER(2)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--examples", type=int, default=8, help="examples per section in examples_PRIVATE.md")
    parser.add_argument("--cluster-column", default="session",
                        help="manifest column for the paired cluster bootstrap (default: session)")
    parser.add_argument("--block-size", type=int, default=25,
                        help="also bootstrap contiguous blocks of this many utterances per session (0 = off)")
    parser.add_argument("--exclude-runaway-of", action="append", default=[], metavar="NAME",
                        help="also report every subset without the utterances where NAME 'runs away' "
                             "(more insertions than reference tokens, e.g. a Whisper repetition loop)")
    args = parser.parse_args(argv)

    manifest = read_csv(args.manifest)
    by_id = {row["id"]: row for row in manifest}
    ids = [row["id"] for row in manifest]
    conditions = [parse_pred(spec) for spec in args.pred]
    names = [name for name, _, _ in conditions]
    for a_b in args.pair:
        for name in a_b.split(":"):
            if name not in names:
                raise SystemExit(f"--pair {a_b}: unknown condition {name!r} (have {names})")

    # ---- load + coverage / reference checks -------------------------------------------
    checks: dict[str, dict] = {}
    preds: dict[str, dict[str, tuple[str, str]]] = {}
    for name, path, column in conditions:
        p = load_predictions(path, column)
        missing = [i for i in ids if i not in p]
        extra = [i for i in p if i not in by_id]
        checks[name] = {"file": str(path), "column": column, "rows": len(p),
                        "missing_ids": len(missing), "extra_ids": len(extra)}
        if missing or extra:
            raise SystemExit(f"{name}: {len(missing)} manifest ids missing, {len(extra)} unknown ids "
                             f"(e.g. {(missing or extra)[:3]})")
        preds[name] = p

    # Every condition is scored against the SAME reference: the manifest text. A prediction
    # file whose reference differs from it after normalization is misaligned -> hard error.
    from codeswitch_asr.normalize import normalize
    if "text" not in manifest[0]:
        raise SystemExit(f"{args.manifest}: no 'text' column to score against")
    manifest_ref = {i: normalize(by_id[i]["text"]) for i in ids}
    for name in names:
        diff = [i for i in ids if normalize(preds[name][i][0]) != manifest_ref[i]]
        checks[name]["reference_mismatch_vs_manifest"] = len(diff)
        if diff:
            raise SystemExit(f"{name}: {len(diff)} utterances whose normalized reference differs from the "
                             f"manifest text (e.g. {diff[:3]}). All conditions must be scored against the "
                             "same reference; regenerate or realign this prediction file.")
    base = names[0]

    # ---- score --------------------------------------------------------------------------
    scores = {name: {i: score_utterance(by_id[i]["text"], preds[name][i][1]) for i in ids} for name in names}
    kept = [i for i in ids if all(scores[n][i] is not None for n in names)]
    dropped = [i for i in ids if i not in kept]
    tokens = np.array([scores[base][i].n_ref for i in kept], dtype=float)
    errors = {n: np.array([scores[n][i].errors for i in kept], dtype=float) for n in names}

    subsets = {"ALL": kept}
    for tag in TAGS:
        subsets[tag] = [i for i in kept if by_id[i].get("TAG") == tag]
    subsets["unflagged"] = [i for i in kept if not is_flagged(by_id[i])]
    for session in sorted({by_id[i].get("session", "") for i in kept}):
        subsets[f"session {session}"] = [i for i in kept if by_id[i].get("session") == session]
    runaway = {n: [i for i in kept if scores[n][i].insertions > scores[n][i].n_ref] for n in names}
    for name in args.exclude_runaway_of:
        if name not in names:
            raise SystemExit(f"--exclude-runaway-of {name}: unknown condition")
        drop = set(runaway[name])
        for subset in ("ALL", *TAGS):
            subsets[f"{subset} excl. {name} runaway"] = [i for i in subsets[subset] if i not in drop]
    position = {i: k for k, i in enumerate(kept)}

    summary: dict = {"manifest": args.manifest, "n_manifest": len(ids), "n_scored": len(kept),
                     "dropped_empty_reference": dropped, "bootstrap": args.bootstrap,
                     "seed": args.seed, "inputs": checks, "mer": {}, "pairs": {},
                     "switch_points": {}, "token_language": {}}

    weights_cache: dict[str, np.ndarray] = {}

    def weights_for(subset: str) -> np.ndarray:
        if subset not in weights_cache:
            weights_cache[subset] = bootstrap_weights(len(subsets[subset]), args.bootstrap, args.seed)
        return weights_cache[subset]

    for name in names:
        summary["mer"][name] = {}
        for subset, members in subsets.items():
            if not members:
                continue
            m = corpus_mer(scores[name][i] for i in members)
            idx = [position[i] for i in members]
            m["ci95"] = bootstrap_mer_ci(errors[name][idx], tokens[idx], weights_for(subset))
            summary["mer"][name][subset] = m

    for a_b in args.pair:
        a, b = a_b.split(":")
        summary["pairs"][a_b] = {}
        for subset, members in subsets.items():
            if not members:
                continue
            idx = [position[i] for i in members]
            summary["pairs"][a_b][subset] = paired_bootstrap(
                errors[a][idx], errors[b][idx], tokens[idx], weights_for(subset))

    summary["error_structure"] = {}
    n_all = float(tokens.sum())
    for name in names:
        ins = sorted((scores[name][i].insertions for i in kept), reverse=True)
        m = summary["mer"][name]["ALL"]
        summary["error_structure"][name] = {
            "substitution_rate": m["substitutions"] / n_all, "deletion_rate": m["deletions"] / n_all,
            "insertion_rate": m["insertions"] / n_all,
            "insertions_top1": ins[0] if ins else 0,
            "insertions_top5_share": sum(ins[:5]) / sum(ins) if sum(ins) else 0.0,
            "runaway_utterances": len(runaway[name]),
            "runaway_insertions": sum(scores[name][i].insertions for i in runaway[name]),
            "empty_hypotheses": sum(1 for i in kept if scores[name][i].substitutions == 0
                                    and scores[name][i].deletions == scores[name][i].n_ref
                                    and scores[name][i].insertions == 0),
        }

    # Sensitivity: paired cluster bootstrap (whole groups resampled, same groups for both).
    schemes: dict[str, dict[str, str]] = {}
    if args.cluster_column and all(args.cluster_column in by_id[i] for i in kept):
        schemes[args.cluster_column] = {i: by_id[i][args.cluster_column] for i in kept}
    if args.block_size:
        rows = [by_id[i] for i in kept]
        schemes[f"blocks of {args.block_size}"] = dict(zip(kept, contiguous_blocks(rows, args.block_size)))
    summary["cluster_bootstrap"] = {"min_reliable_groups": MIN_RELIABLE_GROUPS, "schemes": {}}
    for scheme, label in schemes.items():
        out_scheme = summary["cluster_bootstrap"]["schemes"][scheme] = {}
        for subset in ("ALL", *TAGS):
            members = subsets.get(subset) or []
            if not members:
                continue
            weights, n_groups = cluster_bootstrap_weights([label[i] for i in members], args.bootstrap, args.seed)
            idx = [position[i] for i in members]
            entry = {"n_groups": n_groups, "reliable": n_groups >= MIN_RELIABLE_GROUPS, "pairs": {}}
            for a_b in args.pair:
                a, b = a_b.split(":")
                entry["pairs"][a_b] = paired_bootstrap(errors[a][idx], errors[b][idx], tokens[idx], weights)
            out_scheme[subset] = entry

    mix = subsets["<MIX>"]
    for name in names:
        summary["switch_points"][name] = {}
        for window in WINDOWS:
            totals = {"near_tokens": 0, "near_errors": 0, "far_tokens": 0, "far_errors": 0, "n_switches": 0,
                      "near_sd_errors": 0, "far_sd_errors": 0}
            for i in mix:
                for key, value in switch_split(scores[name][i], window).items():
                    totals[key] += value
                no_ins = UtteranceScore(**{**scores[name][i].__dict__, "insertions": 0, "gap_insertions": {}})
                sd = switch_split(no_ins, window)
                totals["near_sd_errors"] += sd["near_errors"]
                totals["far_sd_errors"] += sd["far_errors"]
            totals["near_sd_rate"] = totals["near_sd_errors"] / totals["near_tokens"] if totals["near_tokens"] else None
            totals["far_sd_rate"] = totals["far_sd_errors"] / totals["far_tokens"] if totals["far_tokens"] else None
            totals["near_rate"] = totals["near_errors"] / totals["near_tokens"] if totals["near_tokens"] else None
            totals["far_rate"] = totals["far_errors"] / totals["far_tokens"] if totals["far_tokens"] else None
            summary["switch_points"][name][f"window_{window}"] = totals
        lang = {"CN_tokens": 0, "CN_errors": 0, "EN_tokens": 0, "EN_errors": 0,
                "OTHER_tokens": 0, "OTHER_errors": 0, "insertions": 0}
        for i in kept:
            for key, value in language_split(scores[name][i]).items():
                lang[key] += value
        for L in ("CN", "EN"):
            lang[f"{L}_sd_rate"] = lang[f"{L}_errors"] / lang[f"{L}_tokens"] if lang[f"{L}_tokens"] else None
        summary["token_language"][name] = lang

    # ---- write --------------------------------------------------------------------------
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    with (out / "per_utterance.csv").open("w", encoding="utf-8", newline="") as target:
        import csv
        writer = csv.writer(target)
        writer.writerow(["id", "TAG", "session", "flagged", "n_ref", "n_switches"]
                        + [f"errors_{n}" for n in names])
        for i in kept:
            row = by_id[i]
            writer.writerow([i, row.get("TAG"), row.get("session"), int(is_flagged(row)),
                             scores[base][i].n_ref, switch_split(scores[base][i], 0)["n_switches"]]
                            + [scores[n][i].errors for n in names])

    md = [f"# Condition comparison on `{args.manifest}`", "",
          f"{len(kept)} utterances scored ({len(dropped)} dropped: empty reference after normalization). "
          f"MER in %, 95% CI from {args.bootstrap:,} utterance-level bootstrap resamples (seed {args.seed}). "
          "Utterances within a conversation are not independent, so the intervals are optimistic.", "",
          "## MER", "", "| subset | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for subset in subsets:
        if not subsets[subset]:
            continue
        cells = []
        for n in names:
            m = summary["mer"][n][subset]
            cells.append(f"{pct(m['mer'])} [{pct(m['ci95'][0])}, {pct(m['ci95'][1])}]")
        md.append(f"| {subset} (n={len(subsets[subset])}) | " + " | ".join(cells) + " |")
    if args.pair:
        md += ["", "## Paired differences: MER(1) − MER(2), points (negative = 1 is better)", "",
               "| subset | " + " | ".join(args.pair) + " |", "|---" * (len(args.pair) + 1) + "|"]
        for subset in subsets:
            if not subsets[subset]:
                continue
            cells = []
            for a_b in args.pair:
                r = summary["pairs"][a_b][subset]
                cells.append(f"{100 * r['diff']:+.2f} [{100 * r['ci_low']:+.2f}, {100 * r['ci_high']:+.2f}] "
                             f"p={r['p_bootstrap']:.3f}")
            md.append(f"| {subset} | " + " | ".join(cells) + " |")
    if summary["cluster_bootstrap"]["schemes"] and args.pair:
        md += ["", "## Sensitivity: paired cluster bootstrap (whole groups resampled, same groups for both)", "",
               f"Fewer than {MIN_RELIABLE_GROUPS} groups: cluster-level inference is NOT reliable; read the "
               "utterance-level intervals above as exploratory, not as confirmed significance.", "",
               "| scheme | subset | groups | " + " | ".join(args.pair) + " |", "|---" * (len(args.pair) + 3) + "|"]
        for scheme, per_subset in summary["cluster_bootstrap"]["schemes"].items():
            for subset, entry in per_subset.items():
                flag = "" if entry["reliable"] else " (too few)"
                cells = [f"{100 * r['diff']:+.2f} [{100 * r['ci_low']:+.2f}, {100 * r['ci_high']:+.2f}]"
                         for r in entry["pairs"].values()]
                md.append(f"| {scheme} | {subset} | {entry['n_groups']}{flag} | " + " | ".join(cells) + " |")
    md += ["", "## Switch points (MIX utterances): error rate near vs. far from a CN↔EN switch", "",
           "Errors per reference token; insertions charged to the gap where they occur. "
           "window w = tokens within w of the switch boundary (w=0: the two touching tokens).", "",
           "| condition | " + " | ".join(f"near w={w}" for w in WINDOWS) + " | far (w=1) | near/far (w=1) |",
           "|---" * (len(WINDOWS) + 3) + "|"]
    for n in names:
        sp = summary["switch_points"][n]
        near = [(pct(sp[f"window_{w}"]["near_rate"]) if sp[f"window_{w}"]["near_rate"] is not None else "–")
                + f" ({sp[f'window_{w}']['near_tokens']})" for w in WINDOWS]
        w1 = sp["window_1"]
        ratio = (f"{w1['near_rate'] / w1['far_rate']:.2f}"
                 if w1["near_rate"] is not None and w1["far_rate"] else "–")
        far = pct(w1["far_rate"]) if w1["far_rate"] is not None else "–"
        md.append(f"| {n} | " + " | ".join(near) + f" | {far} ({w1['far_tokens']}) | {ratio} |")
    md += ["", "Same, substitutions + deletions only (insertions left out, so a repetition loop "
           "cannot dominate):", "",
           "| condition | near w=0 | near w=1 | far (w=1) | near/far (w=1) |", "|---|---|---|---|---|"]
    for n in names:
        sp = summary["switch_points"][n]
        w0, w1 = sp["window_0"], sp["window_1"]
        ratio = f"{w1['near_sd_rate'] / w1['far_sd_rate']:.2f}" if w1["far_sd_rate"] else "–"
        md.append(f"| {n} | {pct(w0['near_sd_rate'])} | {pct(w1['near_sd_rate'])} | "
                  f"{pct(w1['far_sd_rate'])} | {ratio} |")
    md += ["", f"MIX utterances: {len(mix)}; switch boundaries: "
           f"{summary['switch_points'][base]['window_0']['n_switches']}.", "",
           "## Substitution + deletion rate by reference-token language (all utterances)", "",
           "| condition | CN tokens | EN tokens | insertions |", "|---|---|---|---|"]
    for n in names:
        L = summary["token_language"][n]
        md.append(f"| {n} | {pct(L['CN_sd_rate'])} ({L['CN_tokens']}) | {pct(L['EN_sd_rate'])} "
                  f"({L['EN_tokens']}) | {L['insertions']} |")
    md += ["", "## Error structure (all utterances; % of reference tokens)", "",
           "| condition | substitutions | deletions | insertions | top-5 utts' share of insertions | "
           "runaway utts (I > N_ref) | their insertions | empty hypotheses |", "|---" * 8 + "|"]
    for n in names:
        e = summary["error_structure"][n]
        md.append(f"| {n} | {pct(e['substitution_rate'])} | {pct(e['deletion_rate'])} | {pct(e['insertion_rate'])} | "
                  f"{pct(e['insertions_top5_share'])} | {e['runaway_utterances']} | {e['runaway_insertions']} | "
                  f"{e['empty_hypotheses']} |")
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # ---- private examples ------------------------------------------------------------------
    ex = ["# PRIVATE — participant speech. Keep local; never commit, upload or post.", ""]
    for a_b in args.pair:
        a, b = a_b.split(":")
        gain = sorted(kept, key=lambda i: scores[a][i].errors - scores[b][i].errors)
        for title, chosen in ((f"{a} much better than {b}", gain[: args.examples]),
                              (f"{b} much better than {a}", gain[::-1][: args.examples])):
            ex += [f"## {title}", ""]
            for i in chosen:
                delta = scores[a][i].errors - scores[b][i].errors
                if (delta >= 0 and "better than " + b in title) or (delta <= 0 and "better than " + a in title):
                    continue
                ex.append(f"- `{i}` {by_id[i].get('TAG')} errors {a}={scores[a][i].errors} "
                          f"{b}={scores[b][i].errors} / {scores[base][i].n_ref} tokens")
                ex.append(f"  - REF: {normalize(preds[a][i][0])}")
                ex.append(f"  - {a}: {normalize(preds[a][i][1])}")
                ex.append(f"  - {b}: {normalize(preds[b][i][1])}")
            ex.append("")
    switchy = sorted(mix, key=lambda i: -switch_split(scores[base][i], 0)["n_switches"])[: args.examples]
    ex += ["## MIX utterances with the most switch points", ""]
    for i in switchy:
        ex.append(f"- `{i}` switches={switch_split(scores[base][i], 0)['n_switches']}")
        ex.append(f"  - REF: {normalize(preds[base][i][0])}")
        for n in names:
            ex.append(f"  - {n} ({scores[n][i].errors} err): {normalize(preds[n][i][1])}")
    (out / "examples_PRIVATE.md").write_text("\n".join(ex) + "\n", encoding="utf-8")

    print((out / "summary.md").read_text(encoding="utf-8"))
    print(f"-> {out}")
    return summary


if __name__ == "__main__":
    main()
