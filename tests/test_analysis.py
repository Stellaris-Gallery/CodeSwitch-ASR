"""Tests for codeswitch_asr.analysis and scripts/analyze_conditions.py (synthetic text only)."""

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from codeswitch_asr.analysis import (
    bootstrap_weights,
    cluster_bootstrap_weights,
    contiguous_blocks,
    corpus_mer,
    language_split,
    load_predictions,
    near_token_mask,
    paired_bootstrap,
    score_utterance,
    switch_boundaries,
    switch_split,
    token_language,
)
from codeswitch_asr.evaluate import compute_mer

REPO = Path(__file__).resolve().parents[1]

PAIRS = [
    ("我们用 Zoom 开会", "我们用 zoom 开会了"),
    ("这个 project 的 deadline 是明天", "这个 projects 的 是明天"),
    ("<FIL/>好的，没问题。", "好的没问题"),
    ("I think 这个 idea 很好", "I think 这个 I deal 很好"),
    ("我们 2025 year 再说", "我们 2025 年再说"),
    ("<FIL/>", "嗯"),                                 # empty reference after normalization
    ("你好", ""),                                    # empty hypothesis
]


def test_token_language():
    assert token_language("我") == "CN"
    assert token_language("ZOOM") == "EN"
    assert token_language("DON'T") == "EN"
    assert token_language("2025") == "OTHER"


def test_switch_boundaries_skip_digit_tokens():
    assert switch_boundaries(["我", "们", "用", "ZOOM", "开", "会"]) == [3, 4]
    assert switch_boundaries(["我", "2025", "YEAR"]) == [2]
    assert switch_boundaries(["我", "们"]) == []


def test_near_token_mask_windows():
    assert near_token_mask(6, [3], 0) == [False, False, True, True, False, False]
    assert near_token_mask(6, [3], 1) == [False, True, True, True, True, False]


def test_corpus_mer_matches_project_compute_mer():
    refs, hyps = zip(*PAIRS)
    expected = compute_mer(list(refs), list(hyps))
    got = corpus_mer(score_utterance(r, h) for r, h in PAIRS)
    for key in ("substitutions", "deletions", "insertions", "n_ref_tokens", "n_utts"):
        assert got[key] == expected[key], key
    assert got["mer"] == pytest.approx(expected["mer"])


def test_empty_reference_is_skipped_and_empty_hypothesis_is_all_deletions():
    assert score_utterance("<FIL/>", "嗯") is None
    score = score_utterance("你好", "")
    assert (score.deletions, score.errors, score.n_ref) == (2, 2, 2)


@pytest.mark.parametrize("window", [0, 1, 2])
def test_switch_split_partitions_all_errors(window):
    for ref, hyp in PAIRS:
        score = score_utterance(ref, hyp)
        if score is None:
            continue
        split = switch_split(score, window)
        assert split["near_tokens"] + split["far_tokens"] == score.n_ref
        assert split["near_errors"] + split["far_errors"] == score.errors


def test_switch_split_charges_errors_to_the_switch():
    # 我们用 ZOOM 开会 -> substitution of ZOOM (a switch token) + insertion of 了 at the end
    score = score_utterance("我们用 Zoom 开会", "我们用 zum 开会了")
    split = switch_split(score, 0)
    assert split["n_switches"] == 2
    assert split["near_errors"] == 1            # ZOOM -> ZUM
    assert split["far_errors"] == 1             # trailing 了, far from both switches


def test_language_split_counts_sd_only():
    score = score_utterance("这个 project 很好", "这个 projects 很好吗")
    lang = language_split(score)
    assert (lang["EN_tokens"], lang["EN_errors"]) == (1, 1)
    assert (lang["CN_tokens"], lang["CN_errors"]) == (4, 0)
    assert lang["insertions"] == 1


def test_paired_bootstrap_identical_conditions_is_zero():
    errors = np.array([1.0, 0.0, 3.0, 2.0])
    tokens = np.array([5.0, 4.0, 6.0, 5.0])
    r = paired_bootstrap(errors, errors, tokens, bootstrap_weights(4, 500, 0))
    assert r["diff"] == r["ci_low"] == r["ci_high"] == 0.0
    assert r["p_bootstrap"] == 1.0 and r["utts_tied"] == 4


def test_paired_bootstrap_detects_consistent_gain():
    rng = np.random.default_rng(1)
    tokens = rng.integers(5, 20, size=300).astype(float)
    worse = np.round(tokens * 0.5)
    better = np.round(tokens * 0.3)
    r = paired_bootstrap(better, worse, tokens, bootstrap_weights(300, 2000, 0))
    assert r["diff"] < 0 and r["ci_high"] < 0 and r["p_bootstrap"] < 0.01


def _write(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_load_predictions_formats(tmp_path):
    _write(tmp_path / "p.csv", [{"id": "u1", "TAG": "<CN>", "reference": "你好", "hypothesis": "你好"}])
    _write(tmp_path / "w.csv", [{"id": "u1", "TAG": "<CN>", "ref": "你好", "hyp_raw": "你", "hyp_nodigits": "好"}])
    assert load_predictions(tmp_path / "p.csv") == {"u1": ("你好", "你好")}
    assert load_predictions(tmp_path / "w.csv") == {"u1": ("你好", "你")}
    assert load_predictions(tmp_path / "w.csv", "hyp_nodigits") == {"u1": ("你好", "好")}


def test_analyze_conditions_script_end_to_end(tmp_path):
    manifest, pa, pb, pw = [], [], [], []
    for k, (ref, hyp) in enumerate(PAIRS[:5]):
        uid = f"U{k}"
        tag = ["<MIX>", "<MIX>", "<CN>", "<MIX>", "<MIX>"][k]
        manifest.append({"id": uid, "text": ref, "TAG": tag, "session": str(3 + k % 2),
                         "has_name": "0", "has_overlap": "1" if k == 2 else "0"})
        pa.append({"id": uid, "TAG": tag, "reference": ref, "hypothesis": hyp})
        pb.append({"id": uid, "TAG": tag, "reference": ref, "hypothesis": ref})
        pw.append({"id": uid, "TAG": tag, "ref": ref, "hyp_raw": hyp, "hyp_nodigits": ref})
    _write(tmp_path / "m.csv", manifest)
    _write(tmp_path / "a.csv", pa)
    _write(tmp_path / "b.csv", pb)
    _write(tmp_path / "w.csv", pw)
    spec = importlib.util.spec_from_file_location("analyze_conditions", REPO / "scripts" / "analyze_conditions.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = tmp_path / "out"
    summary = module.main([
        "--manifest", str(tmp_path / "m.csv"),
        "--pred", f"A={tmp_path / 'a.csv'}", "--pred", f"B={tmp_path / 'b.csv'}",
        "--pred", f"W={tmp_path / 'w.csv'}:hyp_nodigits",
        "--pair", "B:A", "--pair", "W:B", "--out", str(out), "--bootstrap", "200",
        "--exclude-runaway-of", "A",
    ])
    assert "ALL excl. A runaway" in summary["mer"]["A"]
    assert summary["error_structure"]["B"]["insertion_rate"] == 0.0
    w1 = summary["switch_points"]["A"]["window_1"]
    assert w1["near_sd_errors"] <= w1["near_errors"] and w1["far_sd_errors"] <= w1["far_errors"]
    assert summary["mer"]["B"]["ALL"]["mer"] == 0.0
    assert summary["mer"]["W"]["ALL"]["mer"] == 0.0                  # hyp_nodigits == reference
    assert summary["mer"]["A"]["ALL"]["mer"] > 0
    assert summary["pairs"]["B:A"]["ALL"]["diff"] < 0
    assert summary["mer"]["A"]["unflagged"]["n_utts"] == 4
    assert set(summary["mer"]["A"]) >= {"ALL", "<CN>", "<MIX>", "unflagged", "session 3", "session 4"}
    for name in ("summary.json", "summary.md", "per_utterance.csv", "examples_PRIVATE.md"):
        assert (out / name).is_file()
    assert "你好" not in (out / "per_utterance.csv").read_text(encoding="utf-8")   # no text
    json.loads((out / "summary.json").read_text(encoding="utf-8"))


# ---- PR #26 review: one shared reference, cluster bootstrap ---------------------------

def _load_script():
    spec = importlib.util.spec_from_file_location("analyze_conditions", REPO / "scripts" / "analyze_conditions.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _two_condition_files(tmp_path, ref_for_b):
    manifest = [{"id": "U1", "text": "我们用 Zoom 开会", "TAG": "<MIX>", "session": "3", "start": "0"},
                {"id": "U2", "text": "你好", "TAG": "<CN>", "session": "4", "start": "0"}]
    a = [{"id": r["id"], "TAG": r["TAG"], "reference": r["text"], "hypothesis": r["text"]} for r in manifest]
    b = [dict(row) for row in a]
    b[0]["reference"] = ref_for_b
    _write(tmp_path / "m.csv", manifest)
    _write(tmp_path / "a.csv", a)
    _write(tmp_path / "b.csv", b)
    return ["--manifest", str(tmp_path / "m.csv"), "--pred", f"A={tmp_path / 'a.csv'}",
            "--pred", f"B={tmp_path / 'b.csv'}", "--pair", "B:A", "--out", str(tmp_path / "out"),
            "--bootstrap", "50"]


def test_reference_mismatch_is_a_hard_error(tmp_path):
    with pytest.raises(SystemExit, match="normalized reference differs from the manifest"):
        _load_script().main(_two_condition_files(tmp_path, "我们用 Teams 开会"))
    assert not (tmp_path / "out").exists()


def test_references_equal_after_normalization_are_accepted(tmp_path):
    # case, punctuation and annotation tags differ, but the normalized reference is identical
    summary = _load_script().main(_two_condition_files(tmp_path, "<FIL/>我们用 ZOOM，开会。"))
    assert summary["inputs"]["B"]["reference_mismatch_vs_manifest"] == 0
    assert summary["mer"]["B"]["ALL"]["mer"] == 0.0


def test_cluster_weights_move_whole_groups_together():
    groups = ["s3", "s3", "s4", "s4", "s4"]
    weights, n_groups = cluster_bootstrap_weights(groups, 200, 0)
    assert n_groups == 2 and weights.shape == (200, 5)
    assert np.all(weights[:, 0] == weights[:, 1]) and np.all(weights[:, 2] == weights[:, 4])
    assert np.all(weights[:, [0, 2]].sum(axis=1) == 2)          # 2 groups drawn per sample


def test_paired_cluster_bootstrap_identical_conditions_is_zero():
    weights, _ = cluster_bootstrap_weights(["g1", "g1", "g2", "g3"], 300, 0)
    errors = np.array([2.0, 1.0, 0.0, 4.0])
    r = paired_bootstrap(errors, errors, np.array([5.0, 5.0, 5.0, 5.0]), weights)
    assert r["diff"] == r["ci_low"] == r["ci_high"] == 0.0


def test_cluster_bootstrap_is_wider_when_errors_are_shared_within_groups():
    rng = np.random.default_rng(0)
    groups = [f"g{k // 20}" for k in range(400)]                  # 20 groups of 20
    group_effect = {g: rng.normal(0, 3) for g in set(groups)}
    tokens = np.full(400, 10.0)
    diff = np.array([group_effect[g] for g in groups])            # condition gap varies by group
    a = 5 + np.clip(diff, -5, 5)
    b = np.full(400, 5.0)
    utt = paired_bootstrap(a, b, tokens, bootstrap_weights(400, 2000, 0))
    clu = paired_bootstrap(a, b, tokens, cluster_bootstrap_weights(groups, 2000, 0)[0])
    assert (clu["ci_high"] - clu["ci_low"]) > 2 * (utt["ci_high"] - utt["ci_low"])


def test_contiguous_blocks_follow_time_order_within_session():
    rows = [{"session": "3", "start": "30"}, {"session": "3", "start": "10"},
            {"session": "4", "start": "5"}, {"session": "3", "start": "20"}]
    assert contiguous_blocks(rows, 2) == ["3#1", "3#0", "4#0", "3#0"]


def test_script_reports_cluster_schemes_and_flags_too_few_groups(tmp_path):
    summary = _load_script().main(_two_condition_files(tmp_path, "我们用 Zoom 开会") + ["--block-size", "1"])
    schemes = summary["cluster_bootstrap"]["schemes"]
    assert schemes["session"]["ALL"]["n_groups"] == 2
    assert schemes["session"]["ALL"]["reliable"] is False
    assert "blocks of 1" in schemes
    assert "NOT reliable" in (tmp_path / "out" / "summary.md").read_text(encoding="utf-8")
