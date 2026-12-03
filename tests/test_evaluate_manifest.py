"""Tests for `finetune evaluate --manifest` (evaluation on our ESP32 recordings)."""

import csv
import json
import wave
from pathlib import Path

import numpy as np
import pytest
from transformers import Wav2Vec2ForCTC

from codeswitch_asr.ctc_debug import build_synthetic_fixture, build_tiny_wav2vec2
from codeswitch_asr.data import build_processor
from codeswitch_asr.finetune import (
    build_parser,
    evaluate_manifest,
    load_manifest_records,
    manifest_subset_mers,
    reference_oov_stats,
    save_checkpoint,
)

FIELDS = ["id", "audio_path", "text", "TAG", "speaker", "split", "duration",
          "session", "segment_id", "start", "end", "has_overlap", "has_name"]


def _write_manifest(path: Path, rows: list[dict], fields=FIELDS) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as target:   # BOM, like prepare_ours.py
        writer = csv.DictWriter(target, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def _row(uid, text, tag, *, name=0, overlap=0, audio=None):
    return {"id": uid, "audio_path": audio or f"audio/{uid}.wav", "text": text, "TAG": tag,
            "speaker": "ours_s03", "split": "test", "duration": "1.000", "session": "3",
            "segment_id": "0001", "start": "0.00", "end": "1.00",
            "has_overlap": overlap, "has_name": name}


def _write_wav(path: Path, seconds: float = 1.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = (0.1 * np.sin(np.arange(int(16_000 * seconds)) / 10) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(16_000)
        target.writeframes(audio.tobytes())


# ---- CLI --------------------------------------------------------------------------------

def test_cli_accepts_manifest_instead_of_split():
    args = build_parser().parse_args([
        "evaluate", "--checkpoint", "checkpoints/ft_cs_dialogue_validated/best",
        "--manifest", "recordings/ours/test_manifest.csv", "--device", "cpu",
    ])
    assert args.manifest == Path("recordings/ours/test_manifest.csv")
    assert args.split is None


def test_cli_rejects_both_split_and_manifest():
    with pytest.raises(SystemExit):
        build_parser().parse_args([
            "evaluate", "--checkpoint", "x", "--split", "public_test", "--manifest", "m.csv",
        ])


def test_cli_requires_split_or_manifest():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["evaluate", "--checkpoint", "x"])


def test_cli_rejects_wandb_run_id_with_manifest(monkeypatch):
    from codeswitch_asr import finetune

    with pytest.raises(SystemExit, match="cannot be used with --manifest"):
        finetune.main([
            "evaluate", "--checkpoint", "x", "--manifest", "m.csv",
            "--wandb-run-id", "existing-run",
        ])


# ---- manifest reading -------------------------------------------------------------------

def test_load_manifest_resolves_paths_and_skips_tag_only_rows(tmp_path):
    manifest = _write_manifest(tmp_path / "ours" / "test_manifest.csv", [
        _row("OURS_S03_0003", "我是<name>我是<name>", "<CN>", name=1),
        _row("OURS_S03_0076", "<laugh>", "<CN>"),                      # no MER tokens
        _row("OURS_S03_0123", "What the fuck are you doing bro", "<EN>"),
    ])
    records, rows, skipped = load_manifest_records(manifest)
    assert [r.id for r in records] == ["OURS_S03_0003", "OURS_S03_0123"]
    assert skipped == 1
    assert records[0].audio_path == tmp_path / "ours" / "audio" / "OURS_S03_0003.wav"
    assert records[0].ctc_text == "我|是|我|是"                       # <name> dropped
    assert rows[0]["has_name"] == "1"


def test_load_manifest_audio_root_override(tmp_path):
    manifest = _write_manifest(tmp_path / "m.csv", [_row("a", "你好", "<CN>")])
    records, _, _ = load_manifest_records(manifest, audio_root=tmp_path / "elsewhere")
    assert records[0].audio_path == tmp_path / "elsewhere" / "audio" / "a.wav"


@pytest.mark.parametrize("rows, message", [
    ([_row("a", "你好", "<CN>"), _row("a", "再见", "<CN>")], "duplicate id"),
    ([_row("a", "你好", "CN")], "unexpected TAG"),
    ([_row("a", "<laugh>", "<CN>")], "no utterances"),
])
def test_load_manifest_rejects_bad_input(tmp_path, rows, message):
    manifest = _write_manifest(tmp_path / "m.csv", rows)
    with pytest.raises(ValueError, match=message):
        load_manifest_records(manifest)


def test_load_manifest_requires_core_columns(tmp_path):
    manifest = _write_manifest(tmp_path / "m.csv", [{"id": "a", "text": "你好"}],
                               fields=["id", "text"])
    with pytest.raises(ValueError, match="missing columns"):
        load_manifest_records(manifest)


# ---- subsets and OOV ----------------------------------------------------------------------

def test_subset_mer_excludes_name_and_overlap_rows():
    rows = [_row("a", "", "<CN>"), _row("b", "", "<CN>", name=1),
            _row("c", "", "<MIX>", overlap=1), _row("d", "", "<EN>")]
    rows = [{k: str(v) for k, v in row.items()} for row in rows]
    refs = ["你好", "我是<name>", "那个 project", "hello world"]
    hyps = ["你好", "我是LANCE", "那 project", "hello word"]
    subset = manifest_subset_mers(refs, hyps, rows)
    assert subset["unflagged_utterances"] == 2
    assert subset["flagged_utterances"] == 2
    unflagged = subset["unflagged"]
    assert unflagged["ALL"]["n_utts"] == 2
    assert unflagged["<CN>"]["mer"] == 0.0
    assert unflagged["<EN>"]["mer"] == 0.5          # WORLD -> WORD
    assert "<MIX>" not in unflagged


def test_subset_mer_is_empty_without_flag_columns():
    assert manifest_subset_mers(["你好"], ["你好"], [{"id": "a", "TAG": "<CN>"}]) == {}


def test_reference_oov_stats_counts_characters_missing_from_vocab(tmp_path):
    manifest = _write_manifest(tmp_path / "m.csv", [_row("a", "你好 OK", "<MIX>")])
    records, _, _ = load_manifest_records(manifest)
    stats = reference_oov_stats(records, {"你": 1, "O": 2, "K": 3, "|": 0})
    assert stats["reference_chars"] == 4             # 你 好 O K
    assert stats["oov_chars"] == 1 and stats["oov_types"] == 1
    assert stats["most_common_oov"] == [("好", 1)]


# ---- end to end with a tiny random model --------------------------------------------------

def test_evaluate_manifest_end_to_end_on_cpu(tmp_path):
    fixture = build_synthetic_fixture(tmp_path / "root", n_train=2, n_dev=1, n_test=1)
    tiny = build_tiny_wav2vec2(tmp_path / "tiny")
    processor = build_processor(fixture / "processed" / "vocab.json", str(tiny))
    model = Wav2Vec2ForCTC.from_pretrained(
        tiny, vocab_size=len(processor.tokenizer),
        pad_token_id=processor.tokenizer.pad_token_id, ignore_mismatched_sizes=True,
    )
    checkpoint = save_checkpoint(tmp_path / "run", "best", model, processor)

    ours = tmp_path / "ours"
    for uid in ("OURS_S03_0001", "OURS_S03_0002", "OURS_S03_0003"):
        _write_wav(ours / "audio" / f"{uid}.wav")
    manifest = _write_manifest(ours / "test_manifest.csv", [
        _row("OURS_S03_0001", "我大概不回国了", "<CN>"),
        _row("OURS_S03_0002", "<name> 你有 project 吗", "<MIX>", name=1),
        _row("OURS_S03_0003", "What about <name>", "<EN>", name=1),
        _row("OURS_S03_0004", "<laugh>", "<CN>"),               # skipped, has no wav
    ])

    out = tmp_path / "eval"
    result = evaluate_manifest(checkpoint, manifest, device_selection="cpu",
                               mixed_precision="fp32", batch_size=2, output_dir=out)

    assert result["n_utterances"] == 3
    assert result["skipped_empty_references"] == 1
    assert set(result["groups"]) == {"ALL", "<CN>", "<MIX>", "<EN>"}
    assert result["groups"]["ALL"]["n_utts"] == 3
    assert result["subsets"]["unflagged_utterances"] == 1
    assert result["reference_oov"]["reference_chars"] > 0
    assert "references" not in result and "hypotheses" not in result

    saved = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert saved["mer"] == pytest.approx(result["mer"])
    with (out / "predictions.csv").open(encoding="utf-8") as source:
        predictions = list(csv.DictReader(source))
    assert [p["id"] for p in predictions] == ["OURS_S03_0001", "OURS_S03_0002", "OURS_S03_0003"]
    assert predictions[1]["has_name"] == "1"
    assert predictions[0]["reference_normalized"] == "我 大 概 不 回 国 了"


def test_evaluate_manifest_reports_missing_audio(tmp_path):
    fixture = build_synthetic_fixture(tmp_path / "root", n_train=2, n_dev=1, n_test=1)
    tiny = build_tiny_wav2vec2(tmp_path / "tiny")
    processor = build_processor(fixture / "processed" / "vocab.json", str(tiny))
    model = Wav2Vec2ForCTC.from_pretrained(
        tiny, vocab_size=len(processor.tokenizer),
        pad_token_id=processor.tokenizer.pad_token_id, ignore_mismatched_sizes=True,
    )
    checkpoint = save_checkpoint(tmp_path / "run", "best", model, processor)
    manifest = _write_manifest(tmp_path / "m.csv", [_row("a", "你好", "<CN>")])
    with pytest.raises(FileNotFoundError, match="1 audio files"):
        evaluate_manifest(checkpoint, manifest, device_selection="cpu", mixed_precision="fp32")
