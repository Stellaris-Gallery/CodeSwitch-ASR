"""Condition B (public_train_noisy + ours_train) on synthetic fixtures only.

No private audio, transcripts or GPU: the "ESP32" recordings here are generated tones in a
temporary folder laid out like recordings/ours/ from scripts/prepare_ours.py.
"""

import csv
import json
import shutil
import wave
from pathlib import Path

import numpy as np
import pytest
import yaml

from codeswitch_asr import finetune
from codeswitch_asr.ctc_debug import build_synthetic_fixture, build_tiny_wav2vec2, synthetic_split_counts
from codeswitch_asr.data import CSDialogueCTCDataset, build_processor, load_train_manifest, load_vocab
from codeswitch_asr.private_data import (
    PrivateDataError,
    PrivateDataSettings,
    ctc_output_frames,
    load_private_train_records,
    summary_for_logging,
)

REPO = Path(__file__).parents[1]
FIELDS = ["id", "audio_path", "text", "TAG", "speaker", "split", "duration",
          "session", "segment_id", "start", "end", "has_overlap", "has_name"]
OOV_CHAR = "龘"            # far outside the synthetic vocabulary's CJK range


# ---- fixtures ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def public(tmp_path_factory):
    base = tmp_path_factory.mktemp("public")
    root = build_synthetic_fixture(base / "root")
    model_dir = build_tiny_wav2vec2(base / "tiny", hidden_size=64)
    vocab = load_vocab(root / "processed" / "vocab.json")
    return {"root": root, "model_dir": model_dir, "vocab": vocab}


def _wav(path: Path, seconds: float, *, seed: int = 0, rate: int = 16_000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    t = np.arange(int(rate * seconds)) / rate
    audio = 0.2 * np.sin(2 * np.pi * (200 + 40 * seed) * t) + 0.01 * rng.standard_normal(t.size)
    with wave.open(str(path), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(rate)
        target.writeframes((audio * 32767).astype("<i2").tobytes())


def _row(uid, text, *, session, split, tag="<CN>"):
    return {"id": uid, "audio_path": f"audio/{uid}.wav", "text": text, "TAG": tag,
            "speaker": f"ours_s{session:02d}", "split": split, "duration": "1.000",
            "session": str(session), "segment_id": uid[-4:], "start": "0", "end": "1",
            "has_overlap": "0", "has_name": "0"}


def _write_manifest(path: Path, rows: list[dict], fields=FIELDS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _private_repo(tmp_path: Path, vocab: dict[str, int], *, extra_train=(), test_rows=None) -> Path:
    """tmp/repo with configs/data.yaml, recordings/ours/{train,test}_manifest.csv, room tone."""
    repo = tmp_path / "repo"
    ours = repo / "recordings" / "ours"
    cjk = [ch for ch in vocab if "一" <= ch <= "鿿"][:12]
    good = "".join(cjk[:3])
    train_rows = [
        _row("OURS_S01_0001", good, session=1, split="train"),
        _row("OURS_S01_0002", "".join(cjk[3:5]) + " OK", session=1, split="train", tag="<MIX>"),
        _row("OURS_S02_0001", "".join(cjk[5:8]), session=2, split="train"),
        _row("OURS_S02_0002", "<laugh>", session=2, split="train"),                    # empty_target
        _row("OURS_S02_0003", good + "**", session=2, split="train"),                  # unintelligible
        _row("OURS_S02_0004", good + OOV_CHAR, session=2, split="train"),              # oov
        _row("OURS_S02_0005", "".join(cjk) * 3, session=2, split="train"),             # ctc_infeasible
        *extra_train,
    ]
    for i, row in enumerate(train_rows):
        seconds = 0.08 if row["id"] == "OURS_S02_0005" else 1.0
        _wav(ours / row["audio_path"], seconds, seed=i)
    if test_rows is None:
        test_rows = [_row("OURS_S03_0001", good, session=3, split="test"),
                     _row("OURS_S04_0001", good, session=4, split="test")]
    for i, row in enumerate(test_rows):
        if not (ours / row["audio_path"]).exists():
            _wav(ours / row["audio_path"], 1.0, seed=100 + i)
    _write_manifest(ours / "train_manifest.csv", train_rows)
    _write_manifest(ours / "test_manifest.csv", test_rows)
    for name in ("session01_train_roomtone1", "session03_test_roomtone1"):
        _wav(repo / "recordings" / "room_tone" / f"{name}.wav", 2.0, seed=7)

    data_config = yaml.safe_load((REPO / "configs" / "data.yaml").read_text(encoding="utf-8"))
    data_config["augment"]["rir_count"] = 2                     # keep the test fast
    (repo / "configs").mkdir(parents=True, exist_ok=True)
    (repo / "configs" / "data.yaml").write_text(yaml.safe_dump(data_config, allow_unicode=True), encoding="utf-8")
    return repo


def _settings(repo: Path) -> PrivateDataSettings:
    data_config = yaml.safe_load((repo / "configs" / "data.yaml").read_text(encoding="utf-8"))
    return PrivateDataSettings.from_config(data_config["ours"], base_dir=repo)


def _b_config(public, repo, tmp_path, **overrides):
    config = finetune.load_yaml_config(REPO / "configs" / "ft_cs_dialogue_noise_ours.yaml")
    config.update({
        "base_model": str(public["model_dir"]),
        "data_config": str(repo / "configs" / "data.yaml"),
        "output_dir": str(tmp_path / "out"),
        "_disable_wandb": True,
        "checkpoint_save_interval_epochs": 1000,
        "mixed_precision": "fp32",
    })
    config.update(overrides)
    return config


# ---- configuration ----------------------------------------------------------------------

def test_project_data_config_points_b_at_train_sessions_only():
    ours = yaml.safe_load((REPO / "configs" / "data.yaml").read_text(encoding="utf-8"))["ours"]
    settings = PrivateDataSettings.from_config(ours, base_dir=REPO)
    assert settings.train_manifest == REPO / "recordings" / "ours" / "train_manifest.csv"
    assert settings.test_manifest == REPO / "recordings" / "ours" / "test_manifest.csv"
    assert settings.train_sessions == (1, 2) and settings.test_sessions == (3, 4)


def test_b_config_keeps_a_noise_hyperparameters():
    noise = yaml.safe_load((REPO / "configs" / "ft_cs_dialogue_noise.yaml").read_text())
    b = yaml.safe_load((REPO / "configs" / "ft_cs_dialogue_noise_ours.yaml").read_text())
    ignore = {"run_name", "output_dir", "train_sets", "wandb"}
    assert {k: v for k, v in b.items() if k not in ignore} == {k: v for k, v in noise.items() if k not in ignore}
    assert b["train_sets"] == ["public_train_noisy", "ours_train"]
    assert b["base_model"] == "facebook/wav2vec2-xls-r-300m" and b["require_fresh_checkpoint"] is True
    assert b["wandb"]["group"] == "condition-comparison" and b["wandb"]["tags"] == ["B"]


@pytest.mark.parametrize("ours, message", [
    ({}, "no `ours:` block"),
    ({"train_manifest": "a.csv"}, "missing"),
    ({"train_manifest": "a", "test_manifest": "b", "train_conversations": [1, 3],
      "test_conversations": [3, 4]}, "both train and test"),
    ({"train_manifest": "a", "test_manifest": "b", "train_conversations": [],
      "test_conversations": [3]}, "non-empty"),
])
def test_bad_ours_config_is_rejected(tmp_path, ours, message):
    with pytest.raises(PrivateDataError, match=message):
        PrivateDataSettings.from_config(ours, base_dir=tmp_path)


def test_ctc_output_frames_matches_wav2vec2():
    assert ctc_output_frames(16_000) == 49          # 1 s of audio -> 49 frames (20 ms stride)
    assert ctc_output_frames(400) == 1
    assert ctc_output_frames(100) == 0


# ---- eligibility, OOV and CTC feasibility -------------------------------------------------

def test_private_records_are_filtered_with_reasons(tmp_path, public):
    repo = _private_repo(tmp_path, public["vocab"])
    records, report = load_private_train_records(_settings(repo), public["vocab"])
    assert [r.id for r in records] == ["OURS_S01_0001", "OURS_S01_0002", "OURS_S02_0001"]
    assert report["rows_before_filtering"] == 7 and report["rows_after_filtering"] == 3
    assert report["excluded_ids"] == {
        "empty_target": ["OURS_S02_0002"], "unintelligible": ["OURS_S02_0003"],
        "oov": ["OURS_S02_0004"], "ctc_infeasible": ["OURS_S02_0005"],
    }
    assert report["oov"]["top_characters"] == [(OOV_CHAR, 1)]
    assert report["ctc_feasibility"]["min_frame_slack_kept"] >= 0
    assert report["kept_by_session"] == {"1": 2, "2": 1}
    assert all(r.split == "train" and r.audio_path.is_absolute() for r in records)
    assert records[1].ctc_text.endswith("|OK")


def test_report_and_log_summary_hold_no_transcripts(tmp_path, public):
    repo = _private_repo(tmp_path, public["vocab"])
    records, report = load_private_train_records(_settings(repo), public["vocab"])
    dumped = json.dumps(report, ensure_ascii=False) + json.dumps(summary_for_logging(report))
    for record in records:
        assert record.text not in dumped
    assert "OURS_S" not in json.dumps(summary_for_logging(report))     # counts only


def test_all_private_rows_ineligible_is_an_error(tmp_path, public):
    """A duration limit shorter than every clip leaves nothing: stop, never train on 0 rows."""
    repo = _private_repo(tmp_path, public["vocab"])
    with pytest.raises(PrivateDataError, match="No eligible"):
        load_private_train_records(_settings(repo), public["vocab"], max_duration_seconds=0.5)


# ---- missing / empty / malformed inputs ---------------------------------------------------

def test_missing_train_manifest(tmp_path, public):
    repo = _private_repo(tmp_path, public["vocab"])
    (repo / "recordings" / "ours" / "train_manifest.csv").unlink()
    with pytest.raises(PrivateDataError, match="manifest not found"):
        load_private_train_records(_settings(repo), public["vocab"])


def test_missing_test_manifest_blocks_training(tmp_path, public):
    repo = _private_repo(tmp_path, public["vocab"])
    (repo / "recordings" / "ours" / "test_manifest.csv").unlink()
    with pytest.raises(PrivateDataError, match="private test manifest not found"):
        load_private_train_records(_settings(repo), public["vocab"])


def test_empty_manifest(tmp_path, public):
    repo = _private_repo(tmp_path, public["vocab"])
    _write_manifest(repo / "recordings" / "ours" / "train_manifest.csv", [])
    with pytest.raises(PrivateDataError, match="empty"):
        load_private_train_records(_settings(repo), public["vocab"])


def test_manifest_without_session_column(tmp_path, public):
    repo = _private_repo(tmp_path, public["vocab"])
    path = repo / "recordings" / "ours" / "train_manifest.csv"
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    _write_manifest(path, rows, fields=[f for f in FIELDS if f != "session"])
    with pytest.raises(PrivateDataError, match="missing columns"):
        load_private_train_records(_settings(repo), public["vocab"])


def test_missing_private_audio(tmp_path, public):
    repo = _private_repo(tmp_path, public["vocab"])
    (repo / "recordings" / "ours" / "audio" / "OURS_S01_0002.wav").unlink()
    with pytest.raises(PrivateDataError, match="Missing private training audio"):
        load_private_train_records(_settings(repo), public["vocab"])


def test_wrong_sample_rate(tmp_path, public):
    repo = _private_repo(tmp_path, public["vocab"])
    _wav(repo / "recordings" / "ours" / "audio" / "OURS_S01_0001.wav", 1.0, rate=8_000)
    with pytest.raises(PrivateDataError, match="16000-Hz"):
        load_private_train_records(_settings(repo), public["vocab"])


# ---- train / test isolation ---------------------------------------------------------------

def test_test_split_row_in_training_manifest_is_rejected(tmp_path, public):
    repo = _private_repo(tmp_path, public["vocab"],
                         extra_train=[_row("OURS_S02_0099", "一", session=2, split="test")])
    with pytest.raises(PrivateDataError, match="not split=train"):
        load_private_train_records(_settings(repo), public["vocab"])


def test_test_session_in_training_manifest_is_rejected(tmp_path, public):
    repo = _private_repo(tmp_path, public["vocab"],
                         extra_train=[_row("OURS_S03_0099", "一", session=3, split="train")])
    with pytest.raises(PrivateDataError, match="not training sessions"):
        load_private_train_records(_settings(repo), public["vocab"])


def test_shared_utterance_id_is_rejected(tmp_path, public):
    test_rows = [_row("OURS_S01_0001", "一", session=3, split="test")]
    test_rows[0]["audio_path"] = "audio/other.wav"
    repo = _private_repo(tmp_path, public["vocab"], test_rows=test_rows)
    with pytest.raises(PrivateDataError, match="utterance ids in both"):
        load_private_train_records(_settings(repo), public["vocab"])


def test_shared_audio_path_is_rejected(tmp_path, public):
    test_rows = [_row("OURS_S03_0001", "一", session=3, split="test")]
    test_rows[0]["audio_path"] = "audio/OURS_S01_0001.wav"
    repo = _private_repo(tmp_path, public["vocab"], test_rows=test_rows)
    with pytest.raises(PrivateDataError, match="audio files referenced by both"):
        load_private_train_records(_settings(repo), public["vocab"])


def test_identical_audio_content_is_rejected(tmp_path, public):
    repo = _private_repo(tmp_path, public["vocab"])
    audio = repo / "recordings" / "ours" / "audio"
    shutil.copy(audio / "OURS_S01_0001.wav", audio / "OURS_S03_0001.wav")   # same bytes, new name
    with pytest.raises(PrivateDataError, match="SHA-256"):
        load_private_train_records(_settings(repo), public["vocab"])


# ---- held-out side fails closed (PR #23 review) ---------------------------------------------

def test_missing_test_wav_is_rejected_not_skipped(tmp_path, public):
    repo = _private_repo(tmp_path, public["vocab"])
    (repo / "recordings" / "ours" / "audio" / "OURS_S04_0001.wav").unlink()
    with pytest.raises(PrivateDataError, match="Missing held-out test audio for 1 files"):
        load_private_train_records(_settings(repo), public["vocab"])


def test_test_audio_path_that_is_not_a_file_is_rejected(tmp_path, public):
    repo = _private_repo(tmp_path, public["vocab"])
    audio = repo / "recordings" / "ours" / "audio" / "OURS_S03_0001.wav"
    audio.unlink()
    audio.mkdir()
    with pytest.raises(PrivateDataError, match="Missing held-out test audio"):
        load_private_train_records(_settings(repo), public["vocab"])


@pytest.mark.parametrize("field, value, message", [
    ("split", "train", "test-manifest rows are not split=test"),
    ("split", "", "test-manifest rows are not split=test"),
    ("session", "5", r"test manifest contains sessions \[5\] that are not test sessions"),
])
def test_malformed_test_split_or_session_is_rejected(tmp_path, public, field, value, message):
    good = _row("OURS_S03_0001", "一", session=3, split="test")
    bad = _row("OURS_S04_0001", "一", session=4, split="test")
    bad[field] = value
    extra = _row("OURS_S04_0002", "一", session=4, split="test")      # keeps session 4 covered
    repo = _private_repo(tmp_path, public["vocab"], test_rows=[good, bad, extra])
    with pytest.raises(PrivateDataError, match=message):
        load_private_train_records(_settings(repo), public["vocab"])


def test_duplicate_test_ids_are_rejected(tmp_path, public):
    first = _row("OURS_S03_0001", "一", session=3, split="test")
    second = _row("OURS_S03_0001", "一", session=3, split="test")
    second["audio_path"] = "audio/OURS_S03_0001_copy.wav"
    repo = _private_repo(tmp_path, public["vocab"],
                         test_rows=[first, second, _row("OURS_S04_0001", "一", session=4, split="test")])
    with pytest.raises(PrivateDataError, match="duplicate utterance ids in the test manifest"):
        load_private_train_records(_settings(repo), public["vocab"])


def test_incomplete_test_session_coverage_is_rejected(tmp_path, public):
    repo = _private_repo(tmp_path, public["vocab"],
                         test_rows=[_row("OURS_S03_0001", "一", session=3, split="test")])
    with pytest.raises(PrivateDataError, match=r"no rows for configured test sessions \[4\]"):
        load_private_train_records(_settings(repo), public["vocab"])


def test_incomplete_train_session_coverage_is_rejected(tmp_path, public):
    repo = _private_repo(tmp_path, public["vocab"])
    path = repo / "recordings" / "ours" / "train_manifest.csv"
    rows = [r for r in csv.DictReader(path.open(encoding="utf-8-sig")) if r["session"] == "1"]
    _write_manifest(path, rows)
    with pytest.raises(PrivateDataError, match=r"no rows for configured training sessions \[2\]"):
        load_private_train_records(_settings(repo), public["vocab"])


def test_isolation_reports_rows_files_and_unique_hashes_separately(tmp_path, public):
    test_rows = [_row("OURS_S03_0001", "一", session=3, split="test"),
                 _row("OURS_S04_0001", "一", session=4, split="test"),
                 _row("OURS_S04_0002", "一", session=4, split="test")]
    repo = _private_repo(tmp_path, public["vocab"], test_rows=test_rows)
    audio = repo / "recordings" / "ours" / "audio"
    shutil.copy(audio / "OURS_S04_0001.wav", audio / "OURS_S04_0002.wav")    # same content, 2 files
    _, report = load_private_train_records(_settings(repo), public["vocab"])
    isolation = report["isolation"]
    assert isolation["train_rows"] == 7 and isolation["test_rows"] == 3
    assert isolation["test_audio_files_hashed"] == 3
    assert isolation["test_unique_audio_sha256"] == 2
    assert isolation["train_audio_files_hashed"] == 7
    assert isolation["missing_audio_files"] == 0 and isolation["audio_sha256_overlap"] == 0


def test_test_session_room_tone_is_never_used(tmp_path):
    from codeswitch_asr.augment import AugmentSettings, load_room_tone

    folder = tmp_path / "rt"
    _wav(folder / "session03_test_roomtone1.wav", 1.0)
    with pytest.raises(ValueError, match="test-session room tone"):
        load_room_tone(AugmentSettings(room_tone_dir=folder, room_tone_glob="*roomtone*.wav"))


# ---- augmentation scope -------------------------------------------------------------------

def test_private_audio_is_never_augmented(tmp_path, public):
    repo = _private_repo(tmp_path, public["vocab"])
    private, _ = load_private_train_records(_settings(repo), public["vocab"])
    with synthetic_split_counts(public["root"]):
        public_records = load_train_manifest(public["root"])[:2]
    processor = build_processor(public["root"] / "processed" / "vocab.json", str(public["model_dir"]))
    seen = []

    def silence(audio):
        seen.append(len(audio))
        return np.zeros_like(audio)

    records = public_records + private
    dataset = CSDialogueCTCDataset(records, processor, augment=silence,
                                   no_augment_ids={r.id for r in private})
    clean = CSDialogueCTCDataset(records, processor)
    for i, record in enumerate(records):
        changed = not np.allclose(dataset[i]["input_values"], clean[i]["input_values"])
        assert changed == (record.id not in {r.id for r in private}), record.id
    assert len(seen) == len(public_records)


# ---- training entry point -------------------------------------------------------------------

def test_b_dry_run_reports_counts_and_safeguards(tmp_path, public, capsys):
    repo = _private_repo(tmp_path, public["vocab"])
    config = _b_config(public, repo, tmp_path)
    with synthetic_split_counts(public["root"]):
        plan = finetune.train(config, dataset_root=public["root"], dry_run=True, device_selection="cpu")
    with synthetic_split_counts(public["root"]):
        n_public = len(load_train_manifest(public["root"]))
    assert plan["public_train_samples"] == n_public
    assert plan["private_train"]["rows_before_filtering"] == 7
    assert plan["private_train"]["rows_after_filtering"] == 3
    assert plan["combined_train_samples"] == plan["public_train_samples"] + 3
    assert plan["private_train"]["isolation"]["audio_sha256_overlap"] == 0
    assert "private ESP32 audio never augmented (3 utterances)" in plan["augmentation_scope"]
    assert plan["checkpoint_initialization"].startswith("fresh pretrained")
    assert plan["model_selection"].startswith("full public dev MER")
    assert "never loaded for training" in plan["own_test_usage"]
    isolation = plan["private_train"]["isolation"]
    assert isolation["test_rows"] == 2 and isolation["test_audio_files_hashed"] == 2
    assert isolation["expected_test_sessions"] == [3, 4] and isolation["test_sessions"] == [3, 4]
    preflight = plan["train_augmentation_preflight"]
    assert preflight["room_tone"]["room_tone_files"] == 1
    assert preflight["room_tone"]["room_tone_sessions"] == [1]
    assert preflight["room_tone"]["test_session_files"] == 0
    assert "skipped in dry run" in preflight["rir_simulation"]
    assert not (tmp_path / "out").exists()                                  # dry run writes nothing


@pytest.mark.parametrize("config_name", ["ft_cs_dialogue_validated.yaml", "ft_cs_dialogue_noise.yaml"])
def test_a_and_a_noise_dry_runs_have_no_private_data(tmp_path, public, config_name):
    repo = _private_repo(tmp_path, public["vocab"])
    config = finetune.load_yaml_config(REPO / "configs" / config_name)
    config.update({"base_model": str(public["model_dir"]), "data_config": str(repo / "configs" / "data.yaml"),
                   "output_dir": str(tmp_path / "out"), "_disable_wandb": True})
    with synthetic_split_counts(public["root"]):
        plan = finetune.train(config, dataset_root=public["root"], dry_run=True, device_selection="cpu")
    assert plan["private_train"] is None and plan["own_test_usage"] is None
    assert plan["combined_train_samples"] == plan["public_train_samples"] == plan["train_samples"]


def test_b_trains_end_to_end_on_cpu(tmp_path, public, capsys):
    repo = _private_repo(tmp_path, public["vocab"])
    config = _b_config(public, repo, tmp_path, epochs=1, batch_size=4,
                       gradient_accumulation_steps=1, dev_subset_samples=2)
    with synthetic_split_counts(public["root"]):
        result = finetune.train(config, dataset_root=public["root"], device_selection="cpu")
    out = capsys.readouterr().out
    assert "augmentation_scope=public training audio only" in out
    assert '"rows_after_filtering": 3' in out
    report = json.loads((tmp_path / "out" / "private_train_report.json").read_text(encoding="utf-8"))
    assert report["rows_after_filtering"] == 3
    assert (tmp_path / "out" / "best").is_dir()
    assert result is not None


# ---- dry run is an honest, write-free preflight (PR #23 review) ----------------------------

def _break_no_room_tone(repo):
    shutil.rmtree(repo / "recordings" / "room_tone")


def _break_test_session_glob(repo):
    path = repo / "configs" / "data.yaml"
    data_config = yaml.safe_load(path.read_text(encoding="utf-8"))
    data_config["augment"]["room_tone_glob"] = "*roomtone*.wav"
    path.write_text(yaml.safe_dump(data_config, allow_unicode=True), encoding="utf-8")


def _break_empty_room_tone(repo):
    _wav(repo / "recordings" / "room_tone" / "session01_train_roomtone1.wav", 0.0)


def _break_non_training_session(repo):
    _wav(repo / "recordings" / "room_tone" / "session05_train_roomtone1.wav", 1.0)


def _break_unknown_provenance(repo):
    _wav(repo / "recordings" / "room_tone" / "phone_train_roomtone1.wav", 1.0)


ROOM_TONE_BREAKS = [
    (_break_no_room_tone, FileNotFoundError, "No room-tone WAVs"),
    (_break_test_session_glob, ValueError, "test-session room tone"),
    (_break_empty_room_tone, ValueError, "Empty room-tone file"),
    (_break_non_training_session, ValueError, r"sessions \[5\], which are not training sessions"),
    (_break_unknown_provenance, ValueError, "unknown provenance"),
]


@pytest.mark.parametrize("config_name", ["ft_cs_dialogue_noise_ours.yaml", "ft_cs_dialogue_noise.yaml"])
@pytest.mark.parametrize("break_room_tone, error, message", ROOM_TONE_BREAKS)
def test_dry_run_fails_like_training_on_bad_room_tone(tmp_path, public, config_name,
                                                      break_room_tone, error, message):
    """B and A-noise dry runs reject the same room-tone problems as the real loader."""
    repo = _private_repo(tmp_path, public["vocab"])
    break_room_tone(repo)
    config = _b_config(public, repo, tmp_path)
    if config_name != "ft_cs_dialogue_noise_ours.yaml":
        config.update({k: v for k, v in finetune.load_yaml_config(REPO / "configs" / config_name).items()
                       if k in ("train_sets", "run_name")})
    with synthetic_split_counts(public["root"]):
        with pytest.raises(error, match=message):
            finetune.train(config, dataset_root=public["root"], dry_run=True, device_selection="cpu")
    data_config = yaml.safe_load((repo / "configs" / "data.yaml").read_text(encoding="utf-8"))
    with pytest.raises(error, match=message):                          # the real loader agrees
        finetune.build_train_augmenter(config, data_config, repo / "configs" / "data.yaml")
    assert not (tmp_path / "out").exists()


def test_dry_run_with_duration_exclusions_writes_no_files(tmp_path, public):
    repo = _private_repo(tmp_path, public["vocab"])
    config = _b_config(public, repo, tmp_path, max_train_duration_seconds=1.5)
    with synthetic_split_counts(public["root"]):
        plan = finetune.train(config, dataset_root=public["root"], dry_run=True, device_selection="cpu")
    assert plan["excluded_train_duration"] > 0                     # the branch that used to write JSON
    assert "not created by the dry run" in plan["output_dir"]
    assert not (tmp_path / "out").exists()


def test_real_run_still_writes_duration_exclusions(tmp_path, public):
    repo = _private_repo(tmp_path, public["vocab"])
    config = _b_config(public, repo, tmp_path, max_train_duration_seconds=1.5, epochs=1, batch_size=4,
                       gradient_accumulation_steps=1, dev_subset_samples=2)
    with synthetic_split_counts(public["root"]):
        finetune.train(config, dataset_root=public["root"], device_selection="cpu")
    exclusions = json.loads((tmp_path / "out" / "train_exclusions.json").read_text(encoding="utf-8"))
    assert exclusions["excluded_count"] > 0
    assert (tmp_path / "out" / "private_train_report.json").is_file()
