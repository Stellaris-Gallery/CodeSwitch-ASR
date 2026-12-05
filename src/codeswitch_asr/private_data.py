"""Condition B: our consented ESP32 TRAINING conversations as extra CTC training data.

Only `recordings/ours/train_manifest.csv` (written by scripts/prepare_ours.py; sessions 1-2)
is ever read for training. The test manifest (sessions 3-4) is read only to PROVE that
nothing overlaps; its audio, transcripts and labels never enter training.

Policy (documented in the PR and in docs):
- Train/test isolation is a hard error, never a filter: a training row that is not
  split=train, whose session is not a training session, or that shares a session,
  utterance id, audio path or audio content (SHA-256) with the test manifest stops the run.
- Missing / empty / malformed inputs are hard errors (no silent fallback).
- Individual utterances that cannot be trained on are EXCLUDED and reported with a reason:
    empty_target     no MER tokens after normalization (e.g. only <laugh>)
    unintelligible   contains the "**" marker (same rule as public training data)
    oov              a character not in the train-only CTC vocabulary (the vocabulary is
                     never expanded, and targets are never mapped to [UNK] for training)
    ctc_infeasible   the target needs more CTC frames than the audio produces
    duration         longer than max_train_duration_seconds, when the config sets one
- No oversampling or weighting: every eligible private utterance appears once per epoch,
  exactly like a public one.
- Private audio is never augmented (see CSDialogueCTCDataset(no_augment_ids=...)).
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import soundfile as sf

from codeswitch_asr.data import (
    SAMPLE_RATE,
    ASRRecord,
    apply_delimiter_policy,
    ctc_text_from_transcript,
)
from codeswitch_asr.normalize import has_unintelligible

REQUIRED_COLUMNS = ("id", "audio_path", "text", "TAG", "split", "session")
ALLOWED_TAGS = ("<CN>", "<EN>", "<MIX>")
EXCLUSION_REASONS = ("empty_target", "unintelligible", "oov", "ctc_infeasible", "duration")

# wav2vec2 / XLS-R feature encoder (used only if the model config cannot be read).
DEFAULT_CONV_KERNEL = (10, 3, 3, 3, 3, 2, 2)
DEFAULT_CONV_STRIDE = (5, 2, 2, 2, 2, 2, 2)


class PrivateDataError(ValueError):
    """Missing, malformed, or leaking private data. Always stops the run."""


@dataclass(frozen=True)
class PrivateDataSettings:
    train_manifest: Path
    test_manifest: Path
    train_sessions: tuple[int, ...]
    test_sessions: tuple[int, ...]

    @classmethod
    def from_config(cls, ours: dict[str, Any], *, base_dir: Path) -> "PrivateDataSettings":
        """Read the `ours:` block of configs/data.yaml; relative paths are resolved
        against base_dir (the repository root)."""
        if not ours:
            raise PrivateDataError("configs/data.yaml has no `ours:` block")
        missing = [key for key in ("train_manifest", "test_manifest",
                                   "train_conversations", "test_conversations")
                   if key not in ours]
        if missing:
            raise PrivateDataError(f"`ours:` block is missing {missing}")

        def resolve(value: str) -> Path:
            path = Path(str(value))
            return path if path.is_absolute() else base_dir / path

        train_sessions = tuple(int(s) for s in ours["train_conversations"])
        test_sessions = tuple(int(s) for s in ours["test_conversations"])
        if not train_sessions or not test_sessions:
            raise PrivateDataError("ours.train_conversations and ours.test_conversations must be non-empty")
        if set(train_sessions) & set(test_sessions):
            raise PrivateDataError(
                f"Sessions listed as both train and test: {sorted(set(train_sessions) & set(test_sessions))}"
            )
        return cls(resolve(ours["train_manifest"]), resolve(ours["test_manifest"]),
                   train_sessions, test_sessions)


def ctc_output_frames(num_samples: int, conv_kernel=DEFAULT_CONV_KERNEL,
                      conv_stride=DEFAULT_CONV_STRIDE) -> int:
    """Number of CTC output frames the wav2vec2 feature encoder produces for a clip."""
    length = int(num_samples)
    for kernel, stride in zip(conv_kernel, conv_stride):
        length = (length - int(kernel)) // int(stride) + 1
        if length <= 0:
            return 0
    return length


def ctc_min_frames(label_ids: list[int]) -> int:
    """Frames CTC needs: one per label plus a blank between identical neighbours."""
    repeats = sum(1 for a, b in zip(label_ids, label_ids[1:]) if a == b)
    return len(label_ids) + repeats


def conv_geometry(base_model: str) -> tuple[tuple[int, ...], tuple[int, ...], str]:
    """(kernels, strides, source) of the model's feature encoder."""
    try:
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(base_model)
        return tuple(config.conv_kernel), tuple(config.conv_stride), f"{base_model} config"
    except Exception as exc:  # offline machine without a cached config
        return DEFAULT_CONV_KERNEL, DEFAULT_CONV_STRIDE, f"wav2vec2 defaults ({type(exc).__name__})"


def _read_manifest(path: Path, *, role: str) -> list[dict[str, str]]:
    if not path.is_file():
        raise PrivateDataError(
            f"{role} manifest not found: {path}. Generate it with scripts/prepare_ours.py "
            "or copy recordings/ours/ to this machine."
        )
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        missing = set(REQUIRED_COLUMNS) - set(reader.fieldnames or [])
        if missing:
            raise PrivateDataError(f"{role} manifest {path} is missing columns {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise PrivateDataError(f"{role} manifest is empty: {path}")
    return rows


def _session(row: dict[str, str], role: str) -> int:
    try:
        return int(str(row["session"]).strip())
    except ValueError as exc:
        raise PrivateDataError(f"{role} row {row.get('id')!r} has no valid session: {row.get('session')!r}") from exc


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_isolation(train_rows, test_rows, settings: PrivateDataSettings) -> dict[str, Any]:
    """Raise PrivateDataError on any train/test leak; return what was checked."""
    problems: list[str] = []
    bad_split = [r["id"] for r in train_rows if str(r["split"]).strip() != "train"]
    if bad_split:
        problems.append(f"{len(bad_split)} training-manifest rows are not split=train, e.g. {bad_split[:3]}")
    train_sessions = {_session(r, "train") for r in train_rows}
    test_sessions = {_session(r, "test") for r in test_rows}
    wrong = sorted(train_sessions - set(settings.train_sessions))
    if wrong:
        problems.append(f"training manifest contains sessions {wrong} that are not training sessions "
                        f"{list(settings.train_sessions)}")
    shared_sessions = sorted(train_sessions & (test_sessions | set(settings.test_sessions)))
    if shared_sessions:
        problems.append(f"sessions in both train and test: {shared_sessions}")
    shared_ids = sorted({r["id"] for r in train_rows} & {r["id"] for r in test_rows})
    if shared_ids:
        problems.append(f"{len(shared_ids)} utterance ids in both manifests, e.g. {shared_ids[:3]}")
    train_paths = {(settings.train_manifest.parent / r["audio_path"]).resolve() for r in train_rows}
    test_paths = {(settings.test_manifest.parent / r["audio_path"]).resolve() for r in test_rows}
    shared_paths = sorted(str(p) for p in train_paths & test_paths)
    if shared_paths:
        problems.append(f"{len(shared_paths)} audio files referenced by both manifests")
    if problems:
        raise PrivateDataError("Train/test isolation failed: " + "; ".join(problems))
    # Content check: identical audio under different names.
    train_hashes = {_sha256(p) for p in train_paths if p.is_file()}
    test_hashes = {_sha256(p) for p in test_paths if p.is_file()}
    shared_hashes = train_hashes & test_hashes
    if shared_hashes:
        raise PrivateDataError(f"Train/test isolation failed: {len(shared_hashes)} identical audio files (SHA-256)")
    return {
        "train_sessions": sorted(train_sessions),
        "test_sessions": sorted(test_sessions),
        "session_overlap": 0, "utterance_id_overlap": 0,
        "audio_path_overlap": 0, "audio_sha256_overlap": 0,
        "train_audio_hashed": len(train_hashes), "test_audio_hashed": len(test_hashes),
        "non_train_split_rows": 0,
    }


def load_private_train_records(
    settings: PrivateDataSettings,
    vocab: dict[str, int],
    *,
    delimiter_policy: str = "all",
    conv_kernel=DEFAULT_CONV_KERNEL,
    conv_stride=DEFAULT_CONV_STRIDE,
    max_duration_seconds: float | None = None,
) -> tuple[list[ASRRecord], dict[str, Any]]:
    """Eligible private training records + an audit report (ids only, no transcripts)."""
    train_rows = _read_manifest(settings.train_manifest, role="private training")
    test_rows = _read_manifest(settings.test_manifest, role="private test")
    isolation = check_isolation(train_rows, test_rows, settings)

    seen: set[str] = set()
    kept: list[ASRRecord] = []
    excluded: dict[str, list[str]] = {reason: [] for reason in EXCLUSION_REASONS}
    oov_chars: dict[str, int] = {}
    min_slack: int | None = None
    sessions_kept: dict[int, int] = {}
    for row in train_rows:
        uid = row["id"]
        if uid in seen:
            raise PrivateDataError(f"Duplicate utterance id in training manifest: {uid}")
        seen.add(uid)
        if row["TAG"] not in ALLOWED_TAGS:
            raise PrivateDataError(f"Unexpected TAG {row['TAG']!r} for {uid}")
        audio_path = (settings.train_manifest.parent / row["audio_path"]).resolve()
        if not audio_path.is_file():
            raise PrivateDataError(f"Missing private training audio for {uid}: {audio_path}")
        info = sf.info(str(audio_path))
        if info.samplerate != SAMPLE_RATE or info.channels != 1:
            raise PrivateDataError(f"{uid}: expected mono {SAMPLE_RATE}-Hz audio, got "
                                   f"{info.channels} ch / {info.samplerate} Hz")
        if info.frames == 0:
            raise PrivateDataError(f"{uid}: empty audio file {audio_path}")

        text = row["text"]
        ctc_text = ctc_text_from_transcript(text)
        duration = info.frames / SAMPLE_RATE
        if not ctc_text:
            excluded["empty_target"].append(uid)
            continue
        if has_unintelligible(text):
            excluded["unintelligible"].append(uid)
            continue
        missing_chars = [ch for ch in ctc_text if ch not in vocab]
        if missing_chars:
            for ch in missing_chars:
                oov_chars[ch] = oov_chars.get(ch, 0) + 1
            excluded["oov"].append(uid)
            continue
        labels = [vocab[ch] for ch in apply_delimiter_policy(ctc_text, delimiter_policy)]
        frames = ctc_output_frames(info.frames, conv_kernel, conv_stride)
        slack = frames - ctc_min_frames(labels)
        if slack < 0:
            excluded["ctc_infeasible"].append(uid)
            continue
        if max_duration_seconds is not None and duration > max_duration_seconds:
            excluded["duration"].append(uid)
            continue
        min_slack = slack if min_slack is None else min(min_slack, slack)
        session = _session(row, "train")
        sessions_kept[session] = sessions_kept.get(session, 0) + 1
        kept.append(ASRRecord(
            id=uid, audio_path=audio_path, text=text, tag=row["TAG"],
            speaker=row.get("speaker") or f"ours_s{session:02d}", split="train",
            duration=duration, ctc_text=ctc_text,
        ))

    if not kept:
        raise PrivateDataError("No eligible private training utterances remain after filtering")
    total_chars = sum(len(r.ctc_text.replace("|", "")) for r in kept)
    report = {
        "train_manifest": str(settings.train_manifest),
        "rows_before_filtering": len(train_rows),
        "rows_after_filtering": len(kept),
        "excluded_counts": {k: len(v) for k, v in excluded.items()},
        "excluded_ids": {k: v for k, v in excluded.items() if v},
        "oov": {"utterances_excluded": len(excluded["oov"]),
                "characters": sum(oov_chars.values()),
                "top_characters": sorted(oov_chars.items(), key=lambda kv: -kv[1])[:20],
                "policy": "exclude utterance; vocabulary unchanged; no [UNK] targets"},
        "ctc_feasibility": {"infeasible_excluded": len(excluded["ctc_infeasible"]),
                            "min_frame_slack_kept": min_slack,
                            "delimiter_policy": delimiter_policy},
        "kept_by_session": {str(k): v for k, v in sorted(sessions_kept.items())},
        "kept_by_tag": {tag: sum(r.tag == tag for r in kept) for tag in ALLOWED_TAGS},
        "kept_minutes": round(sum(r.duration for r in kept) / 60, 2),
        "kept_target_characters": total_chars,
        "isolation": isolation,
        "weighting": "none (each eligible utterance once per epoch)",
    }
    return kept, report


def summary_for_logging(report: dict[str, Any]) -> dict[str, Any]:
    """Counts only (no ids, no paths) for stdout / W&B."""
    return {
        "rows_before_filtering": report["rows_before_filtering"],
        "rows_after_filtering": report["rows_after_filtering"],
        "excluded_counts": report["excluded_counts"],
        "oov_characters": report["oov"]["characters"],
        "kept_by_session": report["kept_by_session"],
        "kept_by_tag": report["kept_by_tag"],
        "kept_minutes": report["kept_minutes"],
        "min_frame_slack_kept": report["ctc_feasibility"]["min_frame_slack_kept"],
        "isolation_checks": "passed",
    }
