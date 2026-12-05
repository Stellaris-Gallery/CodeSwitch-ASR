"""XLS-R CTC fine-tuning entry point for CS-Dialogue."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from transformers import (
    Wav2Vec2ForCTC,
    Wav2Vec2Processor,
    get_cosine_schedule_with_warmup,
    get_constant_schedule,
    get_constant_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)

from codeswitch_asr.data import (
    ASRRecord,
    CSDialogueCTCDataset,
    CTCDataCollator,
    build_processor,
    ctc_text_from_transcript,
    load_official_eval_split,
    load_train_manifest,
    load_vocab,
)
from codeswitch_asr.private_data import (
    PrivateDataSettings,
    conv_geometry,
    load_private_train_records,
    summary_for_logging,
)
from codeswitch_asr.evaluate import (
    compute_mer_by_group,
    greedy_ctc_decode_with_stats,
)
from codeswitch_asr.normalize import normalize
from codeswitch_asr.wandb_tracking import (
    TIMING_SOURCE_LIVE,
    best_dev_summary,
    define_metric_axes,
    public_test_summary,
    resolve_target,
    timing_summary,
)


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load and minimally validate an experiment YAML file."""
    path = Path(path)
    with path.open(encoding="utf-8") as source:
        config = yaml.safe_load(source)
    if not isinstance(config, dict):
        raise ValueError(f"Config must be a YAML mapping: {path}")
    required = {"run_name", "data_config", "base_model", "head", "train_sets", "eval_sets"}
    missing = required - set(config)
    if missing:
        raise ValueError(f"Missing config fields: {sorted(missing)}")
    if config["head"].lower() != "ctc":
        raise ValueError("Only head: ctc is supported")
    if not config["train_sets"]:
        raise ValueError("train_sets must not be empty")
    validate_train_sets(config["train_sets"])
    return config


SUPPORTED_TRAIN_SETS = (
    ["public_train"],                       # condition A
    ["public_train_noisy"],                 # condition A-noise
    ["public_train_noisy", "ours_train"],   # condition B
)


def validate_train_sets(train_sets: list[str]) -> None:
    """Accept exactly the three experiment conditions: A, A-noise and B."""
    if list(train_sets) not in [list(item) for item in SUPPORTED_TRAIN_SETS]:
        raise ValueError(
            "This pipeline supports train_sets: [public_train] (A), [public_train_noisy] "
            f"(A-noise) or [public_train_noisy, ours_train] (B); got {train_sets}."
        )


def load_condition_b_private_records(
    config: dict[str, Any],
    data_config: dict[str, Any],
    data_config_path: Path,
    vocab_path: Path,
) -> tuple[list[ASRRecord], dict[str, Any]] | tuple[None, None]:
    """Eligible private training records + audit report for condition B, else (None, None).

    Reads only the private TRAINING manifest for training; the test manifest is used
    solely for the isolation checks in private_data.check_isolation.
    """
    if "ours_train" not in config["train_sets"]:
        return None, None
    if config.get("diagnostic_utterance_id"):
        raise ValueError("diagnostic_utterance_id is not supported together with ours_train")
    settings = PrivateDataSettings.from_config(
        data_config.get("ours", {}), base_dir=data_config_path.resolve().parent.parent
    )
    kernels, strides, geometry_source = conv_geometry(config["base_model"])
    max_duration = config.get("max_train_duration_seconds")
    records, report = load_private_train_records(
        settings,
        load_vocab(vocab_path),
        delimiter_policy=str(config.get("ctc_delimiter_policy", "all")),
        conv_kernel=kernels,
        conv_stride=strides,
        max_duration_seconds=float(max_duration) if max_duration is not None else None,
    )
    report["ctc_feasibility"]["frame_geometry_source"] = geometry_source
    return records, report


def _train_augment_settings(
    config: dict[str, Any], data_config: dict[str, Any], data_config_path: Path
):
    """AugmentSettings for A-noise / B; room tone restricted to ours.train_conversations."""
    from codeswitch_asr.augment import AugmentSettings

    train_sessions = (data_config.get("ours") or {}).get("train_conversations")
    return AugmentSettings.from_config(
        data_config.get("augment", {}),
        base_dir=data_config_path.resolve().parent.parent,
        seed=int(config.get("seed", 0)),
        room_tone_sessions=tuple(int(s) for s in train_sessions) if train_sessions else None,
    )


def build_train_augmenter(
    config: dict[str, Any], data_config: dict[str, Any], data_config_path: Path
):
    """Return the training-audio Augmenter for A-noise, or None for clean training.

    Relative paths in the data config's ``augment:`` block (e.g. recordings/room_tone/)
    are resolved against the repository root (the folder that holds configs/).
    """
    if "public_train_noisy" not in config["train_sets"]:
        return None
    from codeswitch_asr.augment import Augmenter

    return Augmenter(_train_augment_settings(config, data_config, data_config_path))


def preflight_train_augmentation(
    config: dict[str, Any], data_config: dict[str, Any], data_config_path: Path
) -> dict[str, Any] | None:
    """Dry-run check of the augmentation inputs, without simulating RIRs.

    Uses the same settings and the same room-tone validator (augment.validate_room_tone) as
    the real loader, so a dry run fails exactly when training would fail to load room tone.
    """
    if "public_train_noisy" not in config["train_sets"]:
        return None
    from codeswitch_asr.augment import validate_room_tone

    settings = _train_augment_settings(config, data_config, data_config_path)
    return {
        "settings": settings.describe(),
        "room_tone": (validate_room_tone(settings) if settings.p_noise > 0
                      else "not used (p_noise = 0)"),
        "rir_simulation": (f"{settings.rir_count} RIRs simulated at training start (skipped in dry run)"
                           if settings.p_reverb > 0 else "not used (p_reverb = 0)"),
    }


def validate_ctc_loss_reduction(value: str) -> str:
    value = str(value).lower()
    if value not in ("mean", "sum"):
        raise ValueError("ctc_loss_reduction must be 'mean' or 'sum'")
    return value


def select_utterance_by_id(records: list[Any], utterance_id: str) -> list[Any]:
    """Select exactly one retained training utterance and reject missing IDs."""
    matches = [row for row in records if row.id == utterance_id]
    if not matches:
        raise ValueError(
            f"Training utterance ID not found in retained train split: {utterance_id}"
        )
    if len(matches) != 1:
        raise ValueError(f"Duplicate retained training utterance ID: {utterance_id}")
    return matches


def set_seed(seed: int) -> None:
    """Make CPU/Python/GPU random operations reproducible where supported."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# Short aliases kept for scripts and external callers.
load_config = load_yaml_config
configure_determinism = set_seed


def get_device(selection: str = "auto") -> torch.device:
    selection = selection.lower()
    if selection == "cpu":
        return torch.device("cpu")
    if selection == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was explicitly requested but is unavailable")
        return torch.device("cuda")
    if selection == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("MPS was explicitly requested but is unavailable")
        return torch.device("mps")
    if selection != "auto":
        raise ValueError("device must be one of: auto, cpu, cuda, mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _safe_output_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path.resolve()


def save_checkpoint(
    output_dir: str | Path,
    name: str,
    model,
    processor=None,
    optimizer=None,
    scheduler=None,
    epoch: int = 0,
    global_step: int = 0,
    best_mer: float = float("inf"),
    best_loss: float = float("inf"),
) -> Path:
    """Save a loadable Hugging Face model plus compact training state."""
    destination = _safe_output_dir(Path(output_dir) / name)
    model.save_pretrained(destination)
    if processor is not None:
        processor.save_pretrained(destination)
    torch.save(
        {
            "epoch": epoch,
            "global_step": global_step,
            "best_mer": best_mer,
            "best_loss": best_loss,
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "rng": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.random.get_rng_state(),
            },
        },
        destination / "training_state.pt",
    )
    return destination


def load_training_state(path: str | Path) -> dict[str, Any] | None:
    state_path = Path(path) / "training_state.pt"
    if not state_path.is_file():
        return None
    return torch.load(state_path, map_location="cpu", weights_only=False)


def should_replace_best_checkpoint(
    candidate_mer: float,
    best_mer: float,
    candidate_loss: float = float("inf"),
    best_loss: float = float("inf"),
) -> bool:
    """Select by lower dev MER, then lower dev loss on exact MER ties."""
    if candidate_mer < best_mer:
        return True
    if candidate_mer > best_mer:
        return False
    return candidate_loss < best_loss


def should_save_sparse_checkpoint(
    epoch_number: int,
    scheduled_epochs: int,
    interval: int,
) -> bool:
    if interval <= 0:
        return True
    return epoch_number % interval == 0 or scheduled_epochs == epoch_number


def per_utterance_ctc_losses(
    logits: torch.Tensor,
    labels: torch.Tensor,
    output_lengths: torch.Tensor,
    blank_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (summed negative log-likelihood per utterance, target lengths).

    Computed in float32 independently of ``config.ctc_loss_reduction`` so that
    evaluation losses are comparable across batch sizes and across runs that
    trained with ``sum`` or ``mean``.  Infeasible targets give ``inf`` here;
    callers decide how to report them.
    """
    labels_mask = (labels != -100) & (labels != blank_id)
    target_lengths = labels_mask.sum(-1)
    log_probs = torch.log_softmax(logits.float(), dim=-1).transpose(0, 1)
    with torch.backends.cudnn.flags(enabled=False):
        losses = torch.nn.functional.ctc_loss(
            log_probs,
            labels.masked_select(labels_mask),
            output_lengths.to(torch.long),
            target_lengths,
            blank=blank_id,
            reduction="none",
            zero_infinity=False,
        )
    return losses, target_lengths


def evaluate(
    model,
    dataloader,
    processor,
    device: torch.device,
    *,
    mixed_precision: str = "fp32",
    return_predictions: bool = False,
) -> dict[str, Any]:
    """Evaluate CTC loss and corpus-level MER on a single official split.

    With ``return_predictions=True`` the result also holds ``references`` and
    ``hypotheses`` (raw text, dataloader order) for per-utterance analysis.

    ``loss`` is the mean over utterances of (utterance NLL / target length),
    i.e. Hugging Face's ``mean`` reduction, regardless of the reduction used for
    training. ``loss_per_utterance`` is the mean summed NLL per utterance.
    Utterances whose target cannot be aligned (too few frames) are counted in
    ``ctc_infeasible_count`` and excluded from both loss averages.
    """
    model.eval()
    per_token_sum = 0.0
    per_utterance_sum = 0.0
    sample_count = 0
    infeasible_count = 0
    blank_id = processor.tokenizer.pad_token_id
    refs: list[str] = []
    hyps: list[str] = []
    groups: list[str] = []
    unknown_token_count = 0
    unknown_utterance_count = 0
    use_cuda_autocast = device.type == "cuda" and mixed_precision in ("fp16", "bf16")

    with torch.no_grad():
        for batch in dataloader:
            texts = batch.pop("_texts", None)
            tags = batch.pop("_tags", None)
            batch = {key: value.to(device) for key, value in batch.items()}
            dtype = torch.float16 if mixed_precision == "fp16" else torch.bfloat16
            if use_cuda_autocast:
                with torch.amp.autocast("cuda", dtype=dtype):
                    output = model(**batch)
            else:
                output = model(**batch)

            if batch.get("attention_mask") is not None:
                input_lengths = batch["attention_mask"].sum(dim=-1)
            else:
                input_lengths = torch.full(
                    (batch["input_values"].size(0),),
                    batch["input_values"].size(-1),
                    dtype=torch.long,
                    device=device,
                )
            output_lengths = model._get_feat_extract_output_lengths(input_lengths)
            losses, target_lengths = per_utterance_ctc_losses(
                output.logits, batch["labels"], output_lengths, blank_id
            )
            finite = torch.isfinite(losses)
            infeasible_count += int((~finite).sum())
            per_utterance_sum += float(losses[finite].sum().cpu())
            per_token_sum += float(
                (losses[finite] / target_lengths[finite].clamp(min=1)).sum().cpu()
            )
            sample_count += int(finite.sum())
            decoded = greedy_ctc_decode_with_stats(
                output.logits,
                processor,
                output_lengths=output_lengths,
            )
            hyps.extend(decoded["hypotheses"])
            unknown_token_count += decoded["unknown_token_count"]
            unknown_utterance_count += decoded["unknown_utterance_count"]
            if texts is not None:
                refs.extend(texts)
            if tags is not None:
                groups.extend(tags)

    if not refs:
        raise ValueError("Evaluation dataloader must retain text references")
    mer = compute_mer_by_group(refs, hyps, groups) if groups else compute_mer_by_group(
        refs, hyps, ["ALL"] * len(refs)
    )
    result = {
        "loss": per_token_sum / max(sample_count, 1),
        "loss_per_utterance": per_utterance_sum / max(sample_count, 1),
        "ctc_infeasible_count": infeasible_count,
        "mer": mer["ALL"]["mer"],
        "groups": mer,
        "unknown_token_count": unknown_token_count,
        "unknown_utterance_count": unknown_utterance_count,
    }
    if return_predictions:
        result["references"] = refs
        result["hypotheses"] = hyps
    return result


def _batch_metadata(dataset, indices: list[int]) -> dict[str, list[str]]:
    rows = [dataset.records[index] for index in indices]
    return {"texts": [row.text for row in rows], "tags": [row.tag for row in rows]}


def apply_duration_limit(
    records: list[Any],
    max_duration_seconds: float | None,
) -> tuple[list[Any], list[Any]]:
    """Filter only caller-provided training records; never filter evaluation records."""
    if max_duration_seconds is None:
        return records, []
    if max_duration_seconds <= 0:
        raise ValueError("max_train_duration_seconds must be positive")
    kept = [row for row in records if float(row.duration) <= max_duration_seconds]
    excluded = [row for row in records if float(row.duration) > max_duration_seconds]
    return kept, excluded


def run_optimizer_step(
    model,
    optimizer,
    scaler,
    scheduler,
    max_grad_norm: float,
) -> int:
    """Run one clipped optimizer/scheduler step and return the step count."""
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    scheduler.step()
    return 1


def ctc_diagnostics(
    model,
    logits: torch.Tensor,
    batch: dict[str, torch.Tensor],
    blank_id: int,
    delimiter_id: int | None = None,
) -> dict[str, Any]:
    """Report CTC frame, target, and blank-collapse diagnostics.

    ``nonblank_prediction_counts`` includes the word delimiter ``|``; pass
    ``delimiter_id`` to also get ``delimiter_prediction_counts``, because a
    hypothesis made only of ``|`` frames decodes to an empty string exactly like
    an all-blank one.
    """
    predictions = logits.argmax(dim=-1)
    if batch.get("attention_mask") is not None:
        input_lengths = batch["attention_mask"].sum(dim=-1)
        output_lengths = model._get_feat_extract_output_lengths(input_lengths)
    else:
        output_lengths = torch.full(
            (logits.size(0),),
            logits.size(1),
            dtype=torch.long,
            device=logits.device,
        )
    output_lengths_cpu = output_lengths.detach().cpu()
    blank_counts = torch.zeros(logits.size(0), dtype=torch.long)
    nonblank_counts = torch.zeros(logits.size(0), dtype=torch.long)
    blank_ratios: list[float] = []
    for row_index, frame_count in enumerate(output_lengths_cpu.tolist()):
        frame_count = int(frame_count)
        row_predictions = predictions[row_index, :frame_count]
        blanks = int((row_predictions == blank_id).sum().cpu())
        blank_counts[row_index] = blanks
        nonblank_counts[row_index] = frame_count - blanks
        blank_ratios.append(blanks / frame_count if frame_count else 0.0)

    target_lengths = (batch["labels"] != -100).sum(dim=-1).detach().cpu()
    # Minimum frames CTC needs: one per label plus a blank between repeated labels.
    # With ctc_zero_infinity=True an infeasible sample silently contributes zero
    # loss and zero gradient, so count them explicitly.
    min_frames: list[int] = []
    for row in batch["labels"].detach().cpu().tolist():
        row = [value for value in row if value != -100]
        min_frames.append(len(row) + sum(1 for a, b in zip(row, row[1:]) if a == b))
    infeasible = sum(
        1 for need, have in zip(min_frames, output_lengths_cpu.tolist()) if need > int(have)
    )
    result: dict[str, Any] = {}
    if delimiter_id is not None:
        result["delimiter_prediction_counts"] = [
            int((predictions[row_index, :int(frames)] == delimiter_id).sum().cpu())
            for row_index, frames in enumerate(output_lengths_cpu.tolist())
        ]
    return {
        **result,
        "ctc_input_lengths": [int(value) for value in output_lengths_cpu.tolist()],
        "ctc_target_lengths": [int(value) for value in target_lengths.tolist()],
        "ctc_min_frames_needed": min_frames,
        "ctc_infeasible_count": infeasible,
        "blank_prediction_ratio_mean": float(sum(blank_ratios) / max(len(blank_ratios), 1)),
        "blank_prediction_counts": [int(value) for value in blank_counts.tolist()],
        "nonblank_prediction_counts": [int(value) for value in nonblank_counts.tolist()],
    }


def gradient_diagnostics(model) -> dict[str, Any]:
    """Return finite/nonzero gradient diagnostics for CTC training."""
    total_squared = 0.0
    head_grad_norm = 0.0
    lm_head = getattr(model, "lm_head", None)
    head_grad: torch.Tensor | None = getattr(lm_head, "weight", None)
    if head_grad is None:
        head_grad = getattr(model, "weight", None)
    if head_grad is not None and head_grad.grad is not None:
        gradient = head_grad.grad.detach().float()
        head_grad_norm = float(torch.linalg.vector_norm(gradient).cpu())
    for parameter in model.parameters():
        if parameter.grad is None:
            continue
        gradient = parameter.grad.detach().float()
        if not bool(torch.isfinite(gradient).all()):
            return {
                "total_gradient_norm": float("inf"),
                "head_gradient_norm": head_grad_norm,
                "head_has_finite_gradient": False,
                "head_has_nonzero_gradient": False,
            }
        total_squared += float(torch.sum(gradient * gradient).cpu())
    finite_head = bool(torch.isfinite(torch.tensor(head_grad_norm)))
    return {
        "total_gradient_norm": float(total_squared ** 0.5),
        "head_gradient_norm": head_grad_norm,
        "head_has_finite_gradient": finite_head,
        "head_has_nonzero_gradient": head_grad_norm > 0.0,
    }


def ctc_head_parameters_changed(model, before: dict[str, torch.Tensor]) -> bool:
    for name, parameter in model.lm_head.named_parameters():
        if name in before and not torch.equal(parameter.detach().cpu(), before[name]):
            return True
    return False


def fixed_utterance_diagnostics(
    model,
    processor,
    record,
    collator,
    device: torch.device,
    *,
    delimiter_policy: str = "all",
) -> dict[str, Any]:
    """Measure CTC loss, MER, decoding, and blank probabilities for one fixed utterance.

    ``ctc_loss`` uses the model's configured reduction (per-token for ``mean``,
    per-utterance for ``sum``); ``ctc_loss_per_token`` is always per token.
    """
    dataset = CSDialogueCTCDataset([record], processor, delimiter_policy=delimiter_policy)
    batch = collator([dataset[0]])
    batch = {key: value.to(device) for key, value in batch.items()}
    model.eval()
    with torch.no_grad():
        output = model(**batch)
        logits = output.logits
        probabilities = torch.softmax(logits, dim=-1)
        blank_id = processor.tokenizer.pad_token_id
        predictions = logits.argmax(dim=-1)
        input_lengths = batch["attention_mask"].sum(dim=-1)
        output_lengths = model._get_feat_extract_output_lengths(input_lengths)
        length = int(output_lengths[0].detach().cpu())
        frame_predictions = predictions[0, :length]
        blank_top1_ratio = float(
            (frame_predictions == blank_id).float().mean().cpu()
        ) if length else 0.0
        mean_blank_probability = float(
            probabilities[0, :length, blank_id].mean().cpu()
        ) if length else 0.0
        delimiter_id = processor.tokenizer.convert_tokens_to_ids(
            processor.tokenizer.word_delimiter_token
        )
        delimiter_top1_frames = int((frame_predictions == delimiter_id).sum().cpu())
        losses, target_lengths = per_utterance_ctc_losses(
            logits, batch["labels"], output_lengths, blank_id
        )
        loss_per_token = float(losses[0].cpu()) / max(int(target_lengths[0]), 1)
        decoded = greedy_ctc_decode_with_stats(
            logits, processor, output_lengths=output_lengths
        )["hypotheses"][0]
    mer = compute_mer_by_group(
        [record.text], [decoded], [record.tag]
    )["ALL"]["mer"]
    model.train()
    return {
        "utterance_id": record.id,
        "reference": record.text,
        "decoded": decoded,
        "ctc_loss": float(output.loss.detach().cpu()),
        "ctc_loss_per_token": loss_per_token,
        "mer": mer,
        "blank_top1_ratio": blank_top1_ratio,
        "delimiter_top1_frames": delimiter_top1_frames,
        "mean_blank_probability": mean_blank_probability,
        "unknown_token_count": decoded.count("[UNK]"),
    }


# Kept under its PR #17 name; the definitions live in wandb_tracking so the backfill
# script uses exactly the same axes.
define_wandb_metric_axes = define_metric_axes


def _synchronize(device: torch.device) -> None:
    """Wait for queued CUDA work so perf_counter timing boundaries are real."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train(
    config: dict[str, Any],
    *,
    dataset_root: str | Path | None = None,
    max_train_samples: int | None = None,
    max_steps: int | None = None,
    dev_subset_samples: int | None = None,
    dry_run: bool = False,
    device_selection: str = "auto",
) -> dict[str, Any]:
    """Run one-GPU CTC training from a validated experiment config."""
    seed = int(config.get("seed", 0))
    set_seed(seed)
    ctc_loss_reduction = validate_ctc_loss_reduction(
        config.get("ctc_loss_reduction", "sum")
    )
    if config.get("require_fresh_checkpoint", False) and config.get("resume_from_checkpoint"):
        raise ValueError(
            "This experiment requires a fresh XLS-R-300M/pretrained CTC head; "
            "resume-from-checkpoint is not allowed."
        )
    device = get_device(device_selection)

    data_config_path = Path(config["data_config"])
    if not data_config_path.is_absolute():
        data_config_path = data_config_path.resolve()
    with data_config_path.open(encoding="utf-8") as source:
        data_config = yaml.safe_load(source)
    public = data_config["public"]
    vocab_config = data_config["vocab"]

    if dataset_root is None:
        dataset_root = os.environ.get(public["root_env"])
    if dataset_root is None:
        raise ValueError(f"Supply --dataset-root or set {public['root_env']}")
    root = Path(dataset_root).resolve()
    vocab_path = root / vocab_config["path"]

    train_records = load_train_manifest(root, check_files=True)
    dev_records = load_official_eval_split(root, "dev")
    diagnostic_utterance_id = config.get("diagnostic_utterance_id")
    fixed_diagnostic_record = None
    if diagnostic_utterance_id:
        train_records = select_utterance_by_id(
            train_records, str(diagnostic_utterance_id)
        )
        fixed_diagnostic_record = train_records[0]

    max_duration = config.get("max_train_duration_seconds")
    if max_duration is not None:
        max_duration = float(max_duration)
    train_records, excluded_records = apply_duration_limit(train_records, max_duration)
    if max_train_samples is not None:
        if max_train_samples <= 0:
            raise ValueError("max_train_samples must be positive")
        train_records = train_records[:max_train_samples]
    elif config.get("train_sample_limit") is not None:
        train_sample_limit = int(config["train_sample_limit"])
        if train_sample_limit <= 0:
            raise ValueError("train_sample_limit must be positive")
        train_records = train_records[:train_sample_limit]
    if not train_records:
        raise ValueError("No training samples remain after limits")
    # Condition B: append eligible private TRAINING utterances (limits above apply to the
    # public part only; all eligible private utterances are kept, once each, no weighting).
    public_train_count = len(train_records)
    private_records, private_report = load_condition_b_private_records(
        config, data_config, data_config_path, vocab_path
    )
    if private_records:
        train_records = train_records + private_records
    private_ids = frozenset(row.id for row in private_records or [])
    augmentation_scope = None
    if "public_train_noisy" in config["train_sets"]:
        augmentation_scope = (
            f"public training audio only ({public_train_count} utterances); "
            f"private ESP32 audio never augmented ({len(private_ids)} utterances)"
        )
    if max_steps is not None and max_steps <= 0:
        raise ValueError("max_steps must be positive")
    if dev_subset_samples is not None:
        if dev_subset_samples <= 0:
            raise ValueError("dev_subset_samples must be positive")
        dev_subset_samples = min(dev_subset_samples, len(dev_records))
    elif config.get("dev_subset_samples") is not None:
        dev_subset_samples = int(config["dev_subset_samples"])
        if dev_subset_samples <= 0:
            raise ValueError("dev_subset_samples must be positive")
        dev_subset_samples = min(dev_subset_samples, len(dev_records))
    output_dir_path = Path(config.get("output_dir", f"checkpoints/{config['run_name']}"))

    if dry_run:
        # A dry run writes nothing: no output directory, no exclusion / private reports.
        augmentation_preflight = preflight_train_augmentation(config, data_config, data_config_path)
        plan = {
            "dry_run": True,
            "device": str(device),
            "train_samples": len(train_records),
            "dev_samples": len(dev_records),
            "dev_subset_samples": dev_subset_samples,
            "excluded_train_duration": len(excluded_records),
            "max_train_samples": max_train_samples,
            "max_steps": max_steps,
            "base_model": config["base_model"],
            "mixed_precision": config.get("mixed_precision", "bf16"),
            "public_test": "not evaluated unless a separate evaluation command is used",
            "train_augmentation": (
                "room tone + reverb (configs/data.yaml augment:)"
                if "public_train_noisy" in config["train_sets"] else None
            ),
            "train_augmentation_preflight": augmentation_preflight,
            "output_dir": f"{output_dir_path} (not created by the dry run)",
            "train_sets": list(config["train_sets"]),
            "public_train_samples": public_train_count,
            "private_train": private_report,
            "combined_train_samples": len(train_records),
            "augmentation_scope": augmentation_scope,
            "checkpoint_initialization": (
                f"fresh pretrained {config['base_model']} + new CTC head"
                + (" (resume disabled by require_fresh_checkpoint)"
                   if config.get("require_fresh_checkpoint") else "")
            ),
            "model_selection": (
                f"public dev MER, first {dev_subset_samples} utterances"
                if dev_subset_samples else f"full public dev MER ({len(dev_records)} utterances)"
            ),
            "own_test_usage": (
                "never loaded for training; ids, sessions, audio paths and SHA-256 "
                "checked for overlap only" if private_report else None
            ),
        }
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return plan
    output_dir = _safe_output_dir(output_dir_path)
    if excluded_records:
        exclusion_report = {
            "criterion": "duration",
            "max_train_duration_seconds": max_duration,
            "excluded_count": len(excluded_records),
            "excluded_ids": [row.id for row in excluded_records],
        }
        with (output_dir / "train_exclusions.json").open("w", encoding="utf-8") as target:
            json.dump(exclusion_report, target, ensure_ascii=False, indent=2)
    processor = build_processor(vocab_path, config["base_model"])
    delimiter_policy = str(config.get("ctc_delimiter_policy", "all"))
    train_augmenter = build_train_augmenter(config, data_config, data_config_path)
    if train_augmenter is not None:
        print("train_augmentation=" + json.dumps(train_augmenter.summary(), ensure_ascii=False))
    if augmentation_scope:
        print("augmentation_scope=" + augmentation_scope)
    if private_report is not None:
        print("private_train=" + json.dumps(summary_for_logging(private_report), ensure_ascii=False))
        with (output_dir / "private_train_report.json").open("w", encoding="utf-8") as target:
            json.dump(private_report, target, ensure_ascii=False, indent=2)
    train_dataset = CSDialogueCTCDataset(
        train_records, processor, delimiter_policy=delimiter_policy,
        augment=train_augmenter, no_augment_ids=private_ids,
    )
    dev_dataset = CSDialogueCTCDataset(
        dev_records, processor, allow_oov=True, delimiter_policy=delimiter_policy
    )
    collator = CTCDataCollator(processor)

    batch_size = int(config.get("batch_size", 8))
    workers = int(config.get("dataloader_num_workers", 0))
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        collate_fn=collator,
        pin_memory=device.type == "cuda",
    )

    def eval_collate(features):
        batch = collator(features)
        batch["_texts"] = [item["text"] for item in features]
        batch["_tags"] = [
            next(row.tag for row in dev_dataset.records if row.id == item["id"])
            for item in features
        ]
        return batch

    dev_dataloader = DataLoader(
        dev_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        collate_fn=eval_collate,
        pin_memory=device.type == "cuda",
    )

    train_subset_dataloader = None
    if max_train_samples is not None:
        train_subset_dataset = CSDialogueCTCDataset(
            train_records, processor, delimiter_policy=delimiter_policy
        )

        def train_subset_collate(features):
            batch = collator(features)
            batch["_texts"] = [item["text"] for item in features]
            batch["_tags"] = [
                next(row.tag for row in train_subset_dataset.records if row.id == item["id"])
                for item in features
            ]
            return batch

        train_subset_dataloader = DataLoader(
            train_subset_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            collate_fn=train_subset_collate,
            pin_memory=device.type == "cuda",
        )

    dev_subset_dataloader = None
    if dev_subset_samples is not None:
        dev_subset_dataset = CSDialogueCTCDataset(
            dev_records[:dev_subset_samples], processor, allow_oov=True,
            delimiter_policy=delimiter_policy,
        )

        def dev_subset_collate(features):
            batch = collator(features)
            batch["_texts"] = [item["text"] for item in features]
            batch["_tags"] = [
                next(row.tag for row in dev_subset_dataset.records if row.id == item["id"])
                for item in features
            ]
            return batch

        dev_subset_dataloader = DataLoader(
            dev_subset_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            collate_fn=dev_subset_collate,
            pin_memory=device.type == "cuda",
        )

    resume_path = config.get("resume_from_checkpoint")
    diagnostic_model_kwargs: dict[str, Any] = {}
    if config.get("diagnostic_disable_specaugment_dropout", False):
        diagnostic_model_kwargs.update({
            "mask_time_prob": 0.0,
            "mask_feature_prob": 0.0,
            "attention_dropout": 0.0,
            "feat_proj_dropout": 0.0,
            "hidden_dropout": 0.0,
            "final_dropout": 0.0,
            "layerdrop": 0.0,
        })
    if resume_path:
        model = Wav2Vec2ForCTC.from_pretrained(
            resume_path,
            ctc_zero_infinity=True,
            ctc_loss_reduction=ctc_loss_reduction,
            **diagnostic_model_kwargs,
        ).to(device)
    else:
        model = Wav2Vec2ForCTC.from_pretrained(
            config["base_model"],
            vocab_size=len(processor.tokenizer),
            pad_token_id=processor.tokenizer.pad_token_id,
            ignore_mismatched_sizes=True,
            ctc_zero_infinity=True,
            ctc_loss_reduction=ctc_loss_reduction,
            **diagnostic_model_kwargs,
        ).to(device)

    if bool(config.get("freeze_feature_encoder", True)):
        model.freeze_feature_encoder()
    model.config.ctc_loss_reduction = ctc_loss_reduction

    optimizer_config = config.get("optimizer", {})
    learning_rate = float(optimizer_config.get("lr", 1e-4))
    head_lr = optimizer_config.get("head_lr")
    if head_lr is None:
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    else:
        # Optional: a separate learning rate for the freshly initialised CTC head.
        head_ids = {id(parameter) for parameter in model.lm_head.parameters()}
        optimizer = torch.optim.AdamW([
            {"params": list(model.lm_head.parameters()), "lr": float(head_lr)},
            {"params": [p for p in model.parameters() if id(p) not in head_ids],
             "lr": learning_rate},
        ])

    epochs = int(config.get("epochs", 5))
    accumulation = int(config.get("gradient_accumulation_steps", 1))
    steps_per_epoch = (len(train_dataloader) + accumulation - 1) // accumulation
    if max_steps is not None:
        scheduled_epochs = min(epochs, (max_steps + steps_per_epoch - 1) // steps_per_epoch)
        total_steps = min(max_steps, steps_per_epoch * epochs)
    else:
        scheduled_epochs = epochs
        total_steps = steps_per_epoch * epochs
    warmup_steps = int(config.get("warmup_steps", 0))
    warmup_ratio = float(config.get("warmup_ratio", 0.0))
    if warmup_steps == 0 and warmup_ratio:
        warmup_steps = int(total_steps * warmup_ratio)
    scheduler_name = str(config.get("scheduler", "linear")).lower()
    if scheduler_name == "cosine":
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
        )
    elif scheduler_name == "constant":
        scheduler = get_constant_schedule(optimizer)
    elif scheduler_name == "constant_with_warmup":
        scheduler = get_constant_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps
        )
    else:
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
        )

    mixed_precision = str(config.get("mixed_precision", "fp16")).lower()
    if device.type != "cuda":
        mixed_precision = "fp32"
    elif mixed_precision == "bf16":
        major, minor = torch.cuda.get_device_capability(device)
        if (major, minor) < (8, 0):
            mixed_precision = "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=mixed_precision == "fp16" and device.type == "cuda")

    wandb_config = config.get("wandb", {})
    wandb = None
    wandb_run = None
    cli_disable = config.get("_disable_wandb", False)
    if wandb_config.get("enabled", True) and not cli_disable:
        try:
            import wandb as wandb_module
            wandb = wandb_module
            target = resolve_target(wandb_config)
            wandb_run = wandb.init(
                entity=target["entity"],
                project=target["project"],
                name=config["run_name"],
                group=target["group"],
                tags=wandb_config.get("tags"),
                config=config,
                mode=target["mode"],
                dir=str(output_dir),
            )
            define_metric_axes(wandb)
            if train_augmenter is not None:
                wandb.config.update({"train_augmentation": train_augmenter.summary()})
            if private_report is not None:      # condition B only; A / A-noise unchanged
                wandb.config.update({
                    "train_composition": {
                        "public_train_samples": public_train_count,
                        "private_train_samples": len(private_ids),
                        "combined_train_samples": len(train_records),
                        "augmentation_scope": augmentation_scope,
                    },
                    "private_train": summary_for_logging(private_report),
                })
        except Exception as exc:
            print(f"WARNING: W&B disabled: {exc}")
            wandb = None
            wandb_run = None

    start_epoch = 0
    global_step = 0
    best_mer = float("inf")
    best_loss = float("inf")
    if resume_path:
        state = load_training_state(resume_path)
        if state is not None:
            start_epoch = int(state["epoch"]) + 1
            global_step = int(state["global_step"])
            best_mer = float(state["best_mer"])
            best_loss = float(state.get("best_loss", float("inf")))
            if state.get("optimizer") is not None:
                optimizer.load_state_dict(state["optimizer"])
            if state.get("scheduler") is not None:
                scheduler.load_state_dict(state["scheduler"])
            rng = state.get("rng")
            if rng:
                random.setstate(rng["python"])
                np.random.set_state(rng["numpy"])
                torch.random.set_rng_state(rng["torch"])

    max_grad_norm = float(config.get("max_grad_norm", 1.0))
    unfreeze_epoch = config.get("feature_encoder_unfreeze_epoch")
    if unfreeze_epoch is not None:
        unfreeze_epoch = int(unfreeze_epoch)

    overfit_history: list[dict[str, Any]] = []
    # For the W&B summary: which epoch produced "best", and per-epoch wall clock of this process.
    best_epoch: int | None = None
    if start_epoch > 0 and (output_dir / "best_metrics.json").is_file():
        with (output_dir / "best_metrics.json").open(encoding="utf-8") as source:
            best_epoch = json.load(source).get("epoch")
    timed_epoch_minutes: list[tuple[int, float | None]] = [
        (epoch_number, None) for epoch_number in range(1, start_epoch + 1)
    ]
    checkpoint_save_interval = int(config.get("checkpoint_save_interval_epochs", 0))
    stop_training = False
    for epoch in range(start_epoch, scheduled_epochs):
        if stop_training:
            break
        if unfreeze_epoch is not None and epoch >= unfreeze_epoch:
            for parameter in model.wav2vec2.feature_encoder.parameters():
                parameter.requires_grad = True
            model.wav2vec2.feature_encoder.train()

        # Timing boundaries are documented in codeswitch_asr.wandb_tracking.
        _synchronize(device)
        epoch_start_time = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_loss_sum = 0.0
        epoch_micro_batches = 0
        running_loss = 0.0
        running_micro_batches = 0
        optimizer_steps_this_epoch = 0
        diagnostics_last: dict[str, Any] | None = None
        head_changed_any = False
        for step, batch in enumerate(train_dataloader):
            if max_steps is not None and global_step >= max_steps:
                stop_training = True
                break
            batch = {key: value.to(device) for key, value in batch.items()}
            dtype = torch.float16 if mixed_precision == "fp16" else torch.bfloat16
            if device.type == "cuda" and mixed_precision in ("fp16", "bf16"):
                with torch.amp.autocast("cuda", dtype=dtype):
                    output = model(**batch)
                    micro_loss = output.loss
                    loss = micro_loss / accumulation
            else:
                output = model(**batch)
                micro_loss = output.loss
                loss = micro_loss / accumulation
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch + 1}, step {step}")

            scaler.scale(loss).backward()
            diagnostics_last = ctc_diagnostics(
                model, output.logits, batch, processor.tokenizer.pad_token_id,
                delimiter_id=processor.tokenizer.convert_tokens_to_ids(
                    processor.tokenizer.word_delimiter_token
                ),
            )
            diagnostics_last.update(gradient_diagnostics(model))
            diagnostics_last["ctc_loss_reduction"] = ctc_loss_reduction
            micro_loss_value = float(micro_loss.detach().cpu())
            running_loss += micro_loss_value
            epoch_loss_sum += micro_loss_value
            running_micro_batches += 1
            epoch_micro_batches += 1

            if (step + 1) % accumulation == 0:
                head_before = {
                    name: parameter.detach().cpu().clone()
                    for name, parameter in model.lm_head.named_parameters()
                }
                run_optimizer_step(
                    model, optimizer, scaler, scheduler, max_grad_norm
                )
                head_changed_any = (
                    head_changed_any or ctc_head_parameters_changed(model, head_before)
                )
                diagnostics_last["ctc_head_parameters_changed"] = head_changed_any
                global_step += 1
                optimizer_steps_this_epoch += 1
                if wandb is not None:
                    wandb.log({
                        "train/loss": running_loss / max(running_micro_batches, 1),
                        "train/lr": scheduler.get_last_lr()[0],
                        "train/global_step": global_step,
                    })
                running_loss = 0.0
                running_micro_batches = 0

        # Perform an optimizer step for a partial final accumulation block.
        if not stop_training and running_micro_batches > 0:
            head_before = {
                name: parameter.detach().cpu().clone()
                for name, parameter in model.lm_head.named_parameters()
            }
            run_optimizer_step(
                model, optimizer, scaler, scheduler, max_grad_norm
            )
            head_changed_any = (
                head_changed_any or ctc_head_parameters_changed(model, head_before)
            )
            if diagnostics_last is not None:
                diagnostics_last["ctc_head_parameters_changed"] = head_changed_any
            global_step += 1
            optimizer_steps_this_epoch += 1
            if wandb is not None:
                wandb.log({
                    "train/loss": running_loss / max(running_micro_batches, 1),
                    "train/lr": scheduler.get_last_lr()[0],
                    "train/global_step": global_step,
                })

        _synchronize(device)
        epoch_train_seconds = time.perf_counter() - epoch_start_time
        dev_eval_start_time = time.perf_counter()
        dev_subset_result = None
        if dev_subset_dataloader is not None:
            dev_subset_result = evaluate(
                model, dev_subset_dataloader, processor, device,
                mixed_precision=mixed_precision,
            )
            dev_result = dev_subset_result
        else:
            dev_result = evaluate(
                model, dev_dataloader, processor, device,
                mixed_precision=mixed_precision,
            )
        _synchronize(device)
        dev_eval_seconds = time.perf_counter() - dev_eval_start_time
        train_subset_result = None
        if train_subset_dataloader is not None:
            train_subset_result = evaluate(
                model, train_subset_dataloader, processor, device,
                mixed_precision=mixed_precision,
            )
        fixed_sample_result = None
        if fixed_diagnostic_record is not None:
            fixed_sample_result = fixed_utterance_diagnostics(
                model, processor, fixed_diagnostic_record, collator, device,
                delimiter_policy=delimiter_policy,
            )
        train_epoch_loss = epoch_loss_sum / max(epoch_micro_batches, 1)
        # dev_result is the dev SUBSET when one is configured, else full dev.
        dev_scope = "dev_subset" if dev_subset_result is not None else "dev_full"
        print(
            f"epoch={epoch + 1} train_loss={train_epoch_loss:.6f} "
            f"epoch_train_seconds={epoch_train_seconds:.2f} "
            f"dev_eval_seconds={dev_eval_seconds:.2f} "
            f"selection_scope={dev_scope} "
            f"dev_loss={dev_result['loss']:.6f} "
            f"dev_mer={dev_result['mer']:.6f}"
        )
        if diagnostics_last is not None:
            print(
                "ctc_diagnostics="
                + json.dumps(diagnostics_last, ensure_ascii=False)
            )
        history_row: dict[str, Any] = {
            "epoch": epoch + 1,
            "train_epoch_loss": train_epoch_loss,
            "epoch_train_seconds": epoch_train_seconds,
            "dev_eval_seconds": dev_eval_seconds,
            # "epoch_seconds" (full epoch incl. checkpoint writes) is added after saving.
            "ctc_loss_reduction": ctc_loss_reduction,
            "dev_selection_scope": dev_scope,
            "dev_selection_loss": dev_result["loss"],
            "dev_selection_mer": dev_result["mer"],
        }
        if dev_scope == "dev_full":
            history_row["dev_full_loss"] = dev_result["loss"]
            history_row["dev_full_mer"] = dev_result["mer"]
        if diagnostics_last is not None:
            history_row["ctc_diagnostics"] = diagnostics_last
        if fixed_sample_result is not None:
            history_row["fixed_utterance"] = fixed_sample_result
            print(
                "fixed_utterance="
                + json.dumps(fixed_sample_result, ensure_ascii=False)
            )
        if train_subset_result is not None:
            history_row["train_subset_loss"] = train_subset_result["loss"]
            history_row["train_subset_mer"] = train_subset_result["mer"]
            history_row["train_subset_unknown_tokens"] = train_subset_result["unknown_token_count"]
            print(
                f"train_subset_loss={train_subset_result['loss']:.6f} "
                f"train_subset_mer={train_subset_result['mer']:.6f}"
            )
        if dev_subset_result is not None:
            history_row["dev_subset_loss"] = dev_subset_result["loss"]
            history_row["dev_subset_mer"] = dev_subset_result["mer"]
            history_row["dev_subset_unknown_tokens"] = dev_subset_result["unknown_token_count"]
            print(
                f"dev_subset_loss={dev_subset_result['loss']:.6f} "
                f"dev_subset_mer={dev_subset_result['mer']:.6f}"
            )
        if should_replace_best_checkpoint(
            dev_result["mer"], best_mer, dev_result["loss"], best_loss
        ):
            best_mer = dev_result["mer"]
            best_loss = dev_result["loss"]
            best_epoch = epoch + 1
            save_checkpoint(
                output_dir, "best", model, processor,
                optimizer, scheduler, epoch, global_step, best_mer, best_loss,
            )
            with (output_dir / "best_metrics.json").open("w", encoding="utf-8") as target:
                json.dump({
                    "epoch": epoch + 1,
                    "selection_scope": "dev_subset" if dev_subset_result is not None else "dev_full",
                    **dev_result,
                }, target, ensure_ascii=False, indent=2)
        epoch_number = epoch + 1
        if should_save_sparse_checkpoint(
            epoch_number, scheduled_epochs, checkpoint_save_interval
        ):
            save_checkpoint(
                output_dir, f"epoch-{epoch_number}", model, processor,
                optimizer, scheduler, epoch, global_step, best_mer, best_loss,
            )

        # Full epoch wall clock ends after this epoch's checkpoint writes, so it is approximately
        # comparable to the historical checkpoint-to-checkpoint intervals (see wandb_tracking).
        _synchronize(device)
        epoch_seconds = time.perf_counter() - epoch_start_time
        history_row["epoch_seconds"] = epoch_seconds
        timed_epoch_minutes.append((epoch + 1, epoch_seconds / 60))
        print(
            f"epoch={epoch + 1} epoch_train_seconds={epoch_train_seconds:.2f} "
            f"dev_eval_seconds={dev_eval_seconds:.2f} epoch_seconds={epoch_seconds:.2f}"
        )
        overfit_history.append(history_row)
        with (output_dir / "validation_progress.json").open("w", encoding="utf-8") as target:
            json.dump(overfit_history, target, ensure_ascii=False, indent=2)
        if wandb is not None:
            log_row = {
                "epoch": epoch + 1,
                "train/epoch_loss": train_epoch_loss,
                "time/epoch_train_minutes": epoch_train_seconds / 60,
                "time/dev_eval_minutes": dev_eval_seconds / 60,
                "time/epoch_minutes": epoch_seconds / 60,
                "dev/loss": dev_result["loss"],
                "dev/MER": dev_result["mer"],
                "dev/MER/CN": dev_result["groups"].get("<CN>", {}).get("mer"),
                "dev/MER/EN": dev_result["groups"].get("<EN>", {}).get("mer"),
                "dev/MER/MIX": dev_result["groups"].get("<MIX>", {}).get("mer"),
            }
            if train_subset_result is not None:
                log_row["train_subset/loss"] = train_subset_result["loss"]
                log_row["train_subset/MER"] = train_subset_result["mer"]
            if dev_subset_result is not None:
                log_row["dev_subset/loss"] = dev_subset_result["loss"]
                log_row["dev_subset/MER"] = dev_subset_result["mer"]
            if diagnostics_last is not None:
                log_row["ctc/blank_prediction_ratio"] = diagnostics_last[
                    "blank_prediction_ratio_mean"
                ]
                log_row["ctc/head_gradient_norm"] = diagnostics_last[
                    "head_gradient_norm"
                ]
                log_row["ctc/total_gradient_norm"] = diagnostics_last[
                    "total_gradient_norm"
                ]
            if fixed_sample_result is not None:
                log_row["fixed/ctc_loss"] = fixed_sample_result["ctc_loss"]
                log_row["fixed/MER"] = fixed_sample_result["mer"]
                log_row["fixed/blank_top1_ratio"] = fixed_sample_result["blank_top1_ratio"]
                log_row["fixed/mean_blank_probability"] = fixed_sample_result[
                    "mean_blank_probability"
                ]
            wandb.log(log_row)

    final_full_dev_result = None
    best_path = output_dir / "best"
    skip_full_dev = bool(config.get("skip_full_dev_evaluation", False))
    if best_path.is_dir() and not skip_full_dev:
        best_model = Wav2Vec2ForCTC.from_pretrained(
            best_path, ctc_zero_infinity=True
        ).to(device)
        final_full_dev_result = evaluate(
            best_model, dev_dataloader, processor, device,
            mixed_precision=mixed_precision,
        )
        with (output_dir / "final_full_dev_metrics.json").open(
            "w", encoding="utf-8"
        ) as target:
            json.dump(final_full_dev_result, target, ensure_ascii=False, indent=2)
        print(
            f"final_full_dev_loss={final_full_dev_result['loss']:.6f} "
            f"final_full_dev_mer={final_full_dev_result['mer']:.6f}"
        )

    if wandb is not None:
        # Same summary keys as scripts/wandb_backfill_run.py, so A / A-noise / B line up.
        # Epochs before a --resume-from-checkpoint were not timed by this process, so the
        # total is then labelled partial instead of being presented as complete.
        run_summary = best_dev_summary(best_epoch, final_full_dev_result)
        timing, _ = timing_summary(timed_epoch_minutes, source=TIMING_SOURCE_LIVE)
        run_summary.update(timing)
        if wandb_run is not None:
            wandb_run.summary.update(run_summary)
        if wandb_config.get("log_model", False):
            artifact = wandb.Artifact(
                f"{config['run_name']}-best",
                type="model",
            )
            artifact.add_dir(str(output_dir / "best"))
            wandb.log_artifact(artifact)
        wandb.finish()

    return {
        "output_dir": str(output_dir),
        "best_mer": best_mer,
        "global_step": global_step,
        "final_full_dev": final_full_dev_result,
    }


def evaluate_public_test(
    checkpoint: str | Path,
    *,
    dataset_root: str | Path | None = None,
    config_path: str | Path = "configs/ft_cs_dialogue.yaml",
    batch_size: int = 8,
    device_selection: str = "auto",
    mixed_precision: str = "bf16",
    wandb_run_id: str | None = None,
    wandb_entity: str | None = None,
    wandb_project: str | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Explicitly evaluate the held-out official public test split.

    The result is always written to ``public_test_metrics.json`` in ``output_dir`` (default: the
    checkpoint's parent, i.e. the training run folder for ``<run>/best``). Nothing is written
    inside the checkpoint folder itself. With ``wandb_run_id`` the existing W&B run is resumed
    with ``resume="must"`` (never created) and only its ``test/*`` summary keys are updated; no
    history rows are logged. Without it W&B is not touched.
    """
    checkpoint = Path(checkpoint)
    if not checkpoint.is_dir():
        raise ValueError(f"Checkpoint directory not found: {checkpoint}")
    metrics_dir = Path(output_dir) if output_dir is not None else checkpoint.parent
    if metrics_dir.resolve().is_relative_to(checkpoint.resolve()):
        raise ValueError(
            "Refusing to write public_test_metrics.json inside the checkpoint folder "
            f"({checkpoint}) or any folder below it; choose another --output-dir"
        )
    experiment_config = load_yaml_config(config_path)
    wandb_target = None
    if wandb_run_id is not None:
        # Resolve and validate before the (long) evaluation so a bad target fails fast.
        wandb_target = resolve_target(
            experiment_config.get("wandb", {}),
            entity=wandb_entity,
            project=wandb_project,
        )
        if wandb_target["mode"] in ("offline", "disabled"):
            raise ValueError(
                f"--wandb-run-id needs online W&B, but WANDB_MODE/config mode is "
                f"{wandb_target['mode']!r}; an offline or disabled resume would silently "
                "drop the Public Test summary"
            )
    base_model = experiment_config["base_model"]
    data_config = experiment_config
    with Path(data_config["data_config"]).open(encoding="utf-8") as source:
        public_config = yaml.safe_load(source)
    public = public_config["public"]
    vocab_config = public_config["vocab"]
    if dataset_root is None:
        dataset_root = os.environ.get(public["root_env"])
    if dataset_root is None:
        raise ValueError(f"Supply --dataset-root or set {public['root_env']}")

    root = Path(dataset_root).resolve()
    processor = build_processor(root / vocab_config["path"], base_model)
    test_records = load_official_eval_split(root, "test")
    test_dataset = CSDialogueCTCDataset(test_records, processor, allow_oov=True)
    collator = CTCDataCollator(processor)

    def test_collate(features):
        batch = collator(features)
        batch["_texts"] = [item["text"] for item in features]
        batch["_tags"] = [
            next(row.tag for row in test_dataset.records if row.id == item["id"])
            for item in features
        ]
        return batch

    device = get_device(device_selection)
    dataloader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=test_collate,
        pin_memory=device.type == "cuda",
    )
    model = Wav2Vec2ForCTC.from_pretrained(
        checkpoint, ctc_zero_infinity=True
    ).to(device)
    result = evaluate(model, dataloader, processor, device, mixed_precision=mixed_precision)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = metrics_dir / "public_test_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as target:
        json.dump(result, target, ensure_ascii=False, indent=2)
    print(
        f"public_test_loss={result['loss']:.6f} "
        f"public_test_mer={result['mer']:.6f} -> {metrics_path}"
    )
    if wandb_target is not None:
        import wandb

        run = wandb.init(
            entity=wandb_target["entity"],
            project=wandb_target["project"],
            id=wandb_run_id,
            resume="must",
            mode=wandb_target["mode"],
        )
        run.summary.update(public_test_summary(result))
        run.finish()
    return result


# ---------------------------------------------------------------------------
# Evaluation on a manifest CSV (our ESP32 recordings, or any held-out set)
# ---------------------------------------------------------------------------

MANIFEST_REQUIRED_COLUMNS = ("id", "audio_path", "text", "TAG")
MANIFEST_FLAG_COLUMNS = ("has_name", "has_overlap")
_ALLOWED_TAGS = ("<CN>", "<EN>", "<MIX>")


def load_manifest_records(
    manifest: str | Path, *, audio_root: str | Path | None = None
) -> tuple[list[ASRRecord], list[dict[str, str]], int]:
    """Read an ``id,audio_path,text,TAG,speaker,split,duration`` manifest.

    This is the CS-Dialogue export format, which ``scripts/prepare_ours.py`` also writes
    (plus extra columns such as ``has_name`` / ``has_overlap``, kept in the returned rows).
    ``audio_path`` is relative to ``audio_root`` (default: the manifest's folder).
    Rows whose reference has no MER tokens after normalization (e.g. only ``<laugh>``)
    are skipped and counted, because MER is undefined for them.

    Returns (records, raw rows aligned with records, number of skipped rows).
    """
    manifest = Path(manifest)
    root = Path(audio_root) if audio_root is not None else manifest.parent
    records: list[ASRRecord] = []
    rows: list[dict[str, str]] = []
    skipped = 0
    seen: set[str] = set()
    with manifest.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        missing = set(MANIFEST_REQUIRED_COLUMNS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{manifest}: missing columns {sorted(missing)}")
        for row in reader:
            key = row["id"]
            if key in seen:
                raise ValueError(f"{manifest}: duplicate id {key}")
            seen.add(key)
            if row["TAG"] not in _ALLOWED_TAGS:
                raise ValueError(f"{manifest}: unexpected TAG {row['TAG']!r} for {key}")
            ctc_text = ctc_text_from_transcript(row["text"])
            if not ctc_text:
                skipped += 1
                continue
            records.append(ASRRecord(
                id=key,
                audio_path=root / row["audio_path"],
                text=row["text"],
                tag=row["TAG"],
                speaker=row.get("speaker") or "",
                split=row.get("split") or "test",
                duration=float(row.get("duration") or 0.0),
                ctc_text=ctc_text,
            ))
            rows.append(row)
    if not records:
        raise ValueError(f"{manifest}: no utterances with scorable references")
    return records, rows, skipped


def _is_flagged(row: dict[str, str]) -> bool:
    return any(
        str(row.get(column, "0")).strip().lower() in ("1", "true", "yes")
        for column in MANIFEST_FLAG_COLUMNS
    )


def manifest_subset_mers(
    references: list[str], hypotheses: list[str], rows: list[dict[str, str]]
) -> dict[str, Any]:
    """MER on the utterances WITHOUT has_name / has_overlap flags, per TAG.

    In our recordings a participant's name is replaced by ``<name>`` in the reference
    but is still audible, so a correct transcription of it counts as an insertion;
    overlapped speech is only partly transcribed. This subset removes both effects.
    Returns {} when the manifest has no flag columns.
    """
    if not rows or not any(column in rows[0] for column in MANIFEST_FLAG_COLUMNS):
        return {}
    keep = [index for index, row in enumerate(rows) if not _is_flagged(row)]
    result: dict[str, Any] = {
        "unflagged_utterances": len(keep),
        "flagged_utterances": len(rows) - len(keep),
    }
    if keep:
        result["unflagged"] = compute_mer_by_group(
            [references[i] for i in keep],
            [hypotheses[i] for i in keep],
            [rows[i]["TAG"] for i in keep],
        )
    return result


def reference_oov_stats(records: list[ASRRecord], vocab: dict[str, int]) -> dict[str, Any]:
    """How many reference characters the CTC vocabulary cannot produce at all."""
    counts: dict[str, int] = {}
    for record in records:
        for char in record.ctc_text:
            if char != "|":
                counts[char] = counts.get(char, 0) + 1
    oov = {char: n for char, n in counts.items() if char not in vocab}
    total = sum(counts.values())
    return {
        "reference_chars": total,
        "oov_chars": sum(oov.values()),
        "oov_rate": sum(oov.values()) / total if total else 0.0,
        "oov_types": len(oov),
        "most_common_oov": sorted(oov.items(), key=lambda item: -item[1])[:20],
    }


def evaluate_manifest(
    checkpoint: str | Path,
    manifest: str | Path,
    *,
    audio_root: str | Path | None = None,
    config_path: str | Path | None = None,
    batch_size: int = 8,
    device_selection: str = "auto",
    mixed_precision: str = "bf16",
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate a fine-tuned checkpoint on any manifest CSV, e.g. our ESP32 test set.

    Uses the processor saved inside the checkpoint, so CS_DIALOGUE_ROOT is not needed.
    Writes ``metrics.json`` (overall / per-TAG / unflagged-subset MER, OOV stats) and
    ``predictions.csv`` (one row per utterance) to ``output_dir``
    (default: outputs/eval/<run>_<checkpoint>__<manifest stem>/).
    """
    checkpoint = Path(checkpoint)
    manifest = Path(manifest)
    if not checkpoint.is_dir():
        raise ValueError(f"Checkpoint directory not found: {checkpoint}")
    processor = Wav2Vec2Processor.from_pretrained(checkpoint)
    tokenizer = processor.tokenizer
    if tokenizer.pad_token != "<blank>" or tokenizer.word_delimiter_token != "|":
        raise ValueError(
            f"{checkpoint}: processor is not the project's CTC processor "
            f"(pad={tokenizer.pad_token!r}, delimiter={tokenizer.word_delimiter_token!r})"
        )
    delimiter_policy = "all"
    if config_path is not None:
        with Path(config_path).open(encoding="utf-8") as source:
            delimiter_policy = str((yaml.safe_load(source) or {}).get("ctc_delimiter_policy", "all"))

    records, rows, skipped = load_manifest_records(manifest, audio_root=audio_root)
    missing_audio = [str(record.audio_path) for record in records if not record.audio_path.is_file()]
    if missing_audio:
        raise FileNotFoundError(
            f"{len(missing_audio)} audio files listed in {manifest} are missing, "
            f"e.g. {missing_audio[0]}"
        )
    dataset = CSDialogueCTCDataset(
        records, processor, allow_oov=True, delimiter_policy=delimiter_policy
    )
    collator = CTCDataCollator(processor)
    tag_by_id = {record.id: record.tag for record in records}

    def manifest_collate(features):
        batch = collator(features)
        batch["_texts"] = [item["text"] for item in features]
        batch["_tags"] = [tag_by_id[item["id"]] for item in features]
        return batch

    device = get_device(device_selection)
    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=0,
        collate_fn=manifest_collate, pin_memory=device.type == "cuda",
    )
    model = Wav2Vec2ForCTC.from_pretrained(checkpoint, ctc_zero_infinity=True).to(device)
    result = evaluate(
        model, dataloader, processor, device,
        mixed_precision=mixed_precision, return_predictions=True,
    )
    references = result.pop("references")
    hypotheses = result.pop("hypotheses")
    result.update({
        "checkpoint": str(checkpoint),
        "manifest": str(manifest),
        "n_utterances": len(records),
        "skipped_empty_references": skipped,
        "subsets": manifest_subset_mers(references, hypotheses, rows),
        "reference_oov": reference_oov_stats(records, tokenizer.get_vocab()),
    })

    if output_dir is None:
        output_dir = (
            Path("outputs") / "eval"
            / f"{checkpoint.parent.name}_{checkpoint.name}__{manifest.stem}"
        )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as target:
        json.dump(result, target, ensure_ascii=False, indent=2)
    with (output_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow([
            "id", "TAG", "has_name", "has_overlap", "duration",
            "reference", "hypothesis", "reference_normalized", "hypothesis_normalized",
        ])
        for record, row, reference, hypothesis in zip(records, rows, references, hypotheses):
            writer.writerow([
                record.id, record.tag, row.get("has_name", ""), row.get("has_overlap", ""),
                f"{record.duration:.3f}", reference, hypothesis,
                normalize(reference), normalize(hypothesis),
            ])
    result["output_dir"] = str(output_dir)
    print(f"manifest_mer={result['mer']:.6f} n={len(records)} -> {output_dir}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command")

    train_parser = subparsers.add_parser("train", help="Fine-tune XLS-R-300M")
    train_parser.add_argument("--config", default="configs/ft_cs_dialogue.yaml")
    train_parser.add_argument("--dataset-root", type=Path)
    train_parser.add_argument("--output-dir", type=Path)
    train_parser.add_argument("--resume-from-checkpoint", type=Path)
    train_parser.add_argument("--disable-wandb", action="store_true")
    train_parser.add_argument("--max-train-samples", type=int)
    train_parser.add_argument("--max-steps", type=int)
    train_parser.add_argument("--dev-subset-samples", type=int)
    train_parser.add_argument("--dry-run", action="store_true")
    train_parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "mps"), default="auto"
    )

    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate a checkpoint on the official public test split or on a manifest CSV",
    )
    evaluate_parser.add_argument("--checkpoint", type=Path, required=True)
    evaluate_parser.add_argument("--config", default="configs/ft_cs_dialogue.yaml")
    evaluate_parser.add_argument("--dataset-root", type=Path)
    target = evaluate_parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--split", choices=("public_test",))
    target.add_argument(
        "--manifest", type=Path,
        help="manifest CSV, e.g. recordings/ours/test_manifest.csv",
    )
    evaluate_parser.add_argument(
        "--audio-root", type=Path,
        help="folder audio_path is relative to (default: the manifest's folder)",
    )
    evaluate_parser.add_argument(
        "--output-dir", type=Path,
        help="where --manifest writes metrics.json and predictions.csv; with --split "
             "public_test, where public_test_metrics.json goes (default: checkpoint's parent)",
    )
    evaluate_parser.add_argument("--batch-size", type=int, default=8)
    evaluate_parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "mps"), default="auto"
    )
    evaluate_parser.add_argument("--mixed-precision", choices=("fp32", "fp16", "bf16"), default="bf16")
    evaluate_parser.add_argument(
        "--wandb-run-id",
        help="--split public_test only: add test/* summary keys to this EXISTING W&B run "
             "(resume='must'; never creates a run)",
    )
    evaluate_parser.add_argument(
        "--wandb-entity",
        help="entity of --wandb-run-id (default: WANDB_ENTITY, config, then codeswitch-asr)",
    )
    evaluate_parser.add_argument(
        "--wandb-project",
        help="project of --wandb-run-id (default: WANDB_PROJECT, config, then codeswitch-asr)",
    )
    return parser


def validate_evaluate_args(args: argparse.Namespace) -> None:
    """Reject option combinations that would otherwise be silently ignored."""
    if args.manifest is not None:
        if args.wandb_run_id:
            raise SystemExit(
                "--wandb-run-id cannot be used with --manifest: W&B upload is only "
                "implemented for --split public_test (manifest results stay local)"
            )
        if args.dataset_root is not None:
            raise SystemExit(
                "--dataset-root cannot be used with --manifest: manifest evaluation uses "
                "the processor saved in the checkpoint and audio paths from the manifest"
            )
    else:
        if args.audio_root is not None:
            raise SystemExit("--audio-root can only be used with --manifest")
    if (args.wandb_entity or args.wandb_project) and not args.wandb_run_id:
        raise SystemExit("--wandb-entity/--wandb-project require --wandb-run-id")


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("train", "evaluate"):
        argv = ["train", *argv]

    args = build_parser().parse_args(argv)
    if args.command == "evaluate":
        validate_evaluate_args(args)
    if args.command == "evaluate" and args.manifest is not None:
        result = evaluate_manifest(
            args.checkpoint,
            args.manifest,
            audio_root=args.audio_root,
            config_path=args.config,
            batch_size=args.batch_size,
            device_selection=args.device,
            mixed_precision=args.mixed_precision,
            output_dir=args.output_dir,
        )
        print(json.dumps(
            {key: result[key] for key in ("mer", "n_utterances", "subsets", "output_dir")},
            ensure_ascii=False, indent=2,
        ))
        return
    if args.command == "evaluate":
        result = evaluate_public_test(
            args.checkpoint,
            dataset_root=args.dataset_root,
            config_path=args.config,
            batch_size=args.batch_size,
            device_selection=args.device,
            mixed_precision=args.mixed_precision,
            wandb_run_id=args.wandb_run_id,
            wandb_entity=args.wandb_entity,
            wandb_project=args.wandb_project,
            output_dir=args.output_dir,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    config = load_yaml_config(args.config)
    if args.output_dir:
        config["output_dir"] = str(args.output_dir)
    if args.resume_from_checkpoint:
        config["resume_from_checkpoint"] = str(args.resume_from_checkpoint)
    if args.disable_wandb:
        config["_disable_wandb"] = True
    result = train(
        config,
        dataset_root=args.dataset_root,
        max_train_samples=args.max_train_samples,
        max_steps=args.max_steps,
        dev_subset_samples=args.dev_subset_samples,
        dry_run=args.dry_run,
        device_selection=args.device,
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()