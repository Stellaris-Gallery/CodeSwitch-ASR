"""Shared W&B conventions for live training, Public Test uploads and the backfill script.

Keeping these in one place is what makes Conditions A, A-noise and B comparable: every
writer uses the same metric names, the same x-axes and the same summary keys.

Metric axes
    Step-level training metrics (``STEP_LEVEL_METRICS``) are plotted against
    ``train/global_step``. Epoch-level metrics (``EPOCH_LEVEL_METRICS``) are plotted against
    ``epoch``. Step-level metrics are listed by exact name rather than as ``train/*`` because
    ``train/epoch_loss`` is an epoch-level metric under the same prefix: a ``train/*`` glob
    would overlap with it, and the W&B SDK stores both definitions without resolving which one
    wins (checked against wandb 0.31.0 offline run records), leaving the choice to the
    server/UI.

Timing keys (minutes; logged once per epoch against ``epoch``)
    ``time/epoch_train_minutes``  training loop only (forward, backward, optimizer steps and
                                  the per-step CTC/gradient diagnostics inside that loop).
    ``time/dev_eval_minutes``     model-selection Dev evaluation only (full Dev, or the Dev
                                  subset when one is configured).
    ``time/epoch_minutes``        full epoch wall clock: from the top of the epoch loop until
                                  this epoch's checkpoint writes have finished. It includes
                                  training, Dev evaluation, optional train-subset and
                                  fixed-utterance diagnostics, and checkpoint writing.

``time/epoch_minutes`` deliberately ends after checkpoint writing so that it is *approximately
comparable* to the historical Condition A timings, which are intervals between consecutive
``epoch-N/training_state.pt`` modification times. The two are not identical. The historical
interval also contains the inter-epoch work that falls outside the live boundaries: writing
``validation_progress.json``, console output, the step between the end of one epoch's save and
the next epoch's ``perf_counter`` start, and file-system timestamp granularity. The measurement
method differs too (``perf_counter`` vs file mtimes), so every run records
``time/timing_source`` in its summary.
"""

from __future__ import annotations

import os
from typing import Any, Mapping

DEFAULT_ENTITY = "codeswitch-asr"
DEFAULT_PROJECT = "codeswitch-asr"
DEFAULT_GROUP = "condition-comparison"

STEP_AXIS = "train/global_step"
EPOCH_AXIS = "epoch"
STEP_LEVEL_METRICS = ("train/loss", "train/lr")
EPOCH_LEVEL_METRICS = (
    "dev/*",
    "time/*",
    "train/epoch_loss",
    "train_subset/*",
    "dev_subset/*",
    "ctc/*",
    "fixed/*",
)

GROUP_TAGS = {"<CN>": "CN", "<EN>": "EN", "<MIX>": "MIX"}

TIMING_SOURCE_LIVE = "perf_counter"
TIMING_SOURCE_CHECKPOINT_MTIME = "checkpoint_mtime_interval"
TIMING_SOURCE_MIXED = "mixed"


def define_metric_axes(wandb: Any) -> None:
    """Declare x-axes. Call once right after ``wandb.init`` of a run that logs history."""
    wandb.define_metric(STEP_AXIS)
    for name in STEP_LEVEL_METRICS:
        wandb.define_metric(name, step_metric=STEP_AXIS)
    wandb.define_metric(EPOCH_AXIS)
    for pattern in EPOCH_LEVEL_METRICS:
        wandb.define_metric(pattern, step_metric=EPOCH_AXIS)


def _first_set(*values: Any) -> Any:
    for value in values:
        if value not in (None, ""):
            return value
    return None


def resolve_target(
    wandb_config: Mapping[str, Any] | None,
    *,
    entity: str | None = None,
    project: str | None = None,
    group: str | None = None,
    mode: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, str | None]:
    """Where a run lives. Precedence: explicit argument > environment > YAML > default.

    The defaults matter for checkpoints trained from a YAML without ``entity`` (for example the
    validated Condition A config): without them W&B would fall back to the caller's personal
    entity and ``resume="must"`` would not find the shared run.
    """
    env = os.environ if environ is None else environ
    cfg = dict(wandb_config or {})
    return {
        "entity": _first_set(entity, env.get("WANDB_ENTITY"), cfg.get("entity"), DEFAULT_ENTITY),
        "project": _first_set(
            project, env.get("WANDB_PROJECT"), cfg.get("project"), DEFAULT_PROJECT
        ),
        "group": _first_set(group, env.get("WANDB_RUN_GROUP"), cfg.get("group")),
        "mode": _first_set(mode, env.get("WANDB_MODE"), cfg.get("mode")),
    }


def group_mer_summary(result: Mapping[str, Any] | None, prefix: str) -> dict[str, float]:
    """``{'<prefix>/MER/CN': ..., ...}`` from an ``evaluate()`` result's ``groups``."""
    out: dict[str, float] = {}
    if not result:
        return out
    groups = result.get("groups") or {}
    for tag, short in GROUP_TAGS.items():
        group = groups.get(tag) or {}
        if group.get("mer") is not None:
            out[f"{prefix}/MER/{short}"] = group["mer"]
    return out


def public_test_summary(result: Mapping[str, Any]) -> dict[str, float]:
    """Summary keys shared by live Public Test uploads and backfills (full precision)."""
    out: dict[str, float] = {}
    if result.get("mer") is not None:
        out["test/MER"] = result["mer"]
    if result.get("loss") is not None:
        out["test/loss"] = result["loss"]
    out.update(group_mer_summary(result, "test"))
    return out


def best_dev_summary(
    best_epoch: int | None, final_full_dev: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Summary keys for the selected checkpoint, shared by live training and backfills."""
    out: dict[str, Any] = {}
    if best_epoch is not None:
        out["best/epoch"] = best_epoch
    if final_full_dev and final_full_dev.get("mer") is not None:
        out["best/dev_MER"] = final_full_dev["mer"]
    out.update(group_mer_summary(final_full_dev, "best_dev"))
    return out


def timing_summary(
    epoch_minutes: list[tuple[int, float | None]],
    *,
    source: str,
    complete: bool | None = None,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Summary keys describing per-epoch wall-clock timing, plus keys that must NOT be present.

    ``epoch_minutes`` is ``[(epoch, minutes or None), ...]``. A total is labelled
    ``time/total_minutes`` only when every epoch of the run was timed; otherwise it is
    ``time/partial_total_minutes`` and the timed/untimed epochs are listed. Unavailable epochs
    are never estimated. The second return value lists the stale opposite key so an update of
    an existing run can remove it.
    """
    timed = [(epoch, minutes) for epoch, minutes in epoch_minutes if minutes is not None]
    untimed = [epoch for epoch, minutes in epoch_minutes if minutes is None]
    if complete is None:
        complete = not untimed
    summary: dict[str, Any] = {"time/timing_source": source}
    if not timed:
        return summary, ("time/total_minutes", "time/partial_total_minutes")
    total = sum(minutes for _, minutes in timed)
    summary["time/timed_epochs"] = ",".join(str(epoch) for epoch, _ in timed)
    summary["time/mean_timed_epoch_minutes"] = total / len(timed)
    if complete:
        summary["time/total_minutes"] = total
        return summary, ("time/partial_total_minutes", "time/untimed_epochs")
    summary["time/partial_total_minutes"] = total
    if untimed:
        summary["time/untimed_epochs"] = ",".join(str(epoch) for epoch in untimed)
    return summary, ("time/total_minutes",)
