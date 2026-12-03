"""Put a finished training run into W&B from the files it saved (for runs trained with --disable-wandb).

Condition A was trained with W&B off. Its per-epoch history is still on disk, so this script can
replay it into W&B. A, A-noise and B then sit in one project and can be plotted on the same chart
with "epoch" as the x-axis.

TWO EXPLICIT MODES
    create  (no --run-id)   make ONE new run and replay the per-epoch history into it.
                            Refuses if a run with the same --name already exists in the project.
    update  (--run-id ID)   fix the metadata of an EXISTING run: group, tags (added, never removed)
                            and summary keys. Uses the W&B Public API (`wandb.Api().run(...)` +
                            `run.update()`); it never calls `wandb.init`, so it cannot create a
                            run and never appends history rows. Without --yes it only shows the
                            planned changes. Re-running it is idempotent: nothing is sent when the
                            run already matches.
    --dry-run (either mode) prints what would be sent and does not import or contact W&B.

What the update mode cannot do (W&B limitation, verified against wandb 0.31.0): rewrite history
rows that were already logged or the metric axes recorded with them. An existing run keeps its
logged curves; only its group, tags and summary are changed.

What it reads (all written by `codeswitch_asr.finetune train`):
    <run-dir>/validation_progress.json    one row per epoch: train loss, dev loss, dev MER
    <run-dir>/final_full_dev_metrics.json  best checkpoint on full dev, incl. MER per TAG
    <run-dir>/best_metrics.json            which epoch was best
    <run-dir>/epoch-N/training_state.pt    written when epoch N's checkpoint is saved
Optional:
    --test-json   Public Test result JSON (`public_test_metrics.json`, or the saved output of
                  `finetune evaluate --split public_test`)

TIMING
    Runs trained with the current code store exact per-epoch timings in
    validation_progress.json; those are used as they are. Older runs (Condition A) have none, so
    the full-epoch wall clock is reconstructed from the modification times of consecutive
    epoch-N/training_state.pt files. That interval covers training, Dev evaluation, diagnostics
    and checkpoint writing; it says nothing about pure training time, so the training-only and
    Dev-only keys stay empty. Epoch 1 has no previous checkpoint and is left unavailable (the only
    earlier file is written before model loading, so that interval would include start-up).
    A total over only some epochs is labelled time/partial_total_minutes. The summary key
    time/timing_source records how the numbers were obtained. Run this on the original training
    folder: copying it can reset modification times.

Usage (from the repository root, on the workstation):
    # Condition A already exists as run 2mwhcmeh -> UPDATE it, do not create another run
    uv run python scripts/wandb_backfill_run.py --run-id 2mwhcmeh --name A_clean \
        --run-dir checkpoints/ft_cs_dialogue_validated \
        --test-json checkpoints/A_clean_public_test_metrics.json --dry-run
    # same command without --dry-run: reads the run and prints the diff (no writes)
    # same command with --yes: applies the diff
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from codeswitch_asr.wandb_tracking import (
    DEFAULT_ENTITY,
    DEFAULT_GROUP,
    DEFAULT_PROJECT,
    TIMING_SOURCE_CHECKPOINT_MTIME,
    TIMING_SOURCE_LIVE,
    TIMING_SOURCE_MIXED,
    best_dev_summary,
    define_metric_axes,
    group_mer_summary,
    public_test_summary,
    timing_summary,
)

DEFAULT_TAGS = ("A", "backfilled")


def read_json(path: Path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def epoch_minutes(run_dir: Path, n_epochs: int) -> list[float | None]:
    """Checkpoint-to-checkpoint minutes per epoch from file modification times.

    Epoch N = mtime(epoch-N/training_state.pt) - mtime(epoch-(N-1)/training_state.pt).
    None where either file is missing, and always None for epoch 1 (no previous checkpoint).
    """
    marks: list[float | None] = []
    for n in range(1, n_epochs + 1):
        state = run_dir / f"epoch-{n}" / "training_state.pt"
        marks.append(state.stat().st_mtime if state.is_file() else None)
    out: list[float | None] = [None] if n_epochs else []
    for before, after in zip(marks, marks[1:]):
        out.append(round((after - before) / 60, 2) if before is not None and after is not None else None)
    return out


def group_mers(result: dict, prefix: str) -> dict[str, float]:
    """{'dev/MER/CN': ..., ...} from an evaluate() result's 'groups' dict."""
    return group_mer_summary(result, prefix)


def build_history_rows(history: list[dict], recovered_minutes: list[float | None]) -> list[dict]:
    """One row per epoch with the same keys live training logs.

    Exact recorded timings win; otherwise only the full-epoch reconstruction is filled in and the
    training-only / Dev-only minutes stay None (they cannot be recovered).
    """
    rows = []
    for row, recovered in zip(history, recovered_minutes):
        train_seconds = row.get("epoch_train_seconds")
        dev_seconds = row.get("dev_eval_seconds")
        total_seconds = row.get("epoch_seconds")
        rows.append({
            "epoch": row["epoch"],
            "train/epoch_loss": row.get("train_epoch_loss"),
            "dev/loss": row.get("dev_full_loss", row.get("dev_selection_loss")),
            "dev/MER": row.get("dev_full_mer", row.get("dev_selection_mer")),
            "time/epoch_train_minutes": train_seconds / 60 if train_seconds is not None else None,
            "time/dev_eval_minutes": dev_seconds / 60 if dev_seconds is not None else None,
            "time/epoch_minutes": (
                total_seconds / 60 if total_seconds is not None else recovered
            ),
        })
    return rows


def timing_source(history: list[dict], rows: list[dict]) -> str:
    sources = set()
    for raw, row in zip(history, rows):
        if raw.get("epoch_seconds") is not None:
            sources.add(TIMING_SOURCE_LIVE)
        elif row["time/epoch_minutes"] is not None:
            sources.add(TIMING_SOURCE_CHECKPOINT_MTIME)
    if len(sources) == 1:
        return sources.pop()
    if not sources:
        return TIMING_SOURCE_CHECKPOINT_MTIME
    return TIMING_SOURCE_MIXED


def build_summary(
    run_dir: Path, history: list[dict], rows: list[dict], test_json: Path | None
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Desired summary keys, plus keys that must be absent (e.g. a mislabelled complete total)."""
    best_epoch = None
    best_path = run_dir / "best_metrics.json"
    if best_path.is_file():
        best_epoch = read_json(best_path).get("epoch")
    final_dev_path = run_dir / "final_full_dev_metrics.json"
    final_dev = read_json(final_dev_path) if final_dev_path.is_file() else None
    summary: dict[str, Any] = best_dev_summary(best_epoch, final_dev)
    if test_json is not None:
        summary.update(public_test_summary(read_json(test_json)))
    timing, stale = timing_summary(
        [(row["epoch"], row["time/epoch_minutes"]) for row in rows],
        source=timing_source(history, rows),
    )
    summary.update(timing)
    return summary, stale


def parse_tags(text: str) -> list[str]:
    tags = [tag.strip() for tag in text.split(",") if tag.strip()]
    if not tags:
        raise SystemExit("--tags must name at least one tag")
    return list(dict.fromkeys(tags))


def print_table(rows: list[dict], source: str) -> None:
    print(f"timing source: {source}")
    print(f"{'epoch':>5} {'train_loss':>11} {'dev_loss':>9} {'dev_MER':>8} {'epoch_min':>9}")
    for r in rows:
        mer = f"{r['dev/MER']:.4f}" if r["dev/MER"] is not None else "-"
        mins = f"{r['time/epoch_minutes']:.2f}" if r["time/epoch_minutes"] is not None else "unavail."
        loss = f"{r['train/epoch_loss']:.4f}" if r["train/epoch_loss"] is not None else "-"
        dev_loss = f"{r['dev/loss']:.4f}" if r["dev/loss"] is not None else "-"
        print(f"{r['epoch']:>5} {loss:>11} {dev_loss:>9} {mer:>8} {mins:>9}")


# ---------------------------------------------------------------------------------------------
# update mode (existing run)
# ---------------------------------------------------------------------------------------------

def plan_existing_run_update(
    run: Any,
    *,
    group: str,
    tags: list[str],
    summary: dict[str, Any],
    stale_keys: tuple[str, ...],
) -> dict[str, Any]:
    """Diff between the run as it is and as it should be. Empty lists/None mean 'no change'."""
    current_tags = list(getattr(run, "tags", None) or [])
    current_summary = dict(run.summary_metrics or {})
    plan: dict[str, Any] = {
        "group": None,
        "add_tags": [tag for tag in tags if tag not in current_tags],
        "set_summary": {},
        "remove_summary": [],
    }
    current_group = getattr(run, "group", None)
    if current_group != group:
        plan["group"] = (current_group, group)
    for key, value in summary.items():
        if value is None:
            continue
        if key not in current_summary or current_summary[key] != value:
            plan["set_summary"][key] = (current_summary.get(key), value)
    plan["remove_summary"] = [
        key for key in stale_keys if key in current_summary and key not in summary
    ]
    return plan


def plan_is_empty(plan: dict[str, Any]) -> bool:
    return not (plan["group"] or plan["add_tags"] or plan["set_summary"] or plan["remove_summary"])


def print_plan(plan: dict[str, Any]) -> None:
    if plan_is_empty(plan):
        print("Existing run already matches: nothing to change.")
        return
    if plan["group"]:
        print(f"  group: {plan['group'][0]!r} -> {plan['group'][1]!r}")
    if plan["add_tags"]:
        print(f"  add tags: {plan['add_tags']}")
    for key, (old, new) in plan["set_summary"].items():
        print(f"  summary[{key!r}]: {old!r} -> {new!r}")
    for key in plan["remove_summary"]:
        print(f"  remove summary[{key!r}] (would be mislabelled)")


def apply_existing_run_update(run: Any, plan: dict[str, Any]) -> None:
    """One Public API write: group/tags/summary only. History, config and notes are untouched."""
    if plan["group"]:
        run.group = plan["group"][1]
    if plan["add_tags"]:
        run.tags = list(run.tags or []) + plan["add_tags"]
    for key in plan["remove_summary"]:
        del run.summary[key]
    for key, (_, new) in plan["set_summary"].items():
        run.summary[key] = new
    run.update()  # sends tags, group and the full summary in upsertBucket


def update_existing_run(args, summary: dict[str, Any], stale_keys: tuple[str, ...]) -> None:
    import wandb

    path = f"{args.entity}/{args.project}/{args.run_id}"
    api = wandb.Api()
    try:
        run = api.run(path)
    except Exception as exc:  # the Public API raises different types across versions
        raise SystemExit(f"W&B run {path} not found or not accessible ({exc}). Nothing was created.")
    if run.name != args.name:
        raise SystemExit(
            f"Run {path} is named {run.name!r}, not {args.name!r}. Refusing to update the wrong "
            "run; check --run-id/--name."
        )
    plan = plan_existing_run_update(
        run, group=args.group, tags=args.tags, summary=summary, stale_keys=stale_keys,
    )
    print(f"\nExisting run {path} ({run.name}):")
    print_plan(plan)
    if plan_is_empty(plan):
        return
    if not args.yes:
        print("\nPreview only: nothing was changed. Re-run with --yes to apply.")
        return
    apply_existing_run_update(run, plan)
    remaining = plan_existing_run_update(
        api.run(path), group=args.group, tags=args.tags, summary=summary, stale_keys=stale_keys,
    )
    if plan_is_empty(remaining):
        print(f"\nUpdated {path}; re-read confirms it now matches. History was not touched.")
    else:
        print("\nWARNING: re-read still differs:")
        print_plan(remaining)


# ---------------------------------------------------------------------------------------------
# create mode (new run)
# ---------------------------------------------------------------------------------------------

def existing_runs_named(wandb_module, entity: str, project: str, name: str) -> list[Any]:
    api = wandb_module.Api()
    return list(api.runs(f"{entity}/{project}", filters={"display_name": name}))


def create_new_run(args, config: dict, rows: list[dict], summary: dict[str, Any]) -> None:
    import wandb

    if args.mode == "online" and not args.allow_duplicate_name:
        existing = existing_runs_named(wandb, args.entity, args.project, args.name)
        if existing:
            ids = ", ".join(run.id for run in existing)
            raise SystemExit(
                f"A run named {args.name!r} already exists in {args.entity}/{args.project} "
                f"(id: {ids}). Use --run-id to update it instead of creating a duplicate."
            )
    run = wandb.init(
        project=args.project,
        entity=args.entity,
        name=args.name,
        job_type="train",
        group=args.group,
        tags=args.tags,
        mode=args.mode,
        config={**config, "backfilled_from": str(args.run_dir),
                "backfilled_at": datetime.now().isoformat(timespec="seconds")},
        notes="Trained with W&B disabled; per-epoch history replayed from saved JSON. "
              "Per-step train loss was not saved, so only epoch-level curves exist. "
              "time/epoch_minutes: see summary time/timing_source.",
    )
    define_metric_axes(wandb)
    for r in rows:
        wandb.log({k: v for k, v in r.items() if v is not None})
    run.summary.update({key: value for key, value in summary.items() if value is not None})
    print(f"\nUploaded: {run.url}")
    run.finish()


# ---------------------------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True, help="training output_dir, e.g. checkpoints/ft_cs_dialogue_validated")
    ap.add_argument("--config", type=Path, default=None, help="create mode: the YAML the run was trained with")
    ap.add_argument("--name", required=True, help="W&B run name, e.g. A_clean (update mode: must match the run)")
    ap.add_argument("--run-id", default=None, help="UPDATE this existing run instead of creating one, e.g. 2mwhcmeh")
    ap.add_argument("--test-json", type=Path, default=None, help="Public Test result JSON")
    ap.add_argument("--project", default=os.environ.get("WANDB_PROJECT", DEFAULT_PROJECT))
    ap.add_argument("--entity", default=os.environ.get("WANDB_ENTITY", DEFAULT_ENTITY), help="W&B team/user that owns the project")
    ap.add_argument("--group", default=os.environ.get("WANDB_RUN_GROUP", DEFAULT_GROUP))
    ap.add_argument("--tags", type=parse_tags, default=list(DEFAULT_TAGS), help="comma-separated; update mode only adds")
    ap.add_argument("--mode", choices=("online", "offline", "disabled"), default=os.environ.get("WANDB_MODE", "online"),
                    help="create mode only")
    ap.add_argument("--dry-run", action="store_true", help="print what would be sent; do not import or contact W&B")
    ap.add_argument("--yes", action="store_true", help="update mode: apply the planned changes")
    ap.add_argument("--allow-duplicate-name", action="store_true",
                    help="create mode: create even if a run with this name exists (not recommended)")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(sys.argv[1:] if argv is None else argv)
    updating = args.run_id is not None
    if updating:
        if args.allow_duplicate_name:
            raise SystemExit("--allow-duplicate-name is a create-mode option; it cannot be used with --run-id")
        if args.mode != "online" and not args.dry_run:
            raise SystemExit(f"--run-id updates need online W&B; WANDB_MODE/--mode is {args.mode!r}")
    else:
        if args.yes:
            raise SystemExit("--yes only applies to --run-id updates")
        if args.config is None:
            raise SystemExit("--config is required when creating a new run")

    history = read_json(args.run_dir / "validation_progress.json")
    rows = build_history_rows(history, epoch_minutes(args.run_dir, len(history)))
    summary, stale_keys = build_summary(args.run_dir, history, rows, args.test_json)

    print(f"mode: {'UPDATE existing run ' + args.run_id if updating else 'CREATE new run ' + repr(args.name)}"
          f"  target: {args.entity}/{args.project}  group: {args.group}  tags: {args.tags}")
    print_table(rows, summary["time/timing_source"])
    print("summary:", json.dumps(summary, indent=2))
    if updating:
        print("history: not sent (update mode never appends history)")
    if args.dry_run:
        print("\n--dry-run: nothing sent to W&B.")
        return
    if updating:
        update_existing_run(args, summary, stale_keys)
    else:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        create_new_run(args, config, rows, summary)


if __name__ == "__main__":
    main()
