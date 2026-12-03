"""Upload a finished training run to W&B from the files it saved (for runs trained with --disable-wandb).

Condition A was trained with W&B off. Its per-epoch history is still on disk, so this script
replays it into a new W&B run. A, A-noise and B then sit in one project and can be plotted on
the same chart with "epoch" as the x-axis.

What it reads (all written by `codeswitch_asr.finetune train`):
    <run-dir>/validation_progress.json    one row per epoch: train loss, dev loss, dev MER
    <run-dir>/final_full_dev_metrics.json  best checkpoint on full dev, incl. MER per TAG
    <run-dir>/best_metrics.json            which epoch was best
    <run-dir>/train_exclusions.json        written when training starts  -> start time
    <run-dir>/epoch-N/training_state.pt    written when epoch N ends     -> end time of epoch N
Optional:
    --test-json   the JSON that `finetune evaluate --split public_test` printed, saved to a file

When exact per-epoch timings are present in validation_progress.json, they are used. For older
runs they are reconstructed from checkpoint file modification times; this measures total epoch
time including evaluation and checkpoint overhead, not pure training time. Missing intervals
remain unavailable. Run this on the original training folder because copying can reset mtimes.

Usage (from the repository root, on the workstation):
    uv run python scripts/wandb_backfill_run.py --run-dir checkpoints/ft_cs_dialogue_validated \
        --config configs/ft_cs_dialogue_validated.yaml --name A_clean --dry-run
    # check the printed table, then run again without --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import yaml

GROUPS = {"<CN>": "CN", "<EN>": "EN", "<MIX>": "MIX"}


def read_json(path: Path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def epoch_minutes(run_dir: Path, n_epochs: int) -> list[float | None]:
    """Minutes per epoch from file modification times; None where a file is missing."""
    marks: list[float | None] = []
    start = run_dir / "train_exclusions.json"
    marks.append(start.stat().st_mtime if start.is_file() else None)
    for n in range(1, n_epochs + 1):
        state = run_dir / f"epoch-{n}" / "training_state.pt"
        marks.append(state.stat().st_mtime if state.is_file() else None)
    out: list[float | None] = []
    for before, after in zip(marks, marks[1:]):
        out.append(round((after - before) / 60, 2) if before is not None and after is not None else None)
    return out


def group_mers(result: dict, prefix: str) -> dict[str, float]:
    """{'dev/MER/CN': ..., ...} from an evaluate() result's 'groups' dict."""
    out = {}
    for key, short in GROUPS.items():
        group = result.get("groups", {}).get(key)
        if group and group.get("mer") is not None:
            out[f"{prefix}/MER/{short}"] = group["mer"]
    return out


def build_history_rows(history: list[dict], recovered_minutes: list[float | None]) -> list[dict]:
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True, help="training output_dir, e.g. checkpoints/ft_cs_dialogue_validated")
    ap.add_argument("--config", type=Path, required=True, help="the YAML the run was trained with")
    ap.add_argument("--name", required=True, help="W&B run name, e.g. A_clean")
    ap.add_argument("--test-json", type=Path, default=None, help="saved output of `finetune evaluate --split public_test`")
    ap.add_argument("--project", default=os.environ.get("WANDB_PROJECT", "codeswitch-asr"))
    ap.add_argument("--entity", default=os.environ.get("WANDB_ENTITY", "codeswitch-asr"), help="W&B team/user that owns the project")
    ap.add_argument("--group", default=os.environ.get("WANDB_RUN_GROUP", "condition-comparison"))
    ap.add_argument("--mode", choices=("online", "offline", "disabled"), default=os.environ.get("WANDB_MODE", "online"))
    ap.add_argument("--dry-run", action="store_true", help="print what would be logged; do not contact W&B")
    args = ap.parse_args()

    history = read_json(args.run_dir / "validation_progress.json")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    minutes = epoch_minutes(args.run_dir, len(history))

    # ---- one row per epoch, with the same keys live training logs ----
    rows = build_history_rows(history, minutes)

    # ---- summary numbers: best epoch, per-TAG dev MER, public test ----
    summary: dict = {}
    best_path = args.run_dir / "best_metrics.json"
    if best_path.is_file():
        summary["best/epoch"] = read_json(best_path).get("epoch")
    final_dev_path = args.run_dir / "final_full_dev_metrics.json"
    if final_dev_path.is_file():
        final_dev = read_json(final_dev_path)
        summary["best/dev_MER"] = final_dev.get("mer")
        summary.update(group_mers(final_dev, "best_dev"))
    if args.test_json:
        test = read_json(args.test_json)
        summary["test/MER"] = test.get("mer")
        summary["test/loss"] = test.get("loss")
        summary.update(group_mers(test, "test"))
    known = [row["time/epoch_minutes"] for row in rows if row["time/epoch_minutes"] is not None]
    if known:
        total_key = (
            "time/total_minutes"
            if len(known) == len(rows)
            else "time/partial_total_minutes"
        )
        summary[total_key] = round(sum(known), 1)

    # ---- show it ----
    print(f"{'epoch':>5} {'train_loss':>11} {'dev_loss':>9} {'dev_MER':>8} {'minutes':>8}")
    for r in rows:
        mer = f"{r['dev/MER']:.4f}" if r["dev/MER"] is not None else "-"
        mins = f"{r['time/epoch_minutes']:.1f}" if r["time/epoch_minutes"] is not None else "-"
        print(f"{r['epoch']:>5} {r['train/epoch_loss']:>11.4f} {r['dev/loss']:>9.4f} {mer:>8} {mins:>8}")
    print("summary:", json.dumps(summary, indent=2))
    if args.dry_run:
        print("\n--dry-run: nothing sent to W&B.")
        return

    import wandb

    run = wandb.init(
        project=args.project,
        entity=args.entity,
        name=args.name,
        job_type="train",
        group=args.group,
        tags=["A", "backfilled"],
        mode=args.mode,
        config={**config, "backfilled_from": str(args.run_dir),
                "backfilled_at": datetime.now().isoformat(timespec="seconds")},
        notes="Trained with W&B disabled; per-epoch history replayed from saved JSON. "
              "Per-step train loss was not saved, so only epoch-level curves exist.",
    )
    # Plot epoch-level metrics against "epoch" (same as live runs), not W&B's internal step.
    wandb.define_metric("train/global_step")
    wandb.define_metric("train/*", step_metric="train/global_step")
    wandb.define_metric("epoch")
    for pattern in (
        "dev/*",
        "time/*",
        "train/epoch_loss",
        "train_subset/*",
        "dev_subset/*",
        "ctc/*",
        "fixed/*",
    ):
        wandb.define_metric(pattern, step_metric="epoch")
    for r in rows:
        wandb.log({k: v for k, v in r.items() if v is not None})
    for key, value in summary.items():
        if value is not None:
            run.summary[key] = value
    print(f"\nUploaded: {run.url}")
    run.finish()


if __name__ == "__main__":
    main()
