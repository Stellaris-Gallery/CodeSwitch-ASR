"""Put a finished training run into W&B from the files it saved (for runs trained with --disable-wandb).

Condition A was trained with W&B off. Its per-epoch history is still on disk, so this script can
replay it into W&B. A, A-noise and B then sit in one project and can be plotted on the same chart
with "epoch" as the x-axis.

TWO EXPLICIT MODES
    create  (no --run-id)   make ONE new run and replay the per-epoch history into it.
                            Refuses if a run with the same --name already exists in the project.
    update  (--run-id ID)   fix the metadata of an EXISTING run: group, tags (added, never removed)
                            and summary keys. Never appends history rows and never creates a run.
                            Without --yes it only shows the planned changes. With --yes it makes
                            two separate writes, because W&B has no atomic update of run fields
                            plus summary:
                              1. group/tags  via the Public API (`run.update()`);
                              2. summary     via `--summary-method api` (default: Public API
                                 upsert) or `--summary-method resume` (SDK
                                 `wandb.init(id=..., resume="must")`, which fails rather than
                                 create a run).
                            Each write is verified with FRESH Api reads (`Api.run()` caches Run
                            objects), polling up to --verify-timeout. Partial success is reported
                            and the script exits with status 2. Re-running it is idempotent: only
                            outstanding differences are written.
    --stale-key-policy      `remove` (default) asks W&B to delete mislabelled summary keys;
                            `deprecate` keeps them and adds `<key>_status` beside each one, and
                            prints a LIMITATION line every time instead of claiming deletion.
    --dry-run (either mode) prints what would be sent and does not import or contact W&B.

Observed on 2026-12-03 (wandb 0.31.0, backend api.forge.coreweave.com):
  * Public API summary additions were not visible right after the write but appeared later
    (propagation delay, more than about 2 minutes).
  * Removing `time/total_minutes` did not persist through either path: the Public API (full
    summary sent without the key, in the same mutation whose additions did persist) or SDK
    resume (explicit SummaryRecord.remove; offline check: the SDK does serialize it). The key
    was only ever written to the summary, never to history. Most likely the backend merges
    summary updates and ignores removals, so use `--stale-key-policy deprecate`.

What the update mode cannot do: rewrite history rows that were already logged, or the metric
axes recorded with them. An existing run keeps its logged curves; only its group, tags and
summary are changed.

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
    and checkpoint writing (plus small inter-epoch overhead), so it is only approximately
    comparable to live time/epoch_minutes. It says nothing about pure training time, so the
    training-only and Dev-only keys stay empty. Zero or negative intervals (reordered mtimes) are
    marked unavailable. Epoch 1 has no previous checkpoint and is left unavailable (the only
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
    # same command with --yes: applies the diff, then verifies it with fresh reads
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
    bad_marks: set[int] = set()  # indexes into marks whose timestamp cannot be trusted
    for index, (before, after) in enumerate(zip(marks, marks[1:]), start=1):
        if before is not None and after is not None and after <= before:
            # A copied/touched folder can reorder mtimes. Either endpoint may be the wrong one,
            # so every interval touching either endpoint is unreliable.
            print(f"WARNING: epoch {index + 1}: checkpoint mtime interval is "
                  f"{after - before:.1f}s (not positive); marking it and the adjacent "
                  "intervals unavailable", file=sys.stderr)
            bad_marks.update({index - 1, index})
    for index, (before, after) in enumerate(zip(marks, marks[1:]), start=1):
        if before is None or after is None or {index - 1, index} & bad_marks:
            out.append(None)
        else:
            out.append(round((after - before) / 60, 2))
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


def metadata_part(plan: dict[str, Any]) -> dict[str, Any]:
    return {"group": plan["group"], "add_tags": plan["add_tags"], "set_summary": {}, "remove_summary": []}


def summary_part(plan: dict[str, Any]) -> dict[str, Any]:
    return {"group": None, "add_tags": [], "set_summary": plan["set_summary"],
            "remove_summary": plan["remove_summary"]}


def apply_metadata_update(run: Any, plan: dict[str, Any]) -> None:
    """Group/tags through the Public API (one upsertBucket for the run fields).

    Note: wandb 0.31.0's ``Run.update()`` also re-sends the summary it currently holds, as a
    SECOND upsertBucket. The summary is left unmodified here, so that second call only
    re-sends the values it read. Summary changes are written separately and verified on their own.
    """
    if plan["group"]:
        run.group = plan["group"][1]
    if plan["add_tags"]:
        run.tags = list(run.tags or []) + plan["add_tags"]
    run.update()


def apply_summary_update_api(run: Any, plan: dict[str, Any]) -> None:
    """Summary through the Public API: HTTPSummary edits committed by ``summary.update()``."""
    for key in plan["remove_summary"]:
        del run.summary[key]
    for key, (_, new) in plan["set_summary"].items():
        run.summary[key] = new
    run.summary.update()


def apply_summary_update_resume(args, plan: dict[str, Any]) -> None:
    """Summary through the SDK: ``wandb.init(id=..., resume="must")``, edit summary, finish.

    This is the same write path that stored A_clean's original summary and that
    ``finetune evaluate --wandb-run-id`` uses. ``resume="must"`` fails instead of creating a run.
    No ``log()`` call is made, so no history row is added. Stats, console capture, code and git
    capture are switched off. The SDK still records the resume itself (the run's state goes back
    to running and then finished, and runtime bookkeeping keys may change).
    """
    import wandb

    settings = wandb.Settings(
        x_disable_stats=True, x_disable_meta=True, x_disable_machine_info=True,
        console="off", save_code=False, disable_code=True, disable_git=True,
        x_save_requirements=False,
    )
    run = wandb.init(entity=args.entity, project=args.project, id=args.run_id,
                     resume="must", mode="online", settings=settings)
    try:
        if run.name != args.name:
            raise SystemExit(f"Resumed run is named {run.name!r}, not {args.name!r}; not writing.")
        present = set(run.summary.keys())
        for key in plan["remove_summary"]:
            if key in present:
                del run.summary[key]
        run.summary.update({key: new for key, (_, new) in plan["set_summary"].items()})
    finally:
        run.finish()


STATUS_SUFFIX = "_status"


def deprecation_note(key: str, summary: dict[str, Any]) -> str:
    """Deterministic text (so re-runs are idempotent) for a stale key that cannot be removed."""
    timed = summary.get("time/timed_epochs", "?")
    return (f"LEGACY, DO NOT USE: {key} holds a partial total over epochs {timed} only; "
            f"use time/partial_total_minutes. Kept because the W&B backend did not apply "
            f"summary key removal (observed 2026-12-03, wandb 0.31.0).")


def apply_stale_key_policy(
    summary: dict[str, Any], stale_keys: tuple[str, ...], remote_keys: set[str], policy: str,
) -> tuple[dict[str, Any], tuple[str, ...], list[str]]:
    """Return (desired summary, keys to remove, limitation lines) for the chosen policy.

    remove     ask W&B to delete stale keys (default).
    deprecate  leave stale keys that are still present and add ``<key>_status`` next to each.
               This only adds keys, so existing metrics (dev/*, test/*, ours_test/*, ...) are
               not touched. The stale value stays visible, and the script says so every time.
    """
    if policy == "remove":
        return summary, stale_keys, []
    summary = dict(summary)
    limitations = []
    for key in stale_keys:
        if key in remote_keys:
            summary[key + STATUS_SUFFIX] = deprecation_note(key, summary)
            limitations.append(
                f"LIMITATION: summary[{key!r}] is still present (not deleted); it is marked by "
                f"summary[{key + STATUS_SUFFIX!r}]."
            )
    return summary, (), limitations


def read_fresh_plan(args, summary: dict[str, Any], stale_keys: tuple[str, ...]) -> dict[str, Any]:
    """Re-read the run with a NEW Api object. ``wandb.Api().run(path)`` caches the Run object per
    path, so re-reading through the same Api returns the locally edited object, not the server's
    state (this caused a false "confirmed" message before)."""
    import wandb

    api = wandb.Api()
    api.flush()
    run = api.run(f"{args.entity}/{args.project}/{args.run_id}")
    return plan_existing_run_update(
        run, group=args.group, tags=args.tags, summary=summary, stale_keys=stale_keys,
    )


def wait_for_persistence(
    args, summary: dict[str, Any], stale_keys: tuple[str, ...], *, part, label: str,
    sleep=None, clock=None,
) -> bool:
    """Poll fresh reads until ``part(plan)`` is empty or ``--verify-timeout`` expires.

    Prints every observation, so a backend propagation delay ("persisted after Ns") can be told
    apart from a write that never persisted ("still outstanding after timeout").
    """
    import time

    sleep = sleep or time.sleep
    clock = clock or time.monotonic
    start = clock()
    attempt = 0
    while True:
        attempt += 1
        remaining = part(read_fresh_plan(args, summary, stale_keys))
        elapsed = clock() - start
        if plan_is_empty(remaining):
            print(f"  {label}: persisted (fresh read #{attempt}, {elapsed:.0f}s after write)")
            return True
        if elapsed >= args.verify_timeout:
            print(f"  {label}: NOT persisted after {elapsed:.0f}s ({attempt} fresh reads); still outstanding "
                  "(additions have appeared only after more than 2 min before, so check with a "
                  "read-only preview later before writing again):")
            print_plan(remaining)
            return False
        sleep(min(args.verify_interval, max(args.verify_timeout - elapsed, 0)))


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
    summary, stale_keys, limitations = apply_stale_key_policy(
        summary, stale_keys, set(run.summary_metrics or {}), args.stale_key_policy,
    )
    plan = plan_existing_run_update(
        run, group=args.group, tags=args.tags, summary=summary, stale_keys=stale_keys,
    )
    print(f"\nExisting run {path} ({run.name}):")
    print_plan(plan)
    for line in limitations:
        print(line)
    if plan_is_empty(plan):
        return
    if not args.yes:
        print("\nPreview only: nothing was changed. Re-run with --yes to apply.")
        return

    # Two separate writes (W&B has no atomic run+summary update); each is verified on its own
    # with fresh reads, and partial success is reported as such.
    results: dict[str, bool] = {}

    def write_and_verify(name: str, write, part) -> None:
        try:
            write()
        except SystemExit:
            raise
        except Exception as exc:  # report and still verify: the write may have half-applied
            print(f"  {name}: write raised {type(exc).__name__}: {exc}")
        results[name] = wait_for_persistence(args, summary, stale_keys, part=part, label=name)

    if not plan_is_empty(metadata_part(plan)):
        print("\n[1/2] metadata (group/tags) via Public API run.update() ...")
        write_and_verify("metadata", lambda: apply_metadata_update(run, plan), metadata_part)
    if not plan_is_empty(summary_part(plan)):
        print(f"\n[2/2] summary via {args.summary_method!r} ...")
        if args.summary_method == "api":
            write = lambda: apply_summary_update_api(run, plan)  # noqa: E731
        else:
            write = lambda: apply_summary_update_resume(args, plan)  # noqa: E731
        write_and_verify("summary", write, summary_part)

    if all(results.values()):
        print(f"\nUpdated {path}: every planned change is visible in a fresh read. "
              "No history rows were written.")
        for line in limitations:
            print(line)
        return
    failed = ", ".join(name for name, ok in results.items() if not ok)
    done = ", ".join(name for name, ok in results.items() if ok) or "nothing"
    print(f"\nPARTIAL UPDATE: persisted: {done}; NOT persisted: {failed}.")
    raise SystemExit(2)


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
    ap.add_argument("--summary-method", choices=("api", "resume"), default="api",
                    help="update mode: how summary keys are written. 'api' = Public API upsert "
                         "(default; additions persisted on our server, after a delay); 'resume' = "
                         "SDK wandb.init(resume='must')")
    ap.add_argument("--stale-key-policy", choices=("remove", "deprecate"), default="remove",
                    help="update mode: 'remove' asks W&B to delete mislabelled keys; 'deprecate' "
                         "keeps them and adds '<key>_status' (use when removal does not persist)")
    ap.add_argument("--verify-timeout", type=float, default=600.0,
                    help="update mode: seconds to poll fresh reads for each write (default 600)")
    ap.add_argument("--verify-interval", type=float, default=10.0,
                    help="update mode: seconds between fresh reads (default 10)")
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
        if args.stale_key_policy != "remove":
            raise SystemExit("--stale-key-policy only applies to --run-id updates")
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
        if args.stale_key_policy == "deprecate":
            for key in stale_keys:
                print(f"stale key policy 'deprecate': if the run still has {key!r}, it is kept "
                      f"and {key + STATUS_SUFFIX!r} is added")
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
