import importlib.util
import json
from pathlib import Path

import yaml

# Load the script by path: `scripts/` is not a package on sys.path when tests run through the
# `pytest` entry point (`uv run pytest`), only with `python -m pytest`.
_SCRIPT = Path(__file__).parents[1] / "scripts" / "wandb_backfill_run.py"
_spec = importlib.util.spec_from_file_location("wandb_backfill_run", _SCRIPT)
backfill = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(backfill)
build_history_rows = backfill.build_history_rows
main = backfill.main


def test_backfill_prefers_recorded_timings_and_preserves_unavailable_values():
    history = [
        {
            "epoch": 1,
            "train_epoch_loss": 1.25,
            "dev_selection_loss": 2.5,
            "dev_selection_mer": 0.3,
            "epoch_train_seconds": 120,
            "dev_eval_seconds": 60,
            "epoch_seconds": 185,
        },
        {
            "epoch": 2,
            "train_epoch_loss": 1.0,
            "dev_selection_loss": 2.0,
            "dev_selection_mer": 0.2,
        },
        {
            "epoch": 3,
            "train_epoch_loss": 0.9,
            "dev_selection_loss": 1.9,
            "dev_selection_mer": 0.1,
        },
    ]

    rows = build_history_rows(history, [99.0, None, 28.7])

    assert rows[0]["time/epoch_train_minutes"] == 2
    assert rows[0]["time/dev_eval_minutes"] == 1
    assert rows[0]["time/epoch_minutes"] == 185 / 60
    assert rows[1]["time/epoch_train_minutes"] is None
    assert rows[1]["time/dev_eval_minutes"] is None
    assert rows[1]["time/epoch_minutes"] is None
    assert rows[2]["time/epoch_minutes"] == 28.7


def test_backfill_dry_run_does_not_initialize_wandb(monkeypatch, tmp_path, capsys):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "validation_progress.json").write_text(json.dumps([
        {
            "epoch": 1,
            "train_epoch_loss": 1.25,
            "dev_selection_loss": 2.5,
            "dev_selection_mer": 0.3,
        }
    ]))
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump({"run_name": "A"}))

    class FakeWandb:
        @staticmethod
        def init(**kwargs):
            raise AssertionError("dry-run must not initialize W&B")

    monkeypatch.setitem(__import__("sys").modules, "wandb", FakeWandb)
    monkeypatch.setattr(
        "sys.argv",
        [
            "wandb_backfill_run.py",
            "--run-dir", str(run_dir),
            "--config", str(config_path),
            "--name", "A",
            "--dry-run",
        ],
    )

    main()

    output = capsys.readouterr().out
    assert "--dry-run: nothing sent to W&B." in output
    assert "time/partial_total_minutes" not in output


# ---- Condition A layout, existing-run updates, duplicate prevention ------------------------

import os
import sys

import pytest


A_MINUTES = {2: 28.7, 3: 28.9, 4: 29.1, 5: 28.4}  # verified historical intervals


def make_condition_a_run(tmp_path):
    """A run folder shaped like checkpoints/ft_cs_dialogue_validated (no exact timings)."""
    run_dir = tmp_path / "ft_cs_dialogue_validated"
    run_dir.mkdir()
    history = [
        {"epoch": e, "train_epoch_loss": 2.0 / e, "dev_selection_scope": "dev_full",
         "dev_selection_loss": 1.0 / e, "dev_selection_mer": 0.3 - e / 100,
         "dev_full_loss": 1.0 / e, "dev_full_mer": 0.3 - e / 100}
        for e in range(1, 6)
    ]
    (run_dir / "validation_progress.json").write_text(json.dumps(history))
    (run_dir / "best_metrics.json").write_text(json.dumps({"epoch": 5}))
    (run_dir / "final_full_dev_metrics.json").write_text(json.dumps(
        {"mer": 0.211120, "loss": 0.9, "groups": {"<CN>": {"mer": 0.2}, "<EN>": {"mer": 0.25},
                                                    "<MIX>": {"mer": 0.22}}}))
    # train_exclusions.json exists but must NOT be used as epoch 1's start (start-up overhead)
    (run_dir / "train_exclusions.json").write_text("{}")
    os.utime(run_dir / "train_exclusions.json", (1_000, 1_000))
    stamp = 10_000.0
    for epoch in range(1, 6):
        state = run_dir / f"epoch-{epoch}" / "training_state.pt"
        state.parent.mkdir()
        state.write_bytes(b"")
        stamp += A_MINUTES.get(epoch, 30.0) * 60
        os.utime(state, (stamp, stamp))
    test_json = tmp_path / "A_clean_public_test_metrics.json"
    test_json.write_text(json.dumps(
        {"mer": 0.232746, "loss": 1.1, "groups": {"<CN>": {"mer": 0.21}, "<EN>": {"mer": 0.3},
                                                  "<MIX>": {"mer": 0.24}}}))
    return run_dir, test_json


def test_condition_a_timing_is_partial_and_never_fabricated(tmp_path):
    run_dir, test_json = make_condition_a_run(tmp_path)
    history = json.loads((run_dir / "validation_progress.json").read_text())
    rows = build_history_rows(history, backfill.epoch_minutes(run_dir, len(history)))
    assert [r["time/epoch_minutes"] for r in rows] == [None, 28.7, 28.9, 29.1, 28.4]
    assert all(r["time/epoch_train_minutes"] is None for r in rows)
    assert all(r["time/dev_eval_minutes"] is None for r in rows)

    summary, stale = backfill.build_summary(run_dir, history, rows, test_json)
    assert summary["time/timing_source"] == "checkpoint_mtime_interval"
    assert summary["time/partial_total_minutes"] == pytest.approx(115.1)
    assert summary["time/untimed_epochs"] == "1"
    assert "time/total_minutes" not in summary
    assert stale == ("time/total_minutes",)
    assert summary["best/epoch"] == 5
    assert summary["best/dev_MER"] == 0.211120
    assert summary["test/MER"] == 0.232746  # full precision, not rounded
    assert summary["test/MER/MIX"] == 0.24


def test_missing_checkpoint_keeps_both_adjacent_epochs_unavailable(tmp_path):
    run_dir, _ = make_condition_a_run(tmp_path)
    (run_dir / "epoch-3" / "training_state.pt").unlink()
    assert backfill.epoch_minutes(run_dir, 5) == [None, 28.7, None, None, 28.4]


class FakeSummary(dict):
    pass


class FakeRun:
    """Mimics wandb.apis.public.Run: attributes + summary + a single update() write."""

    def __init__(self, *, name="A_clean", group=None, tags=("backfilled",), summary=None):
        self.id = "2mwhcmeh"
        self.name = name
        self.group = group
        self.tags = list(tags)
        self.summary = FakeSummary(summary or {})
        self.update_calls = 0

    @property
    def summary_metrics(self):
        return dict(self.summary)

    def update(self):
        self.update_calls += 1


class FakeApi:
    def __init__(self, store, runs_by_name=None):
        self.store = store
        self.runs_by_name = runs_by_name or {}
        self.paths = []

    def run(self, path):
        self.paths.append(path)
        if path not in self.store:
            raise ValueError(f"Could not find run {path}")
        return self.store[path]

    def runs(self, path, filters=None):
        return self.runs_by_name.get(filters["display_name"], [])


def install_fake_wandb(monkeypatch, api):
    calls = {"init": 0}

    class FakeWandb:
        @staticmethod
        def Api():
            return api

        @staticmethod
        def init(**kwargs):
            calls["init"] += 1
            raise AssertionError("update mode must never call wandb.init")

        @staticmethod
        def log(*args, **kwargs):
            raise AssertionError("update mode must never log history")

    monkeypatch.setitem(sys.modules, "wandb", FakeWandb)
    return calls


def update_argv(run_dir, test_json, *extra):
    return ["--run-id", "2mwhcmeh", "--name", "A_clean", "--run-dir", str(run_dir),
            "--test-json", str(test_json), "--entity", "codeswitch-asr",
            "--project", "codeswitch-asr", "--group", "condition-comparison", *extra]


def test_update_existing_run_sets_group_tags_summary_without_history(monkeypatch, tmp_path, capsys):
    run_dir, test_json = make_condition_a_run(tmp_path)
    existing = FakeRun(summary={
        "best/epoch": 5, "test/MER": 0.232746,
        "time/total_minutes": 115.1,           # mislabelled by the first backfill
        "_step": 4, "dev/MER": 0.25,             # logged history summary: must be preserved
    })
    path = "codeswitch-asr/codeswitch-asr/2mwhcmeh"
    api = FakeApi({path: existing})
    calls = install_fake_wandb(monkeypatch, api)

    backfill.main(update_argv(run_dir, test_json, "--yes"))

    assert calls["init"] == 0
    assert existing.update_calls == 1
    assert existing.group == "condition-comparison"
    assert existing.tags == ["backfilled", "A"]  # existing tags kept, missing ones added
    assert "time/total_minutes" not in existing.summary
    assert existing.summary["time/partial_total_minutes"] == pytest.approx(115.1)
    assert existing.summary["_step"] == 4 and existing.summary["dev/MER"] == 0.25
    out = capsys.readouterr().out
    assert "re-read confirms it now matches" in out

    # Second run: idempotent, no write at all.
    backfill.main(update_argv(run_dir, test_json, "--yes"))
    assert existing.update_calls == 1
    assert "already matches" in capsys.readouterr().out


def test_update_without_yes_is_read_only_preview(monkeypatch, tmp_path, capsys):
    run_dir, test_json = make_condition_a_run(tmp_path)
    existing = FakeRun()
    api = FakeApi({"codeswitch-asr/codeswitch-asr/2mwhcmeh": existing})
    install_fake_wandb(monkeypatch, api)

    backfill.main(update_argv(run_dir, test_json))

    assert existing.update_calls == 0
    assert existing.group is None and existing.tags == ["backfilled"]
    assert "Preview only" in capsys.readouterr().out


def test_update_of_missing_run_fails_without_creating_one(monkeypatch, tmp_path):
    run_dir, test_json = make_condition_a_run(tmp_path)
    calls = install_fake_wandb(monkeypatch, FakeApi({}))
    with pytest.raises(SystemExit, match="Nothing was created"):
        backfill.main(update_argv(run_dir, test_json, "--yes"))
    assert calls["init"] == 0


def test_update_refuses_when_run_name_does_not_match(monkeypatch, tmp_path):
    run_dir, test_json = make_condition_a_run(tmp_path)
    existing = FakeRun(name="something_else")
    install_fake_wandb(monkeypatch, FakeApi({"codeswitch-asr/codeswitch-asr/2mwhcmeh": existing}))
    with pytest.raises(SystemExit, match="Refusing to update the wrong run"):
        backfill.main(update_argv(run_dir, test_json, "--yes"))
    assert existing.update_calls == 0


def test_update_dry_run_never_imports_wandb(monkeypatch, tmp_path, capsys):
    run_dir, test_json = make_condition_a_run(tmp_path)

    class Explodes:
        def __getattr__(self, name):
            raise AssertionError("--dry-run must not touch wandb")

    monkeypatch.setitem(sys.modules, "wandb", Explodes())
    monkeypatch.setenv("WANDB_MODE", "offline")  # dry-run is fully local even then
    backfill.main(update_argv(run_dir, test_json, "--dry-run"))
    out = capsys.readouterr().out
    assert "--dry-run: nothing sent to W&B." in out
    assert "UPDATE existing run 2mwhcmeh" in out
    assert "history: not sent" in out


def test_create_refuses_duplicate_run_name(monkeypatch, tmp_path):
    run_dir, test_json = make_condition_a_run(tmp_path)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump({"run_name": "A"}))

    class Existing:
        id = "2mwhcmeh"

    calls = install_fake_wandb(monkeypatch, FakeApi({}, runs_by_name={"A_clean": [Existing()]}))
    with pytest.raises(SystemExit, match="Use --run-id"):
        backfill.main(["--run-dir", str(run_dir), "--config", str(config_path), "--name", "A_clean",
                       "--test-json", str(test_json), "--mode", "online"])
    assert calls["init"] == 0


def test_create_logs_history_once_with_shared_axes(monkeypatch, tmp_path):
    run_dir, test_json = make_condition_a_run(tmp_path)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump({"run_name": "A"}))
    logged, defined, init_kwargs = [], [], {}

    class Run:
        summary = {}
        url = "https://example.invalid/run"

        def finish(self):
            pass

    class FakeWandb:
        @staticmethod
        def Api():
            return FakeApi({})

        @staticmethod
        def init(**kwargs):
            init_kwargs.update(kwargs)
            return Run()

        @staticmethod
        def define_metric(name, **kwargs):
            defined.append((name, kwargs.get("step_metric")))

        @staticmethod
        def log(row):
            logged.append(row)

    monkeypatch.setitem(sys.modules, "wandb", FakeWandb)
    backfill.main(["--run-dir", str(run_dir), "--config", str(config_path), "--name", "A_new",
                   "--test-json", str(test_json), "--mode", "online"])
    assert len(logged) == 5
    assert "time/epoch_minutes" not in logged[0]  # epoch 1 unavailable, not zero/estimated
    assert logged[1]["time/epoch_minutes"] == 28.7
    assert all("time/epoch_train_minutes" not in row for row in logged)
    assert ("train/epoch_loss", "epoch") in defined
    assert ("train/*", "train/global_step") not in defined
    assert init_kwargs["group"] == "condition-comparison"
    assert init_kwargs["tags"] == ["A", "backfilled"]
    assert Run.summary["time/partial_total_minutes"] == pytest.approx(115.1)


@pytest.mark.parametrize("argv, message", [
    (["--yes"], "only applies to --run-id"),
    ([], "--config is required"),
    (["--run-id", "x", "--allow-duplicate-name"], "create-mode option"),
    (["--run-id", "x", "--mode", "offline"], "need online W&B"),
])
def test_conflicting_backfill_options_are_rejected(tmp_path, argv, message):
    run_dir, _ = make_condition_a_run(tmp_path)
    with pytest.raises(SystemExit, match=message):
        backfill.main(["--run-dir", str(run_dir), "--name", "A_clean", *argv])


def test_backfill_env_overrides_target(monkeypatch):
    monkeypatch.setenv("WANDB_ENTITY", "other-team")
    monkeypatch.setenv("WANDB_PROJECT", "other-project")
    monkeypatch.setenv("WANDB_RUN_GROUP", "other-group")
    args = backfill.build_arg_parser().parse_args(["--run-dir", "x", "--name", "n"])
    assert (args.entity, args.project, args.group) == ("other-team", "other-project", "other-group")
