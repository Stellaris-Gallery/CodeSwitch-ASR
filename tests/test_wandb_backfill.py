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


# Realistic W&B doubles: the REAL wandb.apis.public.Run object (wandb 0.31.0) talks to a fake
# GraphQL backend that keeps the persisted state separately from any client-side object.

import wandb.apis.public.summary  # noqa: F401  (import the real module before faking `wandb`)
from wandb.apis.public.runs import Run as PublicRun

RUN_PATH = "codeswitch-asr/codeswitch-asr/2mwhcmeh"


class Backend:
    """Persisted server state + knobs for the failure modes seen on the workstation."""

    def __init__(self, *, group=None, tags=("backfilled",), summary=None):
        self.state = {
            "id": "storage-1", "name": "2mwhcmeh", "displayName": "A_clean", "state": "finished",
            "tags": list(tags), "group": group, "jobType": "train", "description": None,
            "notes": None, "config": json.dumps({"lr": {"value": 0.0001, "desc": None}}),
            "summaryMetrics": json.dumps(summary if summary is not None else {
                "best/epoch": 5, "best/dev_MER": 0.211120, "test/MER": 0.232746,
                "time/total_minutes": 115.1, "_step": 4, "dev/MER": 0.25}),
            "systemMetrics": "{}", "projectId": 1, "user": {"name": "charlie"},
        }
        self.drop_api_summary = False   # server accepts the summary upsert but does not keep it
        self.merge_summary = False      # server merges summary writes and ignores removals
                                        # (what the workstation observed on 2026-12-03)
        self.lag_reads = 0              # next N reads after a write return the old snapshot
        self.mutations = []
        self.resume_inits = []
        self.history_rows = 0
        self._stale = None
        self._stale_left = 0

    def summary(self):
        return json.loads(self.state["summaryMetrics"])

    def store_summary(self, new):
        if self.merge_summary:
            new = {**self.summary(), **new}
        self.state["summaryMetrics"] = json.dumps(new)

    def _wrote(self, before):
        if self.lag_reads:
            self._stale, self._stale_left = before, self.lag_reads

    def execute_graphql(self, query, variables=None):
        variables = variables or {}
        if "upsertBucket" in query:
            self.mutations.append(dict(variables))
            before = json.loads(json.dumps(self.state))
            if variables.get("tags") is not None:
                self.state["tags"] = variables["tags"]
            if "groupName" in variables:
                self.state["group"] = variables["groupName"]
            if variables.get("summaryMetrics") is not None and not self.drop_api_summary:
                self.store_summary(json.loads(variables["summaryMetrics"]))
            self._wrote(before)
            return {"upsertBucket": {"bucket": {"id": self.state["id"]}}}
        if self._stale_left:
            self._stale_left -= 1
            return {"project": {"run": json.loads(json.dumps(self._stale))}}
        return {"project": {"run": json.loads(json.dumps(self.state))}}


class CachingApi:
    """Like wandb.Api: run(path) returns the SAME cached Run object until flush()."""

    def __init__(self, backend=None, runs_by_name=None):
        self.backend = backend if isinstance(backend, Backend) else None
        self.runs_by_name = runs_by_name or {}
        self._runs = {}

    def flush(self):
        self._runs = {}

    def run(self, path):
        if self.backend is None or path != RUN_PATH:
            raise ValueError(f"Could not find run {path}")
        if path not in self._runs:
            entity, project, run_id = path.split("/")
            self._runs[path] = PublicRun(self.backend, entity, project, run_id, lazy=False)
        return self._runs[path]

    def runs(self, path, filters=None):
        return self.runs_by_name.get(filters["display_name"], [])


FakeApi = CachingApi


class SDKSummary:
    def __init__(self, data):
        self.data = dict(data)

    def keys(self):
        return self.data.keys()

    def __delitem__(self, key):
        del self.data[key]

    def update(self, values):
        self.data.update(values)


def install_fake_wandb(monkeypatch, backend, runs_by_name=None, *, resume_error=None,
                       resume_persists=True):
    calls = {"init": 0, "apis": 0}

    class SDKRun:
        def __init__(self, kwargs):
            self.name = backend.state["displayName"]
            self.summary = SDKSummary(backend.summary())

        def log(self, *args, **kwargs):
            backend.history_rows += 1
            raise AssertionError("update mode must never log history")

        def finish(self):
            if resume_persists:
                before = json.loads(json.dumps(backend.state))
                backend.store_summary(self.summary.data)
                backend._wrote(before)

    class FakeWandb:
        @staticmethod
        def Api():
            calls["apis"] += 1
            return CachingApi(backend, runs_by_name)

        @staticmethod
        def Settings(**kwargs):
            return kwargs

        @staticmethod
        def init(**kwargs):
            calls["init"] += 1
            backend.resume_inits.append(kwargs)
            if kwargs.get("resume") != "must" or kwargs.get("id") != "2mwhcmeh":
                raise AssertionError(f"unexpected init {kwargs}")
            if resume_error is not None:
                raise resume_error
            return SDKRun(kwargs)

        @staticmethod
        def log(*args, **kwargs):
            raise AssertionError("update mode must never log history")

    monkeypatch.setitem(sys.modules, "wandb", FakeWandb)
    # Exercise online-mode logic only against the fake SDK, even in disabled CI.
    monkeypatch.setenv("WANDB_MODE", "online")
    return calls


@pytest.fixture(autouse=True)
def _wandb_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("WANDB_DIR", str(tmp_path / "wandb-cache"))


def update_argv(run_dir, test_json, *extra):
    return ["--run-id", "2mwhcmeh", "--name", "A_clean", "--run-dir", str(run_dir),
            "--test-json", str(test_json), "--entity", "codeswitch-asr",
            "--project", "codeswitch-asr", "--group", "condition-comparison",
            "--verify-interval", "0", *extra]


def test_api_summary_dropped_by_server_is_partial_not_confirmed(monkeypatch, tmp_path, capsys):
    """Reproduces the workstation failure: the old code printed 'confirms' from a cached object."""
    run_dir, test_json = make_condition_a_run(tmp_path)
    backend = Backend()
    backend.drop_api_summary = True
    install_fake_wandb(monkeypatch, backend)

    with pytest.raises(SystemExit) as excinfo:
        backend_main = backfill.main
        backend_main(update_argv(run_dir, test_json, "--yes", "--summary-method", "api",
                                 "--verify-timeout", "0"))
    assert excinfo.value.code == 2
    out = capsys.readouterr().out
    assert "metadata: persisted" in out
    assert "summary: NOT persisted" in out and "PARTIAL UPDATE" in out
    assert "every planned change is visible" not in out
    # The client DID send the new summary; the server dropped it.
    sent = [json.loads(m["summaryMetrics"]) for m in backend.mutations if m.get("summaryMetrics")]
    assert any("time/partial_total_minutes" in s for s in sent)
    assert "time/partial_total_minutes" not in backend.summary()
    assert backend.state["group"] == "condition-comparison"
    assert backend.state["tags"] == ["backfilled", "A"]


def test_resume_summary_persists_and_fresh_process_is_noop(monkeypatch, tmp_path, capsys):
    """State after the partial live update: group/tags done, summary outstanding."""
    run_dir, test_json = make_condition_a_run(tmp_path)
    backend = Backend(group="condition-comparison", tags=("backfilled", "A"))
    calls = install_fake_wandb(monkeypatch, backend)

    backfill.main(update_argv(run_dir, test_json, "--yes", "--verify-timeout", "0",
                              "--summary-method", "resume"))

    out = capsys.readouterr().out
    assert "[1/2] metadata" not in out  # already persisted: not re-sent
    assert "summary: persisted" in out and "every planned change is visible" in out
    assert backend.mutations == []      # no Public API write at all
    (init,) = backend.resume_inits
    assert (init["resume"], init["id"], init["mode"]) == ("must", "2mwhcmeh", "online")
    assert init["settings"]["x_disable_stats"] is True
    summary = backend.summary()
    assert summary["time/partial_total_minutes"] == pytest.approx(115.1)
    assert summary["time/timing_source"] == "checkpoint_mtime_interval"
    assert "time/total_minutes" not in summary
    assert summary["_step"] == 4 and summary["dev/MER"] == 0.25  # untouched keys kept
    assert backend.history_rows == 0

    # A brand-new process (new Api objects) now sees nothing to do and writes nothing.
    backfill.main(update_argv(run_dir, test_json, "--yes", "--summary-method", "resume"))
    assert "already matches" in capsys.readouterr().out
    assert calls["init"] == 1 and backend.mutations == []


def test_verification_uses_fresh_api_objects(monkeypatch, tmp_path):
    run_dir, test_json = make_condition_a_run(tmp_path)
    backend = Backend()
    calls = install_fake_wandb(monkeypatch, backend)
    backfill.main(update_argv(run_dir, test_json, "--yes", "--verify-timeout", "0"))
    assert calls["apis"] >= 3  # initial read + one fresh Api per verification phase


def test_read_lag_is_reported_as_delay_then_persisted(monkeypatch, tmp_path, capsys):
    run_dir, test_json = make_condition_a_run(tmp_path)
    backend = Backend(group="condition-comparison", tags=("backfilled", "A"))
    backend.lag_reads = 2
    install_fake_wandb(monkeypatch, backend)
    backfill.main(update_argv(run_dir, test_json, "--yes", "--verify-timeout", "600"))
    assert "summary: persisted (fresh read #3" in capsys.readouterr().out


def test_summary_write_error_after_metadata_reports_partial(monkeypatch, tmp_path, capsys):
    run_dir, test_json = make_condition_a_run(tmp_path)
    backend = Backend()
    install_fake_wandb(monkeypatch, backend, resume_error=RuntimeError("network down"))
    with pytest.raises(SystemExit) as excinfo:
        backfill.main(update_argv(run_dir, test_json, "--yes", "--verify-timeout", "0",
                                  "--summary-method", "resume"))
    assert excinfo.value.code == 2
    out = capsys.readouterr().out
    assert "summary: write raised RuntimeError: network down" in out
    assert "persisted: metadata; NOT persisted: summary" in out
    assert backend.state["group"] == "condition-comparison"


def test_update_without_yes_is_read_only_preview(monkeypatch, tmp_path, capsys):
    run_dir, test_json = make_condition_a_run(tmp_path)
    backend = Backend()
    calls = install_fake_wandb(monkeypatch, backend)
    backfill.main(update_argv(run_dir, test_json))
    assert backend.mutations == [] and calls["init"] == 0
    assert "Preview only" in capsys.readouterr().out


def test_update_of_missing_run_fails_without_creating_one(monkeypatch, tmp_path):
    run_dir, test_json = make_condition_a_run(tmp_path)
    calls = install_fake_wandb(monkeypatch, None)
    with pytest.raises(SystemExit, match="Nothing was created"):
        backfill.main(update_argv(run_dir, test_json, "--yes"))
    assert calls["init"] == 0


def test_update_refuses_when_run_name_does_not_match(monkeypatch, tmp_path):
    run_dir, test_json = make_condition_a_run(tmp_path)
    backend = Backend()
    backend.state["displayName"] = "something_else"
    calls = install_fake_wandb(monkeypatch, backend)
    with pytest.raises(SystemExit, match="Refusing to update the wrong run"):
        backfill.main(update_argv(run_dir, test_json, "--yes"))
    assert backend.mutations == [] and calls["init"] == 0


def test_non_positive_mtime_intervals_are_unavailable(tmp_path, capsys):
    """A reordered timestamp corrupts both intervals that share it, so both become unavailable."""
    run_dir, _ = make_condition_a_run(tmp_path)
    state3 = run_dir / "epoch-3" / "training_state.pt"
    state2_mtime = (run_dir / "epoch-2" / "training_state.pt").stat().st_mtime
    os.utime(state3, (state2_mtime - 5, state2_mtime - 5))
    assert backfill.epoch_minutes(run_dir, 5) == [None, None, None, None, 28.4]
    assert "not positive" in capsys.readouterr().err

    os.utime(state3, (state2_mtime, state2_mtime))  # zero-length interval
    assert backfill.epoch_minutes(run_dir, 5) == [None, None, None, None, 28.4]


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

    calls = install_fake_wandb(monkeypatch, None, runs_by_name={"A_clean": [Existing()]})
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
            return CachingApi(None)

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
    (["--config", "c.yaml", "--stale-key-policy", "deprecate"], "only applies to --run-id"),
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


# ---- round 2: removal ignored by the backend; documented deprecation fallback ---------------

def round2_backend(**extra):
    """A_clean after round 1 + delayed persistence: everything done except the stale key."""
    summary = {"best/epoch": 5, "best/dev_MER": 0.211120, "best_dev/MER/CN": 0.2,
               "best_dev/MER/EN": 0.25, "best_dev/MER/MIX": 0.22, "test/MER": 0.232746,
               "test/loss": 1.1, "test/MER/CN": 0.21, "test/MER/EN": 0.3, "test/MER/MIX": 0.24,
               "time/timing_source": "checkpoint_mtime_interval", "time/timed_epochs": "2,3,4,5",
               "time/mean_timed_epoch_minutes": 28.775, "time/partial_total_minutes": 115.1,
               "time/untimed_epochs": "1", "time/total_minutes": 115.1,
               "ours_test/MER": 0.41, "ours_test/MER/MIX": 0.45, "_step": 4, "dev/MER": 0.25}
    summary.update(extra)
    backend = Backend(group="condition-comparison", tags=("backfilled", "A"), summary=summary)
    backend.merge_summary = True
    return backend


@pytest.mark.parametrize("method", ["api", "resume"])
def test_removal_ignored_by_backend_is_reported_not_passed(monkeypatch, tmp_path, capsys, method):
    run_dir, test_json = make_condition_a_run(tmp_path)
    backend = round2_backend()
    install_fake_wandb(monkeypatch, backend)
    with pytest.raises(SystemExit) as excinfo:
        backfill.main(update_argv(run_dir, test_json, "--yes", "--verify-timeout", "0",
                                  "--summary-method", method))
    assert excinfo.value.code == 2
    out = capsys.readouterr().out
    assert "remove summary['time/total_minutes']" in out and "PARTIAL UPDATE" in out
    assert backend.summary()["time/total_minutes"] == 115.1


def test_deprecate_policy_adds_status_preserves_metrics_and_is_idempotent(
    monkeypatch, tmp_path, capsys
):
    run_dir, test_json = make_condition_a_run(tmp_path)
    backend = round2_backend()
    before = backend.summary()
    calls = install_fake_wandb(monkeypatch, backend)

    backfill.main(update_argv(run_dir, test_json, "--stale-key-policy", "deprecate"))
    preview = capsys.readouterr().out
    assert "summary['time/total_minutes_status']: None ->" in preview
    assert "remove summary" not in preview
    assert "LIMITATION: summary['time/total_minutes'] is still present (not deleted)" in preview
    assert backend.mutations == []

    backfill.main(update_argv(run_dir, test_json, "--yes", "--verify-timeout", "0",
                              "--stale-key-policy", "deprecate"))
    out = capsys.readouterr().out
    assert "every planned change is visible" in out and "LIMITATION" in out
    after = backend.summary()
    added = {k: v for k, v in after.items() if k not in before}
    assert list(added) == ["time/total_minutes_status"]
    assert "LEGACY, DO NOT USE" in added["time/total_minutes_status"]
    assert "epochs 2,3,4,5" in added["time/total_minutes_status"]
    assert {k: after[k] for k in before} == before  # ours_test/*, test/*, stale key: unchanged
    assert backend.history_rows == 0 and calls["init"] == 0

    writes = len(backend.mutations)
    backfill.main(update_argv(run_dir, test_json, "--yes", "--stale-key-policy", "deprecate"))
    out = capsys.readouterr().out
    assert "already matches" in out and "LIMITATION" in out
    assert len(backend.mutations) == writes


def test_deprecate_policy_adds_nothing_when_stale_key_is_absent(monkeypatch, tmp_path, capsys):
    run_dir, test_json = make_condition_a_run(tmp_path)
    backend = round2_backend()
    data = backend.summary()
    del data["time/total_minutes"]
    backend.state["summaryMetrics"] = json.dumps(data)
    install_fake_wandb(monkeypatch, backend)
    backfill.main(update_argv(run_dir, test_json, "--stale-key-policy", "deprecate"))
    out = capsys.readouterr().out
    assert "already matches" in out and "LIMITATION" not in out


def test_deprecate_dry_run_is_local(monkeypatch, tmp_path, capsys):
    run_dir, test_json = make_condition_a_run(tmp_path)

    class Explodes:
        def __getattr__(self, name):
            raise AssertionError("--dry-run must not touch wandb")

    monkeypatch.setitem(sys.modules, "wandb", Explodes())
    backfill.main(update_argv(run_dir, test_json, "--dry-run", "--stale-key-policy", "deprecate"))
    out = capsys.readouterr().out
    assert "'time/total_minutes_status' is added" in out
