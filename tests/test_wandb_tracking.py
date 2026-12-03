"""Offline tests for the shared W&B conventions (no network, no credentials)."""

from fnmatch import fnmatchcase

import pytest

from codeswitch_asr.wandb_tracking import (
    EPOCH_LEVEL_METRICS,
    STEP_LEVEL_METRICS,
    best_dev_summary,
    public_test_summary,
    resolve_target,
    timing_summary,
)


def test_step_and_epoch_axes_never_overlap():
    """train/epoch_loss must not also match a step-level definition (axis ambiguity)."""
    for step_metric in STEP_LEVEL_METRICS:
        assert not any(fnmatchcase(step_metric, pattern) for pattern in EPOCH_LEVEL_METRICS)
    epoch_names = ["train/epoch_loss", "dev/MER", "time/epoch_minutes", "fixed/MER"]
    for name in epoch_names:
        assert name not in STEP_LEVEL_METRICS
        assert any(fnmatchcase(name, pattern) for pattern in EPOCH_LEVEL_METRICS)


def test_resolve_target_precedence_cli_env_config_default():
    config = {"entity": "cfg-entity", "project": "cfg-project", "group": "cfg-group", "mode": "online"}
    env = {"WANDB_ENTITY": "env-entity", "WANDB_PROJECT": "env-project",
           "WANDB_RUN_GROUP": "env-group", "WANDB_MODE": "offline"}
    assert resolve_target(config, environ={}) == {
        "entity": "cfg-entity", "project": "cfg-project", "group": "cfg-group", "mode": "online",
    }
    assert resolve_target(config, environ=env) == {
        "entity": "env-entity", "project": "env-project", "group": "env-group", "mode": "offline",
    }
    assert resolve_target(config, entity="cli", project="cli-p", environ=env)["entity"] == "cli"
    assert resolve_target(config, entity="cli", project="cli-p", environ=env)["project"] == "cli-p"


def test_resolve_target_defaults_to_shared_team_when_config_has_no_entity():
    """The validated Condition A YAML has no entity; resume must still target the team."""
    target = resolve_target({"project": "codeswitch-asr", "enabled": False}, environ={})
    assert target["entity"] == "codeswitch-asr"
    assert target["project"] == "codeswitch-asr"


def test_timing_summary_labels_partial_totals_and_keeps_missing_epochs_missing():
    summary, stale = timing_summary(
        [(1, None), (2, 28.7), (3, 28.9), (4, 29.1), (5, 28.4)],
        source="checkpoint_mtime_interval",
    )
    assert summary["time/partial_total_minutes"] == pytest.approx(115.1)
    assert summary["time/mean_timed_epoch_minutes"] == pytest.approx(28.775)
    assert summary["time/timed_epochs"] == "2,3,4,5"
    assert summary["time/untimed_epochs"] == "1"
    assert summary["time/timing_source"] == "checkpoint_mtime_interval"
    assert "time/total_minutes" not in summary
    assert stale == ("time/total_minutes",)


def test_timing_summary_complete_and_empty():
    summary, stale = timing_summary([(1, 2.0), (2, 3.0)], source="perf_counter")
    assert summary["time/total_minutes"] == 5.0
    assert "time/partial_total_minutes" not in summary
    assert "time/partial_total_minutes" in stale
    summary, _ = timing_summary([(1, None)], source="checkpoint_mtime_interval")
    assert summary == {"time/timing_source": "checkpoint_mtime_interval"}


def test_summary_helpers_preserve_full_precision():
    result = {"mer": 0.232746123456, "loss": 1.23456789,
              "groups": {"<CN>": {"mer": 0.1}, "<EN>": {"mer": None}, "<MIX>": {"mer": 0.3}}}
    assert public_test_summary(result) == {
        "test/MER": 0.232746123456, "test/loss": 1.23456789,
        "test/MER/CN": 0.1, "test/MER/MIX": 0.3,
    }
    assert best_dev_summary(5, {"mer": 0.211120, "groups": {"<EN>": {"mer": 0.2}}}) == {
        "best/epoch": 5, "best/dev_MER": 0.211120, "best_dev/MER/EN": 0.2,
    }
