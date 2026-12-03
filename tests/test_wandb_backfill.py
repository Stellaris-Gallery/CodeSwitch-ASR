import json

import yaml

from scripts.wandb_backfill_run import build_history_rows, main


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
