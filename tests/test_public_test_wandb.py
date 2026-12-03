"""Public Test metric persistence, existing-run W&B resume and evaluate CLI compatibility.

Model, data and W&B are mocked: no GPU, network or credentials needed.
"""

import json
import sys

import pytest
import yaml

from codeswitch_asr import finetune

RESULT = {"loss": 1.2, "mer": 0.232746, "groups": {
    "<CN>": {"mer": 0.2}, "<EN>": {"mer": 0.4}, "<MIX>": {"mer": 0.5}}}


@pytest.fixture
def mocked_eval(monkeypatch, tmp_path):
    """Mock everything heavy in evaluate_public_test; config has NO entity (like validated A)."""
    (tmp_path / "data.yaml").write_text(yaml.safe_dump(
        {"public": {"root_env": "CS_DIALOGUE_ROOT"}, "vocab": {"path": "vocab.json"}}))
    config = {"base_model": "local-model", "data_config": str(tmp_path / "data.yaml"),
              "wandb": {"project": "codeswitch-asr", "enabled": False, "mode": "online"}}
    monkeypatch.setattr(finetune, "load_yaml_config", lambda _: config)
    monkeypatch.setattr(finetune, "build_processor", lambda *_: object())
    monkeypatch.setattr(finetune, "load_official_eval_split", lambda *_: [])

    class FakeDataset:
        records = []

        def __init__(self, *args, **kwargs):
            pass

        def __len__(self):
            return 0

    class FakeModel:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return FakeModel()

        def to(self, device):
            return self

    evaluated = {"count": 0}

    def fake_evaluate(*args, **kwargs):
        evaluated["count"] += 1
        return RESULT

    monkeypatch.setattr(finetune, "CSDialogueCTCDataset", FakeDataset)
    monkeypatch.setattr(finetune, "Wav2Vec2ForCTC", FakeModel)
    monkeypatch.setattr(finetune, "evaluate", fake_evaluate)
    for name in ("WANDB_ENTITY", "WANDB_PROJECT", "WANDB_MODE", "WANDB_RUN_GROUP"):
        monkeypatch.delenv(name, raising=False)

    calls = {"init": []}

    class FakeRun:
        def __init__(self):
            self.summary = {}
            calls["run"] = self

        def finish(self):
            calls["finished"] = True

        def log(self, *args, **kwargs):
            raise AssertionError("Public Test upload must not log history rows")

    class FakeWandb:
        @staticmethod
        def init(**kwargs):
            calls["init"].append(kwargs)
            return FakeRun()

    monkeypatch.setitem(sys.modules, "wandb", FakeWandb)
    checkpoint = tmp_path / "ft_cs_dialogue_validated" / "best"
    checkpoint.mkdir(parents=True)
    return {"checkpoint": checkpoint, "calls": calls, "evaluated": evaluated, "root": tmp_path}


def run_eval(mocked, **kwargs):
    return finetune.evaluate_public_test(
        mocked["checkpoint"], dataset_root=mocked["root"], config_path="unused.yaml",
        device_selection="cpu", **kwargs)


def test_resume_defaults_to_shared_team_when_config_has_no_entity(mocked_eval):
    run_eval(mocked_eval, wandb_run_id="2mwhcmeh")
    (init,) = mocked_eval["calls"]["init"]
    assert init == {"entity": "codeswitch-asr", "project": "codeswitch-asr",
                    "id": "2mwhcmeh", "resume": "must", "mode": "online"}
    assert mocked_eval["calls"]["run"].summary == {
        "test/MER": 0.232746, "test/loss": 1.2,
        "test/MER/CN": 0.2, "test/MER/EN": 0.4, "test/MER/MIX": 0.5}
    assert mocked_eval["calls"]["finished"]


def test_resume_honours_cli_then_env_overrides(mocked_eval, monkeypatch):
    monkeypatch.setenv("WANDB_ENTITY", "env-team")
    monkeypatch.setenv("WANDB_PROJECT", "env-project")
    run_eval(mocked_eval, wandb_run_id="abc")
    assert mocked_eval["calls"]["init"][-1]["entity"] == "env-team"
    assert mocked_eval["calls"]["init"][-1]["project"] == "env-project"
    run_eval(mocked_eval, wandb_run_id="abc", wandb_entity="cli-team", wandb_project="cli-p")
    assert mocked_eval["calls"]["init"][-1]["entity"] == "cli-team"
    assert mocked_eval["calls"]["init"][-1]["project"] == "cli-p"


@pytest.mark.parametrize("mode", ["offline", "disabled"])
def test_resume_rejects_offline_or_disabled_before_evaluating(mocked_eval, monkeypatch, mode):
    monkeypatch.setenv("WANDB_MODE", mode)
    with pytest.raises(ValueError, match="needs online W&B"):
        run_eval(mocked_eval, wandb_run_id="2mwhcmeh")
    assert mocked_eval["evaluated"]["count"] == 0
    assert not (mocked_eval["checkpoint"].parent / "public_test_metrics.json").exists()


def test_metrics_saved_without_wandb_and_never_inside_checkpoint(mocked_eval):
    run_eval(mocked_eval)
    saved = mocked_eval["checkpoint"].parent / "public_test_metrics.json"
    assert json.loads(saved.read_text()) == RESULT
    assert not (mocked_eval["checkpoint"] / "public_test_metrics.json").exists()
    assert mocked_eval["calls"]["init"] == []


def test_output_dir_redirects_metrics_for_frozen_copies(mocked_eval):
    out = mocked_eval["root"] / "A_clean_eval"
    run_eval(mocked_eval, output_dir=out)
    assert json.loads((out / "public_test_metrics.json").read_text()) == RESULT
    with pytest.raises(ValueError, match="inside the checkpoint folder"):
        run_eval(mocked_eval, output_dir=mocked_eval["checkpoint"])


@pytest.mark.parametrize("below", ["eval", "a/b", "./x/../y"])
def test_output_dir_below_checkpoint_is_rejected_before_evaluating(mocked_eval, below):
    with pytest.raises(ValueError, match="or any folder below it"):
        run_eval(mocked_eval, output_dir=mocked_eval["checkpoint"] / below)
    assert mocked_eval["evaluated"]["count"] == 0
    assert not any(mocked_eval["checkpoint"].rglob("public_test_metrics.json"))


def test_output_dir_that_only_shares_a_name_prefix_is_allowed(mocked_eval):
    sibling = mocked_eval["checkpoint"].parent / "best_eval"  # "best_eval" startswith "best"
    run_eval(mocked_eval, output_dir=sibling)
    assert (sibling / "public_test_metrics.json").is_file()


def test_cli_passes_public_test_options_through(monkeypatch):
    captured = {}
    monkeypatch.setattr(finetune, "evaluate_public_test",
                        lambda checkpoint, **kwargs: captured.update(kwargs) or RESULT)
    finetune.main(["evaluate", "--checkpoint", "c", "--split", "public_test",
                   "--wandb-run-id", "2mwhcmeh", "--wandb-entity", "codeswitch-asr",
                   "--wandb-project", "codeswitch-asr", "--output-dir", "out"])
    assert captured["wandb_run_id"] == "2mwhcmeh"
    assert captured["wandb_entity"] == "codeswitch-asr"
    assert captured["wandb_project"] == "codeswitch-asr"
    assert str(captured["output_dir"]) == "out"


def test_cli_manifest_dispatch_is_unchanged(monkeypatch):
    captured = {}
    monkeypatch.setattr(finetune, "evaluate_manifest", lambda checkpoint, manifest, **kwargs: (
        captured.update(kwargs) or {"mer": 0.1, "n_utterances": 1, "subsets": {}, "output_dir": "o"}))
    monkeypatch.setattr(finetune, "evaluate_public_test",
                        lambda *a, **k: pytest.fail("manifest must not run public test"))
    finetune.main(["evaluate", "--checkpoint", "c", "--manifest", "m.csv",
                   "--audio-root", "audio", "--output-dir", "o"])
    assert str(captured["audio_root"]) == "audio"
    assert str(captured["output_dir"]) == "o"


@pytest.mark.parametrize("extra, message", [
    (["--manifest", "m.csv", "--wandb-run-id", "x"], "cannot be used with --manifest"),
    (["--manifest", "m.csv", "--dataset-root", "d"], "--dataset-root cannot be used with --manifest"),
    (["--split", "public_test", "--audio-root", "a"], "--audio-root can only be used with --manifest"),
    (["--split", "public_test", "--wandb-entity", "e"], "require --wandb-run-id"),
    (["--split", "public_test", "--wandb-project", "p"], "require --wandb-run-id"),
])
def test_cli_rejects_incompatible_combinations(monkeypatch, extra, message):
    monkeypatch.setattr(finetune, "evaluate_public_test", lambda *a, **k: pytest.fail("ran"))
    monkeypatch.setattr(finetune, "evaluate_manifest", lambda *a, **k: pytest.fail("ran"))
    with pytest.raises(SystemExit, match=message):
        finetune.main(["evaluate", "--checkpoint", "c", *extra])


def test_cli_split_and_manifest_stay_mutually_exclusive():
    with pytest.raises(SystemExit):
        finetune.build_parser().parse_args(
            ["evaluate", "--checkpoint", "c", "--split", "public_test", "--manifest", "m.csv"])
