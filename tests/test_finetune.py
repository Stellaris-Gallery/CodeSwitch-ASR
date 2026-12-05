"""Offline tests for CTC training configuration and entry-point validation."""

import json
import sys
from pathlib import Path

import pytest
import torch
import yaml

import codeswitch_asr.finetune as finetune_module

from codeswitch_asr.data import ASRRecord
from codeswitch_asr.evaluate import greedy_ctc_decode, greedy_ctc_decode_with_stats
from codeswitch_asr.finetune import (
    apply_duration_limit,
    build_parser,
    ctc_diagnostics,
    define_wandb_metric_axes,
    fixed_utterance_diagnostics,
    gradient_diagnostics,
    get_device,
    load_training_state,
    load_yaml_config,
    run_optimizer_step,
    save_checkpoint,
    select_utterance_by_id,
    should_replace_best_checkpoint,
    should_save_sparse_checkpoint,
    train,
    validate_train_sets,
    validate_ctc_loss_reduction,
)


def test_training_config_loads_and_validates():
    config = load_yaml_config(
        Path(__file__).parents[1] / "configs" / "ft_cs_dialogue.yaml"
    )
    assert config["head"] == "ctc"
    assert config["base_model"] == "facebook/wav2vec2-xls-r-300m"
    assert config["train_sets"] == ["public_train"]
    assert config["eval_sets"] == ["public_dev"]
    assert config["wandb"]["project"] == "codeswitch-asr"
    assert config["wandb"]["enabled"]
    assert config["wandb"]["tags"] == ["A"]


def test_wandb_metric_axes_separate_steps_from_epochs():
    definitions = []

    class FakeWandb:
        @staticmethod
        def define_metric(name, **kwargs):
            definitions.append((name, kwargs))

    define_wandb_metric_axes(FakeWandb)

    assert definitions == [
        ("train/global_step", {}),
        ("train/loss", {"step_metric": "train/global_step"}),
        ("train/lr", {"step_metric": "train/global_step"}),
        ("epoch", {}),
        ("dev/*", {"step_metric": "epoch"}),
        ("time/*", {"step_metric": "epoch"}),
        ("train/epoch_loss", {"step_metric": "epoch"}),
        ("train_subset/*", {"step_metric": "epoch"}),
        ("dev_subset/*", {"step_metric": "epoch"}),
        ("ctc/*", {"step_metric": "epoch"}),
        ("fixed/*", {"step_metric": "epoch"}),
    ]


@pytest.mark.parametrize(
    "filename",
    [
        "ft_cs_dialogue.yaml",
        "ft_cs_dialogue_noise.yaml",
        "ft_cs_dialogue_noise_ours.yaml",
    ],
)
def test_experiment_configs_match_validated_training_settings(filename):
    config_dir = Path(__file__).parents[1] / "configs"
    reference = yaml.safe_load((config_dir / "ft_cs_dialogue_validated.yaml").read_text())
    config = yaml.safe_load((config_dir / filename).read_text())
    shared_keys = (
        "data_config",
        "base_model",
        "head",
        "eval_sets",
        "final_eval_sets",
        "optimizer",
        "batch_size",
        "epochs",
        "seed",
        "gradient_accumulation_steps",
        "warmup_ratio",
        "warmup_steps",
        "scheduler",
        "mixed_precision",
        "ctc_loss_reduction",
        "ctc_delimiter_policy",
        "require_fresh_checkpoint",
        "freeze_feature_encoder",
        "feature_encoder_unfreeze_epoch",
        "max_grad_norm",
        "dataloader_num_workers",
        "diagnostic_disable_specaugment_dropout",
        "skip_full_dev_evaluation",
        "checkpoint_save_interval_epochs",
    )
    assert {key: config[key] for key in shared_keys} == {
        key: reference[key] for key in shared_keys
    }
    assert config["batch_size"] * config["gradient_accumulation_steps"] == 8


@pytest.mark.parametrize(
    ("filename", "run_name", "train_sets", "output_dir"),
    [
        (
            "ft_cs_dialogue.yaml",
            "ft_cs_dialogue",
            ["public_train"],
            "checkpoints/ft_cs_dialogue",
        ),
        (
            "ft_cs_dialogue_noise.yaml",
            "ft_cs_dialogue_noise",
            ["public_train_noisy"],
            "checkpoints/ft_cs_dialogue_noise",
        ),
        (
            "ft_cs_dialogue_noise_ours.yaml",
            "ft_cs_dialogue_noise_ours",
            ["public_train_noisy", "ours_train"],
            "checkpoints/ft_cs_dialogue_noise_ours",
        ),
    ],
)
def test_experiment_configs_preserve_condition_specific_values(
    filename, run_name, train_sets, output_dir
):
    config_path = Path(__file__).parents[1] / "configs" / filename
    config = yaml.safe_load(config_path.read_text())
    assert config["run_name"] == run_name
    assert config["train_sets"] == train_sets
    assert config["output_dir"] == output_dir
    expected_tags = {
        "ft_cs_dialogue.yaml": ["A"],
        "ft_cs_dialogue_noise.yaml": ["A-noise"],
        "ft_cs_dialogue_noise_ours.yaml": ["B"],
    }
    assert config["wandb"] == {
        "entity": "codeswitch-asr",
        "project": "codeswitch-asr",
        "group": "condition-comparison",
        "tags": expected_tags[filename],
        "enabled": True,
        "mode": "online",
        "log_model": False,
    }


def test_noise_config_is_accepted():
    config_path = Path(__file__).parents[1] / "configs" / "ft_cs_dialogue_noise.yaml"
    config = yaml.safe_load(config_path.read_text())
    validate_train_sets(config["train_sets"])          # A-noise is implemented


def test_condition_b_config_is_accepted():
    config_path = Path(__file__).parents[1] / "configs" / "ft_cs_dialogue_noise_ours.yaml"
    config = yaml.safe_load(config_path.read_text())
    assert config["train_sets"] == ["public_train_noisy", "ours_train"]
    validate_train_sets(config["train_sets"])          # B is implemented


def test_overfit_config_uses_subset_and_sufficient_epochs():
    config = load_yaml_config(
        Path(__file__).parents[1] / "configs" / "ft_cs_dialogue_overfit.yaml"
    )
    assert config["epochs"] == 20
    assert config["dev_subset_samples"] == 200
    assert config["ctc_loss_reduction"] == "mean"
    assert config["require_fresh_checkpoint"]


def test_single_utterance_config_is_exact_and_diagnostic_only():
    config = load_yaml_config(
        Path(__file__).parents[1] / "configs" / "ft_cs_dialogue_single_utterance.yaml"
    )
    assert config["diagnostic_utterance_id"] == "ZH-CN_U0001_S0_103"
    assert config["train_sample_limit"] == 1
    assert config["scheduler"] == "constant_with_warmup"
    assert config["checkpoint_save_interval_epochs"] == 25
    assert config["skip_full_dev_evaluation"]
    assert config["diagnostic_disable_specaugment_dropout"]
    assert config["require_fresh_checkpoint"]


def test_tiny_overfit_config_is_fresh_and_small():
    config = load_yaml_config(
        Path(__file__).parents[1] / "configs" / "ft_cs_dialogue_tiny_overfit.yaml"
    )
    assert config["diagnostic_utterance_id"] == "ZH-CN_U0001_S0_103"
    assert config["train_sample_limit"] == 1
    assert config["epochs"] == 40
    assert config["ctc_loss_reduction"] == "mean"
    assert config["require_fresh_checkpoint"]
    assert validate_ctc_loss_reduction("MEAN") == "mean"
    with pytest.raises(ValueError, match="ctc_loss_reduction"):
        validate_ctc_loss_reduction("batch")


def test_fresh_overfit_config_rejects_resume():
    config = load_yaml_config(
        Path(__file__).parents[1] / "configs" / "ft_cs_dialogue_tiny_overfit.yaml"
    )
    config["resume_from_checkpoint"] = "checkpoints/old_blank_checkpoint"
    with pytest.raises(ValueError, match="fresh XLS-R-300M"):
        train(config, dataset_root="/tmp/unused", device_selection="cpu")


def test_cli_train_limit_and_disable_wandb_flags():
    parser = build_parser()
    args = parser.parse_args([
        "train", "--config", "configs/ft_cs_dialogue.yaml",
        "--max-train-samples", "50", "--max-steps", "10",
        "--dry-run", "--disable-wandb", "--device", "cpu",
    ])
    assert args.max_train_samples == 50
    assert args.max_steps == 10
    assert args.dry_run
    assert args.disable_wandb
    assert args.device == "cpu"


def test_cli_accepts_configurable_dev_subset():
    args = build_parser().parse_args([
        "train", "--max-train-samples", "50",
        "--dev-subset-samples", "200",
    ])
    assert args.max_train_samples == 50
    assert args.dev_subset_samples == 200


@pytest.mark.parametrize(
    "train_sets",
    [
        ["public_train", "public_train_noisy"],
        ["ours_train"],
        ["public_train", "ours_train"],            # clean + private is not an experiment condition
        ["ours_train", "public_train_noisy"],      # conditions are matched exactly
        [],
    ],
)
def test_unsupported_training_sets_are_rejected(train_sets):
    with pytest.raises(ValueError, match="public_train"):
        validate_train_sets(train_sets)


def test_public_test_evaluation_is_a_separate_explicit_cli():
    args = build_parser().parse_args([
        "evaluate", "--checkpoint", "checkpoints/ft_cs_dialogue_validated/best",
        "--config", "configs/ft_cs_dialogue_validated.yaml",
        "--dataset-root", "/data/CS-Dialogue",
        "--split", "public_test", "--batch-size", "4", "--device", "cuda",
        "--mixed-precision", "bf16",
    ])
    assert args.command == "evaluate"
    assert args.split == "public_test"
    assert args.batch_size == 4
    assert args.device == "cuda"
    assert args.mixed_precision == "bf16"
    assert args.wandb_run_id is None


def test_public_test_cli_accepts_existing_wandb_run_id():
    args = build_parser().parse_args([
        "evaluate", "--checkpoint", "checkpoints/run/best",
        "--split", "public_test", "--wandb-run-id", "existing-run",
    ])
    assert args.wandb_run_id == "existing-run"


@pytest.mark.parametrize("wandb_run_id", [None, "existing-run"])
def test_public_test_metrics_are_saved_and_only_resume_wandb_when_requested(
    monkeypatch, tmp_path, wandb_run_id
):
    checkpoint = tmp_path / "run" / "best"
    checkpoint.mkdir(parents=True)
    monkeypatch.setattr(
        finetune_module,
        "load_yaml_config",
        lambda _: {
            "base_model": "local-model",
            "data_config": str(tmp_path / "data.yaml"),
            "wandb": {"entity": "team", "project": "project"},
        },
    )
    (tmp_path / "data.yaml").write_text(
        yaml.safe_dump({"public": {"root_env": "CS_DIALOGUE_ROOT"}, "vocab": {"path": "vocab.json"}})
    )
    monkeypatch.setattr(finetune_module, "build_processor", lambda *_: object())
    monkeypatch.setattr(finetune_module, "load_official_eval_split", lambda *_: [])

    class FakeDataset:
        records = []

        def __init__(self, *args, **kwargs):
            pass

        def __len__(self):
            return 0

    class FakeModel:
        def to(self, device):
            return self

    class FakeModelFactory:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return FakeModel()

    monkeypatch.setattr(finetune_module, "CSDialogueCTCDataset", FakeDataset)
    monkeypatch.setattr(finetune_module, "Wav2Vec2ForCTC", FakeModelFactory)
    result = {
        "loss": 1.2,
        "mer": 0.3,
        "groups": {
            "<CN>": {"mer": 0.2},
            "<EN>": {"mer": 0.4},
            "<MIX>": {"mer": 0.5},
        },
    }
    monkeypatch.setattr(finetune_module, "evaluate", lambda *args, **kwargs: result)

    calls = {}

    class FakeRun:
        summary = {}

        def finish(self):
            calls["finished"] = True

    class FakeWandb:
        @staticmethod
        def init(**kwargs):
            calls["init"] = kwargs
            return FakeRun()

    monkeypatch.setitem(sys.modules, "wandb", FakeWandb)
    # Exercise the default-mode contract against the fake SDK, independent of CI.
    monkeypatch.delenv("WANDB_MODE", raising=False)

    actual = finetune_module.evaluate_public_test(
        checkpoint,
        dataset_root=tmp_path,
        config_path="unused.yaml",
        device_selection="cpu",
        wandb_run_id=wandb_run_id,
    )

    assert actual == result
    assert json.loads((checkpoint.parent / "public_test_metrics.json").read_text()) == result
    if wandb_run_id is None:
        assert "init" not in calls
    else:
        assert calls["init"] == {
            "entity": "team",
            "project": "project",
            "id": "existing-run",
            "resume": "must",
            "mode": None,
        }
        assert FakeRun.summary == {
            "test/MER": 0.3,
            "test/loss": 1.2,
            "test/MER/CN": 0.2,
            "test/MER/EN": 0.4,
            "test/MER/MIX": 0.5,
        }
        assert calls["finished"]


def test_documented_condition_a_training_command_matches_cli():
    args = build_parser().parse_args([
        "train", "--config", "configs/ft_cs_dialogue_validated.yaml",
        "--dataset-root", "/data/CS-Dialogue", "--device", "cuda",
        "--disable-wandb",
    ])
    assert args.config == "configs/ft_cs_dialogue_validated.yaml"
    assert args.dataset_root == Path("/data/CS-Dialogue")
    assert args.device == "cuda"
    assert args.disable_wandb


def test_duration_limit_only_filters_training_records(tmp_path):
    rows = [
        ASRRecord("short", tmp_path / "s.wav", "好", "<CN>", "1", "train", 2.0, "好"),
        ASRRecord("long", tmp_path / "l.wav", "你好", "<CN>", "1", "train", 20.0, "你好"),
    ]
    kept, excluded = apply_duration_limit(rows, 10.0)
    assert [row.id for row in kept] == ["short"]
    assert [row.id for row in excluded] == ["long"]


def test_select_exact_retained_utterance(tmp_path):
    target = ASRRecord(
        "ZH-CN_U0001_S0_103", tmp_path / "a.wav", "那你呢",
        "<CN>", "1", "train", 1.0, "那|你|呢",
    )
    other = ASRRecord(
        "other", tmp_path / "b.wav", "你好",
        "<CN>", "1", "train", 1.0, "你好",
    )
    assert select_utterance_by_id([other, target], target.id) == [target]
    with pytest.raises(ValueError, match="not found"):
        select_utterance_by_id([other], target.id)


def test_device_validation():
    assert get_device("cpu").type == "cpu"
    with pytest.raises(ValueError, match="device"):
        get_device("gpu")


def test_best_checkpoint_selection_uses_lower_mer():
    assert should_replace_best_checkpoint(0.25, 0.30)
    assert not should_replace_best_checkpoint(0.35, 0.30)


def test_best_checkpoint_uses_lower_loss_for_exact_mer_tie():
    assert should_replace_best_checkpoint(
        candidate_mer=1.0,
        best_mer=1.0,
        candidate_loss=29081.0,
        best_loss=29474.0,
    )
    assert not should_replace_best_checkpoint(
        candidate_mer=1.0,
        best_mer=1.0,
        candidate_loss=29474.0,
        best_loss=29081.0,
    )


def test_sparse_checkpoint_schedule():
    assert not should_save_sparse_checkpoint(10, 40, 25)
    assert should_save_sparse_checkpoint(25, 40, 25)
    assert should_save_sparse_checkpoint(40, 40, 25)


def test_fixed_utterance_tracking(monkeypatch, tmp_path):
    class FakeDataset:
        def __init__(self, records, processor, **kwargs):
            pass

        def __getitem__(self, index):
            return {"input_values": torch.zeros(3), "labels": [3]}

    class FakeProcessor:
        tokenizer = _Tokenizer()

    class FakeOutput:
        loss = torch.tensor(1.25)
        logits = torch.tensor([[
            [0.0, 10.0, 0.0, 0.0],
            [0.0, 10.0, 0.0, 0.0],
            [10.0, 0.0, 0.0, 0.0],
        ]])

    class FakeModel:
        def eval(self):
            pass

        def train(self):
            pass

        def __call__(self, **batch):
            return FakeOutput()

        def _get_feat_extract_output_lengths(self, lengths):
            return lengths

    monkeypatch.setattr(finetune_module, "CSDialogueCTCDataset", FakeDataset)

    def collator(features):
        return {
            "input_values": torch.zeros(1, 3),
            "attention_mask": torch.ones(1, 3, dtype=torch.long),
            "labels": torch.tensor([[3, -100, -100]]),
        }

    record = ASRRecord(
        "ZH-CN_U0001_S0_103", tmp_path / "a.wav", "那你呢",
        "<CN>", "1", "train", 1.0, "那|你|呢",
    )
    result = fixed_utterance_diagnostics(
        FakeModel(), FakeProcessor(), record, collator, torch.device("cpu")
    )
    assert result["utterance_id"] == "ZH-CN_U0001_S0_103"
    assert result["blank_top1_ratio"] == pytest.approx(1 / 3)
    assert 0.0 <= result["mean_blank_probability"] <= 1.0


class _Tokenizer:
    pad_token_id = 0
    word_delimiter_token = "|"

    def convert_tokens_to_ids(self, token):
        return {"|": 1, "[UNK]": 2}.get(token, -1)

    def convert_ids_to_tokens(self, token_id):
        return {1: "|", 2: "[UNK]", 3: "你", 4: "好"}.get(token_id, "<blank>")


class _Processor:
    tokenizer = _Tokenizer()


def test_variable_length_decoding_respects_output_lengths():
    predictions = torch.tensor([
        [3, 3, 4, 0, 0],
        [3, 1, 4, 4, 0],
    ])
    decoded = greedy_ctc_decode(
        predictions, _Processor(), output_lengths=torch.tensor([3, 4])
    )
    assert decoded == ["你好", "你 好"]


def test_unknown_tokens_are_reported_not_silently_discarded():
    predictions = torch.tensor([[2, 2, 0, 3]])
    decoded = greedy_ctc_decode_with_stats(predictions, _Processor())
    assert decoded["hypotheses"] == ["[UNK]你"]
    assert decoded["unknown_token_count"] == 1
    assert decoded["unknown_utterance_count"] == 1


class _DiagnosticModel:
    lm_head = torch.nn.Linear(3, 3)

    @staticmethod
    def _get_feat_extract_output_lengths(input_lengths):
        return input_lengths


def test_ctc_diagnostics_report_blank_ratio_and_lengths():
    model = _DiagnosticModel()
    logits = torch.tensor([
        [[0.0, 10.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
        [[0.0, 10.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]],
    ])
    batch = {
        "attention_mask": torch.tensor([[1, 1, 1], [1, 1, 0]]),
        "labels": torch.tensor([[3, 4, -100], [3, -100, -100]]),
    }
    result = ctc_diagnostics(model, logits, batch, blank_id=1)
    assert result["blank_prediction_counts"] == [2, 1]
    assert result["nonblank_prediction_counts"] == [1, 1]
    assert result["ctc_input_lengths"] == [3, 2]
    assert result["ctc_target_lengths"] == [2, 1]


def test_gradient_diagnostics_require_finite_nonzero_head_gradient():
    model = torch.nn.Linear(2, 3)
    model(torch.tensor([[1.0, 2.0]])).sum().backward()
    result = gradient_diagnostics(model)
    assert result["head_has_finite_gradient"]
    assert result["head_has_nonzero_gradient"]


def test_missing_training_state_is_safe(tmp_path):
    assert load_training_state(tmp_path) is None


class _DummyModel:
    def save_pretrained(self, destination):
        Path(destination).mkdir(parents=True, exist_ok=True)


def test_checkpoint_save_reload_training_state(tmp_path):
    destination = save_checkpoint(
        tmp_path,
        "best",
        _DummyModel(),
        epoch=2,
        global_step=17,
        best_mer=0.123,
    )
    state = load_training_state(destination)
    assert state is not None
    assert state["epoch"] == 2
    assert state["global_step"] == 17
    assert state["best_mer"] == pytest.approx(0.123)


class _NoOpScaler:
    def unscale_(self, optimizer):
        return None

    def step(self, optimizer):
        optimizer.step()

    def update(self):
        return None


def test_synthetic_gradient_accumulation_and_checkpoint_reload(tmp_path):
    model = torch.nn.Linear(2, 1, bias=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    scaler = _NoOpScaler()

    optimizer.zero_grad()
    initial = model.weight.detach().clone()
    (model(torch.tensor([[1.0, 0.0]])).sum() / 2).backward()
    assert model.weight.grad is not None
    assert torch.equal(initial, model.weight.detach())

    (model(torch.tensor([[0.0, 1.0]])).sum() / 2).backward()
    run_optimizer_step(model, optimizer, scaler, scheduler, max_grad_norm=1.0)
    assert not torch.equal(initial, model.weight.detach())
    assert scheduler.last_epoch == 1

    destination = save_checkpoint(
        tmp_path,
        "best",
        _DummyModel(),
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=0,
        global_step=1,
        best_mer=0.5,
    )
    state = load_training_state(destination)
    assert state["optimizer"] is not None
    assert state["scheduler"]["last_epoch"] == 1
