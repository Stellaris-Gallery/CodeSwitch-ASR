"""CPU regression tests for the CTC debugging audit (no dataset, download or GPU).

They run the project's real data path and ``Wav2Vec2ForCTC`` on a synthetic,
tone-encoded fixture with a tiny randomly initialised wav2vec2 encoder.
"""

import json
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from codeswitch_asr import finetune
from codeswitch_asr.ctc_debug import (
    SINGLE_UTTERANCE_ID,
    build_synthetic_fixture,
    build_tiny_wav2vec2,
    ctc_min_frames,
    run_probe,
    synthetic_split_counts,
    uninformative_floor,
)
from codeswitch_asr.data import (
    CSDialogueCTCDataset,
    CTCDataCollator,
    apply_delimiter_policy,
    build_processor,
    load_official_eval_split,
    load_train_manifest,
)
from codeswitch_asr.normalize import tokenize

CONFIGS = Path(__file__).parents[1] / "configs"


@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    base = tmp_path_factory.mktemp("synthetic")
    root = build_synthetic_fixture(base / "root")
    model_dir = build_tiny_wav2vec2(base / "tiny", hidden_size=64)
    processor = build_processor(root / "processed" / "vocab.json", str(model_dir))
    return {"root": root, "model_dir": model_dir, "processor": processor}


def _config(fixture, name, tmp_path, **overrides):
    config = finetune.load_yaml_config(CONFIGS / name)
    config.update({
        "base_model": str(fixture["model_dir"]),
        "output_dir": str(tmp_path / "out"),
        "data_config": str(CONFIGS / "data.yaml"),
        "_disable_wandb": True,
        "checkpoint_save_interval_epochs": 1000,
    })
    config.update(overrides)
    return config


# --- target-side helpers ----------------------------------------------------------

@pytest.mark.parametrize("ctc_text, expected", [
    ("那|你|呢", "那你呢"),
    ("我|用|IBM|的", "我用IBM的"),
    ("HELLO|WORLD|你|好", "HELLO|WORLD你好"),
    ("OK", "OK"),
])
def test_latin_only_delimiter_policy(ctc_text, expected):
    assert apply_delimiter_policy(ctc_text, "all") == ctc_text
    assert apply_delimiter_policy(ctc_text, "latin_only") == expected


@pytest.mark.parametrize("text", ["那你呢", "我用 I B M 的 data", "HELLO WORLD 你好", "DON'T 走"])
def test_latin_only_targets_decode_to_identical_mer_tokens(text):
    """Removing '|' between CJK characters must not change MER tokenization."""
    from codeswitch_asr.data import ctc_text_from_transcript

    rewritten = apply_delimiter_policy(ctc_text_from_transcript(text), "latin_only")
    decoded_as_greedy_would = rewritten.replace("|", " ")
    assert tokenize(decoded_as_greedy_would) == tokenize(text)


def test_unknown_delimiter_policy_is_rejected(fixture):
    with pytest.raises(ValueError, match="delimiter policy"):
        CSDialogueCTCDataset([], fixture["processor"], delimiter_policy="none")


def test_ctc_min_frames_counts_adjacent_repeats():
    assert ctc_min_frames([5, 0, 7]) == 3
    assert ctc_min_frames([5, 5, 7, 7, 7]) == 8


def test_uninformative_floor_is_blank_dominated():
    floor = uninformative_floor(50, [5, 0, 7, 0, 9], vocab_size=60, blank_id=59, iterations=400)
    assert floor["p_blank"] > 0.8


# --- data path on the fixture ------------------------------------------------------

def test_fixture_labels_round_trip_and_blank_is_pad(fixture):
    processor = fixture["processor"]
    with synthetic_split_counts(fixture["root"]):
        records = load_train_manifest(fixture["root"], check_files=True)
    item = CSDialogueCTCDataset(records, processor)[0]
    assert item["id"] == SINGLE_UTTERANCE_ID
    tokens = processor.tokenizer.convert_ids_to_tokens(item["labels"])
    assert "".join(tokens) == "那|你|呢"
    assert processor.tokenizer.pad_token_id == len(processor.tokenizer) - 1
    assert processor.tokenizer.pad_token_id not in item["labels"]


# --- evaluation loss ---------------------------------------------------------------

def _dev_loader(fixture, batch_size):
    processor = fixture["processor"]
    with synthetic_split_counts(fixture["root"]):
        dev = load_official_eval_split(fixture["root"], "dev")
    dataset = CSDialogueCTCDataset(dev, processor, allow_oov=True)
    collator = CTCDataCollator(processor)

    def collate(features):
        batch = collator(features)
        batch["_texts"] = [item["text"] for item in features]
        return batch

    return DataLoader(dataset, batch_size=batch_size, collate_fn=collate)


def test_eval_loss_does_not_depend_on_training_reduction_or_batch_size(fixture):
    """Regression: with ctc_loss_reduction=sum, evaluate() used to multiply an
    already batch-summed loss by the batch size (dev loss inflated by ~B)."""
    from transformers import Wav2Vec2ForCTC

    processor = fixture["processor"]
    results = {}
    for reduction in ("sum", "mean"):
        torch.manual_seed(0)
        model = Wav2Vec2ForCTC.from_pretrained(
            fixture["model_dir"], vocab_size=len(processor.tokenizer),
            pad_token_id=processor.tokenizer.pad_token_id, ignore_mismatched_sizes=True,
            ctc_zero_infinity=True, ctc_loss_reduction=reduction,
        )
        for batch_size in (1, 4):
            results[(reduction, batch_size)] = finetune.evaluate(
                model, _dev_loader(fixture, batch_size), processor, torch.device("cpu"))
    losses = [r["loss"] for r in results.values()]
    per_utt = [r["loss_per_utterance"] for r in results.values()]
    assert max(losses) == pytest.approx(min(losses), rel=1e-4)
    assert max(per_utt) == pytest.approx(min(per_utt), rel=1e-4)
    assert all(r["ctc_infeasible_count"] == 0 for r in results.values())


def test_ctc_diagnostics_flag_infeasible_targets_and_delimiters():
    class Model:
        def _get_feat_extract_output_lengths(self, lengths):
            return lengths

    logits = torch.zeros(1, 4, 6)
    logits[0, :, 0] = 5.0  # delimiter id 0 is top-1 everywhere
    batch = {
        "attention_mask": torch.ones(1, 4, dtype=torch.long),
        "labels": torch.tensor([[1, 1, 2, 3, -100]]),  # needs 5 frames, has 4
    }
    result = finetune.ctc_diagnostics(Model(), logits, batch, blank_id=5, delimiter_id=0)
    assert result["ctc_min_frames_needed"] == [5]
    assert result["ctc_infeasible_count"] == 1
    assert result["delimiter_prediction_counts"] == [4]
    assert result["blank_prediction_counts"] == [0]


# --- full training entry point -----------------------------------------------------

def test_train_labels_dev_subset_metrics_as_subset(fixture, tmp_path):
    """Regression: validation_progress.json called dev-subset metrics dev_full_*."""
    config = _config(fixture, "ft_cs_dialogue_overfit.yaml", tmp_path, epochs=2,
                     dev_subset_samples=3)
    with synthetic_split_counts(fixture["root"]):
        result = finetune.train(config, dataset_root=fixture["root"],
                                max_train_samples=4, device_selection="cpu")
    out = Path(result["output_dir"])
    history = json.loads((out / "validation_progress.json").read_text(encoding="utf-8"))
    assert all(row["dev_selection_scope"] == "dev_subset" for row in history)
    assert all("dev_full_mer" not in row for row in history)
    assert history[-1]["dev_selection_mer"] == history[-1]["dev_subset_mer"]
    best = json.loads((out / "best_metrics.json").read_text(encoding="utf-8"))
    assert best["selection_scope"] == "dev_subset"
    assert result["final_full_dev"] is not None  # full dev only after training


def test_single_utterance_profile_steps_equal_epochs_not_max_steps(fixture, tmp_path):
    """Documents a methodological limit: one utterance with batch_size 1 is one
    optimizer step per epoch, so --max-steps cannot raise the step budget."""
    config = _config(fixture, "ft_cs_dialogue_single_utterance.yaml", tmp_path,
                     epochs=3, dev_subset_samples=2)
    with synthetic_split_counts(fixture["root"]):
        result = finetune.train(config, dataset_root=fixture["root"], max_steps=200,
                                device_selection="cpu")
    assert result["global_step"] == 3
    history = json.loads(
        (Path(result["output_dir"]) / "validation_progress.json").read_text(encoding="utf-8"))
    fixed = history[-1]["fixed_utterance"]
    assert {"ctc_loss_per_token", "delimiter_top1_frames"} <= set(fixed)


def test_optional_head_lr_creates_separate_param_group(fixture, tmp_path, monkeypatch):
    captured = {}
    real_adamw = torch.optim.AdamW

    def recording_adamw(params, **kwargs):
        optimizer = real_adamw(params, **kwargs)
        captured["groups"] = [(len(g["params"]), g["lr"]) for g in optimizer.param_groups]
        return optimizer

    monkeypatch.setattr(finetune.torch.optim, "AdamW", recording_adamw)
    config = _config(fixture, "ft_cs_dialogue_single_utterance.yaml", tmp_path, epochs=1,
                     dev_subset_samples=1, optimizer={"name": "adamw", "lr": 1e-4,
                                                      "head_lr": 1e-3})
    with synthetic_split_counts(fixture["root"]):
        finetune.train(config, dataset_root=fixture["root"], device_selection="cpu")
    assert captured["groups"][0] == (2, 1e-3)  # lm_head weight + bias
    assert captured["groups"][1][1] == 1e-4


# --- probe -------------------------------------------------------------------------

def test_probe_reports_load_and_data_checks(fixture, tmp_path):
    out = tmp_path / "probe.jsonl"
    result = run_probe(dataset_root=fixture["root"], base_model=str(fixture["model_dir"]),
                       utterance_ids=[SINGLE_UTTERANCE_ID], steps=2, log_every=1,
                       device="cpu", output=out, synthetic=True, quiet=True)
    header = result["config"]
    assert header["load_report"]["missing_outside_lm_head"] == []
    check = header["data_checks"][0]
    assert check["target_len"] == 5 and check["min_frames_needed"] <= check["frames"]
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [row["kind"] for row in rows][0] == "probe_config"
    assert rows[-1]["kind"] == "probe_summary"
    step_row = next(row for row in rows if row["kind"] == "probe_step" and row["step"] == 1)
    assert {"frame_variance_ratio", "below_uninformative_floor", "grad_norm_head"} <= set(step_row)


def test_pipeline_can_overfit_one_utterance_on_cpu(fixture, tmp_path):
    """End-to-end learnability check of data -> labels -> CTC -> decode -> MER.
    With a constant LR and no regularisation the tiny model reaches MER 0."""
    result = run_probe(dataset_root=fixture["root"], base_model=str(fixture["model_dir"]),
                       utterance_ids=[SINGLE_UTTERANCE_ID], steps=400, lr=1e-3,
                       log_every=25, device="cpu", synthetic=True, quiet=True,
                       stop_at_zero_mer=True)
    assert result["summary"]["zero_mer_step"] is not None
    assert result["history"][-1]["utterances"][0]["decoded"].replace(" ", "") == "那你呢"


def test_long_overfit_config_runs_with_head_lr_and_delimiter_policy(fixture, tmp_path):
    config = _config(fixture, "ft_cs_dialogue_overfit_long.yaml", tmp_path, epochs=2,
                     dev_subset_samples=2, ctc_delimiter_policy="latin_only")
    assert config["optimizer"]["head_lr"] > config["optimizer"]["lr"]
    assert config["scheduler"] == "constant_with_warmup"
    with synthetic_split_counts(fixture["root"]):
        result = finetune.train(config, dataset_root=fixture["root"], max_train_samples=4,
                                device_selection="cpu")
    assert result["global_step"] == 2
    assert result["final_full_dev"] is None  # skip_full_dev_evaluation


def test_train_wandb_timing_axes_and_summary_with_mocked_wandb(fixture, tmp_path, monkeypatch):
    """Real train() on the synthetic fixture with a recording fake W&B module."""
    import sys

    events = {"init": None, "defined": [], "logged": [], "artifacts": 0}

    class Run:
        def __init__(self):
            self.summary = {}

    class FakeWandb:
        run = None

        @staticmethod
        def init(**kwargs):
            events["init"] = kwargs
            FakeWandb.run = Run()
            return FakeWandb.run

        @staticmethod
        def define_metric(name, **kwargs):
            events["defined"].append((name, kwargs.get("step_metric")))

        @staticmethod
        def log(row):
            events["logged"].append(dict(row))

        @staticmethod
        def Artifact(*args, **kwargs):
            events["artifacts"] += 1
            raise AssertionError("log_model is false: no artifact")

        @staticmethod
        def finish():
            events["finished"] = True

    monkeypatch.setitem(sys.modules, "wandb", FakeWandb)
    monkeypatch.setenv("WANDB_RUN_GROUP", "env-group")
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.delenv("WANDB_ENTITY", raising=False)
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    config = _config(fixture, "ft_cs_dialogue_overfit.yaml", tmp_path, epochs=2,
                     dev_subset_samples=2, checkpoint_save_interval_epochs=1,
                     _disable_wandb=False,
                     wandb={"entity": "codeswitch-asr", "project": "codeswitch-asr",
                            "group": "condition-comparison", "tags": ["A"], "enabled": True,
                            "mode": "online", "log_model": False})
    with synthetic_split_counts(fixture["root"]):
        result = finetune.train(config, dataset_root=fixture["root"],
                                max_train_samples=4, device_selection="cpu")

    init = events["init"]
    assert (init["entity"], init["project"], init["tags"]) == ("codeswitch-asr", "codeswitch-asr", ["A"])
    assert init["group"] == "env-group" and init["mode"] == "disabled"  # env overrides YAML
    assert ("train/loss", "train/global_step") in events["defined"]
    assert ("train/epoch_loss", "epoch") in events["defined"]

    epoch_rows = [row for row in events["logged"] if "epoch" in row]
    step_rows = [row for row in events["logged"] if "train/global_step" in row]
    assert [row["epoch"] for row in epoch_rows] == [1, 2]
    assert step_rows and all("epoch" not in row for row in step_rows)

    history = json.loads(
        (Path(result["output_dir"]) / "validation_progress.json").read_text(encoding="utf-8"))
    for row, logged in zip(history, epoch_rows):
        # full epoch (incl. checkpoint writes) >= training loop + model-selection Dev eval
        assert row["epoch_seconds"] >= row["epoch_train_seconds"] + row["dev_eval_seconds"]
        assert logged["time/epoch_minutes"] == pytest.approx(row["epoch_seconds"] / 60)
        assert logged["time/epoch_train_minutes"] == pytest.approx(row["epoch_train_seconds"] / 60)
        assert logged["time/dev_eval_minutes"] == pytest.approx(row["dev_eval_seconds"] / 60)

    summary = FakeWandb.run.summary
    best = json.loads((Path(result["output_dir"]) / "best_metrics.json").read_text())
    assert summary["best/epoch"] == best["epoch"]
    assert summary["best/dev_MER"] == result["final_full_dev"]["mer"]
    assert summary["time/timing_source"] == "perf_counter"
    assert summary["time/total_minutes"] == pytest.approx(
        sum(row["epoch_seconds"] for row in history) / 60)
    assert "time/partial_total_minutes" not in summary
    assert events["artifacts"] == 0 and events["finished"]
