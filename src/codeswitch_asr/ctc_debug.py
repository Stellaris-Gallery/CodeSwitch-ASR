"""CTC convergence diagnostics that run independently of the full training loop.

Two tools live here:

``probe``
    A small, explicit overfit loop for one or a few *training* utterances. It
    reuses the project's real data path (manifest -> processor -> dataset ->
    collator -> ``Wav2Vec2ForCTC``) but has no dev evaluation, no checkpoint
    selection and no scheduler decay, so the only question it answers is:
    "can this model/optimizer setting fit these targets, and how many optimizer
    steps does it take?"  Every ``--log-every`` steps it records, per utterance,
    the CTC loss (per utterance and per target token), the greedy decode, MER,
    the blank top-1 ratio, the mean blank probability, how many frames have the
    word delimiter ``|`` or another non-blank as top-1, and gradient norms.

``make-synthetic``
    Builds a throw-away CS-Dialogue-shaped dataset root (2,951-entry vocab,
    tone-encoded "speech") and a tiny randomly initialised wav2vec2 model so the
    whole pipeline can be exercised on a CPU without the real dataset, the
    XLS-R download, or a GPU.  Synthetic results only show that the *code path*
    can learn; they say nothing about XLS-R-300M optimisation speed.

Neither tool reads the public test split.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import random
import time
import wave
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch

from codeswitch_asr import data as data_module
from codeswitch_asr.data import (
    CSDialogueCTCDataset,
    CTCDataCollator,
    build_processor,
    ctc_text_from_transcript,
    load_train_manifest,
)
from codeswitch_asr.evaluate import compute_mer, greedy_ctc_decode

_SYNTHETIC_MARKER = "SYNTHETIC_FIXTURE.json"


# ---------------------------------------------------------------------------
# Target-side helpers
# ---------------------------------------------------------------------------

def ctc_min_frames(label_ids: list[int]) -> int:
    """Minimum CTC input length for a target: one frame per label plus one
    blank between each pair of identical adjacent labels."""
    repeats = sum(1 for a, b in zip(label_ids, label_ids[1:]) if a == b)
    return len(label_ids) + repeats


# ---------------------------------------------------------------------------
# Probe
# ---------------------------------------------------------------------------

_REGULARISATION_OFF = {
    "mask_time_prob": 0.0,
    "mask_feature_prob": 0.0,
    "attention_dropout": 0.0,
    "activation_dropout": 0.0,
    "feat_proj_dropout": 0.0,
    "hidden_dropout": 0.0,
    "final_dropout": 0.0,
    "layerdrop": 0.0,
}


@contextlib.contextmanager
def synthetic_split_counts(dataset_root: Path) -> Iterator[None]:
    """Temporarily relax the hard-coded CS-Dialogue split counts, but only for a
    root created by ``make-synthetic`` (identified by its marker file)."""
    marker = Path(dataset_root) / _SYNTHETIC_MARKER
    if not marker.is_file():
        raise ValueError(f"Not a synthetic fixture (missing {marker.name}): {dataset_root}")
    counts = json.loads(marker.read_text(encoding="utf-8"))["counts"]
    saved = dict(data_module.EXPECTED)
    data_module.EXPECTED.update(counts)
    try:
        yield
    finally:
        data_module.EXPECTED.clear()
        data_module.EXPECTED.update(saved)


def _load_probe_model(base_model: str, processor, *, regularisation: bool):
    from transformers import Wav2Vec2ForCTC

    kwargs: dict[str, Any] = {} if regularisation else dict(_REGULARISATION_OFF)
    model, info = Wav2Vec2ForCTC.from_pretrained(
        base_model,
        vocab_size=len(processor.tokenizer),
        pad_token_id=processor.tokenizer.pad_token_id,
        ignore_mismatched_sizes=True,
        ctc_zero_infinity=False,  # infeasible targets must fail loudly here
        ctc_loss_reduction="mean",
        output_loading_info=True,
        **kwargs,
    )
    missing = sorted(info.get("missing_keys", []))
    load_report = {
        "missing_keys": missing,
        "missing_outside_lm_head": [k for k in missing if not k.startswith("lm_head.")],
        "mismatched_keys": [str(k) for k in info.get("mismatched_keys", [])],
    }
    return model, load_report


def uninformative_floor(frames: int, labels: list[int], vocab_size: int, blank_id: int,
                        iterations: int = 600) -> dict[str, float]:
    """Best CTC loss/token reachable if every frame had the SAME output distribution,
    i.e. if the model used no frame-specific information.  At that optimum the
    blank is top-1 on every frame and greedy decoding is empty."""
    logits = torch.zeros(vocab_size, requires_grad=True)
    optimiser = torch.optim.Adam([logits], lr=0.1)
    target = torch.tensor([labels])
    for _ in range(iterations):
        log_probs = torch.log_softmax(logits, -1).expand(frames, 1, vocab_size)
        loss = torch.nn.functional.ctc_loss(
            log_probs, target, torch.tensor([frames]), torch.tensor([len(labels)]),
            blank=blank_id, reduction="sum")
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    with torch.no_grad():
        probabilities = torch.softmax(logits, -1)
    return {"loss_per_token": float(loss.detach()) / max(len(labels), 1),
            "p_blank": float(probabilities[blank_id])}


def _audio_stats(path: Path) -> dict[str, float]:
    import soundfile as sf

    audio, rate = sf.read(str(path), dtype="float32", always_2d=False)
    return {
        "duration_s": round(len(audio) / rate, 3),
        "rms": float(np.sqrt(np.mean(audio ** 2))) if len(audio) else 0.0,
        "peak": float(np.abs(audio).max()) if len(audio) else 0.0,
        "zero_fraction": float(np.mean(audio == 0.0)) if len(audio) else 1.0,
    }


def _hidden_stats(hidden: torch.Tensor) -> dict[str, float]:
    """How different are the encoder frames that feed the CTC head?
    ``frame_variance_ratio`` is ~0 when all frames are (nearly) identical."""
    hidden = hidden.float()
    if hidden.size(0) < 2:
        return {"hidden_l2_mean": float(hidden.norm(dim=-1).mean()),
                "frame_cosine_mean": 1.0, "frame_variance_ratio": 0.0}
    unit = torch.nn.functional.normalize(hidden, dim=-1)
    cosine = unit @ unit.T
    n = hidden.size(0)
    off_diagonal = (cosine.sum() - cosine.diagonal().sum()) / (n * (n - 1))
    variance = hidden.var(dim=0, unbiased=False).mean()
    second_moment = hidden.pow(2).mean()
    return {
        "hidden_l2_mean": float(hidden.norm(dim=-1).mean()),
        "frame_cosine_mean": float(off_diagonal),
        "frame_variance_ratio": float(variance / second_moment.clamp(min=1e-12)),
    }


def _grad_norm(parameters) -> float:
    total = 0.0
    for parameter in parameters:
        if parameter.grad is not None:
            total += float(parameter.grad.detach().float().pow(2).sum())
    return math.sqrt(total)


@torch.no_grad()
def utterance_report(model, processor, item: dict[str, Any], collator, device) -> dict[str, Any]:
    """Per-utterance CTC state, measured in eval mode in fp32."""
    batch = collator([item])
    batch = {key: value.to(device) for key, value in batch.items()}
    was_training = model.training
    model.eval()
    captured: dict[str, torch.Tensor] = {}
    hook = model.lm_head.register_forward_hook(
        lambda _module, inputs, _output: captured.__setitem__("hidden", inputs[0].detach())
    )
    try:
        logits = model(input_values=batch["input_values"],
                       attention_mask=batch["attention_mask"]).logits.float()
    finally:
        hook.remove()
    if was_training:
        model.train()
    tokenizer = processor.tokenizer
    blank_id = tokenizer.pad_token_id
    delimiter_id = tokenizer.convert_tokens_to_ids(tokenizer.word_delimiter_token)
    frames = int(model._get_feat_extract_output_lengths(batch["attention_mask"].sum(-1))[0])
    log_probs = torch.log_softmax(logits[0, :frames], dim=-1)
    labels = batch["labels"][0]
    labels = labels[labels != -100]
    loss_sum = float(torch.nn.functional.ctc_loss(
        log_probs.unsqueeze(1), labels.unsqueeze(0),
        torch.tensor([frames]), torch.tensor([labels.numel()]),
        blank=blank_id, reduction="sum", zero_infinity=False,
    ))
    probabilities = log_probs.exp()
    top1 = probabilities.argmax(dim=-1)
    nonblank = probabilities.clone()
    nonblank[:, blank_id] = 0.0
    best_nonblank_prob, best_nonblank_id = nonblank.max(dim=-1)
    peak_frames = best_nonblank_prob.topk(min(3, frames)).indices.tolist() if frames else []
    decoded = greedy_ctc_decode(logits[:, :frames], processor)[0]
    mer = compute_mer([item["text"]], [decoded])
    return {
        "id": item["id"],
        **_hidden_stats(captured["hidden"][0, :frames]),
        "frames": frames,
        "target_len": int(labels.numel()),
        "min_frames_needed": ctc_min_frames(labels.tolist()),
        "loss_sum": loss_sum,
        "loss_per_token": loss_sum / max(int(labels.numel()), 1),
        "decoded": decoded,
        "mer": mer["mer"],
        "hits": mer["hits"],
        "blank_top1_ratio": float((top1 == blank_id).float().mean()) if frames else 0.0,
        "delimiter_top1_frames": int((top1 == delimiter_id).sum()),
        "other_nonblank_top1_frames": int(((top1 != blank_id) & (top1 != delimiter_id)).sum()),
        "mean_blank_prob": float(probabilities[:, blank_id].mean()) if frames else 0.0,
        "max_nonblank_prob": float(best_nonblank_prob.max()) if frames else 0.0,
        "peak_nonblank_tokens": [
            tokenizer.convert_ids_to_tokens(int(best_nonblank_id[index])) for index in peak_frames
        ],
    }


def run_probe(
    *,
    dataset_root: str | Path,
    base_model: str = "facebook/wav2vec2-xls-r-300m",
    utterance_ids: list[str] | None = None,
    num_train: int | None = None,
    steps: int = 1000,
    lr: float = 1e-4,
    head_lr: float | None = None,
    freeze: str = "feature_encoder",
    warmup_steps: int = 0,
    batch_size: int = 8,
    log_every: int = 25,
    precision: str = "fp32",
    regularisation: bool = False,
    delimiter_policy: str = "all",
    max_grad_norm: float = 1.0,
    seed: int = 0,
    device: str = "auto",
    output: str | Path | None = None,
    synthetic: bool = False,
    stop_at_zero_mer: bool = False,
    quiet: bool = False,
) -> dict[str, Any]:
    """Overfit a fixed set of retained training utterances and log CTC state."""
    from codeswitch_asr.finetune import get_device, select_utterance_by_id, set_seed

    if freeze not in ("feature_encoder", "base", "none"):
        raise ValueError("freeze must be feature_encoder, base or none")
    if precision not in ("fp32", "bf16"):
        raise ValueError("precision must be fp32 or bf16")
    set_seed(seed)
    root = Path(dataset_root).resolve()
    context = synthetic_split_counts(root) if synthetic else contextlib.nullcontext()
    with context:
        records = load_train_manifest(root, check_files=True)
    if utterance_ids:
        records = [select_utterance_by_id(records, uid)[0] for uid in utterance_ids]
    elif num_train:
        records = records[:num_train]
    else:
        raise ValueError("Give utterance_ids or num_train")

    torch_device = get_device(device)
    processor = build_processor(root / "processed" / "vocab.json", base_model)
    dataset = CSDialogueCTCDataset(records, processor, delimiter_policy=delimiter_policy)
    collator = CTCDataCollator(processor)
    items = [dataset[index] for index in range(len(dataset))]

    model, load_report = _load_probe_model(base_model, processor, regularisation=regularisation)
    model.to(torch_device)
    if load_report["missing_outside_lm_head"]:
        print("WARNING: pretrained weights missing outside lm_head (encoder partly random!): "
              + ", ".join(load_report["missing_outside_lm_head"][:10]), flush=True)
    data_checks = []
    for record, item in zip(records, items):
        frames = int(model._get_feat_extract_output_lengths(
            torch.tensor(len(item["input_values"]))))
        data_checks.append({
            "id": record.id, "text": record.text, "ctc_text": item["ctc_text"],
            "target_len": len(item["labels"]),
            "frames": frames,
            "min_frames_needed": ctc_min_frames(item["labels"]),
            **_audio_stats(record.audio_path),
            "uninformative_floor": uninformative_floor(
                frames, item["labels"], len(processor.tokenizer),
                processor.tokenizer.pad_token_id),
        })
    if freeze == "base":
        model.freeze_base_model()
    elif freeze == "feature_encoder":
        model.freeze_feature_encoder()
    model.train()

    head_params = [p for p in model.lm_head.parameters() if p.requires_grad]
    head_ids = {id(p) for p in head_params}
    body_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    groups = [{"params": head_params, "lr": head_lr if head_lr is not None else lr}]
    if body_params:
        groups.append({"params": body_params, "lr": lr})
    optimizer = torch.optim.AdamW(groups)
    base_lrs = [group["lr"] for group in groups]

    output_path = Path(output) if output else None
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("", encoding="utf-8")
    header = {
        "kind": "probe_config",
        "base_model": base_model,
        "utterances": [r.id for r in records],
        "targets": [item["ctc_text"] for item in items],
        "steps": steps, "lr": lr, "head_lr": head_lr, "freeze": freeze,
        "warmup_steps": warmup_steps, "batch_size": batch_size,
        "precision": precision, "regularisation": regularisation,
        "delimiter_policy": delimiter_policy, "max_grad_norm": max_grad_norm,
        "seed": seed, "device": str(torch_device),
        "trainable_head_params": sum(p.numel() for p in head_params),
        "trainable_body_params": sum(p.numel() for p in body_params),
        "torch": torch.__version__,
        "load_report": load_report,
        "data_checks": data_checks,
    }

    def emit(row: dict[str, Any]) -> None:
        if output_path:
            with output_path.open("a", encoding="utf-8") as target:
                target.write(json.dumps(row, ensure_ascii=False) + "\n")

    emit(header)
    if not quiet:
        print(json.dumps(header, ensure_ascii=False))

    history: list[dict[str, Any]] = []
    milestones: dict[str, int | None] = {
        "blank_majority_step": None, "first_nonempty_decode_step": None,
        "first_hit_step": None, "zero_mer_step": None,
    }
    rng = random.Random(seed)
    order: list[int] = []
    started = time.time()

    def log_state(step: int, train_loss: float | None, grads: dict[str, float]) -> dict[str, Any]:
        reports = [utterance_report(model, processor, item, collator, torch_device) for item in items]
        tokens = sum(r["target_len"] for r in reports)
        row = {
            "kind": "probe_step",
            "step": step,
            "lr_head": optimizer.param_groups[0]["lr"],
            "lr_body": optimizer.param_groups[-1]["lr"] if body_params else None,
            "train_loss_mean_reduction": train_loss,
            "loss_per_token": sum(r["loss_sum"] for r in reports) / max(tokens, 1),
            "mer": compute_mer([item["text"] for item in items],
                               [r["decoded"] for r in reports])["mer"],
            "blank_top1_ratio": float(np.mean([r["blank_top1_ratio"] for r in reports])),
            "mean_blank_prob": float(np.mean([r["mean_blank_prob"] for r in reports])),
            "nonempty_decodes": sum(bool(r["decoded"]) for r in reports),
            "frame_variance_ratio": float(np.mean([r["frame_variance_ratio"] for r in reports])),
            "below_uninformative_floor": sum(
                r["loss_per_token"] < c["uninformative_floor"]["loss_per_token"]
                for r, c in zip(reports, data_checks)),
            "elapsed_s": round(time.time() - started, 1),
            **grads,
            "utterances": reports,
        }
        if step == 0:
            pass
        elif row["blank_top1_ratio"] > 0.5 and milestones["blank_majority_step"] is None:
            milestones["blank_majority_step"] = step
        if step and row["nonempty_decodes"] and milestones["first_nonempty_decode_step"] is None:
            milestones["first_nonempty_decode_step"] = step
        if step and any(r["hits"] for r in reports) and milestones["first_hit_step"] is None:
            milestones["first_hit_step"] = step
        if step and row["mer"] == 0.0 and milestones["zero_mer_step"] is None:
            milestones["zero_mer_step"] = step
        history.append(row)
        emit(row)
        if not quiet:
            first = reports[0]
            print(
                f"step={step} loss/token={row['loss_per_token']:.4f} mer={row['mer']:.3f} "
                f"blank_top1={row['blank_top1_ratio']:.3f} p_blank={row['mean_blank_prob']:.4f} "
                f"nonempty={row['nonempty_decodes']}/{len(reports)} "
                f"[{first['id']}] '{first['decoded']}' delim_frames={first['delimiter_top1_frames']} "
                f"other_frames={first['other_nonblank_top1_frames']} "
                f"max_nonblank_p={first['max_nonblank_prob']:.4f} "
                f"frame_var_ratio={first['frame_variance_ratio']:.3f} "
                f"below_floor={row['below_uninformative_floor']}/{len(reports)}",
                flush=True,
            )
        return row

    log_state(0, None, {})
    for step in range(1, steps + 1):
        if not order:
            order = list(range(len(items)))
            rng.shuffle(order)
        chosen = [order.pop() for _ in range(min(batch_size, len(order)))]
        batch = collator([items[index] for index in chosen])
        batch = {key: value.to(torch_device) for key, value in batch.items()}
        scale = min(1.0, step / warmup_steps) if warmup_steps else 1.0
        for group, base in zip(optimizer.param_groups, base_lrs):
            group["lr"] = base * scale
        with torch.autocast(torch_device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
            loss = model(**batch).loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite CTC loss at step {step} (infeasible target?)")
        loss.backward()
        grads = {
            "grad_norm_head": _grad_norm(head_params),
            "grad_norm_body": _grad_norm(body_params) if body_params else 0.0,
        }
        torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], max_grad_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if step % log_every == 0 or step == steps:
            row = log_state(step, float(loss.detach()), grads)
            if stop_at_zero_mer and row["mer"] == 0.0:
                break

    summary = {"kind": "probe_summary", **milestones,
               "final_step": history[-1]["step"], "final_mer": history[-1]["mer"],
               "final_loss_per_token": history[-1]["loss_per_token"],
               "final_decodes": [r["decoded"] for r in history[-1]["utterances"]]}
    emit(summary)
    if not quiet:
        print(json.dumps(summary, ensure_ascii=False))
    return {"config": header, "history": history, "summary": summary}


# ---------------------------------------------------------------------------
# Synthetic CPU fixture
# ---------------------------------------------------------------------------

SINGLE_UTTERANCE_ID = "ZH-CN_U0001_S0_103"
_INVENTORY = list("那你呢我们好的是不在") + ["OK", "HI"]


def _synthetic_vocab() -> dict[str, int]:
    """2,951 entries, built the same way as scripts/build_cs_dialogue_ctc.py."""
    alphabet = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'")
    for char in "".join(_INVENTORY):
        alphabet.add(char)
    code = 0x4E00
    while len(alphabet) < 2948:
        alphabet.add(chr(code))
        code += 1
    vocab: dict[str, int] = {"|": 0}
    for char in sorted(alphabet):
        vocab[char] = len(vocab)
    vocab["[UNK]"] = len(vocab)
    vocab["<blank>"] = len(vocab)
    return vocab


def _tone_audio(tokens: list[str], rng: np.random.Generator, sample_rate: int = 16_000) -> np.ndarray:
    """Encode each character as a distinct two-tone burst separated by short gaps."""
    symbols = sorted({c for token in _INVENTORY for c in token})
    freq = {s: 300.0 + 170.0 * i for i, s in enumerate(symbols)}
    pieces = [np.zeros(int(0.2 * sample_rate))]
    for t_index, token in enumerate(tokens):
        for char in token:
            n = int(0.14 * sample_rate)
            t = np.arange(n) / sample_rate
            envelope = np.hanning(n)
            f = freq[char]
            pieces.append(envelope * (0.5 * np.sin(2 * np.pi * f * t) + 0.3 * np.sin(2 * np.pi * 2.7 * f * t)))
            pieces.append(np.zeros(int(0.03 * sample_rate)))
        if t_index + 1 < len(tokens):
            pieces.append(np.zeros(int(0.05 * sample_rate)))
    pieces.append(np.zeros(int(0.2 * sample_rate)))
    audio = np.concatenate(pieces)
    audio = audio + 0.01 * rng.standard_normal(audio.shape)
    return np.clip(audio, -1, 1)


def _write_wav(path: Path, audio: np.ndarray, sample_rate: int = 16_000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (audio * 32767).astype("<i2")
    with wave.open(str(path), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(sample_rate)
        target.writeframes(pcm.tobytes())


def build_synthetic_fixture(root: str | Path, *, n_train: int = 12, n_dev: int = 6,
                            n_test: int = 4, seed: int = 0) -> Path:
    """Write a CS-Dialogue-shaped dataset root with tone-encoded utterances."""
    root = Path(root)
    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)
    vocab = _synthetic_vocab()
    (root / "processed").mkdir(parents=True, exist_ok=True)
    (root / "processed" / "vocab.json").write_text(
        json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")

    def sample_tokens() -> list[str]:
        return [py_rng.choice(_INVENTORY) for _ in range(py_rng.randint(3, 6))]

    def text_of(tokens: list[str]) -> str:
        out = ""
        for token in tokens:
            if token.isascii():
                out += (" " if out else "") + token + " "
            else:
                out += token
        return " ".join(out.split())

    def tag_of(tokens: list[str]) -> str:
        latin = sum(t.isascii() for t in tokens)
        return "<EN>" if latin == len(tokens) else "<MIX>" if latin else "<CN>"

    info_lines: list[str] = []
    splits: dict[str, list[tuple[str, list[str]]]] = {
        "train": [(SINGLE_UTTERANCE_ID, ["那", "你", "呢"])],
        "dev": [], "test": [],
    }
    for split, count in (("train", n_train), ("dev", n_dev), ("test", n_test)):
        while len(splits[split]) < count:
            uid = f"SYN-{split.upper()}_U{len(splits[split]):04d}"
            splits[split].append((uid, sample_tokens()))

    manifest_rows = []
    for split, rows in splits.items():
        index_dir = root / "data" / "index" / "short_wav" / split
        index_dir.mkdir(parents=True, exist_ok=True)
        text_lines, scp_lines = [], []
        for uid, tokens in rows:
            relative = f"audio/short_wav/{split}/{uid}.wav"
            audio = _tone_audio(tokens, rng)
            _write_wav(root / relative, audio)
            text, tag = text_of(tokens), tag_of(tokens)
            info_lines.append(f"1 {relative} {tag} {text}")
            text_lines.append(f"{uid} {text}")
            scp_lines.append(f"{uid} {relative}")
            if split == "train":
                manifest_rows.append({
                    "id": uid, "audio_path": relative, "text": text, "TAG": tag,
                    "speaker": "1", "split": "train",
                    "duration": round(len(audio) / 16_000, 3),
                    "normalized_text": " ".join(text.split()),
                    "ctc_text": ctc_text_from_transcript(text),
                })
        (index_dir / "text").write_text("\n".join(text_lines) + "\n", encoding="utf-8")
        (index_dir / "wav.scp").write_text("\n".join(scp_lines) + "\n", encoding="utf-8")
    info = root / "data" / "index" / "total_information" / "Information_Index.txt"
    info.parent.mkdir(parents=True, exist_ok=True)
    info.write_text("\n".join(info_lines) + "\n", encoding="utf-8")
    with (root / "processed" / "train_ctc_manifest.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=data_module.FIELDNAMES)
        writer.writeheader()
        writer.writerows(manifest_rows)
    (root / _SYNTHETIC_MARKER).write_text(json.dumps({
        "note": "Synthetic tone-encoded fixture for CPU pipeline tests. Not speech.",
        "counts": {"train": n_train, "dev": n_dev, "test": n_test},
    }), encoding="utf-8")
    return root


def build_tiny_wav2vec2(model_dir: str | Path, *, hidden_size: int = 64, layers: int = 2,
                        seed: int = 0) -> Path:
    """Save a tiny random wav2vec2 encoder with XLS-R's layout (stable layer norm,
    layer-norm conv extractor, 320x downsampling) plus its feature extractor."""
    from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2Model

    torch.manual_seed(seed)
    config = Wav2Vec2Config(
        hidden_size=hidden_size, num_hidden_layers=layers, num_attention_heads=4,
        intermediate_size=hidden_size * 2, conv_dim=(32,) * 7,
        conv_stride=(5, 2, 2, 2, 2, 2, 2), conv_kernel=(10, 3, 3, 3, 3, 2, 2),
        feat_extract_norm="layer", do_stable_layer_norm=True, conv_bias=True,
        num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=4,
        vocab_size=32,
    )
    model_dir = Path(model_dir)
    Wav2Vec2Model(config).save_pretrained(model_dir)
    Wav2Vec2FeatureExtractor(
        feature_size=1, sampling_rate=16_000, padding_value=0.0,
        do_normalize=True, return_attention_mask=True,
    ).save_pretrained(model_dir)
    return model_dir


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    probe = sub.add_parser("probe", help="Overfit fixed training utterances and log CTC state")
    probe.add_argument("--dataset-root", type=Path, required=True)
    probe.add_argument("--base-model", default="facebook/wav2vec2-xls-r-300m")
    probe.add_argument("--utterance-ids", help="Comma-separated retained-train IDs")
    probe.add_argument("--num-train", type=int, help="Use the first N manifest rows instead")
    probe.add_argument("--steps", type=int, default=1000)
    probe.add_argument("--lr", type=float, default=1e-4)
    probe.add_argument("--head-lr", type=float, help="Separate LR for lm_head (default: --lr)")
    probe.add_argument("--freeze", choices=("feature_encoder", "base", "none"),
                       default="feature_encoder",
                       help="base = linear probe: only lm_head trains")
    probe.add_argument("--warmup-steps", type=int, default=0)
    probe.add_argument("--batch-size", type=int, default=8)
    probe.add_argument("--log-every", type=int, default=25)
    probe.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    probe.add_argument("--keep-regularization", action="store_true",
                       help="Keep SpecAugment/dropout/layerdrop (default: off for overfitting)")
    probe.add_argument("--delimiter-policy", choices=("all", "latin_only"), default="all")
    probe.add_argument("--max-grad-norm", type=float, default=1.0)
    probe.add_argument("--seed", type=int, default=0)
    probe.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    probe.add_argument("--output", type=Path, help="JSONL log path")
    probe.add_argument("--stop-at-zero-mer", action="store_true")
    probe.add_argument("--synthetic", action="store_true",
                       help="Dataset root is a make-synthetic fixture")

    synth = sub.add_parser("make-synthetic", help="Create a CPU-only synthetic fixture")
    synth.add_argument("--root", type=Path, required=True)
    synth.add_argument("--model-dir", type=Path, required=True)
    synth.add_argument("--n-train", type=int, default=12)
    synth.add_argument("--hidden-size", type=int, default=64)
    synth.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "make-synthetic":
        build_synthetic_fixture(args.root, n_train=args.n_train, seed=args.seed)
        build_tiny_wav2vec2(args.model_dir, hidden_size=args.hidden_size, seed=args.seed)
        print(json.dumps({"dataset_root": str(args.root), "model_dir": str(args.model_dir)}))
        return
    run_probe(
        dataset_root=args.dataset_root, base_model=args.base_model,
        utterance_ids=args.utterance_ids.split(",") if args.utterance_ids else None,
        num_train=args.num_train, steps=args.steps, lr=args.lr, head_lr=args.head_lr,
        freeze=args.freeze, warmup_steps=args.warmup_steps, batch_size=args.batch_size,
        log_every=args.log_every, precision=args.precision,
        regularisation=args.keep_regularization, delimiter_policy=args.delimiter_policy,
        max_grad_norm=args.max_grad_norm, seed=args.seed, device=args.device,
        output=args.output, synthetic=args.synthetic, stop_at_zero_mer=args.stop_at_zero_mer,
    )


if __name__ == "__main__":
    main()
