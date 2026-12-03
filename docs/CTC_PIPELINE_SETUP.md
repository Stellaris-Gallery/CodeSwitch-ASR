# CodeSwitch-ASR — CTC Data Loader and GPU Smoke Test

This pack implements `src/codeswitch_asr/data.py`, adds `scripts/smoke_ctc_data.py`, and adds offline tests. It deliberately leaves `finetune.py` untouched; a smoke test is not a training experiment.

## Preconditions

- Python 3.12 and the main repository's `uv sync` environment
- `D:\Deeplearning Final Project\Datasets\CS-Dialogue` populated with the official `data/index` and extracted `audio/short_wav`
- `processed/train_ctc_manifest.csv` and `processed/vocab.json` generated earlier
- 25,568 retained train utterances / 2,951 vocabulary tokens

## Commands (PowerShell from the main repository root)

```powershell
$env:CS_DIALOGUE_ROOT = "D:\Deeplearning Final Project\Datasets\CS-Dialogue"
uv run pytest
uv run python scripts/smoke_ctc_data.py --dataset-root "$env:CS_DIALOGUE_ROOT"
```

This first pass constructs a `dev_ctc_manifest.csv` in the external dataset directory, checks out-of-vocabulary labels without changing the train-only vocabulary, and tests two WAV files, tokenizer, and dynamic padding.

If it passes, optionally perform a real XLS-R CUDA forward/backward sanity check (downloads a sizable model):

```powershell
uv run python scripts/smoke_ctc_data.py --dataset-root "$env:CS_DIALOGUE_ROOT" --gpu-smoke
```

## Expected invariants

- Train: 25,568 retained rows, zero train OOV characters
- Dev: 6,186 official rows, **not** filtered for `**` or duration
- Vocabulary length: exactly 2,951, including `|`, `[UNK]`, `<blank>`
- No implicit `<s>`/`</s>` additions (the tokenizer explicitly sets `bos_token=None`, `eos_token=None`)
- `pad_token_id == vocab["<blank>"]`; CTC labels never contain the blank token
- Variable-length audio padded dynamically; padded label positions set to `-100`
- For dev/test, unseen characters are counted and mapped to `[UNK]` by the tokenizer (do not rebuild vocabulary using dev/test)

## Next milestone

`finetune.py` now provides the 1-GPU CTC training entry point. It loads the
train-only vocabulary, fine-tunes the XLS-R CTC head, evaluates the official
dev split for model selection, logs metrics/config/checkpoints to W&B, and runs
the official public test split only after training. Private `ours_test`
checkpoints remain outside this repository.

Run a 1-GPU experiment with:

```powershell
$env:CS_DIALOGUE_ROOT = "D:\Deeplearning Final Project\Datasets\CS-Dialogue"
uv run python -m codeswitch_asr.finetune train --config configs/ft_cs_dialogue.yaml
```

For a reproducible 50-utterance workstation overfit check:

```powershell
$env:CS_DIALOGUE_ROOT = "D:\Deeplearning Final Project\Datasets\CS-Dialogue"
uv run python -m codeswitch_asr.finetune train `
  --config configs/ft_cs_dialogue_overfit.yaml `
  --dataset-root "$env:CS_DIALOGUE_ROOT" `
  --max-train-samples 50 `
  --max-steps 200 `
  --device cuda `
  --disable-wandb
```

Dry-run (no model download or training):

```powershell
uv run python -m codeswitch_asr.finetune train `
  --config configs/ft_cs_dialogue.yaml `
  --dataset-root "$env:CS_DIALOGUE_ROOT" `
  --max-train-samples 50 `
  --max-steps 10 `
  --device cpu `
  --dry-run `
  --disable-wandb
```

Public test evaluation is deliberately separate and never affects model selection:

```powershell
uv run python -m codeswitch_asr.finetune evaluate `
  --checkpoint "checkpoints\ft_cs_dialogue\best" `
  --dataset-root "$env:CS_DIALOGUE_ROOT" `
  --split public_test `
  --device cuda
```

## W&B tracking and timing

Authenticate on the workstation with `wandb login` (or provide the API key through
the W&B-supported `WANDB_API_KEY` environment variable; never put credentials in
YAML or source). The comparison runs use entity/project `codeswitch-asr` and group
`condition-comparison`. Set `WANDB_ENTITY`, `WANDB_PROJECT`, or
`WANDB_RUN_GROUP` to override those defaults. `WANDB_MODE=offline` selects offline
logging; `WANDB_MODE=online` uploads runs, while `wandb.enabled: false` or
`--disable-wandb` disables tracking. Checkpoint artifacts are off by default and
are uploaded only when `wandb.log_model: true`.

The experiment configs tag the clean, noise, and private-data comparisons as
`A`, `A-noise`, and `B`. Do not start A-noise or B until their data pipelines have
been integrated and smoke-tested. The validated Condition A configuration remains
`configs/ft_cs_dialogue_validated.yaml` and is not changed by these tracking settings.

Each epoch reports and stores `epoch_train_seconds` and `dev_eval_seconds` in
`validation_progress.json`. Training time spans the training loop; Dev time spans
the model-selection Dev evaluation (the configured full Dev set or Dev subset).
`time/epoch_minutes` is wall time from the beginning of training through the end
of that Dev evaluation, so it includes both phases and loop overhead; it is not
pure training time. Live timing stops at the end of Dev evaluation and excludes
checkpoint writes, later diagnostics, and final evaluation. By contrast,
historical backfilled wall-clock durations are reconstructed from checkpoint
timestamps and include checkpoint overhead as well as evaluation. W&B logs these
three durations as `time/epoch_train_minutes`,
`time/dev_eval_minutes`, and `time/epoch_minutes`. Training-step `train/*` metrics
use `train/global_step`; Dev, timing, epoch loss, subset, CTC, and fixed-utterance
metrics use `epoch`, allowing epoch curves to be compared across conditions.

The historical A run predates exact phase timing. Backfill can reconstruct total
epoch wall time from checkpoint file modification times, but cannot recover
training-only and Dev-only durations. Missing intervals stay unavailable; the
known 115.1-minute total covers epochs 2–5 only and must be treated as partial.
Run the backfill locally first with `--dry-run`, and upload only after reviewing
the output:

```powershell
uv run python scripts/wandb_backfill_run.py `
  --run-dir checkpoints/ft_cs_dialogue_validated `
  --config configs/ft_cs_dialogue_validated.yaml `
  --name A --test-json checkpoints/A_clean_public_test_metrics.json --dry-run
```

Remove `--dry-run` to upload the backfill into the configured group. Public Test
results are saved beside the checkpoint parent as `public_test_metrics.json`.
To add the metrics to an existing training run, pass its run ID; this resumes the
run with `resume="must"` and does not create a new run when the option is omitted:

```powershell
uv run python -m codeswitch_asr.finetune evaluate `
  --checkpoint "checkpoints\ft_cs_dialogue_validated\best" `
  --config configs/ft_cs_dialogue_validated.yaml `
  --dataset-root "$env:CS_DIALOGUE_ROOT" `
  --split public_test --device cuda --wandb-run-id RUN_ID
```

The 50-sample run records fixed-subset train loss/MER and the configured dev
subset loss/MER in `validation_progress.json`. When a dev subset is configured,
intermediate model selection uses that subset (`selection_scope: dev_subset`);
full official dev is evaluated only once, from the best checkpoint, after
training (unless `skip_full_dev_evaluation: true`). Note the step budget:
50 samples / batch 8 x 20 epochs = 140 optimizer steps, whatever `--max-steps`
says above that.

Use `--disable-wandb` for local-only runs or set `wandb.enabled: false` in the
experiment YAML. Resume a previous run with
`--resume-from-checkpoint checkpoints/ft_cs_dialogue/best`.

## Experiment status

- `ft_cs_dialogue.yaml`: implemented clean public-train pipeline.
- `ft_cs_dialogue_noise.yaml`: configuration present; room-tone/reverb augmentation is not implemented yet.
- `ft_cs_dialogue_noise_ours.yaml`: configuration present; private-recording collection and in-domain training data are not implemented yet.
- No full GPU training or 50-sample overfit validation is claimed by this repository snapshot.

## CTC numerical stability diagnostics

`ctc_loss_reduction` is configurable and defaults to `sum` for existing
configs. The small overfit profiles use `mean`:

- `sum` adds the per-utterance negative log-likelihoods over the batch.
- `mean` divides each utterance's NLL by its target length, then averages over the batch.

The two differ by a per-batch scale factor. AdamW normalises each parameter's
update by its running gradient RMS, so a constant loss scale has (almost) no
effect on the updates; gradient clipping happens before that normalisation.
A CPU A/B through `train()` gave near-identical curves (see
`CLAUDE_DEBUG_REPORT.md`). This is therefore not expected to explain blank
collapse. Evaluation losses are now reported per target token regardless of
the training reduction.

Training diagnostics are written to `validation_progress.json` and stdout:
CTC input/target lengths, blank and nonblank frame counts, total/head gradient
norms, finite/nonzero CTC-head gradients, and whether head parameters changed.

Run the fresh one-utterance diagnosis (do not resume collapsed checkpoints).
Despite its name, `ft_cs_dialogue_tiny_overfit.yaml` selects ONE utterance, and
runs 40 optimizer steps (one per epoch) regardless of `--max-steps`:

```powershell
$env:CS_DIALOGUE_ROOT = "D:\Deeplearning Final Project\Datasets\CS-Dialogue"
uv run python -m codeswitch_asr.finetune train `
  --config configs/ft_cs_dialogue_tiny_overfit.yaml `
  --dataset-root "$env:CS_DIALOGUE_ROOT" `
  --max-steps 200 `
  --device cuda `
  --disable-wandb
```

Run the exact one-utterance CTC convergence diagnostic:

```powershell
$env:CS_DIALOGUE_ROOT = "D:\Deeplearning Final Project\Datasets\CS-Dialogue"
uv run python -m codeswitch_asr.finetune train `
  --config configs/ft_cs_dialogue_single_utterance.yaml `
  --dataset-root "$env:CS_DIALOGUE_ROOT" `
  --max-steps 200 `
  --device cuda `
  --disable-wandb
```

This also runs exactly 40 optimizer steps (one per epoch, 10 warmup).
For step-budget experiments use `python -m codeswitch_asr.ctc_debug probe`
(see `CLAUDE_DEBUG_REPORT.md`).

The single-utterance profile initializes XLS-R from the pretrained encoder with
a fresh CTC head, disables SpecAugment/dropout/layerdrop, uses constant learning
rate with warmup, saves sparse checkpoints, and does not evaluate full Dev at the
end. It records CTC loss, MER, greedy decoding, blank top-1 ratio, and mean blank
probability for `ZH-CN_U0001_S0_103` in `validation_progress.json`.

Do not commit any `.wav`, processed manifest, model weight, or HF cache to the public repository.
