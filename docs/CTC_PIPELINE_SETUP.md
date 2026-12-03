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

### Setup

Authenticate on the workstation with `wandb login` (or the W&B-supported `WANDB_API_KEY`
environment variable; never put credentials in YAML, source, or commits). Comparison runs
live in entity `codeswitch-asr`, project `codeswitch-asr`, group `condition-comparison`.
`WANDB_ENTITY`, `WANDB_PROJECT`, `WANDB_RUN_GROUP` and `WANDB_MODE` override the YAML
(precedence: CLI flag > environment > YAML > these defaults). `WANDB_MODE=offline` logs
locally; `wandb.enabled: false` or `--disable-wandb` turns tracking off. Model-checkpoint
artifacts are uploaded only when `wandb.log_model: true` (default `false`). Recordings,
transcripts and prediction CSVs are never uploaded; manifest evaluation (`--manifest`) stays
local and rejects `--wandb-run-id`.

`configs/ft_cs_dialogue.yaml`, `ft_cs_dialogue_noise.yaml` and `ft_cs_dialogue_noise_ours.yaml`
carry the tags `A`, `A-noise` and `B`. **A-noise and B must wait** until the noise-augmentation
and private-data pipelines are integrated and smoke-tested (the training CLI still rejects
their training sets). The reported Condition A result comes from
`configs/ft_cs_dialogue_validated.yaml`, which is unchanged.

### Condition A is already in W&B — do not retrain or re-upload it

Condition A was trained with W&B disabled and later backfilled as run `A_clean`, ID
`2mwhcmeh`. **Keep that run.** Do not create a second backfill. To align its metadata with
A-noise/B (group `condition-comparison`, tags `A` + `backfilled`, summary keys below), update it
in place:

```powershell
# 1) fully local: prints the planned history/summary, never imports or contacts W&B
uv run python scripts/wandb_backfill_run.py `
  --run-id 2mwhcmeh --name A_clean `
  --run-dir checkpoints/ft_cs_dialogue_validated `
  --test-json checkpoints/A_clean_public_test_metrics.json --dry-run
# 2) read-only preview: reads the existing run and prints the exact diff, writes nothing
uv run python scripts/wandb_backfill_run.py `
  --run-id 2mwhcmeh --name A_clean `
  --run-dir checkpoints/ft_cs_dialogue_validated `
  --test-json checkpoints/A_clean_public_test_metrics.json
# 3) apply the diff (one Public API write); running it again changes nothing
uv run python scripts/wandb_backfill_run.py `
  --run-id 2mwhcmeh --name A_clean `
  --run-dir checkpoints/ft_cs_dialogue_validated `
  --test-json checkpoints/A_clean_public_test_metrics.json --yes
```

The update uses the W&B Public API (`wandb.Api().run(...)`, `run.update()`), never
`wandb.init`, so it cannot create a run and appends no history. It only adds tags (never
removes), sets the group, sets summary keys, and removes `time/total_minutes` if a previous
backfill wrote it for an incomplete set of epochs. It aborts if the run does not exist or if
its name is not `A_clean`. **Limitation:** W&B cannot rewrite history that was already
logged. A_clean's existing `time/epoch_minutes` curve stays as uploaded; its meaning is
recorded in the summary key `time/timing_source = checkpoint_mtime_interval`.

Without `--run-id` the script creates a new run instead; it refuses when a run with the same
`--name` already exists in the project. That mode is only for runs that were never uploaded.

### Metric axes and keys (identical for A, A-noise and B)

- Step-level (`train/loss`, `train/lr`) use `train/global_step`. They are listed by exact
  name, not as `train/*`, because `train/epoch_loss` shares the prefix but is epoch-level.
- Epoch-level (`dev/*`, `time/*`, `train/epoch_loss`, `train_subset/*`, `dev_subset/*`,
  `ctc/*`, `fixed/*`) use `epoch`.
- Summary: `best/epoch`, `best/dev_MER`, `best_dev/MER/{CN,EN,MIX}` (full Dev of the
  selected checkpoint); `test/MER`, `test/loss`, `test/MER/{CN,EN,MIX}` (Public Test);
  `time/timing_source`, `time/total_minutes` *or* `time/partial_total_minutes`,
  `time/timed_epochs`, `time/untimed_epochs`, `time/mean_timed_epoch_minutes`.
- Values are logged at full precision (no rounding of MER/loss).

### Timing definitions

New runs record three durations per epoch (`validation_progress.json` in seconds, W&B in
minutes), measured with `time.perf_counter()` and a CUDA synchronize at each boundary:

| Key | Starts | Ends | Includes |
|---|---|---|---|
| `epoch_train_seconds` / `time/epoch_train_minutes` | top of the epoch's training loop | last optimizer step | forward/backward/optimizer, per-step CTC & gradient diagnostics |
| `dev_eval_seconds` / `time/dev_eval_minutes` | after training | after model-selection Dev evaluation | full Dev, or the Dev subset when configured |
| `epoch_seconds` / `time/epoch_minutes` | top of the epoch's training loop | after this epoch's checkpoint writes | everything above + train-subset/fixed-utterance diagnostics + `best`/`epoch-N` checkpoint writes |

Pure training time is `time/epoch_train_minutes`; `time/epoch_minutes` is total epoch wall
clock. The final full-Dev evaluation of the best checkpoint, model loading and data setup are
outside every epoch. After `--resume-from-checkpoint`, earlier epochs were not timed by the
new process, so the total is labelled partial.

**Historical Condition A timing is a different measurement.** It was reconstructed from the
modification times of consecutive `epoch-N/training_state.pt` files. That interval has the same
*boundaries* as the new `time/epoch_minutes` (one checkpoint write to the next, so it includes
Dev evaluation, diagnostics and checkpoint overhead), but it is not a `perf_counter`
measurement, and it cannot be split into training and Dev time:

| Epoch | Checkpoint-to-checkpoint minutes |
|---|---:|
| 1 | unavailable (no previous checkpoint) |
| 2 | 28.7 |
| 3 | 28.9 |
| 4 | 29.1 |
| 5 | 28.4 |

Mean over the four timed epochs: 28.775 min. `115.1` min is a **partial** total for epochs 2–5
only, not the total training time. Epoch 1 is not estimated. `time/epoch_train_minutes` and
`time/dev_eval_minutes` are absent for A. When comparing A with A-noise/B, compare
`time/epoch_minutes` only, and read A's values as approximate.

### Public Test metrics

`finetune evaluate --split public_test` always writes `public_test_metrics.json` to the
checkpoint's parent (the run folder, e.g. `checkpoints/ft_cs_dialogue_validated/`), or to
`--output-dir` when given; it never writes inside the checkpoint folder. Use `--output-dir`
when evaluating a copy such as `checkpoints/A_clean_best_FROZEN`, whose parent is the shared
`checkpoints/` folder. Dev evaluation never writes this file.

With `--wandb-run-id ID` the existing run is resumed with `resume="must"` (never created) and
only its `test/*` summary keys are updated; no history rows are logged. Entity/project come
from `--wandb-entity`/`--wandb-project`, then the environment, then the YAML, then
`codeswitch-asr` (the validated A config has no entity, so the default matters). Offline or
disabled W&B mode is rejected up front instead of silently dropping the upload. For A-noise or
B, after training:

```powershell
uv run python -m codeswitch_asr.finetune evaluate `
  --checkpoint "checkpoints\ft_cs_dialogue_noise\best" `
  --config configs/ft_cs_dialogue_noise.yaml `
  --dataset-root "$env:CS_DIALOGUE_ROOT" `
  --split public_test --device cuda --wandb-run-id RUN_ID
```

Condition A's Public Test result is already in `checkpoints/A_clean_public_test_metrics.json`
and is applied through the backfill update above; it does not need to be re-evaluated.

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
