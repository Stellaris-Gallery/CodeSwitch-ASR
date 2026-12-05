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
carry the tags `A`, `A-noise` and `B`. A-noise (#21) and B (#22) are implemented; B needs a
workstation dry run on the real private data before GPU training (see
[Condition B](#condition-b-private-training-data)). The reported Condition A result comes from
`configs/ft_cs_dialogue_validated.yaml`, which is unchanged.

### Condition A is already in W&B — do not retrain or re-upload it

Condition A was trained with W&B disabled and later backfilled as run `A_clean`, ID
`2mwhcmeh`. **Keep that run.** Do not create a second backfill. Its metadata is aligned with
A-noise/B in place.

**State of A_clean (2026-12-03, after two validation rounds):**
- Group `condition-comparison`, tag `A` and all five new `time/*` summary keys persisted.
  The summary additions appeared only some time after the Public API write: a propagation
  delay of more than about 2 minutes.
- The stale `time/total_minutes` (115.1, written by the first backfill as if it were a complete
  total) could **not** be removed. Neither path removed it:
  - the Public API: the full summary was sent without the key, in the same write whose
    additions did persist;
  - SDK resume: an explicit removal record, which the SDK serializes correctly (checked offline).
- The key was never logged as history. Most likely the backend (`api.forge.coreweave.com`)
  merges summary writes and ignores removals. This is inferred from these observations, not
  confirmed by W&B.
- The documented fallback is `--stale-key-policy deprecate`. It keeps `time/total_minutes`
  and adds `time/total_minutes_status`, a fixed "LEGACY, DO NOT USE … use
  `time/partial_total_minutes`" note. The script prints a `LIMITATION` line on every run
  instead of reporting the key as deleted. It only adds a key, so `test/*`, `ours_test/*`
  and all other metrics are untouched.
- Every live write needs a fresh read-only preview and Charlie's explicit approval.
- W&B UI and history checks are still pending.

```powershell
# 1) fully local: prints the planned history/summary, never imports or contacts W&B
uv run python scripts/wandb_backfill_run.py `
  --run-id 2mwhcmeh --name A_clean `
  --run-dir checkpoints/ft_cs_dialogue_validated `
  --test-json checkpoints/A_clean_public_test_metrics.json --dry-run `
  --stale-key-policy deprecate
# 2) read-only preview: reads the existing run and prints the exact diff, writes nothing
uv run python scripts/wandb_backfill_run.py `
  --run-id 2mwhcmeh --name A_clean `
  --run-dir checkpoints/ft_cs_dialogue_validated `
  --test-json checkpoints/A_clean_public_test_metrics.json --stale-key-policy deprecate
# 3) only after the preview is approved: apply, then verify with fresh reads
uv run python scripts/wandb_backfill_run.py `
  --run-id 2mwhcmeh --name A_clean `
  --run-dir checkpoints/ft_cs_dialogue_validated `
  --test-json checkpoints/A_clean_public_test_metrics.json --stale-key-policy deprecate --yes
echo "exit code: $LASTEXITCODE"   # 0 = everything verified; 2 = partial update
# 4) independent check in a NEW process: must print "Existing run already matches"
#    plus the LIMITATION line for time/total_minutes
uv run python scripts/wandb_backfill_run.py `
  --run-id 2mwhcmeh --name A_clean `
  --run-dir checkpoints/ft_cs_dialogue_validated `
  --test-json checkpoints/A_clean_public_test_metrics.json --stale-key-policy deprecate
```

How `--yes` writes:
- **Never creates a run, never appends history.** It aborts if the run does not exist or is
  not named `A_clean`.
- **Two separate writes**, because W&B has no atomic update of run fields plus summary, and
  only outstanding differences are written:
  1. group/tags through the Public API (`run.update()`; tags are only added);
  2. summary keys through `--summary-method api` (default; Public API upsert, whose additions
     did persist after a delay) or `--summary-method resume` (SDK
     `wandb.init(id="2mwhcmeh", resume="must")`, which fails instead of creating a run; it makes
     no `log()` call, with stats, console, code and git capture off).
- **Side effect of `resume`:** the run's state goes back to running and then finished, and W&B
  runtime bookkeeping keys may change.
- **Removing keys:** removal of summary keys did not persist with either method (see above), so
  use `--stale-key-policy deprecate` for stale keys.

Verification and failure reporting:
- **Fresh reads.** After each write, the script re-reads the run with a new `wandb.Api()`;
  `Api.run()` caches Run objects, and that cache caused the earlier false confirmation.
- **Polling.** It polls up to `--verify-timeout` (default 600 s) and prints every
  observation. "persisted after N s" means a backend delay; "NOT persisted" at the timeout means
  the change is not visible yet. Check it with a read-only preview later before writing
  again.
- **Exit status.** Any partial result is printed as `PARTIAL UPDATE` and the script exits
  with status 2.

**Limitation:** W&B cannot rewrite history that was already logged. A_clean's existing
`time/epoch_minutes` curve stays as uploaded; its meaning is recorded in the summary key
`time/timing_source = checkpoint_mtime_interval`.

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

- **Which key to read:** pure training time is `time/epoch_train_minutes`;
  `time/epoch_minutes` is total epoch wall clock.
- **Outside every epoch:** the final full-Dev evaluation of the best checkpoint, model loading
  and data setup.
- **After `--resume-from-checkpoint`:** the new process did not time the earlier epochs, so
  the total is labelled partial.

**Historical Condition A timing is a different measurement and only approximately comparable.**
It was reconstructed from the modification times of consecutive `epoch-N/training_state.pt`
files:
- **What it includes:** Dev evaluation, diagnostics and checkpoint overhead, like
  `time/epoch_minutes`.
- **What it also contains** that live `perf_counter` timing leaves out: writing
  `validation_progress.json`, console output, the gap between one epoch's save and the next
  epoch's start, and file-system timestamp granularity.
- **What it cannot give:** a split into training and Dev time.
- **Zero or negative intervals:** these come from reordered timestamps. They are marked
  unavailable together with the intervals that share their endpoints, and a warning is printed.

Values recorded by the workstation run (2026-12-03, Issue #16 lists them rounded to 0.1):

| Epoch | Checkpoint-to-checkpoint minutes |
|---|---:|
| 1 | unavailable (no previous checkpoint) |
| 2 | 28.73 |
| 3 | 28.93 |
| 4 | 29.11 |
| 5 | 28.37 |

- **Mean over the four timed epochs:** 28.785 min.
- **115.14 min is a partial total** for epochs 2–5 only, not the total training time. Epoch 1
  is not estimated.
- **Missing keys:** `time/epoch_train_minutes` and `time/dev_eval_minutes` do not exist for A.
- **Comparing with A-noise/B:** use `time/epoch_minutes` only, and treat A's values as
  approximate.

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


## Condition B: private training data

Config: `configs/ft_cs_dialogue_noise_ours.yaml` (`train_sets: [public_train_noisy, ours_train]`).
Every hyperparameter equals A-noise; the run starts from the pretrained
`facebook/wav2vec2-xls-r-300m` with a fresh CTC head (`require_fresh_checkpoint: true`), keeps
the train-only 2,951-token vocabulary, and selects checkpoints on the full public dev MER only.

**Inputs** (`ours:` in `configs/data.yaml`, paths relative to the repo root):
`recordings/ours/train_manifest.csv` (sessions 1-2, used for training) and
`recordings/ours/test_manifest.csv` (sessions 3-4, read only for the isolation checks).
Both come from `scripts/prepare_ours.py` and are git-ignored.

**Isolation (hard errors, never filters; fails closed on both manifests).** Training stops if
a training row is not `split=train` or belongs to a non-training session; if a test row is not
`split=test` or belongs to a non-test session; if either manifest has duplicate ids or no rows
for one of its configured sessions; if any training **or test** audio file is missing (checked
before hashing, so an incomplete held-out set can never produce a false "zero overlap"); or if
the two manifests share a session, utterance id, audio path or audio content (SHA-256). Also
if either manifest is missing or empty, a column is missing, training audio is not 16-kHz mono,
or no row is eligible. The report lists train / test row counts, files hashed and unique
SHA-256 values separately. On the workstation expect 348 train / 527 test rows before
filtering.

**Room tone (shared by dry run and training).** `augment.validate_room_tone` checks the
`augment:` inputs from WAV headers only: at least one file matches `room_tone_glob`; no match is
test-session room tone; every name is `session<NN>_train_roomtone<k>.wav` from
`prepare_ours.py` (unknown provenance is an error); every session is in
`ours.train_conversations`; every file is non-empty 16-kHz 16-bit mono. `load_room_tone` runs
the same check before reading audio, so the dry run fails exactly when training would. RIR
simulation is skipped in the dry run.

**Eligibility (per utterance, reported with ids):** `empty_target` (no MER tokens, e.g. only
`<laugh>`), `unintelligible` (`**`), `oov` (a character outside the vocabulary; the vocabulary is
never expanded and targets are never mapped to `[UNK]`), `ctc_infeasible` (target needs more
CTC frames than the audio yields, using the model's feature-encoder geometry), `duration` (only
if `max_train_duration_seconds` is set). Each eligible utterance is used once per epoch; no
oversampling or weighting. Private audio is never augmented (`no_augment_ids`).

**Audit:** the dry run prints public / private counts before and after filtering, exclusions
by reason, OOV and CTC-feasibility statistics, isolation results, the room-tone preflight
(`train_augmentation_preflight`), augmentation scope, initialization source and the
model-selection set. The dry run writes no files and does not create the output directory
(`train_exclusions.json` is written only by real runs). Real runs also write
`<output_dir>/private_train_report.json` (ids only, no transcripts) and log counts to W&B
config (`train_composition`, `private_train`).

### Windows PowerShell (workstation, repo root)

```powershell
# 1. Dry run on the real private data (no training, no files written).
#    Read "private_train" (expect 348 train / 527 test rows before filtering) and "train_augmentation_preflight".
uv run python -m codeswitch_asr.finetune train --config configs/ft_cs_dialogue_noise_ours.yaml --dataset-root "$env:CS_DIALOGUE_ROOT" --device cuda --dry-run

# 2. Full training on GPU 0 (~2.5 h). Note the W&B run id it prints.
$env:CUDA_VISIBLE_DEVICES = "0"
uv run python -m codeswitch_asr.finetune train --config configs/ft_cs_dialogue_noise_ours.yaml --dataset-root "$env:CS_DIALOGUE_ROOT" --device cuda

# 3. Public Test, written into the B run
uv run python -m codeswitch_asr.finetune evaluate --checkpoint checkpoints/ft_cs_dialogue_noise_ours/best --config configs/ft_cs_dialogue_noise_ours.yaml --split public_test --batch-size 4 --device cuda --mixed-precision bf16 --wandb-run-id <RUN_ID>

# 4. Own ESP32 test set (local results; --manifest does not take --wandb-run-id)
uv run python -m codeswitch_asr.finetune evaluate --checkpoint checkpoints/ft_cs_dialogue_noise_ours/best --config configs/ft_cs_dialogue_noise_ours.yaml --manifest recordings/ours/test_manifest.csv --device cuda --batch-size 4
```
Step 4 writes `outputs/eval/ft_cs_dialogue_noise_ours_best__test_manifest/metrics.json`; copy its
numbers into the B run's summary (`ours_test/*`) the same way as for A and A-noise.
