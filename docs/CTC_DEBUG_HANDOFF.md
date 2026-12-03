# CTC Convergence Debugging Handoff

This note prepares an independent investigation of the CTC convergence issue on
`testing/ctc-debug`. It records the current implementation and repeatable
experiments; it does not propose or apply a fix. Commands assume the repository
root as the working directory. Keep datasets, checkpoints, model caches, and
run outputs outside Git.

## What is known

### Reported by the issue

The issue description reports validation MER near 1.0, frequent empty greedy
decodes, collapse toward blank predictions, and prior 50-sample, 8-sample, and
single-sample experiments without reliable convergence. It also reports
gradient flow and CTC-head parameter updates. No experiment logs or checkpoints
accompany this handoff, so these are reported observations, not results
independently reproduced here.

### Confirmed in this repository

- Training loads the train manifest and official dev split, uses a dynamically
  padded CTC dataloader, initializes `facebook/wav2vec2-xls-r-300m`, freezes the
  feature encoder per config, and uses AdamW plus the configured scheduler.
- Dev is used for model selection. Public test evaluation is a separate
  `evaluate` command and should only be used after selecting a checkpoint.
- The default experiment uses batch size 8, five epochs, BF16, and summed CTC
  loss. The overfit profiles use mean CTC loss; the code records this parameter
  but does not establish that it causes collapse.
- Training diagnostics record input/target lengths, blank/nonblank frame
  counts, loss, gradient information, and whether CTC-head parameters changed.
  The single-utterance diagnostic additionally records loss, MER, greedy
  decoding, blank top-1 ratio, and mean blank probability.
- `ft_cs_dialogue_tiny_overfit.yaml` and
  `ft_cs_dialogue_single_utterance.yaml` each select the same single utterance,
  `ZH-CN_U0001_S0_103`. Neither is an eight-sample config. The 50-sample config
  is separate.
- No full GPU convergence result is established by the repository
  documentation. The commands below that train or load XLS-R require local
  validation on suitable hardware.

See [`CTC_PIPELINE_SETUP.md`](CTC_PIPELINE_SETUP.md) for additional pipeline
background and [`CS_DIALOGUE_CONFIG_MIGRATION.md`](CS_DIALOGUE_CONFIG_MIGRATION.md)
for preparation counts and vocabulary invariants.

## Environment and dataset

Install Python 3.12, `uv`, and the locked project environment:

```bash
uv sync --group dev
```

Set `CS_DIALOGUE_ROOT` to a local copy of the prepared CS-Dialogue dataset. No
absolute machine-specific dataset path belongs in this document or in tracked
configuration:

```bash
export CS_DIALOGUE_ROOT="/path/to/CS-Dialogue"
```

On PowerShell, use:

```powershell
$env:CS_DIALOGUE_ROOT = "<local path to CS-Dialogue>"
```

Required source data and generated files:

```text
$CS_DIALOGUE_ROOT/
├── audio/short_wav/                         # extracted mono 16 kHz WAV files
├── data/index/short_wav/{train,dev,test}/   # official text and wav.scp indexes
├── data/index/total_information/Information_Index.txt
└── processed/
    ├── train_ctc_manifest.csv               # generated from official train only
    └── vocab.json                           # generated from retained train only
```

The vocabulary builder reads the official train index, metadata, and extracted
audio and writes to `processed/` under the external dataset root:

```bash
uv run python scripts/build_cs_dialogue_ctc.py --dataset-root "$CS_DIALOGUE_ROOT"
```

Expected preparation contract: 26,239 official train entries, with
unintelligible entries removed to yield 25,568 retained train utterances; 6,186
dev and 6,257 test utterances; and 2,951 contiguous vocabulary IDs including
`|`, `[UNK]`, and `<blank>`. The CTC blank must be the tokenizer pad ID and must
not occur in targets. The vocabulary is derived from retained train only;
unseen dev/test characters map to `[UNK]`. Do not rebuild it using dev or test.

## Experiments

Use fresh output directories for each run. These experiments initialize from
the configured pretrained model; do not resume a collapsed checkpoint. The
`require_fresh_checkpoint` setting in each overfit config rejects resume
checkpoints. Run training commands on a CUDA-capable machine and mark results
as pending until locally executed.

### Small subset (8 or 50 training utterances)

The checked-in overfit config is the 50-sample profile: mean CTC loss, 20
epochs, and a 200-sample dev subset for additional metrics. `--max-steps 200`
caps training steps. Use `--max-train-samples 8` for an eight-sample variant;
use `50` for the configured-size run:

```bash
uv run python -m codeswitch_asr.finetune train \
  --config configs/ft_cs_dialogue_overfit.yaml \
  --dataset-root "$CS_DIALOGUE_ROOT" \
  --output-dir checkpoints/ctc-debug/overfit-8 \
  --max-train-samples 8 \
  --max-steps 200 \
  --device cuda \
  --disable-wandb
```

For 50 samples, change the sample limit and output directory to `50` and
`checkpoints/ctc-debug/overfit-50`. Record the exact command and git commit with
each result. This profile still evaluates full dev for checkpoint selection;
the configured dev subset provides extra train/dev subset metrics, not a
replacement for that selection pass.

### Single-utterance diagnostic

The config fixes the training record to `ZH-CN_U0001_S0_103`, runs up to 40
epochs, disables diagnostic SpecAugment/dropout, and skips final full-dev
evaluation. Limit to 200 steps for a bounded diagnostic run:

```bash
uv run python -m codeswitch_asr.finetune train \
  --config configs/ft_cs_dialogue_single_utterance.yaml \
  --dataset-root "$CS_DIALOGUE_ROOT" \
  --output-dir checkpoints/ctc-debug/single-utterance \
  --max-steps 200 \
  --device cuda \
  --disable-wandb
```

`ft_cs_dialogue_tiny_overfit.yaml` is another one-utterance profile, with its
own configured warmup and diagnostic settings; it is not an eight-sample run.
Use a separate output directory if comparing the two profiles.

### Outputs to preserve for investigation

Each run writes `validation_progress.json` under its output directory, along
with best/sparse checkpoints and applicable metrics. Keep local copies of the
progress JSON, full stdout, exact YAML/config, command, package/hardware
details, and commit SHA. Do not commit logs containing sensitive information,
checkpoints, audio, manifests, vocabularies, or local environment details.
Report missing or failed runs as such; do not infer convergence from gradients
or parameter updates alone.

## Offline validation without the dataset or GPU

The normal unit suite does not require the CS-Dialogue files, model downloads,
or a GPU:

```bash
uv run pytest
```

It covers configuration validation, diagnostics, decoding, and training
utilities. This is a code-level check, not a reproduction of convergence.

The data smoke test requires the external dataset, but its default mode does
not load XLS-R or use a GPU:

```bash
uv run python scripts/smoke_ctc_data.py --dataset-root "$CS_DIALOGUE_ROOT"
```

Its optional `--gpu-smoke` mode downloads/loads XLS-R and requires CUDA. The
training `--dry-run --device cpu` mode also avoids model loading and training,
but still needs the dataset manifest, official dev indexes, and audio files:

```bash
uv run python -m codeswitch_asr.finetune train \
  --config configs/ft_cs_dialogue_overfit.yaml \
  --dataset-root "$CS_DIALOGUE_ROOT" \
  --max-train-samples 8 \
  --max-steps 10 \
  --device cpu \
  --dry-run \
  --disable-wandb
```

Without the dataset, use `uv run pytest` and inspect config/parser behavior; do
not report the data smoke test, dry run, or GPU convergence experiment as
completed.

## Open investigation questions (not established causes)

The following are questions for the independent investigation, not conclusions
or proposed fixes:

- Do blank-dominant logits or empty greedy decodes reproduce from a fresh head
  on the fixed utterance and small subset?
- How do CTC input/target lengths, repeated labels, blank statistics, loss
  reduction, and decoded targets change over training steps?
- Are the recorded gradients and parameter changes consistent with useful
  optimization, and do they correspond to improving predictions?
- Can results be reproduced across the 8-sample, 50-sample, and single-sample
  profiles with identical recorded environments?

No experiment outcome is asserted here. GPU-dependent findings need to be
filled in only after executing and recording the corresponding experiment.
