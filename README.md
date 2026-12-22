# CodeSwitch-ASR

**Evaluating Data Augmentation and In-Domain Adaptation
for Mandarin-English Code-Switching Speech Recognition**

COMP 395 — Deep Learning Final Project  
Occidental College · Fall 2026

**Status:** Conditions A, A-noise, and B have completed
training and evaluation. The final research paper and
statistical analysis are complete.

## Final Paper

- [Final Research Paper (PDF)](report/report.pdf)
- [LaTeX Source](report/report.tex)
- [Training Curves](report/figures/training-curves.pdf)
- [Experimental Evidence](report/evidence/)
- [GPU Validation Report](docs/CTC_GPU_VALIDATION_REPORT.md)

## Project Summary

This project fine-tunes XLS-R-300M with a Connectionist
Temporal Classification (CTC) output head to investigate
Mandarin-English code-switching speech recognition.

We compare acoustic augmentation and limited in-domain
adaptation using the public CS-Dialogue corpus and
consented ESP32 recordings, with Whisper large-v2
as an off-the-shelf zero-shot reference.

The clean baseline achieves the lowest public test MER,
while in-domain adaptation achieves the lowest
fine-tuned ESP32 test MER. However, the adaptation
benefit is small and statistically inconclusive.
Zero-shot Whisper is lower on ESP32 (49.04%; 25.71%
without seven runaway-repetition utterances), but
the held-out references were corrected from Whisper
drafts, so this comparison may favor Whisper.

## Research Questions

1. Does acoustic augmentation improve recognition
   on held-out ESP32 recordings?
2. Does limited in-domain training data provide
   additional improvements?
3. How does adaptation affect source-domain performance?
4. Are recognition errors concentrated near language
   transitions?

## Architecture

```mermaid
flowchart TD
    P[CS-Dialogue Public Training] --> A[Condition A]
    P --> AUG[Room Noise and Reverberation]
    AUG --> AN[Condition A-noise]
    AUG --> B[Condition B]
    O[ESP32 Training Sessions 1-2] --> B

    A --> FT[XLS-R-300M + CTC Fine-tuning]
    AN --> FT
    B --> FT

    FT --> CK[Dev-selected Checkpoint per Condition]
    DEV[Official Public Dev] --> CK

    CK --> DEC[Greedy CTC Decoding]
    DEC --> PUB[Official Public Test]
    DEC --> ESP[ESP32 Test Sessions 3-4]

    PUB --> MER[MER Evaluation]
    ESP --> MER
    MER --> STAT[Bootstrap and Error Analysis]
```

Each condition starts independently from the same
pretrained XLS-R encoder with a fresh CTC head.

The convolutional feature encoder remains frozen,
while the contextual encoder and CTC head are optimized.

## Experimental Conditions

| Condition | Training Data | Status |
|---|---|---|
| A | Clean CS-Dialogue | Completed |
| A-noise | CS-Dialogue + room noise + reverb | Completed |
| B | A-noise + private ESP32 training recordings | Completed |
| Whisper (reference) | None: Whisper large-v2 zero-shot, ESP32 test only | Completed |

Condition B adds 308 of the 348 private training
utterances (40 contain characters outside the
public-training vocabulary and are excluded),
1.19% of its 25,876 training utterances.

All fine-tuned conditions use five epochs, BF16 mixed precision,
AdamW, and development-set checkpoint selection.

## Results

Mixed Error Rate (MER); lower is better.

| Evaluation Set | Whisper (zero-shot) | A | A-noise | B |
|---|---:|---:|---:|---:|
| Public Dev (6,186) | – | **21.1120%** | 22.2117% | 22.4049% |
| Public Test (6,257) | – | **23.2746%** | 24.2819% | 24.6841% |
| ESP32 Test (527) | 49.04% | 56.8532% | 56.8781% | **56.5050%** |
| ESP32 Unflagged (489) | 49.85% | 56.0420% | 55.9056% | **55.6738%** |
| ESP32 excl. 7 Whisper runaway utterances (520)* | 25.71% | 56.77% | 56.74% | **56.40%** |

Bold marks the lowest fine-tuned condition. Whisper was
evaluated on the ESP32 test set only.
\* Secondary sensitivity analysis; the full 527-utterance
set is the primary comparison.

### Key Findings

- Acoustic augmentation alone did not improve overall
  ESP32 MER.
- Adding in-domain recordings reduced ESP32 MER by
  approximately 0.37 percentage points relative to
  A-noise.
- The corresponding block-bootstrap 95% confidence
  interval was [-1.23, +0.47] percentage points.
- No language-subgroup difference between fine-tuned
  conditions was significant (e.g. English −4.03
  points for A-noise and B vs. A, n=32, p=0.48 and 0.49, respectively;
  Mandarin −0.68 points for B vs. A-noise, p=0.41).
- Neither adaptation strategy improved the ESP32
  code-switched subset relative to Condition A.
- Zero-shot Whisper: 49.04% on all 527 ESP32
  utterances (A − Whisper = +7.81 points, 95% CI
  [−20.03, +27.95]). Its errors concentrate in seven
  runaway-repetition utterances (1,838 insertions);
  excluding them, Whisper reaches 25.71% (A − Whisper
  = +31.06 points, [+28.18, +33.81]). Because the
  held-out references were corrected from Whisper
  large-v2 drafts, Whisper is a reference point,
  not a controlled baseline.
- Recognition errors were consistently elevated near
  language-switch boundaries.
- Condition B reduced insertion errors but increased
  deletion errors.

The statistical findings are exploratory because
the held-out dataset contains only two recording
sessions and each condition uses one training seed.

## Codebase Map

| Path | Purpose |
|---|---|
| `configs/` | Experiment and dataset configurations |
| `src/codeswitch_asr/data.py` | Dataset handling and CTC vocabulary |
| `src/codeswitch_asr/augment.py` | Acoustic augmentation |
| `src/codeswitch_asr/segment.py` | Recording alignment and segmentation |
| `src/codeswitch_asr/transcribe.py` | Zero-shot transcription (Whisper) |
| `scripts/run_whisper_zeroshot.py` | Whisper zero-shot evaluation |
| `src/codeswitch_asr/finetune.py` | Training and checkpoint evaluation |
| `src/codeswitch_asr/evaluate.py` | Decoding and evaluation metrics |
| `src/codeswitch_asr/analysis.py` | Statistical and switch-point analysis |
| `scripts/` | Dataset preparation and experiment utilities |
| `scripts/analyze_conditions.py` | Paired bootstrap and error analysis |
| `tests/` | Automated regression tests |
| `docs/` | Research and technical documentation |
| `report/` | Final paper, figures, and aggregate evidence |
| `logs/` | Experiment logs |
| `.devcontainer/arch-latex/` | Arch Linux LaTeX research environment |
| `pyproject.toml`, `uv.lock` | Python dependency management |

## Setup and Reproduction

### Environment

Python 3.12 and [uv](https://docs.astral.sh/uv/)
are required. GPU training requires a compatible
NVIDIA driver and CUDA-enabled PyTorch.

```bash
uv sync --locked
```

Experiments were conducted on a workstation equipped
with two NVIDIA RTX 6000 Ada GPUs, each with 48 GB
of GPU memory.

### Public Dataset Preparation

Obtain CS-Dialogue separately and set `CS_DIALOGUE_ROOT`
to its local dataset directory.

```bash
uv run python scripts/build_cs_dialogue_ctc.py \
    --dataset-root "$CS_DIALOGUE_ROOT"
```

The validated pipeline retains 25,568 public training
utterances and uses a train-only CTC vocabulary
of 2,951 tokens.

The generic `scripts/prepare_data.py` is a placeholder;
automatic dataset downloading is not implemented.

### Condition A

```bash
uv run python -m codeswitch_asr.finetune train \
    --config configs/ft_cs_dialogue_validated.yaml \
    --dataset-root "$CS_DIALOGUE_ROOT" \
    --device cuda --disable-wandb
```

### Condition A-noise

Requires locally prepared room-tone recordings.

```bash
uv run python -m codeswitch_asr.finetune train \
    --config configs/ft_cs_dialogue_noise.yaml \
    --dataset-root "$CS_DIALOGUE_ROOT" \
    --device cuda --disable-wandb
```

### Condition B

Requires the private training manifest and room-tone
recordings. Perform a dry run and inspect the
data-isolation audit before training.

```bash
uv run python -m codeswitch_asr.finetune train \
    --config configs/ft_cs_dialogue_noise_ours.yaml \
    --dataset-root "$CS_DIALOGUE_ROOT" \
    --device cuda --dry-run
```

```bash
uv run python -m codeswitch_asr.finetune train \
    --config configs/ft_cs_dialogue_noise_ours.yaml \
    --dataset-root "$CS_DIALOGUE_ROOT" \
    --device cuda --disable-wandb
```

### Public Test Evaluation

Example for Condition A:

```bash
uv run python -m codeswitch_asr.finetune evaluate \
    --checkpoint checkpoints/ft_cs_dialogue_validated/best \
    --config configs/ft_cs_dialogue_validated.yaml \
    --dataset-root "$CS_DIALOGUE_ROOT" \
    --split public_test \
    --batch-size 4 \
    --device cuda \
    --mixed-precision bf16
```

See [CTC Pipeline Setup](docs/CTC_PIPELINE_SETUP.md)
for additional training and evaluation instructions,
including Windows PowerShell commands.

### Automated Tests

```bash
uv run pytest -q
```

## Experiment Tracking

Experiments are recorded in Weights & Biases.

Project: `codeswitch-asr/codeswitch-asr`

| Condition | Run ID |
|---|---|
| A | `2mwhcmeh` |
| A-noise | `luk6jqpk` |
| B | `yct4kikf` |

[W&B Project](https://wandb.ai/codeswitch-asr/codeswitch-asr)

Aggregate experiment records are also available locally:

- [Summary Metrics](report/evidence/wandb_summary.json)
- [Epoch Metrics](report/evidence/epoch_metrics.csv)

Condition A's timing was reconstructed from checkpoint
timestamps and is incomplete. It should not be treated
as directly equivalent to live timing measurements.

## Rebuilding the Paper

Open the Arch Linux LaTeX DevContainer, or use a local
TeX Live installation with IEEEtran and latexmk.

```bash
cd report
latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex
```

The training-curve export script is available in
`report/scripts/export_wandb_results.py`.

An authorized W&B API key is required to refresh
the exported experiment records, but not to compile
the existing paper.

## Data and Privacy

The public [CS-Dialogue dataset](https://huggingface.co/datasets/BAAI/CS-Dialogue)
is licensed separately under CC BY-NC-SA 4.0.

Private ESP32 recordings are collected with participant
consent. Sessions 1-2 are reserved for training and
sessions 3-4 for held-out evaluation.

Private audio, participant transcripts, consent forms,
raw prediction files, model checkpoints, and API
credentials are not included in the repository.

Full reproduction of the private-data experiments
requires authorized access to the original recordings.

## AI Usage Disclosure

AI-assisted tools were used during development,
debugging, code review, documentation, and preparation
of the research paper.

The project authors remain responsible for validating
the implementation, experimental results, and academic
claims.


## Team

- Shaocheng (Charlie) Wu
- Yuanrong (Mia) Shen

Department of Computer Science  
Occidental College

## License

The project source code remains under MIT except for Shaocheng (Charlie) Wu’s
original contributions to the files listed in [LICENSE](LICENSE). Those
contributions are licensed under [MITNC-1.0](LICENSES/LicenseRef-MITNC-1.0.txt).

The joint paper, datasets, recordings and third-party materials retain their
existing terms.

## References

See the [final research paper](report/report.pdf)
and [BibTeX bibliography](report/references.bib)
for the complete academic references.
