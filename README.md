# CodeSwitch-ASR

**CTC fine-tuning of a pretrained speech encoder for Mandarin-English code-switched
conversation.** COMP 395 (Deep Learning) final project, Occidental College, Fall 2026.

> Status: Condition A (clean CS-Dialogue training) is implemented and GPU-validated.
> Condition A-noise (room tone + simulated reverb on training audio) is implemented and trained (W&B run `luk6jqpk`).
> Condition B (A-noise + our ESP32 training conversations) is implemented but not yet trained; it needs a
> workstation dry run on the real private data before GPU training.

## Project summary

This project fine-tunes a pretrained XLS-R speech encoder with a CTC output layer on
the public CS-Dialogue Mandarin-English code-switching corpus. Condition A has completed
GPU validation using the official train, development, and public test splits. Noise
augmentation, training on private recordings, and switch-point error analysis remain
planned work; they are not results of the validated Condition A experiment.

## Research questions

1. How much does CTC fine-tuning reduce mixed error rate (MER), compared with an
   off-the-shelf zero-shot model?
2. Does noise augmentation (real room tone + simulated reverb) help on ESP32 audio?
3. Does a small amount of in-domain data (our recordings) help further?
4. Are errors concentrated where speakers switch between Mandarin and English?

## Codebase map

| Path | Purpose |
|---|---|
| `pyproject.toml`, `uv.lock` | Reproducible environment (uv) |
| `configs/` | One YAML file per experiment |
| `scripts/build_cs_dialogue_ctc.py` | Build the train-only CTC vocabulary and training manifest from a local CS-Dialogue copy |
| `scripts/prepare_data.py` | Placeholder; automated downloading/preparation is not implemented |
| `src/codeswitch_asr/data.py` | Common dataset format, text normalization, CTC vocabulary, conversation-level splits |
| `src/codeswitch_asr/augment.py` | A-noise training augmentation: ESP32 room tone at a random SNR + pyroomacoustics reverb (`augment:` in `configs/data.yaml`) |
| `src/codeswitch_asr/segment.py` | Align ESP32 and phone recordings; cut into utterances |
| `src/codeswitch_asr/transcribe.py` | Zero-shot reference model; draft transcripts for manual correction |
| `src/codeswitch_asr/finetune.py` | CTC fine-tuning (pretrained encoder + linear CTC head) with W&B logging |
| `src/codeswitch_asr/evaluate.py` | Greedy CTC decoding and MER |
| `src/codeswitch_asr/analysis.py` | Switch-point analysis helpers; not part of validated Condition A results |
| `tests/` | Sanity tests |
| `docs/` | Project outline, recording protocol, architecture diagrams |
| `report/` | LaTeX report source (`.tex`) and compiled PDF |
| `logs/` | Exported training logs |
| `transcripts/` | AI conversation transcripts (course AI policy) |

## Architecture

```mermaid
flowchart LR
    A[CS-Dialogue public train] --> T[Condition A CTC fine-tuning]
    T --> C[Dev-selected checkpoint]
    V[CS-Dialogue public dev] -->|checkpoint selection| C
    C --> M[Pretrained XLS-R encoder + CTC head]
    M --> D[Greedy CTC decoding]
    P[CS-Dialogue public test] --> E[MER evaluation]
    D --> E
```

## Setup & run

Requires [uv](https://docs.astral.sh/uv/). On Windows/Linux, uv installs the CUDA build of
PyTorch (an NVIDIA driver is required); on macOS it installs the default build (MPS).
Prepare the CS-Dialogue files locally and set `CS_DIALOGUE_ROOT` to their root directory.
The validated training pipeline expects its processed manifest and train-only vocabulary
under that directory; `scripts/prepare_data.py` is currently a placeholder.

```bash
uv sync
uv run python scripts/build_cs_dialogue_ctc.py --dataset-root "$CS_DIALOGUE_ROOT"
uv run python -m codeswitch_asr.finetune train --config configs/ft_cs_dialogue_validated.yaml --dataset-root "$CS_DIALOGUE_ROOT" --device cuda --disable-wandb
```

The validated config writes to `checkpoints/ft_cs_dialogue_validated`.

A-noise uses the same settings plus training-audio augmentation. Copy `recordings/room_tone/`
(from `scripts/prepare_ours.py`) to the repo first, listen to a preview, then train:

```bash
uv run python scripts/preview_augmentation.py --manifest data/cs_dialogue_pilot/manifest.csv -n 3
uv run python -m codeswitch_asr.finetune train --config configs/ft_cs_dialogue_noise.yaml --dataset-root "$CS_DIALOGUE_ROOT" --device cuda
```

B adds the eligible utterances of our consented ESP32 **training** sessions
(`recordings/ours/train_manifest.csv`, sessions 1-2) to the A-noise data. Room tone and reverb
are applied to the public audio only; private audio is never augmented, never oversampled, and
the test sessions (3-4) are read only to prove there is no overlap. Run the dry run first and
read its `private_train` audit and `train_augmentation_preflight` before training (the dry run
writes no files; it fails on the same room-tone or held-out-data problems training would):

```bash
uv run python -m codeswitch_asr.finetune train --config configs/ft_cs_dialogue_noise_ours.yaml --dataset-root "$CS_DIALOGUE_ROOT" --device cuda --dry-run
uv run python -m codeswitch_asr.finetune train --config configs/ft_cs_dialogue_noise_ours.yaml --dataset-root "$CS_DIALOGUE_ROOT" --device cuda
```

Windows PowerShell commands, the eligibility policy and the evaluation steps are in
[`docs/CTC_PIPELINE_SETUP.md`](docs/CTC_PIPELINE_SETUP.md#condition-b-private-training-data).

Evaluate the official Public Test split only after selecting a checkpoint on development
data. This is the verified interface; it does not perform training or select a checkpoint:

```bash
uv run python -m codeswitch_asr.finetune evaluate --checkpoint checkpoints/ft_cs_dialogue_validated/best --config configs/ft_cs_dialogue_validated.yaml --dataset-root "$CS_DIALOGUE_ROOT" --split public_test --batch-size 4 --device cuda --mixed-precision bf16
```

## Experiments

Condition A is implemented and validated; A-noise is trained; B is implemented, not yet trained.
Every fine-tuned condition starts from the same pretrained encoder with a fresh CTC head.

| Experiment | Training data | Config | Implementation / validation |
|---|---|---|---|
| Zero-shot reference | none (off-the-shelf ASR model) | `configs/eval_zeroshot.yaml` | Separate Whisper pipeline implemented; comparison not reported here |
| A | CS-Dialogue public train (clean) | `configs/ft_cs_dialogue_validated.yaml` | Implemented and GPU-validated |
| A-noise | CS-Dialogue public train with noise augmentation | `configs/ft_cs_dialogue_noise.yaml` | Implemented; not yet trained. Needs `recordings/room_tone/` |
| B | A-noise plus private training conversations | `configs/ft_cs_dialogue_noise_ours.yaml` | Implemented; not yet trained. Needs `recordings/ours/` + `recordings/room_tone/`; workstation dry run first |

Condition A uses the official public development split for checkpoint selection and the
official public test split for final evaluation. Private held-out recordings are planned,
not part of this experiment.
Metric: MER (character-level for Mandarin, word-level for English).

## Data & privacy

- The public corpus is [CS-Dialogue](https://huggingface.co/datasets/BAAI/CS-Dialogue),
  licensed CC BY-NC-SA 4.0; it is not stored here. The license is non-commercial and
  share-alike. See the dataset card for terms.
- Our recordings are of real people and are **not** in this repository. They were made
  with participants' consent (see `docs/recording_protocol.md`). Condition B trains on the
  training sessions only; the code logs counts and utterance ids, never audio or transcripts.

## Results summary

Condition A used the fresh XLS-R-300M checkpoint and validated settings in
`configs/ft_cs_dialogue_validated.yaml`. The best checkpoint was selected using the full
development split. Results from the GPU validation report:

| Evaluation | MER |
|---|---:|
| Full Dev (6,186 utterances) | 21.1120% |
| Official Public Test (6,257 utterances) | 23.2746% |
| Code-switching Public Test (MIX, 1,034 utterances) | 22.6935% |

These are Condition A results only. A-noise is trained (results in W&B); B is implemented but not yet trained.
See [`docs/CTC_GPU_VALIDATION_REPORT.md`](docs/CTC_GPU_VALIDATION_REPORT.md) for
configuration, methodology, subgroup results, and limitations.

## Training logs

No W&B run is required for reproduction; W&B logging is disabled in the validated
configuration. Condition A was uploaded afterwards from its saved logs as run `A_clean`
(`codeswitch-asr/codeswitch-asr`, ID `2mwhcmeh`, group `condition-comparison`); keep that run
and update it in place rather than re-uploading. Its per-epoch timing is reconstructed from
checkpoint timestamps, is only approximately comparable to live timing, and is incomplete
(epoch 1 unavailable; 115.14 min covers epochs 2–5 only). A-noise (run `luk6jqpk`) and B log live to the same group. See [`docs/CTC_PIPELINE_SETUP.md`](docs/CTC_PIPELINE_SETUP.md#wb-tracking-and-timing)
for metric definitions, timing boundaries and the update command.

## AI usage log

AI usage log content is pending. Transcripts, if any, are in `transcripts/`.

## Team

- Mia (Yuanrong) Shen
- Charlie Wu

## License

MIT for the code -- see `LICENSE`. Datasets keep their own licenses.

## References

- Zhou et al., "CS-Dialogue: A 104-Hour Dataset of Spontaneous Mandarin-English
  Code-Switching Dialogues for Speech Recognition," arXiv:2502.18913, 2025.
- Graves et al., "Connectionist Temporal Classification: Labelling Unsegmented Sequence
  Data with Recurrent Neural Networks," ICML 2006.
- Baevski et al., "wav2vec 2.0: A Framework for Self-Supervised Learning of Speech
  Representations," NeurIPS 2020.
