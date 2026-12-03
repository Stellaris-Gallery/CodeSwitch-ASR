# CTC GPU Validation Report

**Validation:** December 2–3, 2026 (Pacific time)  
**Scope:** Phase 4, clean CS-Dialogue fine-tuning (condition A); PR #11, related to #5, #8, #9 and #10.  
**Implementation:** `18505b2`; tested configuration files committed in `853af6b`.

## Executive summary

The independent CTC convergence audit was validated on the actual pretrained XLS-R-300M model and CS-Dialogue audio. Three single-utterance and all four eight-utterance training probes achieved zero MER. The complete training loop subsequently memorized 50 utterances and completed full fine-tuning with 15,980 optimizer updates over five epochs. The best checkpoint, selected using full development MER, achieved **21.1120% Dev MER**, **23.2746% official Public Test MER**, and **22.6935% code-switched Public Test MER**. The final workstation regression run reported **71 passed in 8.11 s**.

## 1. Environment and evidence

- Windows workstation, NVIDIA RTX 6000 Ada (48 GB), GPU 0; driver 597.30. Probe runtime: PyTorch 2.11.0+cu128.
- Base model: `facebook/wav2vec2-xls-r-300m`; fresh 2,951-way CTC head and train-only vocabulary.
- Training manifest: 25,568 retained utterances after excluding 671 transcripts containing the literal `**` marker. Official Dev: 6,186; Public Test: 6,257.
- `CTC_Final_Experiments.zip`: 11 probe JSONL files, four full-run/evaluation logs, full training history, best and final Dev metrics, and both YAML configurations.
- `CTC_Stage3_Experiments.zip`: `validation_progress.json` (all 250 epochs) and `best_metrics.json` (50-sample Dev selection).
- The final regression test count and runtime are from the workstation terminal output supplied separately. Raw archives are retained locally; no model weights or raw speech data are included in this report.

## 2. GPU probes (Stages 0–2)

G0 confirmed that missing weights were confined to the new CTC head, with no mismatched keys, non-silent audio, and feasible CTC alignment for the selected utterance. Single-utterance probes used the same example; eight-utterance probes used the same eight examples from one speaker identifier. All used seed 0 and no warmup; the convolutional feature encoder was frozen, except G4, which froze the entire base model.

| Probe | Body LR | Head LR | Precision | Delimiter policy | Reg. | Steps | First logged zero MER step | Final MER | Final loss/token |
|---|---:|---:|---|---|---|---:|---:|---:|---:|
| G1 | 1e-4 | 1e-4 | FP32 | all | off | 400 | — | 0.333333 | 0.207052 |
| G2 | 3e-4 | 3e-4 | FP32 | all | off | 400 | — | 0.333333 | 0.199406 |
| G3 | 5e-5 | 1e-3 | FP32 | all | off | 400 | 260 | 0.000000 | 0.000799 |
| G4 | frozen | 1e-3 | FP32 | all | off | 600 | — | 0.333333 | 0.199292 |
| G4b | 3e-4 | 3e-4 | FP32 | latin_only | off | 400 | 350 | 0.000000 | 0.005742 |
| G5 | 5e-5 | 1e-3 | BF16 | all | off | 400 | 280 | 0.000000 | 0.000831 |
| G6 | 5e-5 | 1e-3 | BF16 | all | off | 1500 | 300 | 0.000000 | 0.000234 |
| G7 | 5e-5 | 1e-3 | BF16 | latin_only | off | 1500 | 300 | 0.000000 | 0.000295 |
| G8 | 5e-5 | 1e-3 | BF16 | all | on | 1500 | 850 | 0.000000 | 0.000325 |
| G9 | 5e-5 | 1e-3 | BF16 | latin_only | on | 1500 | 700 | 0.000000 | 0.000319 |

Each successful probe maintained zero MER at all subsequent recorded evaluations. First zero is an observed evaluation point, not a precisely measured transition. Loss/token comparisons across delimiter policies require care because the label sequences differ.

### Interpretation

- G1/G2 reached the same 0.3333 plateau after 400 steps. G1 initially produced delimiter-only paths, not blank-only paths (all 104 frames were delimiter top-1 at logged steps 10–120). Increasing uniform LR accelerated the first correct hit (130 to 80 steps), but did not remove the plateau within budget.
- G3/G5 demonstrate successful differential learning rates. Head and body learning rates were changed together, so their individual causal effects are not isolated. G4 did not converge within its frozen-base budget.
- G3/G5 show BF16 does not prevent convergence under these conditions (first zero at steps 260 and 280 respectively).
- G2/G4b support a delimiter-policy effect for the single utterance. In the eight-utterance regularization-off pair, both policies reached zero at step 300. With regularization enabled, all delimiters reached zero at 850 and Latin-only at 700.
- Regularization delayed memorization by 2.83x (all) and 2.33x (Latin-only) in the fixed-seed comparison. This is not evidence that regularization harms generalization.
- Final blank top-1 ratios for G6–G9 were 82.81%, 91.23%, 77.49%, and 87.23%, respectively, despite zero MER. High blank ratios alone do not establish collapse.
- Insufficient optimizer budget and unsuitable LR configurations are supported contributors, not a uniquely established root cause. LR decay and sum versus mean CTC reduction were not independently isolated on real GPU data. The numerical frame-independent loss floor is an auxiliary diagnostic, not a rigorous bound.
- The probes measure memorization, not generalization; they use one seed and limited speaker diversity.

## 3. Stage 3: complete 50-utterance training loop

Configuration: `configs/ft_cs_dialogue_overfit_long.yaml`; 250 epochs, 1,750 optimizer updates (7 per epoch), batch 8, BF16, body/head LR 5e-5/1e-3, constant scheduler with 50 warmup steps, mean CTC, all delimiters, diagnostic regularization disabled. Full Dev was deliberately skipped; selection used a fixed Dev subset of 50 utterances.

The original 250-epoch history establishes the first observed zero train-subset MER at **epoch 138 (966 updates)**. There were intermittent nonzero readings through epoch 167. From **epoch 168 (1,176 updates)** through epoch 250, every recorded train-subset MER was zero (83 consecutive epochs). In total 89 of 250 epochs recorded zero MER. The best Dev-subset checkpoint was epoch 225, with MER 0.927102804; the final epoch achieved train-subset loss 0.001399648 and train-subset MER zero, but Dev-subset MER 0.930841121. This is a successful overfit check, not evidence of held-out recognition quality.

| Epoch | Train-subset MER | Train-subset loss | Dev-subset MER |
|---:|---:|---:|---:|
| 1 | 3.412000 | 107.917838 | 2.897196 |
| 20 | 1.000000 | 3.645878 | 1.000000 |
| 50 | 1.000000 | 2.659983 | 1.000000 |
| 75 | 0.967000 | 1.890015 | 0.999065 |
| 100 | 0.860000 | 0.970162 | 0.970093 |
| 125 | 0.052000 | 0.107033 | 0.957944 |
| 138 | 0.000000 | 0.016675 | 0.937383 |
| 150 | 0.000000 | 0.011192 | 0.938318 |
| 167 | 0.001000 | 0.010154 | 0.936449 |
| 168 | 0.000000 | 0.006892 | 0.939252 |
| 175 | 0.000000 | 0.004338 | 0.931776 |
| 200 | 0.000000 | 0.002590 | 0.931776 |
| 225 | 0.000000 | 0.001840 | 0.927103 |
| 250 | 0.000000 | 0.001400 | 0.930841 |

## 4. Stage 4: full clean fine-tuning

Configuration: `configs/ft_cs_dialogue_validated.yaml`; fresh pretrained model, AdamW, body/head LR 5e-5/1e-3, microbatch 4 and accumulation 2 (effective batch 8), BF16, mean CTC, all delimiters, frozen convolutional feature encoder, regularization not disabled, 10% warmup and linear decay, clipping 1.0, seed 0, five epochs, W&B disabled. Selection uses full Dev MER (loss breaks ties).

The initial batch-8 full-training attempt exited without a completed epoch or recorded Python traceback; GPU memory had reached 46,457 MiB. OOM is suspected but unconfirmed. The batch-4 retry completed all 15,980 updates; observed GPU memory was 25,237 MiB (a snapshot, not a measured peak).

| Epoch | Train loss | Dev loss | Full Dev MER |
|---:|---:|---:|---:|
| 1 | 13.479720 | 1.429506 | 49.8408% |
| 2 | 1.239225 | 0.859997 | 30.6252% |
| 3 | 0.891798 | 0.648205 | 24.7085% |
| 4 | 0.736813 | 0.639690 | 22.0484% |
| 5 | 0.639509 | 0.636629 | 21.1120% |

Best checkpoint: epoch 5. Final best-checkpoint Dev re-evaluation reproduced its MER. Relative MER reduction from epoch 1 to epoch 5 on the same Dev set: 57.64%.

## 5. Independent official Public Test evaluation

Public Test was evaluated separately using the frozen Dev-selected best checkpoint, batch 4 and BF16. No test-driven tuning or model selection was performed in this validation workflow.

| Group | Dev utterances | Dev MER | Test utterances | Test MER |
|---|---:|---:|---:|---:|
| ALL | 6,186 | 21.1120% | 6,257 | 23.2746% |
| CN | 3,336 | 18.8388% | 3,390 | 21.2247% |
| EN | 1,710 | 28.9612% | 1,833 | 31.2222% |
| MIX | 1,140 | 21.3298% | 1,034 | 22.6935% |

| Split | Substitutions | Deletions | Insertions | Reference tokens | Loss |
|---|---:|---:|---:|---:|---:|
| Dev | 31,320 | 3,942 | 3,000 | 181,233 | 0.636628826 |
| Public Test | 33,350 | 4,461 | 3,156 | 176,016 | 0.665804381 |

MER = (substitutions + deletions + insertions) / reference tokens. Overall Dev–Test gap: 2.1625 percentage points; MIX gap: 1.3638 points. Substitution accounts for 81.4% of test edit errors. Both final evaluations reported zero CTC-infeasible examples and zero unknown-token counts under the evaluator's definitions; this does not independently establish absence of reference vocabulary OOVs.

## 6. Reproduction

Run from the repository root with the prepared CS-Dialogue dataset, `CS_DIALOGUE_ROOT` set, and GPU selected. Use fresh output directories to avoid overwriting existing evidence.

```powershell
uv run --no-sync pytest -v
uv run --no-sync python -m codeswitch_asr.finetune train --config configs/ft_cs_dialogue_overfit_long.yaml --dataset-root "$env:CS_DIALOGUE_ROOT" --max-train-samples 50 --output-dir checkpoints/ctc-debug/overfit-long-50 --device cuda --disable-wandb
uv run --no-sync python -u -m codeswitch_asr.finetune train --config configs/ft_cs_dialogue_validated.yaml --dataset-root "$env:CS_DIALOGUE_ROOT" --device cuda --disable-wandb
uv run --no-sync python -u -m codeswitch_asr.finetune evaluate --checkpoint checkpoints/ft_cs_dialogue_validated/best --config configs/ft_cs_dialogue_validated.yaml --dataset-root "$env:CS_DIALOGUE_ROOT" --split public_test --batch-size 4 --device cuda --mixed-precision bf16
```

See `docs/CLAUDE_DEBUG_REPORT.md` for probe CLI details. G4b repeats G2 with `--delimiter-policy latin_only`; G5 repeats G3 with BF16. G6–G9 use `--num-train 8 --batch-size 8 --steps 1500 --log-every 50 --lr 5e-5 --head-lr 1e-3 --precision bf16`, with `--delimiter-policy latin_only` and/or `--keep-regularization` as specified in the table. The original single-utterance ID was `ZH-CN_U0001_S0_103`.

## 7. Review and scope

Clean condition A GPU validation is complete. The results establish practical convergence recovery, not a unique root cause or globally optimal configuration. Keep the tested checkpoint fixed. Whisper zero-shot comparison, noise/private-data conditions and final course report remain separate tasks. Review code changes, reproducibility, evaluation semantics and integration into PR #8. The final 71-test result was reported before this documentation-only addition; no source code is changed by this report.
