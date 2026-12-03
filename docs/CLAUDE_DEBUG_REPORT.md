# Independent CTC Convergence Audit (Claude)

Branch: `claude/ctc-debug-audit`, derived from `testing/ctc-debug` via PR #10's
head (`6fd5361`, which adds `docs/CTC_DEBUG_HANDOFF.md` on top of `017c219`).
Date: 2026-12-02. Scope: Issue #9, PR #10, PR #8 discussion, all of
`src/codeswitch_asr/{data,finetune,evaluate,normalize}.py`, the configs, and
`scripts/build_cs_dialogue_ctc.py`. The public test split was not read, run or
used for anything.

## 0. Summary

* **No defect was found that stops the model from learning.** The data → label
  → `Wav2Vec2ForCTC` → CTC loss → AdamW → greedy decode → MER path was run
  end to end on CPU (synthetic data, tiny wav2vec2), through both the real
  `finetune.train()` and a new probe tool. It reaches MER 0 on one and on eight
  utterances, and it reproduces the blank-only, empty-output phase on the way.
* **The GPU evidence so far is too thin to call this a convergence failure.**
  Every real experiment in the PR #8 thread ran between 10 and 160 optimizer
  steps. Most of those runs decayed the learning rate to zero, and the 50- and
  8-sample runs kept SpecAugment and dropout on. The checked-in single-utterance
  profile runs **exactly 40 steps**, whatever `--max-steps` says. The reported
  blank probability was still *rising* (0.0004 → 0.106), so training stopped
  during the normal early "blank phase" of CTC, not at a stable collapse.
* **Five confirmed implementation/documentation defects were fixed** (§3), each
  with a regression test. One of them inflated the reported dev loss
  under `sum` reduction by the batch size (×8).
* **The most likely cause (H1):** too few steps at too low an effective learning
  rate, made worse by LR decay and regularization during overfit checks (§4).
  This has **not yet been confirmed on XLS-R**. §6 gives a short GPU plan whose
  outcomes separate H1 from the alternatives, including "the encoder weights or
  the audio carry no usable information".

Confirmed = verified here by code reading plus a test or an executed experiment.
Reported = stated in Issue #9 / PR #8 comments, with no logs available to me.
Hypothesis = consistent with the evidence, not yet tested on XLS-R + real data.

## 1. Pipeline audit (raw audio → MER)

| Stage | Implementation | Verdict |
|---|---|---|
| Train manifest | `load_train_manifest`: re-derives `ctc_text` from `text` and rejects mismatches, `**`, non-train rows, wrong counts | OK |
| Dev/test | `load_official_eval_split`: Kaldi `text`/`wav.scp`, rows sorted by ID, 16 kHz mono 16-bit checked | OK. Note M7 on the sorted order |
| Vocabulary | `build_cs_dialogue_ctc.make_vocab`: `|`=0, sorted characters, `[UNK]`, `<blank>` last (2950); bos/eos disabled; `pad_token_id == blank` asserted | OK |
| Targets | `ctc_text = "|".join(tokenize(text))`: `|` between **every** MER token, including between two Chinese characters (`那|你|呢`); English spelled out letter by letter | Works; design concern M6 |
| Audio | `soundfile` float32 → `Wav2Vec2FeatureExtractor` (per-utterance zero-mean/unit-variance) | OK |
| Collator | audio zero-padded with `attention_mask`; labels padded with −100 | OK |
| Model | `Wav2Vec2ForCTC.from_pretrained(xls-r-300m, vocab_size=2951, pad_token_id=2950, ignore_mismatched_sizes=True)`; fresh `lm_head`; feature encoder frozen | OK by code. Whether all encoder weights actually load on the workstation is unverified (H4) |
| CTC loss | transformers 5.22.2 `ForCTCLoss`: fp32 `log_softmax`, `blank=pad_token_id`, labels masked on −100 and blank, cuDNN off, `zero_infinity=True` | OK. Infeasible samples are silently zeroed (now counted) |
| Optimizer | one AdamW group, lr 1e-4, wd 0.01, clip 1.0; linear/cosine/constant schedules | Works; a single LR for a fresh head and a pretrained body is a weak choice (M5) |
| Precision | CUDA autocast bf16; GradScaler only for fp16 | OK |
| Decoding | argmax → collapse repeats → drop blank → `|`→space, cut at true output length | OK; an all-`|` output also decodes to "" (D5) |
| MER | `normalize` both sides → jiwer corpus-level (S+D+I)/N | OK |
| Selection | dev **subset** MER, tie → subset loss; full dev only once, after training | Works; it was documented wrongly (D1), and the subset is biased (M7) |

`facebook/wav2vec2-xls-r-300m` could not be downloaded here (Hugging Face is
blocked by the sandbox proxy), and the dataset is not available. So every
XLS-R-specific statement below is either reasoning or a GPU experiment for
Charlie to run.

## 2. Reported observations (PR #8 thread, not reproduced)

| Run (commit) | Steps | Setting | Reported outcome |
|---|---|---|---|
| Smoke, `459fbaf` | 10 | full config, sum | dev MER 1.0, dev loss 29474 → 29081 |
| 50-sample, `b36832b` | 140 | sum, linear decay, reg. on | train MER 1.0, 100% blank on 2 samples |
| 8-sample, `b371dae` | 160 | mean, 40 epochs, linear decay, reg. on | train MER 1.0; mean P(blank) 0.0004 → 0.106; greedy all-blank from epoch 10 |
| Single-utterance, `017c219` | 40 (by construction) | constant + 10 warmup | "no reliable convergence" (no numbers) |

Context: initial P(blank) ≈ 1/2951 = 0.00034. A frame-independent CTC optimum
for these target lengths sits at P(blank) ≈ 0.87–0.94 (experiment E3). The
reported 0.106 is therefore still on the way *into* the blank phase. Under
`sum`, the reported dev loss is 8× the per-utterance value (D3), so ≈ 3,680
nats per utterance.

## 3. Confirmed defects (all fixed on this branch)

**D1 — Documentation: checkpoint selection scope.** This confirms the
discrepancy you flagged. `CTC_DEBUG_HANDOFF.md` said the overfit profile "still
evaluates full dev for checkpoint selection". `CTC_PIPELINE_SETUP.md` said the
same ("Full official dev is still evaluated for intermediate model selection").
In fact `dev_result = dev_subset_result` whenever a subset is configured
(baseline lines 819–827). `best_metrics.json` records `selection_scope`
(931–935), and full dev runs once, on `best`, after training, unless
`skip_full_dev_evaluation` is set (945–962). *Fix:* both documents corrected.
This is a documentation error, not a cause of the convergence problem.

**D2 — The documented commands run far fewer steps than they suggest.** Steps =
`ceil(samples / batch_size) × epochs`, and `--max-steps` can only lower that.
- `ft_cs_dialogue_single_utterance.yaml` and `..._tiny_overfit.yaml` (both use
  ONE utterance; the latter's "8-sample" header was wrong): **40 steps**. In
  the single-utterance profile the first 10 are warmup.
- `ft_cs_dialogue_overfit.yaml` with `--max-train-samples 8`: **20 steps**; with
  50: **140 steps**. This matches the reported 50-sample run.

*Fix:* config headers and both documents corrected. Test
`test_single_utterance_profile_steps_equal_epochs_not_max_steps` checks that
`max_steps=200` still yields 3 steps for a 3-epoch run.

**D3 — `evaluate()` loss was scaled by batch size under `sum` reduction.** It
computed `output.loss × batch_size`. Under `sum`, `output.loss` is already the
batch total, so the result was per-utterance × B. *Measured (old code, same
model, `sum`):* B=1 → 524.56, B=3 → 1573.69, B=6 → 3147.38. The new code gives
524.56 per utterance in every case. *Fix:* `per_utterance_ctc_losses()` computes
fp32 per-utterance NLL independently of the training reduction. `loss` is now
the per-token mean (HF `mean` semantics, identical to the old values for `mean`
runs), and `loss_per_utterance` plus `ctc_infeasible_count` are added. Test
`test_eval_loss_does_not_depend_on_training_reduction_or_batch_size`.

**D4 — `validation_progress.json` mislabeled subset metrics as full-dev ones.**
`dev_full_loss` and `dev_full_mer` held dev-*subset* values whenever a subset
was configured. *Fix:* rows now carry `dev_selection_scope`,
`dev_selection_loss` and `dev_selection_mer`. `dev_full_*` keys appear only when
the scope really is full dev, and stdout prints `selection_scope=`. Test
`test_train_labels_dev_subset_metrics_as_subset`.

**D5 — Diagnostic blind spots.**
(a) `nonblank_prediction_counts` includes `|`, so "0 non-blank frames" and
"decode is empty" are different statements. In synthetic run E1a, every frame
was `|`, the blank ratio was 0, and the decode was still `""`.
(b) With `ctc_zero_infinity=True`, a target that needs more frames than the
audio provides contributes loss 0 and gradient 0, with no visible sign.
*Fix:* `ctc_diagnostics` now reports `delimiter_prediction_counts`,
`ctc_min_frames_needed` and `ctc_infeasible_count`. `fixed_utterance_diagnostics`
adds `delimiter_top1_frames` and `ctc_loss_per_token`. Test
`test_ctc_diagnostics_flag_infeasible_targets_and_delimiters`.

Other checks that found nothing wrong: blank/pad identity; no blank inside
targets; −100 masking; output-length truncation in decoding; reduction
plumbing into `from_pretrained` and the saved config; GradScaler disabled for
bf16; finite gradients.

## 4. Root-cause hypotheses, ranked

**H1 — Not enough optimization: too few steps × too low an effective LR.
Likelihood: high.**
Evidence:
1. Every real run used 10–160 steps. Linear decay roughly halves the
   LR-weighted budget, and in the single-utterance profile 10 of the 40 steps
   are warmup.
2. The reported P(blank) trajectory is monotone and still far below the
   blank-phase level (E3).
3. Synthetic runs on the real code path show the phase order
   random → blank (or `|`) dominance → characters. When characters appear
   depends strongly on LR (E1): at lr 1e-3, MER 0 by step 200; at 1e-4, still
   MER 1.0 at step 600 and not yet in the blank phase.
4. The full-data config (≈3,196 steps per epoch × 5 epochs) has never actually
   been run, so there is no evidence it fails.

Caveat: tiny-model step counts do not transfer to XLS-R. A random 1024-wide
2-layer encoder memorized the utterance in 20 steps at 1e-4 (E1g), and a
64-wide one did not manage it in 600 steps. Only the GPU probe can say how many
steps XLS-R needs.

**H2 — Regularization plus LR decay during the 8- and 50-sample checks hold the
model at the blank fixed point. Likelihood: medium–high, as a contributor.**
Through the real `train()` on 8 synthetic utterances at lr 1e-3, 300 steps
(E2):
- checked-in settings (SpecAugment/dropout on, linear decay): stuck at train
  MER 1.0, loss/token 2.26 (≈ uninformative floor), 100% blank;
- regularization off: escapes around epoch 139;
- constant LR: escapes around epoch 185;
- both changes: escapes around epoch 108, MER 0.11.

**H3 — Fresh 2951-way head gets the same LR as the pretrained body. Likelihood:
medium.** Adam moves each weight by about lr per step. A head starting from
uniform logits has to move its logits by about ln 2951 ≈ 8 nats just to
express the blank prior. Standard recipes either use a larger LR (3e-4 with
warmup in the HF XLS-R fine-tuning setups) or train the head alone first
(fairseq's `freeze_finetune_updates`). On the synthetic model, head 1e-3 / body
1e-4 got its first correct character at step 125 versus 275 for a uniform 3e-4
(E1d vs E1c). The optional `optimizer.head_lr` has been added.

**H4 — The encoder is not fully loaded from the checkpoint. Likelihood: low,
but unverified and cheap to check.** If any `wav2vec2.*` weights come up as
MISSING (for example the weight-normed positional convolution, whose parameter
names changed between torch/transformers versions), part of the encoder is
random. The probe now records `load_report.missing_outside_lm_head` and prints a
warning. transformers 5 also prints a LOAD REPORT table in Charlie's existing
logs, so this can be checked there right away.

**H5 — The audio or features reach the head with almost no frame-to-frame
information. Likelihood: low.** If every frame looks the same, the CTC optimum
*is* all-blank: a shared distribution with P(blank) 0.87–0.94 and an empty
decode (E3). That looks identical to H1 at a glance. The probe separates the two
in three ways: it computes each utterance's *uninformative floor* (the best
loss/token reachable with frame-independent outputs) and flags when the model
gets below it; it reports `frame_variance_ratio` of the encoder output; and the
linear probe (`--freeze base`) tests whether frozen XLS-R features alone can fit
the target. Note that memorizing *one* utterance needs only distinguishable
frames, not a correct transcript↔audio pairing, so a single-utterance failure
cannot come from transcript mismatch.

**H6 — bf16 numerics. Likelihood: low.** The CTC log-softmax runs in fp32 and
the weights stay fp32. A CPU bf16-autocast run converged like fp32 (E1f:
MER 0 at step 175 vs 200). CUDA bf16 still needs one A/B (G5).

**H7 — `sum` vs `mean` reduction. Effectively ruled out as a cause.** AdamW is
almost invariant to a constant loss scale. A `train()` A/B gave the same curves
(E2: escape at epoch 105 vs 108, final train MER 0.111 vs 0.111).

**H8 — `|` between Chinese characters (M6). Likelihood: low as a cause; it
does affect difficulty.** In a purely Chinese utterance of n characters,
n − 1 of the 2n − 1 labels are `|`, a label with no acoustic correlate between
syllables. `normalize.tokenize` splits CJK characters and CJK/Latin boundaries
by itself, so `|` is only needed between two Latin words. Opt-in
`ctc_delimiter_policy: latin_only` / `--delimiter-policy latin_only` produces
exactly the same MER tokens (tested). On the 8-utterance synthetic probe both
policies reached MER 0 (250 vs 350 steps). The vocabulary, normalization and
default labels are unchanged.

## 5. Experiments run here (CPU, synthetic; all reproducible)

The setup is synthetic on purpose:
- fixture from `python -m codeswitch_asr.ctc_debug make-synthetic`: a
  CS-Dialogue-shaped root with a real-size 2,951-entry vocabulary, the official
  file layout, and each character encoded as a distinct two-tone burst;
- the target utterance is `ZH-CN_U0001_S0_103` = `那你呢`, as in the GPU
  diagnostic;
- the model is a tiny random wav2vec2 with XLS-R's layout (stable layer norm,
  layer-norm conv extractor, 320× downsampling), hidden size 64 unless noted;
- torch 2.11 (CPU), transformers 5.22.2, seed 0.

**These runs validate the code path and the qualitative dynamics only. They
are not evidence about XLS-R step counts.**

**E1 — probe, single utterance** (`ctc_debug probe --synthetic --utterance-ids
ZH-CN_U0001_S0_103`, fp32, no regularization, constant LR; uninformative floor
= 1.67 loss/token):

| ID | Setting | Steps | Blank-majority | First hit | MER 0 | Final MER | Peak P(blank) |
|---|---|---|---|---|---|---|---|
| E1a | lr 1e-4 | 600 | never (all frames `|` → empty) | — | — | 1.00 | 0.007 |
| E1b | lr 1e-3 | 250 | 50 | 150 | **200** | 0.00 | 0.88 @100 |
| E1c | lr 3e-4 | 600 | — | 275 | — | 0.33 | 0.013 |
| E1d | head 1e-3 / body 1e-4 | 600 | — | 125 | — | 0.33 | 0.059 |
| E1e | linear probe (`--freeze base`), lr 1e-3 | 600 | — | 25 | **225** | 0.00 | 0.081 |
| E1f | lr 1e-3, bf16 autocast | 300 | 25 | 125 | **175** | 0.00 | 0.89 |
| E1g | lr 1e-4, hidden 1024 | 40 | — | 10 | **20** | 0.00 | — |

In E1b, the encoder output's `frame_variance_ratio` fell from 0.41 to 0.003
during the blank phase, then recovered to about 0.14 once characters appeared.
Loss/token fell below the 1.67 floor at step 100, before the first non-empty
decode. That combination (floor crossed, blank still top-1) is the signature of
"about to escape", as opposed to "stuck". The E1c/E1d runs that ended at
MER 0.33 decode `那 呢`, which is a greedy-decoding local optimum of this tiny
model.

**E2 — real `finetune.train()`, 8 utterances, `ft_cs_dialogue_overfit.yaml`,
lr 1e-3, 300 epochs = 300 steps** (`scripts/train_on_synthetic_fixture.py`):

| Variant | First epoch with train MER < 1 | Final train MER | Final loss/token |
|---|---|---|---|
| as checked in, lr 1e-4 | never | 1.000 | 41.5 |
| as checked in (reg. on, linear decay) | never | 1.000 | 2.26 (≈ floor, 100% blank) |
| reg. off, linear | 139 | 0.361 | 0.44 |
| reg. on, constant | 185 | 0.278 | 0.70 |
| reg. off, constant, `mean` | 108 | 0.111 | 0.081 |
| reg. off, constant, `sum` | 105 | 0.111 | 0.078 |

Earlier, the unmodified single-utterance profile through `train()` with the
1024-wide model reached MER 0 at epoch 20 of 40 (`train_single_d1024`).

**E3 — the uninformative fixed point** (`uninformative_floor`, V = 2951): with
one output distribution shared by all frames, the CTC optimum is
P(blank) = 0.897 for T=50 / L=5, 0.939 for T=50 / L=3, and 0.866 for
T=300 / L=40. Blank is top-1 in every case and greedy decoding is empty.

**E4 — old vs new evaluation loss**: see D3.

**E5 — tests**: `pytest` reports 71 passed: 51 existing (one fake updated for
the new keyword and a 4-column vocabulary) plus 20 new in
`tests/test_ctc_debug.py`. The new tests include an end-to-end CPU check that
the pipeline overfits one utterance to MER 0.

## 6. GPU validation plan for the workstation (PowerShell)

Setup (fresh output folder; never resume old checkpoints). The branch is
delivered as a patch on top of PR #10's head (see the end of §8):

```powershell
git fetch origin
git switch -c claude/ctc-debug-audit origin/copilot/testingctc-debug
git am claude-ctc-debug-audit.patch
uv sync --group dev
uv run pytest
$env:CS_DIALOGUE_ROOT = "<local path to CS-Dialogue>"
$U = "ZH-CN_U0001_S0_103"
New-Item -ItemType Directory -Force runs\probe | Out-Null
$P = @("run", "python", "-m", "codeswitch_asr.ctc_debug", "probe",
       "--dataset-root", $env:CS_DIALOGUE_ROOT, "--device", "cuda")
```

**Stage 1: single utterance (each run takes minutes; not timed here).** The
JSONL file is the record; stdout is a readable copy.

```powershell
uv @P --utterance-ids $U --steps 0 --output runs\probe\g0_checks.jsonl                    # load report, audio, floor
uv @P --utterance-ids $U --steps 400 --log-every 10 --lr 1e-4 --output runs\probe\g1_lr1e-4.jsonl
uv @P --utterance-ids $U --steps 400 --log-every 10 --lr 3e-4 --output runs\probe\g2_lr3e-4.jsonl
uv @P --utterance-ids $U --steps 400 --log-every 10 --lr 5e-5 --head-lr 1e-3 --output runs\probe\g3_head.jsonl
uv @P --utterance-ids $U --steps 600 --log-every 20 --freeze base --lr 1e-3 --output runs\probe\g4_linear.jsonl
# G5: repeat the best of G1-G3 with --precision bf16
uv @P --utterance-ids $U --steps 400 --log-every 10 --lr 3e-4 --precision bf16 --output runs\probe\g5_bf16.jsonl
```

**Stage 2: eight utterances** (use the best LR setting from Stage 1):

```powershell
uv @P --num-train 8 --batch-size 8 --steps 1500 --log-every 50 --lr 3e-4 --output runs\probe\g6_8utt.jsonl
uv @P --num-train 8 --batch-size 8 --steps 1500 --log-every 50 --lr 3e-4 --delimiter-policy latin_only --output runs\probe\g7_8utt_latin.jsonl
uv @P --num-train 8 --batch-size 8 --steps 1500 --log-every 50 --lr 3e-4 --keep-regularization --output runs\probe\g8_8utt_reg.jsonl
```

Quick summary of any run: `Get-Content runs\probe\g1_lr1e-4.jsonl -Tail 1`.

**Stage 3: the full training loop** (only after Stage 2 reaches MER 0; first
copy the winning `lr`/`head_lr` into the config). 50 samples ≈ 1,750 steps:

```powershell
uv run python -m codeswitch_asr.finetune train `
  --config configs/ft_cs_dialogue_overfit_long.yaml `
  --dataset-root "$env:CS_DIALOGUE_ROOT" --max-train-samples 50 `
  --output-dir checkpoints\ctc-debug\overfit-long-50 --device cuda --disable-wandb
```

**What each outcome means.** Every log row includes `loss_per_token`, `mer`,
`blank_top1_ratio`, `mean_blank_prob`, `below_uninformative_floor`,
`frame_variance_ratio`, gradient norms, and per-utterance decodes.

| Observation | Points to |
|---|---|
| `g0`: `load_report.missing_outside_lm_head` not empty | **H4**: fix weight loading before anything else |
| `g0`: audio `rms` ≈ 0 or `zero_fraction` ≈ 1, or `min_frames_needed` > `frames` | audio or segmentation problem |
| G1–G3: blank phase (blank_top1 ≈ 1) then `first_hit_step` and `zero_mer_step` within 400 steps | **H1**, confirmed; pick the fastest setting |
| Only G3 (head LR) or G2 escape | **H1 + H3** |
| G1–G3 stall at loss ≈ floor, `below_uninformative_floor` = 0, *and* G4 also stalls | **H5**: features or input uninformative. Inspect audio, feature extractor, load report |
| G4 escapes but G1–G3 do not | body updates are hurting (encoder drift). Use a lower body LR or a head-only warm-up |
| G5 clearly worse than its fp32 twin | **H6**: use fp32 for the CTC head, or for everything |
| G6 MER 0 but G8 stuck | **H2**: keep regularization off in overfit checks; use LR warmup + constant |
| G7 clearly faster than G6 | consider adopting `latin_only` (team decision; MER-neutral) |

Please keep every `.jsonl` file and the console output, the `git rev-parse HEAD` output, and
`uv pip list | findstr "torch transformers"`. Report a missing or failed run as
missing or failed. Loss decrease or non-zero gradients alone are not success;
the success criterion is `zero_mer_step` on the training utterances.

## 7. Methodological problems (not code bugs)

- **M1.** Step budgets of 10–160 cannot test convergence of a fresh 2951-way
  CTC head on XLS-R. Overfit checks should be judged against an explicit budget
  (thousands of utterance-steps), not against epochs.
- **M2.** The 8- and 50-sample checks kept SpecAugment/dropout/layerdrop and
  decayed the LR to zero. Overfit checks should switch both off.
- **M3.** "Blank collapse" was read as a failure. Blank dominance is the
  standard early CTC phase *and* the optimum of an uninformative model.
  Distinguishing the two needs the floor comparison or the linear probe.
- **M4.** Short-run train/dev MER is uninformative during the blank phase.
  Track loss/token against the floor instead.
- **M5.** One LR for a random head and a pretrained 300M body (H3).
- **M6.** `|` between CJK characters (H8).
- **M7. (not fixed)** `dev_subset_samples` takes the *first N dev IDs in sorted
  order*, so the subset is probably dominated by a few speakers or
  conversations and one TAG. Selection on it can be biased. The likewise sorted
  `--max-train-samples` is fine for overfitting. Recommendation: a fixed-seed
  random subset stratified by TAG. Not changed here because it alters selection
  semantics, which is a team decision.

## 8. Changes on this branch

- `src/codeswitch_asr/finetune.py`:
  - D3: `per_utterance_ctc_losses`, reduction-independent `evaluate()` loss,
    `loss_per_utterance`, `ctc_infeasible_count`;
  - D4: selection-scope labelling;
  - D5: diagnostics;
  - opt-in `optimizer.head_lr` and `ctc_delimiter_policy`. Defaults are
    unchanged.
- `src/codeswitch_asr/data.py`: `apply_delimiter_policy`; dataset
  `delimiter_policy` (default `all`, i.e. the current behaviour).
- `src/codeswitch_asr/ctc_debug.py` (new): `probe`, `make-synthetic`,
  uninformative floor, load and audio checks.
- `scripts/train_on_synthetic_fixture.py` (new): runs the real `train()` on
  the fixture.
- `configs/ft_cs_dialogue_overfit_long.yaml` (new, Stage 3). Header
  corrections in `..._single_utterance.yaml` and `..._tiny_overfit.yaml`.
- `docs/CTC_DEBUG_HANDOFF.md` and `docs/CTC_PIPELINE_SETUP.md`: D1, D2 and the
  sum/mean explanation corrected.
- `tests/test_ctc_debug.py` (new, 20 tests); a one-line fake update in
  `tests/test_finetune.py`. `.gitignore`: `runs/`.

Not changed: normalization rules, the vocabulary, official splits, the default
targets, public-test handling, `main`, PR #8's branch, Mia's Whisper work.

**Reproduce the CPU experiments:**

```bash
uv run python -m codeswitch_asr.ctc_debug make-synthetic --root /tmp/fx/root --model-dir /tmp/fx/tiny
uv run python -m codeswitch_asr.ctc_debug probe --synthetic --dataset-root /tmp/fx/root \
  --base-model /tmp/fx/tiny --utterance-ids ZH-CN_U0001_S0_103 --device cpu --lr 1e-3 --steps 250 --log-every 50
uv run python scripts/train_on_synthetic_fixture.py configs/ft_cs_dialogue_overfit.yaml /tmp/fx/root /tmp/fx/tiny \
  /tmp/runs/train8 '{"epochs": 300, "optimizer": {"lr": 1e-3}, "checkpoint_save_interval_epochs": 1000}' 8
```

Other E1/E2 variants: change `--lr`, `--head-lr`, `--freeze base` or
`--precision bf16`, or set the JSON overrides `scheduler: constant`,
`diagnostic_disable_specaugment_dropout: true` or `ctc_loss_reduction: sum`.
For E1g, build the model with `build_tiny_wav2vec2(dir, hidden_size=1024)`.

**Delivery.** This session could read the repository but could not push to it.
The branch is therefore shipped as `claude-ctc-debug-audit.patch`, a
`git format-patch` series on top of `origin/copilot/testingctc-debug` (PR #10's
head, which itself sits on `testing/ctc-debug`). Apply it with `git am` as shown
in §6, then push `claude/ctc-debug-audit` and open a PR into
`testing/ctc-debug`. Do not open it against `main`.

## 9. Remaining uncertainties

- Nothing here ran on XLS-R-300M or real CS-Dialogue audio. H1 is the best
  explanation of the *reported* numbers, but it is unconfirmed until G1–G4 are
  run.
- The reported GPU numbers have no logs attached. The 160-step 8-sample config
  (`b371dae`) no longer exists in that form and cannot be re-run exactly.
- Synthetic step counts vary by more than 30× with model width (E1a vs E1g).
  No XLS-R step count should be inferred from them.
- I did not examine full-data behaviour: long utterances, memory use,
  `[UNK]`-heavy dev utterances, `|`-only decodes at scale, or whether 5 epochs
  of the main config suffice.
- `frame_variance_ratio` has no calibrated "healthy" value for XLS-R. Compare it
  across steps and utterances rather than against a fixed number.
