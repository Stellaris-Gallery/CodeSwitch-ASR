"""Run the real models on NEW demo recordings and save everything the demo page needs.

This is step 1 of the presentation demo. Step 2 is scripts/build_demo_html.py, which turns
the JSON written here into one offline HTML file (no GPU / Python / internet needed on stage).

What it does, for every clip in --clips:
  1. Our fine-tuned CTC model (default: condition B's "best" checkpoint, = epoch 5):
       - one forward pass -> logits, shape (frames, 2951); one frame = 20 ms of audio
       - per frame: blank probability, most likely non-blank symbol, top-5 symbols
       - final text with the SAME greedy decoder we used for evaluation
         (codeswitch_asr.evaluate.greedy_ctc_decode), so it is the real model output
       - a time for every output token = the frame where CTC emitted it
  2. Whisper large-v2 zero-shot:
       - final text with the SAME code path as our Whisper evaluation
         (WhisperTranscriber.transcribe_batch, variant "raw")
       - word timestamps from Hugging Face's pipeline (cross-attention alignment).
         Whisper has no per-frame output, so these times are approximate. If they cannot be
         matched to the text, tokens are spread evenly over the clip and the page says so.
  3. Both outputs are scored against the reference script with the project's MER
     normalization (codeswitch_asr.normalize), and every token is marked
     equal / substitution / insertion (hyp side) or equal / substitution / deletion (ref side).
  4. Provenance (checkpoint path, best epoch + dev MER, W&B run, git commit, versions, date)
     is stored so the page can show where the numbers come from.

!! Privacy: only use NEW recordings made for the demo (scripted sentences that may be shown
!! publicly). Audio must lie inside ONE approved demo folder (--demo-audio-dir, default
!! recordings/demo/); paths are resolved (symlinks, "..", absolute) and compared
!! case-insensitively, and anything under recordings/ours/ is refused
!! (codeswitch_asr.demo_audio). The SHA-256 of every audio file is stored, so the page
!! builder can prove it embeds exactly the audio the models were run on.

--clips is a CSV with columns: id, audio_path, text
  - audio_path: WAV file inside the demo folder, relative to the CSV's folder (or absolute).
    Any sample rate; mono
    or stereo (converted to 16 kHz mono like our Whisper evaluation does).
  - text: what the speaker actually said (the script). This is the reference.

Example (repo root, on the workstation):
  uv run python scripts/export_demo_data.py --clips recordings/demo/demo_clips.csv --ctc-checkpoint checkpoints/ft_cs_dialogue_noise_ours/best --ctc-label "B (fine-tuned)" --wandb-run yct4kikf --out outputs/demo/demo_data.json
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from codeswitch_asr.demo_audio import (  # noqa: E402
    DEFAULT_DEMO_DIR,
    DemoAudioError,
    approved_demo_dir,
    portable_path,
    relative_to_folder,
    resolve_demo_audio,
    sha256_file,
)
from codeswitch_asr.normalize import tokenize  # noqa: E402

SAMPLE_RATE = 16_000
TOP_K = 5
PEAK_BINS = 1200                       # waveform drawing resolution on the page
_CJK = re.compile(r"[㐀-䶿一-鿿〇]")


# ---- small pure helpers (no torch; unit-tested) ------------------------------------------

def token_lang(token: str) -> str:
    """'zh' for a Chinese character token, 'en' for everything else (English words, digits)."""
    return "zh" if _CJK.fullmatch(token) else "en"


def waveform_peaks(audio: np.ndarray, bins: int = PEAK_BINS) -> list[float]:
    """Max |amplitude| in `bins` equal slices, scaled so the loudest slice is 1.0."""
    if audio.size == 0:
        return []
    edges = np.linspace(0, audio.size, bins + 1).astype(int)
    peaks = np.array([np.abs(audio[a:b]).max() if b > a else 0.0
                      for a, b in zip(edges[:-1], edges[1:])])
    top = peaks.max()
    if top > 0:
        peaks = peaks / top
    return [round(float(p), 3) for p in peaks]


def ctc_emissions(argmax_ids: list[int], blank_id: int) -> list[dict]:
    """Greedy-CTC emissions with their frames.

    A run of identical argmax IDs is ONE emission (CTC merges repeats); blank runs are dropped.
    Example (blank=0): [0,0,7,7,0,7,3] -> id 7 @ frames 2-3, id 7 @ frame 5, id 3 @ frame 6.
    """
    out = []
    start = 0
    for i in range(1, len(argmax_ids) + 1):
        if i == len(argmax_ids) or argmax_ids[i] != argmax_ids[start]:
            if argmax_ids[start] != blank_id:
                out.append({"id": argmax_ids[start], "start": start, "end": i})  # end exclusive
            start = i
    return out


def emissions_to_units(emissions: list[dict], symbols: list[str], hop: float) -> list[dict]:
    """Group emitted symbols into display units with times (seconds).

    A Chinese character is its own unit; letters / digits / apostrophes are glued into one
    word until a '|' delimiter or a Chinese character. Unit time = first frame .. last frame.
    """
    units: list[dict] = []
    word: dict | None = None

    def flush():
        nonlocal word
        if word is not None:
            units.append(word)
            word = None

    for e in emissions:
        sym = symbols[e["id"]]
        start, end = e["start"] * hop, e["end"] * hop
        if sym in ("|", "<blank>"):
            flush()
            continue
        if _CJK.fullmatch(sym) or sym == "[UNK]":   # the decoder writes "[UNK]" literally
            flush()
            flush()
            units.append({"text": sym, "start": start, "end": end})
            continue
        if word is None:
            word = {"text": sym, "start": start, "end": end}
        else:
            word["text"] += sym
            word["end"] = end
    flush()
    return units


def time_tokens(text: str, units: list[dict], duration: float) -> tuple[list[float], bool]:
    """A start time for every MER token of `text`, taken from timed `units`.

    Each unit is normalized with the project tokenizer and its tokens are spread over the
    unit's span. Pieces are then matched to tokenize(text) in order (several pieces may
    join into one token, e.g. single letters I / B / M -> IBM). Returns (times, matched);
    if the pieces do not spell exactly the same tokens, tokens are spread evenly over the
    clip instead and matched=False.
    """
    tokens = tokenize(text)
    pieces: list[tuple[str, float]] = []
    for u in units:
        toks = tokenize(u["text"])
        span = max(float(u["end"]) - float(u["start"]), 0.0)
        for k, tok in enumerate(toks):
            pieces.append((tok, float(u["start"]) + span * k / len(toks)))

    times: list[float] = []
    i = 0
    ok = True
    for tok in tokens:
        if i >= len(pieces):
            ok = False
            break
        acc, start = pieces[i][0], pieces[i][1]
        i += 1
        while acc != tok and i < len(pieces) and tok.startswith(acc):
            acc += pieces[i][0]
            i += 1
        if acc != tok:
            ok = False
            break
        times.append(round(start, 3))
    if ok and i == len(pieces):
        return times, True
    n = len(tokens)
    return [round(duration * (k + 0.5) / n, 3) for k in range(n)], False


def align_tokens(ref: list[str], hyp: list[str]) -> dict:
    """Token-level alignment with jiwer (same edit distance as our MER).

    Returns ref_ops ('eq'/'sub'/'del'), hyp_ops ('eq'/'sub'/'ins') and the S/D/I counts.
    """
    import jiwer

    if not ref:
        raise ValueError("reference is empty after normalization")
    ref_ops = ["eq"] * len(ref)
    hyp_ops = ["eq"] * len(hyp)
    # pairs = the alignment in reading order: [ref index or -1, hyp index or -1, op]
    pairs: list[list] = []
    if not hyp:
        ref_ops = ["del"] * len(ref)
        pairs = [[r, -1, "del"] for r in range(len(ref))]
    else:
        out = jiwer.process_words(" ".join(ref), " ".join(hyp))
        for c in out.alignments[0]:
            rs, re_, hs, he = c.ref_start_idx, c.ref_end_idx, c.hyp_start_idx, c.hyp_end_idx
            if c.type in ("equal", "substitute"):
                op = "eq" if c.type == "equal" else "sub"
                ref_ops[rs:re_] = [op] * (re_ - rs)
                hyp_ops[hs:he] = [op] * (he - hs)
                pairs += [[r, h, op] for r, h in zip(range(rs, re_), range(hs, he))]
            elif c.type == "delete":
                ref_ops[rs:re_] = ["del"] * (re_ - rs)
                pairs += [[r, -1, "del"] for r in range(rs, re_)]
            elif c.type == "insert":
                hyp_ops[hs:he] = ["ins"] * (he - hs)
                pairs += [[-1, h, "ins"] for h in range(hs, he)]
    s = ref_ops.count("sub")
    d = ref_ops.count("del")
    i = hyp_ops.count("ins")
    return {"ref_ops": ref_ops, "hyp_ops": hyp_ops, "pairs": pairs, "S": s, "D": d, "I": i,
            "N": len(ref), "mer": round((s + d + i) / len(ref), 4)}


def scored_output(text: str, ref_tokens: list[str], times: list[float], timing: str) -> dict:
    """Package one model's transcript for the page."""
    hyp_tokens = tokenize(text)
    al = align_tokens(ref_tokens, hyp_tokens)
    return {
        "text": text,
        "tokens": [{"t": t, "lang": token_lang(t), "time": tm, "op": op}
                   for t, tm, op in zip(hyp_tokens, times, al["hyp_ops"])],
        "ref_ops": al["ref_ops"],
        "pairs": al["pairs"],
        "errors": {k: al[k] for k in ("S", "D", "I", "N", "mer")},
        "timing": timing,
    }


def read_clips(path: Path, demo_dir: Path = DEFAULT_DEMO_DIR) -> list[dict]:
    """Read the clip CSV; every audio file must pass the demo-folder privacy check."""
    try:
        folder = approved_demo_dir(demo_dir)
    except DemoAudioError as exc:
        raise SystemExit(str(exc)) from None
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    if not rows:
        raise SystemExit(f"{path}: no clips")
    clips = []
    for row in rows:
        missing = {"id", "audio_path", "text"} - set(row)
        if missing:
            raise SystemExit(f"{path}: missing column(s) {sorted(missing)}")
        audio = Path(row["audio_path"]).expanduser()
        if not audio.is_absolute():
            audio = path.parent / audio
        try:
            real = resolve_demo_audio(audio, folder)
        except DemoAudioError as exc:
            raise SystemExit(f"clip {row['id']}: {exc}") from None
        if not tokenize(row["text"]):
            raise SystemExit(f"clip {row['id']}: reference text is empty after normalization")
        clips.append({"id": row["id"], "audio_path": real,
                      "audio_relpath": relative_to_folder(real, folder),
                      "text": row["text"].strip()})
    return clips


def whisper_label(model_name: str) -> str:
    """'openai/whisper-large-v2' -> 'Whisper large-v2 (zero-shot)'."""
    short = model_name.rstrip("/").split("/")[-1]
    if short.lower().startswith("whisper-"):
        short = "Whisper " + short[len("whisper-"):]
    return f"{short} (zero-shot)"


def git_commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               cwd=ROOT, capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# ---- models (torch imported only here) ----------------------------------------------------

class CTCRunner:
    """Our fine-tuned XLS-R + CTC head, loaded from a saved checkpoint folder."""

    def __init__(self, checkpoint: Path, device: str):
        import torch
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

        self.torch = torch
        self.processor = Wav2Vec2Processor.from_pretrained(checkpoint)
        self.model = Wav2Vec2ForCTC.from_pretrained(checkpoint).to(device).eval()
        self.device = device
        tok = self.processor.tokenizer
        self.blank_id = tok.pad_token_id                       # <blank> = padding ID
        vocab = tok.get_vocab()
        self.symbols = [""] * len(vocab)
        for sym, idx in vocab.items():
            self.symbols[idx] = sym
        # 7 conv layers, strides 5*2*2*2*2*2*2 = 320 samples = 20 ms per output frame
        stride = int(np.prod(self.model.config.conv_stride))
        self.hop = stride / SAMPLE_RATE

    def run(self, audio: np.ndarray) -> dict:
        from codeswitch_asr.evaluate import greedy_ctc_decode

        torch = self.torch
        feats = self.processor.feature_extractor(
            audio, sampling_rate=SAMPLE_RATE, return_attention_mask=True, return_tensors="pt")
        with torch.inference_mode():
            logits = self.model(
                feats.input_values.to(self.device),
                attention_mask=feats.attention_mask.to(self.device),
            ).logits.float().cpu()                              # (1, frames, 2951)
        text = greedy_ctc_decode(logits, self.processor)[0]    # same decoder as evaluation

        probs = logits[0].softmax(dim=-1)                       # (frames, 2951)
        argmax = probs.argmax(dim=-1).tolist()
        blank_p = probs[:, self.blank_id]
        nonblank = probs.clone()
        nonblank[:, self.blank_id] = -1.0
        delim = self.symbols.index("|") if "|" in self.symbols else -1
        if delim >= 0:
            nonblank[:, delim] = -1.0                           # spike lane shows real symbols
        best_p, best_id = nonblank.max(dim=-1)
        top_p, top_id = probs.topk(TOP_K, dim=-1)

        frames = {
            "hop": self.hop,
            "vocab_size": len(self.symbols),
            "blank_p": [round(float(p), 3) for p in blank_p],
            "argmax_blank": [int(a == self.blank_id) for a in argmax],
            "argmax": [self.symbols[a] for a in argmax],
            "best": [self.symbols[i] for i in best_id.tolist()],
            "best_p": [round(float(p), 3) for p in best_p],
            "top": [[[self.symbols[i], round(float(p), 3)] for i, p in zip(ids, ps)]
                    for ids, ps in zip(top_id.tolist(), top_p.tolist())],
        }
        units = emissions_to_units(ctc_emissions(argmax, self.blank_id), self.symbols, self.hop)
        return {"text": text, "units": units, "frames": frames}


class WhisperRunner:
    """Whisper zero-shot, through the same class our Whisper evaluation used."""

    def __init__(self, model_name: str, device: str):
        from codeswitch_asr.transcribe import WhisperTranscriber

        self.model_name = model_name
        self.transcriber = WhisperTranscriber(model_name=model_name, device=device)
        self._pipe = None

    def run(self, audio: np.ndarray) -> dict:
        text = self.transcriber.transcribe_batch([audio], variant="raw")[0]
        units: list[dict] = []
        note = ""
        try:
            if self._pipe is None:
                from transformers import pipeline
                t = self.transcriber
                self._pipe = pipeline("automatic-speech-recognition", model=t.model,
                                      tokenizer=t.processor.tokenizer,
                                      feature_extractor=t.processor.feature_extractor,
                                      device=t.model.device)
            out = self._pipe({"raw": audio, "sampling_rate": SAMPLE_RATE},
                             return_timestamps="word",
                             generate_kwargs={"task": "transcribe"})
            duration = len(audio) / SAMPLE_RATE
            for chunk in out.get("chunks", []):
                start, end = chunk["timestamp"]
                start = float(start or 0.0)
                end = float(end if end is not None else min(start + 0.3, duration))
                units.append({"text": chunk["text"], "start": start, "end": max(end, start)})
        except Exception as exc:  # timestamps are only for the animation; never fatal
            # keep the reason but not local folder names that an exception may mention
            message = str(exc).replace(str(ROOT), "<repo>").replace(str(Path.home()), "~")
            note = f"word timestamps failed: {type(exc).__name__}: {message[:200]}"
        return {"text": text, "units": units, "note": note}


# ---- main ---------------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--clips", type=Path, required=True, help="CSV: id,audio_path,text")
    p.add_argument("--demo-audio-dir", type=Path, default=DEFAULT_DEMO_DIR,
                   help="the ONE approved folder that demo audio may come from "
                        "(default: recordings/demo)")
    p.add_argument("--ctc-checkpoint", type=Path, required=True,
                   help="saved checkpoint folder, e.g. checkpoints/ft_cs_dialogue_noise_ours/best")
    p.add_argument("--ctc-label", default="B (fine-tuned)")
    p.add_argument("--wandb-run", default="", help="W&B run id of that checkpoint, e.g. yct4kikf")
    p.add_argument("--whisper", default="openai/whisper-large-v2",
                   help='Whisper model, or "none" to skip Whisper')
    p.add_argument("--device", default="auto", help="auto / cuda / mps / cpu")
    p.add_argument("--out", type=Path, default=Path("outputs/demo/demo_data.json"))
    args = p.parse_args()

    from codeswitch_asr.transcribe import load_audio, pick_device

    import torch
    import transformers

    device = pick_device(args.device)
    clips = read_clips(args.clips, args.demo_audio_dir)
    ckpt = args.ctc_checkpoint.resolve()
    # Written by finetune.py next to the "best" folder: which epoch was best, and the
    # full public-dev MER of that checkpoint (final_full_dev_metrics.json).
    best_metrics, full_dev = {}, {}
    for folder in (ckpt, ckpt.parent):
        if not best_metrics and (folder / "best_metrics.json").is_file():
            best_metrics = json.loads((folder / "best_metrics.json").read_text(encoding="utf-8"))
        if not full_dev and (folder / "final_full_dev_metrics.json").is_file():
            full_dev = json.loads(
                (folder / "final_full_dev_metrics.json").read_text(encoding="utf-8"))

    print(f"device={device}  loading CTC checkpoint {ckpt}")
    ctc = CTCRunner(ckpt, device)
    whisper = None
    if args.whisper.lower() != "none":
        print(f"loading {args.whisper}")
        whisper = WhisperRunner(args.whisper, device)

    out_clips = []
    for clip in clips:
        digest = sha256_file(clip["audio_path"])       # bytes the models are about to read
        audio = load_audio(clip["audio_path"])          # 16 kHz mono float32
        duration = len(audio) / SAMPLE_RATE
        ref_tokens = tokenize(clip["text"])
        models = []

        if whisper is not None:
            w = whisper.run(audio)
            times, matched = time_tokens(w["text"], w["units"], duration)
            entry = scored_output(w["text"], ref_tokens, times,
                                  "word_timestamps" if matched else "even")
            entry.update(key="whisper", label=whisper_label(args.whisper), kind="seq2seq")
            if w["note"]:
                entry["note"] = w["note"]
            models.append(entry)

        c = ctc.run(audio)
        times, matched = time_tokens(c["text"], c["units"], duration)
        entry = scored_output(c["text"], ref_tokens, times, "ctc_frames" if matched else "even")
        entry.update(key="ctc", label=args.ctc_label, kind="ctc", frames=c["frames"])
        models.append(entry)

        if sha256_file(clip["audio_path"]) != digest:
            raise SystemExit(f"clip {clip['id']}: audio file changed while it was being processed")
        out_clips.append({
            "id": clip["id"],
            # where the audio is, relative to the approved demo folder (no absolute paths),
            # and the digest of its exact bytes; build_demo_html.py verifies both
            "audio_relpath": clip["audio_relpath"],
            "audio_sha256": digest,
            "duration": round(duration, 3),
            "peaks": waveform_peaks(audio),
            "reference": {"text": clip["text"],
                          "tokens": [{"t": t, "lang": token_lang(t)} for t in ref_tokens]},
            "models": models,
        })
        summary = "  ".join(f"{m['key']} MER={m['errors']['mer']:.1%} ({m['timing']})"
                            for m in models)
        print(f"[{clip['id']}] {duration:.1f}s  {summary}")
        for m in models:
            print(f"    {m['key']:8s}: {m['text']}")

    data = {
        "provenance": {
            "created": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "git_commit": git_commit(),
            "script": "scripts/export_demo_data.py",
            # repository-relative (or "external:<run>/<folder>"), never an absolute path
            "ctc_checkpoint": portable_path(ckpt),
            "ctc_label": args.ctc_label,
            "ctc_best_epoch": best_metrics.get("epoch"),
            "ctc_full_dev_mer": full_dev.get("mer"),
            "wandb_run": args.wandb_run,
            "ctc_decoding": "greedy CTC (argmax per 20 ms frame, merge repeats, drop blank)",
            "whisper": args.whisper,
            "whisper_decoding": "greedy, task=transcribe, language auto-detected, variant raw",
            "device": device,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "mer_normalization": "codeswitch_asr.normalize (1 token = 1 Chinese char / 1 English word)",
        },
        "clips": out_clips,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
