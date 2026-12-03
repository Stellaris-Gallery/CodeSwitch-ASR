"""Write before/after WAVs to hear what A-noise does to clean training audio.

For each input utterance it writes four files:
    <id>_0_clean.wav    original
    <id>_1_reverb.wav   simulated room reverb only
    <id>_2_noise.wav    room tone only, at --snr dB
    <id>_3_both.wav     reverb, then room tone (what A-noise training sees most often)
Settings come from the `augment:` block of configs/data.yaml, so this is exactly the
training augmentation, only with fixed choices instead of random ones.

Usage (from the repository root):
    # a few CS-Dialogue utterances from a manifest (audio_path relative to the manifest folder)
    uv run python scripts/preview_augmentation.py --manifest data/cs_dialogue_pilot/manifest.csv -n 3
    # or any 16-kHz mono WAVs
    uv run python scripts/preview_augmentation.py path/to/a.wav path/to/b.wav
Output: outputs/augment_preview/ (gitignored)
"""

from __future__ import annotations

import argparse
import csv
import wave
from pathlib import Path

import numpy as np
import yaml

from codeswitch_asr.augment import (
    AugmentSettings,
    apply_rir,
    load_room_tone,
    mix_at_snr,
    random_noise_segment,
    read_wav_mono,
    simulate_rirs,
)


def write_wav(path: Path, audio: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(16_000)
        target.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wavs", nargs="*", type=Path)
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("-n", type=int, default=3, help="utterances to take from --manifest")
    ap.add_argument("--data-config", type=Path, default=Path("configs/data.yaml"))
    ap.add_argument("--snr", type=float, default=10.0, help="dB, fixed for the preview")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/augment_preview"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    inputs: list[tuple[str, Path]] = [(p.stem, p) for p in args.wavs]
    if args.manifest:
        with args.manifest.open(encoding="utf-8-sig", newline="") as source:
            for row in list(csv.DictReader(source))[: args.n]:
                inputs.append((row["id"], args.manifest.parent / row["audio_path"]))
    if not inputs:
        ap.error("give WAV paths or --manifest")

    config = yaml.safe_load(args.data_config.read_text(encoding="utf-8"))
    settings = AugmentSettings.from_config(
        config["augment"], base_dir=args.data_config.resolve().parent.parent, seed=args.seed
    )
    rng = np.random.default_rng(args.seed)
    noise_clips = load_room_tone(settings)
    rir = simulate_rirs(
        AugmentSettings(**{**settings.__dict__, "rir_count": 1}), np.random.default_rng(args.seed)
    )[0]

    for uid, path in inputs:
        clean = read_wav_mono(path)
        reverb = apply_rir(clean, rir)
        noise = random_noise_segment(noise_clips, len(clean), rng)
        versions = {
            "0_clean": clean,
            "1_reverb": reverb,
            "2_noise": mix_at_snr(clean, noise, args.snr),
            "3_both": mix_at_snr(reverb, noise, args.snr),
        }
        for name, audio in versions.items():
            write_wav(args.out_dir / f"{uid}_{name}.wav", audio)
        print(f"{uid}: {len(clean) / 16_000:.1f} s -> {args.out_dir}/{uid}_*.wav")
    print(f"SNR {args.snr} dB; room tone from {settings.room_tone_dir} ({len(noise_clips)} clips)")


if __name__ == "__main__":
    main()
