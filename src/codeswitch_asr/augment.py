"""Noise augmentation for TRAINING data only (dev and test audio are never changed).

Condition A-noise trains on CS-Dialogue (close-talk, almost noise-free) made to sound more
like our ESP32 room. Each time a training utterance is read, it is "dirtied" at random, so
every epoch sees a different version:

1. Reverberation (probability ``p_reverb``): convolve with a room impulse response (RIR)
   simulated by pyroomacoustics for a shoebox room the size of our recording room
   (12 x 3.5 x 4 m), source 1-3 m from the microphone. A bank of RIRs is simulated once
   when training starts; each utterance picks one at random.
2. Room tone (probability ``p_noise``): a random stretch of the ESP32 room-tone recordings
   from the TRAINING sessions, scaled so the speech-to-noise ratio is a random value in
   ``snr_db`` (e.g. 10 dB = speech power is 10x the noise power), then added.

Reverb comes first, then noise -- as in a real recording, where speech reflects around the
room and the microphone picks it up together with the background noise.

The SNR range (5-20 dB) was chosen from our own recordings: speech-to-room-tone SNR of
the test sessions has median 11 dB (10th-90th percentile 7-18 dB).
"""

from __future__ import annotations

import re
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SAMPLE_RATE = 16_000
# Room-tone files are written by scripts/prepare_ours.py as session<NN>_<split>_roomtone<k>.wav.
ROOM_TONE_NAME = re.compile(r"^session(\d+)_(train|test)_roomtone\d+\.wav$")


@dataclass(frozen=True)
class AugmentSettings:
    """What the augmenter does; read from the ``augment:`` block of configs/data.yaml."""

    room_tone_dir: Path
    room_tone_glob: str = "*_train_roomtone*.wav"   # training sessions only
    p_noise: float = 0.8
    snr_db: tuple[float, float] = (5.0, 20.0)
    p_reverb: float = 0.5
    room_dim: tuple[float, float, float] = (12.0, 3.5, 4.0)
    # Target RT60 passed to pyroomacoustics.inverse_sabine. For this long, narrow room the
    # simulated (measured) RT60 comes out higher: 0.2 -> ~0.3 s, 0.35 -> ~0.75 s.
    rt60: tuple[float, float] = (0.2, 0.35)
    source_mic_distance: tuple[float, float] = (1.0, 3.0)
    mic_height: float = 0.8                          # board on a table
    source_height: float = 1.2                       # seated speaker's mouth
    rir_count: int = 64
    rir_max_seconds: float = 1.0
    seed: int = 0
    # Sessions room tone may come from (ours.train_conversations); None = any training session.
    room_tone_sessions: tuple[int, ...] | None = None

    @classmethod
    def from_config(
        cls,
        section: dict[str, Any],
        *,
        base_dir: Path,
        seed: int = 0,
        room_tone_sessions: tuple[int, ...] | None = None,
    ) -> "AugmentSettings":
        """Build settings from the YAML block; relative paths are resolved against base_dir."""
        if not section or "room_tone" not in section:
            raise ValueError("augment.room_tone must be set in the data config")
        room_tone_dir = Path(section["room_tone"])
        if not room_tone_dir.is_absolute():
            room_tone_dir = base_dir / room_tone_dir
        defaults = cls(room_tone_dir=room_tone_dir)

        def pair(key, default):
            value = section.get(key, default)
            if isinstance(value, (int, float)):
                return (float(value), float(value))
            if len(value) == 1:
                return (float(value[0]), float(value[0]))
            low, high = float(value[0]), float(value[1])
            if low > high:
                raise ValueError(f"augment.{key}: {value} is not [low, high]")
            return (low, high)

        reverb_on = bool(section.get("reverb", True))
        settings = cls(
            room_tone_dir=room_tone_dir,
            room_tone_glob=str(section.get("room_tone_glob", defaults.room_tone_glob)),
            p_noise=float(section.get("p_noise", defaults.p_noise)),
            snr_db=pair("snr_db", defaults.snr_db),
            p_reverb=float(section.get("p_reverb", defaults.p_reverb)) if reverb_on else 0.0,
            room_dim=tuple(float(v) for v in section.get("room_dim", defaults.room_dim)),
            rt60=pair("rt60", defaults.rt60),
            source_mic_distance=pair("source_mic_distance", defaults.source_mic_distance),
            rir_count=int(section.get("rir_count", defaults.rir_count)),
            seed=int(seed),
            room_tone_sessions=(tuple(int(v) for v in room_tone_sessions)
                                if room_tone_sessions else None),
        )
        for name in ("p_noise", "p_reverb"):
            value = getattr(settings, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"augment.{name} must be between 0 and 1, got {value}")
        return settings

    def describe(self) -> dict[str, Any]:
        """JSON-friendly summary for logs / W&B."""
        return {
            "room_tone_dir": str(self.room_tone_dir),
            "room_tone_glob": self.room_tone_glob,
            "p_noise": self.p_noise,
            "snr_db": list(self.snr_db),
            "p_reverb": self.p_reverb,
            "room_dim": list(self.room_dim),
            "rt60_target": list(self.rt60),
            "source_mic_distance": list(self.source_mic_distance),
            "rir_count": self.rir_count,
            "seed": self.seed,
            "room_tone_sessions": list(self.room_tone_sessions) if self.room_tone_sessions else None,
        }


# ---- building blocks (pure functions, unit-tested) -----------------------------------

def read_wav_mono(path: str | Path) -> np.ndarray:
    """16-bit 16-kHz mono WAV -> float32 in [-1, 1]."""
    with wave.open(str(path), "rb") as source:
        if source.getframerate() != SAMPLE_RATE or source.getnchannels() != 1 or source.getsampwidth() != 2:
            raise ValueError(f"{path}: expected 16-kHz 16-bit mono WAV")
        raw = source.readframes(source.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def validate_room_tone(settings: AugmentSettings) -> dict[str, Any]:
    """Cheap preflight of the room-tone inputs, shared by the dry run and load_room_tone.

    Reads WAV headers only. Raises if no file matches, if any match comes from a test
    session or has an unknown provenance (name not written by prepare_ours.py), if a file
    comes from a session outside ``room_tone_sessions``, or if a file is not non-empty
    16-kHz 16-bit mono. Returns counts for the dry-run plan / logs.
    """
    paths = sorted(settings.room_tone_dir.glob(settings.room_tone_glob))
    if not paths:
        raise FileNotFoundError(
            f"No room-tone WAVs matching {settings.room_tone_glob!r} in {settings.room_tone_dir}. "
            "Copy recordings/room_tone/ (from prepare_ours.py) to this machine first."
        )
    leaked = [path.name for path in paths if "_test_" in path.name]
    if leaked:
        raise ValueError(
            f"room_tone_glob {settings.room_tone_glob!r} matches test-session room tone {leaked}; "
            "test sessions must never be used for augmentation"
        )
    unknown = [path.name for path in paths if not ROOM_TONE_NAME.match(path.name)]
    if unknown:
        raise ValueError(
            f"Room-tone files of unknown provenance {unknown[:3]}: expected "
            "session<NN>_train_roomtone<k>.wav from scripts/prepare_ours.py"
        )
    sessions = sorted({int(ROOM_TONE_NAME.match(path.name).group(1)) for path in paths})
    if settings.room_tone_sessions is not None:
        outside = sorted(set(sessions) - set(settings.room_tone_sessions))
        if outside:
            raise ValueError(
                f"Room tone from sessions {outside}, which are not training sessions "
                f"{list(settings.room_tone_sessions)}"
            )
    total_frames = 0
    for path in paths:
        if not path.is_file():
            raise ValueError(f"Room-tone path is not a file: {path}")
        try:
            with wave.open(str(path), "rb") as source:
                fmt = (source.getframerate(), source.getnchannels(), source.getsampwidth())
                frames = source.getnframes()
        except (wave.Error, EOFError) as exc:
            raise ValueError(f"{path}: not a readable WAV ({exc})") from exc
        if fmt != (SAMPLE_RATE, 1, 2):
            raise ValueError(f"{path}: expected 16-kHz 16-bit mono WAV")
        if frames == 0:
            raise ValueError(f"Empty room-tone file: {path}")
        total_frames += frames
    return {
        "room_tone_files": len(paths),
        "room_tone_sessions": sessions,
        "room_tone_seconds": round(total_frames / SAMPLE_RATE, 1),
        "test_session_files": 0,
        "provenance": "training-session room tone from prepare_ours.py",
    }


def load_room_tone(settings: AugmentSettings) -> list[np.ndarray]:
    validate_room_tone(settings)
    paths = sorted(settings.room_tone_dir.glob(settings.room_tone_glob))
    clips = [read_wav_mono(path) for path in paths]
    if any(len(clip) == 0 for clip in clips):
        raise ValueError("Empty room-tone file")
    return clips


def power(x: np.ndarray) -> float:
    return float(np.mean(np.square(x, dtype=np.float64))) if len(x) else 0.0


def random_noise_segment(clips: list[np.ndarray], length: int, rng: np.random.Generator) -> np.ndarray:
    """A random stretch of `length` samples from one clip (longer clips are picked more
    often); a clip shorter than `length` is repeated."""
    lengths = np.array([len(c) for c in clips], dtype=np.float64)
    clip = clips[int(rng.choice(len(clips), p=lengths / lengths.sum()))]
    if len(clip) < length:
        clip = np.tile(clip, int(np.ceil(length / len(clip))) + 1)
    start = int(rng.integers(0, len(clip) - length + 1))
    return clip[start:start + length]


def mix_at_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """speech + noise, with noise scaled so 10*log10(P_speech / P_noise) == snr_db."""
    p_speech, p_noise = power(speech), power(noise)
    if p_speech == 0.0 or p_noise == 0.0:
        return speech.copy()
    scale = np.sqrt(p_speech / (p_noise * 10.0 ** (snr_db / 10.0)))
    return (speech + scale * noise).astype(np.float32)


def apply_rir(speech: np.ndarray, rir: np.ndarray) -> np.ndarray:
    """Convolve with a room impulse response, keep the original length and loudness."""
    from scipy.signal import fftconvolve

    wet = fftconvolve(speech, rir, mode="full")[: len(speech)]
    p_in, p_out = power(speech), power(wet)
    if p_out > 0.0:
        wet = wet * np.sqrt(p_in / p_out)
    return wet.astype(np.float32)


def simulate_rirs(settings: AugmentSettings, rng: np.random.Generator) -> list[np.ndarray]:
    """Simulate `rir_count` RIRs for our room with random RT60 and positions."""
    import pyroomacoustics as pra

    length_x, width_y, height_z = settings.room_dim
    margin = 0.5
    rirs: list[np.ndarray] = []
    max_len = int(settings.rir_max_seconds * SAMPLE_RATE)
    while len(rirs) < settings.rir_count:
        rt60 = float(rng.uniform(*settings.rt60))
        absorption, max_order = pra.inverse_sabine(rt60, list(settings.room_dim))
        room = pra.ShoeBox(
            list(settings.room_dim), fs=SAMPLE_RATE,
            materials=pra.Material(absorption), max_order=max_order,
        )
        mic = np.array([
            rng.uniform(margin, length_x - margin),
            rng.uniform(margin, width_y - margin),
            settings.mic_height,
        ])
        distance = float(rng.uniform(*settings.source_mic_distance))
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        source = mic + np.array([distance * np.cos(angle), distance * np.sin(angle), 0.0])
        source[2] = settings.source_height
        if not (margin <= source[0] <= length_x - margin and margin <= source[1] <= width_y - margin):
            continue                                 # speaker outside the room: draw again
        room.add_source(source.tolist())
        room.add_microphone(mic.tolist())
        room.compute_rir()
        rir = np.asarray(room.rir[0][0], dtype=np.float32)[:max_len]
        peak = float(np.max(np.abs(rir)))
        rirs.append(rir / peak if peak > 0 else rir)
    return rirs


# ---- the augmenter used by the training dataset --------------------------------------

class Augmenter:
    """Callable: augmented = augmenter(audio). Random choices come from its own seeded RNG."""

    def __init__(
        self,
        settings: AugmentSettings,
        *,
        noise_clips: list[np.ndarray] | None = None,
        rirs: list[np.ndarray] | None = None,
    ):
        self.settings = settings
        self.rng = np.random.default_rng(settings.seed)
        self.noise_clips = noise_clips if noise_clips is not None else (
            load_room_tone(settings) if settings.p_noise > 0 else []
        )
        if rirs is None and settings.p_reverb > 0:
            rirs = simulate_rirs(settings, np.random.default_rng(settings.seed + 1))
        self.rirs = rirs or []
        self.last: dict[str, Any] = {}               # what the latest call did (for tests / previews)

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        out = np.asarray(audio, dtype=np.float32)
        self.last = {"reverb": False, "noise": False, "snr_db": None}
        if self.rirs and self.rng.random() < self.settings.p_reverb:
            out = apply_rir(out, self.rirs[int(self.rng.integers(len(self.rirs)))])
            self.last["reverb"] = True
        if self.noise_clips and self.rng.random() < self.settings.p_noise:
            snr = float(self.rng.uniform(*self.settings.snr_db))
            noise = random_noise_segment(self.noise_clips, len(out), self.rng)
            out = mix_at_snr(out, noise, snr)
            self.last.update(noise=True, snr_db=snr)
        return np.clip(out, -1.0, 1.0).astype(np.float32)

    def summary(self) -> dict[str, Any]:
        return {
            **self.settings.describe(),
            "room_tone_clips": len(self.noise_clips),
            "room_tone_seconds": round(sum(len(c) for c in self.noise_clips) / SAMPLE_RATE, 1),
            "rirs": len(self.rirs),
        }
