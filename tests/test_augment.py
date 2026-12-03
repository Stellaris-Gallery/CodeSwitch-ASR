"""Tests for training-audio augmentation (condition A-noise)."""

import wave
from pathlib import Path

import numpy as np
import pytest
import yaml

from codeswitch_asr.augment import (
    Augmenter,
    AugmentSettings,
    apply_rir,
    load_room_tone,
    mix_at_snr,
    power,
    random_noise_segment,
    simulate_rirs,
)
from codeswitch_asr.finetune import build_train_augmenter, validate_train_sets

REPO = Path(__file__).parents[1]


def _write_wav(path: Path, audio: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(16_000)
        target.writeframes(pcm.tobytes())
    return path


def _speech(seconds=1.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(16_000 * seconds)) / 16_000
    return (0.3 * np.sin(2 * np.pi * 220 * t) + 0.02 * rng.standard_normal(t.size)).astype(np.float32)


def _room_tone_dir(tmp_path: Path) -> Path:
    rng = np.random.default_rng(1)
    folder = tmp_path / "room_tone"
    _write_wav(folder / "session01_train_roomtone1.wav", 0.003 * rng.standard_normal(16_000 * 3))
    _write_wav(folder / "session02_train_roomtone1.wav", 0.002 * rng.standard_normal(16_000 * 2))
    _write_wav(folder / "session03_test_roomtone1.wav", 0.5 * np.ones(16_000))   # must never be used
    return folder


# ---- building blocks --------------------------------------------------------------------

@pytest.mark.parametrize("snr", [5.0, 10.0, 20.0])
def test_mix_at_snr_hits_the_requested_snr(snr):
    speech = _speech()
    noise = np.random.default_rng(2).standard_normal(speech.size).astype(np.float32)
    mixed = mix_at_snr(speech, noise, snr)
    added = mixed - speech
    measured = 10 * np.log10(power(speech) / power(added))
    assert measured == pytest.approx(snr, abs=0.05)
    assert mixed.dtype == np.float32 and mixed.shape == speech.shape


def test_mix_at_snr_leaves_silence_alone():
    silence = np.zeros(100, dtype=np.float32)
    assert np.array_equal(mix_at_snr(silence, np.ones(100, dtype=np.float32), 10.0), silence)


def test_random_noise_segment_has_exact_length_and_tiles_short_clips():
    rng = np.random.default_rng(0)
    short = [np.arange(10, dtype=np.float32)]
    segment = random_noise_segment(short, 35, rng)
    assert segment.shape == (35,)
    assert set(np.unique(segment)) <= set(range(10))


def test_apply_rir_keeps_length_and_loudness():
    speech = _speech()
    rir = np.zeros(800, dtype=np.float32)
    rir[0], rir[400] = 1.0, 0.5
    wet = apply_rir(speech, rir)
    assert wet.shape == speech.shape
    assert power(wet) == pytest.approx(power(speech), rel=1e-3)
    assert not np.allclose(wet, speech)


def test_simulated_rirs_are_deterministic_and_normalised(tmp_path):
    settings = AugmentSettings(room_tone_dir=tmp_path, rir_count=2, rt60=(0.2, 0.25))
    first = simulate_rirs(settings, np.random.default_rng(5))
    second = simulate_rirs(settings, np.random.default_rng(5))
    assert len(first) == 2
    for a, b in zip(first, second):
        assert np.array_equal(a, b)
        assert np.max(np.abs(a)) == pytest.approx(1.0)
        assert 0 < len(a) <= 16_000


def test_only_training_session_room_tone_is_loaded(tmp_path):
    clips = load_room_tone(AugmentSettings(room_tone_dir=_room_tone_dir(tmp_path)))
    assert len(clips) == 2                               # the test-session file is excluded
    assert all(np.max(np.abs(c)) < 0.1 for c in clips)


def test_missing_room_tone_fails_with_a_clear_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="room_tone"):
        load_room_tone(AugmentSettings(room_tone_dir=tmp_path / "nowhere"))


# ---- the Augmenter ----------------------------------------------------------------------

def test_augmenter_probabilities_zero_is_identity(tmp_path):
    settings = AugmentSettings(room_tone_dir=_room_tone_dir(tmp_path), p_noise=0.0, p_reverb=0.0)
    augmenter = Augmenter(settings)
    speech = _speech()
    assert np.allclose(augmenter(speech), speech)
    assert augmenter.last == {"reverb": False, "noise": False, "snr_db": None}


def test_augmenter_always_noise_stays_in_snr_range(tmp_path):
    settings = AugmentSettings(
        room_tone_dir=_room_tone_dir(tmp_path), p_noise=1.0, p_reverb=0.0, snr_db=(5.0, 20.0)
    )
    augmenter = Augmenter(settings)
    speech = _speech()
    for _ in range(20):
        out = augmenter(speech)
        assert augmenter.last["noise"] and 5.0 <= augmenter.last["snr_db"] <= 20.0
        measured = 10 * np.log10(power(speech) / power(out - speech))
        assert measured == pytest.approx(augmenter.last["snr_db"], abs=0.1)


def test_augmenter_is_reproducible_with_the_same_seed(tmp_path):
    folder = _room_tone_dir(tmp_path)
    rir = np.zeros(200, dtype=np.float32)
    rir[0], rir[100] = 1.0, 0.3

    def run():
        augmenter = Augmenter(
            AugmentSettings(room_tone_dir=folder, p_noise=0.8, p_reverb=0.5, seed=3), rirs=[rir]
        )
        return [augmenter(_speech(seed=i)) for i in range(5)]

    for a, b in zip(run(), run()):
        assert np.array_equal(a, b)


def test_augmenter_mixes_clean_reverb_and_noise(tmp_path):
    rir = np.zeros(200, dtype=np.float32)
    rir[0], rir[100] = 1.0, 0.3
    augmenter = Augmenter(
        AugmentSettings(room_tone_dir=_room_tone_dir(tmp_path), p_noise=0.8, p_reverb=0.5),
        rirs=[rir],
    )
    seen = []
    for _ in range(400):
        augmenter(_speech())
        seen.append((augmenter.last["reverb"], augmenter.last["noise"]))
    reverb_share = np.mean([r for r, _ in seen])
    noise_share = np.mean([n for _, n in seen])
    assert reverb_share == pytest.approx(0.5, abs=0.08)
    assert noise_share == pytest.approx(0.8, abs=0.08)
    assert (False, False) in seen                       # some utterances stay clean


# ---- config + training wiring -----------------------------------------------------------

def test_project_data_config_describes_the_noise_condition():
    section = yaml.safe_load((REPO / "configs" / "data.yaml").read_text(encoding="utf-8"))["augment"]
    settings = AugmentSettings.from_config(section, base_dir=REPO, seed=0)
    assert settings.room_tone_dir == REPO / "recordings" / "room_tone"
    assert settings.room_tone_glob == "*_train_roomtone*.wav"
    assert settings.snr_db == (5.0, 20.0)
    assert settings.p_noise == 0.8 and settings.p_reverb == 0.5
    assert settings.room_dim == (12.0, 3.5, 4.0)


def test_settings_reject_bad_values(tmp_path):
    with pytest.raises(ValueError, match="p_noise"):
        AugmentSettings.from_config({"room_tone": "x", "p_noise": 1.5}, base_dir=tmp_path)
    with pytest.raises(ValueError, match="snr_db"):
        AugmentSettings.from_config({"room_tone": "x", "snr_db": [20, 5]}, base_dir=tmp_path)
    with pytest.raises(ValueError, match="room_tone"):
        AugmentSettings.from_config({}, base_dir=tmp_path)


def test_reverb_false_disables_reverb(tmp_path):
    settings = AugmentSettings.from_config(
        {"room_tone": "rt", "reverb": False, "p_reverb": 0.9}, base_dir=tmp_path
    )
    assert settings.p_reverb == 0.0


def test_train_augmenter_only_for_the_noisy_condition(tmp_path):
    folder = _room_tone_dir(tmp_path)
    data_config = {"augment": {"room_tone": str(folder), "reverb": False}}
    config_path = tmp_path / "configs" / "data.yaml"
    assert build_train_augmenter({"train_sets": ["public_train"]}, data_config, config_path) is None
    augmenter = build_train_augmenter(
        {"train_sets": ["public_train_noisy"], "seed": 7}, data_config, config_path
    )
    assert isinstance(augmenter, Augmenter)
    assert augmenter.settings.seed == 7 and augmenter.rirs == []
    assert augmenter.summary()["room_tone_clips"] == 2
    validate_train_sets(["public_train_noisy"])


def test_dataset_applies_augmentation_to_training_audio(tmp_path):
    from codeswitch_asr.ctc_debug import build_synthetic_fixture, build_tiny_wav2vec2
    from codeswitch_asr.data import CSDialogueCTCDataset, build_processor, load_train_manifest
    from codeswitch_asr.ctc_debug import synthetic_split_counts

    root = build_synthetic_fixture(tmp_path / "root", n_train=2, n_dev=1, n_test=1)
    tiny = build_tiny_wav2vec2(tmp_path / "tiny")
    processor = build_processor(root / "processed" / "vocab.json", str(tiny))
    with synthetic_split_counts(root):
        records = load_train_manifest(root)
    calls = []

    def fake_augment(audio):
        calls.append(len(audio))
        return np.zeros_like(audio)

    clean = CSDialogueCTCDataset(records, processor)[0]["input_values"]
    noisy = CSDialogueCTCDataset(records, processor, augment=fake_augment)[0]["input_values"]
    assert calls and len(noisy) == len(clean)
    assert not np.allclose(noisy, clean)
