"""Feature extraction, normalization, windowing, and audio validation tests."""

import io
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from ser.features import (
    DEFAULT_CFG,
    AudioValidationError,
    extract_mfcc_features,
    load_and_validate_audio,
    normalize_features,
    trim_and_window_audio,
)
from ser.models import load_checkpoint

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def _make_wav_bytes(y: np.ndarray, sr: int = 22050) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _chirp_signal(duration: float = 3.0, sr: int = 22050) -> np.ndarray:
    t = np.linspace(0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
    freq = 160.0 + 180.0 * (t / max(duration, 1e-3))
    env = 0.4 + 0.4 * np.sin(2 * np.pi * 2.5 * t)
    return (0.35 * np.sin(2 * np.pi * freq * t) * env).astype(np.float32)


def test_feature_shape_determinism_and_saved_norm():
    y = _chirp_signal(duration=2.0)
    feat1 = extract_mfcc_features(y, cfg=DEFAULT_CFG)
    feat2 = extract_mfcc_features(y, cfg=DEFAULT_CFG)

    assert feat1.shape == (3, 40, 130)
    assert np.allclose(feat1, feat2)

    _, meta = load_checkpoint(MODELS_DIR / "cnn_lstm.pt")
    normed = normalize_features(feat1, meta["mean"], meta["std"])
    expected = (torch.from_numpy(feat1).float() - meta["mean"].squeeze(0)) / meta["std"].squeeze(0)
    assert normed.shape == (3, 40, 130)
    assert torch.allclose(normed, expected)


def test_windowing_short_and_long_clips():
    y_short = _chirp_signal(duration=1.5)
    windows_short, _ = trim_and_window_audio(y_short, sr=22050, duration=3.0, top_db=30, hop_sec=1.0)
    assert len(windows_short) == 1
    assert len(windows_short[0][2]) == 22050 * 3

    y_long = _chirp_signal(duration=5.0)
    windows_long, _ = trim_and_window_audio(y_long, sr=22050, duration=3.0, top_db=30, hop_sec=1.0)
    assert len(windows_long) >= 3
    for _, _, w in windows_long:
        assert len(w) == 22050 * 3


def test_audio_validation_rejects_bad_inputs():
    with pytest.raises(AudioValidationError):
        load_and_validate_audio(b"")

    with pytest.raises(AudioValidationError):
        load_and_validate_audio(b"Not a real wav file at all")

    silence = np.zeros(22050 * 2, dtype=np.float32)
    with pytest.raises(AudioValidationError):
        load_and_validate_audio(_make_wav_bytes(silence))

    too_short = _chirp_signal(duration=0.2)
    with pytest.raises(AudioValidationError):
        load_and_validate_audio(_make_wav_bytes(too_short))

    too_long = _chirp_signal(duration=31.0)
    with pytest.raises(AudioValidationError):
        load_and_validate_audio(_make_wav_bytes(too_long))

    too_big = b"RIFF" + b"\x00" * (10 * 1024 * 1024 + 100)
    with pytest.raises(AudioValidationError):
        load_and_validate_audio(too_big)
