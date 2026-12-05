"""Audio validation, MFCC feature extraction, windowing, and visualization helpers."""

from __future__ import annotations

import io
import os
import tempfile

# Ensure numba cache uses a writable directory before importing librosa
os.environ.setdefault("NUMBA_CACHE_DIR", tempfile.gettempdir())

import librosa
import numpy as np
import soundfile as sf
import torch

MAX_AUDIO_BYTES = 10 * 1024 * 1024  # 10 MB
MIN_DURATION_SEC = 0.5
MAX_DURATION_SEC = 30.0
SILENCE_RMS_THRESHOLD = 1e-4
SILENCE_PEAK_THRESHOLD = 5e-4

DEFAULT_CFG = {
    "sr": 22050,
    "duration": 3.0,
    "n_mfcc": 40,
    "n_mels": 128,
    "n_fft": 2048,
    "hop": 512,
    "top_db": 30,
    "n_frames": 130,
}


class AudioValidationError(ValueError):
    """Raised when uploaded audio fails size, format, duration, or silence checks."""


def load_and_validate_audio(
    raw_bytes: bytes,
    target_sr: int = 22050,
) -> tuple[np.ndarray, int, float]:
    """Decode WAV/FLAC/OGG bytes in memory, validate bounds, and resample to mono."""
    if not raw_bytes:
        raise AudioValidationError("Empty audio file received.")
    if len(raw_bytes) > MAX_AUDIO_BYTES:
        raise AudioValidationError("Audio file exceeds the 10 MB upload limit.")

    try:
        data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
    except Exception as exc:
        raise AudioValidationError(
            "Invalid or corrupted audio file. Please upload a valid WAV, FLAC, or OGG clip."
        ) from exc

    if sr <= 0 or data.shape[0] == 0:
        raise AudioValidationError("Audio stream contains no samples.")

    y = data.mean(axis=1).astype(np.float32)
    if not np.isfinite(y).all():
        raise AudioValidationError("Audio contains invalid NaN or infinite sample values.")

    raw_duration = len(y) / float(sr)
    if raw_duration < MIN_DURATION_SEC:
        raise AudioValidationError(
            f"Audio is too short ({raw_duration:.2f}s). Minimum duration is {MIN_DURATION_SEC:.1f}s."
        )
    if raw_duration > MAX_DURATION_SEC:
        raise AudioValidationError(
            f"Audio is too long ({raw_duration:.2f}s). Maximum duration is {MAX_DURATION_SEC:.0f}s."
        )

    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr).astype(np.float32)

    rms = float(np.sqrt(np.mean(np.square(y))))
    peak = float(np.max(np.abs(y)))
    if rms < SILENCE_RMS_THRESHOLD or peak < SILENCE_PEAK_THRESHOLD:
        raise AudioValidationError(
            "Audio appears to be silent. Please record or upload audible speech."
        )

    return y, target_sr, raw_duration


def pad_or_crop(y_win: np.ndarray, target_samples: int) -> np.ndarray:
    """Right-pad with zeros or crop a waveform segment to exact target_samples length."""
    if len(y_win) < target_samples:
        return np.pad(y_win, (0, target_samples - len(y_win)), mode="constant")
    if len(y_win) > target_samples:
        return y_win[:target_samples]
    return y_win


def trim_and_window_audio(
    y: np.ndarray,
    sr: int = 22050,
    duration: float = 3.0,
    top_db: int = 30,
    hop_sec: float = 1.0,
) -> tuple[list[tuple[float, float, np.ndarray]], float]:
    """Trim leading/trailing silence and split into 3-s windows (1-s hop if > 3s)."""
    y_trimmed, _ = librosa.effects.trim(y, top_db=top_db)
    if len(y_trimmed) == 0:
        raise AudioValidationError("No audible speech remained after trimming silence.")

    target_samples = int(round(sr * duration))
    hop_samples = int(round(sr * hop_sec))
    trimmed_duration = len(y_trimmed) / float(sr)

    if len(y_trimmed) <= target_samples:
        return [(0.0, round(trimmed_duration, 2), pad_or_crop(y_trimmed, target_samples))], trimmed_duration

    windows: list[tuple[float, float, np.ndarray]] = []
    start = 0
    while start + target_samples <= len(y_trimmed):
        end = start + target_samples
        windows.append((round(start / sr, 2), round(end / sr, 2), y_trimmed[start:end]))
        start += hop_samples

    last_end = windows[-1][1] * sr if windows else 0
    if len(y_trimmed) - last_end >= int(0.5 * sr):
        tail_start = max(0, len(y_trimmed) - target_samples)
        windows.append(
            (
                round(tail_start / sr, 2),
                round(len(y_trimmed) / sr, 2),
                pad_or_crop(y_trimmed[tail_start:], target_samples),
            )
        )

    return windows, trimmed_duration


def extract_mfcc_features(
    y_win: np.ndarray,
    cfg: dict | None = None,
) -> np.ndarray:
    """Compute unnormalized (3, n_mfcc, n_frames) MFCC + delta + delta2 array."""
    cfg = cfg or DEFAULT_CFG
    sr = int(cfg["sr"])
    target_samples = int(round(sr * float(cfg["duration"])))
    n_frames = int(cfg.get("n_frames", 130))

    y_fixed = pad_or_crop(y_win, target_samples)
    mfcc = librosa.feature.mfcc(
        y=y_fixed,
        sr=sr,
        n_mfcc=int(cfg["n_mfcc"]),
        n_mels=int(cfg["n_mels"]),
        n_fft=int(cfg["n_fft"]),
        hop_length=int(cfg["hop"]),
    )
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)
    feat = np.stack([mfcc, delta, delta2], axis=0).astype(np.float32)

    if feat.shape[2] < n_frames:
        feat = np.pad(feat, ((0, 0), (0, 0), (0, n_frames - feat.shape[2])), mode="edge")
    elif feat.shape[2] > n_frames:
        feat = feat[:, :, :n_frames]

    return feat


def normalize_features(
    feat: np.ndarray,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    """Normalize (3, 40, 130) features using saved per-channel/coefficient checkpoint stats."""
    x = torch.from_numpy(feat).float()
    return (x - mean.squeeze(0)) / std.squeeze(0)


def _downsample_2d(arr: np.ndarray, target_rows: int, target_cols: int) -> list[list[float]]:
    """Downsample a 2D array by averaging blocks for lightweight JSON visualization."""
    rows, cols = arr.shape
    row_idx = np.array_split(np.arange(rows), min(rows, target_rows))
    reduced_rows = np.vstack([arr[idx].mean(axis=0) for idx in row_idx])
    col_idx = np.array_split(np.arange(cols), min(cols, target_cols))
    reduced = np.column_stack([reduced_rows[:, idx].mean(axis=1) for idx in col_idx])
    return np.round(reduced, 2).tolist()


def compute_visualizations(
    y: np.ndarray,
    sr: int = 22050,
    cfg: dict | None = None,
) -> dict:
    """Build downsampled waveform, mel-spectrogram, and MFCC+delta matrices for display."""
    cfg = cfg or DEFAULT_CFG
    y_trimmed, _ = librosa.effects.trim(y, top_db=int(cfg.get("top_db", 30)))
    if len(y_trimmed) == 0:
        y_trimmed = y

    # 1. Waveform envelope (160 min/max buckets)
    n_bins = 160
    chunks = np.array_split(y_trimmed, min(n_bins, len(y_trimmed)))
    wf_min = [round(float(c.min()), 4) for c in chunks]
    wf_max = [round(float(c.max()), 4) for c in chunks]

    # 2. Mel-spectrogram in dB
    mel = librosa.feature.melspectrogram(
        y=y_trimmed,
        sr=sr,
        n_mels=int(cfg.get("n_mels", 128)),
        n_fft=int(cfg.get("n_fft", 2048)),
        hop_length=int(cfg.get("hop", 512)),
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_grid = _downsample_2d(mel_db, target_rows=48, target_cols=96)

    # 3. MFCC + Delta
    mfcc = librosa.feature.mfcc(
        y=y_trimmed,
        sr=sr,
        n_mfcc=int(cfg.get("n_mfcc", 40)),
        n_mels=int(cfg.get("n_mels", 128)),
        n_fft=int(cfg.get("n_fft", 2048)),
        hop_length=int(cfg.get("hop", 512)),
    )
    delta = librosa.feature.delta(mfcc)
    mfcc_grid = _downsample_2d(mfcc, target_rows=40, target_cols=96)
    delta_grid = _downsample_2d(delta, target_rows=40, target_cols=96)

    return {
        "duration": round(len(y) / float(sr), 2),
        "trimmed_duration": round(len(y_trimmed) / float(sr), 2),
        "sample_rate": sr,
        "waveform": {"min": wf_min, "max": wf_max},
        "mel_spectrogram": {
            "data": mel_grid,
            "min_db": round(float(mel_db.min()), 2),
            "max_db": round(float(mel_db.max()), 2),
            "rows": len(mel_grid),
            "cols": len(mel_grid[0]) if mel_grid else 0,
        },
        "mfcc": {
            "data": mfcc_grid,
            "min": round(float(mfcc.min()), 2),
            "max": round(float(mfcc.max()), 2),
            "rows": len(mfcc_grid),
            "cols": len(mfcc_grid[0]) if mfcc_grid else 0,
        },
        "delta": {
            "data": delta_grid,
            "min": round(float(delta.min()), 2),
            "max": round(float(delta.max()), 2),
            "rows": len(delta_grid),
            "cols": len(delta_grid[0]) if delta_grid else 0,
        },
    }


def warmup_librosa(cfg: dict | None = None) -> None:
    """Trigger librosa/numba JIT compilation once at startup using a short dummy clip."""
    cfg = cfg or DEFAULT_CFG
    dummy = np.zeros(int(cfg["sr"] * 0.6), dtype=np.float32)
    dummy[100] = 0.01
    librosa.effects.trim(dummy, top_db=int(cfg["top_db"]))
    extract_mfcc_features(dummy, cfg=cfg)
