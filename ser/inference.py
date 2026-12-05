"""Inference orchestration, lazy model caching, timeline aggregation, and report parsing."""

from __future__ import annotations

import json
import re
import threading
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .features import (
    DEFAULT_CFG,
    compute_visualizations,
    extract_mfcc_features,
    load_and_validate_audio,
    normalize_features,
    trim_and_window_audio,
    warmup_librosa,
)
from .models import load_checkpoint

MODEL_NAMES = ("cnn", "lstm", "cnn_lstm")
DEFAULT_MODEL = "cnn_lstm"

LOW_CONFIDENCE_THRESHOLD = 0.35
CLOSE_MARGIN_THRESHOLD = 0.10

EDUCATIONAL_DISCLAIMER = (
    "Educational ML demo trained on RAVDESS acted speech (24 North-American actors). "
    "Outputs reflect acoustic pattern similarity, not true human feelings or mental state."
)

EMOTION_META = {
    "angry": {"emoji": "😠", "color": "#ef4444", "label": "Angry"},
    "calm": {"emoji": "😌", "color": "#14b8a6", "label": "Calm"},
    "disgust": {"emoji": "🤢", "color": "#84cc16", "label": "Disgust"},
    "fear": {"emoji": "😨", "color": "#a855f7", "label": "Fear"},
    "happy": {"emoji": "😄", "color": "#f59e0b", "label": "Happy"},
    "neutral": {"emoji": "😐", "color": "#64748b", "label": "Neutral"},
    "sad": {"emoji": "😢", "color": "#3b82f6", "label": "Sad"},
    "surprise": {"emoji": "😲", "color": "#ec4899", "label": "Surprise"},
}

MODEL_DISPLAY = {
    "cnn": {
        "name": "2D CNN",
        "summary": "3 convolutional blocks + global average pooling. Highest raw test accuracy (57.92%), but collapsed on 'happy' (0.000 recall).",
    },
    "lstm": {
        "name": "BiLSTM + Attention",
        "summary": "2-layer bidirectional LSTM with attention pooling directly on MFCC sequences. Overfits training data (99.7% train vs ~55.8% val).",
    },
    "cnn_lstm": {
        "name": "CNN-BiLSTM (Default)",
        "summary": "3-block CNN front-end + 2-layer BiLSTM + attention pooling. Best macro-F1 (0.5328) with no collapsed emotion class.",
    },
    "ensemble": {
        "name": "Ensemble (Mean of 3)",
        "summary": "Equal-weight probability average across CNN, BiLSTM, and CNN-BiLSTM.",
    },
}


def _parse_report_txt(report_path: Path) -> dict[str, Any]:
    """Parse accuracy, macro_f1, and per-class precision/recall/f1/support from report.txt."""
    text = report_path.read_text(encoding="utf-8")
    split = "speaker-independent"
    accuracy = 0.0
    macro_f1 = 0.0
    per_class: list[dict[str, Any]] = []
    averages: dict[str, dict[str, float]] = {}

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("split:"):
            split = line.split("split:", 1)[1].strip()
        elif "accuracy=" in line and "macro_f1=" in line:
            m_acc = re.search(r"accuracy=([0-9.]+)", line)
            m_f1 = re.search(r"macro_f1=([0-9.]+)", line)
            if m_acc:
                accuracy = float(m_acc.group(1))
            if m_f1:
                macro_f1 = float(m_f1.group(1))
        else:
            m_cls = re.match(
                r"^(angry|calm|disgust|fear|happy|neutral|sad|surprise)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+(\d+)$",
                line,
            )
            if m_cls:
                per_class.append(
                    {
                        "emotion": m_cls.group(1),
                        "precision": float(m_cls.group(2)),
                        "recall": float(m_cls.group(3)),
                        "f1": float(m_cls.group(4)),
                        "support": int(m_cls.group(5)),
                    }
                )
                continue
            m_avg = re.match(
                r"^(macro avg|weighted avg)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+(\d+)$",
                line,
            )
            if m_avg:
                averages[m_avg.group(1)] = {
                    "precision": float(m_avg.group(2)),
                    "recall": float(m_avg.group(3)),
                    "f1": float(m_avg.group(4)),
                    "support": int(m_avg.group(5)),
                }

    return {
        "split": split,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "averages": averages,
    }


def _evaluate_uncertainty(sorted_probs: list[tuple[str, float]]) -> tuple[bool, str | None]:
    top1_label, top1_p = sorted_probs[0]
    top2_label, top2_p = sorted_probs[1]
    if top1_p < LOW_CONFIDENCE_THRESHOLD:
        return (
            True,
            f"Top confidence ({top1_p * 100:.1f}% {top1_label}) is below the {int(LOW_CONFIDENCE_THRESHOLD * 100)}% certainty threshold.",
        )
    if (top1_p - top2_p) < CLOSE_MARGIN_THRESHOLD:
        return (
            True,
            f"{top1_label.title()} ({top1_p * 100:.1f}%) and {top2_label.title()} ({top2_p * 100:.1f}%) are within {int(CLOSE_MARGIN_THRESHOLD * 100)}% of each other.",
        )
    return False, None


def _format_prediction(
    mean_probs: np.ndarray,
    labels: list[str],
    window_probs: np.ndarray,
    windows: list[tuple[float, float, np.ndarray]],
    model_used: str,
    raw_duration: float,
    trimmed_duration: float,
) -> dict[str, Any]:
    prob_map = {lbl: round(float(mean_probs[i]), 4) for i, lbl in enumerate(labels)}
    sorted_pairs = sorted(prob_map.items(), key=lambda kv: kv[1], reverse=True)
    top_emotion, top_conf = sorted_pairs[0]
    unsure, unsure_reason = _evaluate_uncertainty(sorted_pairs)

    top3 = [
        {
            "emotion": lbl,
            "confidence": round(p, 4),
            "emoji": EMOTION_META[lbl]["emoji"],
            "color": EMOTION_META[lbl]["color"],
        }
        for lbl, p in sorted_pairs[:3]
    ]

    timeline = []
    for idx, (start_s, end_s, _) in enumerate(windows):
        wp = window_probs[idx]
        w_idx = int(np.argmax(wp))
        w_lbl = labels[w_idx]
        timeline.append(
            {
                "window": idx + 1,
                "start": start_s,
                "end": end_s,
                "emotion": w_lbl,
                "confidence": round(float(wp[w_idx]), 4),
                "emoji": EMOTION_META[w_lbl]["emoji"],
                "color": EMOTION_META[w_lbl]["color"],
                "probabilities": {lbl: round(float(wp[i]), 4) for i, lbl in enumerate(labels)},
            }
        )

    return {
        "model": model_used,
        "model_display": MODEL_DISPLAY[model_used]["name"],
        "predicted_emotion": top_emotion,
        "confidence": round(top_conf, 4),
        "unsure": unsure,
        "unsure_reason": unsure_reason,
        "top3": top3,
        "probabilities": prob_map,
        "timeline": timeline,
        "duration": round(raw_duration, 2),
        "trimmed_duration": round(trimmed_duration, 2),
        "window_count": len(windows),
        "disclaimer": EDUCATIONAL_DISCLAIMER,
    }


class ModelManager:
    """Thread-safe lazy loader and inference engine for SER checkpoints."""

    def __init__(self, models_dir: str | Path, reports_dir: str | Path) -> None:
        torch.set_num_threads(1)
        self.models_dir = Path(models_dir)
        self.reports_dir = Path(reports_dir)
        self._cache: dict[str, tuple[torch.nn.Module, dict[str, Any]]] = {}
        self._locks = {name: threading.Lock() for name in MODEL_NAMES}
        self._model_info_cache: dict[str, Any] | None = None

    def load_default(self, warmup: bool = True) -> None:
        """Load only the default model at startup to stay comfortably within 512 MB RAM."""
        _, meta = self.get_model(DEFAULT_MODEL)
        if warmup:
            warmup_librosa(meta["cfg"])

    def loaded_models(self) -> list[str]:
        """Return model keys currently cached in memory."""
        return [name for name in MODEL_NAMES if name in self._cache]

    def get_model(self, name: str) -> tuple[torch.nn.Module, dict[str, Any]]:
        """Return (model, meta), loading from disk on first access."""
        if name not in MODEL_NAMES:
            raise ValueError(f"Unknown model '{name}'. Choose from {', '.join(MODEL_NAMES)}.")
        if name in self._cache:
            return self._cache[name]
        with self._locks[name]:
            if name not in self._cache:
                ckpt_path = self.models_dir / f"{name}.pt"
                if not ckpt_path.exists():
                    raise FileNotFoundError(f"Checkpoint missing for model '{name}'.")
                self._cache[name] = load_checkpoint(ckpt_path)
        return self._cache[name]

    def _run_single_model_on_feats(
        self,
        model_name: str,
        raw_feats: list[np.ndarray],
    ) -> tuple[np.ndarray, list[str]]:
        model, meta = self.get_model(model_name)
        batch = torch.stack(
            [normalize_features(f, meta["mean"], meta["std"]) for f in raw_feats],
            dim=0,
        )
        with torch.inference_mode():
            logits = model(batch)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
        return probs, meta["labels"]

    def _prepare_audio_windows(self, raw_bytes: bytes) -> tuple[list[tuple[float, float, np.ndarray]], list[np.ndarray], float, float]:
        cfg = DEFAULT_CFG
        y, sr, raw_duration = load_and_validate_audio(raw_bytes, target_sr=int(cfg["sr"]))
        windows, trimmed_duration = trim_and_window_audio(
            y,
            sr=sr,
            duration=float(cfg["duration"]),
            top_db=int(cfg["top_db"]),
            hop_sec=1.0,
        )
        raw_feats = [extract_mfcc_features(w_audio, cfg=cfg) for _, _, w_audio in windows]
        return windows, raw_feats, raw_duration, trimmed_duration

    def predict(self, raw_bytes: bytes, model_name: str = DEFAULT_MODEL) -> dict[str, Any]:
        """Run single-model or 3-model ensemble prediction on uploaded WAV/audio bytes."""
        valid_choices = (*MODEL_NAMES, "ensemble")
        if model_name not in valid_choices:
            raise ValueError(
                f"Invalid model '{model_name}'. Valid options: {', '.join(valid_choices)}."
            )

        windows, raw_feats, raw_duration, trimmed_duration = self._prepare_audio_windows(raw_bytes)

        if model_name == "ensemble":
            all_window_probs = []
            labels: list[str] = []
            for m_name in MODEL_NAMES:
                wp, m_labels = self._run_single_model_on_feats(m_name, raw_feats)
                all_window_probs.append(wp)
                labels = m_labels
            window_probs = np.mean(all_window_probs, axis=0)
            mean_probs = window_probs.mean(axis=0)
            return _format_prediction(
                mean_probs=mean_probs,
                labels=labels,
                window_probs=window_probs,
                windows=windows,
                model_used="ensemble",
                raw_duration=raw_duration,
                trimmed_duration=trimmed_duration,
            )

        window_probs, labels = self._run_single_model_on_feats(model_name, raw_feats)
        mean_probs = window_probs.mean(axis=0)
        return _format_prediction(
            mean_probs=mean_probs,
            labels=labels,
            window_probs=window_probs,
            windows=windows,
            model_used=model_name,
            raw_duration=raw_duration,
            trimmed_duration=trimmed_duration,
        )

    def compare(self, raw_bytes: bytes) -> dict[str, Any]:
        """Run all 3 individual models plus ensemble and compute model agreement."""
        windows, raw_feats, raw_duration, trimmed_duration = self._prepare_audio_windows(raw_bytes)

        results: dict[str, dict[str, Any]] = {}
        all_window_probs: list[np.ndarray] = []
        labels: list[str] = []

        for m_name in MODEL_NAMES:
            wp, m_labels = self._run_single_model_on_feats(m_name, raw_feats)
            all_window_probs.append(wp)
            labels = m_labels
            results[m_name] = _format_prediction(
                mean_probs=wp.mean(axis=0),
                labels=labels,
                window_probs=wp,
                windows=windows,
                model_used=m_name,
                raw_duration=raw_duration,
                trimmed_duration=trimmed_duration,
            )

        ens_wp = np.mean(all_window_probs, axis=0)
        ensemble_result = _format_prediction(
            mean_probs=ens_wp.mean(axis=0),
            labels=labels,
            window_probs=ens_wp,
            windows=windows,
            model_used="ensemble",
            raw_duration=raw_duration,
            trimmed_duration=trimmed_duration,
        )

        top_votes = [results[m]["predicted_emotion"] for m in MODEL_NAMES]
        vote_counts = Counter(top_votes)
        modal_emotion, modal_count = vote_counts.most_common(1)[0]
        if modal_count == 3:
            agreement_text = f"3/3 models agree on {modal_emotion.title()}"
        elif modal_count == 2:
            agreement_text = f"2/3 models agree on {modal_emotion.title()}"
        else:
            agreement_text = "1/3 — all 3 models chose different emotions"

        return {
            "models": results,
            "ensemble": ensemble_result,
            "agreement": {
                "count": modal_count,
                "total": len(MODEL_NAMES),
                "emotion": modal_emotion if modal_count > 1 else None,
                "votes": dict(vote_counts),
                "text": agreement_text,
            },
            "duration": round(raw_duration, 2),
            "trimmed_duration": round(trimmed_duration, 2),
            "disclaimer": EDUCATIONAL_DISCLAIMER,
        }

    def visualize(self, raw_bytes: bytes) -> dict[str, Any]:
        """Validate audio and return waveform, mel-spectrogram, and MFCC/delta matrices."""
        cfg = DEFAULT_CFG
        y, sr, _ = load_and_validate_audio(raw_bytes, target_sr=int(cfg["sr"]))
        return compute_visualizations(y, sr=sr, cfg=cfg)

    def get_model_info(self) -> dict[str, Any]:
        """Return labels, feature cfg, parsed report metrics, and training curves (no file paths)."""
        if self._model_info_cache is not None:
            return self._model_info_cache

        _, default_meta = self.get_model(DEFAULT_MODEL)
        models_info: dict[str, Any] = {}

        for name in MODEL_NAMES:
            rep_dir = self.reports_dir / name
            parsed = _parse_report_txt(rep_dir / "report.txt")
            history = json.loads((rep_dir / "history.json").read_text(encoding="utf-8"))
            args = json.loads((rep_dir / "args.json").read_text(encoding="utf-8"))
            models_info[name] = {
                "key": name,
                "display_name": MODEL_DISPLAY[name]["name"],
                "summary": MODEL_DISPLAY[name]["summary"],
                "split": parsed["split"],
                "accuracy": parsed["accuracy"],
                "macro_f1": parsed["macro_f1"],
                "per_class": parsed["per_class"],
                "averages": parsed["averages"],
                "epochs_trained": len(history.get("train_acc", [])),
                "final_train_acc": round(history["train_acc"][-1], 4) if history.get("train_acc") else None,
                "best_val_acc": round(max(history["val_acc"]), 4) if history.get("val_acc") else None,
                "history": history,
                "training_args": {
                    "epochs": args.get("epochs"),
                    "batch_size": args.get("batch_size"),
                    "lr": args.get("lr"),
                    "weight_decay": args.get("weight_decay"),
                    "hidden": args.get("hidden"),
                    "dropout": args.get("dropout"),
                    "patience": args.get("patience"),
                    "augment_copies": args.get("augment_copies"),
                    "seed": args.get("seed"),
                },
            }

        self._model_info_cache = {
            "default_model": DEFAULT_MODEL,
            "chance_level": 0.125,
            "labels": list(default_meta["labels"]),
            "emotion_meta": EMOTION_META,
            "cfg": dict(default_meta["cfg"]),
            "thresholds": {
                "low_confidence": LOW_CONFIDENCE_THRESHOLD,
                "close_margin": CLOSE_MARGIN_THRESHOLD,
            },
            "models": models_info,
            "disclaimer": EDUCATIONAL_DISCLAIMER,
        }
        return self._model_info_cache
