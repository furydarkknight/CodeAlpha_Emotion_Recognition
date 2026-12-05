"""Model loading and forward-pass sanity tests."""

from pathlib import Path

import numpy as np
import torch

from ser.models import load_checkpoint

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def test_all_checkpoints_load_strict_and_predict_valid_probs():
    rng = np.random.default_rng(42)
    x_raw = rng.standard_normal((1, 3, 40, 130)).astype(np.float32)

    for arch in ("cnn", "lstm", "cnn_lstm"):
        ckpt_path = MODELS_DIR / f"{arch}.pt"
        assert ckpt_path.exists(), f"Missing checkpoint {ckpt_path}"

        model, meta = load_checkpoint(ckpt_path)
        assert meta["arch"] == arch
        assert len(meta["labels"]) == 8
        assert tuple(meta["mean"].shape) == (1, 3, 40, 1)
        assert tuple(meta["std"].shape) == (1, 3, 40, 1)

        x_norm = (torch.from_numpy(x_raw) - meta["mean"]) / meta["std"]
        with torch.inference_mode():
            logits = model(x_norm)
            probs = torch.softmax(logits, dim=-1)

        assert logits.shape == (1, 8)
        assert probs.shape == (1, 8)
        assert torch.isfinite(probs).all()
        assert abs(float(probs.sum().item()) - 1.0) < 1e-5
