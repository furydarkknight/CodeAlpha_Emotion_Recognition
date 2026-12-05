"""PyTorch model definitions reconstructed from trained SER checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Two 3x3 Conv-BatchNorm-ReLU layers followed by 2x2 max pooling."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AttentionPooling(nn.Module):
    """Learned scalar attention pooling over the sequence time axis."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.score(x), dim=1)
        return (x * weights).sum(dim=1)


def _make_head(in_dim: int, n_classes: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_dim, 64),
        nn.ReLU(inplace=True),
        nn.Dropout(dropout),
        nn.Linear(64, n_classes),
    )


class CNNEmotionNet(nn.Module):
    """3-block 2D CNN over (MFCC, delta, delta-delta) with global average pooling."""

    def __init__(self, n_classes: int = 8, dropout: float = 0.3) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            ConvBlock(3, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
        )
        self.head = _make_head(128, n_classes, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.cnn(x).mean(dim=(2, 3))
        return self.head(z)


class LSTMEmotionNet(nn.Module):
    """2-layer Bidirectional LSTM with attention pooling over MFCC sequences."""

    def __init__(
        self,
        n_classes: int = 8,
        hidden: int = 128,
        dropout: float = 0.3,
        input_size: int = 120,
    ) -> None:
        super().__init__()
        self.rnn = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.pool = AttentionPooling(hidden * 2)
        self.head = _make_head(hidden * 2, n_classes, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, C=3, F=40, T) -> (B, T, C*F=120)
        seq = x.permute(0, 3, 1, 2).flatten(2)
        out, _ = self.rnn(seq)
        return self.head(self.pool(out))


class CNNLSTMEmotionNet(nn.Module):
    """3-block 2D CNN front-end feeding a 2-layer BiLSTM with attention pooling."""

    def __init__(
        self,
        n_classes: int = 8,
        hidden: int = 128,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            ConvBlock(3, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
        )
        # 40 MFCC bins halved 3 times by MaxPool2d(2) -> 5 bins; 128 * 5 = 640 features
        self.rnn = nn.LSTM(
            input_size=640,
            hidden_size=hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.pool = AttentionPooling(hidden * 2)
        self.head = _make_head(hidden * 2, n_classes, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.cnn(x)  # (B, 128, 5, T')
        seq = z.permute(0, 3, 1, 2).flatten(2)  # (B, T', 640)
        out, _ = self.rnn(seq)
        return self.head(self.pool(out))


def build_model(arch: str, n_classes: int = 8, hidden: int = 128, dropout: float = 0.3) -> nn.Module:
    """Instantiate a model architecture by name."""
    if arch == "cnn":
        return CNNEmotionNet(n_classes=n_classes, dropout=dropout)
    if arch == "lstm":
        return LSTMEmotionNet(n_classes=n_classes, hidden=hidden, dropout=dropout)
    if arch == "cnn_lstm":
        return CNNLSTMEmotionNet(n_classes=n_classes, hidden=hidden, dropout=dropout)
    raise ValueError(f"Unsupported architecture: {arch}")


def load_checkpoint(model_path: str | Path) -> tuple[nn.Module, dict[str, Any]]:
    """Load a trusted local checkpoint and verify strict weight compatibility."""
    # weights_only=False is used ONLY for our own trusted local checkpoints because they store cfg/labels dicts.
    ckpt = torch.load(str(model_path), map_location="cpu", weights_only=False)
    arch = ckpt["arch"]
    labels = list(ckpt["labels"])
    hidden = int(ckpt.get("hidden", 128))
    dropout = float(ckpt.get("dropout", 0.3))

    model = build_model(arch=arch, n_classes=len(labels), hidden=hidden, dropout=dropout)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    meta = {
        "arch": arch,
        "labels": labels,
        "cfg": dict(ckpt["cfg"]),
        "hidden": hidden,
        "dropout": dropout,
        "n_frames": int(ckpt.get("n_frames", 130)),
        "mean": ckpt["mean"].float(),
        "std": ckpt["std"].float(),
    }
    return model, meta
