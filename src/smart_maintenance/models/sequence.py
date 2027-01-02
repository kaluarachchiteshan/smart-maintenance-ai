"""LSTM regressor over sliding windows of normalised sensor readings.

For every cycle the network sees the last ``window`` cycles of that engine
(left-padded with the first reading for young engines), so it can learn the
shape of the degradation curve rather than hand-crafted summaries.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
from torch import nn

from smart_maintenance.models.base import RULModel


def make_windows(df: pd.DataFrame, columns: list[str], window: int) -> np.ndarray:
    """Return an array (rows, window, features) aligned with ``df``'s row order."""
    out = np.empty((len(df), window, len(columns)), dtype=np.float32)
    values = df[columns].to_numpy(dtype=np.float32)
    positions = np.arange(len(df))
    for _, idx in df.groupby("unit", sort=False).indices.items():
        idx = idx[np.argsort(df["cycle"].to_numpy()[idx])]
        unit_values = values[idx]
        padded = np.vstack([np.repeat(unit_values[:1], window - 1, axis=0), unit_values])
        strided = np.lib.stride_tricks.sliding_window_view(padded, (window, len(columns)))
        out[positions[idx]] = strided[:, 0]
    return out


class _LSTMNet(nn.Module):
    def __init__(self, n_features: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(
            n_features,
            hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


class LSTMRUL(RULModel):
    """Two-layer LSTM trained with early stopping on held-out engines."""

    name = "lstm"

    def __init__(
        self,
        features,
        rul_cap=125.0,
        window: int = 40,
        hidden: int = 64,
        layers: int = 2,
        dropout: float = 0.2,
        epochs: int = 80,
        batch_size: int = 256,
        lr: float = 1e-3,
        patience: int = 10,
        val_fraction: float = 0.15,
        random_state: int = 42,
    ):
        # Sequence models use raw (normalised) sensors only; windows are learnt.
        super().__init__([f for f in features if f.startswith("s_") and f.count("_") == 1], rul_cap)
        self.window, self.hidden, self.layers, self.dropout = (
            window,
            hidden,
            layers,
            dropout,
        )
        self.epochs, self.batch_size, self.lr, self.patience = (
            epochs,
            batch_size,
            lr,
            patience,
        )
        self.val_fraction, self.random_state = val_fraction, random_state
        self.net: _LSTMNet | None = None
        self.history: list[dict[str, float]] = []

    def _split_units(self, units: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(self.random_state)
        shuffled = rng.permutation(units)
        n_val = max(1, int(len(units) * self.val_fraction))
        return shuffled[n_val:], shuffled[:n_val]

    def fit(self, train: pd.DataFrame, target: str = "rul") -> LSTMRUL:
        torch.manual_seed(self.random_state)
        train_units, val_units = self._split_units(train["unit"].unique())
        parts = {}
        for name, units in (("train", train_units), ("val", val_units)):
            sub = train[train["unit"].isin(units)]
            x = torch.from_numpy(make_windows(sub, self.features, self.window))
            y = torch.from_numpy(sub[target].to_numpy(np.float32) / self.rul_cap)
            parts[name] = (x, y)
        self.net = _LSTMNet(len(self.features), self.hidden, self.layers, self.dropout)
        optimiser = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, factor=0.5, patience=3)
        loss_fn = nn.MSELoss()
        best, best_state, stale = float("inf"), None, 0
        x_train, y_train = parts["train"]
        generator = torch.Generator().manual_seed(self.random_state)
        for epoch in range(self.epochs):
            self.net.train()
            order = torch.randperm(len(x_train), generator=generator)
            for start in range(0, len(order), self.batch_size):
                batch = order[start : start + self.batch_size]
                optimiser.zero_grad()
                loss = loss_fn(self.net(x_train[batch]), y_train[batch])
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                optimiser.step()
            val_rmse = self._rmse(*parts["val"])
            scheduler.step(val_rmse)
            self.history.append({"epoch": epoch + 1, "val_rmse": val_rmse})
            if val_rmse < best - 1e-4:
                best, best_state, stale = (
                    val_rmse,
                    copy.deepcopy(self.net.state_dict()),
                    0,
                )
            else:
                stale += 1
                if stale >= self.patience:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def _rmse(self, x: torch.Tensor, y: torch.Tensor) -> float:
        self.net.eval()
        pred = torch.cat([self.net(x[i : i + 4096]) for i in range(0, len(x), 4096)])
        return float(torch.sqrt(torch.mean((pred - y) ** 2)) * self.rul_cap)

    @torch.no_grad()
    def _predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.net is None:
            raise RuntimeError("LSTMRUL must be fitted first")
        self.net.eval()
        x = torch.from_numpy(make_windows(df, self.features, self.window))
        pred = torch.cat([self.net(x[i : i + 4096]) for i in range(0, len(x), 4096)])
        return pred.numpy() * self.rul_cap
