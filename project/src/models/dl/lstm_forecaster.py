from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

import numpy as np
import torch
import torch.nn as nn


def _to_1d_numpy(y: Union[np.ndarray, list, "pd.Series", "pd.DataFrame"]) -> np.ndarray:
    """Convert input to a 1D float32 NumPy array."""
    if hasattr(y, "values"):
        y = y.values

    y = np.asarray(y)

    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]

    if y.ndim != 1:
        raise ValueError(f"Expected 1D target array, got shape={y.shape}")

    return y.astype(np.float32)


@dataclass
class StandardScaler1D:
    """Simple standardization (mean/std) for 1D time series."""
    mean_: float = 0.0
    std_: float = 1.0
    eps: float = 1e-8

    def fit(self, y: np.ndarray) -> "StandardScaler1D":
        self.mean_ = float(np.mean(y))
        self.std_ = float(np.std(y))
        if self.std_ < self.eps:
            self.std_ = 1.0
        return self

    def transform(self, y: np.ndarray) -> np.ndarray:
        return (y - self.mean_) / (self.std_ + self.eps)

    def inverse_transform(self, y: np.ndarray) -> np.ndarray:
        return y * (self.std_ + self.eps) + self.mean_


class _LSTMNet(nn.Module):
    """LSTM encoder with linear head for one-step-ahead prediction."""
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class LSTMForecaster:
    """
    Univariate LSTM forecaster with fixed lookback window.

    Trained for one-step-ahead prediction and rolled out autoregressively
    to obtain multi-step forecasts.
    """

    def __init__(
        self,
        lookback: int = 60,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        lr: float = 1e-3,
        epochs: int = 20,
        batch_size: int = 64,
        weight_decay: float = 0.0,
        seed: int = 42,
        device: Optional[str] = None,
        verbose: bool = False,
    ):
        self.lookback = int(lookback)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.weight_decay = float(weight_decay)
        self.seed = int(seed)
        self.verbose = bool(verbose)

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.scaler = StandardScaler1D()
        self.net: Optional[_LSTMNet] = None
        self._last_window: Optional[np.ndarray] = None

        self.name = (
            f"lstm_lb{self.lookback}_hs{self.hidden_size}_"
            f"l{self.num_layers}_e{self.epochs}_bs{self.batch_size}"
        )

    def _set_seed(self) -> None:
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def _make_supervised(self, y_scaled: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Create supervised samples using a sliding lookback window."""
        n = len(y_scaled)
        if n <= self.lookback:
            raise ValueError(f"Need more than lookback={self.lookback} points, got n={n}")

        X = [y_scaled[i : i + self.lookback] for i in range(n - self.lookback)]
        Y = [y_scaled[i + self.lookback] for i in range(n - self.lookback)]

        return (
            np.asarray(X, dtype=np.float32),
            np.asarray(Y, dtype=np.float32),
        )

    def fit(self, y_train: Union[np.ndarray, list, "pd.Series", "pd.DataFrame"]) -> "LSTMForecaster":
        """Fit the LSTM on a univariate training series."""
        self._set_seed()

        y = _to_1d_numpy(y_train)
        self.scaler.fit(y)
        y_scaled = self.scaler.transform(y)

        X, Y = self._make_supervised(y_scaled)
        X = X[:, :, None]

        self._last_window = y_scaled[-self.lookback:].copy()

        X_t = torch.from_numpy(X)
        Y_t = torch.from_numpy(Y[:, None])

        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(X_t, Y_t),
            batch_size=self.batch_size,
            shuffle=True,
        )

        self.net = _LSTMNet(1, self.hidden_size, self.num_layers, self.dropout).to(self.device)
        optim = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.MSELoss()

        self.net.train()
        for ep in range(self.epochs):
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optim.zero_grad()
                loss_fn(self.net(xb), yb).backward()
                optim.step()

        return self

    @torch.no_grad()
    def predict(self, h: int) -> np.ndarray:
        """Autoregressive h-step-ahead forecast."""
        if self.net is None or self._last_window is None:
            raise RuntimeError("Model is not fitted yet.")

        window = self._last_window.copy().astype(np.float32)
        preds_scaled = []

        for _ in range(int(h)):
            x = torch.from_numpy(window[None, :, None]).to(self.device)
            yhat = self.net(x).cpu().numpy().item()
            preds_scaled.append(yhat)
            window = np.roll(window, -1)
            window[-1] = yhat

        return self.scaler.inverse_transform(np.asarray(preds_scaled, dtype=np.float32))
