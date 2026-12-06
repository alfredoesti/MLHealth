"""1D convolutional network on binned spectra with an sklearn-style interface.

Why: convolutions learn local peak patterns that are (approximately) equivariant to
small m/z shifts, which matters when spectra come from other instruments or years
(RQ-c). Per-bin standardisation is fitted on the training data only.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class _Net(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dropout: float):
        super().__init__()
        c = channels
        pad = kernel_size // 2
        self.features = nn.Sequential(
            nn.Conv1d(1, c, kernel_size, stride=2, padding=pad),
            nn.BatchNorm1d(c),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Conv1d(c, 2 * c, kernel_size, padding=pad),
            nn.BatchNorm1d(2 * c),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Conv1d(2 * c, 2 * c, kernel_size, padding=pad),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(16),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(32 * c, 1))

    def forward(self, x):
        return self.head(self.features(x.unsqueeze(1))).squeeze(1)


class CNN1DClassifier:
    """Binary 1D-CNN. Early stopping on a seeded 10 % split of the training data."""

    def __init__(
        self,
        channels: int = 8,
        kernel_size: int = 9,
        dropout: float = 0.3,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 64,
        max_epochs: int = 30,
        patience: int = 4,
        random_state: int = 0,
    ):
        self.channels = channels
        self.kernel_size = kernel_size
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.random_state = random_state

    def _prep(self, X):
        return torch.as_tensor((np.asarray(X, dtype=np.float32) - self.mean_) / self.std_)

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        rng = np.random.default_rng(self.random_state)
        torch.manual_seed(self.random_state)
        idx = rng.permutation(len(y))
        n_es = max(1, len(y) // 10)
        es, tr = idx[:n_es], idx[n_es:]
        self.mean_ = X[tr].mean(axis=0)
        self.std_ = X[tr].std(axis=0) + 1e-8
        Xt, yt = self._prep(X[tr]), torch.as_tensor(y[tr])
        Xe, ye = self._prep(X[es]), torch.as_tensor(y[es])
        self.net_ = _Net(int(self.channels), int(self.kernel_size), float(self.dropout))
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.BCEWithLogitsLoss()
        best, best_state, bad = np.inf, None, 0
        for _ in range(int(self.max_epochs)):
            self.net_.train()
            perm = torch.as_tensor(rng.permutation(len(yt)))
            for b in range(0, len(perm), int(self.batch_size)):
                bi = perm[b : b + int(self.batch_size)]
                if len(bi) < 2:
                    continue
                opt.zero_grad()
                loss = loss_fn(self.net_(Xt[bi]), yt[bi])
                loss.backward()
                opt.step()
            self.net_.eval()
            with torch.no_grad():
                val = float(loss_fn(self.net_(Xe), ye))
            if val < best - 1e-4:
                best, bad = val, 0
                best_state = {k: v.clone() for k, v in self.net_.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            self.net_.load_state_dict(best_state)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        self.net_.eval()
        with torch.no_grad():
            p = torch.sigmoid(self.net_(self._prep(X))).numpy()
        return np.column_stack([1 - p, p])
