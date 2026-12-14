"""Incremental mean/std scaler with EMA state (continual, cross-day).

State is kept for every feature column handed to ``fit_initial`` (in the
daily lifelong runner: all 29 base_statistics features, not only the
selected subset), so a feature-set change never needs re-initialisation
from zero: the incoming feature's statistics have been tracked on the
confirmed-nominal stream all along.

Update rule (daily batch of confirmed-nominal windows, batch mean m_b and
population variance v_b), time constant tau in days:

    a     = 1 - exp(-1/tau)
    delta = m_b - mean
    mean <- mean + a * delta
    var  <- (1-a) * var + a * v_b + a * (1-a) * delta**2

Welford infinite-history accumulation is deliberately not used: its 1/n
weight freezes the scaler after years. The EMA keeps an explicit,
declared adaptation timescale. ``mode="frozen"`` computes mean/std once
from the warm-up nominals and never updates (scientific control arm).
"""
from __future__ import annotations

import numpy as np


class IncrementalMeanStdScaler:
    def __init__(self, tau_days: float = 60.0, mode: str = "incremental",
                 eps: float = 1e-12, std_floor: float = 1e-8):
        if mode not in ("incremental", "frozen"):
            raise ValueError(f"unknown scaler mode {mode!r}")
        if tau_days <= 0:
            raise ValueError("tau_days must be positive")
        self.tau_days = float(tau_days)
        self.mode = mode
        self.eps = float(eps)
        self.std_floor = float(std_floor)
        self.mean_ = None
        self.var_ = None
        self.n_updates_ = 0

    @property
    def alpha(self) -> float:
        return 1.0 - np.exp(-1.0 / self.tau_days)

    @property
    def std_(self) -> np.ndarray:
        return np.maximum(np.sqrt(self.var_ + self.eps), self.std_floor)

    def fit_initial(self, X_nominal: np.ndarray) -> "IncrementalMeanStdScaler":
        X = np.asarray(X_nominal, dtype=np.float64)
        if X.ndim != 2 or len(X) == 0:
            raise ValueError("fit_initial needs a non-empty 2D nominal batch")
        self.mean_ = X.mean(axis=0)
        self.var_ = X.var(axis=0)
        self.n_updates_ = 0
        return self

    def update(self, X_nominal: np.ndarray) -> bool:
        """EMA-update from one day of confirmed-nominal windows.

        Returns True if the state changed. Frozen mode and empty batches
        are no-ops. Callers must gate on operator labels: never update on
        predictions.
        """
        if self.mode == "frozen" or X_nominal is None or len(X_nominal) == 0:
            return False
        if self.mean_ is None:
            raise ValueError("scaler must be fit_initial before update")
        X = np.asarray(X_nominal, dtype=np.float64)
        a = self.alpha
        m_b = X.mean(axis=0)
        v_b = X.var(axis=0)
        delta = m_b - self.mean_
        self.mean_ = self.mean_ + a * delta
        self.var_ = (1.0 - a) * self.var_ + a * v_b + a * (1.0 - a) * delta ** 2
        self.n_updates_ += 1
        return True

    def transform(self, X: np.ndarray, columns=None) -> np.ndarray:
        """Scale columns of X; ``columns`` selects state entries if X is
        already a column subset of the full feature space."""
        X = np.asarray(X, dtype=np.float64)
        if columns is None:
            mean, std = self.mean_, self.std_
        else:
            idx = np.asarray(columns, dtype=int)
            mean, std = self.mean_[idx], self.std_[idx]
        return (X - mean) / std

    def state_dict(self) -> dict:
        return dict(mode=self.mode, tau_days=self.tau_days,
                    mean=self.mean_.tolist(), var=self.var_.tolist(),
                    n_updates=self.n_updates_)
