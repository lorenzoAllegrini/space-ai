"""Online spherical GMM via discounted sufficient statistics.

Fair continual counterpart to DPMM Unit: same spherical geometry, persistent
state, delayed-label partial_fit, exponential forgetting. Batch ``fit`` is
initialised with sklearn GaussianMixture(covariance_type="spherical") so the
commissioning model matches the existing batch GMM; sufficient statistics are
then set to Nk = weight*N (declared convention), after which updates are
online-EM: E-step with current parameters, discounted M-step

    stats_t = [1 - rho*(1-lambda)] * stats_{t-1} + rho * S_t

mirroring the DPMM partial_fit recurrence (rho=1: lambda*stats + S_t).
No replay is required. This is online EM (Cappe & Moulines), not sklearn
warm_start refitting.
"""
from __future__ import annotations
import copy, io, pickle, time
import numpy as np
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture


class OnlineSphericalGMM:
    def __init__(self, n_components=10, reg_covar=1e-6, max_iter=200,
                 n_init=1, random_state=42):
        if int(n_components) < 1:
            raise ValueError("n_components must be >= 1")
        if not np.isfinite(reg_covar) or reg_covar <= 0:
            raise ValueError("reg_covar must be positive finite")
        self.n_components = int(n_components)
        self.covariance_type = "spherical"
        self.reg_covar = float(reg_covar)
        self.max_iter = int(max_iter); self.n_init = int(n_init)
        self.random_state = random_state
        self._reset_state()

    def _reset_state(self):
        self.weights_ = self.means_ = self.covariances_ = None
        self._Nk = self._Sx = self._Qx = None
        self.n_features_in_ = None
        self._update_count = 0
        self.partial_fit_log_ = []
        self.is_fitted_ = False

    @staticmethod
    def _validate_X(X, n_features=None):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X.shape}")
        if len(X) == 0:
            raise ValueError("X must contain at least one sample")
        if n_features is not None and X.shape[1] != n_features:
            raise ValueError(f"X has {X.shape[1]} features, expected {n_features}")
        if not np.isfinite(X).all():
            raise ValueError("X contains NaN/Inf; state not mutated")
        return X

    def _derive_params(self):
        Nk = np.maximum(self._Nk, 1e-12)
        self.weights_ = Nk / Nk.sum()
        self.means_ = self._Sx / Nk[:, None]
        D = self.n_features_in_
        var = (self._Qx / Nk - np.sum(self.means_**2, axis=1)) / D
        self.covariances_ = np.maximum(var, self.reg_covar)

    def fit(self, X, y=None):
        X = self._validate_X(X)
        if y is not None:
            y = np.asarray(y).flatten()
            if len(y) != len(X):
                raise ValueError("y length does not match X")
            X = X[y == 0]
            if len(X) == 0:
                raise ValueError("no nominal samples to fit")
        self._reset_state()
        k = min(self.n_components, len(X))
        gm = GaussianMixture(n_components=k, covariance_type="spherical",
                             reg_covar=self.reg_covar, max_iter=self.max_iter,
                             n_init=self.n_init, random_state=self.random_state)
        gm.fit(X)
        self.n_features_in_ = X.shape[1]
        self._Nk = gm.weights_ * len(X)
        self._Sx = self._Nk[:, None] * gm.means_
        self._Qx = self._Nk * (X.shape[1] * gm.covariances_ +
                                np.sum(gm.means_**2, axis=1))
        self._derive_params()
        self.is_fitted_ = True
        return self

    def _log_resp(self, X):
        D = X.shape[1]
        # ||x-mu||^2
        d2 = (np.sum(X**2, 1)[:, None] - 2 * X @ self.means_.T +
              np.sum(self.means_**2, 1)[None, :])
        logp = (-0.5 * D * np.log(2 * np.pi * self.covariances_)[None, :]
                - 0.5 * d2 / self.covariances_[None, :]
                + np.log(np.maximum(self.weights_, 1e-300))[None, :])
        lse = logsumexp(logp, axis=1)
        return logp - lse[:, None], lse

    def score_samples(self, X):
        if not self.is_fitted_:
            raise ValueError("OnlineSphericalGMM is not fitted")
        X = self._validate_X(X, self.n_features_in_)
        return self._log_resp(X)[1]

    def predict(self, X):
        return np.argmax(self._log_resp(self._validate_X(X, self.n_features_in_))[0], axis=1)

    def partial_fit(self, X, y=None, rho=1.0, forgetting=0.99, n_steps=1,
                    hoffman_kappa=None, hoffman_tau0=1.0):
        # Validate everything before mutating state.
        X = self._validate_X(X, self.n_features_in_)
        if y is not None:
            y = np.asarray(y).flatten()
            if len(y) != len(X):
                raise ValueError("y length does not match X")
            X = X[y == 0]
            if len(X) == 0:
                raise ValueError("no nominal samples in partial_fit")
        if int(n_steps) < 1:
            raise ValueError("n_steps must be >= 1")
        if not (0 < rho <= 1):
            raise ValueError("rho must be in (0,1]")
        if not (0 <= forgetting <= 1):
            raise ValueError("forgetting must be in [0,1]")
        if hoffman_kappa is not None:
            if not (0.5 < hoffman_kappa <= 1):
                raise ValueError("hoffman_kappa must be in (0.5,1]")
            if hoffman_tau0 < 1:
                raise ValueError("hoffman_tau0 must be >= 1")
        if not self.is_fitted_:
            self.fit(X)
            log = dict(update=self._update_count, event="initial_batch_fit",
                       n_samples=int(len(X)), state_bytes=self.state_size_bytes(),
                       update_time_s=0.0)
            self.partial_fit_log_.append(log)
            return log
        t0 = time.time()
        rho_eff = float(rho)
        if hoffman_kappa is not None:
            rho_eff = float((hoffman_tau0 + self._update_count) ** (-hoffman_kappa))
            rho_eff = min(max(rho_eff, 0.0), 1.0)
        active_before = set(np.where(self.weights_ > 0.01)[0].tolist())
        decay = 1.0 - rho_eff * (1.0 - forgetting)
        base_Nk, base_Sx, base_Qx = decay*self._Nk, decay*self._Sx, decay*self._Qx
        for _ in range(int(n_steps)):
            logr, _ = self._log_resp(X)
            r = np.exp(logr)
            Nk_new = r.sum(0); Sx_new = r.T @ X
            Qx_new = r.T @ np.sum(X**2, axis=1)
            self._Nk = base_Nk + rho_eff * Nk_new
            self._Sx = base_Sx + rho_eff * Sx_new
            self._Qx = base_Qx + rho_eff * Qx_new
            self._derive_params()
        self._update_count += 1
        active_after = set(np.where(self.weights_ > 0.01)[0].tolist())
        log = dict(update=self._update_count, n_samples=int(len(X)),
                   rho=rho_eff, forgetting=float(forgetting),
                   n_steps=int(n_steps),
                   active_components_before=len(active_before),
                   active_components_after=len(active_after),
                   born_components=sorted(active_after - active_before),
                   weights=self.weights_.tolist(),
                   state_bytes=self.state_size_bytes(),
                   update_time_s=time.time() - t0)
        self.partial_fit_log_.append(log)
        return log

    def state_size_bytes(self):
        if not self.is_fitted_:
            return 0
        return int(sum(a.nbytes for a in
                       (self._Nk, self._Sx, self._Qx, self.weights_,
                        self.means_, self.covariances_)))

    def state_dict(self):
        return dict(n_components=self.n_components, reg_covar=self.reg_covar,
                    max_iter=self.max_iter, n_init=self.n_init,
                    random_state=self.random_state,
                    n_features_in_=self.n_features_in_,
                    Nk=copy.deepcopy(self._Nk), Sx=copy.deepcopy(self._Sx),
                    Qx=copy.deepcopy(self._Qx),
                    update_count=self._update_count,
                    partial_fit_log=copy.deepcopy(self.partial_fit_log_),
                    is_fitted=self.is_fitted_)

    def load_state_dict(self, state):
        self.n_components = state["n_components"]; self.reg_covar = state["reg_covar"]
        self.max_iter = state["max_iter"]; self.n_init = state["n_init"]
        self.random_state = state["random_state"]
        self.n_features_in_ = state["n_features_in_"]
        self._Nk = copy.deepcopy(state["Nk"]); self._Sx = copy.deepcopy(state["Sx"])
        self._Qx = copy.deepcopy(state["Qx"])
        self._update_count = state["update_count"]
        self.partial_fit_log_ = copy.deepcopy(state["partial_fit_log"])
        self.is_fitted_ = state["is_fitted"]
        if self.is_fitted_:
            self._derive_params()
        return self
