from __future__ import annotations
"""DPMM Detector module."""
import argparse
import copy
import io
import math
import time
from typing import Optional

import numpy as np
import torch as th
from torch import optim
from torch_dpmm.models import (  # type: ignore # pylint: disable=import-error
    DiagonalGaussianDPMM,
    FullGaussianDPMM,
    IsotropicGaussianDPMM,
    UnitGaussianDPMM,
)
from tqdm import tqdm  # type: ignore

from .base import BaseClassifier


def get_dpmm_argparser():
    """Get DPMM argument parser."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-clusters", type=int, default=100)
    parser.add_argument("--num-iterations", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--alpha-dp", type=float, default=1.0)
    parser.add_argument("--var-prior", type=float, default=1.0)
    parser.add_argument("--var-prior-strength", type=float, default=1.0)
    parser.add_argument("--mu-prior-strength", type=float, default=0.001)
    parser.add_argument("--quantile", type=float, default=0.05)
    return parser


from typing import Optional, Any

class DPMM(BaseClassifier):
    """DPMM model that returns continuous anomaly scores."""

    # pylint: disable=too-many-instance-attributes
    def __init__(
        self,
        mode: str = "likelihood_threshold",
        model_type: str = "full",
        n_clusters: int = 100,
        num_iterations: int = 500,
        lr: float = 0.8,
        alpha_dp: float = 0.05,
        var_prior: float = 3.0,
        var_prior_strength: float = 3.0,
        mu_prior_strength: float = 0.001,
        quantile: float = 0.0001,
        device: Optional[str] = None,
        return_likelihood: bool = False,
        early_stopping_patience: int = 5,
        early_stopping_tolerance: float = 1e-4,
        partial_rho: float = 1.0,
        partial_forgetting: float = 0.99,
        partial_steps: int = 1,
        callback_handler: Optional[Any] = None,
        **kwargs
    ):
        # pylint: disable=too-many-arguments, too-many-positional-arguments
        assert mode in ["likelihood_threshold", "cluster_labels"]
        super().__init__(callback_handler=callback_handler, **kwargs)
        self.mode = mode
        self.model_type = model_type
        self.n_clusters = int(n_clusters)
        self.num_iterations = int(num_iterations)
        self.lr = float(lr)
        self.alpha_dp = float(alpha_dp)
        self.var_prior = float(var_prior)
        self.var_prior_strength = float(var_prior_strength)
        self.mu_prior_strength = float(mu_prior_strength)
        self.quantile = float(quantile)
        self.early_stopping_patience = int(early_stopping_patience)
        self.early_stopping_tolerance = float(early_stopping_tolerance)

        # Incremental (continual) update defaults; unused by fit()/predict(),
        # which keep their historical batch behaviour bit-for-bit.
        self.partial_rho = float(partial_rho)
        self.partial_forgetting = float(partial_forgetting)
        self.partial_steps = int(partial_steps)
        self.partial_fit_log_: list = []
        self._partial_update_count = 0
        self._original_prior_eta = None
        self._feature_dim = None

        self.dpmm_model = None
        self.likelihood_threshold: Optional[th.Tensor] = None
        self.anomaly_cluster_labels: Optional[th.Tensor] = None
        self.return_likelihood = return_likelihood
        self.epochs_count = 0

        if device:
            self.device = th.device(device)
        elif th.cuda.is_available():
            self.device = th.device("cuda")
        else:
            self.device = th.device("cpu")

    def __call__(
        self, input_data: np.ndarray, y_true: Optional[np.ndarray] = None, **kwargs
    ) -> np.ndarray:
        return self.predict(input_data)

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None, results: Optional[Dict[str, Any]] = None, **kwargs) -> None:  # pylint: disable=invalid-name
        """Fit the DPMM model.

        In 'cluster_labels' mode, requires y to derive cluster labels.
        """
        with self._callback_context("classifier_fit", results):
            if self.mode == "cluster_labels" and y is None:
                raise ValueError(
                    "In 'cluster_labels' mode, 'y' (0/1) is required to label clusters."
                )

            if self.mode == "likelihood_threshold" and (y is not None):
                X = X[y == 0]

            x_t = th.as_tensor(X, dtype=th.float32, device=self.device)
            y_t = (
                None if y is None else th.as_tensor(y, dtype=th.float32, device=self.device)
            )

            d_dim = x_t.shape[1]
            self.dpmm_model = self._init_model(d_dim).to(self.device)
            if self.dpmm_model is None:
                raise RuntimeError("Failed to initialize DPMM model")
            # A batch refit starts a new continual state.  Resetting these
            # bookkeeping fields does not touch the historical numerical path.
            self._original_prior_eta = None
            self._partial_update_count = 0
            self.partial_fit_log_ = []
            self._feature_dim = int(d_dim)

            self.dpmm_model.train()
            self.dpmm_model.init_var_params(x_t)

            optimizer = optim.SGD(self.dpmm_model.parameters(), lr=self.lr)
            best_loss = float("inf")
            patience = 0

            pbar = tqdm(
                range(self.num_iterations),
                desc=f"Fitting {self.model_type} DPMM",
                unit="epoch")

            for i in pbar:
                self.epochs_count = i + 1
                optimizer.zero_grad()
                _, elbo_loss, _ = self.dpmm_model(x_t)
                elbo_loss.backward()
                optimizer.step()

                new_loss = elbo_loss.detach().cpu().item()
                pbar.set_description(f"Loss: {new_loss:.4f}")
                if best_loss-new_loss > self.early_stopping_tolerance:
                    best_loss = new_loss
                    patience = 0
                else:
                    patience += 1

                if patience >= self.early_stopping_patience:
                    break

            self.dpmm_model.eval()
            with th.no_grad():
                pi_tr, _, loglike_tr = self.dpmm_model(x_t)

            if self.mode == "likelihood_threshold":
                self.likelihood_threshold = th.quantile(loglike_tr, self.quantile)

            else:
                clust_assignment = pi_tr.argmax(dim=1)
                tot = th.bincount(clust_assignment, minlength=self.n_clusters).to(self.device)
                anom = th.bincount(
                    clust_assignment, weights=y_t, minlength=self.n_clusters
                )

                perc = anom / (tot + 1e-6)
                self.anomaly_cluster_labels = (perc > 0.5) | (tot == 0)

            self.is_fitted_ = True

    # ------------------------------------------------------------------
    # Incremental continual update (added 12 Dec 2026, plan_dpmm_partial_fit.md).
    # fit()/predict() above are untouched: batch behaviour is unchanged.
    # Design follows CD-IMM (Castellana/Carta/Bacciu, PMLR 249): persistent
    # SVI state, no replay. No CD-IMM code is reused.
    # ------------------------------------------------------------------
    def _var_eta(self):
        return self.dpmm_model.mix_weights_var_eta + self.dpmm_model.emission_var_eta

    def _prior_buffers(self):
        return self.dpmm_model.mix_weights_prior_eta + self.dpmm_model.emission_prior_eta

    def _active_components(self, threshold: float = 0.01):
        weights, _ = self.dpmm_model.get_expected_params()
        return sorted(int(i) for i in th.nonzero(weights > threshold).flatten().tolist())

    def state_size_bytes(self) -> int:
        """Serialized size of the full DPMM state (var params + prior buffers)."""
        buf = io.BytesIO()
        th.save(self.dpmm_model.state_dict(), buf)
        return buf.tell()


    def state_dict(self) -> dict:
        """Return a resumable wrapper checkpoint.

        Unlike ``dpmm_model.state_dict()`` alone, this preserves the
        *original* prior separately from the prior buffers (which
        ``partial_fit`` rewrites as a discounted posterior), together with
        the update counter, threshold and hyperparameters needed to resume
        continual updates identically.
        """
        if self.dpmm_model is None:
            raise RuntimeError("Model not fitted. Call fit() or partial_fit() first.")
        return {
            "format_version": 1,
            "model_state_dict": {k: v.detach().clone() for k, v in self.dpmm_model.state_dict().items()},
            "original_prior_eta": None if self._original_prior_eta is None else [v.detach().clone() for v in self._original_prior_eta],
            "partial_update_count": int(self._partial_update_count),
            "partial_fit_log": copy.deepcopy(self.partial_fit_log_),
            "likelihood_threshold": None if self.likelihood_threshold is None else self.likelihood_threshold.detach().clone(),
            "anomaly_cluster_labels": None if self.anomaly_cluster_labels is None else self.anomaly_cluster_labels.detach().clone(),
            "feature_dim": self._feature_dim if self._feature_dim is not None else getattr(self.dpmm_model, "D", None),
            "is_fitted": bool(getattr(self, "is_fitted_", False)),
            "epochs_count": int(self.epochs_count),
            "hyperparameters": {
                "mode": self.mode, "model_type": self.model_type,
                "n_clusters": self.n_clusters, "num_iterations": self.num_iterations,
                "lr": self.lr, "alpha_dp": self.alpha_dp,
                "var_prior": self.var_prior, "var_prior_strength": self.var_prior_strength,
                "mu_prior_strength": self.mu_prior_strength, "quantile": self.quantile,
                "return_likelihood": self.return_likelihood,
                "early_stopping_patience": self.early_stopping_patience,
                "early_stopping_tolerance": self.early_stopping_tolerance,
                "partial_rho": self.partial_rho,
                "partial_forgetting": self.partial_forgetting,
                "partial_steps": self.partial_steps,
            },
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore a checkpoint produced by :meth:`state_dict`."""
        if not isinstance(state, dict) or state.get("format_version") != 1:
            raise ValueError("unsupported DPMM checkpoint format")
        hp = state.get("hyperparameters") or {}
        for key, value in hp.items():
            if hasattr(self, key):
                setattr(self, key, value)
        feature_dim = state.get("feature_dim")
        if feature_dim is None:
            raise ValueError("checkpoint has no feature_dim")
        self._feature_dim = int(feature_dim)
        self.dpmm_model = self._init_model(self._feature_dim).to(self.device)
        self.dpmm_model.load_state_dict(state["model_state_dict"])
        self.dpmm_model.eval()
        original = state.get("original_prior_eta")
        self._original_prior_eta = None if original is None else [v.detach().clone().to(self.device) for v in original]
        self._partial_update_count = int(state.get("partial_update_count", 0))
        self.partial_fit_log_ = copy.deepcopy(state.get("partial_fit_log", []))
        threshold = state.get("likelihood_threshold")
        self.likelihood_threshold = None if threshold is None else threshold.detach().clone().to(self.device)
        labels = state.get("anomaly_cluster_labels")
        self.anomaly_cluster_labels = None if labels is None else labels.detach().clone().to(self.device)
        self.epochs_count = int(state.get("epochs_count", 0))
        self.is_fitted_ = bool(state.get("is_fitted", True))

    @staticmethod
    def _validate_partial_params(rho, lam, n_steps, hoffman_kappa, hoffman_tau0):
        if isinstance(n_steps, bool) or int(n_steps) != n_steps or int(n_steps) < 1:
            raise ValueError(f"n_steps must be an integer >= 1, got {n_steps!r}")
        if not math.isfinite(rho) or not 0.0 < rho <= 1.0:
            raise ValueError(f"rho must be finite and in (0,1], got {rho}")
        if not math.isfinite(lam) or not 0.0 <= lam <= 1.0:
            raise ValueError(f"forgetting lambda must be finite and in [0,1], got {lam}")
        if hoffman_kappa is not None:
            if not math.isfinite(hoffman_kappa) or not 0.5 < hoffman_kappa <= 1.0:
                raise ValueError(f"hoffman_kappa must be finite and in (0.5,1], got {hoffman_kappa}")
            if not math.isfinite(hoffman_tau0) or hoffman_tau0 < 1.0:
                raise ValueError(f"hoffman_tau0 must be finite and >= 1, got {hoffman_tau0}")
        return int(n_steps)

    def _validate_partial_input(self, X, y):
        try:
            X_arr = np.asarray(X, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("X must be a numeric 2D array") from exc
        if X_arr.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X_arr.shape}")
        if X_arr.shape[1] == 0:
            raise ValueError("X must have at least one feature")
        if not np.isfinite(X_arr).all():
            raise ValueError("X contains NaN or Inf; refusing to mutate DPMM state")
        expected_dim = self._feature_dim
        if expected_dim is None and self.dpmm_model is not None:
            expected_dim = getattr(self.dpmm_model, "D", None)
        if expected_dim is not None and X_arr.shape[1] != int(expected_dim):
            raise ValueError(f"X feature dimension {X_arr.shape[1]} != model dimension {int(expected_dim)}")
        y_arr = None
        if y is not None:
            try:
                y_arr = np.asarray(y).reshape(-1)
            except (TypeError, ValueError) as exc:
                raise ValueError("y must be a 1D label array") from exc
            if len(y_arr) != len(X_arr):
                raise ValueError(f"y length {len(y_arr)} != X length {len(X_arr)}")
            if y_arr.dtype.kind in "fc" and not np.isfinite(y_arr).all():
                raise ValueError("y contains NaN or Inf")
        return X_arr, y_arr

    def partial_fit(self, X: np.ndarray, y: Optional[np.ndarray] = None,
                    rho: Optional[float] = None,
                    forgetting: Optional[float] = None,
                    n_steps: Optional[int] = None,
                    hoffman_kappa: Optional[float] = None,
                    hoffman_tau0: float = 1.0,
                    update_threshold: bool = False) -> dict:
        """One incremental SVI update on a new (nominal) batch.

        The model object persists across calls. Before the step the prior
        buffers are rewritten as a discounted posterior,
        ``prior <- lambda * eta_yesterday + (1 - lambda) * prior_original``
        (interpolation in natural parameters), then ``n_steps`` SGD steps
        with lr ``rho`` run on the new batch only. torch-dpmm's natural
        gradient is ``eta - (prior + suff_stats)``, so one step gives
        ``eta <- (1-rho)*eta + rho*(prior_buffer + suff_stats)``; with
        ``lambda=1, rho=1`` this is exact sequential Bayes at fixed
        responsibilities: ``eta <- eta_yesterday + suff_stats``.

        If no model exists yet, one is created and ``init_var_params(X)``
        breaks symmetry (k-means++ means, as in batch fit / CD-IMM
        commissioning); the first update then starts from that init.
        In likelihood mode with ``y`` given, only ``y == 0`` rows update,
        mirroring fit(). Returns (and appends) a per-update log dict.

        Parameter interaction: rho<1 also slows effective forgetting
        (factor ``1-rho*(1-lambda)`` per update); a Hoffman schedule
        overrides rho and rho->0 eventually freezes adaptation for any
        lambda.  The internal likelihood threshold is preserved unless
        ``update_threshold=True`` explicitly requests recalibrating it on
        this batch alone.  ``cluster_labels`` mode is not supported here.
        """
        t0 = time.time()
        if self.mode == "cluster_labels":
            raise ValueError("partial_fit supports likelihood_threshold mode only; "
                             "cluster_labels would require relabelling clusters")
        rho = self.partial_rho if rho is None else float(rho)
        lam = self.partial_forgetting if forgetting is None else float(forgetting)
        raw_steps = self.partial_steps if n_steps is None else n_steps
        kappa = None if hoffman_kappa is None else float(hoffman_kappa)
        tau0 = float(hoffman_tau0)
        n_steps = self._validate_partial_params(rho, lam, raw_steps, kappa, tau0)
        X, y_arr = self._validate_partial_input(X, y)
        if y_arr is not None:
            X = X[y_arr == 0]
        if len(X) == 0:
            log = dict(update=self._partial_update_count, n_samples=0, skipped=True)
            self.partial_fit_log_.append(log)
            return log
        x_t = th.as_tensor(X, dtype=th.float32, device=self.device)

        if self.dpmm_model is None:
            self.dpmm_model = self._init_model(x_t.shape[1]).to(self.device)
            self.dpmm_model.init_var_params(x_t)
            self._original_prior_eta = None
            self._feature_dim = int(x_t.shape[1])
        if self._original_prior_eta is None:
            # fit() never writes the prior buffers, so on first partial_fit
            # they still hold the original prior even after a batch fit.
            self._original_prior_eta = [b.detach().clone() for b in self._prior_buffers()]

        active_before = self._active_components()
        if kappa is not None:
            rho = float((tau0 + self._partial_update_count) ** (-kappa))

        with th.no_grad():
            for buf, eta, prior0 in zip(self._prior_buffers(), self._var_eta(),
                                        self._original_prior_eta):
                buf.copy_(lam * eta.detach() + (1.0 - lam) * prior0)

        self.dpmm_model.train()
        optimizer = optim.SGD(self.dpmm_model.parameters(), lr=rho)
        loss_val = None
        for _ in range(n_steps):
            optimizer.zero_grad()
            _, elbo_loss, _ = self.dpmm_model(x_t)
            elbo_loss.backward()
            optimizer.step()
            loss_val = float(elbo_loss.detach().cpu().item())
        self.dpmm_model.eval()

        with th.no_grad():
            _, _, loglike = self.dpmm_model(x_t)
        if update_threshold:
            self.likelihood_threshold = th.quantile(loglike, self.quantile)
        active_after = self._active_components()
        self._partial_update_count += 1
        self.is_fitted_ = True
        log = dict(
            update=self._partial_update_count, n_samples=int(len(X)),
            rho=rho, forgetting=lam, n_steps=n_steps,
            hoffman_kappa=kappa, hoffman_tau0=tau0 if kappa is not None else None, loss=loss_val,
            active_before=active_before, active_after=active_after,
            born_components=sorted(set(active_after) - set(active_before)),
            state_bytes=self.state_size_bytes(),
            update_time_s=time.time() - t0,
        )
        self.partial_fit_log_.append(log)
        return log

    def predict(self, X: np.ndarray, results: Optional[Dict[str, Any]] = None, **kwargs) -> np.ndarray:  # pylint: disable=invalid-name, unused-argument
        """Predict anomaly labels for each point using the fitted model."""
        with self._callback_context("classifier_predict", results):
            if self.dpmm_model is None:
                raise RuntimeError("Model not fitted. Call fit() first.")

            x_t = th.as_tensor(X, dtype=th.float32, device=self.device)
            self.dpmm_model.eval()
            with th.no_grad():
                pi_te, _, loglike_te = self.dpmm_model(x_t)

            if self.mode == "likelihood_threshold":
                if self.likelihood_threshold is None:
                    raise RuntimeError(
                        "likelihood_threshold not set. Fit with 'likelihood_threshold' first."
                    )
                if self.return_likelihood:
                    return -loglike_te.detach().to("cpu").numpy()
                else:
                    y_pred = loglike_te < self.likelihood_threshold

            else:
                if self.anomaly_cluster_labels is None:
                    raise RuntimeError(
                        "Cluster labels not set. Fit with 'cluster_labels' first."
                    )
                cl = pi_te.argmax(dim=1)
                is_anom = self.anomaly_cluster_labels.to(self.device)
                y_pred = is_anom[cl]

            return y_pred.detach().to("cpu").numpy().astype(bool)

    def _init_model(self, d_dim: int):
        if self.model_type == "full":
            return FullGaussianDPMM(
                self.n_clusters,
                d_dim,
                self.alpha_dp,
                mu_prior=0,
                mu_prior_strength=self.mu_prior_strength,
                var_prior=self.var_prior,
                var_prior_strength=self.var_prior_strength,
            )
        if self.model_type == "diagonal":
            return DiagonalGaussianDPMM(
                self.n_clusters,
                d_dim,
                self.alpha_dp,
                mu_prior=0,
                mu_prior_strength=self.mu_prior_strength,
                var_prior=self.var_prior,
                var_prior_strength=self.var_prior_strength,
            )
        if self.model_type in ["single", "isotropic"]:
            return IsotropicGaussianDPMM(
                self.n_clusters,
                d_dim,
                self.alpha_dp,
                mu_prior=0,
                mu_prior_strength=self.mu_prior_strength,
                var_prior=self.var_prior,
                var_prior_strength=self.var_prior_strength,
            )
        if self.model_type == "unit":
            return UnitGaussianDPMM(
                self.n_clusters,
                d_dim,
                self.alpha_dp,
                mu_prior=0,
                mu_prior_strength=self.mu_prior_strength,
            )
        raise ValueError(f"Invalid model_type: {self.model_type}")

    def detect_anomalies(self, X, y_true=None, **kwargs):  # pylint: disable=invalid-name, unused-argument
        """Detect anomalies in the input data."""
        return self.predict(X)


class DPMMDetector:
    """Converts continuous DPMM scores to binary anomaly predictions.

    Wraps a fitted :class:`DPMM` instance and applies the appropriate
    thresholding logic depending on its mode.

    Args:
        dpmm (DPMM): A fitted DPMM model.
    """

    def __init__(self, dpmm: DPMM):
        self.dpmm = dpmm

    def detect(self, scores: np.ndarray) -> np.ndarray:
        """Apply threshold to continuous scores and return binary labels.

        Since ``DPMM.predict()`` now returns normalized scores in [0, 1]
        for both modes, we simply threshold at 0.5.

        Args:
            scores (np.ndarray): Continuous anomaly scores from ``DPMM.predict()``.

        Returns:
            np.ndarray: Binary anomaly labels (1 = anomaly, 0 = normal).
        """
        return (scores > 0.5).astype(int)
