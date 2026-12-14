"""Model creators module."""
import torch

from spaceai.models.detectors.telemanom import Telemanom
from spaceai.models.predictors import ESN, LSTM
from sklearn.dummy import DummyClassifier  # type: ignore
from sklearn.linear_model import RidgeClassifier  # type: ignore
from sklearn.pipeline import Pipeline  # type: ignore
from sklearn.preprocessing import RobustScaler  # type: ignore
from sklearn.svm import OneClassSVM  # type: ignore
from xgboost import XGBClassifier  # type: ignore
import numpy as np
import pandas as pd
from scipy.stats import iqr as scipy_iqr
from sklearn.base import BaseEstimator, TransformerMixin

from spaceai.models.predictors.sequence_model_classifier import SequenceModelClassifier

from pyod.models.iforest import IForest  # type: ignore
from pyod.models.pca import PCA as PyOD_PCA  # type: ignore
from pyod.models.knn import KNN  # type: ignore
from pyod.models.lof import LOF  # type: ignore
from pyod.models.ocsvm import OCSVM  # type: ignore
from pyod.models.ecod import ECOD  # type: ignore
from pyod.models.copod import COPOD  # type: ignore
from pyod.models.cblof import CBLOF  # type: ignore
from pyod.models.hbos import HBOS  # type: ignore

from spaceai.models.classifiers.dpmm_detector import (
    DPMM,
    get_dpmm_argparser,
)
from sklearn.mixture import GaussianMixture
from spaceai.models.classifiers.online_gmm import OnlineSphericalGMM
from sklearn.neighbors import KernelDensity
from .args import MODEL_LIST
import os
import torch.nn as nn

from .config import Config


from spaceai.models.classifiers import SklearnClassifier
from spaceai.models.utils.scalers import RollingRobustScalerWithPrior


def _pop_wrapper_params(base_params):
    """Pop wrapper/metadata parameters from base_params and return them."""
    params = base_params.copy() if base_params else {}
    wrapper_params = {
        "dynamic_scaling": params.pop("dynamic_scaling", False),
        "scaler_window": params.pop("scaler_window", 10),
        "supervised": params.pop("supervised", False),
        "return_proba": params.pop("return_proba", False),
        "return_labels": params.pop("return_labels", False),
    }
    return params, wrapper_params


def _get_scaler(wrapper_params):
    """Helper to create the appropriate scaler."""
    return (
        RollingRobustScalerWithPrior(window=wrapper_params["scaler_window"])
        if wrapper_params["dynamic_scaling"]
        else RobustScaler(with_centering=False)
    )

def get_rockad_classifier(_num_kernels):
    """Get ROCKAD classifier."""
    from spaceai.models.legacy.rockad import RockadClassifier
    return RockadClassifier(num_kernels=_num_kernels), False


def get_xgboost_classifier(base_params=None):
    """Get XGBoost classifier."""
    params, wp = _pop_wrapper_params(base_params)
    scaler = _get_scaler(wp)

    pipeline = Pipeline(
        [
            ("scaler", scaler),
            ("xgboost", SklearnClassifier(
                XGBClassifier(**params),
                supervised=True,
                return_labels=wp["return_labels"],
                return_proba=wp["return_proba"]
            )),
        ]
    )
    return SklearnClassifier(pipeline, supervised=True), True


def get_dpmm_classifier(model_type, mode, other_dpmm_args, base_params=None, scaler_mode=None):
    """Get DPMM classifier."""
    model_type = model_type if model_type is not None else "full"
    mode = mode if mode is not None else "likelihood_threshold"

    parser = get_dpmm_argparser()
    config, _ = parser.parse_known_args(other_dpmm_args)
    config_dict = vars(config)

    base_params = base_params.copy() if base_params else {}
    dynamic_scaling = base_params.pop("dynamic_scaling", False)
    scaler_window = base_params.pop("scaler_window", 10)
    # scaler_mode="none": caller owns scaling (e.g. incremental mean/std
    # in run_daily_lifelong.py); pipeline scaler is a passthrough.
    scaler = (
        "passthrough" if scaler_mode == "none" else
        RollingRobustScalerWithPrior(window=scaler_window)
        if dynamic_scaling
        else RobustScaler(with_centering=False)
    )

    if base_params:
        config_dict.update(base_params)

    config_dict["return_likelihood"] = True

    pipeline = Pipeline(
        [
            ("scaler", scaler),
            ("dpmm", DPMM(mode=mode, model_type=model_type, **config_dict)),
        ]
    )
    supervised = base_params.pop("supervised", mode != "likelihood_threshold")
    return SklearnClassifier(pipeline, supervised=supervised), supervised


class _CappedGaussianMixture(GaussianMixture):
    """GaussianMixture with n_components capped at the number of fit samples.

    Guard only (local change, 12 Dec 2026): sklearn refuses to fit when
    n_samples < n_components, which happens on very short NASA channels
    (e.g. D-12: 5 fit windows vs the requested 10 components). At fit time
    the effective component count becomes min(requested, n_samples); the
    requested value is remembered so a later fit on more data is not stuck
    at the capped value. Channels with n_samples >= requested are
    unaffected, and no other model (DPMM included) is touched.
    """

    def _cap_n_components(self, X):
        n_samples = len(X)
        requested = getattr(self, "_requested_n_components", self.n_components)
        self._requested_n_components = requested
        capped = min(requested, n_samples)
        if capped != requested and self.n_components != capped:
            print(
                f"[GMM cap] n_components {requested} -> {capped} "
                f"(n_samples={n_samples})",
                flush=True,
            )
        self.n_components = capped

    def fit(self, X, y=None):
        self._cap_n_components(X)
        return super().fit(X, y)

    def fit_predict(self, X, y=None):
        self._cap_n_components(X)
        return super().fit_predict(X, y)


def get_gmm_classifier(base_params=None, scaler_mode=None, online=False):
    """Get finite Gaussian Mixture (GMM) likelihood-extractor classifier.

    Specular to :func:`get_dpmm_classifier`: same scaler handling
    (``RollingRobustScalerWithPrior`` when ``dynamic_scaling`` is true,
    otherwise ``RobustScaler``), same ``SklearnClassifier`` wrapper, same
    downstream ``ThresholdDetector``. Only the extractor changes: the DPMM
    is replaced by a plain ``sklearn.mixture.GaussianMixture``. No wrapper
    class is needed: ``SklearnClassifier.predict`` now has a
    ``score_samples`` branch returning ``-score_samples(X)`` (i.e.
    ``-log p(x)``, same sign as the DPMM ``-loglik``), and
    ``SklearnClassifier.fit`` filters nominal windows (``y == 0``) for
    unsupervised models, mirroring the DPMM in likelihood mode. All
    extractor parameters come from ``base_classifier_params`` in the YAML
    config; the DPMM-only keys (``n_clusters``, ``num_iterations``,
    ``alpha_dp``, ...) are ignored.

    Mapping to the DPMM covariance types (same features / scaler /
    detector / threshold, only the extractor changes):

    DPMM ``full`` -> ``covariance_type="full"``,
    DPMM ``diagonal`` -> ``covariance_type="diag"``,
    DPMM ``unit`` -> ``covariance_type="spherical"`` (closest: one shared
    scalar variance, as in UnitGaussianDPMM),
    DPMM ``single`` / ``isotropic`` -> ``covariance_type="spherical"``.
    """
    base_params = base_params.copy() if base_params else {}
    dynamic_scaling = base_params.pop("dynamic_scaling", False)
    scaler_window = base_params.pop("scaler_window", 10)
    # scaler_mode="none": caller owns scaling (e.g. incremental mean/std
    # in run_daily_lifelong.py); pipeline scaler is a passthrough.
    scaler = (
        "passthrough" if scaler_mode == "none" else
        RollingRobustScalerWithPrior(window=scaler_window)
        if dynamic_scaling
        else RobustScaler(with_centering=False)
    )

    covariance_type = base_params.pop("covariance_type", "full")
    if covariance_type == "diagonal":
        covariance_type = "diag"
    extractor_params = {
        "n_components": base_params.pop("n_components", 10),
        "covariance_type": covariance_type,
        "reg_covar": base_params.pop("reg_covar", 1e-6),
        "max_iter": base_params.pop("max_iter", 200),
        "n_init": base_params.pop("n_init", 1),
        "random_state": base_params.pop("random_state", None),
    }

    if online:
        if covariance_type != "spherical":
            raise ValueError("online GMM supports covariance_type='spherical' only")
        extractor = OnlineSphericalGMM(
            n_components=extractor_params["n_components"],
            reg_covar=extractor_params["reg_covar"],
            max_iter=extractor_params["max_iter"],
            n_init=extractor_params["n_init"],
            random_state=extractor_params["random_state"])
    else:
        extractor = _CappedGaussianMixture(**extractor_params)
    pipeline = Pipeline([("scaler", scaler), ("gmm", extractor)])
    supervised = base_params.pop("supervised", False)
    return SklearnClassifier(pipeline, supervised=supervised), supervised


def get_kde_classifier(base_params=None, scaler_mode=None):
    """Get Kernel Density Estimation (KDE) likelihood-extractor classifier.

    Specular to :func:`get_gmm_classifier`: same scaler handling and the
    same ``SklearnClassifier`` wrapper; the extractor is a plain
    ``sklearn.neighbors.KernelDensity`` (non-parametric density, score
    ``-log p(x)`` via the ``score_samples`` branch of
    ``SklearnClassifier.predict``). Extractor parameters (``bandwidth``,
    ``kernel``, ``metric``) come from ``base_classifier_params`` in the
    YAML config.
    """
    base_params = base_params.copy() if base_params else {}
    dynamic_scaling = base_params.pop("dynamic_scaling", False)
    scaler_window = base_params.pop("scaler_window", 10)
    # scaler_mode="none": caller owns scaling (e.g. incremental mean/std
    # in run_daily_lifelong.py); pipeline scaler is a passthrough.
    scaler = (
        "passthrough" if scaler_mode == "none" else
        RollingRobustScalerWithPrior(window=scaler_window)
        if dynamic_scaling
        else RobustScaler(with_centering=False)
    )

    extractor_params = {
        "bandwidth": base_params.pop("bandwidth", 0.5),
        "kernel": base_params.pop("kernel", "gaussian"),
        "metric": base_params.pop("metric", "euclidean"),
    }

    pipeline = Pipeline(
        [
            ("scaler", scaler),
            ("kde", KernelDensity(**extractor_params)),
        ]
    )
    supervised = base_params.pop("supervised", False)
    return SklearnClassifier(pipeline, supervised=supervised), supervised


def get_ridge_regression_classifier(base_params=None):
    """Get Ridge Regression classifier."""
    base_params = base_params if base_params else {}
    return SklearnClassifier(RidgeClassifier(**base_params), supervised=True), True


def get_iforest_classifier(base_params=None):
    """Get Isolation Forest (IForest) classifier."""
    params, wp = _pop_wrapper_params(base_params)
    scaler = _get_scaler(wp)

    pipeline = Pipeline(
        [
            ("scaler", scaler),
            ("iforest", SklearnClassifier(
                IForest(**params),
                supervised=wp["supervised"],
                return_proba=wp["return_proba"],
                return_labels=wp["return_labels"]
            )),
        ]
    )
    return SklearnClassifier(pipeline, supervised=wp["supervised"]), wp["supervised"]


def get_pca_classifier(base_params=None):
    """Get PCA anomaly detector classifier."""
    params, wp = _pop_wrapper_params(base_params)
    return SklearnClassifier(
        PyOD_PCA(**params),
        supervised=wp["supervised"],
        return_labels=wp["return_labels"],
        return_proba=wp["return_proba"]
    ), wp["supervised"]


def get_knn_classifier(base_params=None):
    """Get K-Nearest Neighbors (KNN) classifier."""
    params, wp = _pop_wrapper_params(base_params)
    return SklearnClassifier(
        KNN(**params),
        supervised=wp["supervised"],
        return_labels=wp["return_labels"],
        return_proba=wp["return_proba"]
    ), wp["supervised"]


def get_lof_classifier(base_params=None):
    """Get Local Outlier Factor (LOF) classifier."""
    params, wp = _pop_wrapper_params(base_params)
    scaler = _get_scaler(wp)
    pipeline = Pipeline(
        [
            ("scaler", scaler),
            ("lof", SklearnClassifier(
                LOF(**params),
                supervised=wp["supervised"],
                return_proba=wp["return_proba"],
                return_labels=wp["return_labels"]
            )),
        ]
    )
    return SklearnClassifier(pipeline, supervised=wp["supervised"]), wp["supervised"]


def get_pyod_ocsvm_classifier(base_params=None):
    """Get One-Class SVM (OCSVM) classifier from PyOD."""
    params, wp = _pop_wrapper_params(base_params)
    params.pop("random_state", None)  # OCSVM doesn't support random_state
    scaler = _get_scaler(wp)

    pipeline = Pipeline(
        [
            ("scaler", scaler),
            ("ocsvm", SklearnClassifier(
                OCSVM(**params),
                supervised=wp["supervised"],
                return_proba=wp["return_proba"],
                return_labels=wp["return_labels"]
            )),
        ]
    )
    return SklearnClassifier(pipeline, supervised=wp["supervised"]), wp["supervised"]


def get_ecod_classifier(base_params=None):
    """Get Empirical Cumulative Distribution (ECOD) classifier."""
    params, wp = _pop_wrapper_params(base_params)
    return SklearnClassifier(
        ECOD(**params),
        supervised=wp["supervised"],
        return_labels=wp["return_labels"],
        return_proba=wp["return_proba"]
    ), wp["supervised"]


def get_copod_classifier(base_params=None):
    """Get Copula-Based Outlier Detection (COPOD) classifier."""
    params, wp = _pop_wrapper_params(base_params)
    return SklearnClassifier(
        COPOD(**params),
        supervised=wp["supervised"],
        return_labels=wp["return_labels"],
        return_proba=wp["return_proba"]
    ), wp["supervised"]


def get_cblof_classifier(base_params=None):
    """Get Cluster-based Local Outlier Factor (CBLOF) classifier."""
    params, wp = _pop_wrapper_params(base_params)
    return SklearnClassifier(
        CBLOF(**params),
        supervised=wp["supervised"],
        return_labels=wp["return_labels"],
        return_proba=wp["return_proba"]
    ), wp["supervised"]


def get_hbos_classifier(base_params=None):
    """Get Histogram-based Outlier Score (HBOS) classifier."""
    params, wp = _pop_wrapper_params(base_params)
    return SklearnClassifier(
        HBOS(**params),
        supervised=wp["supervised"],
        return_labels=wp["return_labels"],
        return_proba=wp["return_proba"]
    ), wp["supervised"]


def format_str(s):
    """Format string to CamelCase."""
    if "_" not in s:
        return s.lower()

    parts = s.split("_")
    return "".join([parts[0].lower()] + [x.capitalize() for x in parts[1:]])


def get_ocsvm_classifier(base_params=None):
    """Get One-Class SVM (OCSVM) classifier from sklearn."""
    params, wp = _pop_wrapper_params(base_params)
    return SklearnClassifier(
        OneClassSVM(**params),
        supervised=wp["supervised"],
        return_labels=wp["return_labels"],
        return_proba=wp["return_proba"]
    ), wp["supervised"]


def _base_params(args):
    """Return the ``base_classifier_params`` dict from a parsed config."""
    return getattr(args, "base_classifier_params", {}) or {}


# Registry of model factories, keyed by the format_str() id of the model
# name (see create_classifier). Adding a model = writing its factory and
# adding ONE line here (plus the name in MODEL_LIST in args.py, which is
# the single declaration point for --model choices); no dispatch logic
# needs to change. Each factory takes (args, other_args) and returns
# (classifier, is_supervised), exactly as create_classifier did before.
MODEL_REGISTRY = {
    "dpmm": lambda args, other_args: get_dpmm_classifier(
        args.dpmm_type, args.dpmm_mode, other_args, base_params=_base_params(args)
    ),
    "ocsvm": lambda args, other_args: get_ocsvm_classifier(
        base_params=_base_params(args)
    ),
    "rockad": lambda args, other_args: get_rockad_classifier(args.n_kernel),
    "xgboost": lambda args, other_args: get_xgboost_classifier(
        base_params=_base_params(args)
    ),
    "ridgeRegression": lambda args, other_args: get_ridge_regression_classifier(
        base_params=_base_params(args)
    ),
    "iforest": lambda args, other_args: get_iforest_classifier(
        base_params=_base_params(args)
    ),
    "pca": lambda args, other_args: get_pca_classifier(
        base_params=_base_params(args)
    ),
    "knn": lambda args, other_args: get_knn_classifier(
        base_params=_base_params(args)
    ),
    "lof": lambda args, other_args: get_lof_classifier(
        base_params=_base_params(args)
    ),
    "pyodOcsvm": lambda args, other_args: get_pyod_ocsvm_classifier(
        base_params=_base_params(args)
    ),
    "ecod": lambda args, other_args: get_ecod_classifier(
        base_params=_base_params(args)
    ),
    "copod": lambda args, other_args: get_copod_classifier(
        base_params=_base_params(args)
    ),
    "cblof": lambda args, other_args: get_cblof_classifier(
        base_params=_base_params(args)
    ),
    "hbos": lambda args, other_args: get_hbos_classifier(
        base_params=_base_params(args)
    ),
    "telemanom": lambda args, other_args: get_telemanom_sequence_classifier(
        base_params=_base_params(args)
    ),
    "dcvae": lambda args, other_args: get_dcvae_classifier(
        base_params=_base_params(args)
    ),
    "gmm": lambda args, other_args: get_gmm_classifier(
        base_params=_base_params(args)
    ),
    "kde": lambda args, other_args: get_kde_classifier(
        base_params=_base_params(args)
    ),
}

# Fail fast at import time if the registry and the --model choices drift
# apart: MODEL_LIST in args.py is the single declaration point.
if {format_str(m) for m in MODEL_LIST} != set(MODEL_REGISTRY):
    raise ImportError(
        "MODEL_REGISTRY keys do not match MODEL_LIST in args.py: "
        f"registry={sorted(MODEL_REGISTRY)}, "
        f"model_list={sorted(format_str(m) for m in MODEL_LIST)}"
    )


def create_classifier(args, other_args):
    """Create the classifier factory based on arguments.

    Looks the model up in MODEL_REGISTRY instead of a chain of if/elif.
    """
    model_id = format_str(args.model)
    try:
        factory = MODEL_REGISTRY[model_id]
    except KeyError:
        raise ValueError(f"Model {args.model} not supported!")
    return factory(args, other_args)


def get_esn_predictor(config: Config):
    """Get ESN predictor."""
    return ESN(
        input_size=1,
        layers=config.layers,
        output_size=config.n_predictions,
        reduce_out="mean",
        gradient_based=True,
        washout=200,
        activation=config.activation,
        leakage=config.leakage,
        input_scaling=config.input_scaling,
        rho=config.rho,
        kernel_initializer=config.kernel_initializer,
        recurrent_initializer=config.recurrent_initializer,
        net_gain_and_bias=config.net_gain_and_bias,
        bias=config.bias,
    )


def get_lstm_predictor(config: Config):
    """Get LSTM predictor."""
    return lambda input_size: LSTM(
        input_size=input_size,
        hidden_sizes=config.layers,
        output_size=config.n_predictions,
        reduce_out=config.reduce_out,
        dropout=config.dropout,
    )


def get_telemanom_sequence_classifier(base_params=None):
    """Get SequenceModelClassifier with LSTM predictor and Telemanom detector."""
    base_params = base_params.copy() if base_params else {}

    input_size = base_params.pop("input_size", 1)
    hidden_sizes = base_params.pop("hidden_sizes", [80, 80])
    dropout = base_params.pop("dropout", 0.3)
    n_predictions = base_params.pop("n_predictions", 1)
    reduce_out = base_params.pop("reduce_out", "first")

    device = "cpu"
    if base_params.get("device", None):
        device = torch.device(base_params["device"])

    epochs = base_params.pop("epochs", 35)
    lr = base_params.pop("lr", 0.001)
    patience = base_params.pop("patience", 10)
    min_delta = base_params.pop("min_delta", 0.0003)
    batch_size = base_params.pop("batch_size", 32)
    perc_eval = base_params.pop("perc_eval", 0.15)

    error_offset = base_params.pop(
        "error_offset", base_params.pop("error_buffer", 100))
    smoothing_perc = base_params.pop("smoothing_perc", 0.05)
    pruning_factor = base_params.pop(
        "pruning_factor", base_params.pop("p", 0.12))
    n_eval_per_window = base_params.pop("n_eval_per_window", 70)
    tele_window_size = base_params.pop("telemanom_window_size", 2100)

    optimizer_builder = getattr(
        torch.optim, base_params.pop("optimizer_class", "Adam"))
    criterion = getattr(torch.nn, base_params.pop("criterion", "MSELoss"))()

    def optimizer_builder_func(model):
        return optimizer_builder(model.parameters(), lr=lr)

    fit_predictor_args = {
        "criterion": criterion,
        "optimizer_builder": optimizer_builder_func,
        "epochs": epochs,
        "patience_before_stopping": patience,
        "min_delta": min_delta,
        "perc_eval": perc_eval,
        "batch_size": batch_size,
    }

    predictor = LSTM(
        input_size=input_size,
        hidden_sizes=hidden_sizes,
        output_size=n_predictions,
        reduce_out=reduce_out,
        dropout=dropout,
        device=device,
    )
    predictor.build()

    detector = Telemanom(
        pruning_factor=pruning_factor,
        error_offset=error_offset,
        smoothing_perc=smoothing_perc,
        n_eval_per_window=n_eval_per_window,
        window_size=tele_window_size,
        pred_buffer=base_params.get("l_s", 250)  # Fallback if present
    )

    from spaceai.models.predictors.sequence_model_classifier import SequenceModelClassifier
    classifier = SequenceModelClassifier(
        predictor=predictor,
        detector=detector,
        fit_predictor_args=fit_predictor_args,
        n_predictions=n_predictions
    )
    return classifier, False


def get_dcvae_classifier(base_params=None):
    """Get DCVAE classifier."""
    from spaceai.models.predictors.dcvae import DCVAEClassifier
    return DCVAEClassifier(**(base_params if base_params else {})), False


def get_telemanom_detector(config: Config):
    """Get Telemanom detector."""
    return lambda: Telemanom(pruning_factor=config.p)


def create_predictor(model_name, config: Config):
    """Create predictor based on model name."""
    model_id = format_str(model_name)
    if model_id == "esn":
        return get_esn_predictor(config)
    elif model_id == "lstm":
        return get_lstm_predictor(config)
    else:
        raise ValueError(f"Predictor {model_name} not supported!")
