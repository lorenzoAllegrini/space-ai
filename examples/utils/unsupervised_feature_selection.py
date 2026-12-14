"""Unsupervised commissioning feature selection (filters 1+2 only).

Nominal-only: input is confirmed-nominal windows from the commissioning
period. No anomaly labels are used anywhere in this module. The selected
set is frozen for the whole mission (no swaps: swapping would change the
meaning of the model coordinates).

Filter 1 (sanity + redundancy): drop near-constant / degenerate features,
cluster by |Spearman r| > corr_thresh, keep the medoid (most central,
weighted by relevance/stability) of each cluster.
Filter 2 (informativeness + stability): greedy mRMR-style selection among
cluster medoids -- histogram entropy relevance, temporal block stability,
redundancy penalty vs already-selected, soft family-diversity penalty --
with block-bootstrap stability selection frequencies folded into the score.
"""
from __future__ import annotations
import numpy as np

FAMILIES = {
    "var": "amplitude", "root_mean_square": "amplitude",
    "peak_to_peak_amplitude": "amplitude", "crest_factor": "amplitude",
    "tkeo_mean": "amplitude",
    "kurtosis": "shape", "skew": "shape", "signal_monotonicity": "shape",
    "time_reversibility": "shape", "poincare_ratio": "shape",
    "fractal_roughness": "shape",
    "dom_freq_energy": "spectral", "spectral_entropy": "spectral",
    "spectral_centroid": "spectral", "spectral_spread": "spectral",
    "spectral_rolloff": "spectral",
    "trend_slope": "temporal", "ewma_difference": "temporal",
    "cusum_deviation": "temporal", "lag1_autocorrelation": "temporal",
    "n_peaks": "peaks_diff", "smooth10_n_peaks": "peaks_diff",
    "diff_peaks": "peaks_diff", "diff_var": "peaks_diff",
    "diff2_var": "peaks_diff", "mean_crossing_rate": "peaks_diff",
    "waveform_length": "peaks_diff", "diff_zcr": "peaks_diff",
}


def _rank(X):
    order = np.argsort(X, axis=0)
    ranks = np.empty_like(order, dtype=np.float64)
    n = len(X)
    for j in range(X.shape[1]):
        ranks[order[:, j], j] = np.arange(n)
    return ranks


def _spearman(X):
    R = _rank(X)
    R = R - R.mean(axis=0)
    denom = np.sqrt((R ** 2).sum(axis=0))
    denom[denom == 0] = 1.0
    C = (R.T @ R) / np.outer(denom, denom)
    return np.clip(C, -1.0, 1.0)


def _entropy(x, bins=32):
    lo, hi = np.percentile(x, [0.5, 99.5])
    if hi <= lo:
        return 0.0
    hist, _ = np.histogram(np.clip(x, lo, hi), bins=bins, range=(lo, hi))
    p = hist / hist.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(bins))  # in [0,1]


def _block_stability(X, day_index, n_blocks=6):
    """1/(1+dispersion of block medians scaled by global IQR), per feature."""
    days = np.unique(day_index)
    if len(days) < 2:
        return np.ones(X.shape[1])
    blocks = np.array_split(days, min(n_blocks, len(days)))
    medians = np.array([np.median(X[np.isin(day_index, b)], axis=0)
                        for b in blocks if len(b)])
    iqr = np.percentile(X, 75, axis=0) - np.percentile(X, 25, axis=0)
    iqr[iqr == 0] = 1.0
    disp = medians.std(axis=0) / iqr
    return 1.0 / (1.0 + disp)


def _greedy(candidates, relevance, stability, boot_freq, corr, columns,
            k, family_penalty=0.15, redundancy_weight=0.5):
    selected, trace = [], []
    while len(selected) < k and len(selected) < len(candidates):
        best, best_score, best_parts = None, -np.inf, None
        for j in candidates:
            if j in selected:
                continue
            red = float(np.mean([abs(corr[j, s]) for s in selected])) if selected else 0.0
            fam = FAMILIES.get(columns[j], "other")
            fam_pen = family_penalty if any(
                FAMILIES.get(columns[s], "other") == fam for s in selected) else 0.0
            score = (0.45 * relevance[j] + 0.30 * stability[j]
                     + 0.25 * boot_freq[j]
                     - redundancy_weight * red - fam_pen)
            if score > best_score:
                best, best_score = j, score
                best_parts = dict(feature=columns[j], family=fam,
                                  relevance=float(relevance[j]),
                                  stability=float(stability[j]),
                                  bootstrap_freq=float(boot_freq[j]),
                                  redundancy=red, family_penalty=fam_pen,
                                  score=float(score))
        selected.append(best)
        trace.append(best_parts)
    return selected, trace


def select_unsupervised(X, columns, day_index, k=5, corr_thresh=0.9,
                        n_bootstrap=50, seed=42, max_rows=8000):
    """X: nominal commissioning windows (n, d). Returns (selected_names, diag)."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=np.float64)
    day_index = np.asarray(day_index)
    if len(X) > max_rows:  # even subsample, keeps temporal coverage
        idx = np.linspace(0, len(X) - 1, max_rows).astype(int)
        X, day_index = X[idx], day_index[idx]
    d = X.shape[1]

    # --- filter 1a: sanity ---
    dropped, keep = {}, []
    for j, c in enumerate(columns):
        x = X[:, j]
        finite = np.isfinite(x).mean()
        iqr = np.percentile(x, 75) - np.percentile(x, 25)
        scale = abs(np.median(x)) + iqr
        if finite < 0.99:
            dropped[c] = f"non-finite fraction {1-finite:.3f}"
        elif len(np.unique(x)) <= 2:
            dropped[c] = "<=2 unique values"
        elif iqr <= 1e-12 or (scale > 0 and iqr / scale < 1e-6):
            dropped[c] = "near-constant (IQR~0)"
        else:
            keep.append(j)
    fallback = None
    if not keep:
        # Degenerate (near-constant) channel: keep the single least-constant
        # feature so the model still has a coordinate; declared in diag.
        rel_iqr = []
        for j in range(d):
            x = X[:, j]; iqr = np.percentile(x, 75) - np.percentile(x, 25)
            rel_iqr.append(iqr / (abs(np.median(x)) + iqr) if (abs(np.median(x)) + iqr) > 0 else 0.0)
        keep = [int(np.argmax(rel_iqr))]
        fallback = columns[keep[0]]
        dropped.pop(fallback, None)
    Xk = np.where(np.isfinite(X), X, np.nanmedian(np.where(np.isfinite(X), X, np.nan), axis=0))

    relevance = np.array([_entropy(Xk[:, j]) for j in range(d)])
    stability = _block_stability(Xk, day_index)
    corr = _spearman(Xk[:, keep])
    corr_full = np.eye(d)
    for a, ja in enumerate(keep):
        for b, jb in enumerate(keep):
            corr_full[ja, jb] = corr[a, b]

    # --- filter 1b: correlation clustering, medoid per cluster ---
    visited, clusters = set(), []
    for a in range(len(keep)):
        if a in visited:
            continue
        comp, stack = [], [a]
        while stack:
            u = stack.pop()
            if u in visited:
                continue
            visited.add(u); comp.append(u)
            stack.extend(v for v in range(len(keep))
                         if v not in visited and abs(corr[u, v]) > corr_thresh)
        clusters.append(comp)
    medoids, cluster_diag = [], []
    for comp in clusters:
        best, best_val = None, -np.inf
        for a in comp:
            centrality = float(np.mean([abs(corr[a, b]) for b in comp])) if len(comp) > 1 else 1.0
            val = centrality * (0.5 + 0.5 * relevance[keep[a]]) * stability[keep[a]]
            if val > best_val:
                best, best_val = a, val
        medoids.append(keep[best])
        cluster_diag.append(dict(
            medoid=columns[keep[best]],
            members=[columns[keep[a]] for a in comp]))

    # --- filter 2: block-bootstrap stability selection + greedy mRMR ---
    days = np.unique(day_index)
    blocks = np.array_split(days, min(12, len(days))) if len(days) > 1 else [days]
    boot_counts = np.zeros(d)
    for _ in range(n_bootstrap):
        chosen_blocks = [blocks[i] for i in rng.integers(0, len(blocks), len(blocks))]
        mask = np.isin(day_index, np.concatenate(chosen_blocks)) if len(blocks) > 1 \
            else np.ones(len(X), bool)
        if mask.sum() < 50:
            continue
        rel_b = np.array([_entropy(Xk[mask, j]) for j in range(d)])
        stab_b = _block_stability(Xk[mask], day_index[mask])
        sel_b, _ = _greedy(medoids, rel_b, stab_b, np.zeros(d), corr_full, columns, k)
        for j in sel_b:
            boot_counts[j] += 1
    boot_freq = boot_counts / max(n_bootstrap, 1)

    selected_idx, trace = _greedy(medoids, relevance, stability, boot_freq,
                                  corr_full, columns, k)
    selected = [columns[j] for j in selected_idx]
    diag = dict(
        method="unsupervised-commissioning filters1+2 (nominal-only)",
        n_nominal_windows=int(len(X)), n_days=int(len(days)),
        corr_thresh=corr_thresh, k=k,
        dropped=dropped, clusters=cluster_diag, fallback_least_constant=fallback,
        relevance={columns[j]: float(relevance[j]) for j in keep},
        stability={columns[j]: float(stability[j]) for j in keep},
        bootstrap_freq={columns[j]: float(boot_freq[j]) for j in medoids},
        greedy_trace=trace, selected=selected,
        families={c: FAMILIES.get(c, "other") for c in selected})
    return selected, diag
