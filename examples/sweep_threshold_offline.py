"""Offline threshold/smoothing sweep from saved raw scores.

Reads the per-channel ``scores/{channel_id}.npz`` files written by a run
with ``save_scores: true`` (see Benchmark._save_channel_scores) and sweeps
ThresholdDetector quantile x smoothing_alpha without refitting the model.

Exactness: the sweep instantiates a fresh ThresholdDetector per channel and
calls the same fit()/detect() used online, maps window labels to points with
the same max-over-window rule as AnomalyDetectionPipeline._map_state_to_points,
and reuses Benchmark.process_pred_anomalies / merge_intervals / adtqc_score /
compute_metrics. At the online (quantile, smoothing_alpha) it must reproduce
the run's GLOBAL_EVENT_LEVEL row exactly (use --validate to check).

Usage:
    python examples/sweep_threshold_offline.py \
        --exp-dir experiments/<run_id> \
        --quantiles 1.0,1.5,2.0,2.5,3.0 --alphas 0.05,0.1,0.3,1.0 \
        --validate
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from spaceai.benchmark.benchmark import Benchmark
from spaceai.models.detectors.threshold_detector import ThresholdDetector


def load_scores(exp_dir: str):
    scores_dir = os.path.join(exp_dir, "scores")
    meta_path = os.path.join(scores_dir, "scores_meta.json")
    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
    channels = {}
    for fname in sorted(os.listdir(scores_dir)):
        if fname.endswith(".npz"):
            channel_id = fname[: -len(".npz")]
            with np.load(os.path.join(scores_dir, fname)) as data:
                channels[channel_id] = {k: data[k] for k in data.files}
    if not channels:
        raise SystemExit(f"No scores/*.npz found under {exp_dir} "
                         "(was the run executed with save_scores: true?)")
    return meta, channels


def reconstruct_timestamps_ns(d) -> np.ndarray:
    """Rebuild the full int64-ns timestamp array from the saved fields."""
    if "timestamps_ns" in d:  # legacy format
        return d["timestamps_ns"]
    delta = d["timestamps_delta"]
    if len(delta) == 0:
        return np.empty(0, dtype=np.int64)
    unit = str(d["timestamps_delta_unit"]) if "timestamps_delta_unit" in d else "s"
    scale = 1_000_000_000 if unit == "s" else 1
    offsets = np.concatenate(
        ([0], np.cumsum(delta.astype(np.int64) * scale)))
    return int(d["timestamps_start_ns"]) + offsets


def windows_to_points(binary_windows: np.ndarray, indices: np.ndarray,
                      test_length: int) -> np.ndarray:
    """Max-over-window point labels (same rule as _map_state_to_points)."""
    diff = np.zeros(test_length + 1, dtype=np.int64)
    pos = np.asarray(binary_windows).astype(bool)
    if pos.any():
        starts = np.clip(indices[pos, 0].astype(np.int64), 0, test_length - 1)
        ends = np.clip(indices[pos, 1].astype(np.int64), 0, test_length - 1)
        np.add.at(diff, starts, 1)
        np.add.at(diff, ends + 1, -1)
    return (np.cumsum(diff[:-1]) > 0).astype(int)


def sweep_one(meta, channels, quantile, alpha, per_channel=False):
    pred_buffer = int(meta.get("pred_buffer", 2))
    true_ts_all, pred_ts_all = [], []
    channel_rows = {}
    for channel_id, d in channels.items():
        detector = ThresholdDetector(quantile=quantile, smoothing_alpha=alpha)
        detector.fit(d["calibration_scores"])
        binary_windows = detector.detect(d["test_scores"])
        test_length = int(d["test_length"])
        y_pred = windows_to_points(
            binary_windows, d["test_window_indices"], test_length)
        pred_point = Benchmark.process_pred_anomalies(y_pred, pred_buffer)
        true_point = [tuple(map(int, iv)) for iv in d["true_intervals_point"]]
        timestamps_ns = reconstruct_timestamps_ns(d)
        if len(timestamps_ns) > 0:
            pred_ts = [(pd.Timestamp(int(timestamps_ns[max(0, min(len(timestamps_ns) - 1, s))])),
                        pd.Timestamp(int(timestamps_ns[max(0, min(len(timestamps_ns) - 1, e))])))
                       for s, e in pred_point]
            true_ts = [(pd.Timestamp(int(s)), pd.Timestamp(int(e)))
                       for s, e in d["true_intervals_ts_ns"]]
        else:
            pred_ts = [(int(s), int(e)) for s, e in pred_point]
            true_ts = [(int(s), int(e)) for s, e in true_point]
        true_ts_all.extend(true_ts)
        pred_ts_all.extend(pred_ts)
        if per_channel:
            channel_rows[channel_id] = Benchmark.compute_metrics(
                true_point, pred_point, total_length=test_length,
                true_anomalies_ts=true_ts, pred_anomalies_ts=pred_ts)

    merged_true = Benchmark.merge_intervals(true_ts_all)
    merged_pred = Benchmark.merge_intervals(pred_ts_all)
    row = {"quantile": quantile, "smoothing_alpha": alpha}
    row.update(Benchmark.adtqc_score(merged_true, merged_pred))

    min_start = meta.get("min_start_time")
    min_period = meta.get("min_period_s")
    if min_start is not None and min_period is not None:
        min_start_ts = pd.Timestamp(min_start)
        norm_true = [(int((pd.Timestamp(s) - min_start_ts).total_seconds() / min_period),
                      int((pd.Timestamp(e) - min_start_ts).total_seconds() / min_period))
                     for s, e in merged_true]
        norm_pred = [(int((pd.Timestamp(s) - min_start_ts).total_seconds() / min_period),
                      int((pd.Timestamp(e) - min_start_ts).total_seconds() / min_period))
                     for s, e in merged_pred]
    else:
        norm_true, norm_pred = merged_true, merged_pred
    row.update(Benchmark.compute_metrics(norm_true, norm_pred))
    return row, channel_rows


def validate(exp_dir, meta, row, channel_rows):
    results_path = os.path.join(exp_dir, "results.csv")
    if not os.path.exists(results_path):
        print("[validate] no results.csv to compare against")
        return False
    results = pd.read_csv(results_path)
    ok = True
    global_rows = results[results["channel_id"] == "GLOBAL_EVENT_LEVEL"]
    if len(global_rows) > 0:
        online = global_rows.iloc[-1]
        for key in ["true_positives", "false_positives", "false_negatives",
                    "precision", "recall", "f1", "f0.5", "tnr", "test_length",
                    "precision_corrected", "corrected_f0.5", "corrected_f1"]:
            offline_val, online_val = row.get(key), online.get(key)
            match = (offline_val == online_val) or (
                offline_val is not None and online_val is not None
                and abs(float(offline_val) - float(online_val)) < 1e-12)
            print(f"[validate] GLOBAL {key}: offline={offline_val} "
                  f"online={online_val} {'OK' if match else 'MISMATCH'}")
            ok = ok and bool(match)
    for channel_id, crow in channel_rows.items():
        match_rows = results[results["channel_id"] == channel_id]
        if len(match_rows) == 0:
            continue
        online = match_rows.iloc[-1]
        for key in ["true_positives", "false_positives", "false_negatives",
                    "precision", "recall", "f1", "f0.5", "tnr",
                    "precision_corrected", "corrected_f0.5", "corrected_f1"]:
            offline_val, online_val = crow.get(key), online.get(key)
            match = (offline_val == online_val) or (
                offline_val is not None and online_val is not None
                and abs(float(offline_val) - float(online_val)) < 1e-12)
            if not match:
                print(f"[validate] {channel_id} {key}: offline={offline_val} "
                      f"online={online_val} MISMATCH")
                ok = False
        print(f"[validate] {channel_id}: per-channel row checked")
    print(f"[validate] {'ALL OK' if ok else 'FAILED'}")
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp-dir", required=True,
                        help="Experiment dir containing scores/ and results.csv")
    parser.add_argument("--quantiles", default="2.5",
                        help="Comma-separated quantile grid (e.g. 1.0,1.5,2.0,2.5)")
    parser.add_argument("--alphas", default="0.1",
                        help="Comma-separated smoothing_alpha grid")
    parser.add_argument("--per-channel", action="store_true",
                        help="Also compute per-channel metrics (slower)")
    parser.add_argument("--out", default=None,
                        help="CSV output path (default: <exp-dir>/sweep_offline.csv)")
    parser.add_argument("--validate", action="store_true",
                        help="Check the online (quantile, alpha) combo reproduces results.csv exactly")
    args = parser.parse_args()

    meta, channels = load_scores(args.exp_dir)
    if meta.get("threshold_alpha_online", 1.0) != 1.0:
        print("WARNING: online threshold_alpha != 1.0; the online detector was "
              "shared across channels and blended thresholds, so per-channel "
              "offline replay will NOT reproduce the online run exactly.")

    quantiles = [float(q) for q in args.quantiles.split(",") if q.strip()]
    alphas = [float(a) for a in args.alphas.split(",") if a.strip()]

    rows = []
    validation_ok = None
    for quantile in quantiles:
        for alpha in alphas:
            row, channel_rows = sweep_one(
                meta, channels, quantile, alpha,
                per_channel=args.per_channel or args.validate)
            rows.append(row)
            if (args.validate
                    and quantile == meta.get("quantile_online")
                    and alpha == meta.get("smoothing_alpha_online")):
                validation_ok = validate(args.exp_dir, meta, row, channel_rows)

    table = pd.DataFrame(rows).sort_values(
        "corrected_f0.5", ascending=False).reset_index(drop=True)
    cols = [c for c in ["quantile", "smoothing_alpha", "true_positives",
                        "false_positives", "false_negatives", "precision",
                        "recall", "tnr", "precision_corrected", "f1", "f0.5",
                        "corrected_f1", "corrected_f0.5", "adtqc_score"]
            if c in table.columns]
    print(table[cols].to_string(index=False))
    out = args.out or os.path.join(args.exp_dir, "sweep_offline.csv")
    table.to_csv(out, index=False)
    print(f"Wrote {out}")
    if args.validate and validation_ok is None:
        print("[validate] online (quantile, alpha) not in grid; nothing validated")
    elif args.validate and not validation_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
