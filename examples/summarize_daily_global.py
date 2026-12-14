"""GLOBAL_EVENT_LEVEL summary for daily lifelong runs (58ch main number).

Replays the online detector from saved per-day scores (same logic as
sweep_threshold_offline_continual.py at online quantile/alpha), maps
per-channel true/pred intervals to exact timestamps saved in the npz,
merges across channels (same anomaly on multiple channels counts once),
normalizes to 30 s units from the earliest evaluated timestamp and calls
Benchmark.compute_metrics -- mirroring Benchmark.compute_global_event_metrics.
Also reports per-channel adaptability diagnostics from results.csv.
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spaceai.benchmark.benchmark import Benchmark
from spaceai.models.detectors.threshold_detector import ThresholdDetector


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp-dir", required=True)
    a = p.parse_args()
    d = os.path.join(a.exp_dir, "scores_daily")
    meta = json.load(open(os.path.join(d, "scores_meta.json")))
    daily_refit = meta.get("mode") != "frozen" or meta.get("scaler") == "incremental"
    true_ts, pred_ts, starts = [], [], []
    for f in sorted(os.listdir(d)):
        if not f.endswith(".npz"):
            continue
        with np.load(os.path.join(d, f)) as z:
            data = {k: z[k] for k in z.files}
        det = ThresholdDetector(quantile=float(meta["quantile_online"]),
                                smoothing_alpha=float(meta["smoothing_alpha_online"]),
                                threshold_alpha=float(meta.get("threshold_alpha_online", 0.5)))
        test_scores, day_index = data["test_scores"], data["day_index"]
        calib, calib_day = data["calibration_scores"], data["calibration_day_index"]
        binary = np.zeros(len(test_scores), dtype=int)
        days = np.unique(day_index)
        if not daily_refit:
            det.fit(calib[calib_day == days[0]])
            for day in days:
                m = day_index == day
                binary[m] = det.detect(test_scores[m])
        else:
            for day in days:
                det.fit(calib[calib_day == day])
                m = day_index == day
                binary[m] = det.detect(test_scores[m])
        test_length = int(data["test_length"])
        y_pred = np.zeros(test_length, dtype=int)
        for s, e, b in zip(data["window_start_idx"], data["window_end_idx"], binary):
            if b:
                y_pred[int(s):int(e) + 1] = 1
        pred_iv = Benchmark.process_pred_anomalies(y_pred, int(meta.get("pred_buffer", 2)))
        true_iv = [tuple(map(int, iv)) for iv in data["true_intervals_point"]]
        # exact point timestamps (seconds) from saved start + deltas
        ts_sec = int(data["timestamps_start_ns"]) // 1_000_000_000 + \
            np.concatenate([[0], np.cumsum(data["timestamps_delta"].astype(np.int64))])
        ts_sec = ts_sec[:test_length]
        starts.append(int(ts_sec[0]))
        true_ts += [(int(ts_sec[s]), int(ts_sec[e])) for s, e in true_iv]
        pred_ts += [(int(ts_sec[s]), int(ts_sec[e])) for s, e in pred_iv]
    min_start = min(starts)
    norm = lambda ivs: [(int((s - min_start) / 30), int((e - min_start) / 30)) for s, e in ivs]
    merged_true = Benchmark.merge_intervals(norm(true_ts))
    merged_pred = Benchmark.merge_intervals(norm(pred_ts))
    metrics = Benchmark.compute_metrics(merged_true, merged_pred)
    row = dict(scope="GLOBAL_EVENT_LEVEL", n_channels=len(starts), **metrics)
    out = os.path.join(a.exp_dir, "global_summary.csv")
    pd.DataFrame([row]).to_csv(out, index=False)
    print(pd.DataFrame([row]).to_string(index=False))
    print("Wrote", out)
    res_path = os.path.join(a.exp_dir, "results.csv")
    if os.path.exists(res_path):
        res = pd.read_csv(res_path)
        print(f"\nPer-channel adaptability ({len(res)} channels): "
              f"corrected_f1 median={res.corrected_f1.median():.3f} "
              f"q25={res.corrected_f1.quantile(0.25):.3f} q75={res.corrected_f1.quantile(0.75):.3f}; "
              f"corrected_f0.5 median={res['corrected_f0.5'].median():.3f}; "
              f"tnr median={res.tnr.median():.4f} min={res.tnr.min():.4f}; "
              f"channels tnr=0: {(res.tnr == 0).sum()}, F1corr=0: {(res.corrected_f1 == 0).sum()}")


if __name__ == "__main__":
    main()
