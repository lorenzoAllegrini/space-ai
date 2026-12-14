"""Offline quantile x smoothing sweep for daily lifelong continual runs.

Replays ThresholdDetector day by day from saved per-day calibration and
test scores (scores_daily/{channel}.npz). Continual mode: fit(calibration
of day) then detect(day) each day, exactly as online. Frozen mode: fit
once, detect all days (EWMA continuity). Valid because updates are gated
by delayed operator labels, never by detector predictions.
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spaceai.benchmark.benchmark import Benchmark
from spaceai.models.detectors.threshold_detector import ThresholdDetector


def load(exp_dir):
    d = os.path.join(exp_dir, "scores_daily")
    meta = json.load(open(os.path.join(d, "scores_meta.json")))
    chans = {}
    for f in sorted(os.listdir(d)):
        if f.endswith(".npz"):
            with np.load(os.path.join(d, f)) as z:
                chans[f[:-4]] = {k: z[k] for k in z.files}
    return meta, chans


def sweep(meta, chans, quantile, alpha):
    true_all, pred_all, rows = [], [], {}
    # point intervals are per-channel local; global merge needs timestamps.
    # For single/multi channel use timestamp-normalized intervals.
    norm_true, norm_pred = [], []
    for ch, d in chans.items():
        det = ThresholdDetector(quantile=quantile, smoothing_alpha=alpha,
                                threshold_alpha=float(meta.get("threshold_alpha_online", 0.5)))
        test_scores, day_index = d["test_scores"], d["day_index"]
        calib, calib_day = d["calibration_scores"], d["calibration_day_index"]
        binary = np.zeros(len(test_scores), dtype=int)
        days = np.unique(day_index)
        # detector recalibrated daily online iff continual model refit or
        # incremental scaler (frozen model + incremental scaler arm)
        daily_refit = meta.get("mode") != "frozen" or meta.get("scaler") == "incremental"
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
        test_length = int(d["test_length"])
        y_pred = np.zeros(test_length, dtype=int)
        starts, ends = d["window_start_idx"], d["window_end_idx"]
        for s, e, b in zip(starts, ends, binary):
            if b: y_pred[int(s):int(e)+1] = 1
        pred_iv = Benchmark.process_pred_anomalies(y_pred, int(meta.get("pred_buffer", 2)))
        true_iv = [tuple(map(int, iv)) for iv in d["true_intervals_point"]]
        rows[ch] = Benchmark.compute_metrics(true_iv, pred_iv, total_length=test_length)
        # normalize by timestamp seconds/30 for global merge
        ts_start = int(d["timestamps_start_ns"]) // 1_000_000_000
        # point index approximates 30s steps within evaluated stream
        norm_true += [(ts_start//30 + s, ts_start//30 + e) for s, e in true_iv]
        norm_pred += [(ts_start//30 + s, ts_start//30 + e) for s, e in pred_iv]
    merged_true = Benchmark.merge_intervals(norm_true)
    merged_pred = Benchmark.merge_intervals(norm_pred)
    row = dict(quantile=quantile, smoothing_alpha=alpha)
    row.update(Benchmark.compute_metrics(merged_true, merged_pred))
    return row, rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp-dir", required=True)
    p.add_argument("--quantiles", default="1.0,1.5,2.0,2.5,3.0")
    p.add_argument("--alphas", default="0.05,0.1,0.3,1.0")
    p.add_argument("--validate", action="store_true")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    meta, chans = load(a.exp_dir)
    rows, ok = [], None
    for q in [float(x) for x in a.quantiles.split(",")]:
        for al in [float(x) for x in a.alphas.split(",")]:
            row, per = sweep(meta, chans, q, al)
            rows.append(row)
            if a.validate and q == meta.get("quantile_online") and al == meta.get("smoothing_alpha_online"):
                online = pd.read_csv(os.path.join(a.exp_dir, "results.csv"))
                ok = True
                for ch, crow in per.items():
                    orow = online[online.channel_id == ch].iloc[-1]
                    for k in ["true_positives","false_positives","false_negatives","precision","recall","f1","f0.5","tnr","precision_corrected","corrected_f1","corrected_f0.5"]:
                        match = abs(float(crow[k]) - float(orow[k])) < 1e-12
                        print(f"[validate] {ch} {k}: offline={crow[k]} online={orow[k]} {'OK' if match else 'MISMATCH'}")
                        ok = ok and match
                print(f"[validate] {'ALL OK' if ok else 'FAILED'}")
    for ch, d in chans.items():
        if "segment_index" in d:
            segs = d["segment_index"]
            print(f"[segments] {ch}: {int(segs.max())+1} segment(s), "
                  f"boundaries at eval days {np.where(np.diff(segs) != 0)[0].tolist()}")
    table = pd.DataFrame(rows).sort_values("corrected_f0.5", ascending=False)
    cols = [c for c in ["quantile","smoothing_alpha","true_positives","false_positives","false_negatives","precision","recall","tnr","precision_corrected","f1","f0.5","corrected_f1","corrected_f0.5"] if c in table]
    print(table[cols].to_string(index=False))
    out = a.out or os.path.join(a.exp_dir, "sweep_offline_continual.csv")
    table.to_csv(out, index=False); print("Wrote", out)
    if a.validate and not ok: sys.exit(1)

if __name__ == "__main__":
    main()
