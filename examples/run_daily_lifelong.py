"""Daily lifelong continual validation DPMM vs GMM on ESA Mission 1.

Stream = full mission chronological concatenation (2000-2014), daily
experiences, delayed operator labels (fit day t-1 after predicting t),
warm-up accumulation excluded from evaluation, per-day raw score saving
for offline threshold sweep.

v2 (12 Dec 2026, plan_incremental_scaler_continual_features.md):
- runner-owned incremental mean/std EMA scaler (tau declared, updated
  daily only on confirmed-nominal windows), ablation frozen-after-warm-up,
  exploratory none; legacy pipeline scaler kept for reproducibility;
- short warm-up with a-priori generic initial features;
- continual feature selection: weekly tail-F0.1 re-evaluation on labelled
  history, hysteresis, max 1 swap, segment log;
- shared feature cache across arms.

v3 (12 Dec 2026): feature-mode unsupervised-commissioning -- filters 1+2
(sanity/redundancy clustering, mRMR informativeness/stability with block
bootstrap) on confirmed-nominal commissioning windows only, set frozen
for the whole mission, no swaps. Commissioning excluded from evaluation.

Defaults preserve the v1 behaviour (legacy scaler, legacy post-warm-up
feature selection, warm-up 180).
"""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from spaceai.benchmark import ESABenchmark
from spaceai.benchmark.benchmark import Benchmark
from spaceai.data import ESAMissions
from spaceai.models.detectors.threshold_detector import ThresholdDetector
from spaceai.preprocessing import get_feature_extractor
from spaceai.preprocessing.feature_extractors.statistics_feature_extractor import tail_f01_score
from utils.incremental_scaler import IncrementalMeanStdScaler
from utils.model_creators import get_dpmm_classifier, get_gmm_classifier
from utils.unsupervised_feature_selection import select_unsupervised
from utils.reproducibility import set_seed

# A-priori generic initial set: domain preference order already encoded in
# StatisticsFeatureExtractor.select_features (PREFERENCE_ORDER top 5).
DEFAULT_INITIAL_FEATURES = ("spectral_centroid,trend_slope,dom_freq_energy,"
                            "root_mean_square,cusum_deviation")


def load_stream(base_dir, channel):
    bench = ESABenchmark(run_id="tmp", exp_dir="/tmp", mission=ESAMissions.MISSION_1.value,
                         data_root=base_dir, save_metadata=False)
    parts = []
    for train in (True, False):
        ds = bench.load_channel(channel, train=train, overlapping_train=False)
        parts.append((np.asarray(ds.data).flatten().astype(np.float64),
                      np.asarray(ds.timestamps), np.asarray(ds.labels).astype(int)))
    data = np.concatenate([p[0] for p in parts])
    ts = np.concatenate([p[1] for p in parts])
    labels = np.concatenate([p[2] for p in parts])
    order = np.argsort(ts, kind="stable")
    data, ts, labels = data[order], ts[order], labels[order]
    keep = np.ones(len(ts), bool); keep[1:] = ts[1:] != ts[:-1]
    return data[keep], ts[keep], labels[keep]


def build_days(data, ts, labels, window=50):
    dates = pd.to_datetime(ts).normalize()
    days = []
    for date, idx in pd.Series(np.arange(len(data))).groupby(dates):
        idx = idx.values
        segs, labs, starts = [], [], []
        for s in range(0, len(idx) - window + 1, window):
            ii = idx[s:s+window]
            if ii[-1] - ii[0] != window - 1:
                continue
            segs.append(data[ii]); labs.append(int(labels[ii].max())); starts.append(int(ii[0]))
        if segs:
            days.append(dict(date=str(pd.Timestamp(date).date()), segments=np.array(segs),
                             labels=np.array(labs), starts=np.array(starts),
                             point_start=int(idx[0]), point_end=int(idx[-1]),
                             point_labels=labels[idx]))
    return days


def extract_features(days, channel, max_days, cache_dir):
    """All 29 base_statistics features per window; optional shared cache."""
    n_total = sum(len(d["segments"]) for d in days)
    cache_path = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(cache_dir, f"{channel}_max{max_days}_features.npz")
        if os.path.exists(cache_path):
            with np.load(cache_path) as z:
                X = pd.DataFrame(z["X"], columns=[str(c) for c in z["columns"]])
            if len(X) == n_total:
                print(f"[feature-cache] hit {cache_path} rows={len(X)}", flush=True)
                _assign_features(days, X)
                return None, X
            print(f"[feature-cache] stale {cache_path} rows={len(X)}!={n_total}, recomputing", flush=True)
    ext = get_feature_extractor("base_statistics", window_size=50, stride=50, max_features=5)
    all_segs = np.concatenate([d["segments"] for d in days])
    feats = []
    for i in range(0, len(all_segs), 20000):
        feats.append(ext.transform(all_segs[i:i+20000]))
    X = pd.concat(feats, ignore_index=True)
    if cache_path:
        np.savez(cache_path, X=X.values.astype(np.float64),
                 columns=np.array(list(X.columns)))
        print(f"[feature-cache] wrote {cache_path} rows={len(X)}", flush=True)
    _assign_features(days, X)
    return ext, X


def _assign_features(days, X):
    pos = 0
    for d in days:
        d["features_all"] = X.iloc[pos:pos+len(d["segments"])].reset_index(drop=True)
        d["X_all"] = d["features_all"].values.astype(np.float64)
        pos += len(d["segments"])
        del d["segments"]  # raw windows no longer needed; saves ~116MB/channel lifelong


def make_clf(args):
    scaler_mode = None if args.scaler == "legacy" else "none"
    if args.model == "dpmm":
        clf, _ = get_dpmm_classifier(args.covariance or "unit", "likelihood_threshold", [],
            base_params=dict(dynamic_scaling=args.dynamic, scaler_window=1000, n_clusters=100,
                num_iterations=args.iterations, lr=0.5, alpha_dp=args.alpha_dp, var_prior=3.0,
                var_prior_strength=1.0, mu_prior_strength=0.001, quantile=0.001,
                return_likelihood=True),
            scaler_mode=scaler_mode)
    else:
        cov = args.covariance or ("spherical" if args.update_mode == "incremental" else "full")
        clf, _ = get_gmm_classifier(base_params=dict(
            dynamic_scaling=args.dynamic, scaler_window=1000,
            n_components=args.n_components,
            covariance_type=cov, reg_covar=args.reg_covar, max_iter=200, n_init=1,
            random_state=args.seed), scaler_mode=scaler_mode,
            online=(args.update_mode == "incremental"))
    return clf


def intervals_from_labels(y):
    idx = np.where(y == 1)[0]
    if len(idx) == 0: return []
    splits = np.where(np.diff(idx) > 1)[0]
    groups = np.split(idx, splits + 1)
    return [(int(g[0]), int(g[-1])) for g in groups]


def _even_sample(X, n):
    if len(X) <= n: return X
    return X[np.linspace(0, len(X) - 1, n).astype(int)]


def run(args):
    if args.update_mode == "incremental":
        if args.model == "gmm" and args.covariance not in ("", "spherical"):
            raise ValueError("incremental GMM online-EM requires covariance=spherical")
        if args.scaler == "legacy":
            raise ValueError("update-mode=incremental requires scaler in "
                             "{incremental,frozen,none} (pipeline scaler must "
                             "be passthrough so the persistent DPMM sees "
                             "runner-scaled features)")
        if args.mode != "continual":
            raise ValueError("update-mode=incremental requires mode=continual")
    if args.mode == "frozen" and args.feature_mode == "continual":
        raise ValueError("feature-mode=continual requires mode=continual "
                         "(a swap refits the extractor)")
    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    t_start = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    summary = []
    for channel in args.channels.split(","):
        data, ts, labels = load_stream(args.base_dir, channel)
        days = build_days(data, ts, labels)
        if args.max_days: days = days[:args.max_days]
        ext, Xall = extract_features(days, channel, args.max_days, args.feature_cache_dir)
        columns = list(Xall.columns)
        col_idx = {c: i for i, c in enumerate(columns)}
        warmup_days = args.commissioning_days if args.feature_mode == "unsupervised-commissioning" else args.warmup_days
        warm = days[:warmup_days]

        # --- feature set initialisation ---
        if args.feature_mode == "legacy":
            if ext is None:
                ext = get_feature_extractor("base_statistics", window_size=50, stride=50, max_features=5)
            Xw = pd.concat([d["features_all"] for d in warm], ignore_index=True)
            yw = np.concatenate([d["labels"] for d in warm])
            selected = list(ext.select_features(Xw, yw).columns)
        else:
            selected = [c.strip() for c in args.initial_features.split(",") if c.strip()]
            missing = [c for c in selected if c not in col_idx]
            if missing:
                raise ValueError(f"initial features not in FEATURE_MAP: {missing}")
        selection_diag = None
        if args.feature_mode == "unsupervised-commissioning":
            # nominal-only; last commissioning day excluded (labels not yet
            # arrived under the 1-day operator delay)
            comm = warm[:-1] if len(warm) > 1 else warm
            Xn, dn = [], []
            for di_c, d in enumerate(comm):
                m = d["labels"] == 0
                Xn.append(d["X_all"][m]); dn.extend([di_c] * int(m.sum()))
            selected, selection_diag = select_unsupervised(
                np.concatenate(Xn), columns, np.array(dn), k=args.n_features)
            print(f"[unsup-commissioning] {channel} commissioning={warmup_days}d "
                  f"nominal={selection_diag['n_nominal_windows']} selected={selected}", flush=True)
        initial_selected = list(selected)
        sel_idx = np.array([col_idx[c] for c in selected], dtype=int)

        # --- labelled reservoirs (all features) from warm-up ---
        reservoir = np.concatenate([d["X_all"][d["labels"] == 0] for d in warm]) \
            if warm else np.empty((0, len(columns)))
        anomaly_reservoir = np.concatenate([d["X_all"][d["labels"] == 1] for d in warm]) \
            if warm and any((d["labels"] == 1).any() for d in warm) else np.empty((0, len(columns)))
        if len(reservoir) < 100:
            print(f"[warn] {channel} warm-up confirmed nominals={len(reservoir)} (<100)", flush=True)

        # --- scaler (runner-owned except legacy) ---
        scaler = None
        if args.scaler in ("incremental", "frozen"):
            scaler = IncrementalMeanStdScaler(tau_days=args.scaler_tau_days, mode=args.scaler)
            scaler.fit_initial(reservoir)

        def scale(X_all_rows):
            Xsel = X_all_rows[:, sel_idx]
            if scaler is None:  # legacy (pipeline scales) or none (identity)
                return Xsel
            return scaler.transform(Xsel, columns=sel_idx)

        def sample_reservoir(n):
            if len(reservoir) <= n: return reservoir
            return reservoir[rng.choice(len(reservoir), n, replace=False)]

        def fit_model(extra_nominal_all=None):
            clf = make_clf(args)
            replay = sample_reservoir(args.sample_size)
            Xfit_all = replay if extra_nominal_all is None or len(extra_nominal_all) == 0 \
                else np.concatenate([replay, extra_nominal_all])
            Xfit = scale(Xfit_all)
            clf.fit(Xfit, np.zeros(len(Xfit), dtype=int))
            return clf

        def calib_scores(clf):
            return np.asarray(clf.predict(scale(sample_reservoir(args.calibration_size))),
                              dtype=np.float64).flatten()

        clf = fit_model()
        partial_logs = []
        detector = ThresholdDetector(quantile=args.quantile, smoothing_alpha=args.alpha,
                                     threshold_alpha=args.threshold_alpha)
        cur_calib = calib_scores(clf)
        detector.fit(cur_calib)

        feature_log = [dict(day=-1, date=warm[-1]["date"] if warm else None,
                            event="initial", selected=list(selected),
                            n_nominal_labelled=int(len(reservoir)),
                            n_anomaly_labelled=int(len(anomaly_reservoir)),
                            selection_diag=selection_diag)]
        scaler_traj = []
        segment_id = 0

        def maybe_reselect(di, date):
            """Weekly continual feature selection. Returns True on swap."""
            nonlocal selected, sel_idx, segment_id
            if len(anomaly_reservoir) < args.min_anomaly_windows or len(reservoir) < 500:
                feature_log.append(dict(day=di, date=date, event="reselect_skipped",
                    reason=f"anomaly_labelled={len(anomaly_reservoir)}<"
                           f"{args.min_anomaly_windows} or nominal<500",
                    selected=list(selected)))
                return False
            Xn = _even_sample(reservoir, 5000)
            Xa = _even_sample(anomaly_reservoir, 5000)
            Xh = np.concatenate([Xn, Xa])
            yh = np.concatenate([np.zeros(len(Xn), int), np.ones(len(Xa), int)])
            scores = tail_f01_score(Xh, yh)
            score_of = {c: float(scores[col_idx[c]]) for c in columns}
            worst = min(selected, key=lambda c: score_of[c])
            candidates = sorted((c for c in columns if c not in selected),
                                key=lambda c: score_of[c], reverse=True)
            chosen = None
            for cand in candidates:
                if score_of[cand] < 0.4 or score_of[cand] < score_of[worst] + args.hysteresis:
                    break
                # correlation filter vs current set (as in batch selection)
                corrs = [abs(np.corrcoef(Xh[:, col_idx[cand]], Xh[:, col_idx[c]])[0, 1])
                         for c in selected if c != worst]
                if corrs and max(corrs) > 0.8:
                    continue
                chosen = cand
                break
            if chosen is None:
                feature_log.append(dict(day=di, date=date, event="reselect_no_swap",
                    worst=worst, worst_score=score_of[worst],
                    best_candidate=candidates[0] if candidates else None,
                    best_candidate_score=score_of[candidates[0]] if candidates else None,
                    selected=list(selected),
                    n_nominal_labelled=int(len(reservoir)),
                    n_anomaly_labelled=int(len(anomaly_reservoir))))
                return False
            old = list(selected)
            selected = [chosen if c == worst else c for c in selected]
            sel_idx = np.array([col_idx[c] for c in selected], dtype=int)
            segment_id += 1
            feature_log.append(dict(day=di, date=date, event="swap",
                out=worst, out_score=score_of[worst], in_=chosen,
                in_score=score_of[chosen], selected_before=old,
                selected=list(selected), segment=segment_id,
                n_nominal_labelled=int(len(reservoir)),
                n_anomaly_labelled=int(len(anomaly_reservoir))))
            print(f"[feature-swap] {channel} day {di} {date}: {worst} "
                  f"({score_of[worst]:.3f}) -> {chosen} ({score_of[chosen]:.3f})", flush=True)
            return True

        eval_days = days[warmup_days:]
        point_offset = 0
        y_pred_points, y_true_points = [], []
        test_scores_all, day_index, win_starts, win_ends, segment_index = [], [], [], [], []
        calib_all, calib_day, thresholds, fit_times = [], [], [], []
        fp_by_month = {}
        pending = None
        for di, day in enumerate(eval_days):
            scores = np.asarray(clf.predict(scale(day["X_all"])), dtype=np.float64).flatten()
            binary = detector.detect(scores)
            thresholds.append(float(detector.threshold))
            calib_all.append(cur_calib.astype(np.float32))
            calib_day.extend([di] * len(cur_calib))
            test_scores_all.append(scores.astype(np.float32))
            day_index.extend([di] * len(scores))
            segment_index.append(segment_id)
            local_starts = day["starts"] - day["point_start"] + point_offset
            win_starts.extend(local_starts.tolist())
            win_ends.extend((local_starts + 49).tolist())
            y_pred = np.zeros(len(day["point_labels"]), dtype=int)
            for s, b in zip(day["starts"] - day["point_start"], binary):
                if b: y_pred[s:s+50] = 1
            y_pred_points.append(y_pred); y_true_points.append(day["point_labels"])
            month = day["date"][:7]
            fp_by_month[month] = fp_by_month.get(month, 0) + int(((y_pred == 1) & (day["point_labels"] == 0)).sum())
            point_offset += len(day["point_labels"])
            if scaler is not None and di % 30 == 0:
                scaler_traj.append(dict(day=di, date=day["date"],
                    mean={c: float(scaler.mean_[col_idx[c]]) for c in selected},
                    std={c: float(scaler.std_[col_idx[c]]) for c in selected},
                    n_updates=scaler.n_updates_))

            # labels of previous day arrive now (delay=1); updates gated
            # ONLY by these operator labels, never by predictions.
            fit_t = 0.0
            if pending is not None and (args.mode == "continual" or args.scaler == "incremental"):
                t0 = time.time()
                nominal = pending["X_all"][pending["labels"] == 0]
                anomalous = pending["X_all"][pending["labels"] == 1]
                # Incremental replay ablation: sample BEFORE adding the new
                # day to the reservoir, otherwise the new day can appear in
                # both replay and the explicit nominal batch (double count).
                # Historical refit-replay order below is intentionally kept.
                incremental_replay = None
                if (args.mode == "continual" and args.update_mode == "incremental"
                        and args.incremental_replay_size > 0):
                    incremental_replay = sample_reservoir(args.incremental_replay_size)
                if len(nominal):
                    reservoir = np.concatenate([reservoir, nominal])[-args.buffer_size:]
                    if scaler is not None:
                        scaler.update(nominal)
                if len(anomalous):
                    anomaly_reservoir = np.concatenate([anomaly_reservoir, anomalous])[-20000:]
                if args.mode == "continual" and args.update_mode == "incremental":
                    # Persistent extractor object, one incremental step on yesterday's
                    # confirmed nominals (+ optional replay ablation).
                    dpmm_step = clf.model.named_steps[args.model]
                    upd_all = nominal
                    if incremental_replay is not None:
                        upd_all = np.concatenate([incremental_replay, nominal])
                    # Scaler-coordinate convention (declared): with
                    # scaler=incremental the update batch is scaled by the
                    # scaler AFTER its EMA update on this same confirmed
                    # nominal day, while accumulated DPMM eta was formed in
                    # earlier scaler coordinates.  The frozen-scaler pilot
                    # arm isolates this coordinate-drift effect; the
                    # historical default is unchanged.
                    if len(upd_all):
                        log = dpmm_step.partial_fit(
                            scale(upd_all), rho=args.partial_rho,
                            forgetting=args.partial_forgetting,
                            n_steps=args.partial_steps,
                            hoffman_kappa=(args.partial_hoffman_kappa
                                           if args.partial_hoffman_kappa > 0 else None),
                            hoffman_tau0=args.partial_hoffman_tau0)
                        partial_logs.append(dict(day=di, date=pending["date"], **log))
                elif args.mode == "continual":
                    clf = fit_model(nominal)
                # frozen model + incremental scaler: recalibrate threshold only
                cur_calib = calib_scores(clf)
                detector.fit(cur_calib)
                if (args.feature_mode == "continual" and args.mode == "continual"
                        and (di + 1) % args.reselect_every_days == 0):
                    if maybe_reselect(di, day["date"]):
                        # feature meaning changed: batch refit even in
                        # incremental mode, partial_fit resumes on new model
                        clf = fit_model(nominal)
                        partial_logs.append(dict(day=di, date=day["date"],
                                                 event="feature_swap_batch_refit"))
                        cur_calib = calib_scores(clf)
                        detector.fit(cur_calib)
                fit_t = time.time() - t0
            fit_times.append(fit_t)
            pending = day
            if di % 365 == 0:
                print(f"{channel} day {di}/{len(eval_days)} {day['date']} thr={detector.threshold:.4g} elapsed={time.time()-t_start:.0f}s", flush=True)

        y_pred_all = np.concatenate(y_pred_points); y_true_all = np.concatenate(y_true_points)
        true_iv = intervals_from_labels(y_true_all)
        pred_iv = Benchmark.process_pred_anomalies(y_pred_all, 2)
        metrics = Benchmark.compute_metrics(true_iv, pred_iv, total_length=len(y_true_all))
        n_swaps = sum(1 for e in feature_log if e["event"] == "swap")
        row = dict(channel_id=channel, model=args.model, mode=args.mode, dynamic=args.dynamic,
                   scaler=args.scaler, scaler_tau_days=args.scaler_tau_days,
                   feature_mode=args.feature_mode, covariance=args.covariance or
                   ("unit" if args.model == "dpmm" else ("spherical" if args.update_mode=="incremental" else "full")),
                   warmup_days=warmup_days, commissioning_days=warmup_days if args.feature_mode=="unsupervised-commissioning" else 0,
                   eval_days=len(eval_days),
                   initial_features=",".join(initial_selected),
                   selected_features=",".join(selected), n_feature_swaps=n_swaps,
                   fit_time_mean_s=float(np.mean([t for t in fit_times if t > 0])) if any(fit_times) else 0.0,
                   runtime_s=time.time()-t_start, **{k: metrics[k] for k in
                   ["true_positives","false_positives","false_negatives","precision","recall","f1","f0.5","tnr","precision_corrected","corrected_f1","corrected_f0.5"] if k in metrics})
        summary.append(row)
        scores_dir = os.path.join(args.out_dir, "scores_daily"); os.makedirs(scores_dir, exist_ok=True)
        eval_ts = np.concatenate([ts[d["point_start"]:d["point_end"]+1] for d in eval_days])
        ts_ns = pd.to_datetime(eval_ts).asi8
        np.savez_compressed(os.path.join(scores_dir, f"{channel}.npz"),
            test_scores=np.concatenate(test_scores_all), day_index=np.array(day_index, np.int32),
            window_start_idx=np.array(win_starts, np.int32), window_end_idx=np.array(win_ends, np.int32),
            calibration_scores=np.concatenate(calib_all), calibration_day_index=np.array(calib_day, np.int32),
            threshold_online=np.array(thresholds), true_intervals_point=np.array(true_iv, np.int64).reshape(-1,2),
            segment_index=np.array(segment_index, np.int32),
            scaler_mean_final=scaler.mean_ if scaler is not None else np.array([]),
            scaler_std_final=scaler.std_ if scaler is not None else np.array([]),
            feature_columns=np.array(columns),
            test_length=np.array(len(y_true_all)), timestamps_start_ns=np.array(ts_ns[0]),
            timestamps_delta=np.diff(ts_ns).astype(np.int64)//1_000_000_000,
            fp_by_month_json=np.array(json.dumps(fp_by_month)))
        with open(os.path.join(args.out_dir, f"feature_log_{channel}.json"), "w") as f:
            json.dump(dict(feature_log=feature_log, scaler_trajectory=scaler_traj), f, indent=2)
        if partial_logs:
            with open(os.path.join(args.out_dir, f"partial_fit_log_{channel}.json"), "w") as f:
                json.dump(partial_logs, f, indent=2, default=str)
        print(json.dumps(row, default=str), flush=True)
    meta = vars(args); meta.update(quantile_online=args.quantile, smoothing_alpha_online=args.alpha,
                                   threshold_alpha_online=args.threshold_alpha, pred_buffer=2,
                                   scaler_coordinate_convention=(
                                       "incremental update batch scaled after EMA update on same confirmed nominal day; frozen arm isolates coordinate drift"
                                       if args.update_mode == "incremental" else "historical refit-replay"))
    with open(os.path.join(args.out_dir, "scores_daily", "scores_meta.json"), "w") as f: json.dump(meta, f, indent=2, default=str)
    pd.DataFrame(summary).to_csv(os.path.join(args.out_dir, "results.csv"), index=False)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base-dir", default="/home/hatch/workspace/space-ai-rerun/datasets/esa")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--channels", default="channel_41")
    p.add_argument("--model", choices=["dpmm","gmm"], required=True)
    p.add_argument("--mode", choices=["frozen","continual"], required=True)
    p.add_argument("--dynamic", type=int, default=1, help="legacy pipeline scaler only")
    p.add_argument("--scaler", choices=["legacy","incremental","frozen","none"], default="legacy")
    p.add_argument("--scaler-tau-days", type=float, default=60.0)
    p.add_argument("--feature-mode", choices=["legacy","frozen","continual","unsupervised-commissioning"], default="legacy")
    p.add_argument("--commissioning-days", type=int, default=90, help="unsupervised-commissioning only; overrides warm-up, excluded from evaluation")
    p.add_argument("--n-features", type=int, default=5)
    p.add_argument("--initial-features", default=DEFAULT_INITIAL_FEATURES)
    p.add_argument("--covariance", default="", help="dpmm: unit/diagonal/full; gmm: full/diag/spherical")
    p.add_argument("--n-components", type=int, default=10, help="GMM components (sweep 5/10/20)")
    p.add_argument("--reg-covar", type=float, default=1e-6, help="GMM reg_covar")
    p.add_argument("--alpha-dp", type=float, default=3.0, help="DPMM alpha_dp (historical default 3.0)")
    p.add_argument("--reselect-every-days", type=int, default=7)
    p.add_argument("--min-anomaly-windows", type=int, default=50)
    p.add_argument("--hysteresis", type=float, default=0.05)
    p.add_argument("--feature-cache-dir", default="")
    p.add_argument("--warmup-days", type=int, default=180)
    p.add_argument("--max-days", type=int, default=0)
    p.add_argument("--sample-size", type=int, default=1000)
    p.add_argument("--calibration-size", type=int, default=500)
    p.add_argument("--buffer-size", type=int, default=100000)
    p.add_argument("--iterations", type=int, default=50)
    p.add_argument("--quantile", type=float, default=2.5)
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--threshold-alpha", type=float, default=0.5)
    p.add_argument("--update-mode", choices=["refit-replay", "incremental"],
                   default="refit-replay",
                   help="refit-replay (default) = historical behaviour; "
                        "incremental = persistent DPMM/GMM-online partial_fit, no replay "
                        "unless --incremental-replay-size > 0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--partial-rho", type=float, default=1.0)
    p.add_argument("--partial-forgetting", type=float, default=0.99)
    p.add_argument("--partial-steps", type=int, default=1)
    p.add_argument("--partial-hoffman-kappa", type=float, default=0.0,
                   help=">0 enables Hoffman schedule rho_t=(tau0+t)^-kappa")
    p.add_argument("--partial-hoffman-tau0", type=float, default=1.0)
    p.add_argument("--incremental-replay-size", type=int, default=0,
                   help="replay ablation in incremental mode: 0/100/1000")
    run(p.parse_args())
