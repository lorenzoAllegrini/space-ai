"""Base benchmark class for anomaly detection benchmarks."""
from __future__ import annotations
import matplotlib.pyplot as plt

import bisect
import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import more_itertools as mit
import numpy as np
import pandas as pd  # type: ignore

from spaceai.models.legacy.anomaly_classifier import AnomalyClassifier
from spaceai.preprocessing import TimeSeriesSplitter

import matplotlib
matplotlib.use('Agg')


class Benchmark:
    """Base class for benchmark runners."""

    def __init__(
        self,
        run_id: str,
        exp_dir: str,
        data_root: str = "datasets",
        save_metadata: bool = True,
        save_scores: bool = False,
    ):
        """Initialize the benchmark.

        Args:
            run_id (str): The ID of the run.
            exp_dir (str): The directory where experiments are stored.
            data_root (str): The root directory of the dataset.
            save_metadata (bool): If False, stops saving degradation plots, intervals JSON and feature CSVs.
            save_scores (bool): If True, saves the raw per-channel scores
                (calibration + test) to ``run_dir/scores/{channel_id}.npz``
                for offline threshold/smoothing sweeps. Independent of
                ``save_metadata``; default False keeps runs unchanged.
        """
        self.run_id = run_id
        self.exp_dir = exp_dir
        self.data_root: str = data_root
        self.save_metadata: bool = save_metadata
        self.save_scores: bool = save_scores
        self.results_filename: str = "results.csv"
        self.all_results: List[Dict[str, Any]] = []
        self.processed_channels: set[str] = set()
        self.channel_fit_metrics: Dict[str, Dict[str, Any]] = {}

        self.trained_classifiers: Dict[str, Any] = {}
        self.global_results: Dict[str, Any] = {
            "channel_id": "GLOBAL_EVENT_LEVEL"}
        self.event_labels_global: List[Any] = []
        self.predicted_events_global: List[Any] = []
        self.global_y_pred: Optional[np.ndarray] = None

    def reset(self) -> None:
        """Reset all accumulated state so the benchmark can be reused for a new pass."""
        self.results_filename = "results.csv"
        self.all_results = []
        self.processed_channels = set()
        self.channel_fit_metrics = {}
        self.trained_classifiers = {}
        self.global_results = {"channel_id": "GLOBAL_EVENT_LEVEL"}
        self.event_labels_global = []
        self.predicted_events_global = []
        self.global_y_pred = None

    def set_classifier(self, channel_id: str, classifier: Any):
        """Manually inject a pre-trained classifier into the benchmark state.

        Args:
            channel_id (str): The ID of the channel.
            classifier (Any): The pre-trained model/classifier instance.
        """
        self.trained_classifiers[channel_id] = classifier

    def recover_global_state(self):
        """Recover global state from experiment directory."""
        if os.path.exists(self.run_dir):
            for channel_id in self.get_default_channels():
                if channel_id in self.processed_channels:
                    continue

                json_path = os.path.join(
                    self.run_dir, f"{channel_id}_intervals.json")
                if not os.path.exists(json_path):
                    continue
                with open(json_path) as f:
                    intervals = json.load(f)

                self.event_labels_global.extend(
                    [(pd.Timestamp(s), pd.Timestamp(e)) for s, e in intervals["true_intervals"]])
                self.predicted_events_global.extend(
                    [(pd.Timestamp(s), pd.Timestamp(e)) for s, e in intervals["pred_intervals"]])
                self.processed_channels.add(channel_id)
        else:
            raise ValueError(
                f"No global state found in {self.run_dir}. Please train all channels first.")

    @staticmethod
    def merge_intervals(
        intervals: List[Tuple[int, int]]
    ) -> List[Tuple[int, int]]:
        """Merge overlapping intervals."""
        if not intervals:
            return []

        events = []
        for interval in intervals:
            events.extend([(interval[0], 1), (interval[1], -1)])

        events.sort(key=lambda e: (e[0], -e[1]))
        current_depth = 0
        curr_start = 0

        res = []
        for event in events:
            if current_depth == 0 and event[1] == 1:
                curr_start = event[0]

            current_depth += event[1]

            if current_depth == 0:
                res.append((curr_start, event[0]))

        return res

    def compute_global_event_metrics(
        self,
        channels: Optional[List[str]] = None,
        time_aware: bool = True,
        recover_state: bool = True,
    ) -> Dict[str, Any]:
        """Compute aggregated event-level metrics from internally accumulated state.

        This should be called AFTER all channels have been trained and tested
        (via train_channel_* and test_channel_* methods), which populate
        self.event_labels_global and self.predicted_events_global.

        Args:
            channels: List of channel IDs (used for temporal normalization).
            time_aware: Whether to normalize intervals to a common time axis.

        Returns:
            Dict[str, Any]: Global event-level metrics.
        """
        if channels is None:
            channels = self.get_default_channels()

        if len(self.processed_channels) < len(channels):
            self.recover_global_state()

        report_results = self.global_results.copy()
        for metric in [m for m in report_results.keys() if m.endswith(("cpu", "mem"))]:
            report_results[metric] /= max(len(channels), 1)

        event_labels = Benchmark.merge_intervals(self.event_labels_global)
        predicted_events = Benchmark.merge_intervals(
            self.predicted_events_global)

        adtqc_metrics = Benchmark.adtqc_score(event_labels, predicted_events)
        report_results.update(adtqc_metrics)

        min_start_time, min_period = self.get_global_temporal_params(channels)

        if time_aware and min_start_time is not None and min_period is not None:
            event_labels = [
                (
                    int((pd.Timestamp(s) - min_start_time).total_seconds() / min_period),
                    int((pd.Timestamp(e) - min_start_time).total_seconds() / min_period)
                ) for s, e in event_labels
            ]

            predicted_events = [
                (
                    int((pd.Timestamp(s) - min_start_time).total_seconds() / min_period),
                    int((pd.Timestamp(e) - min_start_time).total_seconds() / min_period)
                ) for s, e in predicted_events
            ]
        efficacy_metrics = Benchmark.compute_metrics(
            event_labels, predicted_events)
        report_results.update(efficacy_metrics)

        logging.debug("Global Event-Level Results: %s", report_results)

        self.all_results.append(report_results)
        pd.DataFrame.from_records(self.all_results).to_csv(
            os.path.join(self.run_dir, self.results_filename), index=False
        )

        if getattr(self, "global_y_pred", None) is not None:
            import numpy as np
            ids = np.arange(14728321, 14728321 + len(self.global_y_pred))
            submission_df = pd.DataFrame(
                {'id': ids, 'is_anomaly': self.global_y_pred})
            submission_df.to_csv(os.path.join(
                self.run_dir, "global_submission.csv"), index=False)

        return self.global_results

    @staticmethod
    def _evaluate_predictions(classifier: AnomalyClassifier, data: Any, true_intervals: List[Any], y_pred: np.ndarray, pred_buffer: int = 1) -> Dict[str, float]:
        """Process predictions into intervals and compute metrics vs ground truth."""
        pred_intervals = Benchmark.process_pred_anomalies(y_pred, pred_buffer)

        true_intervals_ts = classifier.map_to_timestamps(data, true_intervals)
        pred_intervals_ts = classifier.map_to_timestamps(data, pred_intervals)

        return Benchmark.compute_metrics(
            true_intervals, pred_intervals, total_length=len(y_pred),
            true_anomalies_ts=true_intervals_ts, pred_anomalies_ts=pred_intervals_ts
        )

    def fit_channel(
        self,
        channel_id: str,
        classifier: AnomalyClassifier,
        **kwargs
    ) -> Dict[str, Any]:
        """Trains the anomaly classifier for a given channel and saves it to state."""

        train_channel = self.load_channel(channel_id, train=True, **kwargs)
        logging.debug(
            "Fitting the anomaly classifier for channel %s...", channel_id)

        chan_results_dir = os.path.join(
            self.run_dir, channel_id) if self.save_metadata else None
        if chan_results_dir:
            os.makedirs(chan_results_dir, exist_ok=True)

        metrics = classifier.fit(train_channel, results_dir=chan_results_dir)
        
        self.channel_fit_metrics[channel_id] = metrics
        self.trained_classifiers[channel_id] = classifier

        os.makedirs(self.run_dir, exist_ok=True)
        classifier_path = os.path.join(
            self.run_dir, f"classifier-{channel_id}.pt")
        classifier.save(classifier_path)

        self._update_global_state(channel_id, metrics)

        return classifier, metrics

    def _finalize_channel_results(
        self,
        channel_id: str,
        classifier: AnomalyClassifier,
        test_dataset: Any,
        y_pred: np.ndarray,
        y_true: Optional[np.ndarray] = None,
        extra_metrics: Optional[Dict[str, Any]] = None,
        pred_buffer: int = 1,
        challenge: bool = False,
    ) -> Tuple[Dict[str, Any], List[Any], List[Any]]:
        """Shared logic for computing metrics, saving results, and updating global state.

        Used by both ``test_channel`` and ``test_continual``.
        """
        pred_anomalies = Benchmark.process_pred_anomalies(y_pred, pred_buffer)

        if y_true is not None:
            # Use provided aligned labels
            idx_true = np.where(y_true == 1)[0]
            test_anomalies = [[int(g[0]), int(g[-1])] for g in [list(group)
                                                                for group in mit.consecutive_groups(idx_true)]] if idx_true.size > 0 else []
        else:
            # Fallback to dataset labels (legacy or test_channel without explicit y)
            test_anomalies = classifier.prepare_labels(test_dataset)

        true_anomaly_intervals_ts = classifier.map_to_timestamps(
            test_dataset, test_anomalies)
        pred_intervals_ts = classifier.map_to_timestamps(
            test_dataset, pred_anomalies)

        all_metrics = Benchmark.compute_metrics(
            test_anomalies, pred_anomalies, total_length=len(y_pred),
            true_anomalies_ts=true_anomaly_intervals_ts, pred_anomalies_ts=pred_intervals_ts
        )

        results: Dict[str, Any] = {"channel_id": channel_id, **all_metrics}

        if channel_id in self.channel_fit_metrics:
            results.update(self.channel_fit_metrics[channel_id])

        if extra_metrics:
            results.update(extra_metrics)

        self.processed_channels.add(channel_id)

        logging.debug("Results for channel %s: %s", channel_id, results)

        self.all_results.append(results)

        os.makedirs(self.run_dir, exist_ok=True)
        pd.DataFrame.from_records(self.all_results).to_csv(
            os.path.join(self.run_dir, self.results_filename), index=False
        )

        if challenge:
            y_pred_pointwise = np.zeros(len(test_dataset.data), dtype=int)
            for s, e in pred_intervals_ts:
                y_pred_pointwise[max(0, int(s)):min(
                    len(y_pred_pointwise), int(e) + 1)] = 1

            ids = np.arange(14728321, 14728321 + len(y_pred_pointwise))
            submission_df = pd.DataFrame(
                {'id': ids, 'is_anomaly': y_pred_pointwise})
            chan_results_dir = os.path.join(self.run_dir, channel_id)
            if self.global_y_pred is None:
                self.global_y_pred = y_pred_pointwise.copy()
            else:
                self.global_y_pred = np.maximum(self.global_y_pred, y_pred_pointwise)

            os.makedirs(chan_results_dir, exist_ok=True)
            submission_df.to_csv(os.path.join(chan_results_dir, "submission.csv"), index=False)

        if self.save_metadata:

            try:
                y_true_pointwise = np.zeros(len(y_pred), dtype=int)
                for start, end in test_anomalies:
                    y_true_pointwise[max(0, int(start)):min(
                        len(y_pred), int(end) + 1)] = 1

                plot_path = os.path.join(
                    self.run_dir, f"{channel_id}_degradation.png")
                window_size = max(min(len(y_pred) // 10, 2000), 100)
                Benchmark.save_degradation_plot(
                    channel_id, y_true_pointwise, y_pred, plot_path, window_size)
            except Exception as e:
                logging.warning(
                    "Could not save degradation plot for %s: %s", channel_id, e)

        if true_anomaly_intervals_ts or pred_intervals_ts:
            self._update_global_state(
                channel_id, results, true_anomaly_intervals_ts, pred_intervals_ts)
            self._update_global_state(channel_id, results, true_anomaly_intervals_ts, pred_intervals_ts)
            self._save_feature_scores(channel_id, results)

        # Persist raw scores for offline threshold/smoothing sweeps. Only
        # for the full-test pass (not the temporal-validation pass, which
        # writes validation_results.csv). Never let this break the run.
        if self.save_scores and self.results_filename == "results.csv":
            try:
                self._save_channel_scores(
                    channel_id, classifier, test_dataset, y_pred,
                    test_anomalies, true_anomaly_intervals_ts, pred_buffer)
            except Exception as e:
                logging.warning(
                    "Could not save scores for %s: %s", channel_id, e)

        return results, true_anomaly_intervals_ts, pred_intervals_ts

    def _save_channel_scores(
        self,
        channel_id: str,
        classifier: Any,
        test_dataset: Any,
        y_pred: np.ndarray,
        test_anomalies: List[Any],
        true_anomaly_intervals_ts: List[Any],
        pred_buffer: int,
    ) -> None:
        """Save raw calibration/test scores for one channel to an .npz file.

        Captures exactly what the ThresholdDetector received (raw, pre-EWMA,
        post nominal filtering on calibration), the test window indices,
        the true intervals as computed by the benchmark, and the test
        timestamps, so threshold/smoothing can be swept offline without
        refitting (see examples/sweep_threshold_offline.py).
        """
        detector = None
        for step in getattr(classifier, "steps", []) or []:
            if getattr(step, "name", None) == "detector":
                detector = getattr(step, "processor", None)
                break

        calibration_scores = getattr(detector, "last_calibration_scores_", None)
        test_scores = getattr(detector, "last_test_scores_", None)
        window_indices = getattr(classifier, "last_test_indices_", None)
        if calibration_scores is None or test_scores is None or window_indices is None:
            logging.warning(
                "save_scores: no raw scores recorded for %s "
                "(detector=%s); skipping score saving for this channel.",
                channel_id, type(detector).__name__ if detector is not None else None)
            return

        # Timestamps are stored delta-encoded: the full int64-ns array
        # compresses poorly (~36 MB/channel on ESA) while deltas on a
        # regular resampling grid are near-constant (<1 MB).
        timestamps = getattr(test_dataset, "timestamps", None)
        if timestamps is not None and len(timestamps) > 0:
            timestamps_ns = pd.DatetimeIndex(
                pd.to_datetime(timestamps)).asi8.astype(np.int64)
            timestamps_start_ns = np.int64(timestamps_ns[0])
            deltas_ns = np.diff(timestamps_ns)
            if np.all(timestamps_ns % 1_000_000_000 == 0):
                timestamps_delta = (deltas_ns // 1_000_000_000).astype(np.int32)
                timestamps_delta_unit = "s"
            else:
                timestamps_delta = deltas_ns.astype(np.int64)
                timestamps_delta_unit = "ns"
        else:
            timestamps_start_ns = np.int64(0)
            timestamps_delta = np.empty(0, dtype=np.int32)
            timestamps_delta_unit = "s"

        def _intervals_ts_ns(intervals):
            if not intervals:
                return np.empty((0, 2), dtype=np.int64)
            return np.array(
                [[pd.Timestamp(s).value, pd.Timestamp(e).value]
                 for s, e in intervals], dtype=np.int64)

        scores_dir = os.path.join(self.run_dir, "scores")
        os.makedirs(scores_dir, exist_ok=True)
        np.savez_compressed(
            os.path.join(scores_dir, f"{channel_id}.npz"),
            calibration_scores=np.asarray(calibration_scores, dtype=np.float64),
            test_scores=np.asarray(test_scores, dtype=np.float64),
            test_window_indices=np.asarray(window_indices, dtype=np.int32),
            true_intervals_point=np.asarray(
                test_anomalies, dtype=np.int64).reshape(-1, 2),
            true_intervals_ts_ns=_intervals_ts_ns(true_anomaly_intervals_ts),
            timestamps_start_ns=timestamps_start_ns,
            timestamps_delta=timestamps_delta,
            timestamps_delta_unit=np.array(timestamps_delta_unit),
            test_length=np.int64(len(y_pred)),
            threshold_online=np.float64(
                detector.threshold if detector.threshold is not None else np.nan),
            last_ewma_online=np.float64(
                detector._last_ewma if detector._last_ewma is not None else np.nan),
            quantile_online=np.float64(detector.quantile),
            smoothing_alpha_online=np.float64(detector.smoothing_alpha),
            threshold_alpha_online=np.float64(detector.threshold_alpha),
            pred_buffer=np.int64(pred_buffer),
        )

        meta_path = os.path.join(scores_dir, "scores_meta.json")
        if not os.path.exists(meta_path):
            min_start_time, min_period = self.get_global_temporal_params(
                [channel_id])
            meta = {
                "format_version": 1,
                "run_id": self.run_id,
                "detector": type(detector).__name__,
                "quantile_online": float(detector.quantile),
                "smoothing_alpha_online": float(detector.smoothing_alpha),
                "threshold_alpha_online": float(detector.threshold_alpha),
                "pred_buffer": int(pred_buffer),
                "min_start_time": (
                    pd.Timestamp(min_start_time).isoformat()
                    if min_start_time is not None else None),
                "min_period_s": (
                    float(min_period) if min_period is not None else None),
                "score_convention": "higher = more anomalous",
            }
            with open(meta_path, "w") as f:
                json.dump(meta, f, indent=2)

    def test_channel(
        self,
        channel_id: str,
        pred_buffer: int = 2,
        classifier: Optional[AnomalyClassifier] = None,
        extra_metrics: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> Tuple[Dict[str, Any], List[Any], List[Any]]:
        """Tests the fitted anomaly classifier for a given channel using internal state."""

        if classifier is None:
            if channel_id not in self.trained_classifiers:
                logging.warning(
                    "Classifier for channel %s not found in state.", channel_id)
                return {"channel_id": channel_id}, [], []
            classifier = self.trained_classifiers[channel_id]

        challenge = kwargs.get("challenge", False)
        continual = kwargs.get("continual", False)

        test_channel = self.load_channel(channel_id, train=False, **kwargs)

        logging.debug("Predicting the test data for channel %s...", channel_id)

        chan_results_dir = os.path.join(
            self.run_dir, channel_id) if self.save_metadata else None
        if chan_results_dir:
            os.makedirs(chan_results_dir, exist_ok=True)

        y_pred, y_true_aligned, metrics = classifier.predict(test_channel, y=getattr(
            test_channel, "labels", None), results_dir=chan_results_dir)

        return self._finalize_channel_results(
            channel_id, classifier, test_channel, y_pred, y_true=y_true_aligned,
            extra_metrics={**(metrics or {}), **(extra_metrics or {})},
            pred_buffer=pred_buffer,
            challenge=challenge,
        )

    def test_continual(
        self,
        channel_id: str,
        classifier: Optional[AnomalyClassifier] = None,
        experience_size: Union[int, str, pd.Timedelta] = 500,
        label_delay: int = 0,
        update: bool = True,
        pred_buffer: int = 1,
        overlapping_train: bool = False,
    ) -> Dict[str, Any]:
        """Simulate continual real-time streaming telemetry and compute
        the same metrics as ``test_channel`` for comparability.

        The AnomalyClassifier needs to be fitted on the training set before
        executing this method.

        Args:
            label_delay: Number of experiences to wait before fitting on
                an experience, modelling delayed operator labels. With
                ``label_delay=1`` experience ``t`` is predicted with a
                model fitted up to experience ``t-2``; experience ``t-1``
                (labels now arrived) is fitted after predicting ``t``,
                before predicting ``t+1``. The last ``label_delay``
                experiences are never fitted. Default 0 reproduces the
                historical predict-then-fit-same-experience behaviour.
            update: If False, never fit during streaming (frozen model,
                same experience segmentation and evaluation). Used as
                frozen control / batch-equivalence check.
            pred_buffer: Interval-merging buffer passed to the shared
                final evaluation. Default 1 preserves historical
                behaviour; batch ``test_channel`` defaults to 2.
            overlapping_train: Forwarded to ``load_channel``. Default
                False preserves historical behaviour.
        """
        import time as _time

        if classifier is None:
            if channel_id not in self.trained_classifiers:
                logging.warning(
                    "Classifier for channel %s not found in state.", channel_id)
                return {"channel_id": channel_id}
            classifier = self.trained_classifiers[channel_id]

        test_dataset = self.load_channel(
            channel_id, train=False, overlapping_train=overlapping_train)
        
        experience_splitter = TimeSeriesSplitter(window_size=experience_size, step_size=experience_size, include_remainder=True, ignore_gaps=True)
        splitted = experience_splitter.segment_dataset(test_dataset, return_subsets=True)

        logging.info(
            "Streaming dataset for channel %s experience by experience...", channel_id)

        experience_log = {}
        all_predictions = []
        all_point_labels = []
        timestamps = getattr(test_dataset, "timestamps", None)

        prev_end_idx = None
        prev_end_time = None
        # FIFO of past experiences waiting for their operator labels.
        pending = []  # list of (experience_index, data, point_labels)

        for i, (data, point_labels, (start_idx, end_idx)) in enumerate(zip(splitted.segments, splitted.labels, splitted.segment_indices)):
            
            start_time = timestamps[int(start_idx)] if timestamps is not None else f"idx={start_idx}"
            end_time = timestamps[int(end_idx)] if timestamps is not None else f"idx={end_idx}"
            
            # print(f"\n{'='*20}")
            # if prev_end_idx is not None:
            #     gap_len = start_idx - prev_end_idx
            #     if gap_len > 1:
            #         print(f"[EXPERIENCE GAP] Gap of {gap_len} samples between {prev_end_time} and {start_time}.")
            # print(f"[EXPERIENCE {i}] Size: {len(data)} samples | Period: {start_time} to {end_time}")
            # print(f"{'='*20}")
            
            prev_end_idx = end_idx
            prev_end_time = end_time

            fit_time_s = 0.0
            fitted_experience = None
            label_bytes = 0
            if hasattr(classifier, "step"):
                experience_predictions, metrics = classifier.step(
                    data, point_labels)
            else:
                # Inference only on the new experience.
                experience_predictions, experience_true, test_metrics = classifier.predict(
                    data)
                metrics = dict(test_metrics or {})
                pending.append((i, data, point_labels))
                if update:
                    # Fit only on experiences whose labels have arrived:
                    # with label_delay=d, after predicting experience i
                    # the newest fittable experience is i-d.
                    while pending and pending[0][0] <= i - label_delay:
                        fit_idx, fit_data, _fit_labels = pending.pop(0)
                        _t0 = _time.time()
                        train_metrics = classifier.fit(fit_data)
                        fit_time_s += _time.time() - _t0
                        fitted_experience = fit_idx
                        # Operator labels are anomaly intervals: two
                        # int64 timestamps per interval.
                        try:
                            _intervals = classifier.prepare_labels(fit_data)
                            label_bytes += 16 * len(_intervals or [])
                        except Exception:
                            pass
                        if train_metrics:
                            metrics.update(train_metrics)



            all_predictions.extend(experience_predictions)
            all_point_labels.extend(point_labels)

            true_forward_intervals = classifier.prepare_labels(data)
            exp_metrics = self._evaluate_predictions(
                classifier, data, true_forward_intervals, experience_predictions,
                pred_buffer=pred_buffer)
            exp_metrics.update(
                {k: v for k, v in metrics.items() if k not in exp_metrics})
            # Continual-protocol bookkeeping (not part of final metrics).
            exp_metrics["experience_index"] = i
            exp_metrics["start_time"] = str(start_time)
            exp_metrics["end_time"] = str(end_time)
            exp_metrics["n_points"] = int(len(experience_predictions))
            exp_metrics["fit_time_s"] = float(fit_time_s)
            exp_metrics["fitted_experience"] = fitted_experience
            exp_metrics["label_bytes"] = int(label_bytes)
            # Detector threshold / replay buffer size, if reachable.
            for _step in getattr(classifier, "steps", []) or []:
                _proc = getattr(_step, "processor", None)
                _thr = getattr(_proc, "threshold", None)
                if isinstance(_thr, (int, float)):
                    exp_metrics["detector_threshold"] = float(_thr)
                _buf = getattr(_proc, "buffer", None)
                if _buf is not None:
                    try:
                        exp_metrics["replay_buffer_size"] = int(len(_buf))
                    except Exception:
                        pass
            experience_log[f"experience_{i}"] = exp_metrics

            os.makedirs(self.run_dir, exist_ok=True)
            with open(os.path.join(self.run_dir, f"{channel_id}_stream_history.json"), "w") as f:
                json.dump(experience_log, f, indent=2, default=str)

            np.savez_compressed(
                os.path.join(
                    self.run_dir, f"{channel_id}_streaming_results.npz"),
                predictions=np.array(all_predictions),
                labels=np.array(all_point_labels),
            )

        logging.info("Streaming for channel %s completed.", channel_id)

        y_pred_all = np.array(all_predictions)
        y_true_all = np.array(all_point_labels)

        results, _, _ = self._finalize_channel_results(
            channel_id, classifier, test_dataset, y_pred_all, y_true=y_true_all,
            pred_buffer=pred_buffer,
        )

        with open(os.path.join(self.run_dir, f"{channel_id}_stream_history.json"), "w") as f:
            json.dump(experience_log, f, indent=2, default=str)

        return results


    def _save_feature_scores(self, channel_id, metrics):
        """Helper to save feature importance scores from metrics/metadata."""
        if not metrics:
            return
            
        metadata = metrics.get("metadata", {})
        if metadata and "feature_importance_scores" in metadata:
            try:
                chan_results_dir = os.path.join(self.run_dir, channel_id)
                os.makedirs(chan_results_dir, exist_ok=True)
                
                scores = metadata["feature_importance_scores"]
                scores_df = pd.DataFrame(scores, columns=['feature_name', 'importance_score'])
                scores_save_path = os.path.join(chan_results_dir, "feature_scores.csv")
                scores_df.to_csv(scores_save_path, index=False)
                logging.info("Feature scores for %s saved to %s", channel_id, scores_save_path)
            except Exception as e:
                logging.warning("Could not save feature scores for %s: %s", channel_id, e)

    def _update_global_state(self, channel_id, metrics, true_intervals=None, pred_intervals=None):
        for k, v in metrics.items():
            if k.endswith(("time", "cpu", "mem")):
                self.global_results[k] = self.global_results.get(k, 0) + v
            elif "start_date" in k:
                self.global_results[k] = min(self.global_results.get(k, v), v)
            elif "end_date" in k:
                self.global_results[k] = max(self.global_results.get(k, v), v)
            elif k not in self.global_results and not isinstance(v, (list, tuple, dict)):
                if k not in ["precision", "recall", "f1", "true_positives", "false_positives",
                             "false_negatives", "n_anomalies", "n_detected", "tnr",
                             "test_length", "test_negatives", "detected_negatives",
                             "precision_corrected", "corrected_f0.5", "corrected_f1"]:
                    self.global_results[k] = v

        if true_intervals is not None and pred_intervals is not None:
            self.event_labels_global.extend(true_intervals)
            self.predicted_events_global.extend(pred_intervals)

            if self.save_metadata:
                with open(os.path.join(self.run_dir, f"{channel_id}_intervals.json"), "w") as f:
                    json.dump({
                        "pred_intervals": [[str(s), str(e)] for s, e in pred_intervals],
                        "true_intervals": [[str(s), str(e)] for s, e in true_intervals],
                    }, f, indent=2)

    @staticmethod
    def save_degradation_plot(
        channel_id: str,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        save_path: str,
        window_size: int = 2000,
    ):
        false_positives = (y_pred == 1) & (y_true == 0)
        false_negatives = (y_pred == 0) & (y_true == 1)

        cum_fp = np.cumsum(false_positives)
        cum_fn = np.cumsum(false_negatives)
        fp_rolling_rate = pd.Series(false_positives).rolling(
            window=window_size).mean() * 100

        n_points = len(y_pred)
        x_axis = np.arange(n_points)

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
        
        ax1.plot(x_axis, cum_fp, label='Cumulative False Positives', color='red', linewidth=2)
        ax1.plot(x_axis, cum_fn, label='Cumulative False Negatives', color='orange', linewidth=2)
        ax1.set_title(f"[{channel_id}] Cumulative Errors over Time ({n_points} points)")
        ax1.set_ylabel("Total Error Count")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2.plot(x_axis, fp_rolling_rate,
                 label=f'Rolling FPR (window {window_size})', color='purple')
        ax2.set_title(f"[{channel_id}] Rolling False Positive Rate")
        ax2.set_xlabel("Time step")
        ax2.set_ylabel("FPR (%)")
        ax2.legend(loc="upper right", frameon=True, shadow=True)
        ax1.grid(True, alpha=0.3)
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close(fig)

    @staticmethod
    def process_pred_anomalies(
        y_pred: np.ndarray, pred_buffer: int
    ) -> List[List[int]]:
        """Process predicted anomalies by grouping consecutive indices and applying buffer."""
        y_pred = np.atleast_1d(y_pred)
        pred_anomalies = np.where(y_pred == 1)[0]

        if len(pred_anomalies) > 0:

            groups = [list(group)
                      for group in mit.consecutive_groups(pred_anomalies)]
            buffered_intervals = [
                [max(0, int(group[0] - pred_buffer)),
                 min(len(y_pred) - 1, int(group[-1] + pred_buffer))]
                for group in groups
            ]

            merged_intervals: List[List[int]] = []
            for interval in sorted(buffered_intervals, key=lambda x: x[0]):
                if not merged_intervals or interval[0] > merged_intervals[-1][1]:
                    merged_intervals.append(interval)
                else:
                    merged_intervals[-1][1] = max(merged_intervals[-1]
                                                  [1], interval[1])

            return merged_intervals
        else:
            return []

    @staticmethod
    def compute_metrics(
        true_anomalies: List[Tuple[int, int]],
        pred_anomalies: List[Tuple[int, int]],
        total_length: Optional[int] = None,
        true_anomalies_ts: Optional[List[Tuple[Any, Any]]] = None,
        pred_anomalies_ts: Optional[List[Tuple[Any, Any]]] = None,
    ) -> Dict[str, Any]:
        """Compute all range-level classification metrics including corrected variants.

        Computes base metrics (TP, FP, FN, precision, recall, F1) and
        TNR-corrected metrics (corrected precision, corrected F0.5, corrected F1).

        Args:
            true_anomalies (List[Tuple[int, int]]): the true anomaly intervals.
            pred_anomalies (List[Tuple[int, int]]): the predicted anomaly intervals.
            total_length (Optional[int]): the total length of the sequence. If None,
                it is inferred from the maximum endpoint of the intervals.

        Returns:
            Dict[str, Any]: dictionary with all computed metrics.
        """
        results = {
            "n_anomalies": len(true_anomalies),
            "n_detected": len(pred_anomalies),
            "true_positives": 0,
            "false_positives": 0,
            "false_negatives": 0,
        }

        matched_true_seqs = []
        true_indices_grouped = [
            list(range(int(e[0]), int(e[1]) + 1)) for e in true_anomalies]
        true_indices_flat = set(
            i for group in true_indices_grouped for i in group)

        correct_predictions = 0
        for e_seq in pred_anomalies:
            i_anom_predicted = set(range(int(e_seq[0]), int(e_seq[1]) + 1))

            matched_indices = list(i_anom_predicted & true_indices_flat)
            if len(matched_indices) > 0:
                correct_predictions += 1
                for i, gt_indices in enumerate(true_indices_grouped):
                    if any(idx in i_anom_predicted for idx in gt_indices):
                        if i not in matched_true_seqs:
                            matched_true_seqs.append(i)

        results["true_positives"] = len(matched_true_seqs)
        results["false_positives"] = len(pred_anomalies) - correct_predictions
        results["false_negatives"] = len(
            true_anomalies) - results["true_positives"]

        tpfp = results["true_positives"] + results["false_positives"]
        results["precision"] = results["true_positives"] / \
            tpfp if tpfp > 0 else 1
        tpfn = results["true_positives"] + results["false_negatives"]
        results["recall"] = results["true_positives"] / tpfn if tpfn > 0 else 1
        results["f1"] = (
            (
                2
                * (results["precision"] * results["recall"])
                / (results["precision"] + results["recall"])
            )
            if results["precision"] + results["recall"] > 0
            else 0
        )
        results["f0.5"] = (
            (
                (1 + 0.5**2)
                * (results["precision"] * results["recall"])
                / (0.5**2 * results["precision"] + results["recall"])
            )
            if results["precision"] + results["recall"] > 0
            else 0
        )

        if total_length is None:
            total_length = 0
            if true_anomalies:
                total_length = max(total_length, true_anomalies[-1][1])
            if pred_anomalies:
                total_length = max(total_length, pred_anomalies[-1][1])

        indices_pred_grouped = [list(range(e[0], e[1] + 1))
                                for e in pred_anomalies]
        indices_pred_flat = set(
            i for group in indices_pred_grouped for i in group)
        indices_all_flat = true_indices_flat.union(indices_pred_flat)
        n_e = total_length - len(true_indices_flat)
        tn_e = total_length - len(indices_all_flat)

        results["tnr"] = tn_e / n_e if n_e > 0 else 1
        results["test_length"] = total_length
        results["test_negatives"] = n_e
        results["detected_negatives"] = tn_e
        results["precision_corrected"] = results["precision"] * results["tnr"]
        results["corrected_f0.5"] = (
            (
                (1 + 0.5**2)
                * (results["precision_corrected"] * results["recall"])
                / (0.5**2 * results["precision_corrected"] + results["recall"])
            )
            if results["precision_corrected"] + results["recall"] > 0
            else 0
        )
        results["corrected_f1"] = (
            (
                2
                * (results["precision_corrected"] * results["recall"])
                / (results["precision_corrected"] + results["recall"])
            )
            if results["precision_corrected"] + results["recall"] > 0
            else 0
        )

        if true_anomalies_ts is not None and pred_anomalies_ts is not None:
            results.update(Benchmark.adtqc_score(
                true_anomalies_ts, pred_anomalies_ts))

        return results

    @staticmethod
    def timing_curve(x, a, b, exponent):
        assert a >= pd.Timedelta(0)
        assert b >= pd.Timedelta(0)
        if (a == pd.Timedelta(0) or b == pd.Timedelta(0)) and x == pd.Timedelta(0):
            return 1
        if x <= -a or x >= b:
            return 0
        if -a < x <= pd.Timedelta(0):
            return ((x + a)/a)**exponent
        if pd.Timedelta(0) < x < b:
            denom_part = x/(b - x)
            return 1. / (1. + denom_part**exponent)

    @staticmethod
    def adtqc_score(
        label_intervals: List[Tuple],
        pred_intervals: List[Tuple],
        exponent: int = 2,
        segment_duration: pd.Timedelta = pd.Timedelta(0),
    ) -> dict:
        """Compute ADTQC (Anomaly Detection Time-Quality Curve) score.

        Args:
            label_intervals: Sorted, merged list of (start, end) ground truth intervals (timestamps).
            pred_intervals: Sorted, merged list of (start, end) predicted intervals (timestamps).
            exponent: Exponent for the timing curve function.

        Returns:
            Dictionary with adtqc_n_before, adtqc_n_after, adtqc_after_rate, and adtqc_score.
        """
        if not label_intervals:
            return {"adtqc_n_before": 0, "adtqc_n_after": 0,
                    "adtqc_after_rate": np.nan, "adtqc_score": np.nan}

        pred_starts = [pd.Timestamp(s) for s, _ in pred_intervals]

        before_tps = []
        after_tps = []
        curve_scores = []

        for i, (gt_start, gt_end) in enumerate(label_intervals):
            gt_start = pd.Timestamp(gt_start)
            gt_end = pd.Timestamp(gt_end)
            anomaly_length = gt_end - gt_start

            if i > 0:
                prev_start = pd.Timestamp(label_intervals[i - 1][0])
                alpha = min(anomaly_length, gt_start - prev_start)
            else:
                alpha = anomaly_length

            window_start = gt_start - alpha
            idx = bisect.bisect_left(pred_starts, window_start)

            first_detection = None
            search_start = max(0, idx - 1)
            for j in range(search_start, len(pred_intervals)):
                p_start = pd.Timestamp(pred_intervals[j][0])
                p_end = pd.Timestamp(pred_intervals[j][1])

                if p_start >= gt_end:
                    break

                if p_end >= window_start and p_start < gt_end:
                    first_detection = p_start
                    break

            if first_detection is None:
                continue

            latency = (first_detection + segment_duration) - gt_start
            metric_value = Benchmark.timing_curve(
                latency, alpha, anomaly_length, exponent)
            curve_scores.append(metric_value)

            if latency < pd.Timedelta(0):
                before_tps.append(metric_value)
            else:
                after_tps.append(metric_value)

        curve_scores = np.array(curve_scores)

        return {
            "adtqc_n_before": len(before_tps),
            "adtqc_n_after": len(after_tps),
            "adtqc_after_rate": len(after_tps) / len(curve_scores) if len(curve_scores) > 0 else np.nan,
            "adtqc_score": np.mean(curve_scores) if len(curve_scores) > 0 else np.nan,
        }

    def get_default_channels(self) -> List[str]:
        """Get the default list of channels for the benchmark.

        Returns:
            List[str]: list of channel IDs.
        """
        raise NotImplementedError(
            "Subclasses must implement get_default_channels.")

    def get_global_temporal_params(self, channels: List[str]) -> Tuple[Optional[pd.Timestamp], Optional[float]]:
        """Get global start time and period for event-level aggregation.

        Args:
            channels (List[str]): List of channels.

        Returns:
            Tuple[Optional[pd.Timestamp], Optional[float]]: global start time and period.
        """
        raise NotImplementedError(
            "Subclasses must implement get_global_temporal_params.")

    @property
    def run_dir(self) -> str:
        """Returns the directory where the results of this run are stored."""
        return os.path.join(self.exp_dir, self.run_id)
