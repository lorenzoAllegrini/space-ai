"""Continual validation runner (stage 1): DPMM vs GMM, same system.

Builds exactly the batch pipeline of run_pipeline.py (segmentator ->
SFE -> PhaseSplitter calibration -> supervised data_filter ->
base_classifier -> ThresholdDetector) and adds continual phases:
feature selection frozen (transform only), replay buffer of
label-confirmed nominal features, delayed operator labels handled by
Benchmark.test_continual(label_delay=...).

Config keys (YAML, beyond the usual run_pipeline ones):
    continual_mode: frozen | continual   (default continual)
    label_delay: int experiences         (default 1)
    experience_size: e.g. "30D"          (default "30D")
    pred_buffer: int                     (default 2, as batch)
    buffer_size / sample_size / half_life: replay buffer settings
"""
import logging
import warnings

from utils.args import parse_exp_args
from utils.dataset_exp import get_dataset_benchmark
from utils.model_creators import create_classifier
from utils.reproducibility import set_seed

from spaceai.preprocessing import TimeSeriesSplitter, get_feature_extractor
from spaceai.benchmark.callbacks import SystemMonitorCallback, CallbackHandler
from spaceai.benchmark import ESABenchmark
from spaceai.models.anomaly_pipeline.anomaly_classifier import (
    AnomalyDetectionPipeline, PipelineStep, PhaseConfig)
from spaceai.models.detectors import ThresholdDetector, MoLooKDEDetector
from spaceai.models.replay import TimeDecayReplayBuffer
from spaceai.models.replay.buffer_handler import BufferHandler
from spaceai.model_selection import PhaseSplitter

warnings.simplefilter("ignore", FutureWarning)


def run_exp(args, other_args=None):
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    logging.getLogger('matplotlib').setLevel(logging.WARNING)
    logging.getLogger('PIL').setLevel(logging.WARNING)

    set_seed(getattr(args, 'seed', 42))

    wrapper_params = getattr(args, 'wrapper_params', {}) or {}
    calibration_perc = getattr(args, 'calibration_perc',
                               wrapper_params.get('calibration_perc', 0.3))
    filter_valid = getattr(args, 'filter_valid', wrapper_params.get(
        'filter_valid', wrapper_params.get('filter_valid_for_detector', False)))
    continual_mode = getattr(args, 'continual_mode', 'continual')
    label_delay = int(getattr(args, 'label_delay', 1))
    experience_size = getattr(args, 'experience_size', '30D')
    pred_buffer = int(getattr(args, 'pred_buffer', 2))

    detector_params = getattr(args, 'detector_params', {}) or {}
    if args.detector == "threshold":
        detector = ThresholdDetector(
            **{**dict(threshold=None, filter_valid=filter_valid),
               **detector_params})
    elif args.detector == "molookde":
        detector = MoLooKDEDetector(
            **{**dict(alpha=0.001, filter_valid=filter_valid),
               **detector_params})
    else:
        detector = None
        args.detector = "no_detector"

    handler = CallbackHandler([SystemMonitorCallback()], call_every_ms=100)
    if detector is not None:
        detector.callback_handler = handler

    run_id = getattr(args, 'run_id', None) or (
        f"continual_{args.model}_{continual_mode}")
    date_overrides = {}
    for date_key in ["train_start_date", "train_end_date",
                     "test_start_date", "test_end_date"]:
        if hasattr(args, date_key) and getattr(args, date_key):
            date_overrides[date_key] = getattr(args, date_key)

    benchmark = get_dataset_benchmark(
        dataset_name=args.dataset,
        data_path=args.base_dir,
        exp_dir=args.exp_dir,
        run_id=run_id,
        mission_id=args.mission_id,
        save_metadata=getattr(args, 'save_metadata', False),
        save_scores=getattr(args, 'save_scores', False),
        **date_overrides
    )
    channels = benchmark.channels if args.channels is None else args.channels
    if isinstance(channels, str):
        channels = [c.strip() for c in channels.split(",")]

    def _build_pipeline():
        ts_splitter = TimeSeriesSplitter(
            window_size=args.window_size,
            step_size=args.step_size,
            min_window=getattr(args, 'min_window', None) or 100,
            max_window=getattr(args, 'max_window', None) or 500,
            perc_step_size=getattr(args, 'perc_step_size', None) or 1.0,
            callback_handler=handler)
        feature_extractor = get_feature_extractor(
            args.feature_extractor,
            window_size=args.window_size,
            stride=args.step_size,
            n_kernel=getattr(args, 'n_kernel', None),
            **getattr(args, 'feature_extraction_params',
                      getattr(args, 'fe_params', {}) or {}),
            callback_handler=handler)
        clf, _ = create_classifier(args, other_args)
        clf.callback_handler = handler

        phase_splitter = PhaseSplitter(
            phases={"calibration": calibration_perc})
        replay_buffer = TimeDecayReplayBuffer(
            max_size=int(getattr(args, 'buffer_size', 100000)),
            half_life_segments=int(getattr(args, 'half_life', 10000)),
            callback_handler=handler)
        replay_buffer.sample_size = int(getattr(args, 'sample_size', 5000))
        buffer_handler = BufferHandler(buffer=replay_buffer)

        steps = [
            PipelineStep(
                name="ts_splitter", processor=ts_splitter,
                phases={"train": None, "predict": None,
                        "train_continual": None}
            ) if getattr(args, 'segmentator', True) else None,
            PipelineStep(
                name="feature_extractor", processor=feature_extractor,
                phases={
                    "train": PhaseConfig(method="fit_transform",
                                         supervised=True),
                    "predict": "transform",
                    # Frozen feature selection in continual updates.
                    "train_continual": PhaseConfig(method="transform",
                                                   supervised=True),
                }),
            PipelineStep(
                name="phase_splitter", processor=phase_splitter,
                phases={
                    "train": PhaseConfig(method="split", supervised=True),
                    "calibration": PhaseConfig(method="switch_phase",
                                               supervised=True),
                    "train_continual": PhaseConfig(method="split",
                                                   supervised=True),
                    "calibration_continual": PhaseConfig(
                        method="switch_phase", supervised=True),
                }),
            PipelineStep(
                name="data_filter", processor=detector,
                phases={
                    "train": PhaseConfig(method="filter", supervised=True),
                    "calibration": PhaseConfig(method="filter",
                                               supervised=True),
                    "train_continual": PhaseConfig(method="filter",
                                                   supervised=True),
                    "calibration_continual": PhaseConfig(
                        method="filter", supervised=True),
                }) if detector else None,
            PipelineStep(
                name="buffer_collector", processor=buffer_handler,
                phases={
                    # Initial nominal calibration features seed the buffer;
                    # each continual calibration adds the previous
                    # experience's label-confirmed nominal features.
                    "calibration": PhaseConfig(method="collect_nominal",
                                               supervised=True),
                    "calibration_continual": PhaseConfig(
                        method="collect_nominal", supervised=True),
                }),
            PipelineStep(
                name="buffer_sampler", processor=buffer_handler,
                phases={
                    "train_continual": PhaseConfig(method="sample",
                                                   supervised=True),
                }),
            PipelineStep(
                name="base_classifier", processor=clf,
                phases={
                    "train": PhaseConfig(method="fit", supervised=True),
                    "calibration": PhaseConfig(method="predict",
                                               supervised=True),
                    "predict": "predict",
                    "train_continual": PhaseConfig(method="fit",
                                                   supervised=True),
                    "calibration_continual": PhaseConfig(
                        method="predict", supervised=True),
                }),
            PipelineStep(
                name="detector", processor=detector,
                phases={
                    "calibration": PhaseConfig(method="fit",
                                               supervised=True),
                    "calibration_continual": PhaseConfig(
                        method="fit", supervised=True),
                    "predict": "detect",
                }) if detector else None,
        ]
        return AnomalyDetectionPipeline(
            steps=[s for s in steps if s],
            eval_perc=None,
            phase_map={"fit": ["train", "calibration"],
                       "predict": ["predict"]})

    for channel_name in channels:
        pipeline = _build_pipeline()
        fitted_classifier, _ = benchmark.fit_channel(
            channel_id=channel_name, classifier=pipeline)
        if continual_mode == "continual":
            pipeline.phase_map["fit"] = ["train_continual",
                                         "calibration_continual"]
        benchmark.test_continual(
            channel_id=channel_name,
            classifier=fitted_classifier,
            experience_size=experience_size,
            label_delay=label_delay,
            update=(continual_mode == "continual"),
            pred_buffer=pred_buffer,
            overlapping_train=bool(getattr(args, 'overlapping_train', False)),
        )

    if isinstance(benchmark, ESABenchmark):
        benchmark.compute_global_event_metrics(channels=channels)


def main():
    args, other_args = parse_exp_args()
    run_exp(args, other_args)


if __name__ == "__main__":
    main()
