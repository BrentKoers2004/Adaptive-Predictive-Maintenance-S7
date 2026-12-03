"""
Online experiment as a grid of independent jobs: seed x stream x model.
Every job of one seed sees exactly the same stream, so methods are compared on equal data.
Results are tidy tables with the grid dimensions as columns, so a new dimension
(e.g. a drift detector) is one extra column instead of an extra nesting level.

Var explanations
X = the whole tabel with features and time colums, all rows with all columns
y = the whole column with RUL
x = a single row as a dict
y_true = a single RUL anwser as a int.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

import polars as pl
from joblib import Parallel, delayed
from river import compose, preprocessing, stream

from constants import OnlineConfig, PreparedDataOnline
from data import prepare_online
from drift import build_stream, engine_order
from metrics import add_stream_metrics, drift_start, score_phases
from models import ONLINE_MODELS
from seeds import SeedPlan, seed_plan

# Stream names, also the order in the results
DRIFT, CONTROL = "drift", "control"
# Clock columns for simulate_qa, not features for the model
TIME_COLUMNS = ("stream_time", "failure_time")


@dataclass(frozen=True)
class Job:
    # One cell of the experiment grid
    seed: int
    stream: str
    model: str


@dataclass(frozen=True)
class SeedStreams:
    # Everything that is shared by all jobs of one seed
    plan: SeedPlan
    streams: dict[str, pl.DataFrame]   # stream name -> stream rows
    drift_start: int | None            # stream_time of the first drifted row, None without drift


@dataclass(frozen=True)
class JobResult:
    job: Job
    predictions: pl.DataFrame
    scores: pl.DataFrame
    estimator: object | None           # only kept when asked, Forest is large to send between processes


@dataclass(frozen=True)
class OnlineRunResult:
    config: OnlineConfig
    features: tuple[str, ...]
    seeds: pl.DataFrame                # seed, drift_start
    scores: pl.DataFrame               # seed, model, stream, phase, metric, value
    predictions: pl.DataFrame          # seed, model, stream, stream_time, aligned_time, ..., stream metrics
    estimators: dict[Job, object]      # trained river model per job, empty unless kept
    started_at: datetime
    duration_s: float


Progress = Callable[[int, int], None]  # (jobs done, jobs total)


def run_experiment(config: OnlineConfig, keep_models: bool = False, n_jobs: int = -1,
                   progress: Progress | None = None) -> OnlineRunResult:
    started_at = datetime.now()
    start = time.perf_counter()

    # Data does not depend on the seed, prepare it once
    data = prepare_online(config)
    features = data.base.feature_columns

    seeds = {seed: build_seed_streams(data, config, seed) for seed in config.seeds}
    jobs = experiment_grid(config, seeds)

    results = _execute(jobs, seeds, features, config, keep_models, n_jobs, progress)

    # Results in grid order, independent of which process finished first
    ordered = [results[job] for job in jobs]
    return OnlineRunResult(
        config=config,
        features=features,
        seeds=pl.DataFrame(
            {"seed": list(seeds), "drift_start": [s.drift_start for s in seeds.values()]},
            schema={"seed": pl.Int64, "drift_start": pl.Int64},
        ),
        # Relaxed: incremental has a float concept column, the control stream an integer one
        scores=pl.concat([r.scores for r in ordered], how="vertical_relaxed"),
        predictions=pl.concat([r.predictions for r in ordered], how="vertical_relaxed"),
        estimators={r.job: r.estimator for r in ordered if r.estimator is not None},
        started_at=started_at,
        duration_s=time.perf_counter() - start,
    )


def build_seed_streams(data: PreparedDataOnline, config: OnlineConfig, seed: int) -> SeedStreams:
    plan = seed_plan(seed)
    # One engine order per seed, shared by the drift and control stream:
    # up to the drift both streams contain exactly the same engines in the same order
    order = engine_order(data, plan)

    streams = {}
    if config.drift is not None:
        streams[DRIFT] = build_stream(data, order, config.drift, config.rul_cap)
    streams[CONTROL] = build_stream(data, order, None, config.rul_cap)

    first_drift = drift_start(streams[DRIFT]) if DRIFT in streams else None
    return SeedStreams(plan=plan, streams=streams, drift_start=first_drift)


def experiment_grid(config: OnlineConfig, seeds: dict[int, SeedStreams]) -> list[Job]:
    # Every combination of seed, stream and model; extend here when a new dimension is added
    return [
        Job(seed=seed, stream=stream_name, model=model)
        for seed, seed_streams in seeds.items()
        for stream_name in seed_streams.streams
        for model in config.models
    ]


def run_job(job: Job, stream_frame: pl.DataFrame, features: tuple[str, ...], model_seed: int,
            first_drift: int | None, config: OnlineConfig, keep_model: bool) -> JobResult:
    # Every job starts with a new, empty model
    model = create_online_model(job.model, model_seed)
    result = run_online(stream_frame, features, model)
    n_features = len(features)

    # Control is split at the same moment, so both streams compare the same positions
    phases = score_phases(result, first_drift, config.metrics, n_features)
    scores = pl.DataFrame(
        [
            {"phase": phase, "metric": metric, "value": value}
            for phase, values in phases.items()
            for metric, value in values.items()
        ],
        schema={"phase": pl.String, "metric": pl.String, "value": pl.Float64},
    )

    # Time relative to the drift of this seed, so seeds can be averaged on one axis.
    # Without drift every seed starts at 0, so stream_time is already aligned.
    aligned = pl.col("stream_time") - (first_drift or 0)
    predictions = add_stream_metrics(result, n_features, config.window).with_columns(
        aligned.alias("aligned_time"),
    )

    return JobResult(
        job=job,
        predictions=_with_job_columns(predictions, job),
        scores=_with_job_columns(scores, job),
        estimator=model if keep_model else None,
    )


def _execute(jobs: list[Job], seeds: dict[int, SeedStreams], features: tuple[str, ...],
             config: OnlineConfig, keep_models: bool, n_jobs: int,
             progress: Progress | None) -> dict[Job, JobResult]:
    tasks = (
        delayed(run_job)(
            job,
            seeds[job.seed].streams[job.stream],
            features,
            seeds[job.seed].plan.model,
            seeds[job.seed].drift_start,
            config,
            keep_models,
        )
        for job in jobs
    )
    # Jobs are independent, so they run in parallel; n_jobs=1 runs in this process
    results = {}
    for result in Parallel(n_jobs=n_jobs, return_as="generator_unordered")(tasks):
        results[result.job] = result
        if progress is not None:
            progress(len(results), len(jobs))
    return results


def _with_job_columns(frame: pl.DataFrame, job: Job) -> pl.DataFrame:
    # Grid dimensions first, so every result table starts with the same key columns
    return frame.select(
        pl.lit(job.seed, dtype=pl.Int64).alias("seed"),
        pl.lit(job.model).alias("model"),
        pl.lit(job.stream).alias("stream"),
        pl.all(),
    )


def run_online(stream_frame: pl.DataFrame, features: tuple[str, ...], model):
    # The model is made by the caller, so it can be kept and saved after the stream

    # These are the features with two added timecolumns, river requires them als internal clock
    X = stream_frame.select(*features, *TIME_COLUMNS)
    # The answers RUL, without the features
    y = stream_frame["RUL"]

    predictions = [None] * stream_frame.height

    for i, x, y_true in stream.simulate_qa(
        stream.iter_polars(X, y), moment="stream_time", delay=label_delay
    ):
        if y_true is None:
            # Question: engine is still running, only predict
            # An empty Forest returns None, the other models 0; use 0 so all models start the same
            prediction = model.predict_one(x)
            predictions[i] = 0.0 if prediction is None else prediction
        else:
            # Answer: engine has failed, label is known, now learn
            model.learn_one(x, y_true)

    # One prediction per stream row, next to the true RUL
    return stream_frame.select(
        "stream_time", "unit_number", "cycle", "concept", "RUL"
    ).with_columns(pl.Series("prediction", predictions))


def create_online_model(name: str, random_state: int):
    # Discard keeps the column order of the stream; Select iterates over a set, so its feature
    # order (and float rounding) depends on the hash seed of the process and is not reproducible
    return compose.Discard(*TIME_COLUMNS) | preprocessing.StandardScaler() | ONLINE_MODELS[name](random_state)


# Delayed learning function. Label is revealed when the engine fails.
def label_delay(x: dict, y) -> int:
    return x["failure_time"] - x["stream_time"] + 1
