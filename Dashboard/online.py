import time
from dataclasses import dataclass, replace
from datetime import datetime

import polars as pl
from river import compose, preprocessing, stream

from constants import OnlineConfig
from data import prepare_online
from drift import build_stream
from metrics import add_stream_metrics, drift_start, score_phases
from models import ONLINE_MODELS

"""
Var explanations
X = the whole tabel with features and time colums, all rows with all columns
y = the whole column with RUL
x = a single row as a dict
y_true = a single RUL anwser as a int.
"""


@dataclass(frozen=True)
class OnlineModelResult:
    scores: dict[str, dict[str, dict[str, float]]]   # {"drift": {"voor drift": {"RMSE": ...}, "na drift": {...}}, "control": {...}}
    predictions: pl.DataFrame                        # stream, stream_time, unit_number, cycle, concept, RUL, prediction, stream metrics
    estimators: dict[str, object]                    # trained river model per stream, empty when loaded from disk


@dataclass(frozen=True)
class OnlineRunResult:
    config: OnlineConfig
    features: tuple[str, ...]
    drift_start: int | None                          # stream_time of the first drifted row, None without drift
    models: dict[str, OnlineModelResult]
    started_at: datetime
    duration_s: float


def run_experiment(config: OnlineConfig) -> OnlineRunResult:
    started_at = datetime.now()
    start = time.perf_counter()

    data = prepare_online(config)
    features = data.base.feature_columns

    # Control stream uses the same base engines, only without drift
    streams = {"control": build_stream(data, replace(config, drift=None))}
    if config.drift is not None:
        streams = {"drift": build_stream(data, config), **streams}

    first_drift = drift_start(streams["drift"]) if "drift" in streams else None

    models = {name: _run_model(name, config, features, streams, first_drift) for name in config.models}

    return OnlineRunResult(
        config=config,
        features=features,
        drift_start=first_drift,
        models=models,
        started_at=started_at,
        duration_s=time.perf_counter() - start,
    )


def _run_model(
    name: str,
    config: OnlineConfig,
    features: tuple[str, ...],
    streams: dict[str, pl.DataFrame],
    first_drift: int | None,
) -> OnlineModelResult:
    n_features = len(features)

    scores = {}
    predictions = []
    estimators = {}
    for stream_name, stream_frame in streams.items():
        # Every stream starts with a new, empty model
        model = create_online_model(name, features, config.random_state)
        result = run_online(stream_frame, features, model)
        estimators[stream_name] = model
        # Control is split at the same moment, so both streams compare the same positions
        scores[stream_name] = score_phases(result, first_drift, config.metrics, n_features)
        predictions.append(
            add_stream_metrics(result, n_features, config.window)
            .with_columns(pl.lit(stream_name).alias("stream"))
        )

    # Relaxed: incremental has a float concept column, the control stream an integer one
    return OnlineModelResult(
        scores=scores,
        predictions=pl.concat(predictions, how="vertical_relaxed"),
        estimators=estimators,
    )


def run_online(stream_frame: pl.DataFrame, features: tuple[str, ...], model):
    # The model is made by the caller, so it can be kept and saved after the stream

    # These are the features with two added timecolumns, river requires them als internal clock
    X = stream_frame.select(*features, "stream_time", "failure_time")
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


def create_online_model(name: str, features: tuple[str, ...], random_state: int):
    return compose.Select(*features) | preprocessing.StandardScaler() | ONLINE_MODELS[name](random_state) 

# Delayed learning function. Label is revealed when the engine fails.
def label_delay(x: dict, y) -> int:
    return x["failure_time"] - x["stream_time"] + 1