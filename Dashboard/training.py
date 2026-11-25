import time
from dataclasses import dataclass
from datetime import datetime

import polars as pl
from pdmdata.tasks.types import TabularSplit

from constants import TrainConfig
from data import prepare_batch
from metrics import score
from models import create_model


@dataclass(frozen=True)
class ModelResult:
    scores: dict[str, dict[str, float]]   # {"validation": {"RMSE": ...}, "test": {...}}
    predictions: pl.DataFrame             # split, unit_number, cycle, RUL, prediction
    estimator: object                     # trained sklearn model


@dataclass(frozen=True)
class RunResult:
    config: TrainConfig
    features: tuple[str, ...]
    models: dict[str, ModelResult]
    started_at: datetime
    duration_s: float


def run(config: TrainConfig) -> RunResult:
    started_at = datetime.now()
    start = time.perf_counter()

    data = prepare_batch(config)
    eval_splits = {"test": data.test}
    if data.validation is not None:
        eval_splits = {"validation": data.validation, "test": data.test}

    models = {name: _train_model(name, config, data.train, eval_splits) for name in config.models}

    return RunResult(
        config=config,
        features=data.train.feature_columns,
        models=models,
        started_at=started_at,
        duration_s=time.perf_counter() - start,
    )


def _train_model(
    name: str,
    config: TrainConfig,
    train: TabularSplit,
    eval_splits: dict[str, TabularSplit],
) -> ModelResult:
    model = create_model(name, config.random_state)
    model.fit(train.X().to_numpy(), train.y().to_numpy())

    n_features = len(train.feature_columns)

    scores = {}
    predictions = []
    for split_name, split in eval_splits.items():
        prediction = model.predict(split.X().to_numpy())
        scores[split_name] = score(config.metrics, split.y().to_numpy(), prediction, n_features)
        predictions.append(
            split.frame.select(
                pl.lit(split_name).alias("split"),
                split.entity_column,
                split.time_column,
                pl.col(split.target_column).cast(pl.Float64),
                pl.Series("prediction", prediction),
            )
        )

    return ModelResult(scores=scores, predictions=pl.concat(predictions), estimator=model)
