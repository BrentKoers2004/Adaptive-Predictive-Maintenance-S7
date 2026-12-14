"""
Drift detection on a finished online run, without running the models again.

The detectors see one value per engine: its RMSE, known only after the engine has failed.
Errors per row are no option: they rise and fall with the RUL inside every engine,
so a detector on rows gives an alarm at almost every engine, also without drift.
"""

from collections.abc import Callable
from dataclasses import dataclass

import polars as pl
from river import drift

from online import CONTROL, DRIFT
from seeds import seed_plan

# What an alarm means, also the order in the legend
FOUND, FALSE_ALARM, LATER = "drift gevonden", "vals alarm", "later alarm"

JOB = ["seed", "model", "stream"]


# ---------- Detectors ----------

@dataclass(frozen=True)
class Param:
    # One setting of a detector, the page builds its input field from this
    label: str
    default: float
    min_value: float
    max_value: float
    step: float
    help: str


@dataclass(frozen=True)
class Detector:
    build: Callable[..., object]       # build(seed, **settings) -> new river detector
    params: dict[str, Param]


def adwin(seed: int, delta: float):
    # clock=1 checks after every engine, the default of 32 is meant for thousands of values
    return drift.ADWIN(delta=delta, clock=1, min_window_length=3)


def kswin(seed: int, alpha: float, window_size: int, stat_size: int):
    if window_size < 2 * stat_size:
        raise ValueError("KSWIN: het venster moet minstens twee keer zo groot zijn als het recente deel.")
    return drift.KSWIN(alpha=alpha, window_size=window_size, stat_size=stat_size, seed=seed)


def page_hinkley(seed: int, delta: float, threshold: float):
    # Only increases: a model that gets better is no reason for an alarm
    return drift.PageHinkley(min_instances=5, delta=delta, threshold=threshold, mode="up")


# Dashboard name -> detector. A new method only needs an entry here.
# Defaults: most sensitive tested setting with at most 1 false alarm per 100 engines without drift
# (FD001, Linear and Forest, 10 seeds). How well drift was found played no role in the choice.
DETECTORS = {
    "ADWIN": Detector(adwin, {
        "delta": Param("Delta", 0.5, 0.001, 0.999, 0.05, "Hoger = gevoeliger, maar meer valse alarmen."),
    }),
    "KSWIN": Detector(kswin, {
        "alpha": Param("Alpha", 0.05, 0.001, 0.5, 0.01, "Hoger = gevoeliger, maar meer valse alarmen."),
        "window_size": Param("Venster (motoren)", 30, 4, 200, 1, "KSWIN kan pas alarm geven als dit venster vol is."),
        "stat_size": Param("Recent deel (motoren)", 10, 2, 100, 1, "De laatste motoren, vergeleken met de rest."),
    }),
    "Page-Hinkley": Detector(page_hinkley, {
        "delta": Param("Delta", 5.0, 0.0, 100.0, 1.0, "Stijging (in procentpunt) die nog als normaal telt."),
        "threshold": Param("Drempel", 200.0, 1.0, 2000.0, 25.0, "Lager = gevoeliger, maar meer valse alarmen."),
    }),
}


def default_settings(name: str) -> dict[str, float]:
    return {key: param.default for key, param in DETECTORS[name].params.items()}


# ---------- Signal ----------

def engine_errors(predictions: pl.DataFrame) -> pl.DataFrame:
    # One row per engine, in stream order; offset 1 = first engine with drift
    error = pl.col("prediction") - pl.col("RUL").cast(pl.Float64)
    engines = predictions.group_by(*JOB, "unit_number", maintain_order=True).agg(
        (error ** 2).mean().sqrt().alias("rmse"),
        pl.col("concept").first().cast(pl.Float64),
        # The label of every row in the engine is known from here on
        (pl.col("aligned_time").max() + 1).alias("known_at"),
    ).with_columns(pl.int_range(1, pl.len() + 1).over(JOB).alias("position"))

    # Drift starts at the same position in both streams of a seed
    first_drift = engines.filter((pl.col("stream") == DRIFT) & (pl.col("concept") > 0)).group_by("seed").agg(
        pl.col("position").min().alias("drift_position"),
    )
    return engines.join(first_drift, on="seed", how="left", maintain_order="left").with_columns(
        (pl.col("position") - pl.col("drift_position") + 1).alias("offset"),
    )


def add_signal(engines: pl.DataFrame, warmup: int) -> pl.DataFrame:
    # Error as % of the normal level of the model, so one setting means the same for every model.
    # Normal = second half of the warm-up, in the first half the model has learned almost nothing.
    normal = pl.col("rmse").filter(pl.col("position").is_between(warmup // 2 + 1, warmup)).mean().over(JOB)
    return engines.with_columns((100 * pl.col("rmse") / normal).alias("signal"))


# ---------- Detection ----------

def detect(engines: pl.DataFrame, settings: dict[str, dict[str, float]], warmup: int) -> pl.DataFrame:
    # One row per alarm; settings = detector name -> its settings
    columns = [*JOB, "position", "offset", "known_at", "signal"]
    alarms = []
    for (seed, _, _), rows in engines.filter(pl.col("position") > warmup).group_by(JOB, maintain_order=True):
        values = rows["signal"].to_list()
        for name, values_of_params in settings.items():
            detector = DETECTORS[name].build(seed_plan(seed).detector, **values_of_params)
            hits = []
            for value in values:
                detector.update(value)
                hits.append(detector.drift_detected)
            alarms.append(rows.filter(pl.Series(hits)).select(pl.lit(name).alias("detector"), *columns))
    return pl.concat(alarms)


def label_alarms(alarms: pl.DataFrame, horizon: int) -> pl.DataFrame:
    # Found = first alarm within the horizon after the drift; without drift every alarm is false
    in_horizon = (pl.col("stream") == DRIFT) & pl.col("offset").is_between(1, horizon)
    first = pl.col("offset").filter(in_horizon).min().over("detector", *JOB)
    return alarms.with_columns(
        pl.when((pl.col("stream") == CONTROL) | (pl.col("offset") < 1)).then(pl.lit(FALSE_ALARM))
        .when(in_horizon & (pl.col("offset") == first)).then(pl.lit(FOUND))
        .otherwise(pl.lit(LATER))
        .alias("status"),
    )


def summarize_detection(engines: pl.DataFrame, alarms: pl.DataFrame, detectors: list[str],
                        warmup: int, horizon: int) -> pl.DataFrame:
    # One row per detector and model
    keys = ["detector", "model"]
    found = alarms.filter(pl.col("status") == FOUND)
    control = alarms.filter(pl.col("stream") == CONTROL)

    # Every combination, so a detector without a single alarm is also in the table
    grid = engines.group_by("model", maintain_order=True).agg(
        pl.col("seed").n_unique().alias("seeds"),
        ((pl.col("stream") == CONTROL) & (pl.col("position") > warmup)).sum().alias("control_engines"),
    )
    grid = pl.DataFrame({"detector": detectors}).join(grid, how="cross")

    return (
        grid
        .join(found.group_by(keys).agg(
            pl.col("seed").n_unique().alias("found"),
            pl.col("offset").median().alias("delay_engines"),
            pl.col("known_at").median().alias("delay_cycles"),
        ), on=keys, how="left", maintain_order="left")
        # Chance level: seeds with an alarm at the same positions, but without drift
        .join(control.filter(pl.col("offset").is_between(1, horizon)).group_by(keys).agg(
            pl.col("seed").n_unique().alias("chance"),
        ), on=keys, how="left", maintain_order="left")
        .join(control.group_by(keys).agg(pl.len().alias("false_alarms")), on=keys, how="left", maintain_order="left")
        .with_columns(pl.col("found", "chance", "false_alarms").fill_null(0))
        .with_columns((100 * pl.col("false_alarms") / pl.col("control_engines")).alias("false_per_100"))
    )
