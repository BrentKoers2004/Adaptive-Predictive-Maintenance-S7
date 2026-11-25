"""
This file contains the logic to set up a stream with drift in it
"""

import math
import random

import numpy as np
import polars as pl
from pdmdata.tasks.types import TabularSplit

from constants import DriftConfig, OnlineConfig, PreparedDataOnline

# Numbering of base and introduction engines. Base engine = n, intro engine = n + 1000 
INTRO_OFFSET = 1000
# Blended engines get id BLEND_OFFSET + position, so they never clash with base or intro
BLEND_OFFSET = 2000


def build_stream(data: PreparedDataOnline, config: OnlineConfig) -> pl.DataFrame:
    configDrift = config.drift
    if configDrift == None:
        return base_stream(data.base)
    elif configDrift.kind == "Abrupt":
        return abrupt_drift(data.base, data.intro, configDrift)
    elif configDrift.kind == "Gradual":
        return gradual_drift(data.base, data.intro, configDrift, config.random_state)
    elif configDrift.kind == "Incremental":
        return incremental_drift(data.base, data.intro, configDrift, config.rul_cap)
    raise ValueError(f"Unknown drift type: {configDrift.kind}")


def base_stream(base: TabularSplit) -> pl.DataFrame:
    base_units = base.frame[base.entity_column].unique().sort().to_list()
    engines = [prepare_engine(base, unit, concept=0) for unit in base_units]
    return engines_to_stream(engines)


def abrupt_drift(base: TabularSplit, intro: TabularSplit, config: DriftConfig) -> pl.DataFrame:
    base_units = base.frame[base.entity_column].unique().sort().to_list()
    intro_units = intro.frame[intro.entity_column].unique().sort().to_list()

    if config.start > len(base_units):
        raise ValueError(f"Start ({config.start}) is bigger than the amount of base engines ({len(base_units)})")

    # Switches concept when config start is hit
    engines = [prepare_engine(base, unit, concept=0) for unit in base_units[:config.start]]
    engines += [prepare_engine(intro, unit, concept=1) for unit in intro_units]
    return engines_to_stream(engines)


def gradual_drift(base: TabularSplit, intro: TabularSplit, config: DriftConfig,
                  random_state: int) -> pl.DataFrame:
    base_units = base.frame[base.entity_column].unique().sort().to_list()
    intro_units = intro.frame[intro.entity_column].unique().sort().to_list()

    if config.width < 1:
        raise ValueError("Width must be at least 1 for gradual drift")

    rng = random.Random(random_state)
    engines = []
    next_base, next_intro = 0, 0

    # Same sigmoid as river's ConceptDriftStream, but per engine instead of per row
    i = 0
    while next_intro < len(intro_units):
        p = 1 / (1 + math.exp(-4 * (i - config.start) / config.width))
        base_left = next_base < len(base_units)
        if base_left and rng.random() >= p:
            engines.append(prepare_engine(base, base_units[next_base], concept=0))
            next_base += 1
        else:
            engines.append(prepare_engine(intro, intro_units[next_intro], concept=1))
            next_intro += 1
        i += 1

    return engines_to_stream(engines)


def incremental_drift(base: TabularSplit, intro: TabularSplit, config: DriftConfig,
                      rul_cap: int | None) -> pl.DataFrame:
    base_units = base.frame[base.entity_column].unique().sort().to_list()
    intro_units = intro.frame[intro.entity_column].unique().sort().to_list()

    if config.width < 1:
        raise ValueError("Width must be at least 1 for incremental drift")
    # Every position before the end of the ramp uses one base engine
    if config.start + config.width - 1 > len(base_units):
        raise ValueError(
            f"Start + width - 1 ({config.start + config.width - 1}) is bigger than the amount of "
            f"base engines ({len(base_units)})"
        )

    engines = []
    next_base, next_intro = 0, 0

    i = 0
    while next_intro < len(intro_units):
        # Linear ramp: 0 before start, 1 from start + width - 1, intermediate concepts in between
        # Same first drift position as abrupt; width 1 gives abrupt drift
        alpha = min(max((i - config.start + 1) / config.width, 0.0), 1.0)
        if alpha == 0:
            engine = prepare_engine(base, base_units[next_base], concept=0)
            next_base += 1
        elif alpha == 1:
            engine = prepare_engine(intro, intro_units[next_intro], concept=1)
            next_intro += 1
        else:
            engine = blend_engines(base, base_units[next_base], intro, intro_units[next_intro],
                                   alpha, BLEND_OFFSET + i, rul_cap)
            next_base += 1
            next_intro += 1
        engines.append(_stream_columns(engine, base, alpha))
        i += 1

    return engines_to_stream(engines)


def blend_engines(base: TabularSplit, base_unit: int, intro: TabularSplit, intro_unit: int,
                  alpha: float, unit: int, rul_cap: int | None) -> pl.DataFrame:
    # Synthetic engine between two concepts: (1 - alpha) * base + alpha * intro
    a = base.frame.filter(pl.col(base.entity_column) == base_unit).sort(base.time_column)
    b = intro.frame.filter(pl.col(intro.entity_column) == intro_unit).sort(intro.time_column)

    # Lifetime is blended too, then both trajectories are aligned on life fraction 0..1
    length = round((1 - alpha) * a.height + alpha * b.height)
    life = np.linspace(0, 1, length)

    columns = {}
    for feature in base.feature_columns:
        a_values = np.interp(life, np.linspace(0, 1, a.height), a[feature].to_numpy())
        b_values = np.interp(life, np.linspace(0, 1, b.height), b[feature].to_numpy())
        columns[feature] = (1 - alpha) * a_values + alpha * b_values

    cycle = np.arange(1, length + 1)
    # Same RUL definition as pdmdata: last cycle minus cycle, optionally capped
    rul = length - cycle
    if rul_cap is not None:
        rul = np.minimum(rul, rul_cap)

    return pl.DataFrame({
        base.entity_column: np.full(length, unit),
        base.time_column: cycle,
        **columns,
        base.target_column: rul,
    })


def _stream_columns(engine: pl.DataFrame, split: TabularSplit, alpha: float) -> pl.DataFrame:
    # Same columns and types for pure and blended engines, so they can be concatenated
    return engine.select(
        pl.col(split.entity_column).cast(pl.Int64),
        pl.col(split.time_column).cast(pl.Int64),
        *[pl.col(feature).cast(pl.Float64) for feature in split.feature_columns],
        pl.col(split.target_column).cast(pl.Int64),
        pl.lit(alpha, dtype=pl.Float64).alias("concept"),
    )


def prepare_engine(split: TabularSplit, unit: int, concept: int) -> pl.DataFrame:
    # All rows of one engine, in cycle order
    frame = split.frame.filter(pl.col(split.entity_column) == unit).sort(split.time_column)

    return frame.with_columns(
        # Intro engines get a new id (concept 1), base ids stay the same (concept 0)
        (pl.col(split.entity_column).cast(pl.Int64) + concept * INTRO_OFFSET).alias(split.entity_column),
        pl.lit(concept).alias("concept"),
    )


def engines_to_stream(engines: list[pl.DataFrame]) -> pl.DataFrame:
    # Engines back to back with one global clock; an engine fails at its last row
    stream = pl.concat(engines)
    return stream.with_columns(
        pl.int_range(pl.len()).alias("stream_time"),
    ).with_columns(
        pl.col("stream_time").max().over("unit_number").alias("failure_time"),
    )
