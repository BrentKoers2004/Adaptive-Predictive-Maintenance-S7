"""
This file contains the logic to set up a stream with drift in it.
The engine order comes from an EngineOrder, made once per seed and shared by all streams of that seed.
"""

import math
import random
from dataclasses import dataclass

import numpy as np
import polars as pl
from pdmdata.tasks.types import TabularSplit

from constants import DriftConfig, PreparedDataOnline
from seeds import SeedPlan

# Numbering of base and introduction engines. Base engine = n, intro engine = n + 1000
INTRO_OFFSET = 1000
# Blended engines get id BLEND_OFFSET + position, so they never clash with base or intro
BLEND_OFFSET = 2000


@dataclass(frozen=True)
class EngineOrder:
    # Order in which engines enter the stream, for one seed
    base: tuple[int, ...]
    intro: tuple[int, ...]      # empty without drift
    mixing_seed: int            # base or intro choice in gradual drift


def engine_order(data: PreparedDataOnline, plan: SeedPlan) -> EngineOrder:
    # Base and intro are shuffled separately, so the concept boundary stays at the same position
    base = _shuffled(_units(data.base), plan.base_order)
    intro = _shuffled(_units(data.intro), plan.intro_order) if data.intro is not None else ()
    return EngineOrder(base=base, intro=intro, mixing_seed=plan.mixing)


def build_stream(data: PreparedDataOnline, order: EngineOrder, drift: DriftConfig | None,
                 rul_cap: int | None) -> pl.DataFrame:
    if drift is None:
        return base_stream(data.base, order.base)
    if drift.kind == "Abrupt":
        return abrupt_drift(data.base, data.intro, order, drift)
    if drift.kind == "Gradual":
        return gradual_drift(data.base, data.intro, order, drift)
    if drift.kind == "Incremental":
        return incremental_drift(data.base, data.intro, order, drift, rul_cap)
    raise ValueError(f"Unknown drift type: {drift.kind}")


def base_stream(base: TabularSplit, base_units: tuple[int, ...]) -> pl.DataFrame:
    engines = [prepare_engine(base, unit, concept=0) for unit in base_units]
    return engines_to_stream(engines)


def abrupt_drift(base: TabularSplit, intro: TabularSplit, order: EngineOrder,
                 config: DriftConfig) -> pl.DataFrame:
    if config.start > len(order.base):
        raise ValueError(f"Start ({config.start}) is bigger than the amount of base engines ({len(order.base)})")

    # Switches concept when config start is hit
    engines = [prepare_engine(base, unit, concept=0) for unit in order.base[:config.start]]
    engines += [prepare_engine(intro, unit, concept=1) for unit in order.intro]
    return engines_to_stream(engines)


def gradual_drift(base: TabularSplit, intro: TabularSplit, order: EngineOrder,
                  config: DriftConfig) -> pl.DataFrame:
    if config.width < 1:
        raise ValueError("Width must be at least 1 for gradual drift")

    rng = random.Random(order.mixing_seed)
    engines = []
    next_base, next_intro = 0, 0

    # Same sigmoid as river's ConceptDriftStream, but per engine instead of per row
    i = 0
    while next_intro < len(order.intro):
        p = 1 / (1 + math.exp(-4 * (i - config.start) / config.width))
        base_left = next_base < len(order.base)
        if base_left and rng.random() >= p:
            engines.append(prepare_engine(base, order.base[next_base], concept=0))
            next_base += 1
        else:
            engines.append(prepare_engine(intro, order.intro[next_intro], concept=1))
            next_intro += 1
        i += 1

    return engines_to_stream(engines)


def incremental_drift(base: TabularSplit, intro: TabularSplit, order: EngineOrder,
                      config: DriftConfig, rul_cap: int | None) -> pl.DataFrame:
    if config.width < 1:
        raise ValueError("Width must be at least 1 for incremental drift")
    # Every position before the end of the ramp uses one base engine
    if config.start + config.width - 1 > len(order.base):
        raise ValueError(
            f"Start + width - 1 ({config.start + config.width - 1}) is bigger than the amount of "
            f"base engines ({len(order.base)})"
        )

    engines = []
    next_base, next_intro = 0, 0

    i = 0
    while next_intro < len(order.intro):
        # Linear ramp: 0 before start, 1 from start + width - 1, intermediate concepts in between
        # Same first drift position as abrupt; width 1 gives abrupt drift
        alpha = min(max((i - config.start + 1) / config.width, 0.0), 1.0)
        if alpha == 0:
            engine = prepare_engine(base, order.base[next_base], concept=0)
            next_base += 1
        elif alpha == 1:
            engine = prepare_engine(intro, order.intro[next_intro], concept=1)
            next_intro += 1
        else:
            engine = blend_engines(base, order.base[next_base], intro, order.intro[next_intro],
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


def _units(split: TabularSplit) -> list[int]:
    # Sorted first, so the shuffle only depends on the seed and not on the row order of the data
    return split.frame[split.entity_column].unique().sort().to_list()


def _shuffled(units: list[int], seed: int) -> tuple[int, ...]:
    rng = np.random.default_rng(seed)
    return tuple(units[i] for i in rng.permutation(len(units)))
