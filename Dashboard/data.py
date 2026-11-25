from dataclasses import dataclass, replace

import polars as pl
from pdmdata.tasks.rul import prepare_cmapss
from pdmdata.tasks.tte import split_entities
from pdmdata.tasks.types import TabularSplit

from constants import OnlineConfig, PreparedDataBatch, PreparedDataOnline, TrainConfig

# Altitude, Mach number, throttle: always included as context
OPERATING_SETTINGS = ("operation_1", "operation_2", "operation_3")

def prepare_batch(config: TrainConfig) -> PreparedDataBatch:
    
    # Checks if thers more than 2 training engines
    low, high = config.train_engines
    if config.validation_fraction > 0 and high - low < 1:
        raise ValueError("Kies minstens 2 train-motoren, of zet validation fraction op 0.")
    
    # Pick validation engines from the selected engines only
    # +1 because the slider is inclusive and range is not
    train_units, val_units = split_entities(
        range(low, high + 1),
        validation_fraction=config.validation_fraction,
        random_state=config.random_state,
    )

    # RUL is computed on full trajectories, so filter afterwards
    bundle = prepare_cmapss(
        config.subset,
        rul_cap=config.rul_cap,
        validation_units=val_units,
        drop_constant_features=config.sensors is None,
    )

    features = (
        bundle.feature_columns
        if config.sensors is None
        else OPERATING_SETTINGS + config.sensors
    )

    train = _filter(bundle.train, features, train_units, config.train_cycli)
    if train.frame.is_empty():
        raise ValueError("Geen train-rijen over na filteren op cycli.")

    validation = None
    if bundle.validation is not None:
        validation = _filter(bundle.validation, features, val_units, config.train_cycli)

    # No cycle filter on test: official RUL belongs to the last cycle
    test_low, test_high = config.test_engines
    test = _filter(bundle.test_eval_split(), features, range(test_low, test_high + 1))



    return PreparedDataBatch(train=train, validation=validation, test=test)


def prepare_online(config: OnlineConfig) -> PreparedDataOnline:
    # Pure online: no train/validation split, all chosen engines go into the stream
    # Enough base engines for the drift start is checked in drift.py
    low, high = config.engines

    # RUL is computed on full trajectories, so filter afterwards
    bundle = prepare_cmapss(
        config.subset,
        rul_cap=config.rul_cap,
        validation_fraction=0,  # all engines end up in bundle.train
        drop_constant_features=config.sensors is None,
    )

    features = (
        bundle.feature_columns
        if config.sensors is None
        else OPERATING_SETTINGS + config.sensors
    )

    # No cycle filter: the stream needs full trajectories
    base = _filter(bundle.train, features, range(low, high + 1))

    intro = None
    if config.drift is not None:
        intro_bundle = prepare_cmapss(
            config.drift.intro_subset,
            rul_cap=config.rul_cap,
            validation_fraction=0,  # all engines end up in intro_bundle.train
        )
        # Base features, so both concepts have the same columns
        intro = _filter(intro_bundle.train, features)

    return PreparedDataOnline(base=base, intro=intro)


def _filter(
    split: TabularSplit,
    features: tuple[str, ...],
    units = None,
    cycles: tuple[int, int] | None = None,
) -> TabularSplit:
    # One filter for all splits so train and validation are treated the same
    # units=None keeps all engines, cycles=None keeps all cycles
    condition = pl.lit(True)
    if units is not None:
        condition &= pl.col(split.entity_column).is_in(list(units))
    if cycles is not None:
        condition &= pl.col(split.time_column).is_between(*cycles)
    return replace(split, frame=split.frame.filter(condition), feature_columns=features)


