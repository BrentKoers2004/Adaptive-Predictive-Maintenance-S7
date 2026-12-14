from dataclasses import dataclass
from pdmdata.tasks.types import TabularSplit

@dataclass(frozen=True)
class SubsetConfig:
    name: str
    operating_conditions: int
    fault_modes: tuple[str, ...]
    train_motoren: int
    test_motoren: int
    train_rijen: int
    test_rijen: int
    train_cycli: tuple[int, int]    # min and max training motor
    test_cycli: tuple[int, int]     # min and max testing motor
    test_rul: tuple[int, int]       # min and max test RUL
    sensors: tuple[str, ...]        # all sensors, pdmdata drops constant ones if not chosen


SENSORS = {
    "sensor_1": "T2 - temperatuur fan inlet",
    "sensor_2": "T24 - temperatuur LPC outlet",
    "sensor_3": "T30 - temperatuur HPC outlet",
    "sensor_4": "T50 - temperatuur LPT outlet",
    "sensor_5": "P2 - druk fan inlet",
    "sensor_6": "P15 - druk bypass-duct",
    "sensor_7": "P30 - druk HPC outlet",
    "sensor_8": "Nf - fan speed",
    "sensor_9": "Nc - core speed",
    "sensor_10": "epr - engine pressure ratio",
    "sensor_11": "Ps30 - statische druk HPC outlet",
    "sensor_12": "phi - fuel flow / Ps30",
    "sensor_13": "NRf - corrected fan speed",
    "sensor_14": "NRc - corrected core speed",
    "sensor_15": "BPR - bypass ratio",
    "sensor_16": "farB - burner fuel-air ratio",
    "sensor_17": "htBleed - bleed enthalpy",
    "sensor_18": "Nf_dmd - demanded fan speed",
    "sensor_19": "PCNfR_dmd - demanded corrected fan speed",
    "sensor_20": "W31 - HPT coolant bleed",
    "sensor_21": "W32 - LPT coolant bleed",
}

SUBSETS = {
    "FD001": SubsetConfig(
        name="FD001",
        operating_conditions=1,
        fault_modes=("HPC",),
        train_motoren=100,
        test_motoren=100,
        train_rijen=20_631,
        test_rijen=13_096,
        train_cycli=(128, 362),
        test_cycli=(31, 303),
        test_rul=(7, 145),
        sensors=tuple(SENSORS),
    ),
    "FD002": SubsetConfig(
        name="FD002",
        operating_conditions=6,
        fault_modes=("HPC",),
        train_motoren=260,
        test_motoren=259,
        train_rijen=53_759,
        test_rijen=33_991,
        train_cycli=(128, 378),
        test_cycli=(21, 367),
        test_rul=(6, 194),
        sensors=tuple(SENSORS),
    ),
    "FD003": SubsetConfig(
        name="FD003",
        operating_conditions=1,
        fault_modes=("HPC", "Fan"),
        train_motoren=100,
        test_motoren=100,
        train_rijen=24_720,
        test_rijen=16_596,
        train_cycli=(145, 525),
        test_cycli=(38, 475),
        test_rul=(6, 145),
        sensors=tuple(SENSORS),
    ),
    "FD004": SubsetConfig(
        name="FD004",
        operating_conditions=6,
        fault_modes=("HPC", "Fan"),
        train_motoren=249,
        test_motoren=248,
        train_rijen=61_249,
        test_rijen=41_214,
        train_cycli=(128, 543),
        test_cycli=(19, 486),
        test_rul=(6, 195),
        sensors=tuple(SENSORS),
    ),
}

@dataclass(frozen=True)
class DriftConfig:
    intro_subset: str           # the introduced subset
    kind: str                   # Kind of drift (Abrupt, Gradual, Incremental)
    start: int                  # Engine position where drift starts (very important)
    width: int                  # transition length in engines, unused for abrupt


@dataclass(frozen=True)
class OnlineConfig:
    # Everything the user picks for one online run
    subset: str
    engines: tuple[int, int]           # (min, max) unit_number of the base engines in the stream
    sensors: tuple[str, ...] | None    # None = pdmdata drops constant columns
    rul_cap: int | None                # None = no cap
    seeds: tuple[int, ...]             # one full repetition of the experiment per seed
    models: tuple[str, ...]            # names from ONLINE_MODELS
    metrics: tuple[str, ...]           # names from METRICS, for the score before and after drift
    window: int                        # rows in the prequential window
    drift: DriftConfig | None = None   # None = stream without drift


@dataclass(frozen=True)
class TrainConfig:
    # Everything the user picks for one run
    subset: str
    train_engines: tuple[int, int]     # (min, max) unit_number
    train_cycli: tuple[int, int]       # (min, max) cycle
    test_engines: tuple[int, int]
    sensors: tuple[str, ...] | None    # None = pdmdata drops constant columns
    rul_cap: int | None                # None = no cap
    validation_fraction: float
    random_state: int
    models: tuple[str, ...]
    metrics: tuple[str, ...]

@dataclass(frozen=True)
class PreparedDataBatch:
    train: TabularSplit
    validation: TabularSplit | None    # None if validation_fraction is 0
    test: TabularSplit                 # last row per engine, official RUL


@dataclass(frozen=True)
class PreparedDataOnline:
    base: TabularSplit                 # all chosen base engines, full trajectories
    intro: TabularSplit | None         # all intro engines, None without drift
