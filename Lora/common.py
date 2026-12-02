"""Shared helpers: paths, file names and the RUL calculation from forecast lines."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)

# pdmdata reads its data folder from this file, whatever the working directory
os.environ.setdefault("PDMDATA_CONFIG", str(ROOT / "pdmdata.toml"))

SUBSETS = ("FD001", "FD002", "FD003", "FD004")
SIZES = ("5M", "28M", "123M", "209M")
QUANTILES = (0.1, 0.5, 0.9)

# Long enough for every CMAPSS engine (max ~540 cycles), limit is 1024 per block
HORIZON = 400


def hi_path(subset: str, split: str) -> Path:
    return OUTPUTS / f"{subset}_hi_{split}.csv"


def threshold_path(subset: str) -> Path:
    return OUTPUTS / f"{subset}_threshold.json"


def result_path(subset: str, method: str, size: str, stream: bool = False) -> Path:
    suffix = "_stream" if stream else ""
    return OUTPUTS / f"{subset}_{method}_{size}{suffix}.csv"


def load_hi(subset: str, split: str) -> pd.DataFrame:
    path = hi_path(subset, split)
    if not path.exists():
        raise SystemExit(f"{path.name} ontbreekt, draai eerst: python data_prep.py --subset {subset}")
    return pd.read_csv(path)


def load_threshold(subset: str) -> float:
    return json.loads(threshold_path(subset).read_text())["threshold"]


def rul_from_paths(paths: np.ndarray, threshold: float) -> np.ndarray:
    """paths: (engines, horizon) forecast HI. RUL = steps until the line hits the threshold."""
    below = paths <= threshold
    hit = below.any(axis=1)
    # argmax gives the first True; +1 because step 0 is one cycle ahead
    steps = below.argmax(axis=1) + 1
    return np.where(hit, steps, paths.shape[1])


def rul_table(engine_ids, cycles, rul_true, low, mid, high, threshold: float) -> pd.DataFrame:
    """low/mid/high: HI forecast lines of quantile 0.1/0.5/0.9, shape (engines, horizon)."""
    # Low HI line degrades fastest, so it gives the shortest (pessimistic) RUL
    return pd.DataFrame({
        "engine_id": engine_ids,
        "cycle": cycles,
        "rul_true": rul_true,
        "rul_low": rul_from_paths(low, threshold),
        "rul_mid": rul_from_paths(mid, threshold),
        "rul_high": rul_from_paths(high, threshold),
    })


def cut_offs(hi: pd.DataFrame, step: int | None, min_context: int = 10):
    """Yield (engine_id, cycle, rul_true, context) per cut-off point.

    step=None: only the last cycle per engine (official CMAPSS test protocol).
    step=k: every k cycles, which simulates an online stream.
    """
    for engine_id, group in hi.groupby("engine_id", sort=True):
        values = group["hi"].to_numpy()
        ruls = group["rul"].to_numpy()
        cycles = group["cycle"].to_numpy()
        ends = [len(group)] if step is None else range(min_context, len(group) + 1, step)
        for end in ends:
            yield engine_id, cycles[end - 1], ruls[end - 1], values[:end]
