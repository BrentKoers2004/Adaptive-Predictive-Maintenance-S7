"""Build a health index (HI) per engine from the sensors, plus the failure threshold.

HI = 1 when an engine is new, ~0 when it fails. Timestral forecasts this line,
and the RUL is the number of cycles until it drops below the threshold.
"""
import argparse
import json

import pandas as pd

from common import SUBSETS, hi_path, threshold_path  # first: sets PDMDATA_CONFIG
from pdmdata.tasks.rul import prepare_cmapss
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression

OPS = ["operation_1", "operation_2", "operation_3"]
CONDITIONS = {"FD001": 1, "FD002": 6, "FD003": 1, "FD004": 6}


def normalize(train: pd.DataFrame, test: pd.DataFrame, sensors: list[str], n_conditions: int, seed: int):
    # Per operating condition, otherwise the HI jumps when the flight condition changes
    if n_conditions > 1:
        kmeans = KMeans(n_clusters=n_conditions, n_init=10, random_state=seed).fit(train[OPS])
        train["condition"] = kmeans.predict(train[OPS])
        test["condition"] = kmeans.predict(test[OPS])
    else:
        train["condition"] = 0
        test["condition"] = 0

    # Stats from train only, so the test set stays unseen
    stats = train.groupby("condition")[sensors].agg(["mean", "std"])
    for frame in (train, test):
        for sensor in sensors:
            mean = frame["condition"].map(stats[(sensor, "mean")])
            std = frame["condition"].map(stats[(sensor, "std")]).replace(0, 1).fillna(1)
            frame[sensor] = (frame[sensor] - mean) / std


def smooth(frame: pd.DataFrame, window: int) -> pd.Series:
    # Causal rolling mean (past only), so the online stream never sees the future
    return frame.groupby("engine_id")["hi_raw"].transform(
        lambda s: s.rolling(window, min_periods=1).mean()
    )


def main():
    parser = argparse.ArgumentParser(description="Maak de health index voor een CMAPSS-subset.")
    parser.add_argument("--subset", choices=SUBSETS, default="FD001")
    parser.add_argument("--window", type=int, default=5, help="lengte rolling mean")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--plot", action="store_true", help="sla een plot op van motor 1")
    args = parser.parse_args()

    bundle = prepare_cmapss(args.subset, validation_fraction=0, drop_constant_features=True)
    sensors = [c for c in bundle.feature_columns if c.startswith("sensor_")]

    train = bundle.train.frame.to_pandas().rename(columns={"unit_number": "engine_id", "RUL": "rul"})
    test = bundle.test.frame.to_pandas().rename(columns={"unit_number": "engine_id"})

    # True RUL per test row: official end RUL + cycles still to go until the last row
    end_rul = bundle.test_end_rul.to_pandas().rename(columns={"unit_number": "engine_id", "RUL": "end_rul"})
    test = test.merge(end_rul, on="engine_id")
    last_cycle = test.groupby("engine_id")["cycle"].transform("max")
    test["rul"] = test["end_rul"] + (last_cycle - test["cycle"])

    normalize(train, test, sensors, CONDITIONS[args.subset], args.seed)

    # Target: 1 at the first cycle, 0 at failure
    max_cycle = train.groupby("engine_id")["cycle"].transform("max")
    target = 1 - (train["cycle"] - 1) / (max_cycle - 1)

    model = LinearRegression().fit(train[sensors], target)
    train["hi_raw"] = model.predict(train[sensors])
    test["hi_raw"] = model.predict(test[sensors])
    train["hi"] = smooth(train, args.window)
    test["hi"] = smooth(test, args.window)

    # Failure threshold: mean smoothed HI at the last cycle of each train engine
    last_rows = train.loc[train.groupby("engine_id")["cycle"].idxmax()]
    threshold = float(last_rows["hi"].mean())

    columns = ["engine_id", "cycle", "hi", "rul"]
    train[columns].to_csv(hi_path(args.subset, "train"), index=False)
    test[columns].to_csv(hi_path(args.subset, "test"), index=False)
    threshold_path(args.subset).write_text(json.dumps({
        "threshold": threshold,
        "threshold_std": float(last_rows["hi"].std()),
        "sensors": sensors,
        "window": args.window,
    }, indent=2))

    r2 = model.score(train[sensors], target)
    print(f"{args.subset}: {len(sensors)} sensoren, R2 health index op train = {r2:.3f}")
    print(f"Faalgrens = {threshold:.3f} (std {last_rows['hi'].std():.3f})")
    print(f"Opgeslagen: {hi_path(args.subset, 'train').name}, {hi_path(args.subset, 'test').name}")

    if args.plot:
        import matplotlib.pyplot as plt

        engine = train[train["engine_id"] == 1]
        plt.plot(engine["cycle"], engine["hi_raw"], alpha=0.4, label="HI ruw")
        plt.plot(engine["cycle"], engine["hi"], label="HI gladgestreken")
        plt.axhline(threshold, color="red", linestyle="--", label="faalgrens")
        plt.xlabel("cyclus")
        plt.ylabel("health index")
        plt.title(f"{args.subset} motor 1")
        plt.legend()
        out = hi_path(args.subset, "train").with_name(f"{args.subset}_hi_engine1.png")
        plt.savefig(out, dpi=120)
        print(f"Plot: {out.name}")


if __name__ == "__main__":
    main()
