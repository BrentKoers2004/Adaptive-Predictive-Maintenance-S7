"""LoRA fine-tuning of Timestral on the health index of the train engines (via TabTune)."""
import argparse

import numpy as np
import pandas as pd

from common import (HORIZON, OUTPUTS, QUANTILES, SIZES, SUBSETS, cut_offs, load_hi, load_threshold,
                    result_path, rul_table)

START = pd.Timestamp("2000-01-01")


def to_panel(hi: pd.DataFrame, prefix: str) -> pd.DataFrame:
    # TabTune wants real timestamps: one cycle = one day
    return pd.DataFrame({
        "item_id": prefix + hi["engine_id"].astype(str),
        "timestamp": START + pd.to_timedelta(hi["cycle"] - 1, unit="D"),
        "hi": hi["hi"].astype(float),
    })


def context_panel(points) -> pd.DataFrame:
    # One item per cut-off point, so the stream also fits in a single predict call
    frames = []
    for i, (_, _, _, context) in enumerate(points):
        frames.append(pd.DataFrame({
            "item_id": f"p{i}",
            "timestamp": START + pd.to_timedelta(np.arange(len(context)), unit="D"),
            "hi": context,
        }))
    return pd.concat(frames, ignore_index=True)


def lines_from_forecast(forecast: pd.DataFrame, n_points: int) -> dict[float, np.ndarray]:
    # Long format (item, timestamp, quantile columns) -> (points, horizon) per quantile
    forecast = forecast.sort_values(["item_id", "timestamp"])
    order = [f"p{i}" for i in range(n_points)]
    lines = {}
    for q in QUANTILES:
        wide = forecast.pivot(index="item_id", columns="timestamp", values=str(q))
        lines[q] = wide.loc[order].to_numpy()
    return lines


def main():
    parser = argparse.ArgumentParser(description="LoRA-finetuning van Timestral op de health index.")
    parser.add_argument("--subset", choices=SUBSETS, default="FD001")
    parser.add_argument("--size", choices=SIZES, default="5M")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--rank", type=int, default=8, help="LoRA r")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--stream", type=int, default=None,
                        help="elke N cycli afkappen (online stroom); zonder: alleen laatste cyclus")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    from tabtune.TimeSeries import TimeSeriesPipeline, TimeSeriesSchema

    train = to_panel(load_hi(args.subset, "train"), prefix="train_")
    test = load_hi(args.subset, "test")
    threshold = load_threshold(args.subset)
    schema = TimeSeriesSchema(target="hi", item_id="item_id", timestamp="timestamp", freq="D")

    pipe = TimeSeriesPipeline(
        "Timestral",
        tuning_strategy="peft",
        model_params={"checkpoint": f"mistralai/Timestral-{args.size}", "device": args.device},
        tuning_params={
            "epochs": args.epochs,
            "steps_per_epoch": 100,
            "learning_rate": args.learning_rate,
            "batch_size": 32,
            "validation_split": 0.1,
            "early_stopping": True,
            "device": args.device,
            # target_modules left out: TabTune's Timestral adapter picks the right layers
            "peft_config": {"r": args.rank, "lora_alpha": 2 * args.rank, "lora_dropout": 0.05},
        },
        forecast_params={"prediction_length": HORIZON, "quantile_levels": list(QUANTILES)},
    )

    print(f"LoRA-training Timestral-{args.size} op {train['item_id'].nunique()} train-motoren...")
    pipe.fit(train, schema)
    model_file = OUTPUTS / f"{args.subset}_lora_{args.size}.joblib"
    pipe.save(str(model_file))
    print(f"Adapter opgeslagen: {model_file.name}")

    points = list(cut_offs(test, args.stream))
    engine_ids, cycles, ruls, _ = map(list, zip(*points))
    forecast = pipe.predict(context_panel(points)).to_pandas()
    lines = lines_from_forecast(forecast, len(points))

    table = rul_table(engine_ids, cycles, ruls, lines[0.1], lines[0.5], lines[0.9], threshold)
    out = result_path(args.subset, "lora", args.size, stream=args.stream is not None)
    table.to_csv(out, index=False)

    rmse = np.sqrt(((table["rul_mid"] - table["rul_true"]) ** 2).mean())
    print(f"RMSE (mediaan) = {rmse:.1f}")
    print(f"Opgeslagen: {out.name}")


if __name__ == "__main__":
    main()
