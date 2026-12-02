"""Timestral without training: forecast the health index, read the RUL off the threshold."""
import argparse

import numpy as np

from common import HORIZON, QUANTILES, SIZES, SUBSETS, cut_offs, load_hi, load_threshold, result_path, rul_table


def pad_left(contexts: list[np.ndarray]) -> np.ndarray:
    # Engines have different lengths; NaN means missing for Timestral
    width = max(len(c) for c in contexts)
    batch = np.full((len(contexts), 1, width), np.nan, dtype=np.float32)
    for i, context in enumerate(contexts):
        batch[i, 0, width - len(context):] = context
    return batch


def forecast_lines(forecaster, contexts: list[np.ndarray], horizon: int, batch_size: int):
    lines = {q: [] for q in QUANTILES}
    for start in range(0, len(contexts), batch_size):
        batch = pad_left(contexts[start:start + batch_size])
        # clip off: the HI may go below 0 near failure
        forecast = forecaster.forecast(batch, prediction_length=horizon, clip_nonnegative=False)
        for q in QUANTILES:
            lines[q].append(forecast.quantile(q)[:, 0, :].cpu().numpy())
    return {q: np.concatenate(parts) for q, parts in lines.items()}


def main():
    parser = argparse.ArgumentParser(description="Zero-shot RUL met Timestral.")
    parser.add_argument("--subset", choices=SUBSETS, default="FD001")
    parser.add_argument("--size", choices=SIZES, default="5M")
    parser.add_argument("--stream", type=int, default=None,
                        help="elke N cycli afkappen (online stroom); zonder: alleen laatste cyclus")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    from timestral import TimestralForecaster

    hi = load_hi(args.subset, "test")
    threshold = load_threshold(args.subset)
    points = list(cut_offs(hi, args.stream))
    engine_ids, cycles, ruls, contexts = map(list, zip(*points))

    forecaster = TimestralForecaster.from_pretrained(f"mistralai/Timestral-{args.size}", device=args.device)
    print(f"Timestral-{args.size}: {len(contexts)} voorspellingen, {HORIZON} cycli vooruit")
    lines = forecast_lines(forecaster, contexts, HORIZON, args.batch_size)

    table = rul_table(engine_ids, cycles, ruls, lines[0.1], lines[0.5], lines[0.9], threshold)
    out = result_path(args.subset, "zeroshot", args.size, stream=args.stream is not None)
    table.to_csv(out, index=False)

    rmse = np.sqrt(((table["rul_mid"] - table["rul_true"]) ** 2).mean())
    print(f"RMSE (mediaan) = {rmse:.1f}")
    print(f"Opgeslagen: {out.name}")


if __name__ == "__main__":
    main()
