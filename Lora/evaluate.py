"""Compare baseline, zero-shot and LoRA: RMSE/MAE overall and per RUL bucket."""
import argparse

import numpy as np
import pandas as pd

from common import OUTPUTS, SUBSETS, load_hi

BUCKETS = [0, 50, 100, 150, np.inf]
LABELS = ["0-50", "50-100", "100-150", "150+"]


def scores(rul_true: pd.Series, rul_pred: pd.Series) -> dict:
    error = rul_pred - rul_true
    return {"n": len(error), "rmse": np.sqrt((error ** 2).mean()), "mae": error.abs().mean()}


def evaluate(name: str, table: pd.DataFrame) -> list[dict]:
    rows = [{"model": name, "bucket": "alles", **scores(table["rul_true"], table["rul_pred"])}]
    buckets = pd.cut(table["rul_true"], BUCKETS, labels=LABELS, right=False)
    for label in LABELS:
        part = table[buckets == label]
        if len(part):
            rows.append({"model": name, "bucket": label, **scores(part["rul_true"], part["rul_pred"])})
    if "rul_low" in table:
        # Share of engines where the true RUL falls inside the 10-90% band
        inside = table["rul_true"].between(table["rul_low"], table["rul_high"])
        rows[0]["dekking_10_90"] = inside.mean()
    return rows


def main():
    parser = argparse.ArgumentParser(description="Evalueer de Timestral-resultaten.")
    parser.add_argument("--subset", choices=SUBSETS, default="FD001")
    parser.add_argument("--stream", action="store_true", help="evalueer de stream-resultaten")
    args = parser.parse_args()

    suffix = "_stream.csv" if args.stream else ".csv"
    files = sorted(
        f for f in OUTPUTS.glob(f"{args.subset}_*{suffix}")
        if ("_zeroshot_" in f.name or "_lora_" in f.name) and (args.stream or "_stream" not in f.name)
    )
    if not files:
        raise SystemExit("Geen resultaten gevonden, draai eerst zero_shot.py of finetune.py.")

    # Baseline: mean RUL of all train rows, like the 'Gemiddelde' model in the dashboard
    baseline = load_hi(args.subset, "train")["rul"].mean()

    rows = []
    first = None
    for path in files:
        table = pd.read_csv(path).rename(columns={"rul_mid": "rul_pred"})
        name = path.stem.removeprefix(f"{args.subset}_").removesuffix("_stream")
        rows += evaluate(name, table)
        first = table if first is None else first
    base = first[["rul_true"]].assign(rul_pred=baseline)
    rows = evaluate("baseline", base) + rows

    result = pd.DataFrame(rows)
    out = OUTPUTS / f"{args.subset}_evaluatie{'_stream' if args.stream else ''}.csv"
    result.to_csv(out, index=False)
    with pd.option_context("display.float_format", "{:.2f}".format, "display.width", 120):
        print(result.to_string(index=False))
    print(f"\nOpgeslagen: {out.name}")


if __name__ == "__main__":
    main()
