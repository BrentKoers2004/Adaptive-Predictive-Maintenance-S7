import polars as pl
from pdmdata.tasks.metrics import nasa_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, root_mean_squared_error


# ---------- Batch: one score per split ----------

def score(names: tuple[str, ...], y_true, y_pred, n_features: int) -> dict[str, float]:
    # float() so the result is JSON serializable
    results = {}
    for name in names:
        if name == "adjusted_R2":
            results[name] = float(adjusted_r2(y_true, y_pred, n_features))
        else:
            results[name] = float(METRICS[name](y_true, y_pred))

    return results


def adjusted_r2(y_true, y_pred, p):
    n = len(y_true)
    r2 = r2_score(y_true, y_pred)
    return 1 - (1 - r2) * (n - 1) / (n - p - 1)


# Dashboard name -> function(y_true, y_pred) -> float
METRICS = {
    "RMSE": root_mean_squared_error,
    "MSE": mean_squared_error,
    "R2": r2_score,
    "NASA score": nasa_score,   # C-MAPSS metric, late predictions weigh more
    "MAE": mean_absolute_error,
    "adjusted_R2": adjusted_r2,
}


# metrics over the stream

def add_stream_metrics(result: pl.DataFrame, n_features: int, window: int = 500) -> pl.DataFrame:
    # Prequential (sliding window) and cumulative RMSE, MSE and adjusted R2, in stream order
    y = pl.col("RUL").cast(pl.Float64)
    err2 = (pl.col("prediction") - y) ** 2
    n_cum = pl.int_range(1, pl.len() + 1)

    # Sums for R2: SS_res = sum of squared errors, SS_tot = sum y^2 - (sum y)^2 / n
    ss_res_roll = err2.rolling_sum(window)
    ss_tot_roll = (y ** 2).rolling_sum(window) - y.rolling_sum(window) ** 2 / window
    ss_res_cum = err2.cum_sum()
    ss_tot_cum = (y ** 2).cum_sum() - y.cum_sum() ** 2 / n_cum

    return result.sort("stream_time").with_columns(
        err2.rolling_mean(window).alias("rolling_mse"),
        err2.rolling_mean(window).sqrt().alias("rolling_rmse"),
        _adjusted_r2(ss_res_roll, ss_tot_roll, pl.lit(window), n_features).alias("rolling_adj_r2"),
        (ss_res_cum / n_cum).alias("cumulative_mse"),
        (ss_res_cum / n_cum).sqrt().alias("cumulative_rmse"),
        _adjusted_r2(ss_res_cum, ss_tot_cum, n_cum, n_features).alias("cumulative_adj_r2"),
    )


def _adjusted_r2(ss_res: pl.Expr, ss_tot: pl.Expr, n: pl.Expr, p: int) -> pl.Expr:
    # Null when R2 is undefined: no variation in y, or too few rows for p features
    r2 = 1 - ss_res / ss_tot
    adjusted = 1 - (1 - r2) * (n - 1) / (n - p - 1)
    return pl.when((ss_tot > 0) & (n > p + 1)).then(adjusted).otherwise(None)


def drift_start(result: pl.DataFrame) -> int | None:
    # First stream_time with any intro concept; > 0 so incremental blends count too
    start = result.filter(pl.col("concept") > 0)["stream_time"].min()
    return None if start is None else int(start)


def score_by_rul(predictions: pl.DataFrame, names: tuple[str, ...], n_features: int,
                 bin_size: int = 25) -> pl.DataFrame:
    # One score per seed, model and RUL range, one row per metric so a chart can pick one
    binned = predictions.with_columns((pl.col("RUL") // bin_size * bin_size).alias("rul_from"))
    rows = []
    for (seed, model, rul_from), group in binned.group_by("seed", "model", "rul_from"):
        scores = score(names, group["RUL"], group["prediction"], n_features)
        for metric, value in scores.items():
            rows.append({
                "seed": seed,
                "model": model,
                "rul_from": rul_from,
                "rul_range": f"{rul_from}-{rul_from + bin_size - 1}",
                "rows": group.height,
                "metric": metric,
                "value": value,
            })
    return pl.DataFrame(rows).sort("rul_from", "model", "seed")


# ---------- Aggregation over seeds ----------

def summarize_seeds(scores: pl.DataFrame, by: list[str], value: str = "value") -> pl.DataFrame:
    # Mean, spread and number of seeds per group; std is null with a single seed
    return scores.group_by(by, maintain_order=True).agg(
        pl.col(value).mean().alias("mean"),
        pl.col(value).std().alias("std"),
        pl.col(value).min().alias("min"),
        pl.col(value).max().alias("max"),
        pl.col("seed").n_unique().alias("seeds"),
    )


def mean_over_time(predictions: pl.DataFrame, column: str) -> pl.DataFrame:
    # Stream metric per model and stream, averaged over seeds on the aligned time axis.
    # Only moments that every seed reaches are kept, so the mean never silently mixes fewer seeds.
    n_seeds = predictions["seed"].n_unique()
    return (
        summarize_seeds(predictions.drop_nulls(column), ["model", "stream", "aligned_time"], value=column)
        .filter(pl.col("seeds") == n_seeds)
        .sort("aligned_time")
    )


def score_phases(result: pl.DataFrame, start: int | None, names: tuple[str, ...],
                 n_features: int) -> dict[str, dict[str, float]]:
    # One score per phase; without drift the whole stream is one phase
    if start is None:
        return {"hele stroom": score(names, result["RUL"], result["prediction"], n_features)}
    phases = {
        "voor drift": result.filter(pl.col("stream_time") < start),
        "na drift": result.filter(pl.col("stream_time") >= start),
    }
    # A phase can be empty, e.g. the stream without drift when all base engines come before the start
    return {
        phase: score(names, rows["RUL"], rows["prediction"], n_features)
        for phase, rows in phases.items()
        if not rows.is_empty()
    }
