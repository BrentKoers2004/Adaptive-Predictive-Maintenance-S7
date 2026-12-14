import polars as pl
import streamlit as st

import plots
from components import svg_download
from metrics import METRICS, mean_over_time, score_by_rul, summarize_seeds
from online import CONTROL, DRIFT, OnlineRunResult

# Option in the seed pickers that shows the mean over all seeds
ALL_SEEDS = "Gemiddelde over seeds"

# Column from add_stream_metrics -> label in the dashboard
STREAM_METRICS = {
    "rolling_rmse": "Prequentiële RMSE",
    "cumulative_rmse": "Cumulatieve RMSE",
    "rolling_mse": "Prequentiële MSE",
    "cumulative_mse": "Cumulatieve MSE",
    "rolling_adj_r2": "Prequentiële adjusted R²",
    "cumulative_adj_r2": "Cumulatieve adjusted R²",
}


def engine_spans(stream_rows: pl.DataFrame) -> pl.DataFrame:
    # First and last stream_time of every engine, in stream order
    return stream_rows.group_by("unit_number", maintain_order=True).agg(
        pl.col("stream_time").min().alias("start"),
        pl.col("stream_time").max().alias("end"),
    )


def seed_label(seed) -> str:
    return seed if seed == ALL_SEEDS else f"Seed {seed}"


def stream_names(result: OnlineRunResult) -> list[str]:
    present = result.predictions["stream"].unique()
    return [name for name in (DRIFT, CONTROL) if name in present]


def render_results(result: OnlineRunResult) -> None:
    # All prediction sections of one online run
    score_table(result)
    metric_over_time(result)
    rul_in_stream(result)
    error_per_rul(result)


# ---------- 1. Score before and after drift ----------
def score_table(result: OnlineRunResult) -> None:
    st.header("Voor en na drift")
    st.caption(
        "Gemiddelde over de seeds, met de standaardafwijking (sd) ernaast. "
        "De stroom zonder drift wordt per seed op hetzelfde moment gesplitst. "
        "Let op: na de drift zijn de stromen niet even lang, de stroom zonder drift heeft alleen de overgebleven base motoren."
    )
    labelled_scores = result.scores.with_columns(
        pl.col("stream").replace_strict(plots.STREAM_LABELS).alias("stroom"),
    ).rename({"phase": "fase"})

    summary = summarize_seeds(labelled_scores, ["model", "stroom", "fase", "metric"])
    wide = summary.pivot(on="metric", index=["model", "stroom", "fase", "seeds"], values=["mean", "std"])
    # Mean and sd next to each other per metric, in the order chosen in the form
    metric_columns = []
    for metric in result.config.metrics:
        metric_columns += [pl.col(f"mean_{metric}").alias(metric), pl.col(f"std_{metric}").alias(f"{metric} sd")]
    st.dataframe(wide.select("model", "stroom", "fase", "seeds", *metric_columns), hide_index=True)

    with st.expander("Scores per seed"):
        st.dataframe(
            labelled_scores.pivot(on="metric", index=["seed", "model", "stroom", "fase"], values="value"),
            hide_index=True,
        )


# ---------- 2. Metric over time ----------
def metric_over_time(result: OnlineRunResult) -> None:
    config = result.config
    predictions = result.predictions
    seeds = result.seeds["seed"].to_list()
    has_drift = config.drift is not None

    st.header("Fout over de tijd")
    metric_col, view_col, log_col = st.columns([2, 2, 1])
    column = metric_col.selectbox("Metric", list(STREAM_METRICS), format_func=STREAM_METRICS.get, key="time_metric")
    time_view = view_col.selectbox("Weergave", [ALL_SEEDS, *seeds], format_func=seed_label, key="time_view")
    # Log only for errors, adjusted R2 can be negative
    log = log_col.toggle("Logaritmische schaal", disabled="adj_r2" in column, key="time_log") and "adj_r2" not in column

    if time_view == ALL_SEEDS:
        st.caption(
            "Lijn = gemiddelde over de seeds, band = ± 1 standaardafwijking. "
            "De tijd is per seed uitgelijnd op de start van de drift (0), omdat de motoren per seed "
            "in een andere volgorde komen. Alleen momenten die alle seeds bereiken worden getoond."
        )
        chart = plots.stream_metric_mean(
            mean_over_time(predictions, column), STREAM_METRICS[column], has_drift, log=log,
        )
    else:
        # Engine names follow the drift stream, the stream without drift has the same engines up to the drift
        main_stream = DRIFT if has_drift else CONTROL
        drift_starts = dict(result.seeds.iter_rows())
        seed_rows = predictions.filter(pl.col("seed") == time_view)
        main_engines = engine_spans(
            seed_rows.filter((pl.col("stream") == main_stream) & (pl.col("model") == config.models[0]))
        )
        chart = plots.stream_metric(
            seed_rows, column, STREAM_METRICS[column], drift_starts[time_view], main_engines, log=log,
        )
    st.altair_chart(chart, width="stretch", theme=None)
    svg_download(chart, f"online_{config.subset}_{column}_{time_view}", key="svg_metric")


# ---------- 3. True vs predicted RUL ----------
def rul_in_stream(result: OnlineRunResult) -> None:
    config = result.config
    run_models = list(config.models)
    seeds = result.seeds["seed"].to_list()
    drift_starts = dict(result.seeds.iter_rows())

    st.header("RUL in de stroom")
    seed_col, stream_col, model_col = st.columns([1, 1, 2])
    # One seed: averaging a sawtooth over different engine orders has no meaning
    rul_seed = seed_col.selectbox("Seed", seeds, format_func=seed_label, key="rul_seed")
    stream_name = stream_col.radio(
        "Stroom", stream_names(result), format_func=plots.STREAM_LABELS.get, horizontal=True, key="rul_stream",
    )
    # True RUL is always shown, models are toggled
    shown_models = model_col.pills(
        "Modellen tonen", run_models, selection_mode="multi", default=run_models, key="rul_models",
    )
    shown = result.predictions.filter(
        (pl.col("seed") == rul_seed) & (pl.col("stream") == stream_name) & pl.col("model").is_in(shown_models or [])
    )

    if shown.is_empty():
        st.info("Kies minstens één model om te tonen.")
        return

    # Engines in stream order, the window picks a part of the stream
    order = shown["unit_number"].unique(maintain_order=True).to_list()
    drift_start = config.drift.start if config.drift is not None else 0
    default_first = min(max(0, drift_start - 3), len(order) - 1)
    first, last = st.slider(
        "Motoren in beeld (positie in de stroom)",
        min_value=1,
        max_value=len(order),
        value=(default_first + 1, min(len(order), default_first + 7)),
        key="rul_window",
    )
    in_view = shown.filter(pl.col("unit_number").is_in(order[first - 1:last]))
    chart = plots.stream_rul(in_view, drift_starts[rul_seed], engine_spans(shown))
    st.altair_chart(chart, width="stretch", theme=None)
    svg_download(chart, f"online_{config.subset}_rul_{stream_name}_seed{rul_seed}", key="svg_rul")


# ---------- 4. Error per RUL range (deelvraag 1) ----------
def error_per_rul(result: OnlineRunResult) -> None:
    config = result.config
    run_models = list(config.models)
    names = stream_names(result)

    st.header("Fout per RUL-bereik")
    st.caption(
        "Is de fout bij een hoge RUL groter dan bij een lage? "
        "De baseline kijkt niet naar de sensoren. Waar een model nauwelijks beter is dan de baseline, "
        "zit er in de sensoren weinig informatie over de RUL. Het hoogste bereik zijn de rijen op de RUL cap. "
        "Balk = gemiddelde over de seeds, streep = laagste tot hoogste seed."
    )
    stream_col, metric_col, model_col = st.columns(3)
    bin_stream = stream_col.radio(
        "Stroom",
        names,
        # Without drift by default, so only one concept is in the result
        index=names.index(CONTROL),
        format_func=plots.STREAM_LABELS.get,
        horizontal=True,
        key="bin_stream",
    )
    # R2 is left out: inside one RUL range the true RUL barely varies, so R2 says little
    bin_metric = metric_col.selectbox("Metric", [name for name in METRICS if "R2" not in name], key="bin_metric")
    bin_models = model_col.pills("Modellen", run_models, selection_mode="multi", default=run_models, key="bin_models")

    if not bin_models:
        st.info("Kies minstens één model om te tonen.")
        return

    binned = score_by_rul(
        result.predictions.filter((pl.col("stream") == bin_stream) & pl.col("model").is_in(bin_models)),
        (bin_metric,),
        len(result.features),
    )
    keys = ["model", "rul_from", "rul_range", "metric"]
    bin_summary = summarize_seeds(binned, keys).join(
        binned.group_by(keys).agg(pl.col("rows").mean().round().cast(pl.Int64)), on=keys,
    )
    chart = plots.error_by_rul(bin_summary, bin_metric)
    st.altair_chart(chart, width="stretch", theme=None)
    svg_download(chart, f"online_{config.subset}_fout_per_rul_{bin_metric}", key="svg_bins")
