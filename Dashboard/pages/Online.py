import polars as pl
import streamlit as st

import plots
from components import svg_download
from constants import SENSORS, SUBSETS, DriftConfig, OnlineConfig
from metrics import METRICS, score_by_rul
from models import ONLINE_MODELS
from online import run_experiment
from storage import load_online_run, online_run_names, save_online_run

st.set_page_config(page_title="Online", layout="wide")

NO_DRIFT = "Geen drift"
DRIFT_TYPES = [NO_DRIFT, "Abrupt", "Gradual", "Incremental"]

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


# ---------- Sidebar ----------
# Outside the form so the page updates immediately
with st.sidebar:
    st.header("Subset")
    subset_name = st.selectbox("Base subset", list(SUBSETS))
    subset = SUBSETS[subset_name]

    custom_sensors = st.toggle(
        "Custom sensoren",
        help="Uit: pdmdata laat constante sensoren automatisch weg.",
    )

    st.header("Opgeslagen runs")
    # No cache, so a run saved just now shows up immediately
    saved = online_run_names()
    if not saved:
        st.caption("Nog geen online runs opgeslagen.")
    else:
        saved_id = st.selectbox("Run", list(saved), format_func=saved.get)
        if st.button("Laden", use_container_width=True):
            st.session_state["online_result"] = load_online_run(saved_id)


st.title("Online learning met concept drift")
st.caption(
    "Puur online: het model start leeg en leert motor voor motor. "
    "Het label van een motor komt pas vrij als die motor faalt (delayed learning)."
)


# ---------- Online config ----------
# Form: nothing happens until the button is clicked
with st.form("online_form"):
    data_col, drift_col, model_col = st.columns(3)

    with data_col, st.container(border=True):
        st.subheader("Data")
        engines = st.slider(
            "Base motoren in de stroom",
            min_value=1,
            max_value=subset.train_motoren,
            value=(1, subset.train_motoren),
            key=f"online_engines_{subset_name}",
        )
        random_state = st.number_input("Random state", min_value=0, value=0, step=1)
        rul_cap = st.number_input(
            "RUL cap",
            min_value=0,
            value=125,
            step=5,
            help="0 = geen cap.",
        )

    with drift_col, st.container(border=True):
        st.subheader("Drift")
        drift_kind = st.selectbox("Drifttype", DRIFT_TYPES, index=1)
        intro_options = [name for name in SUBSETS if name != subset_name]
        intro_subset = st.selectbox(
            "Introductie subset",
            intro_options,
            # FD003 by default: only the fault mode changes, so pure concept drift from FD001
            index=intro_options.index("FD003") if "FD003" in intro_options else 0,
            help="Het concept waar de stroom naartoe drift.",
        )
        start = st.number_input(
            "Start",
            min_value=1,
            value=min(70, subset.train_motoren),
            step=1,
            help="Aantal base motoren voor de drift. Bij gradual is dit het midden van de overgang.",
        )
        width = st.number_input(
            "Breedte",
            min_value=1,
            value=10,
            step=1,
            help="Lengte van de overgang in motoren. Niet gebruikt bij abrupt.",
        )

    with model_col, st.container(border=True):
        st.subheader("Model")
        models = st.multiselect("Modellen", list(ONLINE_MODELS), default=list(ONLINE_MODELS)[:1])
        metrics = st.multiselect(
            "Metrics voor en na drift",
            list(METRICS),
            default=[name for name in ("RMSE", "MSE", "adjusted_R2") if name in METRICS],
        )
        window = st.number_input(
            "Venster (rijen)",
            min_value=50,
            value=500,
            step=50,
            help="Grootte van het schuivende venster voor de prequentiële metrics. 500 rijen is ongeveer 2 motoren.",
        )
        save_model = st.checkbox("Model opslaan", help="Per model twee bestanden: met en zonder drift. Forest is groot.")

    sensors = None
    if custom_sensors:
        with st.container(border=True):
            st.subheader("Sensoren")
            sensors = st.multiselect(
                "Gebruikte sensoren",
                options=list(subset.sensors),
                default=list(subset.sensors),
                format_func=lambda s: f"{s} · {SENSORS[s]}",
            )

    submitted = st.form_submit_button("Stroom draaien en opslaan", type="primary", use_container_width=True)


# ---------- Run ----------
if submitted:
    errors = []
    if not models:
        errors.append("Kies minstens één model.")
    if not metrics:
        errors.append("Kies minstens één metric.")
    if sensors is not None and not sensors:
        errors.append("Kies minstens één sensor, of zet Custom sensoren uit.")

    for error in errors:
        st.error(error)

    if not errors:
        drift = None
        if drift_kind != NO_DRIFT:
            drift = DriftConfig(intro_subset=intro_subset, kind=drift_kind, start=int(start), width=int(width))

        config = OnlineConfig(
            subset=subset_name,
            engines=engines,
            sensors=tuple(sensors) if sensors is not None else None,
            rul_cap=int(rul_cap) or None,
            random_state=int(random_state),
            models=tuple(models),
            metrics=tuple(metrics),
            window=int(window),
            drift=drift,
        )

        try:
            with st.spinner("Stroom draaien..."):
                run_result = run_experiment(config)
                run_id = save_online_run(run_result, save_model=save_model)
        except ValueError as error:
            # Invalid choices detected in drift.py
            st.error(str(error))
        else:
            # Kept in the session so the result stays when other widgets change
            st.session_state["online_result"] = run_result
            st.toast(f"Run {run_id} opgeslagen.")


# ---------- Result ----------
result = st.session_state.get("online_result")
if result is None:
    st.info("Nog geen stroom gedraaid.")
    st.stop()

config = result.config
drift_text = "geen drift" if config.drift is None else (
    f"{config.drift.kind.lower()} naar {config.drift.intro_subset}, start {config.drift.start}"
)
st.success(f"{config.subset}, {drift_text} · klaar in {result.duration_s:.1f} s")

predictions = pl.concat(
    [model.predictions.with_columns(pl.lit(name).alias("model")) for name, model in result.models.items()],
    how="vertical_relaxed",
)


# ---------- 1. Score before and after drift ----------
st.header("Voor en na drift")
st.caption(
    "De stroom zonder drift wordt op hetzelfde moment gesplitst. "
    "Let op: na de drift zijn de stromen niet even lang, de stroom zonder drift heeft alleen de overgebleven base motoren."
)
rows = []
for name, model in result.models.items():
    for stream_name, phases in model.scores.items():
        for phase, scores in phases.items():
            rows.append({"model": name, "stroom": plots.STREAM_LABELS[stream_name], "fase": phase, **scores})
st.dataframe(pl.DataFrame(rows), hide_index=True)


# ---------- 2. Metric over time ----------
st.header("Fout over de tijd")
metric_col, log_col = st.columns([3, 1])
column = metric_col.selectbox("Metric", list(STREAM_METRICS), format_func=STREAM_METRICS.get)
# Log only for errors, adjusted R2 can be negative
log = log_col.toggle("Logaritmische schaal", disabled="adj_r2" in column)
# Engine names follow the drift stream, the stream without drift has the same engines up to the drift
main_stream = "drift" if config.drift is not None else "control"
main_engines = engine_spans(predictions.filter(pl.col("stream") == main_stream))
metric_chart = plots.stream_metric(
    predictions, column, STREAM_METRICS[column], result.drift_start, main_engines,
    log=log and "adj_r2" not in column,
)
st.altair_chart(metric_chart, width="stretch", theme=None)
svg_download(metric_chart, f"online_{config.subset}_{column}", key="svg_metric")


# ---------- 3. True vs predicted RUL ----------
st.header("RUL in de stroom")
stream_names = predictions["stream"].unique(maintain_order=True).to_list()
run_models = predictions["model"].unique(maintain_order=True).to_list()
stream_col, model_col = st.columns(2)
stream_name = stream_col.radio("Stroom", stream_names, format_func=plots.STREAM_LABELS.get, horizontal=True)
# True RUL is always shown, models are toggled
shown_models = model_col.pills("Modellen tonen", run_models, selection_mode="multi", default=run_models)
shown = predictions.filter((pl.col("stream") == stream_name) & pl.col("model").is_in(shown_models or []))

# Engines in stream order, the window picks a part of the stream
order = shown["unit_number"].unique(maintain_order=True).to_list()
default_first = max(0, (config.drift.start if config.drift else 0) - 3)
first, last = st.slider(
    "Motoren in beeld (positie in de stroom)",
    min_value=1,
    max_value=len(order),
    value=(default_first + 1, min(len(order), default_first + 7)),
)
in_view = shown.filter(pl.col("unit_number").is_in(order[first - 1:last]))
if in_view.is_empty():
    st.info("Kies minstens één model om te tonen.")
else:
    rul_chart = plots.stream_rul(in_view, result.drift_start, engine_spans(shown))
    st.altair_chart(rul_chart, width="stretch", theme=None)
    svg_download(rul_chart, f"online_{config.subset}_rul_{stream_name}", key="svg_rul")


# ---------- 4. Error per RUL range (deelvraag 1) ----------
st.header("Fout per RUL-bereik")
st.caption(
    "Is de fout bij een hoge RUL groter dan bij een lage? "
    "De baseline kijkt niet naar de sensoren. Waar een model nauwelijks beter is dan de baseline, "
    "zit er in de sensoren weinig informatie over de RUL. Het hoogste bereik zijn de rijen op de RUL cap."
)
bin_stream_col, bin_metric_col, bin_model_col = st.columns(3)
bin_stream = bin_stream_col.radio(
    "Stroom",
    stream_names,
    # Without drift by default, so only one concept is in the result
    index=stream_names.index("control"),
    format_func=plots.STREAM_LABELS.get,
    horizontal=True,
    key="bin_stream",
)
# R2 is left out: inside one RUL range the true RUL barely varies, so R2 says little
bin_metric = bin_metric_col.selectbox("Metric", [name for name in METRICS if "R2" not in name], key="bin_metric")
bin_models = bin_model_col.pills("Modellen", run_models, selection_mode="multi", default=run_models, key="bin_models")

if not bin_models:
    st.info("Kies minstens één model om te tonen.")
else:
    binned = score_by_rul(
        predictions.filter((pl.col("stream") == bin_stream) & pl.col("model").is_in(bin_models)),
        (bin_metric,),
        len(result.features),
    )
    bin_chart = plots.error_by_rul(binned, bin_metric)
    st.altair_chart(bin_chart, width="stretch", theme=None)
    svg_download(bin_chart, f"online_{config.subset}_fout_per_rul_{bin_metric}", key="svg_bins")
