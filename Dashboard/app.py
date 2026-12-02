import polars as pl
import streamlit as st

import plots
from components import svg_download
from constants import SENSORS, SUBSETS, TrainConfig
from metrics import METRICS
from models import MODELS
from storage import config_id, load_runs, save_run
from training import run

# Must be the first Streamlit call
st.set_page_config(page_title="APM Dashboard", layout="wide")


def range_slider(label: str, maximum: int, key: str) -> tuple[int, int]:
    # Range slider from 1 to maximum, full range by default
    return st.slider(label, min_value=1, max_value=maximum, value=(1, maximum), key=key)


# ---------- Sidebar ----------
# Outside the form so the page updates immediately
with st.sidebar:
    st.header("Subset")
    subset_name = st.selectbox("Subset", list(SUBSETS))
    subset = SUBSETS[subset_name]

    custom_sensors = st.toggle(
        "Custom sensoren",
        help="Uit: pdmdata laat constante sensoren automatisch weg.",
    )


st.title("Adaptive Predictive Maintenance dashboard")

# ---------- Subset info ----------
with st.container(border=True):
    st.subheader(subset.name)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Operating conditions", subset.operating_conditions)
    c2.metric("Fault modes", " + ".join(subset.fault_modes))
    c3.metric("Train / test motoren", f"{subset.train_motoren} / {subset.test_motoren}")
    c4.metric("Train / test rijen", f"{subset.train_rijen:,} / {subset.test_rijen:,}".replace(",", "."))


# ---------- Train config ----------
# Form: nothing happens until the button is clicked
with st.form("train_form"):
    data_col, split_col, model_col = st.columns(3)

    with data_col, st.container(border=True):
        st.subheader("Data")
        train_engines = range_slider("Train motoren", subset.train_motoren, f"train_engines_{subset_name}")
        train_cycli = range_slider("Train cycli", subset.train_cycli[1], f"train_cycli_{subset_name}")
        test_engines = range_slider("Test motoren", subset.test_motoren, f"test_engines_{subset_name}")


    with split_col, st.container(border=True):
        st.subheader("Split")
        validation_fraction = st.slider("Validation fraction", 0.05, 0.5, 0.2, step=0.05)
        random_state = st.number_input("Random state", min_value=0, value=0, step=1)
        rul_cap = st.number_input(
            "RUL cap",
            min_value=0,
            value=0,
            step=5,
            help="0 = geen cap. Vaak gebruikt: 125.",
        )

    with model_col, st.container(border=True):
        st.subheader("Model")
        models = st.multiselect("Modellen", list(MODELS), default=list(MODELS)[:1])
        metrics = st.multiselect("Metrics", list(METRICS), default=list(METRICS))
        save_model = st.checkbox("Model opslaan", help="Random Forest is ±25 MB per run.")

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

    submitted = st.form_submit_button("Trainen en opslaan", type="primary", use_container_width=True)


# ---------- Train and save ----------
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
        config = TrainConfig(
            subset=subset_name,
            train_engines=train_engines,
            train_cycli=train_cycli,
            test_engines=test_engines,
            sensors=tuple(sensors) if sensors is not None else None,
            rul_cap=int(rul_cap) or None,
            validation_fraction=validation_fraction,
            random_state=int(random_state),
            models=tuple(models),
            metrics=tuple(metrics),
        )

        previous = load_runs()
        if not previous.is_empty() and config_id(config) in previous["config_id"]:
            st.info("Deze configuratie is al eerder getraind; er komt een nieuwe run bij.")

        try:
            with st.spinner("Bezig met trainen..."):
                result = run(config)
                run_id = save_run(result, save_model=save_model)
        except ValueError as error:
            # Invalid choices detected in data.py
            st.error(str(error))
        else:
            st.success(f"Run {run_id} opgeslagen ({result.duration_s:.1f} s).")


# ---------- Saved runs ----------
st.header("Resultaten")
# No cache, so both pages always match what is on disk
runs = load_runs()
if runs.is_empty():
    st.info("Nog geen runs opgeslagen.")
else:
    split = st.radio("Split", ["test", "validation"], horizontal=True)
    table = runs.filter(pl.col("split") == split)
    event = st.dataframe(table, hide_index=True, on_select="rerun", selection_mode="multi-row")

    st.subheader("Runs vergelijken")
    st.caption("Selecteer rijen in de tabel om alleen die runs te vergelijken.")
    selected = event.selection.rows
    chosen = table[selected] if selected else table
    metric = st.selectbox("Metric", [name for name in METRICS if name in chosen.columns])
    # Runs without this metric have no value
    compare_chart = plots.compare_runs(chosen.drop_nulls(metric), metric)
    st.altair_chart(compare_chart, width="stretch")
    svg_download(compare_chart, f"runs_vergelijken_{metric}", key="svg_compare")
