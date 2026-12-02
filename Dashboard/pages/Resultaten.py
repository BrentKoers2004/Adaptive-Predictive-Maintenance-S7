import polars as pl
import streamlit as st

import plots
from components import svg_download
from storage import delete_run, load_all_predictions, load_runs

st.set_page_config(page_title="Resultaten", layout="wide")
st.title("Resultaten per run")

# No cache, so new and deleted runs show up immediately
runs = load_runs()
if runs.is_empty():
    st.info("Nog geen runs opgeslagen. Train eerst een model op de hoofdpagina.")
    st.stop()

names = dict(runs.select("run_id", "run").unique(maintain_order=True).iter_rows())
run_id = st.selectbox("Run", list(names), format_func=names.get)

with st.popover("Run verwijderen"):
    st.write(f"**{names[run_id]}** en alle bestanden ervan permanent verwijderen?")
    if st.button("Ja, verwijderen", type="primary"):
        try:
            delete_run(run_id)
        except OSError as error:
            # e.g. a file still open in another program
            st.error(f"Verwijderen mislukt: {error}")
        else:
            st.rerun()
st.dataframe(runs.filter(pl.col("run_id") == run_id), hide_index=True)
predictions = load_all_predictions(run_id)

# Toggle models for both plots, true RUL is always shown
run_models = predictions["model"].unique(maintain_order=True).to_list()
shown = st.pills("Modellen tonen", run_models, selection_mode="multi", default=run_models)
if not shown:
    st.info("Kies minstens één model om te tonen.")
    st.stop()
predictions = predictions.filter(pl.col("model").is_in(shown))


# ---------- 1. One engine over time (validation has full trajectories) ----------
st.subheader("RUL-verloop per motor (validatie)")
validation = predictions.filter(pl.col("split") == "validation")
if validation.is_empty():
    st.info("Deze run heeft geen validatieset (validation fraction 0).")
else:
    unit = st.selectbox("Motor", validation["unit_number"].unique().sort())
    trajectory_chart = plots.motor_trajectory(validation, unit)
    st.altair_chart(trajectory_chart, width="stretch")
    svg_download(trajectory_chart, f"{names[run_id]}_motor_{unit}", key="svg_trajectory")


# ---------- 2. Official test: one prediction per engine ----------
st.subheader("Voorspeld vs. werkelijk (test)")
st.caption("Eén punt per testmotor, op de laatste gemeten cyclus. Op de stippellijn is de voorspelling perfect.")
test_chart = plots.predicted_vs_actual(predictions.filter(pl.col("split") == "test"))
st.altair_chart(test_chart, width="stretch")
svg_download(test_chart, f"{names[run_id]}_voorspeld_vs_werkelijk", key="svg_test")
