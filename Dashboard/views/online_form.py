import streamlit as st

from constants import SENSORS, SUBSETS, DriftConfig, OnlineConfig
from metrics import METRICS
from models import ONLINE_MODELS
from online import run_experiment
from seeds import seed_range
from storage import save_online_run

NO_DRIFT = "Geen drift"
DRIFT_TYPES = [NO_DRIFT, "Abrupt", "Gradual", "Incremental"]


def stream_form(subset_name: str, custom_sensors: bool) -> None:
    # Form to configure a stream; a finished run goes to st.session_state["online_result"]
    subset = SUBSETS[subset_name]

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
            seed_count_col, first_seed_col = st.columns(2)
            seed_count = seed_count_col.number_input(
                "Aantal seeds",
                min_value=1,
                value=5,
                step=1,
                help="Elke seed herhaalt het experiment met een andere volgorde van base- en intro-motoren.",
            )
            first_seed = first_seed_col.number_input("Eerste seed", min_value=0, value=0, step=1)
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
            parallel = st.checkbox(
                "Parallel draaien",
                value=True,
                help="Seeds, stromen en modellen tegelijk op alle CPU-kernen. Uitkomst is gelijk aan sequentieel.",
            )
            save_model = st.checkbox(
                "Model opslaan",
                help="Eén bestand per model, stroom en seed. Forest is groot.",
            )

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

    if not submitted:
        return

    errors = []
    if not models:
        errors.append("Kies minstens één model.")
    if not metrics:
        errors.append("Kies minstens één metric.")
    if sensors is not None and not sensors:
        errors.append("Kies minstens één sensor, of zet Custom sensoren uit.")
    for error in errors:
        st.error(error)
    if errors:
        return

    drift = None
    if drift_kind != NO_DRIFT:
        drift = DriftConfig(intro_subset=intro_subset, kind=drift_kind, start=int(start), width=int(width))

    config = OnlineConfig(
        subset=subset_name,
        engines=engines,
        sensors=tuple(sensors) if sensors is not None else None,
        rul_cap=int(rul_cap) or None,
        seeds=seed_range(int(first_seed), int(seed_count)),
        models=tuple(models),
        metrics=tuple(metrics),
        window=int(window),
        drift=drift,
    )
    _run(config, save_model=save_model, parallel=parallel)


def _run(config: OnlineConfig, save_model: bool, parallel: bool) -> None:
    bar = st.progress(0.0, text="Stromen opbouwen...")

    def show_progress(done: int, total: int) -> None:
        bar.progress(done / total, text=f"{done} van {total} runs klaar")

    try:
        run_result = run_experiment(
            config, keep_models=save_model, n_jobs=-1 if parallel else 1, progress=show_progress,
        )
        run_id = save_online_run(run_result, save_model=save_model)
    except ValueError as error:
        # Invalid choices detected in drift.py
        st.error(str(error))
    else:
        # Kept in the session so the result stays when other widgets change
        st.session_state["online_result"] = run_result
        st.success(f"Run {run_id} opgeslagen. Bekijk de uitkomst in de andere tabs.")
    finally:
        bar.empty()
