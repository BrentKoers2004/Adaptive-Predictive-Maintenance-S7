from dataclasses import dataclass

import polars as pl
import streamlit as st

import plots
from components import svg_download
from detection import (
    DETECTORS, add_signal, detect, engine_errors, label_alarms, summarize_detection,
)
from online import CONTROL, DRIFT, OnlineRunResult


@dataclass
class Detection:
    # Everything the result sections need, made once per rerun
    engines: pl.DataFrame
    alarms: pl.DataFrame
    summary: pl.DataFrame
    detectors: list[str]
    models: list[str]
    warmup: int
    horizon: int


@st.cache_data(show_spinner="Alarmen berekenen...", max_entries=20)
def run_detection(run_key: str, _engines: pl.DataFrame, settings: dict, warmup: int) -> pl.DataFrame:
    # run_key stands for the engines, hashing the table itself is slower
    return detect(_engines, settings, warmup)


def render_detection(result: OnlineRunResult) -> None:
    # Drift detection on the errors of a finished run, the models do not run again
    st.caption(
        "De detectoren krijgen één waarde per motor: de fout van het model, zodra de motor gefaald is. "
        "De modellen draaien niet opnieuw, dus je kunt instellingen direct vergelijken."
    )
    if result.config.drift is None:
        st.info("Deze run heeft geen drift. Kies een run met drift.")
        return

    detection = settings_and_alarms(result)
    if detection is None:
        return
    detection_rate(result, detection)
    alarm_timeline(result, detection)
    detector_signal(result, detection)


# ---------- Settings ----------
def settings_and_alarms(result: OnlineRunResult) -> Detection | None:
    # Settings panel plus the alarms that follow from it; None when nothing can be shown
    config = result.config
    run_key = result.started_at.isoformat()

    engines = engine_errors(result.predictions)
    first_drift = engines["drift_position"].min()
    if first_drift < 5:
        st.error("De drift begint te vroeg: er zijn minstens 4 motoren nodig om het normale niveau te bepalen.")
        return None
    # Engines without drift left after the start, the chance level is measured on these
    control_left = (
        engines.filter((pl.col("stream") == CONTROL) & (pl.col("model") == config.models[0]))
        .group_by("seed").agg((pl.col("offset") >= 1).sum().alias("left"))["left"].min()
    )

    with st.container(border=True):
        detector_col, model_col, warmup_col, horizon_col = st.columns([3, 3, 2, 2])
        detectors = detector_col.pills(
            "Methodes", list(DETECTORS), selection_mode="multi", default=list(DETECTORS), key="det_methods",
        )
        models = model_col.pills(
            "Modellen", config.models, selection_mode="multi", default=config.models, key=f"det_models_{run_key}",
        )
        warmup = warmup_col.number_input(
            "Opwarmen (motoren)", min_value=4, max_value=first_drift - 1, value=min(20, first_drift - 1), step=1,
            key=f"det_warmup_{run_key}",
            help="Het model leert dan nog. Deze motoren geven geen alarm en bepalen het normale niveau (100%).",
        )
        max_horizon = control_left or 50
        horizon = horizon_col.number_input(
            "Telt als gevonden (motoren)", min_value=1, max_value=max_horizon, value=min(20, max_horizon), step=1,
            key=f"det_horizon_{run_key}",
            help="Een alarm telt als gevonden als het binnen dit aantal motoren na de start van de drift komt.",
        )

        settings = {}
        with st.expander("Instellingen per methode"):
            for name, column in zip(DETECTORS, st.columns(len(DETECTORS))):
                column.markdown(f"**{name}**")
                # The fields follow from DETECTORS, so a new method gets them automatically
                values = {
                    key: column.number_input(
                        param.label, min_value=param.min_value, max_value=param.max_value, value=param.default,
                        step=param.step, help=param.help, key=f"det_{name}_{key}",
                    )
                    for key, param in DETECTORS[name].params.items()
                }
                if name in detectors:
                    settings[name] = values

    if not settings or not models:
        st.info("Kies minstens één methode en één model.")
        return None
    if not control_left:
        st.warning("Na de start van de drift zijn er geen motoren zonder drift over, dus het kansniveau is onbekend (0).")

    engines = add_signal(engines, warmup)
    try:
        alarms = run_detection(run_key, engines, settings, warmup)
    except ValueError as error:
        # Impossible combination of settings, see detection.py
        st.error(str(error))
        return None

    alarms = label_alarms(alarms, horizon)
    summary = summarize_detection(engines, alarms, list(settings), warmup, horizon)
    # Models grouped together, in the order of the run
    model_order = pl.Enum(config.models)
    summary = summary.filter(pl.col("model").is_in(models)).sort(pl.col("model").cast(model_order), maintain_order=True)
    alarms = alarms.filter(pl.col("model").is_in(models))
    return Detection(engines, alarms, summary, list(settings), models, warmup, horizon)


# ---------- 1. Does it work? ----------
def detection_rate(result: OnlineRunResult, detection: Detection) -> None:
    st.header("Welke methode vindt de drift?")
    st.caption(
        f"Balk = seeds met een alarm binnen {detection.horizon} motoren na de start van de drift. "
        "Streep = seeds met een alarm bij dezelfde motoren in de stroom zonder drift. "
        "Komt de balk niet duidelijk voorbij de streep, dan kan het toeval zijn."
    )
    chart = plots.detection_rate(detection.summary)
    st.altair_chart(chart, width="stretch", theme=None)
    svg_download(chart, f"detectie_{result.config.subset}_gevonden", key="svg_rate")

    st.dataframe(
        detection.summary.select(
            pl.col("model").alias("Model"),
            pl.col("detector").alias("Methode"),
            pl.col("found").alias("Gevonden (seeds)"),
            pl.col("chance").alias("Alarm zonder drift (seeds)"),
            pl.col("seeds").alias("Seeds"),
            pl.col("delay_engines").alias("Vertraging (motoren, mediaan)"),
            pl.col("delay_cycles").alias("Vertraging (cycli, mediaan)"),
            pl.col("false_per_100").round(2).alias("Valse alarmen per 100 motoren"),
        ),
        hide_index=True,
    )


# ---------- 2. When do the alarms come? ----------
def alarm_timeline(result: OnlineRunResult, detection: Detection) -> None:
    seeds = list(result.config.seeds)
    st.header("Wanneer gaan de alarmen af?")
    st.caption("Elk teken is een alarm, elke seed heeft een eigen regel. Het grijze vlak telt als gevonden.")
    stream_name = st.radio(
        "Stroom", [DRIFT, CONTROL], format_func=plots.STREAM_LABELS.get, horizontal=True, key="det_stream",
    )
    checked = detection.engines.filter(pl.col("position") > detection.warmup)
    # Enough height per seed to tell them apart, within limits for many seeds
    height = detection.summary.height * min(max(40, 8 * len(seeds)), 160)
    chart = plots.detection_timeline(
        detection.alarms.filter(pl.col("stream") == stream_name), detection.summary, seeds,
        (checked["offset"].min() - 1, checked["offset"].max() + 1),
        detection.horizon if stream_name == DRIFT else None, height,
    )
    st.altair_chart(chart, width="stretch", theme=None)
    svg_download(chart, f"detectie_{result.config.subset}_alarmen_{stream_name}", key="svg_timeline", height=height)


# ---------- 3. Why does the alarm go off? ----------
def detector_signal(result: OnlineRunResult, detection: Detection) -> None:
    st.header("Waarom gaat het alarm af?")
    st.caption("Dit is wat de detectoren zien: 100% is de normale fout van het model. De alarmen staan bovenaan.")
    model_col, seed_col = st.columns(2)
    model = model_col.selectbox("Model", detection.models, key="det_signal_model")
    seed = seed_col.selectbox("Seed", list(result.config.seeds), format_func=lambda s: f"Seed {s}", key="det_signal_seed")
    chosen = (pl.col("model") == model) & (pl.col("seed") == seed)
    checked = detection.engines.filter(pl.col("position") > detection.warmup)
    chart = plots.detection_signal(
        checked.filter(chosen), detection.alarms.filter(chosen & (pl.col("stream") == DRIFT)), detection.detectors,
    )
    st.altair_chart(chart, width="stretch", theme=None)
    svg_download(chart, f"detectie_{result.config.subset}_signaal_{model}_seed{seed}", key="svg_signal")
