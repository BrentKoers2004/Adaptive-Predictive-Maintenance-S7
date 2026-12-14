import streamlit as st

from components import online_run_picker
from constants import SUBSETS
from online import OnlineRunResult
from views.drift_detection import render_detection
from views.online_form import stream_form
from views.online_results import render_results

st.set_page_config(page_title="Online", layout="wide")


def run_banner(result: OnlineRunResult) -> None:
    # One line about the run shown in the result tabs
    config = result.config
    drift_text = "geen drift" if config.drift is None else (
        f"{config.drift.kind.lower()} naar {config.drift.intro_subset}, start {config.drift.start}"
    )
    st.success(f"{config.subset}, {drift_text} · {len(config.seeds)} seeds · klaar in {result.duration_s:.1f} s")


# ---------- Sidebar ----------
# Outside the form so the page updates immediately
with st.sidebar:
    st.header("Subset")
    subset_name = st.selectbox("Base subset", list(SUBSETS))
    custom_sensors = st.toggle(
        "Custom sensoren",
        help="Uit: pdmdata laat constante sensoren automatisch weg.",
    )
    online_run_picker()


st.title("Online learning met concept drift")
st.caption(
    "Puur online: het model start leeg en leert motor voor motor. "
    "Het label van een motor komt pas vrij als die motor faalt (delayed learning). "
    "Elke seed is een volledige herhaling met een andere motorvolgorde; "
    "binnen een seed zien alle modellen en beide stromen exact dezelfde data."
)

# Filled after the form, so a run made in this rerun already shows up
banner = st.container()
run_tab, results_tab, detection_tab = st.tabs(["Stroom draaien", "Voorspellingen", "Driftdetectie"])

with run_tab:
    stream_form(subset_name, custom_sensors)

result = st.session_state.get("online_result")
if result is None:
    with banner:
        st.info("Nog geen stroom gedraaid. Draai een stroom of laad links een opgeslagen run.")
else:
    with banner:
        run_banner(result)
    with results_tab:
        render_results(result)
    with detection_tab:
        render_detection(result)
