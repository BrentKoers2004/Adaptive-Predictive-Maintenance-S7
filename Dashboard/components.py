from functools import partial

import altair as alt
import streamlit as st

from storage import load_online_run, online_run_names

try:
    import vl_convert
except ImportError:
    # Optional, only needed for the SVG download
    vl_convert = None

# Fixed size for the report: 2:1 fits a Word page without becoming flat
REPORT_WIDTH = 700
REPORT_HEIGHT = 350


def online_run_picker() -> None:
    # Sidebar part that loads a saved online run into st.session_state["online_result"]
    st.header("Opgeslagen runs")
    # No cache, so a run saved just now shows up immediately
    saved = online_run_names()
    if not saved:
        st.caption("Nog geen online runs opgeslagen.")
        return
    saved_id = st.selectbox("Run", list(saved), format_func=saved.get)
    if st.button("Laden", use_container_width=True):
        st.session_state["online_result"] = load_online_run(saved_id)


def svg_download(chart: alt.TopLevelMixin, file_name: str, key: str, height: int = REPORT_HEIGHT) -> None:
    # Download button for a chart as SVG in report size, the SVG is only made on click
    if vl_convert is None:
        st.caption("SVG-download: installeer eerst vl-convert-python.")
        return
    st.download_button(
        "Download SVG",
        data=partial(_to_svg, chart, height),
        file_name=f"{file_name}.svg",
        mime="image/svg+xml",
        key=key,
        icon=":material/download:",
    )


def _to_svg(chart: alt.TopLevelMixin, height: int) -> str:
    sized = chart.properties(width=REPORT_WIDTH, height=height)
    return vl_convert.vegalite_to_svg(sized.to_dict())
