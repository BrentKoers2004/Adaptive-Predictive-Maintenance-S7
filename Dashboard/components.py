from functools import partial

import altair as alt
import streamlit as st

try:
    import vl_convert
except ImportError:
    # Optional, only needed for the SVG download
    vl_convert = None

# Fixed size for the report: 2:1 fits a Word page without becoming flat
REPORT_WIDTH = 700
REPORT_HEIGHT = 350


def svg_download(chart: alt.TopLevelMixin, file_name: str, key: str) -> None:
    # Download button for a chart as SVG in report size, the SVG is only made on click
    if vl_convert is None:
        st.caption("SVG-download: installeer eerst vl-convert-python.")
        return
    st.download_button(
        "Download SVG",
        data=partial(_to_svg, chart),
        file_name=f"{file_name}.svg",
        mime="image/svg+xml",
        key=key,
        icon=":material/download:",
    )


def _to_svg(chart: alt.TopLevelMixin) -> str:
    sized = chart.properties(width=REPORT_WIDTH, height=REPORT_HEIGHT)
    return vl_convert.vegalite_to_svg(sized.to_dict())
