import math

import altair as alt
import polars as pl

from detection import FALSE_ALARM, FOUND, LATER
from models import MODELS, ONLINE_MODELS

# Fixed color per model, order tested for colorblind readability
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
# Batch and online each start at the first color, they are never in the same chart
COLORS = {**dict(zip(MODELS, SERIES_COLORS)), **dict(zip(ONLINE_MODELS, SERIES_COLORS))}
COLORS["Werkelijk"] = "#898781"   # neutral gray, reference line

ACTUAL = "Werkelijk"

# Altair refuses charts above 5000 rows
MAX_ROWS = 4500

# Most engine names on top of a stream chart, more would overlap
MAX_ENGINE_LABELS = 25

# Stream names in run_experiment -> label in the legend
STREAM_LABELS = {"drift": "met drift", "control": "zonder drift"}

# Alarm status: color and shape, so it also reads without color
ALARM_STATUS = [FOUND, FALSE_ALARM, LATER]
ALARM_COLORS = ["#0aac23", "#dc3c3d", "#898781"]
ALARM_SHAPES = ["circle", "cross", "triangle-up"]

# Plain white layout, use with st.altair_chart(..., theme=None)
TEXT_COLOR = "#333333"
GRID_COLOR = "#e6e6e6"


def motor_trajectory(predictions: pl.DataFrame, unit: int) -> alt.Chart:
    # True and predicted RUL of one engine, one line per model
    motor = predictions.filter(pl.col("unit_number") == unit)
    actual = motor.select(
        "cycle",
        pl.lit(ACTUAL).alias("serie"),
        pl.col("RUL").alias("waarde"),
    ).unique("cycle").sort("cycle")
    predicted = motor.select("cycle", pl.col("model").alias("serie"), pl.col("prediction").alias("waarde"))
    data = pl.concat([actual, predicted])

    base = alt.Chart(data).encode(
        x=alt.X("cycle:Q", title="Cyclus"),
        y=alt.Y("waarde:Q", title="RUL (cycli)"),
        color=alt.Color("serie:N", scale=_color_scale([ACTUAL, *motor["model"].unique(maintain_order=True)]), title=None),
    )
    lines = base.mark_line(strokeWidth=2)
    # Invisible points as a larger hover target for the tooltip
    hover = base.mark_point(size=120, opacity=0).encode(
        tooltip=[alt.Tooltip("serie:N", title="Serie"), alt.Tooltip("cycle:Q", title="Cyclus"),
                 alt.Tooltip("waarde:Q", title="RUL", format=".1f")],
    )
    return (lines + hover).properties(title=f"Motor {unit}", height=360)


def predicted_vs_actual(predictions: pl.DataFrame) -> alt.Chart:
    # One point per engine per model, dashed line is a perfect prediction
    top = float(max(predictions["RUL"].max(), predictions["prediction"].max()))
    diagonal = alt.Chart(pl.DataFrame({"x": [0.0, top], "y": [0.0, top]})).mark_line(
        strokeDash=[4, 4], strokeWidth=1, color=COLORS[ACTUAL],
    ).encode(x="x:Q", y="y:Q")

    points = alt.Chart(predictions).mark_circle(size=70, opacity=0.75).encode(
        x=alt.X("RUL:Q", title="Werkelijke RUL (cycli)"),
        y=alt.Y("prediction:Q", title="Voorspelde RUL (cycli)"),
        color=alt.Color("model:N", scale=_color_scale(predictions["model"].unique(maintain_order=True)), title=None),
        tooltip=[alt.Tooltip("model:N", title="Model"), alt.Tooltip("unit_number:Q", title="Motor"),
                 alt.Tooltip("RUL:Q", title="Werkelijk"), alt.Tooltip("prediction:Q", title="Voorspeld", format=".1f")],
    )
    return (diagonal + points).properties(height=420)


def compare_runs(runs: pl.DataFrame, metric: str) -> alt.Chart:
    # One bar per run and model
    return alt.Chart(runs).mark_bar(cornerRadiusEnd=4, height=alt.RelativeBandSize(0.9)).encode(
        x=alt.X(f"{metric}:Q", title=metric),
        y=alt.Y("run:N", title=None, sort=None),
        yOffset="model:N",
        color=alt.Color("model:N", scale=_color_scale(runs["model"].unique(maintain_order=True)), title=None),
        tooltip=[alt.Tooltip("run:N", title="Run"), alt.Tooltip("model:N", title="Model"),
                 alt.Tooltip(f"{metric}:Q", format=".2f")],
    ).properties(height=alt.Step(18))


def stream_metric(predictions: pl.DataFrame, column: str, title: str, drift_start: int | None,
                  engines: pl.DataFrame, log: bool = False) -> alt.Chart:
    # One line per model and stream over time, dashed = stream without drift
    data = _thin(
        predictions.drop_nulls(column).select(
            "stream_time", "model", pl.col("stream").replace_strict(STREAM_LABELS).alias("stroom"), column,
        )
    )
    lines = alt.Chart(data).mark_line(strokeWidth=1.5).encode(
        x=alt.X("stream_time:Q", title="Tijd in de stroom (rij)"),
        y=alt.Y(f"{column}:Q", title=title, scale=alt.Scale(type="log" if log else "linear")),
        color=alt.Color("model:N", scale=_color_scale(data["model"].unique(maintain_order=True)), title=None),
        strokeDash=alt.StrokeDash(
            "stroom:N",
            scale=alt.Scale(domain=list(STREAM_LABELS.values()), range=[[1, 0], [6, 4]]),
            title=None,
        ),
        tooltip=[alt.Tooltip("model:N", title="Model"), alt.Tooltip("stroom:N", title="Stroom"),
                 alt.Tooltip("stream_time:Q", title="Tijd"), alt.Tooltip(f"{column}:Q", title=title, format=".2f")],
    )
    return _stream_chart(lines, drift_start, engines)


def stream_metric_mean(summary: pl.DataFrame, title: str, has_drift: bool, log: bool = False) -> alt.Chart:
    # Mean over seeds per model and stream, band = mean +- one standard deviation.
    # x is aligned on the drift of every seed, so 0 is the drift start of all seeds.
    data = _thin(
        summary.with_columns(
            pl.col("stream").replace_strict(STREAM_LABELS).alias("stroom"),
            (pl.col("mean") - pl.col("std").fill_null(0)).alias("low"),
            (pl.col("mean") + pl.col("std").fill_null(0)).alias("high"),
        ),
        "aligned_time",
    )
    if log:
        # A log scale cannot show values <= 0
        data = data.with_columns(pl.col("low").clip(lower_bound=data["mean"].min()))

    x_title = "Tijd t.o.v. start drift (rij)" if has_drift else "Tijd in de stroom (rij)"
    x = alt.X("aligned_time:Q", title=x_title)
    y_scale = alt.Scale(type="log" if log else "linear")
    color = alt.Color("model:N", scale=_color_scale(data["model"].unique(maintain_order=True)), title=None)
    dash = alt.StrokeDash(
        "stroom:N",
        scale=alt.Scale(domain=list(STREAM_LABELS.values()), range=[[1, 0], [6, 4]]),
        title=None,
    )

    band = alt.Chart(data).mark_area(opacity=0.15).encode(
        x=x, y=alt.Y("low:Q", title=title, scale=y_scale), y2="high:Q", color=color, detail="stroom:N",
    )
    lines = alt.Chart(data).mark_line(strokeWidth=1.5).encode(
        x=x,
        y=alt.Y("mean:Q", title=title, scale=y_scale),
        color=color,
        strokeDash=dash,
        tooltip=[alt.Tooltip("model:N", title="Model"), alt.Tooltip("stroom:N", title="Stroom"),
                 alt.Tooltip("aligned_time:Q", title="Tijd"),
                 alt.Tooltip("mean:Q", title="Gemiddelde", format=".2f"),
                 alt.Tooltip("std:Q", title="Std", format=".2f"),
                 alt.Tooltip("seeds:Q", title="Seeds")],
    )
    layers = [band, lines]
    if has_drift:
        layers.append(_drift_rule(0))
    return _white(alt.layer(*layers).properties(height=360))


def stream_rul(predictions: pl.DataFrame, drift_start: int | None, engines: pl.DataFrame) -> alt.Chart:
    # True RUL (sawtooth) and predicted RUL per model over a part of the stream
    actual = predictions.select(
        "stream_time",
        pl.lit(ACTUAL).alias("serie"),
        pl.col("RUL").cast(pl.Float64).alias("waarde"),
    ).unique("stream_time").sort("stream_time")
    predicted = predictions.select(
        "stream_time", pl.col("model").alias("serie"), pl.col("prediction").alias("waarde"),
    )
    data = _thin(pl.concat([actual, predicted]))

    lines = alt.Chart(data).mark_line(strokeWidth=1.5).encode(
        x=alt.X("stream_time:Q", title="Tijd in de stroom (rij)"),
        y=alt.Y("waarde:Q", title="RUL (cycli)"),
        color=alt.Color("serie:N", scale=_color_scale([ACTUAL, *predictions["model"].unique(maintain_order=True)]), title=None),
        tooltip=[alt.Tooltip("serie:N", title="Serie"), alt.Tooltip("stream_time:Q", title="Tijd"),
                 alt.Tooltip("waarde:Q", title="RUL", format=".1f")],
    )
    first, last = predictions["stream_time"].min(), predictions["stream_time"].max()
    in_view = drift_start if drift_start is not None and first <= drift_start <= last else None
    shown = engines.filter((pl.col("end") >= first) & (pl.col("start") <= last))
    return _stream_chart(lines, in_view, shown)


def error_by_rul(summary: pl.DataFrame, metric: str) -> alt.Chart:
    # One bar per model in every RUL range (mean over seeds), whisker = min..max over seeds
    data = summary.filter(pl.col("metric") == metric)
    ranges = data.unique("rul_from").sort("rul_from")["rul_range"].to_list()
    x = alt.X("rul_range:N", sort=ranges, title="Werkelijke RUL (cycli)", axis=alt.Axis(labelAngle=0))
    x_offset = alt.XOffset("model:N")
    color = alt.Color("model:N", scale=_color_scale(data["model"].unique(maintain_order=True)), title=None)

    bars = alt.Chart(data).mark_bar().encode(
        x=x,
        xOffset=x_offset,
        y=alt.Y("mean:Q", title=metric),
        color=color,
        tooltip=[alt.Tooltip("model:N", title="Model"), alt.Tooltip("rul_range:N", title="RUL"),
                 alt.Tooltip("mean:Q", title=f"{metric} (gemiddeld)", format=".2f"),
                 alt.Tooltip("min:Q", title="Min over seeds", format=".2f"),
                 alt.Tooltip("max:Q", title="Max over seeds", format=".2f"),
                 alt.Tooltip("seeds:Q", title="Seeds"), alt.Tooltip("rows:Q", title="Rijen")],
    )
    whiskers = alt.Chart(data).mark_rule(color=TEXT_COLOR).encode(
        x=x, xOffset=x_offset, y="min:Q", y2="max:Q",
    )
    return _white(alt.layer(bars, whiskers).properties(height=360))


def detection_rate(summary: pl.DataFrame) -> alt.Chart:
    # Bar = seeds where the drift was found, tick = seeds with an alarm at the same engines without drift
    data = _method_rows(summary).with_columns(
        (100 * pl.col("found") / pl.col("seeds")).alias("found_pct"),
        (100 * pl.col("chance") / pl.col("seeds")).alias("chance_pct"),
    )
    y = alt.Y("method:N", sort=data["method"].to_list(), title=None, axis=alt.Axis(labelLimit=300))
    tooltip = [alt.Tooltip("method:N", title="Methode"), alt.Tooltip("found:Q", title="Seeds gevonden"),
               alt.Tooltip("chance:Q", title="Seeds met alarm zonder drift"), alt.Tooltip("seeds:Q", title="Seeds")]
    bars = alt.Chart(data).mark_bar(cornerRadiusEnd=4, height=14).encode(
        x=alt.X("found_pct:Q", title="Drift gevonden (% van de seeds), streep = alarm zonder drift",
                scale=alt.Scale(domain=[0, 100])),
        y=y,
        # No legend: the model is already in the label of the row
        color=alt.Color("model:N", scale=_color_scale(data["model"].unique(maintain_order=True)), legend=None),
        tooltip=tooltip,
    )
    ticks = alt.Chart(data).mark_tick(color=TEXT_COLOR, thickness=3, height=22).encode(
        x="chance_pct:Q", y=y, tooltip=tooltip,
    )
    return _white(alt.layer(bars, ticks).properties(height=alt.Step(30)))


def detection_timeline(alarms: pl.DataFrame, methods: pl.DataFrame, seeds: list[int],
                       engine_range: tuple[int, int], horizon: int | None, height: int) -> alt.Chart:
    # One row per method, inside it one lane per seed; every mark is an alarm
    rows = _method_rows(methods)["method"].to_list()
    x = alt.X("offset:Q", title="Motoren sinds start drift (1 = eerste motor met drift)",
              scale=alt.Scale(domain=list(engine_range), nice=False))
    marks = alt.Chart(_method_rows(alarms)).mark_point(filled=True, size=45, opacity=1).encode(
        x=x,
        y=alt.Y("method:N", title=None, scale=alt.Scale(domain=rows),
                axis=alt.Axis(labelLimit=300, grid=True, tickBand="extent")),
        yOffset=alt.YOffset("seed:O", scale=alt.Scale(domain=seeds)),
        tooltip=[alt.Tooltip("method:N", title="Methode"), alt.Tooltip("seed:O", title="Seed"),
                 alt.Tooltip("offset:Q", title="Motor sinds drift"),
                 alt.Tooltip("signal:Q", title="Fout (% van normaal)", format=".0f"),
                 alt.Tooltip("status:N", title="Alarm")],
        **_alarm_encoding(),
    )
    layers = [marks, _drift_rule(0.5)]
    if horizon is not None:
        layers.insert(0, _horizon_band(horizon))
    return _white(alt.layer(*layers).properties(height=height))


def detection_signal(engines: pl.DataFrame, alarms: pl.DataFrame, detectors: list[str]) -> alt.Chart:
    # What the detectors see for one model and seed, with one lane of alarms per detector on top
    data = engines.with_columns(pl.col("stream").replace_strict(STREAM_LABELS).alias("stroom"))
    lane = 18
    # Room above the highest value, so the lanes never cover the line
    top = data["signal"].max() * (1 + 0.08 * (len(detectors) + 1))
    x = alt.X("offset:Q", title="Motoren sinds start drift (1 = eerste motor met drift)",
              scale=alt.Scale(domain=[data["offset"].min(), data["offset"].max()], nice=False))

    lines = alt.Chart(data).mark_line(strokeWidth=2, color=COLORS[data["model"][0]]).encode(
        x=x,
        y=alt.Y("signal:Q", title="Fout per motor (% van normaal)", scale=alt.Scale(domain=[0, top], nice=False)),
        strokeDash=alt.StrokeDash(
            "stroom:N", scale=alt.Scale(domain=list(STREAM_LABELS.values()), range=[[1, 0], [6, 4]]), title=None,
        ),
    )
    # Invisible points as a larger hover target for the tooltip
    hover = alt.Chart(data).mark_point(size=120, opacity=0).encode(
        x=x, y="signal:Q",
        tooltip=[alt.Tooltip("stroom:N", title="Stroom"), alt.Tooltip("unit_number:Q", title="Motor"),
                 alt.Tooltip("offset:Q", title="Motor sinds drift"),
                 alt.Tooltip("signal:Q", title="Fout (% van normaal)", format=".0f"),
                 alt.Tooltip("rmse:Q", title="RMSE", format=".1f")],
    )
    layers = [lines, hover, _drift_rule(0.5)]
    for i, name in enumerate(detectors):
        y = alt.value(12 + i * lane)
        layers.append(alt.Chart(pl.DataFrame({"name": [name]})).mark_text(
            align="left", baseline="middle", color=TEXT_COLOR, fontSize=11,
        ).encode(x=alt.value(6), y=y, text="name:N"))
        layers.append(alt.Chart(alarms.filter(pl.col("detector") == name)).mark_point(
            filled=True, size=80, opacity=1,
        ).encode(
            x=x, y=y,
            tooltip=[alt.Tooltip("detector:N", title="Methode"), alt.Tooltip("offset:Q", title="Motor sinds drift"),
                     alt.Tooltip("status:N", title="Alarm")],
            **_alarm_encoding(),
        ))
    return _white(alt.layer(*layers).properties(height=360))


def _method_rows(data: pl.DataFrame) -> pl.DataFrame:
    # Model and detector in one label, models grouped together
    return data.with_columns(pl.format("{} · {}", "model", "detector").alias("method"))


def _alarm_encoding() -> dict:
    return {
        "color": alt.Color("status:N", scale=alt.Scale(domain=ALARM_STATUS, range=ALARM_COLORS), title=None),
        "shape": alt.Shape("status:N", scale=alt.Scale(domain=ALARM_STATUS, range=ALARM_SHAPES), title=None),
    }


def _horizon_band(horizon: int) -> alt.Chart:
    # Engines in which an alarm counts as found
    return alt.Chart(pl.DataFrame({"from": [0.5], "to": [horizon + 0.5]})).mark_rect(
        color=TEXT_COLOR, opacity=0.07,
    ).encode(x="from:Q", x2="to:Q")


def _stream_chart(lines: alt.Chart, drift_start: int | None, engines: pl.DataFrame) -> alt.Chart:
    # Engine numbers on top, drift line, white layout
    layers = [lines, _engine_labels(engines)]
    if drift_start is not None:
        layers.append(_drift_rule(drift_start))
    chart = alt.layer(*layers).properties(height=360, padding={"left": 5, "top": 24, "right": 5, "bottom": 5})
    return _white(chart)


def _engine_labels(engines: pl.DataFrame) -> alt.Chart:
    # Engine number above the middle of its part of the stream, every n-th engine so they don't overlap
    step = max(1, math.ceil(engines.height / MAX_ENGINE_LABELS))
    labels = engines.with_row_index("position").filter(pl.col("position") % step == 0).with_columns(
        ((pl.col("start") + pl.col("end")) / 2).alias("middle"),
    )
    return alt.Chart(labels).mark_text(baseline="bottom", dy=-6, fontSize=10, color=TEXT_COLOR).encode(
        x="middle:Q", y=alt.value(0), text="unit_number:N",
    )


def _drift_rule(drift_start: float) -> alt.Chart:
    # Vertical dashed line where the drift begins
    return alt.Chart(pl.DataFrame({"x": [drift_start]})).mark_rule(
        strokeDash=[4, 4], color=TEXT_COLOR,
    ).encode(x="x:Q", tooltip=[alt.Tooltip("x:Q", title="Start drift")])


def _white(chart: alt.LayerChart) -> alt.LayerChart:
    # White background, dark axes, light grid, like a standard matplotlib plot
    return chart.configure(background="white").configure_view(
        stroke=TEXT_COLOR, strokeWidth=1,
    ).configure_axis(
        domainColor=TEXT_COLOR, tickColor=TEXT_COLOR, labelColor=TEXT_COLOR, titleColor=TEXT_COLOR,
        gridColor=GRID_COLOR, labelFontSize=11, titleFontSize=12, titleFontWeight="normal",
    ).configure_legend(
        labelColor=TEXT_COLOR, titleColor=TEXT_COLOR, labelFontSize=11,
    )


def _thin(data: pl.DataFrame, column: str = "stream_time") -> pl.DataFrame:
    # Keep every n-th moment so the chart stays under the Altair row limit
    step = math.ceil(data.height / MAX_ROWS)
    if step <= 1:
        return data
    # Shifted to start at 0, the aligned time can be negative
    return data.filter((pl.col(column) - pl.col(column).min()) % step == 0)


def _color_scale(names) -> alt.Scale:
    names = list(names)
    return alt.Scale(domain=names, range=[COLORS[name] for name in names])
