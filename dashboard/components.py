"""Shared dashboard building blocks.

Pure helpers (formatting, colour mapping, dataframe shaping and Plotly figure
builders) come first and do not touch Streamlit state, so they can be unit
tested. The Streamlit-bound helpers at the bottom load the platform once per
process and render the common page chrome.
"""

from __future__ import annotations

import importlib
import math
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# -- palette ---------------------------------------------------------------------------
RISK_ORDER: tuple[str, ...] = ("critical", "high", "medium", "low")
RISK_COLORS: dict[str, str] = {
    "critical": "#dc3c3d",  # red
    "high": "#f18a59",  # orange
    "medium": "#fbb315",  # amber
    "low": "#0aac23",  # green
}
UNKNOWN_COLOR = "#8c8c8c"
PRIORITY_COLORS = RISK_COLORS  # work-order priorities share the risk scale
DRIFT_COLORS = {"ok": RISK_COLORS["low"], "warn": RISK_COLORS["medium"], "alert": "#dc3c3d"}
ACCENT = "#2a6fdb"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
TEXT = "#333333"
RISK_THRESHOLDS = {"critical": 20.0, "high": 50.0, "medium": 100.0}

STATUS_LABELS = {
    "open": "Open",
    "assigned": "Assigned",
    "in_progress": "In progress",
    "completed": "Completed",
    "cancelled": "Cancelled",
}
ACTIVE_STATUSES = ("open", "assigned", "in_progress")


def risk_color(risk: str | None) -> str:
    """Hex colour of a risk level or work-order priority (grey when unknown)."""
    return RISK_COLORS.get(str(risk or "").lower(), UNKNOWN_COLOR)


def risk_label(risk: str | None) -> str:
    """Upper-case label that always accompanies a risk colour."""
    return str(risk or "unknown").upper()


def risk_rank(risk: str | None) -> int:
    risk = str(risk or "").lower()
    return RISK_ORDER.index(risk) if risk in RISK_ORDER else len(RISK_ORDER)


# -- formatting ------------------------------------------------------------------------
def _missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def fmt_number(value: Any, digits: int = 0, suffix: str = "") -> str:
    if _missing(value):
        return "-"
    return f"{float(value):,.{digits}f}{suffix}"


def fmt_money(value: Any) -> str:
    if _missing(value):
        return "-"
    value = float(value)
    if abs(value) >= 1e6:
        return f"${value / 1e6:,.2f}M"
    if abs(value) >= 1e4:
        return f"${value / 1e3:,.0f}k"
    return f"${value:,.0f}"


def fmt_pct(value: Any, digits: int = 1) -> str:
    return "-" if _missing(value) else f"{float(value) * 100:.{digits}f}%"


def fmt_hours(value: Any) -> str:
    if _missing(value):
        return "-"
    value = float(value)
    return f"{value / 24:,.1f} d" if value >= 240 else f"{value:,.1f} h"


def humanize(value: Any) -> str:
    """``hpc_degradation -> Hpc degradation``; ``None -> '-'``."""
    if _missing(value) or value == "":
        return "-"
    text = str(value).replace("_", " ")
    return text[:1].upper() + text[1:]


def factors_text(factors: Any, n: int = 2) -> str:
    if not isinstance(factors, (list, tuple)) or not factors:
        return "-"
    parts = []
    for item in list(factors)[:n]:
        if isinstance(item, Mapping):
            name, value = item["factor"], item["contribution"]
        else:
            name, value = item
        parts.append(f"{name} ({float(value):+.1f})")
    return ", ".join(parts)


# -- dataframe shaping -----------------------------------------------------------------
def risk_counts(fleet: pd.DataFrame) -> dict[str, int]:
    """Engines per risk level in the fixed order critical -> low."""
    counts = fleet["risk"].value_counts() if "risk" in fleet else pd.Series(dtype=int)
    return {level: int(counts.get(level, 0)) for level in RISK_ORDER}


def sort_by_risk(fleet: pd.DataFrame) -> pd.DataFrame:
    if fleet.empty:
        return fleet
    ranked = fleet.assign(_rank=fleet["risk"].map(risk_rank))
    return ranked.sort_values(["_rank", "rul_lower"]).drop(columns="_rank")


def fleet_table(fleet: pd.DataFrame) -> pd.DataFrame:
    """Readable fleet table: one row per engine, most urgent first."""
    columns = [
        "Asset",
        "Unit",
        "Cycle",
        "Risk",
        "RUL",
        "RUL lower",
        "RUL upper",
        "Failure mode",
        "Top factors",
    ]
    if fleet.empty:
        return pd.DataFrame(columns=columns)
    fleet = sort_by_risk(fleet)
    return pd.DataFrame(
        {
            "Asset": fleet["asset_code"].to_numpy(),
            "Unit": fleet["unit"].astype(int).to_numpy(),
            "Cycle": fleet["cycle"].astype(int).to_numpy(),
            "Risk": [risk_label(r) for r in fleet["risk"]],
            "RUL": fleet["rul_mean"].round(0).to_numpy(),
            "RUL lower": fleet["rul_lower"].round(0).to_numpy(),
            "RUL upper": fleet["rul_upper"].round(0).to_numpy(),
            "Failure mode": [humanize(m) for m in fleet["failure_mode"]],
            "Top factors": [factors_text(f) for f in fleet["top_factors"]],
        }
    )


def work_orders_table(rows: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """Readable work-order table."""
    columns = [
        "Number",
        "Asset",
        "Title",
        "Type",
        "Priority",
        "Status",
        "Skill",
        "Technician",
        "Due",
        "Est. h",
        "Cost",
    ]
    records = [
        {
            "Number": r["number"],
            "Asset": r["asset_code"],
            "Title": r["title"],
            "Type": humanize(r["type"]),
            "Priority": risk_label(r["priority"]),
            "Status": STATUS_LABELS.get(r["status"], humanize(r["status"])),
            "Skill": humanize(r.get("required_skill")),
            "Technician": r.get("technician") or "-",
            "Due": pd.Timestamp(r["due_date"]).strftime("%Y-%m-%d") if r.get("due_date") else "-",
            "Est. h": r.get("estimated_hours"),
            "Cost": fmt_money(r.get("total_cost")) if r.get("total_cost") else "-",
        }
        for r in rows
    ]
    return pd.DataFrame(records, columns=columns)


def allowed_actions(status: str) -> list[str]:
    """Lifecycle actions offered for a work order in ``status``."""
    return {
        "open": ["assign", "cancel"],
        "assigned": ["assign", "start", "cancel"],
        "in_progress": ["complete", "cancel"],
    }.get(status, [])


def qualified_technicians(
    technicians: Sequence[Mapping[str, Any]], skill: str | None
) -> list[Mapping[str, Any]]:
    """Active technicians holding ``skill`` (all active ones when no skill is needed)."""
    active = [t for t in technicians if t.get("active", True)]
    if not skill:
        return active
    wanted = skill.strip().lower()
    return [t for t in active if wanted in {s.lower() for s in t["skills"]}]


def kpi_tiles(kpis: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    """``(label, value, help)`` tuples for the KPI header row."""
    rel, backlog, costs, planned = (
        kpis["reliability"],
        kpis["backlog"],
        kpis["costs"],
        kpis["planned"],
    )
    return [
        ("MTBF", fmt_hours(rel["mtbf_hours"]), "Operating hours per failure, fleet-wide"),
        ("MTTR", fmt_hours(rel["mttr_hours"]), "Mean repair downtime per failure"),
        ("Availability", fmt_pct(rel["availability"], 2), "MTBF / (MTBF + MTTR)"),
        ("Failures", str(rel["failures"]), "Functional failures in the window"),
        ("Backlog", str(backlog["total"]), "Open, assigned and in-progress work orders"),
        ("Overdue", str(backlog["overdue"]), "Active work orders past their due date"),
        ("Maintenance cost", fmt_money(costs["total_cost"]), "Labour + parts, completed"),
        ("Planned ratio", fmt_pct(planned["ratio"], 0), "Predictive + preventive share"),
    ]


def drift_table(features: pd.DataFrame, descriptions: Mapping[str, str] | None = None):
    """Drift features (index or ``feature`` column) as a readable table, worst first."""
    frame = features.reset_index() if "feature" not in features.columns else features.copy()
    frame = frame.sort_values("psi", ascending=False)
    descriptions = descriptions or {}
    return pd.DataFrame(
        {
            "Sensor": frame["feature"].to_numpy(),
            "Description": [descriptions.get(f, "-") for f in frame["feature"]],
            "PSI": frame["psi"].round(3).to_numpy(),
            "KS": frame["ks"].round(3).to_numpy(),
            "Status": [str(s).upper() for s in frame["status"]],
        }
    )


def registry_table(versions: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    rows = []
    for v in versions:
        metrics = v.get("metrics", {})
        rows.append(
            {
                "Version": f"v{v['version']}",
                "Stage": v["stage"],
                "Model": v.get("tags", {}).get("model", "-"),
                "RMSE": round(metrics.get("rmse", float("nan")), 2),
                "MAE": round(metrics.get("mae", float("nan")), 2),
                "PHM08 score": round(metrics.get("phm08_score", float("nan")), 1),
                "Coverage": fmt_pct(metrics.get("coverage")),
                "Created": str(v.get("created_at", ""))[:19].replace("T", " "),
            }
        )
    return pd.DataFrame(rows)


def schedule_days(frame: pd.DataFrame) -> pd.DataFrame:
    """Planned hours per day and technician (for a compact load table)."""
    if frame.empty:
        return pd.DataFrame()
    return frame.pivot_table(
        index="technician_id", columns="day", values="duration_hours", aggfunc="sum", fill_value=0
    )


# -- figures ---------------------------------------------------------------------------
def _style(fig: go.Figure, height: int = 380, **layout: Any) -> go.Figure:
    fig.update_layout(
        height=height,
        margin={"l": 10, "r": 10, "t": 40, "b": 10},
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": TEXT, "size": 13},
        hoverlabel={"bgcolor": "white"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        **layout,
    )
    fig.update_xaxes(showgrid=False, linecolor=AXIS, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False)
    return fig


def rul_interval_figure(fleet: pd.DataFrame, max_engines: int = 40) -> go.Figure:
    """Predicted RUL with its interval per engine, most urgent first, coloured by risk."""
    fleet = sort_by_risk(fleet).head(max_engines)
    fig = go.Figure()
    for level in RISK_ORDER:
        part = fleet[fleet["risk"] == level]
        if part.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=part["asset_code"],
                y=part["rul_mean"],
                mode="markers",
                name=risk_label(level),
                marker={"color": risk_color(level), "size": 9, "line": {"width": 2}},
                marker_line_color="white",
                error_y={
                    "type": "data",
                    "symmetric": False,
                    "array": part["rul_upper"] - part["rul_mean"],
                    "arrayminus": part["rul_mean"] - part["rul_lower"],
                    "color": risk_color(level),
                    "thickness": 2,
                    "width": 0,
                },
                customdata=part[["rul_lower", "rul_upper", "failure_mode"]].to_numpy(),
                hovertemplate="<b>%{x}</b><br>RUL %{y:.0f} cycles"
                "<br>interval %{customdata[0]:.0f}-%{customdata[1]:.0f}"
                "<br>mode %{customdata[2]}<extra></extra>",
            )
        )
    for level, value in RISK_THRESHOLDS.items():
        fig.add_hline(
            y=value,
            line={"color": AXIS, "width": 1, "dash": "dot"},
            annotation_text=f"{level} <= {value:.0f}",
            annotation_position="top right",
            annotation_font={"size": 11, "color": "#666"},
        )
    fig.update_xaxes(categoryorder="array", categoryarray=list(fleet["asset_code"]))
    fig.update_yaxes(title="Remaining useful life (cycles)", rangemode="tozero")
    return _style(fig, height=420)


def risk_bar_figure(counts: Mapping[str, int]) -> go.Figure:
    levels = [lvl for lvl in RISK_ORDER if lvl in counts]
    fig = go.Figure(
        go.Bar(
            x=[counts[lvl] for lvl in levels],
            y=[risk_label(lvl) for lvl in levels],
            orientation="h",
            marker_color=[risk_color(lvl) for lvl in levels],
            text=[counts[lvl] for lvl in levels],
            textposition="outside",
            hovertemplate="%{y}: %{x} engines<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(title="Engines")
    return _style(fig, height=240, showlegend=False)


def sensor_trend_figure(
    history: pd.DataFrame,
    sensors: Sequence[str],
    descriptions: Mapping[str, str] | None = None,
    columns: int = 2,
    smooth: int = 5,
) -> go.Figure:
    """Small multiples: one panel per sensor with raw values and a rolling mean."""
    descriptions = descriptions or {}
    sensors = list(sensors)
    rows = max(1, math.ceil(len(sensors) / columns))
    titles = [f"{s} - {descriptions.get(s, s)}" for s in sensors]
    fig = make_subplots(
        rows=rows, cols=columns, subplot_titles=titles, vertical_spacing=0.32 / rows
    )
    for i, sensor in enumerate(sensors):
        row, col = i // columns + 1, i % columns + 1
        fig.add_trace(
            go.Scatter(
                x=history["cycle"],
                y=history[sensor],
                mode="lines",
                line={"color": "#b5c7e8", "width": 1},
                name="raw",
                showlegend=i == 0,
                legendgroup="raw",
                hovertemplate="cycle %{x}<br>%{y:.3f}<extra>" + sensor + "</extra>",
            ),
            row=row,
            col=col,
        )
        fig.add_trace(
            go.Scatter(
                x=history["cycle"],
                y=history[sensor].rolling(smooth, min_periods=1).mean(),
                mode="lines",
                line={"color": ACCENT, "width": 2},
                name=f"{smooth}-cycle mean",
                showlegend=i == 0,
                legendgroup="mean",
                hoverinfo="skip",
            ),
            row=row,
            col=col,
        )
    fig.update_annotations(font_size=12)
    return _style(fig, height=max(260, 210 * rows))


def rul_gauge_figure(rul_mean: float, rul_lower: float, rul_upper: float) -> go.Figure:
    """Gauge of the mean RUL over risk bands; the interval is drawn as a bar-range marker."""
    top = max(150.0, math.ceil(rul_upper / 25) * 25)
    bands = [
        (0, RISK_THRESHOLDS["critical"], "critical"),
        (RISK_THRESHOLDS["critical"], RISK_THRESHOLDS["high"], "high"),
        (RISK_THRESHOLDS["high"], RISK_THRESHOLDS["medium"], "medium"),
        (RISK_THRESHOLDS["medium"], top, "low"),
    ]
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=rul_mean,
            number={"suffix": " cycles", "valueformat": ".0f"},
            title={"text": f"Interval {rul_lower:.0f} - {rul_upper:.0f} cycles"},
            gauge={
                "axis": {"range": [0, top]},
                "bar": {"color": "#333333", "thickness": 0.25},
                "steps": [
                    {"range": [lo, hi], "color": risk_color(level)} for lo, hi, level in bands
                ],
                "threshold": {
                    "line": {"color": "#111111", "width": 3},
                    "thickness": 0.9,
                    "value": rul_lower,
                },
            },
        )
    )
    return _style(fig, height=280)


def factors_figure(factors: Sequence[Mapping[str, Any]]) -> go.Figure:
    """Top SHAP factors: cycles of RUL removed (negative) or added per sensor."""
    names = [f["factor"] for f in factors][::-1]
    values = [float(f["contribution"]) for f in factors][::-1]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=names,
            orientation="h",
            marker_color=[RISK_COLORS["critical"] if v < 0 else ACCENT for v in values],
            text=[f"{v:+.1f}" for v in values],
            textposition="outside",
            hovertemplate="%{y}<br>%{x:+.2f} cycles of RUL<extra></extra>",
        )
    )
    fig.update_xaxes(title="Contribution to predicted RUL (cycles)", zeroline=True)
    fig.update_yaxes(showgrid=False)
    return _style(fig, height=max(200, 60 * len(names) + 80), showlegend=False)


def economics_figure(econ: Mapping[str, Any]) -> go.Figure:
    """Expected cost per cycle of life versus intervention time, with the optimum."""
    curve = pd.DataFrame(econ["curve"])
    fig = go.Figure(
        go.Scatter(
            x=curve["cycles"],
            y=curve["cost_rate"],
            mode="lines",
            line={"color": ACCENT, "width": 2},
            name="Predictive policy",
            customdata=curve["failure_probability"],
            hovertemplate="maintain in %{x:.0f} cycles<br>%{y:$,.0f} per cycle"
            "<br>P(failure first) %{customdata:.1%}<extra></extra>",
        )
    )
    fig.add_hline(
        y=econ["run_to_failure_cost_rate"],
        line={"color": RISK_COLORS["critical"], "dash": "dash", "width": 2},
        annotation_text="Run to failure",
        annotation_position="top left",
    )
    fig.add_trace(
        go.Scatter(
            x=[econ["optimal_cycles"]],
            y=[econ["predictive_cost_rate"]],
            mode="markers",
            marker={"size": 11, "color": ACCENT, "line": {"color": "white", "width": 2}},
            name="Optimum",
            hovertemplate="optimum %{x:.0f} cycles<br>%{y:$,.0f} per cycle<extra></extra>",
        )
    )
    fig.update_xaxes(title="Cycles from now until the planned intervention")
    fig.update_yaxes(title="Expected cost per cycle of life (USD)", rangemode="tozero")
    return _style(fig, height=340)


def gantt_figure(frame: pd.DataFrame) -> go.Figure:
    """Technician Gantt chart coloured by work-order priority."""
    fig = go.Figure()
    if frame.empty:
        return _style(fig, height=200)
    for level in RISK_ORDER:
        part = frame[frame["priority"] == level]
        if part.empty:
            continue
        duration_ms = (part["finish"] - part["start"]).dt.total_seconds() * 1000
        fig.add_trace(
            go.Bar(
                base=part["start"],
                x=duration_ms,
                y=part["technician_id"],
                orientation="h",
                name=risk_label(level),
                marker={"color": risk_color(level), "line": {"color": "white", "width": 2}},
                customdata=part[["job_id", "asset_id", "title", "required_skill"]].to_numpy(),
                hovertemplate="<b>%{customdata[0]}</b> %{customdata[1]}<br>%{customdata[2]}"
                "<br>skill %{customdata[3]}<br>%{base|%a %d %b %H:%M}<extra></extra>",
            )
        )
    technicians = sorted(frame["technician_id"].unique())
    fig.update_xaxes(type="date", showgrid=True, gridcolor=GRID)
    fig.update_yaxes(categoryorder="array", categoryarray=technicians[::-1], showgrid=False)
    return _style(fig, height=max(260, 44 * len(technicians) + 120), barmode="overlay")


def utilisation_figure(utilisation: pd.DataFrame) -> go.Figure:
    frame = utilisation.sort_values("utilisation")
    fig = go.Figure(
        go.Bar(
            x=frame["utilisation"],
            y=frame["technician_id"],
            orientation="h",
            marker_color=ACCENT,
            text=[
                f"{u:.0%} ({j} jobs)"
                for u, j in zip(frame["utilisation"], frame["jobs"], strict=True)
            ],
            textposition="outside",
            hovertemplate="%{y}: %{x:.0%}<extra></extra>",
        )
    )
    fig.update_xaxes(tickformat=".0%", range=[0, max(1.0, float(frame["utilisation"].max()) * 1.2)])
    fig.update_yaxes(showgrid=False)
    return _style(fig, height=max(220, 36 * len(frame) + 80), showlegend=False)


def backlog_figure(by_priority: Mapping[str, int]) -> go.Figure:
    levels = [lvl for lvl in RISK_ORDER if lvl in by_priority]
    fig = go.Figure(
        go.Bar(
            x=[risk_label(lvl) for lvl in levels],
            y=[by_priority[lvl] for lvl in levels],
            marker_color=[risk_color(lvl) for lvl in levels],
            text=[by_priority[lvl] for lvl in levels],
            textposition="outside",
            hovertemplate="%{x}: %{y} work orders<extra></extra>",
        )
    )
    fig.update_yaxes(title="Active work orders", rangemode="tozero")
    return _style(fig, height=300, showlegend=False)


def cost_by_type_figure(by_type: Mapping[str, float]) -> go.Figure:
    names = list(by_type)
    fig = go.Figure(
        go.Bar(
            x=[humanize(n) for n in names],
            y=[by_type[n] for n in names],
            marker_color=ACCENT,
            text=[fmt_money(by_type[n]) for n in names],
            textposition="outside",
            hovertemplate="%{x}: %{y:$,.0f}<extra></extra>",
        )
    )
    fig.update_yaxes(title="Cost (USD)", rangemode="tozero")
    return _style(fig, height=300, showlegend=False)


def drift_figure(features: pd.DataFrame) -> go.Figure:
    """PSI per sensor against the 0.1 (watch) and 0.25 (act) limits."""
    frame = features.reset_index() if "feature" not in features.columns else features
    frame = frame.sort_values("psi")
    fig = go.Figure(
        go.Bar(
            x=frame["psi"],
            y=frame["feature"],
            orientation="h",
            marker_color=[DRIFT_COLORS.get(str(s), UNKNOWN_COLOR) for s in frame["status"]],
            text=[
                f"{p:.2f} {str(s).upper()}"
                for p, s in zip(frame["psi"], frame["status"], strict=True)
            ],
            textposition="outside",
            hovertemplate="%{y}: PSI %{x:.3f}<extra></extra>",
        )
    )
    for value, label in ((0.1, "watch"), (0.25, "act")):
        fig.add_vline(
            x=value,
            line={"color": AXIS, "dash": "dot"},
            annotation_text=label,
            annotation_position="top",
        )
    fig.update_xaxes(title="Population stability index")
    fig.update_yaxes(showgrid=False)
    return _style(fig, height=max(240, 30 * len(frame) + 80), showlegend=False)


# -- Streamlit-bound helpers -----------------------------------------------------------
FACTORY_ENV = "SM_DASHBOARD_FACTORY"
_override: Any = None


def set_platform_override(platform: Any) -> None:
    """Serve ``platform`` instead of building one (tests and notebooks)."""
    global _override
    _override = platform


def _factory_from_env() -> Callable[[], Any] | None:
    spec = os.environ.get(FACTORY_ENV, "").strip()
    if not spec:
        return None
    module_name, _, attr = spec.partition(":")
    return getattr(importlib.import_module(module_name), attr or "build_platform")


def _build_platform() -> Any:
    factory = _factory_from_env()
    if factory is not None:
        return factory()
    from smart_maintenance.platform import MaintenancePlatform

    return MaintenancePlatform.from_settings(os.environ.get("SM_SUBSET", "FD001"))


def get_platform() -> Any:
    """The process-wide platform (override, ``SM_DASHBOARD_FACTORY`` or settings)."""
    if _override is not None:
        return _override
    import streamlit as st

    @st.cache_resource(show_spinner="Loading model, CMMS and fleet data...")
    def _cached() -> Any:
        return _build_platform()

    return _cached()


CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1400px;}
div[data-testid="stMetric"] {background: rgba(127,127,127,0.06); border-radius: 8px;
  padding: 0.6rem 0.9rem; border: 1px solid rgba(127,127,127,0.15);}
.risk-chip {display:inline-block; padding:2px 10px; border-radius:12px; color:#fff;
  font-weight:600; font-size:0.85rem; letter-spacing:0.02em;}
.risk-chip.medium {color:#0b0b0b;}
</style>
"""


def risk_chip(risk: str | None) -> str:
    """HTML chip: the colour always comes with the risk label."""
    level = str(risk or "").lower()
    return (
        f'<span class="risk-chip {level}" style="background:{risk_color(level)}">'
        f"{risk_label(level)}</span>"
    )


def page_header(title: str, caption: str | None = None) -> Any:
    """Shared page chrome; returns the platform."""
    import streamlit as st

    st.markdown(CSS, unsafe_allow_html=True)
    st.title(title)
    if caption:
        st.caption(caption)
    platform = get_platform()
    with st.sidebar:
        st.markdown("**Smart Maintenance AI**")
        st.caption(
            f"Subset {platform.bundle.subset} - model {platform.bundle.version}\n\n"
            f"Reference time {platform.now:%Y-%m-%d %H:%M} UTC"
        )
    return platform
