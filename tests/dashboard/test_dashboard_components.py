"""Unit tests of the pure dashboard helpers: formatting, colours, tables and figures."""

from __future__ import annotations

import math
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import pytest

from . import load_components, synthetic_platform

ui = load_components()


@pytest.fixture(scope="module")
def platform(tmp_path_factory):
    p = synthetic_platform(tmp_path_factory)
    p.sync_work_orders()
    return p


@pytest.fixture
def fleet():
    return pd.DataFrame(
        {
            "asset_code": ["ENG-003", "ENG-001", "ENG-002", "ENG-004"],
            "unit": [3, 1, 2, 4],
            "cycle": [120, 80, 150, 60],
            "rul_mean": [130.0, 30.0, 10.0, 70.0],
            "rul_lower": [110.0, 15.0, 2.0, 40.0],
            "rul_upper": [150.0, 45.0, 18.0, 95.0],
            "risk": ["low", "critical", "critical", "high"],
            "failure_mode": ["hpc_degradation", "fan_degradation", None, "undetermined"],
            "top_factors": [[], [("HPC outlet temperature (T30)", -12.5)], [], []],
        }
    )


def test_risk_colours_are_fixed_and_distinct():
    assert ui.risk_color("critical") == "#dc3c3d"
    assert ui.risk_color("HIGH") == ui.RISK_COLORS["high"]
    assert ui.risk_color(None) == ui.UNKNOWN_COLOR
    assert len(set(ui.RISK_COLORS.values())) == 4
    assert ui.risk_label("medium") == "MEDIUM"
    assert [ui.risk_rank(r) for r in ("critical", "low", "bogus")] == [0, 3, 4]
    chip = ui.risk_chip("high")
    assert "HIGH" in chip and ui.RISK_COLORS["high"] in chip  # colour never alone


@pytest.mark.parametrize(
    ("func", "value", "expected"),
    [
        (ui.fmt_money, 1_234_567, "$1.23M"),
        (ui.fmt_money, 45_000, "$45k"),
        (ui.fmt_money, 950, "$950"),
        (ui.fmt_money, None, "-"),
        (ui.fmt_pct, 0.1234, "12.3%"),
        (ui.fmt_pct, math.nan, "-"),
        (ui.fmt_hours, 12.34, "12.3 h"),
        (ui.fmt_hours, 480, "20.0 d"),
        (ui.humanize, "hpc_degradation", "Hpc degradation"),
        (ui.humanize, None, "-"),
    ],
)
def test_formatting(func, value, expected):
    assert func(value) == expected


def test_factors_text_accepts_tuples_and_dicts():
    assert ui.factors_text([("T30", -3.21), ("Ps30", 1.0)]) == "T30 (-3.2), Ps30 (+1.0)"
    assert ui.factors_text([{"factor": "T30", "contribution": -1}]) == "T30 (-1.0)"
    assert ui.factors_text([]) == "-"


def test_fleet_table_sorted_by_risk_then_lower_bound(fleet):
    table = ui.fleet_table(fleet)
    assert list(table["Asset"]) == ["ENG-002", "ENG-001", "ENG-004", "ENG-003"]
    assert list(table["Risk"]) == ["CRITICAL", "CRITICAL", "HIGH", "LOW"]
    assert table.loc[1, "Top factors"] == "HPC outlet temperature (T30) (-12.5)"
    assert table.loc[0, "Failure mode"] == "-"
    assert ui.fleet_table(fleet.iloc[0:0]).empty
    assert ui.risk_counts(fleet) == {"critical": 2, "high": 1, "medium": 0, "low": 1}


def test_rul_interval_figure_one_trace_per_present_risk(fleet):
    fig = ui.rul_interval_figure(fleet)
    names = [t.name for t in fig.data]
    assert names == ["CRITICAL", "HIGH", "LOW"]
    critical = fig.data[0]
    assert critical.marker.color == ui.RISK_COLORS["critical"]
    assert list(critical.x) == ["ENG-002", "ENG-001"]
    assert list(critical.error_y.arrayminus) == [8.0, 15.0]
    assert list(fig.layout.xaxis.categoryarray) == ["ENG-002", "ENG-001", "ENG-004", "ENG-003"]
    assert len(ui.rul_interval_figure(fleet, max_engines=2).layout.xaxis.categoryarray) == 2


def test_work_order_helpers():
    assert ui.allowed_actions("open") == ["assign", "cancel"]
    assert ui.allowed_actions("in_progress") == ["complete", "cancel"]
    assert ui.allowed_actions("completed") == []
    techs = [
        {"id": 1, "name": "A", "skills": ["Borescope"], "active": True},
        {"id": 2, "name": "B", "skills": ["mechanical"], "active": True},
        {"id": 3, "name": "C", "skills": ["borescope"], "active": False},
    ]
    assert [t["id"] for t in ui.qualified_technicians(techs, "borescope")] == [1]
    assert [t["id"] for t in ui.qualified_technicians(techs, None)] == [1, 2]
    table = ui.work_orders_table(
        [
            {
                "number": "WO-2027-00001",
                "asset_code": "ENG-001",
                "title": "t",
                "type": "predictive",
                "priority": "high",
                "status": "in_progress",
                "required_skill": "borescope",
                "technician": None,
                "due_date": datetime(2027, 1, 5, 13),
                "estimated_hours": 12.0,
                "total_cost": 0.0,
            }
        ]
    )
    row = table.iloc[0]
    assert (row["Priority"], row["Status"], row["Due"], row["Technician"]) == (
        "HIGH",
        "In progress",
        "2027-01-05",
        "-",
    )
    assert ui.work_orders_table([]).columns[0] == "Number"


def test_platform_backed_figures(platform):
    code = platform.fleet_predictions()["asset_code"].iloc[0]
    detail = platform.asset_detail(code)
    sensors = detail["sensors"][:3]
    trend = ui.sensor_trend_figure(detail["history"], sensors, detail["sensor_descriptions"])
    assert len(trend.data) == 2 * len(sensors)
    assert sensors[0] in trend.layout.annotations[0].text

    pred = detail["prediction"]
    gauge = ui.rul_gauge_figure(pred["rul_mean"], pred["rul_lower"], pred["rul_upper"])
    assert gauge.data[0].value == pytest.approx(pred["rul_mean"])
    assert gauge.data[0].gauge.threshold.value == pytest.approx(pred["rul_lower"])

    econ = platform.maintenance_economics(code)
    fig = ui.economics_figure(econ)
    assert fig.data[1].x[0] == pytest.approx(econ["optimal_cycles"])

    factors = ui.factors_figure([{"factor": "T30", "contribution": -4.0}])
    assert factors.data[0].marker.color[0] == ui.RISK_COLORS["critical"]


def test_schedule_figures(platform):
    result = platform.build_schedule(horizon_days=7, time_limit_s=1, method="greedy")
    gantt = ui.gantt_figure(result.frame)
    assert {t.name for t in gantt.data} <= {"CRITICAL", "HIGH", "MEDIUM", "LOW"}
    assert sum(len(t.y) for t in gantt.data) == len(result.frame)
    util = ui.utilisation_figure(result.utilisation)
    assert len(util.data[0].y) == len(result.utilisation)
    assert isinstance(ui.gantt_figure(result.frame.iloc[0:0]), go.Figure)
    load = ui.schedule_days(result.frame)
    assert load.to_numpy().sum() == pytest.approx(result.frame["duration_hours"].sum())


def test_kpi_drift_and_registry_views(platform):
    kpis = platform.kpis(365)
    tiles = ui.kpi_tiles(kpis)
    assert [t[0] for t in tiles][:3] == ["MTBF", "MTTR", "Availability"]
    assert all(isinstance(v, str) for _, v, _ in tiles)
    backlog = ui.backlog_figure(kpis["backlog"]["by_priority"])
    assert list(backlog.data[0].x) == ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
    assert len(ui.cost_by_type_figure(kpis["costs"]["by_type"]).data[0].x) == 3

    report = platform.drift_report()
    table = ui.drift_table(report.features, {"s_2": "LPC outlet temperature (T24)"})
    assert list(table.columns) == ["Sensor", "Description", "PSI", "KS", "Status"]
    assert table["PSI"].is_monotonic_decreasing
    fig = ui.drift_figure(report.features)
    assert len(fig.data[0].y) == len(report.features)

    registry = ui.registry_table(platform.model_info()["registry"])
    assert registry.loc[0, "Stage"] == "production"
