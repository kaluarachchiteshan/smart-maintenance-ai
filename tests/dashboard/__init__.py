"""Dashboard tests: helpers to import the Streamlit app modules and a synthetic platform."""

from __future__ import annotations

import importlib
import sys
from datetime import datetime
from pathlib import Path

from smart_maintenance.copilot.providers import OfflineProvider
from smart_maintenance.platform import MaintenancePlatform

DASHBOARD_DIR = Path(__file__).resolve().parents[2] / "dashboard"
NOW = datetime(2027, 1, 1, 9, 0)
N_UNITS = 12
_CACHE: dict[str, object] = {}


def load_components():
    """Import ``dashboard/components.py`` the same way the Streamlit pages do."""
    if str(DASHBOARD_DIR) not in sys.path:
        sys.path.insert(0, str(DASHBOARD_DIR))
    return importlib.import_module("components")


def synthetic_platform(tmp_path_factory) -> MaintenancePlatform:
    """A platform trained once on synthetic data, with a fresh in-memory CMMS each call."""
    if "raw" not in _CACHE:
        from conftest import write_subset

        raw = tmp_path_factory.mktemp("dash_raw")
        write_subset(raw, n_units=N_UNITS)
        models = tmp_path_factory.mktemp("dash_models")
        MaintenancePlatform.build(
            raw_dir=raw,
            models_dir=models,
            database_url="sqlite://",
            models=("linear",),
            n_folds=3,
            seed_plant=False,
        )
        _CACHE.update(raw=raw, models=models)
    return MaintenancePlatform.build(
        raw_dir=_CACHE["raw"],
        models_dir=_CACHE["models"],
        database_url="sqlite://",
        train_if_missing=False,
        now=NOW,
        provider=OfflineProvider(),
    )
