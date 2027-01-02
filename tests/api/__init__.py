"""REST API tests; helpers build a synthetic platform trained once per session."""

from __future__ import annotations

from datetime import datetime

from smart_maintenance.copilot.providers import OfflineProvider
from smart_maintenance.platform import MaintenancePlatform

NOW = datetime(2027, 1, 1, 9, 0)
N_UNITS = 10
_DIRS: dict[str, object] = {}


def trained_dirs(tmp_path_factory):
    """Synthetic raw data and a registered champion model, created once."""
    if "raw" not in _DIRS:
        from conftest import write_subset

        raw = tmp_path_factory.mktemp("api_raw")
        write_subset(raw, n_units=N_UNITS)
        models = tmp_path_factory.mktemp("api_models")
        MaintenancePlatform.build(
            raw_dir=raw,
            models_dir=models,
            database_url="sqlite://",
            models=("linear",),
            n_folds=3,
            seed_plant=False,
        )
        _DIRS.update(raw=raw, models=models)
    return _DIRS["raw"], _DIRS["models"]


def synthetic_platform(tmp_path_factory) -> MaintenancePlatform:
    """A platform on a fresh in-memory CMMS database."""
    raw, models = trained_dirs(tmp_path_factory)
    return MaintenancePlatform.build(
        raw_dir=raw,
        models_dir=models,
        database_url="sqlite://",
        train_if_missing=False,
        now=NOW,
        provider=OfflineProvider(),
    )
