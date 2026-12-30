"""Readers for the raw NASA C-MAPSS text files.

Each row is one operating cycle of one engine: unit number, cycle, three
operational settings and 21 sensor channels, whitespace separated.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pandas as pd

from smart_maintenance.config import get_settings
from smart_maintenance.data.download import SUBSETS

SETTING_COLUMNS = [f"setting_{i}" for i in range(1, 4)]
SENSOR_COLUMNS = [f"s_{i}" for i in range(1, 22)]
INDEX_COLUMNS = ["unit", "cycle"]
COLUMNS = INDEX_COLUMNS + SETTING_COLUMNS + SENSOR_COLUMNS

# Physical meaning of each channel (Saxena et al., 2008), used for explanations.
SENSOR_DESCRIPTIONS: dict[str, str] = {
    "s_1": "Fan inlet temperature (T2)",
    "s_2": "LPC outlet temperature (T24)",
    "s_3": "HPC outlet temperature (T30)",
    "s_4": "LPT outlet temperature (T50)",
    "s_5": "Fan inlet pressure (P2)",
    "s_6": "Bypass-duct pressure (P15)",
    "s_7": "HPC outlet pressure (P30)",
    "s_8": "Physical fan speed (Nf)",
    "s_9": "Physical core speed (Nc)",
    "s_10": "Engine pressure ratio (epr)",
    "s_11": "HPC outlet static pressure (Ps30)",
    "s_12": "Fuel flow to Ps30 ratio (phi)",
    "s_13": "Corrected fan speed (NRf)",
    "s_14": "Corrected core speed (NRc)",
    "s_15": "Bypass ratio (BPR)",
    "s_16": "Burner fuel-air ratio (farB)",
    "s_17": "Bleed enthalpy (htBleed)",
    "s_18": "Demanded fan speed (Nf_dmd)",
    "s_19": "Demanded corrected fan speed (PCNfR_dmd)",
    "s_20": "HPT coolant bleed (W31)",
    "s_21": "LPT coolant bleed (W32)",
}

# Dataset characteristics from the NASA readme.
SUBSET_INFO: dict[str, dict[str, int]] = {
    "FD001": {"operating_conditions": 1, "fault_modes": 1},
    "FD002": {"operating_conditions": 6, "fault_modes": 1},
    "FD003": {"operating_conditions": 1, "fault_modes": 2},
    "FD004": {"operating_conditions": 6, "fault_modes": 2},
}

Split = Literal["train", "test"]


def _check_subset(subset: str) -> str:
    subset = subset.upper()
    if subset not in SUBSETS:
        raise ValueError(f"Unknown subset {subset!r}; expected one of {SUBSETS}")
    return subset


def read_cmapss_file(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS, engine="python")
    df[INDEX_COLUMNS] = df[INDEX_COLUMNS].astype(int)
    return df


def load_split(subset: str, split: Split, raw_dir: Path | None = None) -> pd.DataFrame:
    """Load the train or test trajectories of one subset."""
    subset = _check_subset(subset)
    raw_dir = raw_dir or get_settings().raw_dir
    path = raw_dir / f"{split}_{subset}.txt"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `smart-maintenance download-data` first")
    return read_cmapss_file(path)


def load_test_truth(subset: str, raw_dir: Path | None = None) -> pd.Series:
    """True RUL at the last observed cycle of each test engine, indexed by unit."""
    subset = _check_subset(subset)
    raw_dir = raw_dir or get_settings().raw_dir
    values = pd.read_csv(raw_dir / f"RUL_{subset}.txt", header=None).iloc[:, 0].astype(int)
    return pd.Series(values.to_numpy(), index=range(1, len(values) + 1), name="rul")
