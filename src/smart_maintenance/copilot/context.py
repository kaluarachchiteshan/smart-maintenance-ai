"""Compact, structured fleet context for the copilot.

Built from plain values so it can be filled from the API, the database or a notebook
without depending on any ORM.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date

RISK_LEVELS = ("CRITICAL", "HIGH", "MEDIUM", "LOW")
PRIORITY_LEVELS = ("CRITICAL", "HIGH", "MEDIUM", "LOW")
CLOSED_STATUSES = frozenset({"DONE", "CLOSED", "COMPLETED", "CANCELLED", "CANCELED"})

_KEYWORD_RE = re.compile(
    r"(?:\b(?:engine|eng|unit|asset|turbofan)|එන්ජිම|එන්ජිමේ|එන්ජින්)"
    r"\s*(?:no\.?|number|id)?\s*[-#:_]?\s*0*(\d{1,4})\b",
    re.IGNORECASE,
)


def _rank(value: str | None, levels: tuple[str, ...]) -> int:
    value = (value or "").upper()
    return levels.index(value) if value in levels else len(levels)


@dataclass(frozen=True)
class AssetSnapshot:
    """Latest health prediction for one engine."""

    asset_code: str
    unit_id: int
    rul_mean: float
    rul_lower: float
    rul_upper: float
    risk: str
    failure_mode: str | None = None
    top_factors: list[tuple[str, float]] = field(default_factory=list)

    @property
    def risk_rank(self) -> int:
        return _rank(self.risk, RISK_LEVELS)

    def rul_text(self) -> str:
        return f"{self.rul_mean:.0f} cycles ({self.rul_lower:.0f}-{self.rul_upper:.0f})"

    def factors_text(self, n: int = 3) -> str:
        return ", ".join(f"{name} ({weight:+.2f})" for name, weight in self.top_factors[:n])


@dataclass(frozen=True)
class WorkOrderSnapshot:
    """A CMMS work order as seen by the copilot."""

    number: str
    asset_code: str
    status: str
    priority: str
    due_date: date | str | None = None
    technician: str | None = None

    @property
    def is_open(self) -> bool:
        return self.status.upper() not in CLOSED_STATUSES

    def due_text(self) -> str:
        if self.due_date is None:
            return "-"
        return self.due_date.isoformat() if isinstance(self.due_date, date) else str(self.due_date)

    def summary(self) -> str:
        tech = self.technician or "unassigned"
        return (
            f"{self.number} ({self.asset_code}, {self.status}, {self.priority}, "
            f"due {self.due_text()}, {tech})"
        )


class FleetContext:
    """The set of asset predictions and work orders the copilot may talk about."""

    def __init__(
        self,
        assets: Iterable[AssetSnapshot] = (),
        work_orders: Iterable[WorkOrderSnapshot] = (),
    ):
        self.assets: list[AssetSnapshot] = list(assets)
        self.work_orders: list[WorkOrderSnapshot] = list(work_orders)
        self._prefixes = {
            code.split("-")[0].lower()
            for code in (a.asset_code for a in self.assets)
            if "-" in code
        }

    def __len__(self) -> int:
        return len(self.assets)

    def risk_counts(self) -> dict[str, int]:
        counts = Counter(asset.risk.upper() for asset in self.assets)
        return {level: counts.get(level, 0) for level in RISK_LEVELS}

    def most_at_risk(self, n: int = 5) -> list[AssetSnapshot]:
        """Assets ordered by risk level, then by lowest predicted RUL."""
        ordered = sorted(self.assets, key=lambda a: (a.risk_rank, a.rul_mean, a.asset_code))
        return ordered[:n]

    def _by_number(self, number: int) -> AssetSnapshot | None:
        for asset in self.assets:
            if asset.unit_id == number:
                return asset
        for asset in self.assets:
            digits = re.findall(r"\d+", asset.asset_code)
            if digits and int(digits[-1]) == number:
                return asset
        return None

    def find_assets(self, text: str) -> list[AssetSnapshot]:
        """All assets mentioned in free text, in order of first mention.

        Accepts ``ENG-042``, ``eng42``, ``engine 42``, ``unit #42``, ``asset 42``.
        """
        found: list[tuple[int, AssetSnapshot]] = []
        lowered = text.lower()
        for asset in self.assets:
            pos = lowered.find(asset.asset_code.lower())
            if pos >= 0:
                found.append((pos, asset))
        for match in _KEYWORD_RE.finditer(text):
            asset = self._by_number(int(match.group(1)))
            if asset is not None:
                found.append((match.start(), asset))
        if self._prefixes:
            prefix_re = re.compile(
                r"\b(?:"
                + "|".join(map(re.escape, sorted(self._prefixes)))
                + r")[-_ ]?0*(\d{1,4})\b",
                re.IGNORECASE,
            )
            for match in prefix_re.finditer(text):
                asset = self._by_number(int(match.group(1)))
                if asset is not None:
                    found.append((match.start(), asset))

        result: list[AssetSnapshot] = []
        for _, asset in sorted(found, key=lambda item: item[0]):
            if asset not in result:
                result.append(asset)
        return result

    def find_asset(self, ref: str | int) -> AssetSnapshot | None:
        """Resolve one asset from a code, a unit id or a phrase such as ``engine 42``."""
        if isinstance(ref, int):
            return self._by_number(ref)
        ref = ref.strip()
        if ref.isdigit():
            return self._by_number(int(ref))
        for asset in self.assets:
            if asset.asset_code.lower() == ref.lower():
                return asset
        matches = self.find_assets(ref)
        return matches[0] if matches else None

    def work_orders_for(self, asset_code: str, open_only: bool = False) -> list[WorkOrderSnapshot]:
        orders = [wo for wo in self.work_orders if wo.asset_code.lower() == asset_code.lower()]
        return [wo for wo in orders if wo.is_open] if open_only else orders

    def open_work_orders(self) -> list[WorkOrderSnapshot]:
        """Open work orders, most urgent first."""
        orders = [wo for wo in self.work_orders if wo.is_open]
        return sorted(
            orders, key=lambda wo: (_rank(wo.priority, PRIORITY_LEVELS), wo.due_text(), wo.number)
        )

    def to_prompt_text(self, max_assets: int = 10, max_work_orders: int = 10) -> str:
        """Render a compact plain-text table for an LLM prompt."""
        counts = ", ".join(f"{level} {count}" for level, count in self.risk_counts().items())
        lines = [f"Fleet: {len(self.assets)} engines ({counts})"]
        shown = self.most_at_risk(max_assets)
        if shown:
            lines.append(f"Most at risk (top {len(shown)}):")
            lines.append(
                "asset | unit | RUL cycles (lower-upper) | risk | failure mode | top factors"
            )
            for a in shown:
                lines.append(
                    f"{a.asset_code} | {a.unit_id} | {a.rul_text().replace(' cycles', '')} | "
                    f"{a.risk.upper()} | {a.failure_mode or '-'} | {a.factors_text() or '-'}"
                )
        orders = self.open_work_orders()[:max_work_orders]
        if orders:
            lines.append(f"Open work orders ({len(orders)} shown):")
            lines.append("number | asset | status | priority | due | technician")
            for wo in orders:
                lines.append(
                    f"{wo.number} | {wo.asset_code} | {wo.status} | {wo.priority} | "
                    f"{wo.due_text()} | {wo.technician or '-'}"
                )
        return "\n".join(lines)
