"""File-based model registry with champion/challenger promotion.

Each registered model version stores its artefact path, metrics and lineage
(training run id, data subset). A new version becomes the production
*champion* only if it beats the current champion on the primary metric, which
prevents a worse model from silently replacing a good one.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from smart_maintenance.config import get_settings


@dataclass
class ModelVersion:
    name: str
    version: int
    path: str
    metrics: dict[str, float]
    stage: str = "staging"  # staging | production | archived
    run_id: str | None = None
    tags: dict[str, str] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


class ModelRegistry:
    def __init__(self, root: Path | None = None):
        self.root = Path(root or get_settings().models_dir)
        self.index = self.root / "registry.json"

    def _load(self) -> list[ModelVersion]:
        if not self.index.exists():
            return []
        return [ModelVersion(**v) for v in json.loads(self.index.read_text("utf-8"))]

    def _save(self, versions: list[ModelVersion]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        payload = json.dumps([asdict(v) for v in versions], indent=2)
        self.index.write_text(payload, encoding="utf-8")

    def versions(self, name: str | None = None) -> list[ModelVersion]:
        return [v for v in self._load() if name is None or v.name == name]

    def register(
        self, name: str, path: Path, metrics: dict[str, float], run_id=None, tags=None
    ) -> ModelVersion:
        versions = self._load()
        number = 1 + max((v.version for v in versions if v.name == name), default=0)
        mv = ModelVersion(name, number, str(path), dict(metrics), run_id=run_id, tags=tags or {})
        versions.append(mv)
        self._save(versions)
        return mv

    def champion(self, name: str) -> ModelVersion | None:
        prod = [v for v in self.versions(name) if v.stage == "production"]
        return prod[-1] if prod else None

    def promote_if_better(
        self,
        name: str,
        version: int,
        metric: str = "rmse",
        lower_is_better: bool = True,
    ) -> bool:
        """Promote ``version`` to production if it beats the current champion."""
        versions = self._load()
        candidate = next(v for v in versions if v.name == name and v.version == version)
        current = next(
            (v for v in reversed(versions) if v.name == name and v.stage == "production"),
            None,
        )
        if current is not None:
            a, b = candidate.metrics[metric], current.metrics[metric]
            if (a >= b) if lower_is_better else (a <= b):
                return False
            current.stage = "archived"
        candidate.stage = "production"
        self._save(versions)
        return True
