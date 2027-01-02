"""The maintenance copilot: intent detection, grounding and answer generation."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum

from smart_maintenance.copilot.context import AssetSnapshot, FleetContext
from smart_maintenance.copilot.providers import Grounding, LLMProvider, Message, OfflineProvider
from smart_maintenance.copilot.retrieval import Chunk, ManualIndex, extract_skus

_SINHALA_RE = re.compile(r"[\u0D80-\u0DFF]")


class Intent(StrEnum):
    ASSET_STATUS = "asset_status"
    FLEET_RISK = "fleet_risk"
    PROCEDURE = "procedure"
    WORK_ORDERS = "work_orders"
    GENERAL = "general"


_WORK_ORDER_WORDS = (
    "work order",
    "work-order",
    "workorder",
    "wo-",
    "ticket",
    "assigned",
    "backlog",
    "වැඩ ඇණවුම",
)
_FLEET_WORDS = (
    "fleet",
    "most at risk",
    "riskiest",
    "highest risk",
    "which engine",
    "which engines",
    "worst",
    "critical engines",
    "top ",
    "prioriti",
    "rank",
    "overview",
    "අවදානම",
    "වැඩිම",
)
_HOWTO_WORDS = (
    "how ",
    "how-to",
    "how do",
    "procedure",
    "steps",
    "replace",
    "inspect",
    "clean",
    "calibrat",
    "wash",
    "fix",
    "repair",
    "troubleshoot",
    "parts",
    "safety",
    "what should",
    "කොහොමද",
    "කරන්නේ",
    "පියවර",
    "ක්‍රියා පටිපාටිය",
)
_STATUS_WORDS = ("status", "rul", "health", "condition", "remaining", "තත්ත්වය")


def detect_language(text: str) -> str:
    """``si`` for text containing Sinhala script, otherwise ``en``."""
    return "si" if _SINHALA_RE.search(text) else "en"


def detect_intent(question: str, has_assets: bool) -> Intent:
    q = f" {question.lower()} "
    if any(word in q for word in _WORK_ORDER_WORDS):
        return Intent.WORK_ORDERS
    if has_assets:
        return Intent.PROCEDURE if any(w in q for w in _HOWTO_WORDS) else Intent.ASSET_STATUS
    if any(word in q for word in _FLEET_WORDS):
        return Intent.FLEET_RISK
    if any(word in q for word in _HOWTO_WORDS):
        return Intent.PROCEDURE
    if any(word in q for word in _STATUS_WORDS):
        return Intent.ASSET_STATUS
    return Intent.GENERAL


@dataclass
class Answer:
    text: str
    sources: list[str] = field(default_factory=list)
    assets: list[str] = field(default_factory=list)
    intent: str = Intent.GENERAL.value


SYSTEM_TEMPLATE = """\
You are a reliability engineer assistant for a turbofan engine overhaul shop. You help \
technicians and engineers decide what to do next, using the fleet data and maintenance \
manual excerpts below.

Rules:
- Ground every statement in the CONTEXT. Do not invent numbers (RUL, dates, counts, \
limits) that are not in the context; if something is missing, say so.
- Cite manual excerpts you rely on as [source#heading], exactly as written in the context.
- Lead with the answer, then the evidence; keep it short and practical.
- Always point out safety prerequisites (lock-out/tag-out) before hands-on steps.
- Reply in the user's language ({language}). Keep sensor names, asset codes and part \
SKUs unchanged.

Question intent: {intent}

CONTEXT - FLEET
{fleet}
{focus}
CONTEXT - MANUAL EXCERPTS
{manuals}
"""


class MaintenanceCopilot:
    """Answers maintenance questions grounded in fleet data and manuals."""

    def __init__(
        self,
        provider: LLMProvider | None = None,
        manual_index: ManualIndex | None = None,
        fleet_context: FleetContext | None = None,
        k: int = 3,
    ):
        self.provider = provider if provider is not None else OfflineProvider()
        self.manual_index = manual_index if manual_index is not None else ManualIndex([])
        self.fleet = fleet_context if fleet_context is not None else FleetContext()
        self.k = k

    # -- grounding --------------------------------------------------------------------
    @staticmethod
    def _asset_query(asset: AssetSnapshot) -> str:
        names = " ".join(name for name, _ in asset.top_factors[:3])
        return f"{asset.failure_mode or ''} {names}".strip()

    def asset_procedures(self, asset: AssetSnapshot) -> list[Chunk]:
        """Procedure and parts sections of the manual best matching an asset's condition."""
        query = self._asset_query(asset)
        hits = self.manual_index.search(query, k=1) if query else []
        if not hits:
            return []
        source = hits[0].source
        sections = [
            self.manual_index.section(source, "Procedure"),
            self.manual_index.section(source, "Required parts"),
        ]
        return [s for s in sections if s is not None]

    def build_grounding(self, question: str) -> Grounding:
        assets = self.fleet.find_assets(question)
        intent = detect_intent(question, has_assets=bool(assets))

        query = " ".join([question, *(self._asset_query(a) for a in assets)])
        chunks = self.manual_index.search(query, k=self.k)
        procedures = {a.asset_code: self.asset_procedures(a) for a in assets}

        if assets:
            orders = [wo for a in assets for wo in self.fleet.work_orders_for(a.asset_code)]
        else:
            orders = self.fleet.open_work_orders()

        return Grounding(
            question=question,
            intent=intent.value,
            language=detect_language(question),
            assets=assets,
            chunks=chunks,
            work_orders=orders,
            fleet_top=self.fleet.most_at_risk(5),
            fleet_counts=self.fleet.risk_counts(),
            procedures=procedures,
        )

    def build_system_prompt(self, grounding: Grounding) -> str:
        focus_lines = []
        for asset in grounding.assets:
            focus_lines.append(
                f"{asset.asset_code} (unit {asset.unit_id}): RUL {asset.rul_text()}, "
                f"risk {asset.risk.upper()}, failure mode {asset.failure_mode or 'unknown'}; "
                f"top factors: {asset.factors_text(5) or 'n/a'}"
            )
            for wo in self.fleet.work_orders_for(asset.asset_code):
                focus_lines.append(f"  work order {wo.summary()}")
        focus = ("CONTEXT - FOCUS ASSETS\n" + "\n".join(focus_lines) + "\n") if focus_lines else ""

        excerpts: list[Chunk] = []
        for chunk in [*grounding.chunks, *(c for cs in grounding.procedures.values() for c in cs)]:
            if all(chunk.citation != seen.citation for seen in excerpts):
                excerpts.append(chunk)
        manuals = "\n\n".join(f"[{c.citation}]\n{c.text}" for c in excerpts) or "(none found)"

        return SYSTEM_TEMPLATE.format(
            language="Sinhala" if grounding.language == "si" else "English",
            intent=grounding.intent,
            fleet=self.fleet.to_prompt_text(),
            focus=focus,
            manuals=manuals,
        )

    @staticmethod
    def _sources(grounding: Grounding) -> list[str]:
        sources: list[str] = []
        for chunk in [*(c for cs in grounding.procedures.values() for c in cs), *grounding.chunks]:
            if chunk.citation not in sources:
                sources.append(chunk.citation)
        return sources

    # -- public API -------------------------------------------------------------------
    def ask(self, question: str, history: list[Message] | None = None) -> Answer:
        grounding = self.build_grounding(question)
        system = self.build_system_prompt(grounding)
        messages = [*(history or []), {"role": "user", "content": question}]

        complete_grounded = getattr(self.provider, "complete_grounded", None)
        if callable(complete_grounded):
            text = complete_grounded(system, messages, grounding)
        else:
            text = self.provider.complete(system, messages)

        return Answer(
            text=text,
            sources=self._sources(grounding),
            assets=[a.asset_code for a in grounding.assets],
            intent=grounding.intent,
        )

    def draft_work_order_description(self, asset: AssetSnapshot) -> str:
        """A ready-to-file work order description for ``asset``."""
        lines = [
            f"Predictive maintenance - {asset.asset_code} (unit {asset.unit_id})",
            f"Condition: predicted RUL {asset.rul_text()}, risk {asset.risk.upper()}.",
        ]
        if asset.failure_mode:
            lines.append(f"Suspected failure mode: {asset.failure_mode}.")
        if asset.top_factors:
            lines.append(f"Model drivers: {asset.factors_text(5)}.")
        sections = self.asset_procedures(asset)
        for chunk in sections:
            if chunk.heading.lower() == "procedure":
                lines.append(f"Procedure: follow {chunk.source} [{chunk.citation}].")
                lines.extend(
                    f"  {line.strip()}" for line in chunk.text.splitlines() if line.strip()
                )
            elif chunk.heading.lower() == "required parts":
                skus = extract_skus(chunk.text)
                if skus:
                    lines.append(f"Parts to reserve: {', '.join(skus)}.")
        if sections:
            safety = self.manual_index.section(sections[0].source, "Safety")
            if safety is not None:
                lines.append(f"Safety: see [{safety.citation}]; lock-out/tag-out required.")
        else:
            lines.append("Procedure: engineering review required (no matching manual found).")
        return "\n".join(lines)
