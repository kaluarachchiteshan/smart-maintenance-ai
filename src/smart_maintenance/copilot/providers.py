"""Language model back-ends for the copilot.

* :class:`AnthropicProvider` - Claude through the official ``anthropic`` SDK.
* :class:`OllamaProvider` - a local model served by Ollama.
* :class:`OfflineProvider` - deterministic, rule-based answers; no model required.

:func:`get_provider` picks one from the environment.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from smart_maintenance.copilot.context import AssetSnapshot, WorkOrderSnapshot
from smart_maintenance.copilot.retrieval import Chunk, extract_skus

DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-5-6"
DEFAULT_OLLAMA_MODEL = "llama3.1"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_MAX_TOKENS = 1024

Message = dict[str, str]


@runtime_checkable
class LLMProvider(Protocol):
    """Anything that turns a system prompt plus chat messages into a reply."""

    name: str

    def complete(self, system: str, messages: list[Message]) -> str: ...


@dataclass
class Grounding:
    """Structured context behind one question (used by providers that need no LLM)."""

    question: str
    intent: str
    language: str = "en"
    assets: list[AssetSnapshot] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
    work_orders: list[WorkOrderSnapshot] = field(default_factory=list)
    fleet_top: list[AssetSnapshot] = field(default_factory=list)
    fleet_counts: dict[str, int] = field(default_factory=dict)
    procedures: dict[str, list[Chunk]] = field(default_factory=dict)


def _chat_messages(messages: list[Message]) -> list[Message]:
    return [
        {"role": m["role"], "content": m["content"]}
        for m in messages
        if m.get("role") in {"user", "assistant"} and m.get("content")
    ]


class AnthropicProvider:
    """Anthropic Messages API provider (``client.messages.create``)."""

    name = "anthropic"

    def __init__(
        self,
        client: Any | None = None,
        model: str | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        api_key: str | None = None,
    ):
        if client is None:
            import anthropic

            client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self.client = client
        self.model = model or os.environ.get("SM_LLM_MODEL", DEFAULT_ANTHROPIC_MODEL)
        self.max_tokens = max_tokens

    def complete(self, system: str, messages: list[Message]) -> str:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=_chat_messages(messages),
        )
        if getattr(response, "stop_reason", None) == "refusal":
            return "The model declined to answer this request."
        parts = [block.text for block in response.content if getattr(block, "type", None) == "text"]
        return "".join(parts).strip()


class OllamaProvider:
    """A local model through the Ollama ``/api/chat`` endpoint."""

    name = "ollama"

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        timeout: float = 120.0,
        session: Any | None = None,
    ):
        if session is None:
            import requests

            session = requests.Session()
        self.session = session
        self.model = model or os.environ.get("SM_OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
        self.base_url = (base_url or os.environ.get("SM_OLLAMA_URL", DEFAULT_OLLAMA_URL)).rstrip(
            "/"
        )
        self.timeout = timeout

    def complete(self, system: str, messages: list[Message]) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, *_chat_messages(messages)],
            "stream": False,
        }
        response = self.session.post(
            f"{self.base_url}/api/chat", json=payload, timeout=self.timeout
        )
        response.raise_for_status()
        return response.json()["message"]["content"].strip()


# --- offline, rule-based responder ------------------------------------------------------

_LABELS = {
    "en": {
        "rul": "predicted RUL",
        "mode": "Likely failure mode",
        "drivers": "Main drivers",
        "procedure": "Recommended procedure",
        "parts": "Parts",
        "orders": "Open work orders",
        "no_orders": "No open work orders",
        "fleet": "Fleet risk overview",
        "no_asset": "I could not find that engine in the current fleet data.",
        "no_manual": "No matching procedure was found in the manuals.",
        "offline": "Offline mode: answers come from fleet data and manuals only.",
        "safety": "Safety",
    },
    "si": {
        "rul": "පුරෝකථනය කළ RUL",
        "mode": "බොහෝ විට ඇති දෝෂය",
        "drivers": "ප්‍රධාන හේතු",
        "procedure": "නිර්දේශිත ක්‍රියා පටිපාටිය",
        "parts": "අමතර කොටස්",
        "orders": "විවෘත වැඩ ඇණවුම්",
        "no_orders": "විවෘත වැඩ ඇණවුම් නැත",
        "fleet": "සමස්ත එන්ජින් අවදානම",
        "no_asset": "වත්මන් දත්තවල එම එන්ජිම හමු නොවීය.",
        "no_manual": "අත්පොත්වල ගැළපෙන ක්‍රියා පටිපාටියක් හමු නොවීය.",
        "offline": "Offline ක්‍රමය: පිළිතුරු දත්ත සහ අත්පොත් මත පමණි.",
        "safety": "ආරක්ෂාව",
    },
}

_STEP_RE = re.compile(r"^\s*\d+\.\s+(.*)$")


def _steps(chunk: Chunk, limit: int = 4) -> list[str]:
    steps = [m.group(1) for line in chunk.text.splitlines() if (m := _STEP_RE.match(line))]
    return steps[:limit] if steps else [chunk.text.splitlines()[0]]


def _cite(chunk: Chunk) -> str:
    return f"[{chunk.citation}]"


class OfflineProvider:
    """Deterministic responder that works without any language model.

    The copilot passes it a :class:`Grounding` through :meth:`complete_grounded`; plain
    :meth:`complete` calls (without structured context) get a short fallback reply.
    """

    name = "offline"

    def complete(self, system: str, messages: list[Message]) -> str:
        question = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        lang = "si" if re.search(r"[\u0D80-\u0DFF]", question) else "en"
        return _LABELS[lang]["offline"]

    def complete_grounded(self, system: str, messages: list[Message], grounding: Grounding) -> str:
        labels = _LABELS.get(grounding.language, _LABELS["en"])
        if grounding.intent == "work_orders":
            body = self._work_orders(grounding, labels)
        elif grounding.intent == "fleet_risk":
            body = self._fleet(grounding, labels)
        elif grounding.assets:
            body = "\n\n".join(self._asset(a, grounding, labels) for a in grounding.assets)
            if grounding.intent == "procedure" and grounding.chunks:
                body += "\n\n" + self._procedure(grounding, labels)
        elif grounding.intent == "procedure":
            body = self._procedure(grounding, labels)
        elif grounding.intent == "asset_status":
            body = labels["no_asset"] + "\n\n" + self._fleet(grounding, labels)
        else:
            parts = [self._fleet(grounding, labels)]
            if grounding.chunks:
                parts.append(self._procedure(grounding, labels))
            body = "\n\n".join(parts)
        return f"{body}\n\n({labels['offline']})"

    @staticmethod
    def _asset(asset: AssetSnapshot, g: Grounding, labels: dict[str, str]) -> str:
        lines = [f"{asset.asset_code}: {labels['rul']} {asset.rul_text()}, {asset.risk.upper()}."]
        if asset.failure_mode:
            lines.append(f"{labels['mode']}: {asset.failure_mode}.")
        if asset.top_factors:
            lines.append(f"{labels['drivers']}: {asset.factors_text()}.")
        orders = [wo for wo in g.work_orders if wo.asset_code == asset.asset_code and wo.is_open]
        if orders:
            lines.append(f"{labels['orders']}: " + "; ".join(wo.summary() for wo in orders) + ".")
        for chunk in g.procedures.get(asset.asset_code, []):
            if chunk.heading.lower().startswith("procedure"):
                lines.append(
                    f"{labels['procedure']}: "
                    + " ".join(f"{i}) {s}" for i, s in enumerate(_steps(chunk), start=1))
                    + f" {_cite(chunk)}"
                )
            elif chunk.heading.lower().startswith("required parts"):
                skus = extract_skus(chunk.text)
                if skus:
                    lines.append(f"{labels['parts']}: {', '.join(skus)} {_cite(chunk)}")
        return "\n".join(lines)

    @staticmethod
    def _procedure(g: Grounding, labels: dict[str, str]) -> str:
        if not g.chunks:
            return labels["no_manual"]
        top = g.chunks[0]
        lines = [f"{top.title} - {top.heading} {_cite(top)}:"]
        lines.extend(f"- {s}" for s in _steps(top, limit=8))
        related = [c for c in g.chunks[1:3]]
        if related:
            lines.append("See also: " + ", ".join(_cite(c) for c in related))
        return "\n".join(lines)

    @staticmethod
    def _fleet(g: Grounding, labels: dict[str, str]) -> str:
        counts = ", ".join(f"{k} {v}" for k, v in g.fleet_counts.items())
        lines = [f"{labels['fleet']} ({counts}):"]
        for a in g.fleet_top:
            mode = f", {a.failure_mode}" if a.failure_mode else ""
            lines.append(f"- {a.asset_code}: RUL {a.rul_text()}, {a.risk.upper()}{mode}")
        return "\n".join(lines)

    @staticmethod
    def _work_orders(g: Grounding, labels: dict[str, str]) -> str:
        orders = [wo for wo in g.work_orders if wo.is_open]
        if not orders:
            return labels["no_orders"] + "."
        return f"{labels['orders']}:\n" + "\n".join(f"- {wo.summary()}" for wo in orders)


def get_provider() -> LLMProvider:
    """Anthropic if ``ANTHROPIC_API_KEY`` is set, Ollama if ``SM_LLM_PROVIDER=ollama``,
    otherwise the offline responder. ``SM_LLM_PROVIDER=offline`` forces offline mode."""
    choice = os.environ.get("SM_LLM_PROVIDER", "").strip().lower()
    if choice == "offline":
        return OfflineProvider()
    if os.environ.get("ANTHROPIC_API_KEY"):
        return AnthropicProvider()
    if choice == "ollama":
        return OllamaProvider()
    return OfflineProvider()
