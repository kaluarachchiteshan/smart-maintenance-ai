import pytest

from smart_maintenance.copilot.assistant import (
    Answer,
    Intent,
    MaintenanceCopilot,
    detect_intent,
    detect_language,
)
from smart_maintenance.copilot.providers import OfflineProvider


class FakeProvider:
    name = "fake"

    def __init__(self, reply="fake answer"):
        self.reply = reply
        self.calls: list[tuple[str, list[dict]]] = []

    def complete(self, system, messages):
        self.calls.append((system, messages))
        return self.reply


@pytest.fixture
def fake():
    return FakeProvider()


@pytest.fixture
def copilot(fake, manual_index, fleet):
    return MaintenanceCopilot(fake, manual_index, fleet)


@pytest.fixture
def offline(manual_index, fleet):
    return MaintenanceCopilot(OfflineProvider(), manual_index, fleet)


@pytest.mark.parametrize(
    ("question", "has_assets", "intent"),
    [
        ("What is the status of ENG-042?", True, Intent.ASSET_STATUS),
        ("How do I inspect engine 42?", True, Intent.PROCEDURE),
        ("Which engines are most at risk?", False, Intent.FLEET_RISK),
        ("How do I clean a fuel nozzle?", False, Intent.PROCEDURE),
        ("Show open work orders", False, Intent.WORK_ORDERS),
        ("Hello there", False, Intent.GENERAL),
    ],
)
def test_detect_intent(question, has_assets, intent):
    assert detect_intent(question, has_assets) is intent


def test_detect_language():
    assert detect_language("එන්ජිම 42 තත්ත්වය කුමක්ද?") == "si"
    assert detect_language("status of engine 42") == "en"


def test_prompt_contains_context_and_sources(copilot, fake):
    answer = copilot.ask("Why is engine 42 at risk?")
    assert isinstance(answer, Answer)
    assert answer.text == "fake answer"
    assert answer.assets == ["ENG-042"]
    assert answer.intent == Intent.ASSET_STATUS
    system, messages = fake.calls[0]
    assert "reliability engineer" in system
    assert "[source#heading]" in system
    assert "Do not invent numbers" in system
    assert "ENG-042 | 42 | 18 (12-25) | CRITICAL" in system
    assert "HPC outlet temperature (T30)" in system
    assert "WO-1001" in system
    assert "[hpc_inspection.md#Procedure]" in system
    assert "hpc_inspection.md#Procedure" in answer.sources
    assert all(f"[{s}]" in system for s in answer.sources)
    assert messages[-1] == {"role": "user", "content": "Why is engine 42 at risk?"}


def test_history_is_forwarded(copilot, fake):
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    copilot.ask("status of unit 7", history=history)
    _, messages = fake.calls[0]
    assert messages[:2] == history
    assert len(messages) == 3


def test_prompt_requests_sinhala(copilot, fake):
    copilot.ask("එන්ජිම 42 තත්ත්වය කුමක්ද?")
    system, _ = fake.calls[0]
    assert "Sinhala" in system


def test_offline_asset_answer_mentions_rul_and_sources(offline):
    answer = offline.ask("What is the status of ENG-042?")
    assert "ENG-042: predicted RUL 18 cycles (12-25), CRITICAL." in answer.text
    assert "HPC outlet temperature (T30)" in answer.text
    assert "[hpc_inspection.md#Procedure]" in answer.text
    assert "HPC-WASH" in answer.text
    assert "WO-1001" in answer.text
    assert "hpc_inspection.md#Procedure" in answer.sources


def test_offline_fleet_overview(offline):
    answer = offline.ask("Which engines are most at risk?")
    lines = answer.text.splitlines()
    assert "CRITICAL 1" in lines[0]
    assert lines[1].startswith("- ENG-042: RUL 18 cycles")
    assert lines[2].startswith("- ENG-013")


def test_offline_procedure_answer_cites_manual(offline):
    answer = offline.ask("How do I clean a fuel nozzle?")
    assert answer.intent == Intent.PROCEDURE
    assert "[fuel_nozzle_cleaning.md#" in answer.text
    assert answer.sources[0].startswith("fuel_nozzle_cleaning.md#")


def test_offline_work_orders(offline):
    answer = offline.ask("List the open work orders")
    assert "WO-1002" in answer.text and "WO-1001" in answer.text
    assert "WO-0990" not in answer.text


def test_offline_unknown_engine(offline):
    answer = offline.ask("What is the RUL of engine 999?")
    assert "could not find" in answer.text
    assert answer.assets == []


def test_offline_sinhala_labels(offline):
    answer = offline.ask("එන්ජිම 42 තත්ත්වය කුමක්ද?")
    assert "පුරෝකථනය කළ RUL 18 cycles (12-25)" in answer.text
    assert answer.assets == ["ENG-042"]


def test_offline_is_deterministic(offline):
    assert offline.ask("status of engine 42").text == offline.ask("status of engine 42").text


def test_draft_work_order_description(offline, fleet):
    text = offline.draft_work_order_description(fleet.find_asset("ENG-042"))
    assert text.startswith("Predictive maintenance - ENG-042 (unit 42)")
    assert "predicted RUL 18 cycles (12-25), risk CRITICAL" in text
    assert "[hpc_inspection.md#Procedure]" in text
    assert "Parts to reserve: HPC-WASH, HPC-BLADE, SEAL-LAB, SEAL-BSC" in text
    assert "lock-out/tag-out" in text


def test_draft_without_failure_mode(offline, fleet):
    text = offline.draft_work_order_description(fleet.find_asset("ENG-100"))
    assert "engineering review required" in text


def test_copilot_defaults_work_without_arguments():
    answer = MaintenanceCopilot().ask("hello")
    assert "Offline" in answer.text
