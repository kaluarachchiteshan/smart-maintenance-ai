from pathlib import Path

from smart_maintenance.copilot.retrieval import (
    DEFAULT_MANUALS_DIR,
    Chunk,
    ManualIndex,
    extract_skus,
    split_markdown,
)

REQUIRED_HEADINGS = {"Symptoms", "Likely causes", "Required parts", "Skills", "Procedure", "Safety"}


def test_manuals_exist_with_required_sections():
    files = sorted(DEFAULT_MANUALS_DIR.glob("*.md"))
    assert 6 <= len(files) <= 8
    for file in files:
        chunks = split_markdown(file.name, file.read_text(encoding="utf-8"))
        headings = {c.heading for c in chunks}
        assert headings >= REQUIRED_HEADINGS, file.name


def test_split_markdown_sections_and_title():
    chunks = split_markdown(
        "x.md", "# Title\n\nIntro text\n\n## Symptoms\n- hot\n\n## Safety\nGloves"
    )
    assert [c.heading for c in chunks] == ["Overview", "Symptoms", "Safety"]
    assert all(c.title == "Title" for c in chunks)
    assert chunks[1].text == "- hot"
    assert chunks[2].citation == "x.md#Safety"


def test_compressor_temperature_query_returns_hpc_first(manual_index):
    results = manual_index.search("compressor temperature high", k=3)
    assert results[0].source == "hpc_inspection.md"
    assert all(isinstance(r, Chunk) for r in results)
    assert results == sorted(results, key=lambda r: -r.score)


def test_topic_queries_find_their_manual(manual_index):
    cases = {
        "fan blade bird strike damage": "fan_blade_inspection.md",
        "bearing vibration chip detector": "bearing_vibration.md",
        "fuel nozzle coking hot streak": "fuel_nozzle_cleaning.md",
        "calibrate Ps30 pressure transducer": "sensor_calibration.md",
        "lock out tag out isolation": "lockout_tagout.md",
        "coolant bleed W31 W32": "turbine_cooling_bleed.md",
    }
    for query, source in cases.items():
        assert manual_index.search(query, k=1)[0].source == source, query


def test_search_k_and_empty_inputs(manual_index):
    assert len(manual_index.search("engine", k=2)) <= 2
    assert manual_index.search("", k=3) == []
    assert manual_index.search("zzzz qqqq", k=3) == []
    assert ManualIndex([]).search("compressor") == []


def test_section_lookup(manual_index):
    section = manual_index.section("hpc_inspection.md", "procedure")
    assert section is not None and "HPC-WASH" in section.text
    assert manual_index.section("missing.md", "Procedure") is None
    assert "hpc_inspection.md" in manual_index.sources


def test_from_directory_custom(tmp_path: Path):
    (tmp_path / "a.md").write_text("# A\n## Symptoms\nsmoke", encoding="utf-8")
    index = ManualIndex.from_directory(tmp_path)
    assert len(index) == 1
    assert index.search("smoke")[0].citation == "a.md#Symptoms"


def test_extract_skus_consistent_catalogue(manual_index):
    assert extract_skus("Use HPC-BLADE and SEAL-LAB, then SEAL-LAB again") == [
        "HPC-BLADE",
        "SEAL-LAB",
    ]
    catalogue = {
        "HPC-WASH",
        "HPC-BLADE",
        "FAN-BLADE",
        "FAN-SHIM",
        "BRG-MAIN",
        "FLT-OIL",
        "SEAL-LAB",
        "FUEL-NOZ",
        "FLT-FUEL",
        "SNS-T24",
        "SNS-T30",
        "SNS-EGT",
        "SNS-PRS",
        "VLV-BLEED",
        "LOTO-KIT",
        "SEAL-BSC",
    }
    for source in manual_index.sources:
        parts = manual_index.section(source, "Required parts")
        assert set(extract_skus(parts.text)) <= catalogue, source


def test_manual_parts_exist_in_cmms_catalogue():
    from smart_maintenance.cmms.seed import _PARTS
    from smart_maintenance.copilot.retrieval import DEFAULT_MANUALS_DIR

    catalogue = {p[0] for p in _PARTS}
    used = set()
    for path in DEFAULT_MANUALS_DIR.glob("*.md"):
        used.update(extract_skus(path.read_text(encoding="utf-8")))
    assert used, "manuals should reference spare parts"
    assert used <= catalogue, f"unknown SKUs: {sorted(used - catalogue)}"
