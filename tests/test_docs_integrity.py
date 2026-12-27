"""Repository-wide documentation link, diagram schema, and packaged report integrity checks."""

from __future__ import annotations

import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parents[1]
_FENCED_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def _iter_markdown_files() -> list[Path]:
    files = list(REPO_ROOT.glob("*.md"))
    files.extend((REPO_ROOT / "docs").rglob("*.md"))
    files.extend((REPO_ROOT / "colab").rglob("*.md"))
    return sorted(set(files))


def test_all_markdown_relative_links_resolve() -> None:
    missing: list[str] = []
    for md_file in _iter_markdown_files():
        raw = md_file.read_text(encoding="utf-8")
        stripped = _INLINE_CODE_RE.sub("", _FENCED_BLOCK_RE.sub("", raw))
        for match in _MD_LINK_RE.finditer(stripped):
            target = match.group(1).strip()
            if target.startswith("<") and target.endswith(">"):
                target = target[1:-1].strip()
            if not target or target.startswith(("#", "http://", "https://", "mailto:")):
                continue
            path_part = target.split("#", 1)[0].split("?", 1)[0].strip()
            if not path_part:
                continue
            resolved = (md_file.parent / path_part).resolve()
            if not resolved.exists():
                rel_src = md_file.relative_to(REPO_ROOT)
                missing.append(f"{rel_src} -> {target}")
    assert not missing, f"Broken relative Markdown links:\n" + "\n".join(missing)


def test_all_svg_drawio_and_excalidraw_diagrams_are_valid() -> None:
    svg_files = sorted((REPO_ROOT / "docs").rglob("*.svg"))
    drawio_files = sorted((REPO_ROOT / "docs").rglob("*.drawio"))
    excalidraw_files = sorted((REPO_ROOT / "docs").rglob("*.excalidraw"))

    assert len(svg_files) >= 3
    assert len(drawio_files) >= 2
    assert len(excalidraw_files) >= 2

    for xml_path in [*svg_files, *drawio_files]:
        tree = ET.parse(xml_path)
        assert tree.getroot() is not None, f"Invalid XML root in {xml_path}"

    for exc_path in excalidraw_files:
        payload = json.loads(exc_path.read_text(encoding="utf-8"))
        assert payload.get("type") == "excalidraw", f"Invalid Excalidraw type in {exc_path}"
        assert len(payload.get("elements", [])) > 0, f"Empty Excalidraw elements in {exc_path}"


def test_packaged_reports_hold_consistent_flagship_invariants() -> None:
    reports_dir = REPO_ROOT / "src/grounding_desk/reports"

    bench = json.loads((reports_dir / "benchmark.json").read_text(encoding="utf-8"))
    assert bench["grounded"]["num_scenarios"] == 105
    assert bench["grounded"]["ungrounded_entity_hallucination_count"] == 0
    assert bench["grounded"]["cross_order_leak_rate"] == 0.0
    assert bench["grounded"]["duplicate_write_rate"] == 0.0

    proto = json.loads((reports_dir / "protocol_comparison.json").read_text(encoding="utf-8"))
    assert proto["num_scenarios"] == 105
    assert proto["grounded"]["no_followup"]["full_assertion_pass_count"] == 67
    assert proto["grounded"]["with_followup"]["full_assertion_pass_count"] >= 102
    assert proto["grounded"]["with_followup"]["terminal_db_match_count"] >= 103
    assert proto["grounded"]["with_followup"]["per_op_unauthorized_write_count"] == 0

    chain = json.loads((reports_dir / "chain_attribution.json").read_text(encoding="utf-8"))
    assert chain["original_105_count"] == 105
    assert chain["transaction_journeys_count"] == 16
    assert chain["transaction_journeys_sources"] == {"examples/transactions.py": 16}
    gd105 = chain["grounding_desk_105"]["outcome_bucket_counts"]
    assert gd105["COMPLETED_AND_VERIFIED"] == 67
    assert gd105["WRONG_OR_UNAUTHORIZED_WRITE"] == 0
    assert gd105["DUPLICATE_WRITE"] == 0
    gdtx = chain["grounding_desk_journeys"]["outcome_bucket_counts"]
    assert gdtx["COMPLETED_AND_VERIFIED"] == 16

    crash = json.loads((reports_dir / "crash_recovery.json").read_text(encoding="utf-8"))
    assert crash["total_trials"] == 100
    assert crash["recovered_trials"] == 100
    assert crash["duplicate_effects"] == 0
    assert crash["orphan_receipts"] == 0
    assert crash["cut_4_client_retry_count"] == 25

    training = json.loads((reports_dir / "training.json").read_text(encoding="utf-8"))
    assert "model" in training or "summary" in training or "examples_scored" in training
