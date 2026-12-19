"""Tests for multi-format source extraction, SQLite/FTS5 store, and whole/focus grounding."""

from __future__ import annotations

from pathlib import Path

import pytest

from learnllm.grounding.engine import GroundingEngine
from learnllm.ingest.extractors import extract_sources
from learnllm.ingest.store import NotebookStore

SAMPLE_MD_1 = """# Ledger Architecture

## Holds and Available Balance
When a customer initiates a payout, Core places a hold on the account balance.
Available balance equals ledger balance minus active holds.
A hold reserves NGN 250,000.00 before the rail call leaves the system.

## Settlement Legs
Once the settlement rail confirms completion, the hold is released and a debit posting commits permanently.
If the bank rejects the payout, the hold expires and funds immediately return to available balance.
"""

SAMPLE_MD_2 = """# Notification Pipeline

## Webhook Retries
Outgoing webhooks retry with exponential backoff up to 24 hours.
Every delivery includes an HMAC-SHA256 signature header.
"""


def test_extract_markdown_and_directory(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "01-ledger.md").write_text(SAMPLE_MD_1, encoding="utf-8")
    (docs / "02-webhooks.md").write_text(SAMPLE_MD_2, encoding="utf-8")
    # Ignored dir should not be read
    git_dir = docs / ".git"
    git_dir.mkdir()
    (git_dir / "config.txt").write_text("ignored secret", encoding="utf-8")

    extracted = extract_sources([str(docs)])
    assert len(extracted) == 2
    assert extracted[0].title == "Ledger Architecture"
    assert any("Holds and Available Balance" in s.title for s in extracted[0].sections)
    assert all("ignored secret" not in e.text for e in extracted)


def test_extract_html(tmp_path: Path) -> None:
    html_file = tmp_path / "page.html"
    html_file.write_text(
        "<html><head><title>Ignored</title><style>body{color:red}</style></head>"
        "<body><nav>Menu</nav><main><h1>Payment Rails</h1><p>NIBSS settles instant transfers.</p></main></body></html>",
        encoding="utf-8",
    )
    extracted = extract_sources([str(html_file)])
    assert len(extracted) == 1
    assert extracted[0].title == "Payment Rails"
    assert "NIBSS settles instant transfers" in extracted[0].text
    assert "Menu" not in extracted[0].text


@pytest.mark.asyncio
async def test_notebook_store_and_focus_vs_whole(tmp_path: Path) -> None:
    f1 = tmp_path / "ledger.md"
    f2 = tmp_path / "webhooks.md"
    f1.write_text(SAMPLE_MD_1, encoding="utf-8")
    f2.write_text(SAMPLE_MD_2, encoding="utf-8")

    store = NotebookStore(tmp_path / "test.db")
    nb = store.create_notebook("BNW Core", "Payments platform")
    added = store.add_sources_to_notebook(nb.id, extract_sources([str(f1), str(f2)]))
    assert len(added) == 2

    # Deduplication check: re-adding identical content reuses source id
    added_again = store.add_sources_to_notebook(nb.id, extract_sources([str(f1)]))
    assert added_again[0].id == added[0].id

    engine = GroundingEngine(store, default_char_budget=50_000)

    whole_pack = await engine.prepare(notebook_id=nb.id, mode="whole")
    assert whole_pack.mode == "whole"
    assert len(whole_pack.evidence) == 2
    assert "NGN 250,000.00" in whole_pack.combined_text
    assert "HMAC-SHA256" in whole_pack.combined_text

    focus_pack = await engine.prepare(notebook_id=nb.id, mode="focus", focus="How do holds and settlement legs work?")
    assert focus_pack.mode == "focus"
    assert len(focus_pack.evidence) >= 1
    assert "holds" in focus_pack.combined_text.lower()
    assert focus_pack.evidence[0].source_title == "Ledger Architecture"
