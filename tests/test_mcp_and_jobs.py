"""Tests for async JobManager and FastMCP server tool surface."""

from __future__ import annotations

from pathlib import Path

import pytest

from learnllm.jobs import JobManager
from learnllm.mcp_server import create_notebook, list_notebooks, mcp, prepare_grounding


@pytest.mark.asyncio
async def test_job_manager_lifecycle(tmp_path: Path) -> None:
    jm = JobManager(tmp_path / "jobs")

    async def ok_worker(report):
        report("working")
        return {"output": "/tmp/out.mp4"}

    job = await jm.submit("video", "Demo Video", ok_worker, wait=True)
    assert job.status == "completed"
    assert job.result == {"output": "/tmp/out.mp4"}
    assert jm.get(job.id) is not None

    async def fail_worker(report):
        report("boom")
        raise RuntimeError("broken pipe")

    bad = await jm.submit("audio", "Bad Audio", fail_worker, wait=True)
    assert bad.status == "failed"
    assert "broken pipe" in (bad.error or "")


@pytest.mark.asyncio
async def test_mcp_tools_registered_and_grounding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LEARNLLM_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("LEARNLLM_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("LEARNLLM_OUTPUT_DIR", str(tmp_path / "outputs"))

    tools = await mcp.list_tools()
    tool_names = {t.name for t in tools}
    for expected in {
        "doctor",
        "create_notebook",
        "add_sources",
        "list_notebooks",
        "prepare_grounding",
        "generate_audio_overview",
        "generate_video_overview",
        "render_audio_from_script",
        "render_video_from_storyboard",
        "get_job_status",
    }:
        assert expected in tool_names

    sample = tmp_path / "sample.md"
    sample.write_text("# Caching\n\nRedis caches hot session tokens for 15 minutes.\n", encoding="utf-8")

    created = create_notebook(title="Caching Notes", sources=[str(sample)])
    nb_id = created["notebook"]["id"]
    assert created["notebook"]["source_count"] == 1

    listed = list_notebooks()
    assert any(n["id"] == nb_id for n in listed["notebooks"])

    pack = await prepare_grounding(notebook_id=nb_id, mode="focus", focus="session tokens")
    assert "Redis caches hot session tokens" in pack["combined_text"]
