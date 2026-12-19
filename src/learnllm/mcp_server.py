"""LearnLLM FastMCP server (stdio default, optional streamable-http for remote devices)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer

from learnllm.audio.podcast import PodcastEngine, PodcastScript
from learnllm.config import load_config
from learnllm.connectors.open_notebook import OpenNotebookConnector
from learnllm.diagnostics import run_doctor
from learnllm.grounding.engine import GroundingEngine
from learnllm.ingest.extractors import extract_sources
from learnllm.ingest.store import NotebookStore
from learnllm.jobs import JobManager
from learnllm.llm.client import LLMClient
from learnllm.study.generator import generate_study_pack as _generate_study_pack
from learnllm.tts.engine import TTSEngine
from learnllm.video.composer import VideoEngine
from learnllm.video.storyboard import VideoFormat, VideoStoryboard, VideoTheme, generate_storyboard

mcp = MCPServer(
    "learnllm",
    instructions=(
        "Local-first NotebookLM alternative for generating grounded Audio Overviews (podcasts), "
        "beat-synchronized 1080p Video Overviews, and study packs from local files, folders, PDFs, or URLs. "
        "Supports two modes: (1) One-shot offline generation via local Ollama (`generate_audio_overview`, "
        "`generate_video_overview`), and (2) Agent-authored mode: call `prepare_grounding` to get the cited "
        "Evidence Pack for any source (whole or focused), author a PodcastScript or VideoStoryboard JSON yourself, "
        "and call `render_audio_from_script` or `render_video_from_storyboard` to synthesize voices & 1080p MP4 locally."
    ),
)


def _runtime():
    cfg = load_config()
    store = NotebookStore(cfg.db_path)
    grounding = GroundingEngine(store, default_char_budget=cfg.llm.context_char_budget)
    jobs = JobManager(cfg.jobs_dir)
    return cfg, store, grounding, jobs


@mcp.tool()
async def doctor() -> dict[str, Any]:
    """Check local dependencies (ffmpeg, kokoro-onnx, Playwright Chromium, local LLM/Ollama, Open Notebook bridge)."""
    cfg = load_config()
    return await run_doctor(cfg)


@mcp.tool()
def create_notebook(title: str, description: str = "", sources: list[str] | None = None) -> dict[str, Any]:
    """Create a local notebook and optionally ingest initial sources (files, folders, globs, URLs, YouTube)."""
    _, store, _, _ = _runtime()
    nb = store.create_notebook(title=title, description=description)
    added = []
    if sources:
        extracted = extract_sources(sources)
        added = [r.model_dump() for r in store.add_sources_to_notebook(nb.id, extracted)]
        nb = store.get_notebook(nb.id) or nb
    return {"notebook": nb.model_dump(), "added_sources": added}


@mcp.tool()
def add_sources(notebook_id: str, sources: list[str]) -> dict[str, Any]:
    """Add files, folders, globs, URLs, or YouTube links to an existing local notebook."""
    _, store, _, _ = _runtime()
    extracted = extract_sources(sources)
    added = store.add_sources_to_notebook(notebook_id, extracted)
    nb = store.get_notebook(notebook_id)
    return {
        "notebook": nb.model_dump() if nb else None,
        "added_sources": [r.model_dump() for r in added],
    }


@mcp.tool()
def list_notebooks() -> dict[str, Any]:
    """List all saved local notebooks."""
    _, store, _, _ = _runtime()
    return {"notebooks": [n.model_dump() for n in store.list_notebooks()]}


@mcp.tool()
def inspect_notebook(notebook_id: str) -> dict[str, Any]:
    """Inspect a notebook's metadata and indexed sources."""
    _, store, _, _ = _runtime()
    nb = store.get_notebook(notebook_id)
    if not nb:
        raise ValueError(f"Notebook not found: {notebook_id}")
    srcs = [rec.model_dump() for rec, _ in store.get_notebook_sources(notebook_id)]
    return {"notebook": nb.model_dump(), "sources": srcs}


@mcp.tool()
async def sync_open_notebook(remote_notebook_id: str, local_title: str | None = None) -> dict[str, Any]:
    """Pull sources from a running lfnovo/open-notebook instance into a local LearnLLM notebook."""
    cfg, store, _, _ = _runtime()
    connector = OpenNotebookConnector(cfg.open_notebook)
    extracted = await connector.pull_notebook_sources(remote_notebook_id)
    if not extracted:
        raise ValueError(f"No readable sources returned from Open Notebook '{remote_notebook_id}'.")
    nb = store.create_notebook(
        title=local_title or f"Open Notebook ({remote_notebook_id})",
        description=f"Synced from {cfg.open_notebook.base_url}",
    )
    added = store.add_sources_to_notebook(nb.id, extracted)
    return {"notebook": (store.get_notebook(nb.id) or nb).model_dump(), "added_sources": [s.model_dump() for s in added]}


@mcp.tool()
async def prepare_grounding(
    sources: list[str] | None = None,
    notebook_id: str | None = None,
    raw_text: str | None = None,
    mode: Literal["whole", "focus"] = "whole",
    focus: str | None = None,
    char_budget: int = 60_000,
) -> dict[str, Any]:
    """
    Extract and ground sources into a cited Evidence Pack (whole document or focused retrieval).
    Ideal first step for Agent-authored mode before calling `render_audio_from_script` or `render_video_from_storyboard`.
    """
    _, _, grounding, _ = _runtime()
    pack = await grounding.prepare(
        sources=sources,
        notebook_id=notebook_id,
        raw_text=raw_text,
        mode=mode,
        focus=focus,
        char_budget=char_budget,
        llm=None,
    )
    return pack.model_dump()


@mcp.tool()
async def generate_audio_overview(
    sources: list[str] | None = None,
    notebook_id: str | None = None,
    raw_text: str | None = None,
    mode: Literal["whole", "focus"] = "whole",
    focus: str | None = None,
    format: Literal["deep_dive", "brief", "debate", "lecture"] = "deep_dive",
    length: Literal["short", "medium", "deep"] = "medium",
    audience: str | None = None,
    voices: dict[str, str] | None = None,
    output_dir: str | None = None,
    wait: bool = False,
) -> dict[str, Any]:
    """
    Generate a local Audio Overview (podcast MP3 + SRT + transcript) using the configured local LLM (Ollama) + local TTS.
    Set wait=True to block until complete, or poll `get_job_status(job_id)` when wait=False.
    """
    cfg, _, grounding, jobs = _runtime()
    llm = LLMClient(cfg.llm)
    title = focus or (sources[0] if sources else (notebook_id or "Audio Overview"))

    async def _work(report):
        report("extracting and grounding sources")
        pack = await grounding.prepare(
            sources=sources,
            notebook_id=notebook_id,
            raw_text=raw_text,
            mode=mode,
            focus=focus,
            llm=llm,
        )
        tts = TTSEngine(cfg.tts, cfg.models_dir)
        engine = PodcastEngine(cfg, tts)
        script = await engine.generate_script(
            pack=pack,
            llm=llm,
            format=format,
            length=length,
            audience=audience,
            progress_cb=report,
        )
        res = await asyncio.to_thread(
            engine.render_script,
            script,
            Path(output_dir) if output_dir else None,
            None,
            voices,
            report,
        )
        return res.model_dump()

    job = await jobs.submit("audio", str(title), _work, wait=wait)
    return job.model_dump()


@mcp.tool()
async def generate_video_overview(
    sources: list[str] | None = None,
    notebook_id: str | None = None,
    raw_text: str | None = None,
    mode: Literal["whole", "focus"] = "whole",
    focus: str | None = None,
    format: VideoFormat = "explainer",
    style: VideoTheme = "editorial",
    length: Literal["short", "medium", "deep"] = "medium",
    audience: str | None = None,
    speakers: Literal[1, 2] = 2,
    captions: bool = True,
    voices: dict[str, str] | None = None,
    output_dir: str | None = None,
    wait: bool = False,
) -> dict[str, Any]:
    """
    Generate a local 1080p beat-synchronized Video Overview (MP4 + SRT + interactive deck.html) using local LLM + Playwright + TTS + ffmpeg.
    Set wait=True to block until complete, or poll `get_job_status(job_id)`.
    """
    cfg, _, grounding, jobs = _runtime()
    llm = LLMClient(cfg.llm)
    title = focus or (sources[0] if sources else (notebook_id or "Video Overview"))

    async def _work(report):
        report("extracting and grounding sources")
        pack = await grounding.prepare(
            sources=sources,
            notebook_id=notebook_id,
            raw_text=raw_text,
            mode=mode,
            focus=focus,
            llm=llm,
        )
        storyboard = await generate_storyboard(
            pack=pack,
            llm=llm,
            format=format,
            style=style,
            length=length,
            audience=audience,
            speakers=speakers,
            progress_cb=report,
        )
        tts = TTSEngine(cfg.tts, cfg.models_dir)
        v_engine = VideoEngine(cfg, tts)
        res = await asyncio.to_thread(
            v_engine.render_storyboard,
            storyboard,
            Path(output_dir) if output_dir else None,
            None,
            voices,
            captions,
            report,
        )
        return res.model_dump()

    job = await jobs.submit("video", str(title), _work, wait=wait)
    return job.model_dump()


@mcp.tool()
async def render_audio_from_script(
    script: dict[str, Any],
    voices: dict[str, str] | None = None,
    output_dir: str | None = None,
    slug: str | None = None,
    wait: bool = True,
) -> dict[str, Any]:
    """
    Agent-authored Audio mode: render a PodcastScript JSON directly into mastered local MP3 + SRT + transcript
    using local TTS (no local LLM required).
    """
    cfg, _, _, jobs = _runtime()
    parsed = PodcastScript.model_validate(script)

    async def _work(report):
        tts = TTSEngine(cfg.tts, cfg.models_dir)
        engine = PodcastEngine(cfg, tts)
        res = await asyncio.to_thread(
            engine.render_script,
            parsed,
            Path(output_dir) if output_dir else None,
            slug,
            voices,
            report,
        )
        return res.model_dump()

    job = await jobs.submit("audio", parsed.title, _work, wait=wait)
    return job.model_dump()


@mcp.tool()
async def render_video_from_storyboard(
    storyboard: dict[str, Any],
    voices: dict[str, str] | None = None,
    captions: bool = True,
    output_dir: str | None = None,
    slug: str | None = None,
    wait: bool = True,
) -> dict[str, Any]:
    """
    Agent-authored Video mode: render a VideoStoryboard JSON directly into a beat-synced 1080p MP4 + SRT + interactive deck.html
    using local Playwright + local TTS + ffmpeg (no local LLM required).
    """
    cfg, _, _, jobs = _runtime()
    parsed = VideoStoryboard.model_validate(storyboard)

    async def _work(report):
        tts = TTSEngine(cfg.tts, cfg.models_dir)
        v_engine = VideoEngine(cfg, tts)
        res = await asyncio.to_thread(
            v_engine.render_storyboard,
            parsed,
            Path(output_dir) if output_dir else None,
            slug,
            voices,
            captions,
            report,
        )
        return res.model_dump()

    job = await jobs.submit("video", parsed.title, _work, wait=wait)
    return job.model_dump()


@mcp.tool()
async def generate_study_pack(
    sources: list[str] | None = None,
    notebook_id: str | None = None,
    raw_text: str | None = None,
    mode: Literal["whole", "focus"] = "whole",
    focus: str | None = None,
    kind: Literal["briefing", "faq", "quiz", "mindmap"] = "briefing",
    audience: str | None = None,
    output_dir: str | None = None,
) -> dict[str, Any]:
    """Generate a grounded briefing doc, FAQ, quiz, or Mermaid mind map via the local LLM."""
    cfg, _, grounding, _ = _runtime()
    llm = LLMClient(cfg.llm)
    pack = await grounding.prepare(
        sources=sources,
        notebook_id=notebook_id,
        raw_text=raw_text,
        mode=mode,
        focus=focus,
        llm=llm,
    )
    res = await _generate_study_pack(
        pack=pack,
        llm=llm,
        kind=kind,
        audience=audience,
        output_dir=Path(output_dir) if output_dir else cfg.output_dir,
    )
    return res.model_dump()


@mcp.tool()
def get_job_status(job_id: str) -> dict[str, Any]:
    """Check progress and retrieve output paths for an async audio/video job."""
    _, _, _, jobs = _runtime()
    rec = jobs.get(job_id)
    if not rec:
        raise ValueError(f"Job not found: {job_id}")
    return rec.model_dump()


@mcp.tool()
def list_jobs(limit: int = 20) -> dict[str, Any]:
    """List recent audio/video rendering jobs."""
    _, _, _, jobs = _runtime()
    return {"jobs": [j.model_dump() for j in jobs.list_jobs(limit=limit)]}


@mcp.prompt()
def create_video_overview_prompt(source_path: str, focus: str = "", style: str = "editorial") -> str:
    """Guide the MCP host agent to create a high-craft Video Overview using Agent-authored mode."""
    mode = "focus" if focus.strip() else "whole"
    schema = json.dumps(VideoStoryboard.model_json_schema(), indent=2)
    return (
        f"1. Call `prepare_grounding(sources=['{source_path}'], mode='{mode}', focus={json.dumps(focus or None)}).\n"
        f"2. Using ONLY facts from the returned Evidence Pack, author a VideoStoryboard JSON with theme='{style}'.\n"
        "   Vary scene types (`title`, `concept`, `diagram` with Mermaid, `comparison`, `steps`, `code_walk`, `stat_callout`, `summary`).\n"
        "   Keep slide visuals crisp and use `beat.reveal` (1, 2, 3...) to step through elements as each beat speaks.\n"
        "3. Call `render_video_from_storyboard(storyboard=..., wait=True)` and return the output `.mp4` and `deck.html` paths.\n\n"
        f"VideoStoryboard JSON Schema:\n{schema}"
    )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="LearnLLM MCP Server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default="stdio",
        help="MCP transport protocol (default: stdio)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host for streamable-http transport")
    parser.add_argument("--port", type=int, default=8765, help="Port for streamable-http transport")
    args = parser.parse_args()

    if args.transport == "streamable-http":
        mcp.run(transport="streamable-http", host=args.host, port=args.port)
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
