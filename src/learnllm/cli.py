"""LearnLLM CLI (`learnllm setup | doctor | notebook | audio | video | study | mcp`)."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from typing import Literal

import typer
from rich.console import Console
from rich.json import JSON as RichJSON
from rich.table import Table

from learnllm.audio.podcast import PodcastEngine, PodcastScript
from learnllm.config import load_config, write_default_config
from learnllm.diagnostics import run_doctor
from learnllm.grounding.engine import GroundingEngine
from learnllm.ingest.extractors import extract_sources
from learnllm.ingest.store import NotebookStore
from learnllm.llm.client import LLMClient
from learnllm.study.generator import generate_study_pack as _generate_study_pack
from learnllm.tts.engine import TTSEngine, ensure_kokoro_models
from learnllm.video.composer import VideoEngine
from learnllm.video.renderer import ensure_mermaid_js
from learnllm.video.storyboard import VideoStoryboard, generate_storyboard

app = typer.Typer(
    name="learnllm",
    help="Local-first NotebookLM alternative for Audio Overviews, Video Overviews, and MCP workflows.",
    no_args_is_help=True,
)
notebook_app = typer.Typer(help="Manage local notebooks.")
app.add_typer(notebook_app, name="notebook")
console = Console()


@app.command()
def setup(
    skip_models: bool = typer.Option(False, help="Skip downloading kokoro-onnx model files (~300 MB)."),
    skip_browser: bool = typer.Option(False, help="Skip installing Playwright Chromium."),
    overwrite_config: bool = typer.Option(False, help="Overwrite ~/.learnllm/config.toml with defaults."),
) -> None:
    """Bootstrap LearnLLM on a new machine (config, Kokoro TTS weights, Mermaid JS, Chromium)."""
    cfg_path = write_default_config(overwrite=overwrite_config)
    console.print(f"[green]Config:[/green] {cfg_path}")
    cfg = load_config()

    if not skip_models:
        console.print("[cyan]Ensuring Kokoro-82M ONNX TTS models...[/cyan]")
        m_path, v_path = ensure_kokoro_models(cfg.models_dir, progress_cb=lambda msg: console.print(f"  {msg}"))
        console.print(f"[green]TTS models ready:[/green] {m_path.parent}")

    console.print("[cyan]Caching Mermaid JS for offline diagram rendering...[/cyan]")
    if ensure_mermaid_js(cfg.cache_dir):
        console.print("[green]Mermaid JS cached.[/green]")
    else:
        console.print("[yellow]Could not fetch Mermaid JS (offline?). Diagrams will use text fallback until cached.[/yellow]")

    if not skip_browser:
        console.print("[cyan]Installing Playwright Chromium browser...[/cyan]")
        subprocess.run([sys.executable, "-m", "playwright", "install", "chromium"], check=True)
        console.print("[green]Playwright Chromium installed.[/green]")

    console.print("\n[bold green]Setup complete.[/bold green] Run `learnllm doctor` to verify.")


@app.command()
def doctor(as_json: bool = typer.Option(False, "--json", help="Print raw JSON diagnostics.")) -> None:
    """Verify local dependencies (ffmpeg, Kokoro TTS, Playwright, Ollama, Open Notebook)."""
    cfg = load_config()
    report = asyncio.run(run_doctor(cfg))
    if as_json:
        console.print(RichJSON(json.dumps(report)))
        return

    table = Table(title=f"LearnLLM Doctor — {report['platform']}")
    table.add_column("Component", style="bold")
    table.add_column("Status")
    table.add_column("Detail")

    c = report["checks"]
    table.add_row("ffmpeg", "[green]OK[/green]" if c["ffmpeg"]["ok"] else "[red]MISSING[/red]", c["ffmpeg"]["path"])
    tts = c["tts"]
    tts_ok = tts["kokoro_pkg"] and (tts["kokoro_models_cached"] or tts["provider"] != "kokoro_onnx")
    table.add_row(
        f"TTS ({tts['provider']})",
        "[green]OK[/green]" if tts_ok else "[yellow]NEEDS SETUP[/yellow]",
        f"kokoro_cached={tts['kokoro_models_cached']}, mlx={tts['mlx_audio_pkg']}, podcast_creator={tts['podcast_creator_pkg']}",
    )
    vr = c["video_renderer"]
    table.add_row(
        "Video Renderer",
        "[green]OK[/green]" if (vr["playwright_pkg"] and vr["chromium_cached"]) else "[yellow]NEEDS SETUP[/yellow]",
        f"{vr['detail']} (illustrator={vr['illustrator']})",
    )
    llm = c["local_llm"]
    table.add_row(
        f"Local LLM ({llm['provider']})",
        "[green]OK[/green]" if llm["ok"] else "[yellow]OFFLINE[/yellow]",
        f"{llm['configured_model']} @ {llm['base_url']} — {llm['detail']}",
    )
    on = c["open_notebook_bridge"]
    table.add_row("Open Notebook", "[green]OK[/green]" if on["ok"] else "[dim]OPTIONAL[/dim]", on["detail"])
    console.print(table)


@notebook_app.command("create")
def notebook_create(
    title: str = typer.Argument(..., help="Notebook title"),
    sources: list[str] = typer.Argument(None, help="Optional initial source paths/URLs"),
    description: str = typer.Option("", "--desc", help="Optional description"),
) -> None:
    cfg = load_config()
    store = NotebookStore(cfg.db_path)
    nb = store.create_notebook(title=title, description=description)
    if sources:
        extracted = extract_sources(sources)
        store.add_sources_to_notebook(nb.id, extracted)
        nb = store.get_notebook(nb.id) or nb
    console.print(f"[green]Created notebook[/green] {nb.id} ({nb.title}) — {nb.source_count} source(s)")


@notebook_app.command("add")
def notebook_add(notebook_id: str, sources: list[str]) -> None:
    cfg = load_config()
    store = NotebookStore(cfg.db_path)
    extracted = extract_sources(sources)
    added = store.add_sources_to_notebook(notebook_id, extracted)
    console.print(f"[green]Added {len(added)} source(s)[/green] to {notebook_id}")


@notebook_app.command("list")
def notebook_list() -> None:
    cfg = load_config()
    store = NotebookStore(cfg.db_path)
    nbs = store.list_notebooks()
    table = Table(title="Local Notebooks")
    table.add_column("ID", style="cyan")
    table.add_column("Title", style="bold")
    table.add_column("Sources", justify="right")
    table.add_column("Chars", justify="right")
    for n in nbs:
        table.add_row(n.id, n.title, str(n.source_count), f"{n.total_chars:,}")
    console.print(table)


@app.command()
def audio(
    sources: list[str] = typer.Argument(None, help="File(s), folder(s), glob(s), or URL(s)"),
    notebook: str | None = typer.Option(None, "--notebook", "-n", help="Existing notebook ID"),
    focus: str | None = typer.Option(None, "--focus", "-f", help="Focus topic/question (switches to focus mode unless --mode whole)"),
    mode: Literal["whole", "focus"] | None = typer.Option(None, "--mode", "-m", help="Reading mode: whole or focus"),
    fmt: Literal["deep_dive", "brief", "debate", "lecture"] = typer.Option("deep_dive", "--format"),
    length: Literal["short", "medium", "deep"] = typer.Option("medium", "--length"),
    audience: str | None = typer.Option(None, "--audience"),
    output: Path | None = typer.Option(None, "--output", "-o"),
) -> None:
    """Generate a local Audio Overview (podcast MP3 + SRT + transcript)."""
    cfg = load_config()
    effective_mode: Literal["whole", "focus"] = mode or ("focus" if focus else "whole")
    store = NotebookStore(cfg.db_path)
    grounding = GroundingEngine(store, default_char_budget=cfg.llm.context_char_budget)
    llm = LLMClient(cfg.llm)
    tts = TTSEngine(cfg.tts, cfg.models_dir)
    engine = PodcastEngine(cfg, tts)

    async def _run():
        pack = await grounding.prepare(sources=sources, notebook_id=notebook, mode=effective_mode, focus=focus, llm=llm)
        script = await engine.generate_script(
            pack=pack,
            llm=llm,
            format=fmt,
            length=length,
            audience=audience,
            progress_cb=lambda msg: console.print(f"[dim]{msg}[/dim]"),
        )
        return engine.render_script(script, output_dir=output, progress_cb=lambda msg: console.print(f"[dim]{msg}[/dim]"))

    res = asyncio.run(_run())
    console.print(f"\n[bold green]Audio Overview ready ({res.duration_seconds}s):[/bold green]")
    console.print(f"  MP3:        {res.audio_path}")
    console.print(f"  Transcript: {res.transcript_path}")
    console.print(f"  Subtitles:  {res.srt_path}")


@app.command()
def video(
    sources: list[str] = typer.Argument(None, help="File(s), folder(s), glob(s), or URL(s)"),
    notebook: str | None = typer.Option(None, "--notebook", "-n", help="Existing notebook ID"),
    focus: str | None = typer.Option(None, "--focus", "-f", help="Focus topic/question"),
    mode: Literal["whole", "focus"] | None = typer.Option(None, "--mode", "-m", help="Reading mode: whole or focus"),
    fmt: Literal["explainer", "brief", "short"] = typer.Option("explainer", "--format"),
    style: Literal["editorial", "blueprint", "whiteboard", "minimal"] = typer.Option("editorial", "--style"),
    length: Literal["short", "medium", "deep"] = typer.Option("medium", "--length"),
    audience: str | None = typer.Option(None, "--audience"),
    speakers: int = typer.Option(2, "--speakers", min=1, max=2),
    captions: bool = typer.Option(True, "--captions/--no-captions"),
    output: Path | None = typer.Option(None, "--output", "-o"),
) -> None:
    """Generate a local 1080p beat-synchronized Video Overview (MP4 + SRT + interactive deck.html)."""
    cfg = load_config()
    effective_mode: Literal["whole", "focus"] = mode or ("focus" if focus else "whole")
    store = NotebookStore(cfg.db_path)
    grounding = GroundingEngine(store, default_char_budget=cfg.llm.context_char_budget)
    llm = LLMClient(cfg.llm)
    tts = TTSEngine(cfg.tts, cfg.models_dir)
    v_engine = VideoEngine(cfg, tts)

    async def _run():
        pack = await grounding.prepare(sources=sources, notebook_id=notebook, mode=effective_mode, focus=focus, llm=llm)
        storyboard = await generate_storyboard(
            pack=pack,
            llm=llm,
            format=fmt,
            style=style,
            length=length,
            audience=audience,
            speakers=1 if speakers == 1 else 2,
            progress_cb=lambda msg: console.print(f"[dim]{msg}[/dim]"),
        )
        return v_engine.render_storyboard(
            storyboard,
            output_dir=output,
            captions=captions,
            progress_cb=lambda msg: console.print(f"[dim]{msg}[/dim]"),
        )

    res = asyncio.run(_run())
    console.print(f"\n[bold green]Video Overview ready ({res.duration_seconds}s, {res.resolution}):[/bold green]")
    console.print(f"  MP4:        {res.video_path}")
    console.print(f"  Deck HTML:  {res.deck_html_path}")
    console.print(f"  Subtitles:  {res.srt_path}")


@app.command("render-audio")
def render_audio_cmd(
    script_json: Path = typer.Argument(..., exists=True, help="Path to PodcastScript JSON file"),
    output: Path | None = typer.Option(None, "--output", "-o"),
) -> None:
    """Render a PodcastScript JSON file directly to local MP3 + SRT + transcript (no LLM needed)."""
    cfg = load_config()
    script = PodcastScript.model_validate_json(script_json.read_text(encoding="utf-8"))
    tts = TTSEngine(cfg.tts, cfg.models_dir)
    res = PodcastEngine(cfg, tts).render_script(
        script,
        output_dir=output,
        progress_cb=lambda msg: console.print(f"[dim]{msg}[/dim]"),
    )
    console.print(f"[bold green]Rendered audio:[/bold green] {res.audio_path} ({res.duration_seconds}s)")


@app.command("render-video")
def render_video_cmd(
    storyboard_json: Path = typer.Argument(..., exists=True, help="Path to VideoStoryboard JSON file"),
    captions: bool = typer.Option(True, "--captions/--no-captions"),
    output: Path | None = typer.Option(None, "--output", "-o"),
) -> None:
    """Render a VideoStoryboard JSON file directly to local 1080p MP4 + deck.html + SRT (no LLM needed)."""
    cfg = load_config()
    sb = VideoStoryboard.model_validate_json(storyboard_json.read_text(encoding="utf-8"))
    tts = TTSEngine(cfg.tts, cfg.models_dir)
    res = VideoEngine(cfg, tts).render_storyboard(
        sb,
        output_dir=output,
        captions=captions,
        progress_cb=lambda msg: console.print(f"[dim]{msg}[/dim]"),
    )
    console.print(f"[bold green]Rendered video:[/bold green] {res.video_path} ({res.duration_seconds}s, {res.resolution})")
    console.print(f"[green]Interactive deck:[/green] {res.deck_html_path}")


@app.command()
def study(
    sources: list[str] = typer.Argument(None, help="File(s), folder(s), glob(s), or URL(s)"),
    notebook: str | None = typer.Option(None, "--notebook", "-n"),
    focus: str | None = typer.Option(None, "--focus", "-f"),
    mode: Literal["whole", "focus"] | None = typer.Option(None, "--mode", "-m"),
    kind: Literal["briefing", "faq", "quiz", "mindmap"] = typer.Option("briefing", "--kind", "-k"),
    audience: str | None = typer.Option(None, "--audience"),
    output: Path | None = typer.Option(None, "--output", "-o"),
) -> None:
    """Generate a grounded briefing doc, FAQ, quiz, or Mermaid mind map."""
    cfg = load_config()
    effective_mode: Literal["whole", "focus"] = mode or ("focus" if focus else "whole")
    store = NotebookStore(cfg.db_path)
    grounding = GroundingEngine(store, default_char_budget=cfg.llm.context_char_budget)
    llm = LLMClient(cfg.llm)

    async def _run():
        pack = await grounding.prepare(sources=sources, notebook_id=notebook, mode=effective_mode, focus=focus, llm=llm)
        return await _generate_study_pack(pack=pack, llm=llm, kind=kind, audience=audience, output_dir=output or cfg.output_dir)

    res = asyncio.run(_run())
    console.print(f"[bold green]Saved {res.kind}:[/bold green] {res.output_path}")


@app.command()
def mcp(
    transport: Literal["stdio", "streamable-http"] = typer.Option("stdio", "--transport"),
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8765, "--port"),
) -> None:
    """Start the LearnLLM MCP server."""
    from learnllm.mcp_server import mcp as mcp_server

    if transport == "streamable-http":
        mcp_server.run(transport="streamable-http", host=host, port=port)
    else:
        mcp_server.run(transport="stdio")
