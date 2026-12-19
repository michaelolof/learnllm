"""Shared environment diagnostics for CLI (`learnllm doctor`) and MCP (`doctor`)."""

from __future__ import annotations

import importlib.util
import platform
import shutil
from typing import Any

from learnllm.config import LearnLLMConfig, config_file_path
from learnllm.connectors.open_notebook import OpenNotebookConnector
from learnllm.llm.client import LLMClient


async def run_doctor(cfg: LearnLLMConfig) -> dict[str, Any]:
    ffmpeg_path = shutil.which("ffmpeg")
    ffprobe_path = shutil.which("ffprobe")

    kokoro_model = cfg.models_dir / "kokoro" / "kokoro-v1.0.onnx"
    kokoro_voices = cfg.models_dir / "kokoro" / "voices-v1.0.bin"

    llm_status = await LLMClient(cfg.llm).check_connection()
    on_ok, on_detail = await OpenNotebookConnector(cfg.open_notebook).ping()

    playwright_installed = importlib.util.find_spec("playwright") is not None
    chromium_ready = False
    chromium_detail = "playwright Python package not installed"
    if playwright_installed:
        try:
            from pathlib import Path

            from playwright.async_api import async_playwright

            async with async_playwright() as pw:
                bundled = Path(pw.chromium.executable_path)
            system_chrome = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome").exists() or bool(
                shutil.which("google-chrome") or shutil.which("chromium")
            )
            if bundled.exists():
                chromium_ready = True
                chromium_detail = f"Playwright Chromium ready ({bundled.name})"
            elif system_chrome:
                chromium_ready = True
                chromium_detail = "Using system Chrome fallback (or run `learnllm setup` for bundled Chromium)"
            else:
                chromium_ready = False
                chromium_detail = "Run `learnllm setup` or `playwright install chromium`"
        except Exception as exc:
            chromium_detail = str(exc)

    return {
        "platform": f"{platform.system()} {platform.machine()} (Python {platform.python_version()})",
        "config_file": str(config_file_path()),
        "output_dir": str(cfg.output_dir),
        "checks": {
            "ffmpeg": {"ok": bool(ffmpeg_path), "path": ffmpeg_path or "missing (install: brew install ffmpeg)"},
            "ffprobe": {"ok": bool(ffprobe_path), "path": ffprobe_path or "missing"},
            "tts": {
                "provider": cfg.tts.provider,
                "kokoro_pkg": importlib.util.find_spec("kokoro_onnx") is not None,
                "kokoro_models_cached": kokoro_model.exists() and kokoro_voices.exists(),
                "mlx_audio_pkg": importlib.util.find_spec("mlx_audio") is not None,
                "podcast_creator_pkg": importlib.util.find_spec("podcast_creator") is not None,
            },
            "video_renderer": {
                "playwright_pkg": playwright_installed,
                "chromium_cached": chromium_ready,
                "detail": chromium_detail,
                "illustrator": cfg.video.illustrator,
                "mflux_cli": bool(shutil.which("mflux-generate")),
            },
            "local_llm": llm_status.model_dump(),
            "open_notebook_bridge": {"ok": on_ok, "detail": on_detail},
        },
        "agent_authored_mode_ready": bool(ffmpeg_path) and playwright_installed,
        "offline_llm_mode_ready": bool(ffmpeg_path) and playwright_installed and llm_status.ok,
    }
