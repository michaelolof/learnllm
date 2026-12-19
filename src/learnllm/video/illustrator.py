"""Optional local illustration plugin (mflux on Apple Silicon or OpenAI-compatible image server)."""

from __future__ import annotations

import base64
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import httpx

from learnllm.config import VideoConfig


class LocalIllustrator:
    def __init__(self, config: VideoConfig) -> None:
        self.config = config

    def is_enabled(self) -> bool:
        return self.config.illustrator != "none"

    def generate(
        self,
        prompt: str,
        theme: str,
        output_png: Path,
        width: int = 768,
        height: int = 512,
        progress_cb: Callable[[str], None] | None = None,
    ) -> Path | None:
        mode = self.config.illustrator
        if mode == "none" or not prompt.strip():
            return None

        style_suffix = {
            "editorial": "clean editorial book illustration, warm paper tones, terracotta and ink accents, no text",
            "blueprint": "clean technical isometric blueprint diagram aesthetic, dark slate background, cyan lines, no text",
            "whiteboard": "clean minimalist whiteboard marker sketch illustration on pure white background, no text",
            "minimal": "modern minimalist flat vector editorial artwork, high contrast, no text",
        }.get(theme, "clean editorial illustration, no text")
        full_prompt = f"{prompt.strip()}, {style_suffix}"
        output_png.parent.mkdir(parents=True, exist_ok=True)

        if mode == "mflux":
            binary = shutil.which("mflux-generate")
            if not binary:
                if progress_cb:
                    progress_cb("mflux-generate not found on PATH; skipping AI illustration.")
                return None
            if progress_cb:
                progress_cb(f"Generating local illustration via mflux ({self.config.illustrator_model})...")
            proc = subprocess.run(
                [
                    binary,
                    "--model",
                    self.config.illustrator_model,
                    "--prompt",
                    full_prompt,
                    "--width",
                    str(width),
                    "--height",
                    str(height),
                    "--steps",
                    "4",
                    "--output",
                    str(output_png),
                ],
                capture_output=True,
                text=True,
            )
            return output_png if proc.returncode == 0 and output_png.exists() else None

        if mode == "openai_compat":
            url = f"{self.config.illustrator_url.rstrip('/')}/v1/images/generations"
            try:
                with httpx.Client(timeout=120.0) as client:
                    resp = client.post(
                        url,
                        json={
                            "model": self.config.illustrator_model,
                            "prompt": full_prompt,
                            "size": f"{width}x{height}",
                            "response_format": "b64_json",
                        },
                    )
                    resp.raise_for_status()
                    data = resp.json()["data"][0]
                    if "b64_json" in data:
                        output_png.write_bytes(base64.b64decode(data["b64_json"]))
                        return output_png
            except Exception:
                return None

        return None
