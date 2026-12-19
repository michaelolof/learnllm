"""Configuration management for LearnLLM (~/.learnllm/config.toml + env vars)."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class LLMConfig(BaseModel):
    provider: Literal["ollama", "openai_compat"] = "ollama"
    base_url: str = "http://localhost:11434/v1"
    model: str = "qwen2.5:14b"
    api_key: str = "ollama"
    timeout_seconds: int = 300
    context_char_budget: int = 60_000


class TTSConfig(BaseModel):
    provider: Literal["kokoro_onnx", "mlx_audio", "openai_compat", "system"] = "kokoro_onnx"
    voice_host_a: str = "af_heart"
    voice_host_b: str = "am_michael"
    voice_narrator: str = "af_heart"
    speed: float = 1.0
    lang: str = "en-us"
    openai_base_url: str = "http://localhost:8000/v1"
    openai_api_key: str = "local"
    openai_model: str = "kokoro"
    mlx_model: str = "mlx-community/Kokoro-82M-bf16"


class VideoConfig(BaseModel):
    default_theme: Literal["editorial", "blueprint", "whiteboard", "minimal"] = "editorial"
    fps: int = 30
    captions: bool = True
    ken_burns: bool = True
    illustrator: Literal["none", "mflux", "openai_compat"] = "none"
    illustrator_url: str = "http://localhost:8188"
    illustrator_model: str = "schnell"


class OpenNotebookConfig(BaseModel):
    base_url: str = ""
    api_key: str = ""


class LearnLLMConfig(BaseModel):
    data_dir: Path = Field(default_factory=lambda: Path.home() / ".learnllm")
    cache_dir: Path = Field(default_factory=lambda: Path.home() / ".cache" / "learnllm")
    output_dir: Path = Field(default_factory=lambda: Path.home() / ".learnllm" / "outputs")
    llm: LLMConfig = Field(default_factory=LLMConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    video: VideoConfig = Field(default_factory=VideoConfig)
    open_notebook: OpenNotebookConfig = Field(default_factory=OpenNotebookConfig)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "notebooks.db"

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"

    @property
    def models_dir(self) -> Path:
        return self.cache_dir / "models"

    def ensure_dirs(self) -> None:
        for path in (self.data_dir, self.cache_dir, self.output_dir, self.jobs_dir, self.models_dir):
            path.mkdir(parents=True, exist_ok=True)


DEFAULT_CONFIG_TOML = """# LearnLLM configuration
# Environment variables with LEARNLLM_ prefix override values here.

[llm]
provider = "ollama"
base_url = "http://localhost:11434/v1"
model = "qwen2.5:14b"
api_key = "ollama"
timeout_seconds = 300
context_char_budget = 60000

[tts]
# Providers: kokoro_onnx (default, cross-platform), mlx_audio (Apple Silicon), openai_compat, system
provider = "kokoro_onnx"
voice_host_a = "af_heart"
voice_host_b = "am_michael"
voice_narrator = "af_heart"
speed = 1.0
lang = "en-us"
openai_base_url = "http://localhost:8000/v1"
openai_model = "kokoro"
mlx_model = "mlx-community/Kokoro-82M-bf16"

[video]
# Themes: editorial, blueprint, whiteboard, minimal
default_theme = "editorial"
fps = 30
captions = true
ken_burns = true
# Optional local illustration plugin: none, mflux, openai_compat
illustrator = "none"
illustrator_url = "http://localhost:8188"
illustrator_model = "schnell"

[open_notebook]
# Optional bridge to a running lfnovo/open-notebook instance (e.g. http://localhost:5055)
base_url = ""
api_key = ""
"""


def config_file_path() -> Path:
    env_path = os.environ.get("LEARNLLM_CONFIG")
    if env_path:
        return Path(env_path).expanduser()
    return Path.home() / ".learnllm" / "config.toml"


def load_config() -> LearnLLMConfig:
    data: dict = {}
    cfg_path = config_file_path()
    if cfg_path.exists():
        with cfg_path.open("rb") as fh:
            data = tomllib.load(fh)

    cfg = LearnLLMConfig.model_validate(data)

    # Flat env var overrides for convenient MCP client configuration
    if val := os.environ.get("LEARNLLM_DATA_DIR"):
        cfg.data_dir = Path(val).expanduser()
    if val := os.environ.get("LEARNLLM_CACHE_DIR"):
        cfg.cache_dir = Path(val).expanduser()
    if val := os.environ.get("LEARNLLM_OUTPUT_DIR"):
        cfg.output_dir = Path(val).expanduser()

    if val := os.environ.get("LEARNLLM_LLM_PROVIDER"):
        cfg.llm.provider = val  # type: ignore[assignment]
    if val := os.environ.get("LEARNLLM_LLM_BASE_URL") or os.environ.get("OLLAMA_BASE_URL"):
        base = val.rstrip("/")
        if os.environ.get("OLLAMA_BASE_URL") and not os.environ.get("LEARNLLM_LLM_BASE_URL"):
            if not base.endswith("/v1"):
                base = f"{base}/v1"
        cfg.llm.base_url = base
    if val := os.environ.get("LEARNLLM_LLM_MODEL"):
        cfg.llm.model = val
    if val := os.environ.get("LEARNLLM_LLM_API_KEY"):
        cfg.llm.api_key = val

    if val := os.environ.get("LEARNLLM_TTS_PROVIDER"):
        cfg.tts.provider = val  # type: ignore[assignment]
    if val := os.environ.get("LEARNLLM_TTS_VOICE_A"):
        cfg.tts.voice_host_a = val
    if val := os.environ.get("LEARNLLM_TTS_VOICE_B"):
        cfg.tts.voice_host_b = val
    if val := os.environ.get("LEARNLLM_TTS_BASE_URL"):
        cfg.tts.openai_base_url = val

    if val := os.environ.get("LEARNLLM_VIDEO_THEME"):
        cfg.video.default_theme = val  # type: ignore[assignment]
    if val := os.environ.get("LEARNLLM_ILLUSTRATOR"):
        cfg.video.illustrator = val  # type: ignore[assignment]

    if val := os.environ.get("LEARNLLM_OPEN_NOTEBOOK_URL"):
        cfg.open_notebook.base_url = val
    if val := os.environ.get("LEARNLLM_OPEN_NOTEBOOK_API_KEY"):
        cfg.open_notebook.api_key = val

    cfg.ensure_dirs()
    return cfg


def write_default_config(overwrite: bool = False) -> Path:
    cfg_path = config_file_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    if overwrite or not cfg_path.exists():
        cfg_path.write_text(DEFAULT_CONFIG_TOML, encoding="utf-8")
    return cfg_path
