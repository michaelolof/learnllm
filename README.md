# LearnLLM

Local-first, MIT-licensed NotebookLM alternative and **MCP server** for turning local documents, folders, PDFs, DOCX files, HTML pages, web URLs, and YouTube transcripts into:

- **Audio Overviews** — multi-speaker conversational podcasts (`.mp3` + `.srt` captions + `.md` transcript), using Open Notebook's two-stage `podcast-creator` workflow (Outline → Transcript → Local TTS → `-16 LUFS` mastered audio).
- **Video Overviews** — beat-synchronized 1080p narrated explainer videos (`.mp4` + `.srt` + interactive `deck.html`) with 8 visual scene layouts (`title`, `concept`, `diagram` with live Mermaid, `comparison`, `steps`, `code_walk`, `stat_callout`, `summary`) and 4 visual themes (`editorial`, `blueprint`, `whiteboard`, `minimal`).
- **Grounded Study Packs** — executive briefing docs, FAQs, quizzes, and Mermaid mind maps.

Every core dependency is **MIT or Apache 2.0** (free for personal and company use at any size).

---

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Installation](#installation)
3. [First-Time Setup & Verification](#first-time-setup--verification)
4. [Connecting as an MCP Server](#connecting-as-an-mcp-server)
5. [Two Ways to Generate (Offline vs. Agent-Authored)](#two-ways-to-generate-offline-vs-agent-authored)
6. [Using the CLI](#using-the-cli)
7. [MCP Tools Reference](#mcp-tools-reference)
8. [Configuration & Optional Backends](#configuration--optional-backends)
9. [Troubleshooting](#troubleshooting)

---

## Prerequisites

1. **[uv](https://docs.astral.sh/uv/)** (manages Python 3.12 and dependencies automatically):
   - macOS: `brew install uv`
   - Linux / macOS: `curl -LsSf https://astral.sh/uv/install.sh | sh`
   - Windows: `winget install astral-sh.uv`
2. **`ffmpeg`** on `PATH`:
   - macOS: `brew install ffmpeg`
   - Ubuntu / Debian: `sudo apt install ffmpeg`
   - Windows: `winget install Gyan.FFmpeg`
3. **Optional — [Ollama](https://ollama.com/)** (only needed for 100% offline one-shot generation via `learnllm audio` / `learnllm video` / `generate_*`; not required for Agent-authored MCP mode or `render-audio` / `render-video`):
   ```bash
   ollama pull qwen2.5:14b
   ```

---

## Installation

### Option A: Install globally from GitHub (recommended for using on any device)

```bash
uv tool install --python 3.12 "git+https://github.com/michaelolof/learnllm.git"
uv tool update-shell
```

This puts both `learnllm` (CLI) and `learnllm-mcp` (MCP server) into `~/.local/bin` and adds it to your shell config (`~/.zshenv` on macOS/zsh). Open a new terminal tab (or run `source ~/.zshenv` on zsh) so `learnllm` is on your `PATH`.

### Option B: Install from a local clone (for development or customization)

```bash
git clone https://github.com/michaelolof/learnllm.git
cd learnllm
uv sync --python 3.12
```

Run commands with `uv run learnllm ...` (or install editable into your user tools with `uv tool install --editable . --python 3.12`).

### Optional Extras

```bash
# Apple Silicon Metal TTS acceleration (Kokoro / Chatterbox / Qwen3-TTS via MLX)
uv tool install --python 3.12 "learnllm[mlx] @ git+https://github.com/michaelolof/learnllm.git"

# Direct lfnovo/podcast-creator LangGraph integration
uv tool install --python 3.12 "learnllm[podcast-creator] @ git+https://github.com/michaelolof/learnllm.git"

# YouTube URL transcript ingestion
uv tool install --python 3.12 "learnllm[youtube] @ git+https://github.com/michaelolof/learnllm.git"

# Or inside a local clone: uv sync --python 3.12 --extra mlx --extra youtube
```

---

## First-Time Setup & Verification

Run once on each machine:

```bash
learnllm setup
learnllm doctor
```

What `learnllm setup` does:
1. Creates `~/.learnllm/config.toml` with sensible defaults.
2. Downloads and caches the Apache 2.0 **Kokoro-82M ONNX** TTS model & voice pack (~300 MB) into `~/.cache/learnllm/models/kokoro/`.
3. Caches Mermaid JS into `~/.cache/learnllm/assets/` so diagram scenes render 100% offline.
4. Installs Playwright's headless Chromium browser for crisp 1080p frame rendering. *(If you already have Google Chrome installed and want to skip this ~150 MB download, run `learnllm setup --skip-browser` — LearnLLM falls back to system Chrome automatically.)*

### Quick 15-Second Smoke Test (No Ollama Needed)

Try rendering the bundled sample script and storyboard right after setup:

```bash
learnllm render-audio examples/sample_script.json
learnllm render-video examples/sample_storyboard.json
```

Outputs are written to `~/.learnllm/outputs/` (or pass `-o ./my-outputs`).

---

## Connecting as an MCP Server

### VS Code (Copilot Agent Mode)

VS Code uses a `"servers"` schema (with `"type": "stdio"`) in either:
- **Global (all workspaces):** run Command Palette → **`MCP: Open User Configuration`**
  - macOS: `~/Library/Application Support/Code/User/mcp.json`
  - Linux: `~/.config/Code/User/mcp.json`
  - Windows: `%APPDATA%\Code\User\mcp.json`
- **Single project:** `.vscode/mcp.json` in your workspace root

**From GitHub via `uvx` (zero manual clone on a new machine):**

```json
{
  "servers": {
    "learnllm": {
      "type": "stdio",
      "command": "uvx",
      "args": [
        "--python", "3.12",
        "--from", "git+https://github.com/michaelolof/learnllm.git",
        "learnllm-mcp"
      ]
    }
  }
}
```

**Or from a local clone:**

```json
{
  "servers": {
    "learnllm": {
      "type": "stdio",
      "command": "uv",
      "args": [
        "--directory", "/path/to/learnllm-app",
        "run", "learnllm-mcp"
      ]
    }
  }
}
```

> **Tip:** If VS Code reports `uvx` or `uv` is not found in `PATH`, replace `"uvx"` / `"uv"` with its full path from `which uvx` (e.g. `"/opt/homebrew/bin/uvx"` on Apple Silicon macOS).

**Using it in VS Code:**
1. Open the Chat panel and switch to **Agent** mode.
2. Click the **Tools** icon to confirm `learnllm` tools are checked (click **Start** above the server in `mcp.json` if needed).
3. Ask directly in chat, e.g.:
   > *"Use learnllm to create an editorial explainer video of `./docs/` focusing on authentication and session tokens."*

---

### Antigravity / Claude Desktop / Claude Code / Cursor

If installed from GitHub via `uvx` (zero manual clone required on a new machine):

```json
{
  "mcpServers": {
    "learnllm": {
      "command": "uvx",
      "args": [
        "--python", "3.12",
        "--from", "git+https://github.com/michaelolof/learnllm.git",
        "learnllm-mcp"
      ]
    }
  }
}
```

If using a local clone (e.g. `/Users/michael/Desktop/moi/learnllm/learnllm-app`):

```json
{
  "mcpServers": {
    "learnllm": {
      "command": "uv",
      "args": [
        "--directory", "/Users/michael/Desktop/moi/learnllm/learnllm-app",
        "run", "learnllm-mcp"
      ]
    }
  }
}
```

### Remote Workstation / GPU Box (Optional)

Run the MCP server over Streamable HTTP on one machine and connect from any device on your network:

```bash
learnllm-mcp --transport streamable-http --host 0.0.0.0 --port 8765
```

In VS Code `mcp.json`, connect to the remote server with:

```json
{
  "servers": {
    "learnllm": {
      "type": "http",
      "url": "http://<workstation-ip>:8765/mcp"
    }
  }
}
```

---

## Two Ways to Generate (Offline vs. Agent-Authored)

### 1. Agent-Authored MCP Mode (Best Quality, Zero Local LLM Required)
When talking to an AI agent connected to `learnllm` MCP, just say:
> *"Use learnllm to make a 5-minute blueprint-style explainer video from `./chapters/` focusing only on how ledger holds and settlement work."*

Your agent will:
1. Call `prepare_grounding(sources=["./chapters/"], mode="focus", focus="ledger holds and settlement")` to get a cited Evidence Pack.
2. Author a rich `VideoStoryboard` (or `PodcastScript`) JSON with Mermaid diagrams, comparisons, code walks, and beat-by-beat narration.
3. Call `render_video_from_storyboard` (or `render_audio_from_script`) so LearnLLM synthesizes voices, renders 1080p scenes, burns captions, and encodes the `.mp4` / `.mp3` locally.

### 2. 100% Offline Mode (Ollama / LM Studio / vLLM)
Point LearnLLM at Ollama (`ollama pull qwen2.5:14b`) and call `generate_audio_overview`, `generate_video_overview`, or the CLI commands below. Nothing leaves your machine.

---

## Using the CLI

### Read a Source as a Whole
```bash
# Two-host deep-dive podcast from a Markdown file or PDF
learnllm audio ./architecture.md --format deep_dive --length medium

# 1080p narrated explainer video from a whole folder of docs
learnllm video ./docs/ --style editorial --format explainer --length medium
```

### Focus on One Topic or Question
Passing `--focus` automatically activates hybrid SQLite FTS5 retrieval + neighbor-chunk expansion so only relevant, cited passages are used:

```bash
learnllm video ./chapters/ \
  --focus "Explain how holds, payouts, and settlement interact; skip UI details" \
  --style blueprint \
  --audience "mid-level backend engineer"

learnllm audio ./book.pdf \
  --focus "Compare the monolith vs dedicated service trade-offs" \
  --format debate \
  --length short
```

### Short Vertical Videos (9:16) & Single-Narrator Lectures
```bash
learnllm video ./release-notes.md --format short --style minimal --speakers 1
learnllm audio ./chapter-01.md --format lecture --length short
```

### Reusable Local Notebooks
```bash
learnllm notebook create "BNW Core" ./chapters/ ./adr/
learnllm notebook list
learnllm video --notebook nb_abc1234567 --focus "reconciliation gaps" --style editorial
```

### Study Packs
```bash
learnllm study ./docs/ --kind briefing
learnllm study ./docs/ --kind faq --focus "authentication"
learnllm study ./docs/ --kind quiz
learnllm study ./docs/ --kind mindmap
```

---

## MCP Tools Reference

| Tool | Description |
|---|---|
| `doctor` | Check `ffmpeg`, TTS models, Playwright Chromium, local LLM, and Open Notebook bridge |
| `create_notebook` / `add_sources` / `list_notebooks` / `inspect_notebook` | Manage persistent local SQLite/FTS5 notebooks |
| `prepare_grounding` | Extract sources into a cited Evidence Pack (`mode="whole"` or `mode="focus"`) |
| `generate_audio_overview` | One-shot local LLM + TTS podcast (`.mp3`, `.srt`, transcript `.md`) |
| `generate_video_overview` | One-shot local LLM + Playwright + TTS + `ffmpeg` video (`.mp4`, `.srt`, `deck.html`) |
| `generate_study_pack` | Generate `briefing`, `faq`, `quiz`, or `mindmap` Markdown |
| `render_audio_from_script` | Render an agent-authored `PodcastScript` JSON to mastered `.mp3` |
| `render_video_from_storyboard` | Render an agent-authored `VideoStoryboard` JSON to 1080p `.mp4` + `deck.html` |
| `sync_open_notebook` | Pull sources from a running `lfnovo/open-notebook` server |
| `get_job_status` / `list_jobs` | Poll progress and output file paths for async background renders |

---

## Configuration & Optional Backends

Edit `~/.learnllm/config.toml` (created by `learnllm setup`) or override via environment variables:

| Setting | Env Override | Options |
|---|---|---|
| `llm.base_url` | `LEARNLLM_LLM_BASE_URL` / `OLLAMA_BASE_URL` | `http://localhost:11434/v1` (Ollama), LM Studio, vLLM |
| `llm.model` | `LEARNLLM_LLM_MODEL` | `qwen2.5:14b`, `qwen3:14b`, `llama3.3`, etc. |
| `tts.provider` | `LEARNLLM_TTS_PROVIDER` | `kokoro_onnx` (default), `mlx_audio`, `openai_compat`, `system` |
| `tts.voice_host_a` / `b` | `LEARNLLM_TTS_VOICE_A` / `B` | Kokoro voices: `af_heart`, `af_bella`, `am_michael`, `am_adam`, `bf_emma`, `bm_george` |
| `video.default_theme` | `LEARNLLM_VIDEO_THEME` | `editorial`, `blueprint`, `whiteboard`, `minimal` |
| `video.illustrator` | `LEARNLLM_ILLUSTRATOR` | `none` (default), `mflux` (Apple Silicon), `openai_compat` |
| `open_notebook.base_url` | `LEARNLLM_OPEN_NOTEBOOK_URL` | e.g. `http://localhost:5055` |
| `output_dir` | `LEARNLLM_OUTPUT_DIR` | Default `~/.learnllm/outputs` |

---

## Troubleshooting

- **`learnllm: command not found` after `uv tool install`:** `uv` installs tool binaries into `~/.local/bin` (which isn't on macOS `PATH` by default when `uv` is installed via Homebrew). Run `uv tool update-shell`, then open a new terminal tab (or run `source ~/.zshenv` on zsh).
- **`ffmpeg` missing:** Install via `brew install ffmpeg` (macOS) or `apt install ffmpeg` (Linux) and re-run `learnllm doctor`.
- **Chromium missing when rendering video:** Run `learnllm setup` (or `uv run playwright install chromium`).
- **Offline mode reports LLM offline:** Start Ollama (`ollama serve`) and pull the configured model (`ollama pull qwen2.5:14b`), or use Agent-authored MCP mode (`prepare_grounding` → `render_video_from_storyboard`) which needs no local LLM.
- **Python version errors with `onnxruntime`:** Ensure Python 3.11–3.13 (`uv --python 3.12 ...`).

---

## License

MIT — see [LICENSE](LICENSE).
