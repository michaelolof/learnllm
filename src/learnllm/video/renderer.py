"""HTML/CSS/SVG + Mermaid scene renderer via headless Playwright (plus interactive deck.html)."""

from __future__ import annotations

import base64
import html
import json
from collections.abc import Callable
from pathlib import Path

import httpx
from jinja2 import Template

from learnllm.video.storyboard import VideoScene, VideoStoryboard

MERMAID_CDN_URL = "https://cdn.jsdelivr.net/npm/mermaid@11.4.1/dist/mermaid.min.js"

THEMES: dict[str, dict[str, str]] = {
    "editorial": {
        "bg": "#FAF6EF",
        "bg_alt": "#F2ECE1",
        "surface": "#FFFFFF",
        "border": "#E3DACB",
        "ink": "#1C1917",
        "muted": "#665E54",
        "accent": "#C85A32",
        "accent_soft": "#F7E5DD",
        "accent_2": "#2A6B6E",
        "accent_2_soft": "#DFEFEF",
        "code_bg": "#1B1917",
        "code_ink": "#F5F2EB",
        "caption_bg": "rgba(28, 25, 23, 0.88)",
        "caption_ink": "#FAF6EF",
        "mermaid_theme": "base",
        "pattern": "radial-gradient(circle at 88% 12%, rgba(200,90,50,0.07), transparent 40%)",
        "font_display": "'Georgia', 'Iowan Old Style', 'Times New Roman', serif",
        "font_sans": "-apple-system, BlinkMacSystemFont, 'Inter', 'Segoe UI', sans-serif",
    },
    "blueprint": {
        "bg": "#0B1220",
        "bg_alt": "#111B2E",
        "surface": "#16233B",
        "border": "#243656",
        "ink": "#F1F5F9",
        "muted": "#94A3B8",
        "accent": "#38BDF8",
        "accent_soft": "rgba(56, 189, 248, 0.14)",
        "accent_2": "#F59E0B",
        "accent_2_soft": "rgba(245, 158, 11, 0.14)",
        "code_bg": "#070C16",
        "code_ink": "#E2E8F0",
        "caption_bg": "rgba(7, 12, 22, 0.90)",
        "caption_ink": "#F8FAFC",
        "mermaid_theme": "dark",
        "pattern": (
            "linear-gradient(rgba(56,189,248,0.05) 1px, transparent 1px), "
            "linear-gradient(90deg, rgba(56,189,248,0.05) 1px, transparent 1px)"
        ),
        "font_display": "-apple-system, BlinkMacSystemFont, 'Inter', 'Segoe UI', sans-serif",
        "font_sans": "-apple-system, BlinkMacSystemFont, 'Inter', 'Segoe UI', sans-serif",
    },
    "whiteboard": {
        "bg": "#FCFCFD",
        "bg_alt": "#F3F4F6",
        "surface": "#FFFFFF",
        "border": "#D1D5DB",
        "ink": "#111827",
        "muted": "#4B5563",
        "accent": "#2563EB",
        "accent_soft": "#DBEAFE",
        "accent_2": "#E11D48",
        "accent_2_soft": "#FFE4E6",
        "code_bg": "#111827",
        "code_ink": "#F9FAFB",
        "caption_bg": "rgba(17, 24, 39, 0.88)",
        "caption_ink": "#FFFFFF",
        "mermaid_theme": "default",
        "pattern": "radial-gradient(#CBD5E1 1.2px, transparent 1.2px)",
        "font_display": "-apple-system, BlinkMacSystemFont, 'Inter', 'Segoe UI', sans-serif",
        "font_sans": "-apple-system, BlinkMacSystemFont, 'Inter', 'Segoe UI', sans-serif",
    },
    "minimal": {
        "bg": "#FFFFFF",
        "bg_alt": "#F7F7F8",
        "surface": "#FFFFFF",
        "border": "#E5E7EB",
        "ink": "#0A0A0A",
        "muted": "#52525B",
        "accent": "#4F46E5",
        "accent_soft": "#EEF2FF",
        "accent_2": "#059669",
        "accent_2_soft": "#ECFDF5",
        "code_bg": "#0F172A",
        "code_ink": "#F8FAFC",
        "caption_bg": "rgba(10, 10, 10, 0.88)",
        "caption_ink": "#FFFFFF",
        "mermaid_theme": "neutral",
        "pattern": "none",
        "font_display": "-apple-system, BlinkMacSystemFont, 'Inter', 'Segoe UI', sans-serif",
        "font_sans": "-apple-system, BlinkMacSystemFont, 'Inter', 'Segoe UI', sans-serif",
    },
}


def ensure_mermaid_js(cache_dir: Path) -> str | None:
    """Download and cache mermaid.min.js locally once so diagrams render offline."""
    asset = cache_dir / "assets" / "mermaid.min.js"
    if asset.exists() and asset.stat().st_size > 100_000:
        return asset.read_text(encoding="utf-8", errors="ignore")
    try:
        asset.parent.mkdir(parents=True, exist_ok=True)
        with httpx.Client(follow_redirects=True, timeout=30.0) as client:
            resp = client.get(MERMAID_CDN_URL)
            resp.raise_for_status()
            asset.write_text(resp.text, encoding="utf-8")
        return resp.text
    except Exception:
        return None


def _encode_image_data_uri(path: str | None) -> str | None:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    suffix = p.suffix.lower().lstrip(".") or "png"
    mime = "jpeg" if suffix in {"jpg", "jpeg"} else suffix
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:image/{mime};base64,{b64}"


SCENE_HTML_TEMPLATE = Template(
    r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  :root {
    --bg: {{ theme.bg }};
    --bg-alt: {{ theme.bg_alt }};
    --surface: {{ theme.surface }};
    --border: {{ theme.border }};
    --ink: {{ theme.ink }};
    --muted: {{ theme.muted }};
    --accent: {{ theme.accent }};
    --accent-soft: {{ theme.accent_soft }};
    --accent-2: {{ theme.accent_2 }};
    --accent-2-soft: {{ theme.accent_2_soft }};
    --code-bg: {{ theme.code_bg }};
    --code-ink: {{ theme.code_ink }};
    --caption-bg: {{ theme.caption_bg }};
    --caption-ink: {{ theme.caption_ink }};
    --font-display: {{ theme.font_display }};
    --font-sans: {{ theme.font_sans }};
  }
  html, body {
    width: {{ width }}px;
    height: {{ height }}px;
    overflow: hidden;
    background-color: var(--bg);
    background-image: {{ theme.pattern }};
    {% if theme_name == 'blueprint' %}background-size: 48px 48px;{% elif theme_name == 'whiteboard' %}background-size: 26px 26px;{% endif %}
    color: var(--ink);
    font-family: var(--font-sans);
    -webkit-font-smoothing: antialiased;
  }
  .stage {
    position: relative;
    width: 100%;
    height: 100%;
    display: flex;
    flex-direction: column;
    padding: {{ 56 if not is_vertical else 72 }}px {{ 76 if not is_vertical else 60 }}px {{ 136 if show_caption else 76 }}px;
  }
  .topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: {{ 30 if not is_vertical else 36 }}px;
    font-size: 20px;
    color: var(--muted);
    letter-spacing: 0.04em;
  }
  .brand-pill {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    font-weight: 600;
    text-transform: uppercase;
    font-size: 16px;
    letter-spacing: 0.12em;
    color: var(--accent);
  }
  .brand-dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: var(--accent);
  }
  .meta-right {
    display: flex;
    align-items: center;
    gap: 16px;
  }
  .speaker-pill {
    display: inline-flex;
    align-items: center;
    gap: 9px;
    padding: 7px 16px;
    border-radius: 999px;
    background: var(--accent-soft);
    color: var(--accent);
    font-weight: 600;
    font-size: 17px;
    letter-spacing: 0.02em;
  }
  .speaker-pill.speaker-b {
    background: var(--accent-2-soft);
    color: var(--accent-2);
  }
  .scene-counter {
    font-variant-numeric: tabular-nums;
    font-size: 17px;
    color: var(--muted);
  }
  .body {
    flex: 1;
    display: flex;
    flex-direction: column;
    justify-content: center;
    min-height: 0;
  }
  .eyebrow {
    font-size: 18px;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 14px;
  }
  h1.title-hero {
    font-family: var(--font-display);
    font-size: {{ 76 if not is_vertical else 68 }}px;
    line-height: 1.08;
    font-weight: 700;
    letter-spacing: -0.025em;
    max-width: 92%;
    margin-bottom: 26px;
  }
  h2.heading {
    font-family: var(--font-display);
    font-size: {{ 50 if not is_vertical else 48 }}px;
    line-height: 1.15;
    font-weight: 700;
    letter-spacing: -0.02em;
    margin-bottom: 14px;
  }
  .subheading {
    font-size: {{ 26 if not is_vertical else 28 }}px;
    line-height: 1.45;
    color: var(--muted);
    max-width: 85%;
    margin-bottom: 34px;
  }
  /* Progressive reveal states */
  .rev {
    transition: opacity 0.2s ease;
  }
  .rev.dim {
    opacity: 0.24;
  }
  .rev.hidden {
    opacity: 0.12;
    filter: grayscale(0.4);
  }
  .rev.active {
    border-color: var(--accent) !important;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.08);
  }

  /* Title Layout */
  .title-wrap {
    display: flex;
    flex-direction: column;
    justify-content: center;
    height: 100%;
  }
  .title-rule {
    width: 96px;
    height: 6px;
    border-radius: 99px;
    background: var(--accent);
    margin-bottom: 32px;
  }
  .title-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    margin-top: 28px;
  }
  .chip {
    padding: 10px 18px;
    border-radius: 10px;
    background: var(--surface);
    border: 1.5px solid var(--border);
    font-size: 20px;
    color: var(--ink);
    font-weight: 500;
  }

  /* Concept / Summary Layout */
  .concept-grid {
    display: grid;
    grid-template-columns: {% if has_image and not is_vertical %}1.15fr 0.85fr{% else %}1fr{% endif %};
    gap: 40px;
    align-items: center;
    margin-top: 12px;
  }
  .bullet-list {
    display: flex;
    flex-direction: column;
    gap: 20px;
  }
  .bullet-card {
    display: flex;
    align-items: flex-start;
    gap: 20px;
    padding: 24px 28px;
    background: var(--surface);
    border: 2px solid var(--border);
    border-radius: 18px;
    font-size: {{ 27 if not is_vertical else 28 }}px;
    line-height: 1.4;
  }
  .bullet-num {
    flex-shrink: 0;
    width: 40px;
    height: 40px;
    border-radius: 12px;
    background: var(--accent-soft);
    color: var(--accent);
    font-weight: 700;
    font-size: 20px;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .art-frame {
    border-radius: 22px;
    overflow: hidden;
    border: 2px solid var(--border);
    background: var(--bg-alt);
    box-shadow: 0 20px 44px rgba(0, 0, 0, 0.12);
  }
  .art-frame img {
    display: block;
    width: 100%;
    height: auto;
    object-fit: cover;
  }

  /* Diagram Layout */
  .diagram-layout {
    display: grid;
    grid-template-columns: {% if scene.visual.callouts and not is_vertical %}1.45fr 0.75fr{% else %}1fr{% endif %};
    gap: 32px;
    align-items: stretch;
    flex: 1;
    min-height: 0;
  }
  .mermaid-box {
    background: var(--surface);
    border: 2px solid var(--border);
    border-radius: 20px;
    padding: 32px;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    min-height: 440px;
    width: 100%;
  }
  .mermaid-box .mermaid {
    width: 100%;
    height: 100%;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .mermaid-box svg {
    width: 100% !important;
    max-width: 100% !important;
    max-height: {{ 520 if not is_vertical else 660 }}px !important;
    height: auto !important;
  }
  .mermaid-fallback {
    font-family: ui-monospace, 'SFMono-Regular', Menlo, monospace;
    font-size: 20px;
    line-height: 1.5;
    white-space: pre-wrap;
    color: var(--ink);
  }
  .callout-stack {
    display: flex;
    flex-direction: column;
    justify-content: center;
    gap: 16px;
  }
  .callout-card {
    padding: 20px 22px;
    background: var(--surface);
    border: 2px solid var(--border);
    border-left: 6px solid var(--accent);
    border-radius: 14px;
    font-size: 22px;
    line-height: 1.4;
  }

  /* Comparison Layout */
  .compare-grid {
    display: grid;
    grid-template-columns: {{ '1fr 1fr' if not is_vertical else '1fr' }};
    gap: 32px;
    margin-top: 12px;
  }
  .compare-col {
    background: var(--surface);
    border: 2px solid var(--border);
    border-radius: 22px;
    padding: 34px;
    display: flex;
    flex-direction: column;
    gap: 18px;
  }
  .compare-col.right-col {
    border-color: var(--accent-2);
  }
  .col-tag {
    display: inline-block;
    align-self: flex-start;
    padding: 6px 14px;
    border-radius: 999px;
    font-size: 15px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    background: var(--accent-soft);
    color: var(--accent);
  }
  .compare-col.right-col .col-tag {
    background: var(--accent-2-soft);
    color: var(--accent-2);
  }
  .col-title {
    font-family: var(--font-display);
    font-size: 34px;
    font-weight: 700;
  }
  .col-list {
    list-style: none;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .col-list li {
    font-size: 24px;
    line-height: 1.4;
    padding-left: 26px;
    position: relative;
  }
  .col-list li::before {
    content: "";
    position: absolute;
    left: 0;
    top: 13px;
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: var(--accent);
  }
  .compare-col.right-col .col-list li::before {
    background: var(--accent-2);
  }

  /* Steps Layout */
  .steps-grid {
    display: grid;
    grid-template-columns: {% if not is_vertical and scene.visual.steps|length <= 4 %}repeat({{ scene.visual.steps|length }}, 1fr){% else %}1fr{% endif %};
    gap: 22px;
    margin-top: 18px;
  }
  .step-card {
    background: var(--surface);
    border: 2px solid var(--border);
    border-radius: 20px;
    padding: 28px 26px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .step-badge {
    width: 44px;
    height: 44px;
    border-radius: 12px;
    background: var(--accent);
    color: #FFFFFF;
    font-weight: 800;
    font-size: 21px;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .step-label {
    font-size: 26px;
    font-weight: 700;
    line-height: 1.25;
  }
  .step-detail {
    font-size: 21px;
    line-height: 1.45;
    color: var(--muted);
  }

  /* Code Walk Layout */
  .code-frame {
    background: var(--code-bg);
    color: var(--code-ink);
    border-radius: 20px;
    padding: 28px 32px;
    font-family: ui-monospace, 'SFMono-Regular', 'JetBrains Mono', Menlo, monospace;
    font-size: {{ 22 if not is_vertical else 21 }}px;
    line-height: 1.55;
    overflow: hidden;
    border: 2px solid var(--border);
    margin-top: 8px;
  }
  .code-line {
    display: flex;
    gap: 22px;
    padding: 3px 12px;
    border-radius: 8px;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .code-line.hl {
    background: rgba(56, 189, 248, 0.22);
    border-left: 4px solid var(--accent);
  }
  .ln {
    color: #64748B;
    min-width: 34px;
    text-align: right;
    user-select: none;
  }

  /* Stat / Quote Callout */
  .stat-card {
    background: var(--surface);
    border: 2px solid var(--border);
    border-radius: 26px;
    padding: 52px 56px;
    display: flex;
    flex-direction: column;
    gap: 20px;
    max-width: 92%;
  }
  .stat-big {
    font-family: var(--font-display);
    font-size: {{ 96 if not is_vertical else 82 }}px;
    font-weight: 800;
    line-height: 1.02;
    color: var(--accent);
    letter-spacing: -0.03em;
  }
  .stat-label {
    font-size: 32px;
    line-height: 1.35;
    font-weight: 600;
  }
  .quote-text {
    font-family: var(--font-display);
    font-size: {{ 40 if not is_vertical else 36 }}px;
    line-height: 1.35;
    font-style: italic;
    border-left: 6px solid var(--accent);
    padding-left: 28px;
  }
  .quote-attr {
    font-size: 22px;
    color: var(--muted);
    padding-left: 34px;
  }

  /* Footer progress bar + citations + caption */
  .citation-bar {
    position: absolute;
    left: {{ 76 if not is_vertical else 60 }}px;
    right: {{ 76 if not is_vertical else 60 }}px;
    bottom: {{ 26 if not show_caption else 112 }}px;
    display: flex;
    justify-content: space-between;
    font-size: 16px;
    color: var(--muted);
  }
  .caption-wrap {
    position: absolute;
    left: {{ 86 if not is_vertical else 44 }}px;
    right: {{ 86 if not is_vertical else 44 }}px;
    bottom: 24px;
    display: flex;
    justify-content: center;
  }
  .caption-box {
    background: var(--caption-bg);
    color: var(--caption-ink);
    padding: 14px 28px;
    border-radius: 14px;
    font-size: {{ 25 if not is_vertical else 27 }}px;
    line-height: 1.38;
    font-weight: 500;
    text-align: center;
    max-width: 92%;
    box-shadow: 0 10px 30px rgba(0,0,0,0.22);
  }
  .progress-track {
    position: absolute;
    left: 0;
    right: 0;
    bottom: 0;
    height: 7px;
    background: var(--border);
  }
  .progress-fill {
    height: 100%;
    width: {{ progress_pct }}%;
    background: var(--accent);
  }
</style>
{% if scene.type == 'diagram' and scene.visual.mermaid and mermaid_js %}
<script>{{ mermaid_js }}</script>
{% endif %}
</head>
<body>
<div class="stage">
  <div class="topbar">
    <div class="brand-pill">
      <span class="brand-dot"></span>
      <span>{{ storyboard_title }}</span>
    </div>
    <div class="meta-right">
      {% if speaker_label %}
      <span class="speaker-pill {% if speaker_key == 'host_b' %}speaker-b{% endif %}">{{ speaker_label }}</span>
      {% endif %}
      <span class="scene-counter">{{ scene_num }} / {{ total_scenes }}</span>
    </div>
  </div>

  <div class="body">
    {% if scene.type == 'title' %}
      <div class="title-wrap">
        <div class="title-rule"></div>
        {% if scene.eyebrow %}<div class="eyebrow">{{ scene.eyebrow }}</div>{% endif %}
        <h1 class="title-hero">{{ scene.heading }}</h1>
        {% if scene.subheading %}<p class="subheading">{{ scene.subheading }}</p>{% endif %}
        {% if scene.visual.bullets %}
        <div class="title-badges">
          {% for b in scene.visual.bullets %}
            <span class="chip rev {% if loop.index > reveal %}hidden{% elif loop.index == reveal %}active{% endif %}">{{ b }}</span>
          {% endfor %}
        </div>
        {% endif %}
      </div>

    {% elif scene.type == 'diagram' %}
      {% if scene.eyebrow %}<div class="eyebrow">{{ scene.eyebrow }}</div>{% endif %}
      <h2 class="heading">{{ scene.heading }}</h2>
      {% if scene.subheading %}<p class="subheading">{{ scene.subheading }}</p>{% endif %}
      <div class="diagram-layout">
        <div class="mermaid-box">
          {% if scene.visual.mermaid %}
            <div class="mermaid" id="mmd-diagram">{{ scene.visual.mermaid }}</div>
          {% endif %}
        </div>
        {% if scene.visual.callouts %}
        <div class="callout-stack">
          {% for c in scene.visual.callouts %}
            <div class="callout-card rev {% if loop.index > reveal %}hidden{% elif loop.index == reveal %}active{% endif %}">{{ c }}</div>
          {% endfor %}
        </div>
        {% endif %}
      </div>

    {% elif scene.type == 'comparison' %}
      {% if scene.eyebrow %}<div class="eyebrow">{{ scene.eyebrow }}</div>{% endif %}
      <h2 class="heading">{{ scene.heading }}</h2>
      {% if scene.subheading %}<p class="subheading">{{ scene.subheading }}</p>{% endif %}
      <div class="compare-grid">
        {% if scene.visual.left %}
        <div class="compare-col rev {% if reveal == 1 %}active{% endif %}">
          {% if scene.visual.left.tag %}<span class="col-tag">{{ scene.visual.left.tag }}</span>{% endif %}
          <div class="col-title">{{ scene.visual.left.title }}</div>
          <ul class="col-list">
            {% for pt in scene.visual.left.points %}<li>{{ pt }}</li>{% endfor %}
          </ul>
        </div>
        {% endif %}
        {% if scene.visual.right %}
        <div class="compare-col right-col rev {% if reveal < 2 %}dim{% else %}active{% endif %}">
          {% if scene.visual.right.tag %}<span class="col-tag">{{ scene.visual.right.tag }}</span>{% endif %}
          <div class="col-title">{{ scene.visual.right.title }}</div>
          <ul class="col-list">
            {% for pt in scene.visual.right.points %}<li>{{ pt }}</li>{% endfor %}
          </ul>
        </div>
        {% endif %}
      </div>

    {% elif scene.type == 'steps' %}
      {% if scene.eyebrow %}<div class="eyebrow">{{ scene.eyebrow }}</div>{% endif %}
      <h2 class="heading">{{ scene.heading }}</h2>
      {% if scene.subheading %}<p class="subheading">{{ scene.subheading }}</p>{% endif %}
      <div class="steps-grid">
        {% for st in scene.visual.steps %}
        <div class="step-card rev {% if loop.index > reveal %}hidden{% elif loop.index == reveal %}active{% endif %}">
          <div class="step-badge">{{ loop.index }}</div>
          <div class="step-label">{{ st.label }}</div>
          {% if st.detail %}<div class="step-detail">{{ st.detail }}</div>{% endif %}
        </div>
        {% endfor %}
      </div>

    {% elif scene.type == 'code_walk' %}
      {% if scene.eyebrow %}<div class="eyebrow">{{ scene.eyebrow }}</div>{% endif %}
      <h2 class="heading">{{ scene.heading }}</h2>
      {% if scene.subheading %}<p class="subheading">{{ scene.subheading }}</p>{% endif %}
      <div class="code-frame">
        {% for line in code_lines %}
          <div class="code-line {% if loop.index in scene.visual.highlight_lines %}hl{% endif %}">
            <span class="ln">{{ loop.index }}</span><span>{{ line }}</span>
          </div>
        {% endfor %}
      </div>

    {% elif scene.type == 'stat_callout' %}
      {% if scene.eyebrow %}<div class="eyebrow">{{ scene.eyebrow }}</div>{% endif %}
      <h2 class="heading">{{ scene.heading }}</h2>
      <div class="stat-card">
        {% if scene.visual.stat_value %}<div class="stat-big">{{ scene.visual.stat_value }}</div>{% endif %}
        {% if scene.visual.stat_label %}<div class="stat-label">{{ scene.visual.stat_label }}</div>{% endif %}
        {% if scene.visual.quote %}<div class="quote-text">"{{ scene.visual.quote }}"</div>{% endif %}
        {% if scene.visual.quote_attribution %}<div class="quote-attr">— {{ scene.visual.quote_attribution }}</div>{% endif %}
      </div>

    {% else %}
      {# concept / summary #}
      {% if scene.eyebrow %}<div class="eyebrow">{{ scene.eyebrow }}</div>{% endif %}
      <h2 class="heading">{{ scene.heading }}</h2>
      {% if scene.subheading %}<p class="subheading">{{ scene.subheading }}</p>{% endif %}
      <div class="concept-grid">
        <div class="bullet-list">
          {% for b in scene.visual.bullets %}
          <div class="bullet-card rev {% if loop.index > reveal %}hidden{% elif loop.index == reveal %}active{% endif %}">
            <div class="bullet-num">{{ loop.index }}</div>
            <div>{{ b }}</div>
          </div>
          {% endfor %}
        </div>
        {% if image_data_uri %}
        <div class="art-frame">
          <img src="{{ image_data_uri }}" alt="Scene illustration" />
        </div>
        {% endif %}
      </div>
    {% endif %}
  </div>

  {% if scene.citations %}
  <div class="citation-bar">
    <span>Source: {{ scene.citations | join(' · ') }}</span>
  </div>
  {% endif %}

  {% if show_caption and caption_text %}
  <div class="caption-wrap">
    <div class="caption-box">{{ caption_text }}</div>
  </div>
  {% endif %}

  <div class="progress-track">
    <div class="progress-fill"></div>
  </div>
</div>

{% if scene.type == 'diagram' and scene.visual.mermaid %}
<script>
window.__renderDone = false;
(async () => {
  try {
    if (window.mermaid) {
      mermaid.initialize({
        startOnLoad: false,
        theme: {{ theme.mermaid_theme | tojson }},
        securityLevel: 'loose',
        fontFamily: {{ theme.font_sans | tojson }},
        themeVariables: {
          primaryColor: {{ theme.accent_soft | tojson }},
          primaryTextColor: {{ theme.ink | tojson }},
          primaryBorderColor: {{ theme.accent | tojson }},
          lineColor: {{ theme.muted | tojson }},
          secondaryColor: {{ theme.bg_alt | tojson }},
          tertiaryColor: {{ theme.surface | tojson }},
          fontSize: '20px'
        },
        flowchart: { curve: 'basis', padding: 20, nodeSpacing: 44, rankSpacing: 52, useMaxWidth: false }
      });
      await mermaid.run({ querySelector: '.mermaid' });
      const svg = document.querySelector('#mmd-diagram svg');
      if (svg) {
        svg.removeAttribute('style');
        svg.setAttribute('width', '100%');
        svg.setAttribute('height', '100%');
        svg.setAttribute('preserveAspectRatio', 'xMidYMid meet');
      }
    }
  } catch (e) {
    const el = document.getElementById('mmd-diagram');
    if (el) {
      el.className = 'mermaid-fallback';
    }
  } finally {
    window.__renderDone = true;
  }
})();
</script>
{% else %}
<script>window.__renderDone = true;</script>
{% endif %}
</body>
</html>
"""
)


def render_scene_html(
    storyboard: VideoStoryboard,
    scene: VideoScene,
    scene_index: int,
    reveal: int,
    width: int,
    height: int,
    speaker_key: str = "narrator",
    caption_text: str = "",
    show_caption: bool = True,
    mermaid_js: str | None = None,
) -> str:
    theme_name = storyboard.theme if storyboard.theme in THEMES else "editorial"
    theme = THEMES[theme_name]
    total_scenes = len(storyboard.scenes)
    progress_pct = round(((scene_index + 1) / max(1, total_scenes)) * 100, 1)
    speaker_label = storyboard.hosts.get(speaker_key, "")
    if speaker_key == "narrator" and len(storyboard.hosts) <= 1:
        speaker_label = ""

    image_data_uri = _encode_image_data_uri(scene.visual.image_path)
    code_lines = (scene.visual.code or "").splitlines() if scene.visual.code else []

    return SCENE_HTML_TEMPLATE.render(
        storyboard_title=storyboard.title,
        scene=scene,
        scene_num=scene_index + 1,
        total_scenes=total_scenes,
        progress_pct=progress_pct,
        reveal=reveal,
        width=width,
        height=height,
        is_vertical=height > width,
        theme=theme,
        theme_name=theme_name,
        speaker_key=speaker_key,
        speaker_label=speaker_label,
        caption_text=caption_text,
        show_caption=show_caption,
        image_data_uri=image_data_uri,
        has_image=bool(image_data_uri),
        code_lines=code_lines,
        mermaid_js=mermaid_js,
    )


def _launch_chromium(pw):
    """Launch Playwright's bundled Chromium, falling back to system Chrome/Edge if not yet downloaded."""
    last_err: Exception | None = None
    for kwargs in (
        {"headless": True},
        {"headless": True, "channel": "chrome"},
        {"headless": True, "channel": "msedge"},
    ):
        try:
            return pw.chromium.launch(**kwargs)
        except Exception as exc:
            last_err = exc
    raise RuntimeError(
        "No Chromium/Chrome browser available for Playwright. "
        "Run `learnllm setup` or `playwright install chromium`."
    ) from last_err


def render_frames_with_playwright(
    frame_jobs: list[tuple[str, Path]],
    width: int,
    height: int,
    progress_cb: Callable[[str], None] | None = None,
) -> None:
    """Render a batch of HTML strings to PNG files using one headless Chromium instance."""
    from playwright.sync_api import sync_playwright

    total = len(frame_jobs)
    with sync_playwright() as pw:
        browser = _launch_chromium(pw)
        try:
            page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=1)
            for idx, (html_doc, out_png) in enumerate(frame_jobs, start=1):
                if progress_cb:
                    progress_cb(f"Rendering visual frame {idx}/{total}...")
                out_png.parent.mkdir(parents=True, exist_ok=True)
                page.set_content(html_doc, wait_until="load")
                try:
                    page.wait_for_function("window.__renderDone === true", timeout=8000)
                except Exception:
                    pass
                page.screenshot(path=str(out_png), type="png")
        finally:
            browser.close()


def export_interactive_deck(
    storyboard: VideoStoryboard,
    output_html: Path,
    mermaid_js: str | None = None,
) -> Path:
    """Export a standalone browser-clickable HTML slide deck with keyboard arrow navigation."""
    slides_srcdoc: list[str] = []
    for idx, scene in enumerate(storyboard.scenes):
        max_reveal = max((b.reveal for b in scene.beats), default=99)
        max_reveal = max(max_reveal, len(scene.visual.bullets), len(scene.visual.steps), len(scene.visual.callouts), 2)
        notes = " ".join(b.text for b in scene.beats)
        frame_html = render_scene_html(
            storyboard=storyboard,
            scene=scene,
            scene_index=idx,
            reveal=max_reveal,
            width=1920,
            height=1080,
            speaker_key=scene.beats[0].speaker,
            caption_text="",
            show_caption=False,
            mermaid_js=mermaid_js,
        )
        slides_srcdoc.append(json.dumps({"html": frame_html, "notes": notes, "heading": scene.heading}))

    deck = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(storyboard.title)} — Interactive Deck</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: #111317; color: #F1F5F9; font-family: -apple-system, BlinkMacSystemFont, 'Inter', sans-serif; height: 100vh; display: flex; flex-direction: column; }}
  .viewport {{ flex: 1; display: flex; align-items: center; justify-content: center; padding: 20px; overflow: hidden; }}
  .frame-shell {{ width: min(92vw, calc((100vh - 140px) * 16 / 9)); aspect-ratio: 16 / 9; position: relative; border-radius: 12px; overflow: hidden; box-shadow: 0 24px 64px rgba(0,0,0,0.55); background: #000; }}
  iframe {{ width: 1920px; height: 1080px; border: 0; transform-origin: 0 0; }}
  .controls {{ height: 96px; padding: 12px 28px; background: #181B22; border-top: 1px solid #2A303D; display: flex; align-items: center; justify-content: space-between; gap: 24px; }}
  .btns {{ display: flex; gap: 10px; align-items: center; }}
  button {{ background: #262B36; color: #F8FAFC; border: 1px solid #3B4252; border-radius: 8px; padding: 8px 16px; font-size: 14px; cursor: pointer; }}
  button:hover {{ background: #333A48; }}
  .notes {{ flex: 1; font-size: 14px; line-height: 1.45; color: #CBD5E1; max-height: 70px; overflow-y: auto; }}
</style>
</head>
<body>
<div class="viewport">
  <div class="frame-shell" id="shell"><iframe id="slide-frame"></iframe></div>
</div>
<div class="controls">
  <div class="btns">
    <button id="prev">Prev</button>
    <span id="counter">1 / {len(storyboard.scenes)}</span>
    <button id="next">Next</button>
  </div>
  <div class="notes" id="notes"></div>
</div>
<script>
const slides = [{",".join(slides_srcdoc)}];
let idx = 0;
const frame = document.getElementById('slide-frame');
const shell = document.getElementById('shell');
const counter = document.getElementById('counter');
const notes = document.getElementById('notes');
function rescale() {{
  const s = shell.clientWidth / 1920;
  frame.style.transform = `scale(${{s}})`;
}}
function show(i) {{
  idx = Math.max(0, Math.min(slides.length - 1, i));
  frame.srcdoc = slides[idx].html;
  counter.textContent = `${{idx + 1}} / ${{slides.length}}`;
  notes.textContent = slides[idx].notes;
  rescale();
}}
document.getElementById('prev').onclick = () => show(idx - 1);
document.getElementById('next').onclick = () => show(idx + 1);
window.addEventListener('keydown', (e) => {{
  if (e.key === 'ArrowRight' || e.key === ' ') show(idx + 1);
  if (e.key === 'ArrowLeft') show(idx - 1);
}});
window.addEventListener('resize', rescale);
show(0);
</script>
</body>
</html>
"""
    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_html.write_text(deck, encoding="utf-8")
    return output_html
