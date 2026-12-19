"""Storyboard schema and LLM storyboard generator for beat-synchronized Video Overviews."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, Field

from learnllm.grounding.engine import GroundingPack
from learnllm.llm.client import LLMClient

SceneType = Literal[
    "title",
    "concept",
    "diagram",
    "comparison",
    "steps",
    "code_walk",
    "stat_callout",
    "summary",
]
VideoFormat = Literal["explainer", "brief", "short"]
VideoTheme = Literal["editorial", "blueprint", "whiteboard", "minimal"]


class NarrationBeat(BaseModel):
    speaker: Literal["host_a", "host_b", "narrator"] = "narrator"
    text: str
    reveal: int = Field(default=1, ge=1, le=12, description="Progressive reveal step (1..N) shown during this beat.")
    pause_after_ms: int = Field(default=260, ge=0, le=2000)


class ComparisonColumn(BaseModel):
    title: str
    tag: str = ""
    points: list[str] = Field(default_factory=list)


class StepItem(BaseModel):
    label: str
    detail: str = ""


class SceneVisual(BaseModel):
    bullets: list[str] = Field(default_factory=list)
    mermaid: str | None = None
    callouts: list[str] = Field(default_factory=list)
    left: ComparisonColumn | None = None
    right: ComparisonColumn | None = None
    steps: list[StepItem] = Field(default_factory=list)
    code: str | None = None
    language: str = ""
    highlight_lines: list[int] = Field(default_factory=list)
    stat_value: str | None = None
    stat_label: str | None = None
    quote: str | None = None
    quote_attribution: str | None = None
    image_prompt: str | None = None
    image_path: str | None = None


class VideoScene(BaseModel):
    id: str
    type: SceneType
    eyebrow: str = ""
    heading: str
    subheading: str = ""
    visual: SceneVisual = Field(default_factory=SceneVisual)
    beats: list[NarrationBeat] = Field(min_length=1)
    citations: list[str] = Field(default_factory=list)


class VideoStoryboard(BaseModel):
    title: str
    subtitle: str = ""
    format: VideoFormat = "explainer"
    theme: VideoTheme = "editorial"
    hosts: dict[str, str] = Field(
        default_factory=lambda: {"host_a": "Maya", "host_b": "Sam", "narrator": "Narrator"}
    )
    scenes: list[VideoScene] = Field(min_length=1)


VIDEO_LENGTH_TARGETS = {
    "short": {"scenes": "4 to 5", "beats_per_scene": "1 to 2", "words": "220 to 350"},
    "medium": {"scenes": "7 to 10", "beats_per_scene": "2 to 3", "words": "650 to 950"},
    "deep": {"scenes": "12 to 16", "beats_per_scene": "2 to 4", "words": "1300 to 1900"},
}


async def generate_storyboard(
    pack: GroundingPack,
    llm: LLMClient,
    format: VideoFormat = "explainer",
    style: VideoTheme = "editorial",
    length: Literal["short", "medium", "deep"] = "medium",
    audience: str | None = None,
    speakers: Literal[1, 2] = 2,
    progress_cb: Callable[[str], None] | None = None,
) -> VideoStoryboard:
    if format == "short":
        targets = {"scenes": "4 to 5", "beats_per_scene": "1 to 2", "words": "140 to 190"}
    elif format == "brief":
        targets = {"scenes": "5 to 6", "beats_per_scene": "2", "words": "350 to 500"}
    else:
        targets = VIDEO_LENGTH_TARGETS[length]

    focus_note = (
        f"Focus strictly on: {pack.focus}"
        if pack.focus
        else "Cover the entire source coherently, prioritizing key mechanisms, decisions, and concrete examples."
    )
    audience_note = f"Target audience: {audience}." if audience else "Target audience: curious technical practitioner."
    speaker_rule = (
        "Use speaker='narrator' on every beat."
        if speakers == 1
        else "Use two engaging speakers alternating naturally between speaker='host_a' (Maya) and speaker='host_b' (Sam)."
    )

    if progress_cb:
        progress_cb("Designing beat-synchronized video storyboard...")

    storyboard = await llm.generate_json(
        system=(
            "You are a visual explainer director building a NotebookLM-style narrated Video Overview storyboard.\n"
            "Rules:\n"
            "- Ground every claim, diagram, number, and comparison strictly in the provided source material.\n"
            "- Start with a `title` scene and finish with a `summary` scene.\n"
            "- Vary scene types across the video (`concept`, `diagram`, `comparison`, `steps`, `stat_callout`, `code_walk`) "
            "so the viewer never sees three identical bullet slides in a row.\n"
            "- Keep on-screen text crisp and scannable (short phrases, max 4 bullets or 4 steps per scene). "
            "Put the detailed explanation in the spoken `beats`, NOT crammed onto the slide.\n"
            "- Use `beat.reveal` (1, 2, 3, ...) to progressively reveal bullets, steps, or diagram callouts in sync with what is being spoken.\n"
            "- For `diagram` scenes, write simple, valid Mermaid syntax (`flowchart LR`, `flowchart TD`, or `sequenceDiagram`), "
            "quoting node labels that contain parentheses or special characters (e.g. `A[\"Hold (NGN)\"]`).\n"
            "- Write spoken `beats` for the ear (plain words, no markdown symbols, no cliché buzzwords like 'seamless' or 'delve into').\n"
            f"- {speaker_rule}"
        ),
        user=(
            f"Build a `{format}` video storyboard (~{targets['scenes']} scenes, {targets['beats_per_scene']} beats per scene, "
            f"~{targets['words']} spoken words total) using theme `{style}`.\n"
            f"{focus_note}\n{audience_note}\n\n"
            f"SOURCE MATERIAL:\n{pack.combined_text}"
        ),
        schema=VideoStoryboard,
        temperature=0.4,
    )
    storyboard.format = format
    storyboard.theme = style
    return storyboard
