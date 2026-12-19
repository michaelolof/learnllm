"""Generate grounded study artifacts (briefing doc, FAQ, quiz, mind map)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from learnllm.grounding.engine import GroundingPack
from learnllm.llm.client import LLMClient


class StudyPackResult(BaseModel):
    title: str
    kind: Literal["briefing", "faq", "quiz", "mindmap"]
    output_path: str
    content: str


KIND_PROMPTS = {
    "briefing": (
        "Write a crisp, executive technical briefing document in Markdown with:\n"
        "1. Executive summary (3-4 sentences)\n"
        "2. Core decisions & mechanisms (bulleted with concrete evidence)\n"
        "3. Trade-offs, costs, and open gaps\n"
        "4. Key glossary terms\n"
        "Cite sources inline where helpful."
    ),
    "faq": (
        "Write a comprehensive FAQ in Markdown (8-12 sharp questions a practitioner would actually ask, "
        "with direct, evidence-backed answers)."
    ),
    "quiz": (
        "Write a self-check study quiz in Markdown with 8 scenario-based multiple-choice or short-answer questions "
        "followed by a collapsible/separate Answer Key with brief explanations grounded in the source."
    ),
    "mindmap": (
        "Produce a clean Markdown document containing a valid Mermaid `mindmap` fenced code block "
        "(using clean indentation and plain labels without special unquoted characters) plus a concise key-concepts breakdown."
    ),
}


def _slugify(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")[:60] or "study"


async def generate_study_pack(
    pack: GroundingPack,
    llm: LLMClient,
    kind: Literal["briefing", "faq", "quiz", "mindmap"] = "briefing",
    audience: str | None = None,
    output_dir: Path | None = None,
) -> StudyPackResult:
    focus_line = f"Focus specifically on: {pack.focus}" if pack.focus else "Cover the material as a whole."
    audience_line = f"Target audience: {audience}" if audience else ""

    content = await llm.generate_text(
        system=(
            "You create clear, accurate, evidence-grounded study materials from source documents. "
            "Never invent claims not supported by the source."
        ),
        user=f"{KIND_PROMPTS[kind]}\n\n{focus_line}\n{audience_line}\n\nSOURCE MATERIAL:\n{pack.combined_text}",
        temperature=0.3,
    )

    out_root = (output_dir or Path.home() / ".learnllm" / "outputs").expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    slug = _slugify(pack.title)
    out_path = out_root / f"{slug}-{kind}.md"
    out_path.write_text(content.strip() + "\n", encoding="utf-8")

    return StudyPackResult(
        title=pack.title,
        kind=kind,
        output_path=str(out_path),
        content=content.strip(),
    )
