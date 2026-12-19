"""Grounding engine: turns local sources/notebooks into a cited Evidence Pack."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field

from learnllm.ingest.extractors import ExtractedSource, extract_sources
from learnllm.ingest.store import NotebookStore
from learnllm.llm.client import LLMClient


class EvidenceItem(BaseModel):
    citation: str
    source_title: str
    section: str
    text: str


class GroundingPack(BaseModel):
    mode: Literal["whole", "focus"]
    focus: str | None = None
    title: str
    source_titles: list[str] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    combined_text: str
    total_source_chars: int
    used_map_reduce: bool = False
    truncated: bool = False


class GroundingEngine:
    def __init__(self, store: NotebookStore, default_char_budget: int = 60_000) -> None:
        self.store = store
        self.default_char_budget = default_char_budget

    def _resolve_sources(
        self,
        sources: Sequence[str] | None = None,
        notebook_id: str | None = None,
        raw_text: str | None = None,
    ) -> tuple[str, list[tuple[str, str, str, str]]]:
        """Returns (collection_title, [(source_id, title, origin, full_text), ...])."""
        resolved: list[tuple[str, str, str, str]] = []
        title = "Untitled Sources"

        if notebook_id:
            nb = self.store.get_notebook(notebook_id)
            if not nb:
                raise KeyError(f"Notebook not found: {notebook_id}")
            title = nb.title
            for rec, full_text in self.store.get_notebook_sources(notebook_id):
                resolved.append((rec.id, rec.title, rec.origin, full_text))

        if sources or (raw_text and raw_text.strip()):
            extracted: list[ExtractedSource] = extract_sources(list(sources or []), raw_text=raw_text)
            for item in extracted:
                rec = self.store.upsert_source(item)
                resolved.append((rec.id, rec.title, rec.origin, item.text))
            if not notebook_id:
                title = extracted[0].title if len(extracted) == 1 else f"{extracted[0].title} (+{len(extracted) - 1} more)"

        if not resolved:
            raise ValueError("Provide at least one of `sources`, `notebook_id`, or `raw_text`.")
        return title, resolved

    async def prepare(
        self,
        sources: Sequence[str] | None = None,
        notebook_id: str | None = None,
        raw_text: str | None = None,
        mode: Literal["whole", "focus"] = "whole",
        focus: str | None = None,
        char_budget: int | None = None,
        llm: LLMClient | None = None,
    ) -> GroundingPack:
        budget = char_budget or self.default_char_budget
        if focus and mode == "whole":
            # Respect explicit whole mode, but if caller gave focus with default mode via helper, keep focus guidance
            pass
        if mode == "focus" and not (focus and focus.strip()):
            raise ValueError("`focus` prompt is required when mode='focus'.")

        title, resolved = self._resolve_sources(sources=sources, notebook_id=notebook_id, raw_text=raw_text)
        source_ids = [r[0] for r in resolved]
        source_titles = [r[1] for r in resolved]
        total_chars = sum(len(r[3]) for r in resolved)

        if mode == "focus" and focus:
            matches = self.store.search_chunks(source_ids=source_ids, query=focus, top_k=14, expand_neighbors=1)
            evidence: list[EvidenceItem] = []
            parts: list[str] = []
            used_chars = 0
            truncated = False

            for m in matches:
                citation = f"{m.source_title} :: {m.section_title}"
                block = f"### [{citation}]\n{m.text}"
                if used_chars + len(block) > budget and evidence:
                    truncated = True
                    break
                evidence.append(
                    EvidenceItem(
                        citation=citation,
                        source_title=m.source_title,
                        section=m.section_title,
                        text=m.text,
                    )
                )
                parts.append(block)
                used_chars += len(block) + 2

            return GroundingPack(
                mode="focus",
                focus=focus,
                title=title,
                source_titles=source_titles,
                evidence=evidence,
                combined_text="\n\n".join(parts),
                total_source_chars=total_chars,
                used_map_reduce=False,
                truncated=truncated,
            )

        # mode == "whole"
        if total_chars <= budget:
            evidence = [
                EvidenceItem(
                    citation=src_title,
                    source_title=src_title,
                    section="Full Document",
                    text=full_text,
                )
                for _, src_title, _, full_text in resolved
            ]
            combined = "\n\n".join(f"# Source: {e.source_title}\n\n{e.text}" for e in evidence)
            return GroundingPack(
                mode="whole",
                focus=focus,
                title=title,
                source_titles=source_titles,
                evidence=evidence,
                combined_text=combined,
                total_source_chars=total_chars,
                used_map_reduce=False,
                truncated=False,
            )

        # Exceeds budget: map-reduce if an LLM is available, else proportional excerpting
        if llm is not None:
            per_source_target = max(1200, budget // max(1, len(resolved)))
            evidence = []
            for _, src_title, _, full_text in resolved:
                clipped = full_text[: max(budget, 80_000)]
                focus_note = f"\nPay special attention to: {focus}" if focus else ""
                summary = await llm.generate_text(
                    system=(
                        "You distill technical and non-fiction sources into dense, factual research briefs. "
                        "Preserve exact numbers, terminology, architectural decisions, trade-offs, and key examples. "
                        "Never invent facts not present in the source."
                    ),
                    user=(
                        f"Distill the following source titled '{src_title}' into roughly {per_source_target // 5} words "
                        f"with structured headings and concrete facts.{focus_note}\n\n{clipped}"
                    ),
                    temperature=0.2,
                )
                evidence.append(
                    EvidenceItem(
                        citation=f"{src_title} (distilled)",
                        source_title=src_title,
                        section="Distilled Overview",
                        text=summary.strip(),
                    )
                )
            combined = "\n\n".join(f"# Source: {e.source_title}\n\n{e.text}" for e in evidence)
            return GroundingPack(
                mode="whole",
                focus=focus,
                title=title,
                source_titles=source_titles,
                evidence=evidence,
                combined_text=combined,
                total_source_chars=total_chars,
                used_map_reduce=True,
                truncated=False,
            )

        # No LLM available: deterministic proportional slicing with clear truncation marker
        per_source_budget = max(1500, budget // max(1, len(resolved)))
        evidence = []
        for _, src_title, _, full_text in resolved:
            excerpt = full_text[:per_source_budget]
            if len(full_text) > per_source_budget:
                excerpt = excerpt.rstrip() + "\n\n[... truncated to fit budget; use mode='focus' to drill into specifics ...]"
            evidence.append(
                EvidenceItem(
                    citation=src_title,
                    source_title=src_title,
                    section="Excerpt",
                    text=excerpt,
                )
            )
        combined = "\n\n".join(f"# Source: {e.source_title}\n\n{e.text}" for e in evidence)
        return GroundingPack(
            mode="whole",
            focus=focus,
            title=title,
            source_titles=source_titles,
            evidence=evidence,
            combined_text=combined,
            total_source_chars=total_chars,
            used_map_reduce=False,
            truncated=True,
        )
