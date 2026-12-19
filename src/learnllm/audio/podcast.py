"""Multi-speaker Audio Overview generator & renderer (compatible with Open Notebook's podcast-creator)."""

from __future__ import annotations

import re
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from learnllm.config import LearnLLMConfig
from learnllm.grounding.engine import GroundingPack
from learnllm.llm.client import LLMClient
from learnllm.tts.engine import TTSEngine, format_srt_timestamp, master_audio_clips, write_silence_wav


class OutlineSegment(BaseModel):
    heading: str
    goal: str
    key_facts: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)


class PodcastOutline(BaseModel):
    title: str
    subtitle: str = ""
    hook: str
    segments: list[OutlineSegment]


class DialogueTurn(BaseModel):
    speaker: Literal["host_a", "host_b", "narrator"] = "host_a"
    text: str
    pause_after_ms: int = Field(default=240, ge=0, le=2000)


class PodcastScript(BaseModel):
    title: str
    subtitle: str = ""
    format: Literal["deep_dive", "brief", "debate", "lecture"] = "deep_dive"
    hosts: dict[str, str] = Field(default_factory=lambda: {"host_a": "Maya", "host_b": "Sam"})
    turns: list[DialogueTurn]
    citations: list[str] = Field(default_factory=list)


class AudioOverviewResult(BaseModel):
    title: str
    audio_path: str
    transcript_path: str
    srt_path: str
    script_json_path: str
    duration_seconds: float
    turn_count: int
    format: str


LENGTH_TARGETS = {
    "short": {"segments": "3", "turns": "10 to 14", "words": "350 to 500"},
    "medium": {"segments": "4 to 5", "turns": "20 to 28", "words": "850 to 1200"},
    "deep": {"segments": "6 to 8", "turns": "36 to 50", "words": "1800 to 2600"},
}

FORMAT_GUIDANCE = {
    "deep_dive": (
        "Two knowledgeable hosts (host_a = Maya, host_b = Sam) having an engaging, candid, well-paced "
        "conversation. Maya introduces the arc and frames sharp questions; Sam unpacks mechanisms, "
        "concrete examples, and trade-offs, and they trade roles naturally. No cheesy radio clichés."
    ),
    "brief": (
        "Two hosts delivering a crisp, high-signal executive walkthrough. Every turn carries concrete facts "
        "or decisions with zero fluff."
    ),
    "debate": (
        "Two sharp hosts examining the source from contrasting angles—host_a champions the chosen design "
        "or thesis while host_b stress-tests its costs, edge cases, and trade-offs, grounded in the source."
    ),
    "lecture": (
        "A single clear, calm instructor (speaker = 'narrator') walking the listener through the material "
        "step-by-step from first principles with concrete examples."
    ),
}


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")
    return slug[:60] or "explainer"


class PodcastEngine:
    def __init__(self, config: LearnLLMConfig, tts: TTSEngine) -> None:
        self.config = config
        self.tts = tts

    async def generate_script(
        self,
        pack: GroundingPack,
        llm: LLMClient,
        format: Literal["deep_dive", "brief", "debate", "lecture"] = "deep_dive",
        length: Literal["short", "medium", "deep"] = "medium",
        audience: str | None = None,
        progress_cb: Callable[[str], None] | None = None,
    ) -> PodcastScript:
        targets = LENGTH_TARGETS[length]
        audience_note = f"Target audience: {audience}." if audience else "Target audience: smart, curious practitioner."
        focus_note = (
            f"Focus strictly on: {pack.focus}"
            if pack.focus
            else "Cover the source as a coherent whole, prioritizing the big decisions and mechanisms."
        )

        # Stage 1: Outline (mirrors Open Notebook's podcast-creator outline stage)
        if progress_cb:
            progress_cb("Drafting grounded podcast outline...")
        outline = await llm.generate_json(
            system=(
                "You are an expert audio producer creating a grounded episode outline strictly from the provided source material. "
                "Never invent facts, figures, or quotes not present in the source."
            ),
            user=(
                f"Create a {targets['segments']}-segment outline for a `{format}` audio overview.\n"
                f"{focus_note}\n{audience_note}\n\n"
                f"SOURCE MATERIAL:\n{pack.combined_text}"
            ),
            schema=PodcastOutline,
            temperature=0.3,
        )

        # Stage 2: Dialogue Transcript
        if progress_cb:
            progress_cb("Writing multi-speaker dialogue transcript...")
        speakers_rule = (
            "Use speaker='narrator' for every turn."
            if format == "lecture"
            else "Alternate naturally between speaker='host_a' and speaker='host_b'. Keep each turn 1 to 4 sentences so it sounds alive."
        )

        script = await llm.generate_json(
            system=(
                "You write natural, spoken-word audio explainer scripts that sound like real thoughtful humans—never robotic.\n"
                "Rules:\n"
                "- Ground every claim in the provided source material.\n"
                "- Write for the ear: spell out awkward abbreviations when needed, avoid markdown symbols, URLs, or bullet syntax.\n"
                "- Never say 'Welcome back to the podcast', 'delve into', 'tapestry', 'game-changer', or 'seamless'.\n"
                f"- Format style: {FORMAT_GUIDANCE[format]}\n"
                f"- {speakers_rule}"
            ),
            user=(
                f"Write the full script (~{targets['words']} words, {targets['turns']} turns) following this outline.\n"
                f"{focus_note}\n{audience_note}\n\n"
                f"OUTLINE:\n{outline.model_dump_json(indent=2)}\n\n"
                f"SOURCE MATERIAL:\n{pack.combined_text}"
            ),
            schema=PodcastScript,
            temperature=0.5,
        )
        script.format = format
        if not script.citations:
            script.citations = [e.citation for e in pack.evidence[:12]]
        return script

    def render_script(
        self,
        script: PodcastScript,
        output_dir: Path | None = None,
        slug: str | None = None,
        voices: dict[str, str] | None = None,
        progress_cb: Callable[[str], None] | None = None,
    ) -> AudioOverviewResult:
        out_root = (output_dir or self.config.output_dir).expanduser().resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        base = slug or _slugify(script.title)
        run_dir = out_root / f"{base}-audio"
        run_dir.mkdir(parents=True, exist_ok=True)

        audio_path = run_dir / f"{base}.mp3"
        srt_path = run_dir / f"{base}.srt"
        transcript_path = run_dir / f"{base}-transcript.md"
        script_json_path = run_dir / f"{base}-script.json"

        script_json_path.write_text(script.model_dump_json(indent=2), encoding="utf-8")

        srt_entries: list[str] = []
        md_lines: list[str] = [f"# {script.title}", ""]
        if script.subtitle:
            md_lines += [f"*{script.subtitle}*", ""]

        wav_sequence: list[Path] = []
        cursor = 0.0

        with tempfile.TemporaryDirectory(prefix="learnllm_audio_") as tmp_str:
            tmp_dir = Path(tmp_str)
            total = len(script.turns)
            for idx, turn in enumerate(script.turns, start=1):
                if progress_cb:
                    progress_cb(f"Synthesizing voice turn {idx}/{total} ({turn.speaker})...")
                turn_wav = tmp_dir / f"turn_{idx:04d}.wav"
                voice_override = voices.get(turn.speaker) if voices else None
                clip = self.tts.synthesize(
                    text=turn.text,
                    output_wav=turn_wav,
                    speaker=turn.speaker,
                    voice_override=voice_override,
                    progress_cb=progress_cb,
                )
                wav_sequence.append(clip.path)

                start_ts = cursor
                end_ts = cursor + clip.duration_seconds
                speaker_label = script.hosts.get(turn.speaker, turn.speaker.replace("_", " ").title())
                srt_entries.append(
                    f"{idx}\n{format_srt_timestamp(start_ts)} --> {format_srt_timestamp(end_ts)}\n"
                    f"{speaker_label}: {turn.text.strip()}\n"
                )
                md_lines.append(f"**{speaker_label}:** {turn.text.strip()}\n")
                cursor = end_ts

                if idx < total and turn.pause_after_ms > 0:
                    pause_sec = turn.pause_after_ms / 1000.0
                    pause_wav = tmp_dir / f"pause_{idx:04d}.wav"
                    write_silence_wav(pause_wav, pause_sec, sample_rate=clip.sample_rate)
                    wav_sequence.append(pause_wav)
                    cursor += pause_sec

            if progress_cb:
                progress_cb("Mastering final audio (-16 LUFS MP3)...")
            duration = master_audio_clips(wav_sequence, audio_path, normalize=True)

        if script.citations:
            md_lines += ["---", "", "## Sources", ""]
            for c in script.citations:
                md_lines.append(f"- {c}")

        srt_path.write_text("\n".join(srt_entries), encoding="utf-8")
        transcript_path.write_text("\n".join(md_lines), encoding="utf-8")

        return AudioOverviewResult(
            title=script.title,
            audio_path=str(audio_path),
            transcript_path=str(transcript_path),
            srt_path=str(srt_path),
            script_json_path=str(script_json_path),
            duration_seconds=round(duration, 2),
            turn_count=len(script.turns),
            format=script.format,
        )

    async def generate_with_podcast_creator(
        self,
        pack: GroundingPack,
        output_dir: Path | None = None,
        episode_name: str | None = None,
    ) -> dict:
        """Optional direct delegation to `lfnovo/podcast-creator` if installed."""
        try:
            from podcast_creator import create_podcast
        except ImportError as exc:
            raise RuntimeError(
                "`podcast-creator` extra is not installed. Install with: pip install 'learnllm[podcast-creator]'"
            ) from exc

        out_root = (output_dir or self.config.output_dir).expanduser().resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        name = episode_name or _slugify(pack.title)
        briefing = pack.focus or f"Create a clear, grounded deep-dive audio overview of {pack.title}."
        result = await create_podcast(
            content=pack.combined_text,
            briefing=briefing,
            episode_name=name,
            output_dir=str(out_root / f"{name}-podcast-creator"),
        )
        return dict(result) if isinstance(result, dict) else {"result": str(result)}
