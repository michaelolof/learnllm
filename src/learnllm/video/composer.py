"""Beat-synchronized Video Overview composer (TTS + Playwright PNGs + ffmpeg -> MP4)."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel

from learnllm.config import LearnLLMConfig
from learnllm.tts.engine import TTSEngine, format_srt_timestamp, master_audio_clips, write_silence_wav
from learnllm.video.illustrator import LocalIllustrator
from learnllm.video.renderer import (
    ensure_mermaid_js,
    export_interactive_deck,
    render_frames_with_playwright,
    render_scene_html,
)
from learnllm.video.storyboard import VideoStoryboard


class VideoOverviewResult(BaseModel):
    title: str
    video_path: str
    deck_html_path: str
    srt_path: str
    storyboard_json_path: str
    audio_path: str
    duration_seconds: float
    scene_count: int
    beat_count: int
    resolution: str
    theme: str


@dataclass
class _TimedSlideSegment:
    png_path: Path
    duration_seconds: float


def _slugify(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")[:60] or "explainer"


def _split_caption_chunks(text: str, max_words: int = 14) -> list[str]:
    words = text.strip().split()
    if not words:
        return [""]
    if len(words) <= max_words:
        return [text.strip()]

    # Balance chunk sizes evenly and avoid ending a chunk on a dangling article/preposition
    n_chunks = (len(words) + max_words - 1) // max_words
    target = (len(words) + n_chunks - 1) // n_chunks
    dangling = {"a", "an", "the", "for", "of", "to", "in", "on", "at", "with", "and", "or", "by", "from"}

    chunks: list[str] = []
    idx = 0
    while idx < len(words):
        remaining = len(words) - idx
        if remaining <= max_words:
            chunks.append(" ".join(words[idx:]))
            break
        end = min(idx + target, len(words))
        # Prefer splitting on punctuation within +/- 2 words
        best = end
        for probe in range(max(idx + 4, end - 2), min(len(words), end + 3)):
            if words[probe - 1][-1:] in {",", ";", ".", "—", ":"}:
                best = probe
                break
        else:
            if best > idx + 4 and words[best - 1].lower().strip(",;:") in dangling:
                best -= 1
        chunks.append(" ".join(words[idx:best]))
        idx = best
    return chunks


class VideoEngine:
    def __init__(self, config: LearnLLMConfig, tts: TTSEngine) -> None:
        self.config = config
        self.tts = tts
        self.illustrator = LocalIllustrator(config.video)

    def render_storyboard(
        self,
        storyboard: VideoStoryboard,
        output_dir: Path | None = None,
        slug: str | None = None,
        voices: dict[str, str] | None = None,
        captions: bool | None = None,
        progress_cb: Callable[[str], None] | None = None,
    ) -> VideoOverviewResult:
        if not shutil.which("ffmpeg"):
            raise RuntimeError("`ffmpeg` is required on PATH to compose video. Install with: brew install ffmpeg")

        use_captions = self.config.video.captions if captions is None else captions
        width, height = (1080, 1920) if storyboard.format == "short" else (1920, 1080)

        out_root = (output_dir or self.config.output_dir).expanduser().resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        base = slug or _slugify(storyboard.title)
        run_dir = out_root / f"{base}-video"
        run_dir.mkdir(parents=True, exist_ok=True)

        video_path = run_dir / f"{base}.mp4"
        audio_path = run_dir / f"{base}.mp3"
        srt_path = run_dir / f"{base}.srt"
        deck_path = run_dir / f"{base}-deck.html"
        storyboard_path = run_dir / f"{base}-storyboard.json"

        # Optional local illustration pass
        if self.illustrator.is_enabled():
            assets_dir = run_dir / "assets"
            for idx, scene in enumerate(storyboard.scenes, start=1):
                if scene.visual.image_prompt and not scene.visual.image_path:
                    img = self.illustrator.generate(
                        prompt=scene.visual.image_prompt,
                        theme=storyboard.theme,
                        output_png=assets_dir / f"scene_{idx:02d}.png",
                        progress_cb=progress_cb,
                    )
                    if img:
                        scene.visual.image_path = str(img)

        storyboard_path.write_text(storyboard.model_dump_json(indent=2), encoding="utf-8")

        mermaid_js = ensure_mermaid_js(self.config.cache_dir)
        export_interactive_deck(storyboard, deck_path, mermaid_js=mermaid_js)

        wav_sequence: list[Path] = []
        srt_entries: list[str] = []
        frame_jobs: list[tuple[str, Path]] = []
        timed_segments: list[_TimedSlideSegment] = []

        cursor = 0.0
        beat_counter = 0
        srt_idx = 1

        with tempfile.TemporaryDirectory(prefix="learnllm_video_") as tmp_str:
            tmp_dir = Path(tmp_str)
            total_beats = sum(len(s.beats) for s in storyboard.scenes)

            for s_idx, scene in enumerate(storyboard.scenes):
                for b_idx, beat in enumerate(scene.beats):
                    beat_counter += 1
                    if progress_cb:
                        progress_cb(
                            f"Synthesizing narration {beat_counter}/{total_beats} "
                            f"(scene {s_idx + 1}/{len(storyboard.scenes)})..."
                        )
                    beat_wav = tmp_dir / f"beat_{beat_counter:04d}.wav"
                    voice_override = voices.get(beat.speaker) if voices else None
                    clip = self.tts.synthesize(
                        text=beat.text,
                        output_wav=beat_wav,
                        speaker=beat.speaker,
                        voice_override=voice_override,
                        progress_cb=progress_cb,
                    )
                    wav_sequence.append(clip.path)

                    is_last_beat_overall = (s_idx == len(storyboard.scenes) - 1) and (b_idx == len(scene.beats) - 1)
                    is_last_in_scene = b_idx == len(scene.beats) - 1
                    pause_ms = 550 if (is_last_in_scene and not is_last_beat_overall) else beat.pause_after_ms
                    if is_last_beat_overall:
                        pause_ms = 600
                    pause_sec = pause_ms / 1000.0
                    if pause_sec > 0:
                        pause_wav = tmp_dir / f"pause_{beat_counter:04d}.wav"
                        write_silence_wav(pause_wav, pause_sec, sample_rate=clip.sample_rate)
                        wav_sequence.append(pause_wav)

                    total_beat_dur = clip.duration_seconds + pause_sec

                    # Split long captions proportionally across speech duration so captions stay crisp
                    caption_chunks = _split_caption_chunks(beat.text, max_words=15) if use_captions else [""]
                    total_words = max(1, sum(len(c.split()) for c in caption_chunks))

                    for c_idx, cap in enumerate(caption_chunks):
                        if use_captions:
                            frac = max(1, len(cap.split())) / total_words
                            seg_speech_dur = clip.duration_seconds * frac
                            seg_dur = seg_speech_dur + (pause_sec if c_idx == len(caption_chunks) - 1 else 0.0)
                            srt_entries.append(
                                f"{srt_idx}\n{format_srt_timestamp(cursor)} --> {format_srt_timestamp(cursor + seg_speech_dur)}\n"
                                f"{cap}\n"
                            )
                            srt_idx += 1
                            cursor += seg_dur
                        else:
                            seg_dur = total_beat_dur
                            srt_entries.append(
                                f"{srt_idx}\n{format_srt_timestamp(cursor)} --> {format_srt_timestamp(cursor + clip.duration_seconds)}\n"
                                f"{beat.text.strip()}\n"
                            )
                            srt_idx += 1
                            cursor += total_beat_dur

                        png_path = tmp_dir / f"frame_{s_idx:03d}_{b_idx:03d}_{c_idx:02d}.png"
                        html_doc = render_scene_html(
                            storyboard=storyboard,
                            scene=scene,
                            scene_index=s_idx,
                            reveal=beat.reveal,
                            width=width,
                            height=height,
                            speaker_key=beat.speaker,
                            caption_text=cap,
                            show_caption=use_captions,
                            mermaid_js=mermaid_js,
                        )
                        frame_jobs.append((html_doc, png_path))
                        timed_segments.append(_TimedSlideSegment(png_path=png_path, duration_seconds=max(0.2, seg_dur)))

            # Render all visual beat frames in one headless Chromium pass
            render_frames_with_playwright(frame_jobs, width=width, height=height, progress_cb=progress_cb)

            # Master audio track
            if progress_cb:
                progress_cb("Mastering audio track (-16 LUFS)...")
            audio_duration = master_audio_clips(wav_sequence, audio_path, normalize=True)

            # Compose final MP4 via ffmpeg concat demuxer (fast, exact sync, universal H.264 playback)
            if progress_cb:
                progress_cb("Encoding 1080p MP4 video via ffmpeg...")
            concat_list = tmp_dir / "slides.txt"
            lines: list[str] = []
            for seg in timed_segments:
                escaped = str(seg.png_path).replace("'", "'\\''")
                lines.append(f"file '{escaped}'")
                lines.append(f"duration {seg.duration_seconds:.4f}")
            # FFmpeg concat demuxer requires repeating the final file without duration
            if timed_segments:
                last_escaped = str(timed_segments[-1].png_path).replace("'", "'\\''")
                lines.append(f"file '{last_escaped}'")
            concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

            fps = str(self.config.video.fps)
            cmd = [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-i",
                str(audio_path),
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "20",
                "-r",
                fps,
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                "-shortest",
                str(video_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"ffmpeg failed encoding video: {proc.stderr[-600:]}")

        srt_path.write_text("\n".join(srt_entries), encoding="utf-8")

        return VideoOverviewResult(
            title=storyboard.title,
            video_path=str(video_path),
            deck_html_path=str(deck_path),
            srt_path=str(srt_path),
            storyboard_json_path=str(storyboard_path),
            audio_path=str(audio_path),
            duration_seconds=round(audio_duration, 2),
            scene_count=len(storyboard.scenes),
            beat_count=beat_counter,
            resolution=f"{width}x{height}",
            theme=storyboard.theme,
        )
