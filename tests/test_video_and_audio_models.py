"""Tests for TTS helpers, storyboard schemas, and HTML/deck rendering across all scene types and themes."""

from __future__ import annotations

from pathlib import Path

from learnllm.tts.engine import clean_text_for_speech, format_srt_timestamp, split_for_tts
from learnllm.video.renderer import THEMES, export_interactive_deck, render_scene_html
from learnllm.video.storyboard import (
    ComparisonColumn,
    NarrationBeat,
    SceneVisual,
    StepItem,
    VideoScene,
    VideoStoryboard,
)


def test_tts_text_cleaning_and_splitting() -> None:
    raw = "See **Core** `ledger.hold()` -> [docs](https://example.com) & settle."
    cleaned = clean_text_for_speech(raw)
    assert "**" not in cleaned
    assert "`" not in cleaned
    assert "https://" not in cleaned
    assert "to" in cleaned

    long_text = " ".join(f"Sentence number {i} explains a key concept clearly." for i in range(25))
    chunks = split_for_tts(long_text, max_chars=220)
    assert len(chunks) >= 3
    assert all(len(c) <= 220 for c in chunks)


def test_srt_timestamp_formatting() -> None:
    assert format_srt_timestamp(0.0) == "00:00:00,000"
    assert format_srt_timestamp(65.432) == "00:01:05,432"
    assert format_srt_timestamp(3661.5) == "01:01:01,500"


def _sample_storyboard(theme: str = "editorial") -> VideoStoryboard:
    return VideoStoryboard(
        title="How Holds Protect Balances",
        subtitle="Double-entry payouts in practice",
        format="explainer",
        theme=theme,  # type: ignore[arg-type]
        scenes=[
            VideoScene(
                id="s1",
                type="title",
                eyebrow="ARCHITECTURE",
                heading="How Holds Protect Balances",
                subheading="Why available balance and ledger balance are kept separate",
                visual=SceneVisual(bullets=["Zero double-spend", "Instant reversals"]),
                beats=[NarrationBeat(speaker="host_a", text="Let's trace how holds protect every payout.", reveal=2)],
            ),
            VideoScene(
                id="s2",
                type="diagram",
                heading="Three-step payout flow",
                visual=SceneVisual(
                    mermaid='flowchart LR\n  A["Place Hold"] --> B["Call Rail"]\n  B --> C["Commit Posting"]',
                    callouts=["Reserve funds first", "Settle on confirmation"],
                ),
                beats=[NarrationBeat(speaker="host_b", text="First we place a hold, then call the payment rail.", reveal=2)],
            ),
            VideoScene(
                id="s3",
                type="comparison",
                heading="Today vs Target",
                visual=SceneVisual(
                    left=ComparisonColumn(title="Today", tag="MONOLITH", points=["Hold inside Core module"]),
                    right=ComparisonColumn(title="Target", tag="SERVICE", points=["Dedicated Ledger service"]),
                ),
                beats=[NarrationBeat(speaker="host_a", text="Today Core owns holds; the target moves it behind a service.", reveal=2)],
            ),
            VideoScene(
                id="s4",
                type="steps",
                heading="Failure recovery",
                visual=SceneVisual(
                    steps=[
                        StepItem(label="Rail rejects", detail="Upstream returns failure"),
                        StepItem(label="Release hold", detail="Available balance restored"),
                    ]
                ),
                beats=[NarrationBeat(speaker="host_b", text="If the rail rejects, the hold releases cleanly.", reveal=2)],
            ),
            VideoScene(
                id="s5",
                type="code_walk",
                heading="Balance invariant",
                visual=SceneVisual(
                    code="available = ledger_balance - sum(active_holds)\nassert available >= amount",
                    language="python",
                    highlight_lines=[1],
                ),
                beats=[NarrationBeat(speaker="host_a", text="Available balance always subtracts active holds.", reveal=1)],
            ),
            VideoScene(
                id="s6",
                type="stat_callout",
                heading="Zero balance drift",
                visual=SceneVisual(
                    stat_value="NGN 250,000.00",
                    stat_label="Reserved immediately before any bank call leaves Core",
                ),
                beats=[NarrationBeat(speaker="host_b", text="Every naira is accounted for before the request leaves.", reveal=1)],
            ),
            VideoScene(
                id="s7",
                type="summary",
                heading="Key takeaways",
                visual=SceneVisual(bullets=["Holds prevent overdrafts", "Postings commit only on settlement"]),
                beats=[NarrationBeat(speaker="host_a", text="That keeps balances honest under retries and failures.", reveal=2)],
            ),
        ],
    )


def test_render_all_scene_types_and_themes(tmp_path: Path) -> None:
    for theme_name in THEMES:
        sb = _sample_storyboard(theme=theme_name)
        for idx, scene in enumerate(sb.scenes):
            html_out = render_scene_html(
                storyboard=sb,
                scene=scene,
                scene_index=idx,
                reveal=scene.beats[0].reveal,
                width=1920,
                height=1080,
                speaker_key=scene.beats[0].speaker,
                caption_text=scene.beats[0].text,
                show_caption=True,
            )
            assert scene.heading in html_out
            assert "progress-fill" in html_out

    deck_path = export_interactive_deck(_sample_storyboard(), tmp_path / "deck.html")
    assert deck_path.exists()
    content = deck_path.read_text(encoding="utf-8")
    assert "How Holds Protect Balances" in content
    assert "ArrowRight" in content
