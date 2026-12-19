"""Pluggable local TTS synthesis with exact clip duration measurement."""

from __future__ import annotations

import platform
import re
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf

from learnllm.config import TTSConfig

KOKORO_MODEL_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
)
KOKORO_VOICES_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"
)


@dataclass
class SynthesizedClip:
    path: Path
    duration_seconds: float
    sample_rate: int


def format_srt_timestamp(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def clean_text_for_speech(text: str) -> str:
    """Strip markdown syntax and normalize symbols so TTS sounds natural."""
    s = text.strip()
    s = re.sub(r"```[\s\S]*?```", " ", s)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    s = re.sub(r"[*_~#]+", "", s)
    s = s.replace("->", " to ").replace("=>", " leads to ").replace("&", " and ")
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def split_for_tts(text: str, max_chars: int = 360) -> list[str]:
    """Split long utterances on sentence boundaries so Kokoro stays well below token limits."""
    cleaned = clean_text_for_speech(text)
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    chunks: list[str] = []
    buf: list[str] = []
    cur = 0
    for sent in sentences:
        if len(sent) > max_chars:
            if buf:
                chunks.append(" ".join(buf))
                buf = []
                cur = 0
            words = sent.split()
            sub: list[str] = []
            sub_len = 0
            for w in words:
                if sub_len + len(w) + 1 > max_chars and sub:
                    chunks.append(" ".join(sub))
                    sub = [w]
                    sub_len = len(w)
                else:
                    sub.append(w)
                    sub_len += len(w) + 1
            if sub:
                chunks.append(" ".join(sub))
            continue

        if cur + len(sent) + 1 > max_chars and buf:
            chunks.append(" ".join(buf))
            buf = [sent]
            cur = len(sent)
        else:
            buf.append(sent)
            cur += len(sent) + 1

    if buf:
        chunks.append(" ".join(buf))
    return chunks


def _download_file(url: str, dest: Path, progress_cb: Callable[[str], None] | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    if progress_cb:
        progress_cb(f"Downloading {dest.name}...")
    with httpx.stream("GET", url, follow_redirects=True, timeout=300.0) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                fh.write(chunk)
    tmp.replace(dest)


def ensure_kokoro_models(
    models_dir: Path,
    progress_cb: Callable[[str], None] | None = None,
) -> tuple[Path, Path]:
    kokoro_dir = models_dir / "kokoro"
    model_path = kokoro_dir / "kokoro-v1.0.onnx"
    voices_path = kokoro_dir / "voices-v1.0.bin"
    if not model_path.exists():
        _download_file(KOKORO_MODEL_URL, model_path, progress_cb=progress_cb)
    if not voices_path.exists():
        _download_file(KOKORO_VOICES_URL, voices_path, progress_cb=progress_cb)
    return model_path, voices_path


class TTSEngine:
    def __init__(self, config: TTSConfig, models_dir: Path) -> None:
        self.config = config
        self.models_dir = models_dir
        self._kokoro = None

    def voice_for_speaker(self, speaker: str, overrides: dict[str, str] | None = None) -> str:
        if overrides and speaker in overrides:
            return overrides[speaker]
        key = speaker.lower().strip()
        if key in {"host_a", "a", "speaker_a", "alex", "maya"}:
            return self.config.voice_host_a
        if key in {"host_b", "b", "speaker_b", "jordan", "sam"}:
            return self.config.voice_host_b
        return self.config.voice_narrator

    def _get_kokoro(self, progress_cb: Callable[[str], None] | None = None):
        if self._kokoro is None:
            from kokoro_onnx import Kokoro

            model_path, voices_path = ensure_kokoro_models(self.models_dir, progress_cb=progress_cb)
            self._kokoro = Kokoro(str(model_path), str(voices_path))
        return self._kokoro

    def synthesize(
        self,
        text: str,
        output_wav: Path,
        speaker: str = "narrator",
        voice_override: str | None = None,
        speed: float | None = None,
        progress_cb: Callable[[str], None] | None = None,
    ) -> SynthesizedClip:
        output_wav.parent.mkdir(parents=True, exist_ok=True)
        voice = voice_override or self.voice_for_speaker(speaker)
        spd = speed if speed is not None else self.config.speed
        provider = self.config.provider

        if provider == "kokoro_onnx":
            return self._synth_kokoro_onnx(text, output_wav, voice, spd, progress_cb=progress_cb)
        if provider == "openai_compat":
            return self._synth_openai_compat(text, output_wav, voice, spd)
        if provider == "mlx_audio":
            return self._synth_mlx_audio(text, output_wav, voice, spd)
        if provider == "system":
            return self._synth_system(text, output_wav, speaker)
        raise ValueError(f"Unsupported TTS provider: {provider}")

    def _synth_kokoro_onnx(
        self,
        text: str,
        output_wav: Path,
        voice: str,
        speed: float,
        progress_cb: Callable[[str], None] | None = None,
    ) -> SynthesizedClip:
        kokoro = self._get_kokoro(progress_cb=progress_cb)
        parts = split_for_tts(text)
        if not parts:
            sr = 24000
            silence = np.zeros(int(sr * 0.25), dtype=np.float32)
            sf.write(str(output_wav), silence, sr)
            return SynthesizedClip(path=output_wav, duration_seconds=0.25, sample_rate=sr)

        arrays: list[np.ndarray] = []
        sr = 24000
        for idx, chunk in enumerate(parts):
            samples, sr = kokoro.create(chunk, voice=voice, speed=speed, lang=self.config.lang)
            arrays.append(np.asarray(samples, dtype=np.float32))
            if idx < len(parts) - 1:
                arrays.append(np.zeros(int(sr * 0.12), dtype=np.float32))

        combined = np.concatenate(arrays)
        sf.write(str(output_wav), combined, sr)
        duration = float(len(combined)) / float(sr)
        return SynthesizedClip(path=output_wav, duration_seconds=duration, sample_rate=sr)

    def _synth_openai_compat(
        self,
        text: str,
        output_wav: Path,
        voice: str,
        speed: float,
    ) -> SynthesizedClip:
        cleaned = clean_text_for_speech(text)
        url = f"{self.config.openai_base_url.rstrip('/')}/audio/speech"
        headers = {"Content-Type": "application/json"}
        if self.config.openai_api_key:
            headers["Authorization"] = f"Bearer {self.config.openai_api_key}"
        payload = {
            "model": self.config.openai_model,
            "input": cleaned,
            "voice": voice,
            "speed": speed,
            "response_format": "wav",
        }
        with httpx.Client(timeout=180.0) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            output_wav.write_bytes(resp.content)

        info = sf.info(str(output_wav))
        return SynthesizedClip(path=output_wav, duration_seconds=float(info.duration), sample_rate=int(info.samplerate))

    def _synth_mlx_audio(
        self,
        text: str,
        output_wav: Path,
        voice: str,
        speed: float,
    ) -> SynthesizedClip:
        """Synthesize using mlx-audio on Apple Silicon (either local server or Python module)."""
        try:
            from mlx_audio.tts.generate import generate_audio
        except ImportError as exc:
            raise RuntimeError(
                "mlx_audio provider selected, but `mlx-audio` is not installed. "
                "Install with: pip install 'learnllm[mlx]' (Apple Silicon macOS only), "
                "or set tts.provider = 'kokoro_onnx'."
            ) from exc

        cleaned = clean_text_for_speech(text)
        prefix = output_wav.with_suffix("")
        generate_audio(
            text=cleaned,
            model_path=self.config.mlx_model,
            voice=voice,
            speed=speed,
            file_prefix=str(prefix),
            audio_format="wav",
            join_audio=True,
            verbose=False,
        )
        # mlx-audio writes `<prefix>.wav` or `<prefix>_000.wav`
        if not output_wav.exists():
            candidate = Path(f"{prefix}_000.wav")
            if candidate.exists():
                candidate.replace(output_wav)
        info = sf.info(str(output_wav))
        return SynthesizedClip(path=output_wav, duration_seconds=float(info.duration), sample_rate=int(info.samplerate))

    def _synth_system(self, text: str, output_wav: Path, speaker: str) -> SynthesizedClip:
        cleaned = clean_text_for_speech(text)
        sys_name = platform.system().lower()
        if sys_name == "darwin" and shutil.which("say"):
            voice = "Samantha" if speaker != "host_b" else "Daniel"
            tmp_aiff = output_wav.with_suffix(".aiff")
            subprocess.run(["say", "-v", voice, "-o", str(tmp_aiff), cleaned], check=True)
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(tmp_aiff), "-ar", "24000", "-ac", "1", str(output_wav)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            tmp_aiff.unlink(missing_ok=True)
        elif shutil.which("espeak-ng"):
            subprocess.run(["espeak-ng", "-w", str(output_wav), cleaned], check=True)
        else:
            raise RuntimeError("System TTS fallback requires macOS `say` or `espeak-ng`.")

        info = sf.info(str(output_wav))
        return SynthesizedClip(path=output_wav, duration_seconds=float(info.duration), sample_rate=int(info.samplerate))


def write_silence_wav(path: Path, duration_seconds: float, sample_rate: int = 24000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = np.zeros(max(1, int(round(duration_seconds * sample_rate))), dtype=np.float32)
    sf.write(str(path), samples, sample_rate)
    return path


def master_audio_clips(
    wav_paths: list[Path],
    output_mp3: Path,
    normalize: bool = True,
) -> float:
    """Concatenate WAV clips and export mastered MP3 (-16 LUFS) via ffmpeg. Returns duration in seconds."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("`ffmpeg` is required on PATH to master audio. Install with: brew install ffmpeg")

    output_mp3.parent.mkdir(parents=True, exist_ok=True)
    concat_wav = output_mp3.with_suffix(".concat.wav")

    arrays: list[np.ndarray] = []
    target_sr = 24000
    for p in wav_paths:
        data, sr = sf.read(str(p), dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        if not arrays:
            target_sr = sr
        arrays.append(data)

    merged = np.concatenate(arrays) if arrays else np.zeros(target_sr, dtype=np.float32)
    sf.write(str(concat_wav), merged, target_sr)
    duration = float(len(merged)) / float(target_sr)

    cmd = ["ffmpeg", "-y", "-i", str(concat_wav)]
    if normalize and duration >= 1.5:
        cmd += ["-af", "loudnorm=I=-16:TP=-1.5:LRA=11"]
    cmd += ["-codec:a", "libmp3lame", "-b:a", "192k", str(output_mp3)]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 and normalize:
        # Retry without loudnorm if short clip triggers filter error
        fallback_cmd = [
            "ffmpeg", "-y", "-i", str(concat_wav), "-codec:a", "libmp3lame", "-b:a", "192k", str(output_mp3)
        ]
        subprocess.run(fallback_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    elif proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed mastering audio: {proc.stderr[-400:]}")

    concat_wav.unlink(missing_ok=True)
    return duration
