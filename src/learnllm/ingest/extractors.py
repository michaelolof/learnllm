"""Multi-format source extractors (Markdown, PDF, DOCX, HTML, directories, URLs, YouTube)."""

from __future__ import annotations

import glob as globlib
import hashlib
import re
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field

IGNORED_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "dist",
    "build",
    ".next",
    ".nuxt",
    ".pytest_cache",
    ".ruff_cache",
    "coverage",
    ".idea",
    ".vscode",
}

TEXT_EXTENSIONS = {
    ".md",
    ".markdown",
    ".txt",
    ".rst",
    ".adoc",
    ".org",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".csv",
    ".tsv",
    ".py",
    ".js",
    ".mjs",
    ".cjs",
    ".ts",
    ".tsx",
    ".jsx",
    ".go",
    ".rs",
    ".java",
    ".kt",
    ".swift",
    ".rb",
    ".php",
    ".c",
    ".h",
    ".cpp",
    ".hpp",
    ".cs",
    ".sql",
    ".sh",
    ".zsh",
    ".bash",
    ".css",
    ".scss",
    ".vue",
    ".svelte",
}

HTML_EXTENSIONS = {".html", ".htm", ".xhtml"}
PDF_EXTENSIONS = {".pdf"}
DOCX_EXTENSIONS = {".docx"}
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | HTML_EXTENSIONS | PDF_EXTENSIONS | DOCX_EXTENSIONS


class Section(BaseModel):
    title: str
    content: str
    order: int = 0
    citation_suffix: str = ""


class ExtractedSource(BaseModel):
    title: str
    origin: str
    kind: str
    content_hash: str
    text: str
    sections: list[Section] = Field(default_factory=list)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _clean_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_markdown_sections(text: str, default_title: str) -> list[Section]:
    lines = text.splitlines()
    sections: list[Section] = []
    heading_stack: list[tuple[int, str]] = []
    current_title = default_title
    buf: list[str] = []
    order = 0

    def flush() -> None:
        nonlocal order
        body = _clean_whitespace("\n".join(buf))
        if body:
            sections.append(
                Section(
                    title=current_title,
                    content=body,
                    order=order,
                    citation_suffix=current_title,
                )
            )
            order += 1

    in_fence = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            buf.append(line)
            continue

        if not in_fence:
            m = re.match(r"^(#{1,6})\s+(.+?)\s*#*$", line)
            if m:
                flush()
                buf = []
                level = len(m.group(1))
                heading = m.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, heading))
                current_title = " > ".join(h for _, h in heading_stack)
                continue

        buf.append(line)

    flush()
    if not sections and text.strip():
        sections.append(Section(title=default_title, content=_clean_whitespace(text), order=0))
    return sections


def _extract_markdown_title(text: str, fallback: str) -> str:
    for line in text.splitlines()[:30]:
        m = re.match(r"^#\s+(.+?)\s*#*$", line.strip())
        if m:
            return m.group(1).strip()
    return fallback


def _extract_html_text(html: str, fallback_title: str) -> tuple[str, str, list[Section]]:
    soup = BeautifulSoup(html, "html.parser")
    title_tag = soup.find("title")
    h1_tag = soup.find("h1")
    title = (
        (h1_tag.get_text(" ", strip=True) if h1_tag else None)
        or (title_tag.get_text(" ", strip=True) if title_tag else None)
        or fallback_title
    )

    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer"]):
        tag.decompose()

    root = soup.find("main") or soup.find("article") or soup.body or soup
    sections: list[Section] = []
    current_title = title
    buf: list[str] = []
    order = 0

    def flush() -> None:
        nonlocal order
        body = _clean_whitespace("\n".join(buf))
        if body:
            sections.append(
                Section(
                    title=current_title,
                    content=body,
                    order=order,
                    citation_suffix=current_title,
                )
            )
            order += 1

    for elem in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "pre", "blockquote", "table"]):
        if elem.name in {"h1", "h2", "h3", "h4"}:
            flush()
            buf = []
            current_title = elem.get_text(" ", strip=True) or current_title
        else:
            txt = elem.get_text(" ", strip=True)
            if txt:
                buf.append(txt)

    flush()
    full_text = _clean_whitespace("\n\n".join(f"## {s.title}\n{s.content}" for s in sections))
    if not full_text:
        full_text = _clean_whitespace(root.get_text("\n", strip=True))
        if full_text:
            sections = [Section(title=title, content=full_text, order=0)]
    return title, full_text, sections


def _extract_pdf(path: Path) -> ExtractedSource:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    sections: list[Section] = []
    all_pages: list[str] = []
    for idx, page in enumerate(reader.pages, start=1):
        txt = _clean_whitespace(page.extract_text() or "")
        if txt:
            sections.append(
                Section(
                    title=f"Page {idx}",
                    content=txt,
                    order=idx - 1,
                    citation_suffix=f"p.{idx}",
                )
            )
            all_pages.append(f"[Page {idx}]\n{txt}")
    full_text = _clean_whitespace("\n\n".join(all_pages))
    title = (reader.metadata.title if reader.metadata and reader.metadata.title else None) or path.stem
    return ExtractedSource(
        title=str(title),
        origin=str(path.resolve()),
        kind="pdf",
        content_hash=_sha256(full_text),
        text=full_text,
        sections=sections,
    )


def _extract_docx(path: Path) -> ExtractedSource:
    from docx import Document

    doc = Document(str(path))
    title = path.stem
    sections: list[Section] = []
    current_title = title
    buf: list[str] = []
    order = 0

    def flush() -> None:
        nonlocal order
        body = _clean_whitespace("\n".join(buf))
        if body:
            sections.append(
                Section(title=current_title, content=body, order=order, citation_suffix=current_title)
            )
            order += 1

    for para in doc.paragraphs:
        txt = para.text.strip()
        if not txt:
            continue
        style_name = (para.style.name or "").lower() if para.style else ""
        if style_name.startswith("heading"):
            flush()
            buf = []
            current_title = txt
            if style_name == "heading 1" and title == path.stem:
                title = txt
        else:
            buf.append(txt)

    for table in doc.tables:
        rows = []
        for row in table.rows:
            cells = [c.text.strip().replace("\n", " ") for c in row.cells]
            if any(cells):
                rows.append(" | ".join(cells))
        if rows:
            buf.append("\n".join(rows))

    flush()
    full_text = _clean_whitespace("\n\n".join(f"## {s.title}\n{s.content}" for s in sections))
    return ExtractedSource(
        title=title,
        origin=str(path.resolve()),
        kind="docx",
        content_hash=_sha256(full_text),
        text=full_text,
        sections=sections,
    )


def _extract_file(path: Path) -> ExtractedSource:
    suffix = path.suffix.lower()
    if suffix in PDF_EXTENSIONS:
        return _extract_pdf(path)
    if suffix in DOCX_EXTENSIONS:
        return _extract_docx(path)
    if suffix in HTML_EXTENSIONS:
        raw = path.read_text(encoding="utf-8", errors="replace")
        title, text, sections = _extract_html_text(raw, path.stem)
        return ExtractedSource(
            title=title,
            origin=str(path.resolve()),
            kind="html",
            content_hash=_sha256(text),
            text=text,
            sections=sections,
        )

    raw = path.read_text(encoding="utf-8", errors="replace")
    text = _clean_whitespace(raw)
    if suffix in {".md", ".markdown"}:
        title = _extract_markdown_title(text, path.stem)
        sections = _split_markdown_sections(text, title)
        kind = "markdown"
    else:
        title = path.name
        sections = [Section(title=title, content=text, order=0)] if text else []
        kind = "text"

    return ExtractedSource(
        title=title,
        origin=str(path.resolve()),
        kind=kind,
        content_hash=_sha256(text),
        text=text,
        sections=sections,
    )


def _youtube_video_id(url: str) -> str | None:
    parsed = urlparse(url)
    host = parsed.netloc.lower().replace("www.", "")
    if host == "youtu.be":
        return parsed.path.strip("/").split("/")[0] or None
    if host in {"youtube.com", "m.youtube.com"}:
        if parsed.path == "/watch":
            return parse_qs(parsed.query).get("v", [None])[0]
        if parsed.path.startswith(("/shorts/", "/embed/")):
            parts = parsed.path.strip("/").split("/")
            return parts[1] if len(parts) > 1 else None
    return None


def _extract_url(url: str) -> ExtractedSource:
    yt_id = _youtube_video_id(url)
    if yt_id:
        try:
            from youtube_transcript_api import YouTubeTranscriptApi
        except ImportError as exc:
            raise RuntimeError(
                "YouTube transcript extraction requires `youtube-transcript-api`. "
                "Install with: pip install 'learnllm[youtube]'"
            ) from exc

        api = YouTubeTranscriptApi()
        transcript = api.fetch(yt_id)
        lines: list[str] = []
        for entry in transcript:
            start = int(entry.start)
            mins, secs = divmod(start, 60)
            lines.append(f"[{mins:02d}:{secs:02d}] {entry.text}")
        full_text = _clean_whitespace("\n".join(lines))
        return ExtractedSource(
            title=f"YouTube ({yt_id})",
            origin=url,
            kind="youtube",
            content_hash=_sha256(full_text),
            text=full_text,
            sections=[Section(title="Transcript", content=full_text, order=0, citation_suffix="transcript")],
        )

    with httpx.Client(follow_redirects=True, timeout=30.0) as client:
        resp = client.get(url, headers={"User-Agent": "learnllm/0.1 (+https://github.com/michaelolof/learnllm)"})
        resp.raise_for_status()
        content_type = resp.headers.get("content-type", "").lower()
        raw = resp.text

    if "html" in content_type or "<html" in raw[:500].lower():
        title, text, sections = _extract_html_text(raw, url)
        kind = "web"
    else:
        text = _clean_whitespace(raw)
        title = _extract_markdown_title(text, url)
        sections = _split_markdown_sections(text, title)
        kind = "web_text"

    return ExtractedSource(
        title=title,
        origin=url,
        kind=kind,
        content_hash=_sha256(text),
        text=text,
        sections=sections,
    )


def _walk_directory(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(root.rglob("*")):
        if any(part in IGNORED_DIRS or part.startswith(".") for part in path.relative_to(root).parts):
            continue
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            files.append(path)
    return files


def extract_sources(sources: Sequence[str], raw_text: str | None = None, raw_title: str = "Inline Notes") -> list[ExtractedSource]:
    """Extract content from file paths, directories, globs, URLs, or inline text."""
    results: list[ExtractedSource] = []
    seen_origins: set[str] = set()

    if raw_text and raw_text.strip():
        cleaned = _clean_whitespace(raw_text)
        title = _extract_markdown_title(cleaned, raw_title)
        results.append(
            ExtractedSource(
                title=title,
                origin=f"inline:{_sha256(cleaned)[:12]}",
                kind="inline",
                content_hash=_sha256(cleaned),
                text=cleaned,
                sections=_split_markdown_sections(cleaned, title),
            )
        )

    for item in sources:
        item = item.strip()
        if not item:
            continue

        if item.startswith(("http://", "https://")):
            if item not in seen_origins:
                seen_origins.add(item)
                results.append(_extract_url(item))
            continue

        if item.startswith("text:"):
            cleaned = _clean_whitespace(item[5:])
            if cleaned:
                h = _sha256(cleaned)
                results.append(
                    ExtractedSource(
                        title=_extract_markdown_title(cleaned, "Inline Text"),
                        origin=f"inline:{h[:12]}",
                        kind="inline",
                        content_hash=h,
                        text=cleaned,
                        sections=_split_markdown_sections(cleaned, "Inline Text"),
                    )
                )
            continue

        expanded = Path(item).expanduser()
        matched_paths: list[Path] = []
        if any(ch in item for ch in ("*", "?", "[")):
            matched_paths = sorted(Path(p) for p in globlib.glob(str(expanded), recursive=True))
        elif expanded.is_dir():
            matched_paths = _walk_directory(expanded)
        elif expanded.exists():
            matched_paths = [expanded]
        else:
            raise FileNotFoundError(f"Source not found: {item}")

        for p in matched_paths:
            if p.is_dir():
                for child in _walk_directory(p):
                    key = str(child.resolve())
                    if key not in seen_origins:
                        seen_origins.add(key)
                        extracted = _extract_file(child)
                        if extracted.text:
                            results.append(extracted)
            elif p.is_file():
                key = str(p.resolve())
                if key not in seen_origins:
                    seen_origins.add(key)
                    extracted = _extract_file(p)
                    if extracted.text:
                        results.append(extracted)

    if not results:
        raise ValueError("No readable text content found in the provided sources.")
    return results
