"""Local SQLite + FTS5 notebook and chunk store."""

from __future__ import annotations

import re
import sqlite3
import uuid
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from learnllm.ingest.extractors import ExtractedSource


class NotebookRecord(BaseModel):
    id: str
    title: str
    description: str = ""
    created_at: str
    updated_at: str
    source_count: int = 0
    total_chars: int = 0


class SourceRecord(BaseModel):
    id: str
    title: str
    origin: str
    kind: str
    content_hash: str
    char_count: int
    created_at: str


class ChunkMatch(BaseModel):
    chunk_id: int
    source_id: str
    source_title: str
    origin: str
    section_title: str
    chunk_index: int
    text: str
    score: float = 0.0


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _chunk_text(text: str, max_chars: int = 1200, overlap: int = 160) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    buf: list[str] = []
    cur_len = 0

    for para in paragraphs:
        if len(para) > max_chars:
            if buf:
                chunks.append("\n\n".join(buf))
                buf = []
                cur_len = 0
            # Hard split long paragraph on sentence/word boundary
            start = 0
            while start < len(para):
                end = min(start + max_chars, len(para))
                if end < len(para):
                    space = para.rfind(" ", start + max_chars // 2, end)
                    if space > start:
                        end = space
                chunks.append(para[start:end].strip())
                if end >= len(para):
                    break
                start = max(end - overlap, start + 1)
            continue

        if cur_len + len(para) + 2 > max_chars and buf:
            joined = "\n\n".join(buf)
            chunks.append(joined)
            tail = joined[-overlap:].strip() if overlap > 0 else ""
            buf = [tail, para] if tail else [para]
            cur_len = sum(len(x) for x in buf) + 2
        else:
            buf.append(para)
            cur_len += len(para) + 2

    if buf:
        chunks.append("\n\n".join(buf))
    return chunks


class NotebookStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS notebooks (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sources (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    origin TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    content_hash TEXT NOT NULL UNIQUE,
                    full_text TEXT NOT NULL,
                    char_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS notebook_sources (
                    notebook_id TEXT NOT NULL REFERENCES notebooks(id) ON DELETE CASCADE,
                    source_id TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
                    added_at TEXT NOT NULL,
                    PRIMARY KEY (notebook_id, source_id)
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_id TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    section_title TEXT NOT NULL,
                    text TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source_id, chunk_index);

                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    section_title,
                    text,
                    content='chunks',
                    content_rowid='id',
                    tokenize='porter unicode61'
                );

                CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
                    INSERT INTO chunks_fts(rowid, section_title, text)
                    VALUES (new.id, new.section_title, new.text);
                END;

                CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
                    INSERT INTO chunks_fts(chunks_fts, rowid, section_title, text)
                    VALUES ('delete', old.id, old.section_title, old.text);
                END;
                """
            )

    def create_notebook(self, title: str, description: str = "", notebook_id: str | None = None) -> NotebookRecord:
        nb_id = notebook_id or f"nb_{uuid.uuid4().hex[:10]}"
        now = _now_iso()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO notebooks (id, title, description, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (nb_id, title, description, now, now),
            )
        return NotebookRecord(
            id=nb_id,
            title=title,
            description=description,
            created_at=now,
            updated_at=now,
            source_count=0,
            total_chars=0,
        )

    def get_notebook(self, notebook_id: str) -> NotebookRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT n.id, n.title, n.description, n.created_at, n.updated_at,
                       COUNT(ns.source_id) AS source_count,
                       COALESCE(SUM(s.char_count), 0) AS total_chars
                FROM notebooks n
                LEFT JOIN notebook_sources ns ON ns.notebook_id = n.id
                LEFT JOIN sources s ON s.id = ns.source_id
                WHERE n.id = ?
                GROUP BY n.id
                """,
                (notebook_id,),
            ).fetchone()
        return NotebookRecord(**dict(row)) if row else None

    def list_notebooks(self) -> list[NotebookRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT n.id, n.title, n.description, n.created_at, n.updated_at,
                       COUNT(ns.source_id) AS source_count,
                       COALESCE(SUM(s.char_count), 0) AS total_chars
                FROM notebooks n
                LEFT JOIN notebook_sources ns ON ns.notebook_id = n.id
                LEFT JOIN sources s ON s.id = ns.source_id
                GROUP BY n.id
                ORDER BY n.updated_at DESC
                """
            ).fetchall()
        return [NotebookRecord(**dict(r)) for r in rows]

    def upsert_source(self, source: ExtractedSource) -> SourceRecord:
        now = _now_iso()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id, title, origin, kind, content_hash, char_count, created_at FROM sources WHERE content_hash = ?",
                (source.content_hash,),
            ).fetchone()
            if existing:
                return SourceRecord(**dict(existing))

            src_id = f"src_{uuid.uuid4().hex[:10]}"
            conn.execute(
                """
                INSERT INTO sources (id, title, origin, kind, content_hash, full_text, char_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (src_id, source.title, source.origin, source.kind, source.content_hash, source.text, len(source.text), now),
            )

            chunk_idx = 0
            sections = source.sections or []
            if sections:
                for sec in sections:
                    for piece in _chunk_text(sec.content):
                        conn.execute(
                            "INSERT INTO chunks (source_id, chunk_index, section_title, text) VALUES (?, ?, ?, ?)",
                            (src_id, chunk_idx, sec.title, piece),
                        )
                        chunk_idx += 1
            else:
                for piece in _chunk_text(source.text):
                    conn.execute(
                        "INSERT INTO chunks (source_id, chunk_index, section_title, text) VALUES (?, ?, ?, ?)",
                        (src_id, chunk_idx, source.title, piece),
                    )
                    chunk_idx += 1

            return SourceRecord(
                id=src_id,
                title=source.title,
                origin=source.origin,
                kind=source.kind,
                content_hash=source.content_hash,
                char_count=len(source.text),
                created_at=now,
            )

    def add_sources_to_notebook(self, notebook_id: str, extracted: Iterable[ExtractedSource]) -> list[SourceRecord]:
        if not self.get_notebook(notebook_id):
            raise KeyError(f"Notebook not found: {notebook_id}")
        now = _now_iso()
        records: list[SourceRecord] = []
        for src in extracted:
            rec = self.upsert_source(src)
            records.append(rec)
            with self._connect() as conn:
                conn.execute(
                    "INSERT OR IGNORE INTO notebook_sources (notebook_id, source_id, added_at) VALUES (?, ?, ?)",
                    (notebook_id, rec.id, now),
                )
                conn.execute("UPDATE notebooks SET updated_at = ? WHERE id = ?", (now, notebook_id))
        return records

    def get_notebook_sources(self, notebook_id: str) -> list[tuple[SourceRecord, str]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.id, s.title, s.origin, s.kind, s.content_hash, s.char_count, s.created_at, s.full_text
                FROM sources s
                JOIN notebook_sources ns ON ns.source_id = s.id
                WHERE ns.notebook_id = ?
                ORDER BY ns.added_at ASC, s.title ASC
                """,
                (notebook_id,),
            ).fetchall()
        out: list[tuple[SourceRecord, str]] = []
        for r in rows:
            d = dict(r)
            full_text = d.pop("full_text")
            out.append((SourceRecord(**d), full_text))
        return out

    def _build_fts_query(self, query: str) -> str:
        # Extract alphanumeric words and join with OR for broad recall while BM25 ranks multi-term matches highest
        tokens = re.findall(r"[A-Za-z0-9_]{2,}", query.lower())
        stop = {
            "the", "and", "for", "with", "that", "this", "from", "into", "about", "what",
            "how", "why", "when", "where", "only", "just", "focus", "explain", "make",
            "create", "generate", "video", "audio", "podcast", "explainer", "overview",
        }
        filtered = [t for t in tokens if t not in stop] or tokens
        # Deduplicate while preserving order
        unique = list(dict.fromkeys(filtered))[:16]
        if not unique:
            return ""
        return " OR ".join(f'"{t}"' for t in unique)

    def search_chunks(
        self,
        source_ids: list[str],
        query: str,
        top_k: int = 12,
        expand_neighbors: int = 1,
    ) -> list[ChunkMatch]:
        if not source_ids:
            return []
        placeholders = ",".join("?" for _ in source_ids)
        fts_query = self._build_fts_query(query)

        hits: list[ChunkMatch] = []
        with self._connect() as conn:
            if fts_query:
                rows = conn.execute(
                    f"""
                    SELECT c.id AS chunk_id, c.source_id, s.title AS source_title, s.origin,
                           c.section_title, c.chunk_index, c.text,
                           bm25(chunks_fts, 2.5, 1.0) AS score
                    FROM chunks_fts
                    JOIN chunks c ON c.id = chunks_fts.rowid
                    JOIN sources s ON s.id = c.source_id
                    WHERE chunks_fts MATCH ?
                      AND c.source_id IN ({placeholders})
                    ORDER BY score ASC
                    LIMIT ?
                    """,
                    [fts_query, *source_ids, top_k],
                ).fetchall()
                hits = [ChunkMatch(**dict(r)) for r in rows]

            if not hits:
                # Fallback: take opening chunks from each source so we never return empty
                rows = conn.execute(
                    f"""
                    SELECT c.id AS chunk_id, c.source_id, s.title AS source_title, s.origin,
                           c.section_title, c.chunk_index, c.text, 0.0 AS score
                    FROM chunks c
                    JOIN sources s ON s.id = c.source_id
                    WHERE c.source_id IN ({placeholders})
                    ORDER BY c.source_id, c.chunk_index ASC
                    LIMIT ?
                    """,
                    [*source_ids, top_k],
                ).fetchall()
                hits = [ChunkMatch(**dict(r)) for r in rows]

            if expand_neighbors <= 0 or not hits:
                return hits

            # Expand each hit with adjacent chunks for complete context
            wanted: dict[tuple[str, int], float] = {}
            for h in hits:
                for delta in range(-expand_neighbors, expand_neighbors + 1):
                    idx = h.chunk_index + delta
                    if idx < 0:
                        continue
                    key = (h.source_id, idx)
                    score = h.score if delta == 0 else h.score + 0.25 * abs(delta)
                    if key not in wanted or score < wanted[key]:
                        wanted[key] = score

            expanded: list[ChunkMatch] = []
            for (src_id, idx), sc in wanted.items():
                row = conn.execute(
                    """
                    SELECT c.id AS chunk_id, c.source_id, s.title AS source_title, s.origin,
                           c.section_title, c.chunk_index, c.text
                    FROM chunks c
                    JOIN sources s ON s.id = c.source_id
                    WHERE c.source_id = ? AND c.chunk_index = ?
                    """,
                    (src_id, idx),
                ).fetchone()
                if row:
                    expanded.append(ChunkMatch(**dict(row), score=sc))

        # Order chronologically within each source, prioritizing sources with the best match score
        best_source_score: dict[str, float] = {}
        for m in expanded:
            if m.source_id not in best_source_score or m.score < best_source_score[m.source_id]:
                best_source_score[m.source_id] = m.score

        expanded.sort(key=lambda m: (best_source_score[m.source_id], m.source_id, m.chunk_index))
        return expanded
