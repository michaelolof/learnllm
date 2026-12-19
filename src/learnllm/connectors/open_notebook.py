"""Optional REST bridge to a running lfnovo/open-notebook server."""

from __future__ import annotations

import hashlib
from typing import Any

import httpx

from learnllm.config import OpenNotebookConfig
from learnllm.ingest.extractors import ExtractedSource, Section


class OpenNotebookConnector:
    def __init__(self, config: OpenNotebookConfig) -> None:
        self.config = config

    @property
    def configured(self) -> bool:
        return bool(self.config.base_url.strip())

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    async def ping(self) -> tuple[bool, str]:
        if not self.configured:
            return False, "Not configured (optional)"
        url = f"{self.config.base_url.rstrip('/')}/api/notebooks"
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(url, headers=self._headers())
                resp.raise_for_status()
            return True, f"Connected to Open Notebook at {self.config.base_url}"
        except Exception as exc:
            return False, f"Unreachable ({exc.__class__.__name__}: {exc})"

    async def list_notebooks(self) -> list[dict[str, Any]]:
        if not self.configured:
            raise RuntimeError("Open Notebook URL is not configured. Set open_notebook.base_url in ~/.learnllm/config.toml.")
        url = f"{self.config.base_url.rstrip('/')}/api/notebooks"
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.get(url, headers=self._headers())
            resp.raise_for_status()
            data = resp.json()
        return data if isinstance(data, list) else data.get("notebooks", [])

    async def pull_notebook_sources(self, remote_notebook_id: str) -> list[ExtractedSource]:
        if not self.configured:
            raise RuntimeError("Open Notebook URL is not configured.")
        base = self.config.base_url.rstrip("/")
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.get(
                f"{base}/api/sources",
                params={"notebook_id": remote_notebook_id},
                headers=self._headers(),
            )
            resp.raise_for_status()
            items = resp.json()
            if isinstance(items, dict):
                items = items.get("sources", [])

        extracted: list[ExtractedSource] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            text = (item.get("full_text") or item.get("content") or "").strip()
            if not text:
                continue
            title = str(item.get("title") or item.get("id") or "Open Notebook Source")
            h = hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()
            extracted.append(
                ExtractedSource(
                    title=title,
                    origin=f"open-notebook://{remote_notebook_id}/{item.get('id', h[:8])}",
                    kind="open_notebook",
                    content_hash=h,
                    text=text,
                    sections=[Section(title=title, content=text, order=0)],
                )
            )
        return extracted
