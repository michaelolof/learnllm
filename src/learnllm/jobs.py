"""Persistent async job queue for long-running audio and video renders."""

from __future__ import annotations

import asyncio
import traceback
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


class JobRecord(BaseModel):
    id: str
    kind: Literal["audio", "video", "study"]
    title: str
    status: Literal["queued", "running", "completed", "failed"] = "queued"
    stage: str = "queued"
    created_at: str
    updated_at: str
    result: dict[str, Any] | None = None
    error: str | None = None
    logs: list[str] = Field(default_factory=list)


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class JobManager:
    def __init__(self, jobs_dir: Path) -> None:
        self.jobs_dir = jobs_dir
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._tasks: dict[str, asyncio.Task[Any]] = {}

    def _path(self, job_id: str) -> Path:
        return self.jobs_dir / f"{job_id}.json"

    def _save(self, job: JobRecord) -> None:
        job.updated_at = _now_iso()
        tmp = self._path(job.id).with_suffix(".tmp")
        tmp.write_text(job.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(self._path(job.id))

    def get(self, job_id: str) -> JobRecord | None:
        p = self._path(job_id)
        if not p.exists():
            return None
        return JobRecord.model_validate_json(p.read_text(encoding="utf-8"))

    def list_jobs(self, limit: int = 25) -> list[JobRecord]:
        records: list[JobRecord] = []
        for p in sorted(self.jobs_dir.glob("job_*.json"), key=lambda x: x.stat().st_mtime, reverse=True)[:limit]:
            try:
                records.append(JobRecord.model_validate_json(p.read_text(encoding="utf-8")))
            except Exception:
                continue
        return records

    async def submit(
        self,
        kind: Literal["audio", "video", "study"],
        title: str,
        worker: Callable[[Callable[[str], None]], Awaitable[dict[str, Any]]],
        wait: bool = False,
    ) -> JobRecord:
        job_id = f"job_{uuid.uuid4().hex[:10]}"
        now = _now_iso()
        job = JobRecord(
            id=job_id,
            kind=kind,
            title=title,
            status="queued",
            stage="queued",
            created_at=now,
            updated_at=now,
        )
        self._save(job)

        def report(stage: str) -> None:
            job.stage = stage
            job.logs.append(f"[{_now_iso()}] {stage}")
            if len(job.logs) > 80:
                job.logs = job.logs[-80:]
            self._save(job)

        async def _runner() -> None:
            job.status = "running"
            report("starting")
            try:
                res = await worker(report)
                job.status = "completed"
                job.stage = "completed"
                job.result = res
                self._save(job)
            except Exception as exc:
                job.status = "failed"
                job.stage = "failed"
                job.error = f"{exc.__class__.__name__}: {exc}"
                job.logs.append(traceback.format_exc()[-1000:])
                self._save(job)

        task = asyncio.create_task(_runner())
        self._tasks[job_id] = task
        task.add_done_callback(lambda _t: self._tasks.pop(job_id, None))

        if wait:
            await task
            return self.get(job_id) or job
        return job
