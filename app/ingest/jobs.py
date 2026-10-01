"""Jobs de ingestão: criação, vínculo com os vídeos e progresso (calculado a cada leitura)."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Literal
from uuid import UUID

import psycopg
from psycopg.rows import dict_row

StoredStatus = Literal["queued", "listing", "listed", "failed"]
JobStatus = Literal["queued", "listing", "running", "done", "failed"]


@dataclass(frozen=True)
class JobRow:
    id: UUID
    channel_id: str
    max_videos: int
    retry_failed: bool


@dataclass(frozen=True)
class JobProgress:
    id: UUID
    channel_id: str
    channel_title: str
    status: JobStatus
    max_videos: int
    total: int
    done: int
    failed: int
    pending: int
    error: str | None
    created_at: datetime


def _uuid(value: UUID | str) -> UUID:
    return value if isinstance(value, UUID) else UUID(value)


def derive_status(stored: str, pending: int) -> JobStatus:
    """O status que a API mostra. `listed` só diz que a listagem acabou: dali em diante o job
    está `running` enquanto houver vídeo pendente e `done` quando não houver."""
    if stored == "listed":
        return "running" if pending > 0 else "done"
    return stored  # type: ignore[return-value]  # queued, listing e failed passam direto


def create_job(
    conn: psycopg.Connection, channel_id: str, max_videos: int, retry_failed: bool
) -> UUID:
    row = conn.execute(
        "INSERT INTO jobs (channel_id, max_videos, retry_failed) VALUES (%s, %s, %s) RETURNING id",
        (channel_id, max_videos, retry_failed),
    ).fetchone()
    return row[0]


def get_job(conn: psycopg.Connection, job_id: UUID | str) -> JobRow | None:
    row = conn.execute(
        "SELECT id, channel_id, max_videos, retry_failed FROM jobs WHERE id = %s",
        (_uuid(job_id),),
    ).fetchone()
    return JobRow(*row) if row else None


def set_job_status(
    conn: psycopg.Connection, job_id: UUID | str, status: StoredStatus, error: str | None = None
) -> None:
    conn.execute(
        "UPDATE jobs SET status = %s, error = %s, updated_at = now() WHERE id = %s",
        (status, error, _uuid(job_id)),
    )


def link_videos(conn: psycopg.Connection, job_id: UUID | str, video_ids: Sequence[str]) -> None:
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO job_videos (job_id, video_id) VALUES (%s, %s) ON CONFLICT DO NOTHING",
            [(_uuid(job_id), video_id) for video_id in video_ids],
        )


PROGRESS_SQL = """
SELECT j.id, j.channel_id, c.title AS channel_title, j.status, j.max_videos, j.error,
       j.created_at,
       count(v.id) AS total,
       count(*) FILTER (WHERE v.status = 'done') AS done,
       count(*) FILTER (WHERE v.status = 'failed') AS failed,
       count(*) FILTER (WHERE v.status = 'pending') AS pending
FROM jobs j
JOIN channels c ON c.id = j.channel_id
LEFT JOIN job_videos jv ON jv.job_id = j.id
LEFT JOIN videos v ON v.id = jv.video_id
WHERE j.id = %s
GROUP BY j.id, c.title
"""


def job_progress(conn: psycopg.Connection, job_id: UUID | str) -> JobProgress | None:
    with conn.cursor(row_factory=dict_row) as cur:
        row = cur.execute(PROGRESS_SQL, (_uuid(job_id),)).fetchone()
    if row is None:
        return None
    return JobProgress(
        id=row["id"],
        channel_id=row["channel_id"],
        channel_title=row["channel_title"],
        status=derive_status(row["status"], row["pending"]),
        max_videos=row["max_videos"],
        total=row["total"],
        done=row["done"],
        failed=row["failed"],
        pending=row["pending"],
        error=row["error"],
        created_at=row["created_at"],
    )
