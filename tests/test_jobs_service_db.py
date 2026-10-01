from collections.abc import Iterator
from typing import Any
from uuid import uuid4

import psycopg
import pytest
from psycopg_pool import ConnectionPool

from app.db import create_pool
from app.ingest.channels import ChannelNotFound, InvalidChannelUrl
from app.ingest.jobs import job_progress
from app.ingest.service import JobsUnavailable, PgJobsService
from app.ingest.youtube import YouTubeApiError

pytestmark = pytest.mark.db

ID = "UCM3vJxmuJJkk1r0yzFI9eZg"


class FakeApi:
    def __init__(self, item: dict[str, Any] | None = None, error: Exception | None = None) -> None:
        self.item = item if item is not None else {"id": ID, "snippet": {"title": "Canal Real"}}
        self.error = error

    def channel(
        self, *, channel_id: str | None = None, handle: str | None = None
    ) -> dict[str, Any] | None:
        if self.error is not None:
            raise self.error
        return self.item


@pytest.fixture
def pool(test_db_url: str, db: psycopg.Connection) -> Iterator[ConnectionPool]:
    connection_pool = create_pool(test_db_url, max_size=2)
    yield connection_pool
    connection_pool.close()


def count(db: psycopg.Connection, table: str) -> int:
    return db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


def test_submit_creates_the_channel_and_the_job_and_enqueues_it(
    db: psycopg.Connection, pool: ConnectionPool
) -> None:
    enqueued: list[str] = []
    service = PgJobsService(pool, FakeApi(), enqueued.append)
    submitted = service.submit("@sardinha", 50, True)
    assert (submitted.channel.id, submitted.channel.title) == (ID, "Canal Real")
    assert submitted.status == "queued"
    assert enqueued == [str(submitted.job_id)]
    assert db.execute("SELECT title FROM channels WHERE id = %s", (ID,)).fetchone() == (
        "Canal Real",
    )
    assert db.execute("SELECT max_videos, retry_failed FROM jobs").fetchone() == (50, True)


def test_submit_rejects_an_invalid_url_without_creating_anything(
    db: psycopg.Connection, pool: ConnectionPool
) -> None:
    service = PgJobsService(pool, FakeApi(), lambda job_id: None)
    with pytest.raises(InvalidChannelUrl):
        service.submit("https://example.com", 10, False)
    assert (count(db, "jobs"), count(db, "channels")) == (0, 1)  # só o canal padrão do teste


def test_submit_reports_an_unknown_channel(db: psycopg.Connection, pool: ConnectionPool) -> None:
    class Missing(FakeApi):
        def channel(self, **kwargs: Any) -> None:
            return None

    with pytest.raises(ChannelNotFound):
        PgJobsService(pool, Missing(), lambda job_id: None).submit(f"@{'x' * 3}", 10, False)
    assert count(db, "jobs") == 0


def test_submit_without_a_youtube_key_is_unavailable(pool: ConnectionPool) -> None:
    with pytest.raises(JobsUnavailable, match="YOUTUBE_API_KEY"):
        PgJobsService(pool, None, lambda job_id: None).submit("@sardinha", 10, False)


def test_submit_turns_a_youtube_api_failure_into_unavailable(pool: ConnectionPool) -> None:
    api = FakeApi(error=YouTubeApiError("a YouTube Data API respondeu 403: quotaExceeded"))
    with pytest.raises(JobsUnavailable, match="403"):
        PgJobsService(pool, api, lambda job_id: None).submit("@sardinha", 10, False)


@pytest.mark.parametrize(
    "error", [TimeoutError("timed out"), ConnectionResetError("conexão caiu"), OSError("rede")]
)
def test_submit_turns_a_network_failure_into_unavailable(
    db: psycopg.Connection, pool: ConnectionPool, error: Exception
) -> None:
    with pytest.raises(JobsUnavailable, match="YouTube"):
        PgJobsService(pool, FakeApi(error=error), lambda job_id: None).submit(
            "@sardinha", 10, False
        )
    assert count(db, "jobs") == 0


def test_a_dead_queue_fails_the_job_and_is_unavailable(
    db: psycopg.Connection, pool: ConnectionPool
) -> None:
    def broken(job_id: str) -> None:
        raise ConnectionError("Redis fora do ar")

    with pytest.raises(JobsUnavailable, match="fila"):
        PgJobsService(pool, FakeApi(), broken).submit("@sardinha", 10, False)
    row = db.execute("SELECT status, error FROM jobs").fetchone()
    assert row[0] == "failed" and "fila" in row[1]


def test_get_returns_the_progress_or_none(db: psycopg.Connection, pool: ConnectionPool) -> None:
    service = PgJobsService(pool, FakeApi(), lambda job_id: None)
    submitted = service.submit("@sardinha", 10, False)
    assert service.get(submitted.job_id) == job_progress(db, submitted.job_id)
    assert service.get(uuid4()) is None
