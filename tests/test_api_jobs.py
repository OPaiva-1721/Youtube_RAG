from dataclasses import replace
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from app.ingest.channels import ChannelInfo, ChannelNotFound, InvalidChannelUrl
from app.ingest.events import SseConfig
from app.ingest.jobs import JobProgress
from app.ingest.service import JobSubmitted, JobsUnavailable
from app.main import AppDeps, create_app, enqueue_list_channel
from app.worker import tasks

JOB_ID = UUID("11111111-1111-1111-1111-111111111111")
CHANNEL = ChannelInfo("UCM3vJxmuJJkk1r0yzFI9eZg", "Canal Real")


class FakeRetriever:
    def invoke(self, input: str) -> list[Document]:
        return []


class FakeJobs:
    def __init__(self, error: Exception | None = None, progress: JobProgress | None = None) -> None:
        self.error, self.progress = error, progress
        self.submitted: list[tuple[str, int, bool]] = []

    def submit(self, url: str, max_videos: int, retry_failed: bool) -> JobSubmitted:
        self.submitted.append((url, max_videos, retry_failed))
        if self.error is not None:
            raise self.error
        return JobSubmitted(JOB_ID, CHANNEL)

    def get(self, job_id: UUID) -> JobProgress | None:
        return self.progress


def progress() -> JobProgress:
    return JobProgress(
        id=JOB_ID,
        channel_id=CHANNEL.id,
        channel_title=CHANNEL.title,
        status="running",
        max_videos=100,
        total=30,
        done=12,
        failed=1,
        pending=17,
        error=None,
        created_at=datetime(2026, 10, 1, 12, 0, tzinfo=UTC),
    )


def client(jobs: FakeJobs | None) -> TestClient:
    deps = AppDeps(retriever=FakeRetriever(), ask_graph=None, check_db=lambda: True, jobs=jobs)
    return TestClient(create_app(deps))


def test_post_channels_creates_a_job_with_202() -> None:
    jobs = FakeJobs()
    with client(jobs) as c:
        response = c.post("/channels", json={"url": " @sardinha "})
    assert response.status_code == 202
    assert response.json() == {
        "job_id": str(JOB_ID),
        "channel": {"id": CHANNEL.id, "title": "Canal Real"},
        "status": "queued",
    }
    assert jobs.submitted == [("@sardinha", 100, False)]  # padrões: 100 vídeos, sem retry_failed


def test_post_channels_passes_the_options() -> None:
    jobs = FakeJobs()
    with client(jobs) as c:
        c.post("/channels", json={"url": "@x", "max_videos": 20, "retry_failed": True})
    assert jobs.submitted == [("@x", 20, True)]


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"url": "   "},
        {"url": "@x", "max_videos": 0},
        {"url": "@x", "max_videos": 501},
        {"url": "@x", "max_videos": "muitos"},
    ],
)
def test_post_channels_validates_the_body(body: dict) -> None:
    jobs = FakeJobs()
    with client(jobs) as c:
        assert c.post("/channels", json=body).status_code == 422
    assert jobs.submitted == []


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (InvalidChannelUrl("URLs /c/ não são suportadas"), 422),
        (ChannelNotFound("canal não encontrado: x"), 404),
        (JobsUnavailable("a fila não está disponível"), 503),
    ],
)
def test_post_channels_maps_errors_to_status_codes(error: Exception, status: int) -> None:
    with client(FakeJobs(error=error)) as c:
        response = c.post("/channels", json={"url": "@x"})
    assert response.status_code == status
    assert response.json()["detail"] == str(error)


def test_post_channels_without_a_jobs_service_is_503() -> None:
    with client(None) as c:
        assert c.post("/channels", json={"url": "@x"}).status_code == 503


def test_get_job_returns_the_progress() -> None:
    with client(FakeJobs(progress=progress())) as c:
        response = c.get(f"/jobs/{JOB_ID}")
    assert response.status_code == 200
    assert response.json() == {
        "id": str(JOB_ID),
        "channel": {"id": CHANNEL.id, "title": "Canal Real"},
        "status": "running",
        "max_videos": 100,
        "total": 30,
        "done": 12,
        "failed": 1,
        "pending": 17,
        "error": None,
        "created_at": "2026-10-01T12:00:00Z",
    }


def test_get_unknown_job_is_404() -> None:
    with client(FakeJobs(progress=None)) as c:
        assert c.get(f"/jobs/{JOB_ID}").status_code == 404


def test_get_job_with_an_invalid_id_is_422() -> None:
    with client(FakeJobs()) as c:
        assert c.get("/jobs/nao-e-um-uuid").status_code == 422


def test_enqueue_sends_the_job_with_a_short_retry_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    # Com o Redis fora, o POST /channels precisa falhar rápido: uma tentativa só, em < 1 s.
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(tasks.list_channel, "apply_async", lambda **kwargs: calls.append(kwargs))
    enqueue_list_channel(str(JOB_ID))
    assert len(calls) == 1
    assert calls[0]["args"] == [str(JOB_ID)]
    assert calls[0]["retry"] is True
    policy = calls[0]["retry_policy"]
    assert policy["max_retries"] == 1
    assert policy["interval_max"] < 1


class SequenceJobs(FakeJobs):
    """`get` devolve os progressos em sequência (o último se repete); None = não existe."""

    def __init__(self, items: list[JobProgress | None | Exception]) -> None:
        super().__init__()
        self.items = list(items)

    def get(self, job_id: UUID) -> JobProgress | None:
        item = self.items.pop(0) if len(self.items) > 1 else self.items[0]
        if isinstance(item, Exception):
            raise item
        return item


def sse_client(jobs: FakeJobs | None) -> TestClient:
    fast = SseConfig(interval_s=0.0, max_s=5.0, heartbeat_s=1000.0)
    deps = AppDeps(
        retriever=FakeRetriever(), ask_graph=None, check_db=lambda: True, jobs=jobs, jobs_sse=fast
    )
    return TestClient(create_app(deps))


def names(body: str) -> list[str]:
    return [line.removeprefix("event: ") for line in body.splitlines() if line.startswith("event:")]


def finished() -> JobProgress:
    return replace(progress(), status="done", done=30, failed=1, pending=0)


def get_events(jobs: FakeJobs | None, job_id: str = str(JOB_ID)) -> Any:
    # `with` roda o lifespan do app (é nele que as dependências falsas são instaladas)
    with sse_client(jobs) as c:
        return c.get(f"/jobs/{job_id}/events")


def test_events_streams_progress_until_the_job_ends() -> None:
    jobs = SequenceJobs([progress(), replace(progress(), done=13, pending=16), finished()])
    response = get_events(jobs)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert names(response.text) == ["progress", "progress", "end"]


def test_events_of_a_finished_job_is_just_end() -> None:
    assert names(get_events(SequenceJobs([finished()])).text) == ["end"]


def test_events_unknown_job_is_404_before_the_stream() -> None:
    assert get_events(SequenceJobs([None])).status_code == 404


def test_events_invalid_uuid_is_422() -> None:
    assert get_events(SequenceJobs([None]), "nao-e-uuid").status_code == 422


def test_events_without_jobs_service_is_503() -> None:
    assert get_events(None).status_code == 503


def test_events_database_down_on_first_read_is_503() -> None:
    assert get_events(SequenceJobs([RuntimeError("banco caiu")])).status_code == 503


def test_events_database_down_midway_is_an_error_event() -> None:
    response = get_events(SequenceJobs([progress(), RuntimeError("banco caiu")]))
    assert response.status_code == 200
    assert names(response.text) == ["progress", "error"]
