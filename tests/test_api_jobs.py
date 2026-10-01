from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from app.ingest.channels import ChannelInfo, ChannelNotFound, InvalidChannelUrl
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
