from typing import Any

import pytest

from app.worker import tasks
from app.worker.celery_app import MAX_COUNTDOWN_S, QUEUES, VISIBILITY_TIMEOUT_S, celery_app


def test_each_stage_has_its_own_queue() -> None:
    assert QUEUES == ("list", "transcribe", "whisper", "chunk", "embed")
    routes = celery_app.conf.task_routes
    assert routes == {
        "list_channel": {"queue": "list"},
        "transcribe_video": {"queue": "transcribe"},
        "whisper_video": {"queue": "whisper"},
        "chunk_video": {"queue": "chunk"},
        "embed_video": {"queue": "embed"},
    }
    assert {queue.name for queue in celery_app.conf.task_queues} == set(QUEUES)


def test_delivery_settings_follow_the_spec() -> None:
    conf = celery_app.conf
    assert conf.task_acks_late is True
    assert conf.worker_prefetch_multiplier == 1
    assert conf.task_ignore_result is True
    assert conf.broker_transport_options["visibility_timeout"] == VISIBILITY_TIMEOUT_S == 14400


def test_whisper_video_goes_to_its_own_queue() -> None:
    assert celery_app.conf.task_routes["whisper_video"] == {"queue": "whisper"}


def test_whisper_video_has_the_video_retry_policy() -> None:
    task = celery_app.tasks["whisper_video"]
    assert task.max_retries == 5
    assert task.acks_late is True


def test_waits_never_exceed_the_visibility_timeout() -> None:
    # Uma tarefa agendada para o futuro fica `unacked` no worker até a hora de rodar; se a
    # espera passasse do visibility_timeout, o Redis a reentregaria em duplicidade.
    assert MAX_COUNTDOWN_S < VISIBILITY_TIMEOUT_S
    for retries in range(10):
        for roll in (0.0, 0.5, 1.0):
            assert tasks.blocked_countdown(retries, rng=lambda roll=roll: roll) <= MAX_COUNTDOWN_S


@pytest.mark.parametrize(
    ("retries", "roll", "expected"),
    [(0, 0.5, 300), (1, 0.5, 600), (2, 0.5, 1200), (5, 0.5, 1200), (0, 0.0, 240), (0, 1.0, 360)],
)
def test_blocked_countdown_grows_with_jitter_and_is_capped(
    retries: int, roll: float, expected: float
) -> None:
    assert tasks.blocked_countdown(retries, rng=lambda: roll) == pytest.approx(expected)


@pytest.mark.parametrize("task", [tasks.transcribe_video, tasks.chunk_video, tasks.embed_video])
def test_video_tasks_retry_with_backoff_and_a_limit(task: Any) -> None:
    assert task.max_retries == 5
    assert task.autoretry_for == (Exception,)
    assert task.retry_backoff == 2
    assert task.retry_backoff_max == 300
    assert task.retry_jitter is True


def test_transcribe_is_rate_limited() -> None:
    assert tasks.transcribe_video.rate_limit == tasks.settings.transcribe_rate_limit


class FakeConn:
    def __enter__(self) -> "FakeConn":
        return self

    def __exit__(self, *exc: object) -> None:
        return None


@pytest.mark.parametrize(("args", "kwargs"), [(["v1"], {}), ([], {"video_id": "v1"})])
def test_exhausted_retries_mark_the_video_failed(
    monkeypatch: pytest.MonkeyPatch, args: list[str], kwargs: dict[str, str]
) -> None:
    failures: list[tuple[str, str, bool]] = []
    monkeypatch.setattr(tasks, "open_conn", lambda: FakeConn())
    # mark_failed, e não fail_video: a área de apoio (a legenda baixada) fica para o retry_failed.
    monkeypatch.setattr(
        tasks,
        "mark_failed",
        lambda conn, video_id, reason, *, only_pending=False: failures.append(
            (video_id, reason, only_pending)
        ),
    )
    tasks.VideoTask().on_failure(ValueError("boom"), "id", args, kwargs, None)
    assert failures == [("v1", "ValueError: boom", True)]


def test_failing_to_record_the_failure_does_not_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken() -> FakeConn:
        raise RuntimeError("banco fora")

    monkeypatch.setattr(tasks, "open_conn", broken)
    tasks.VideoTask().on_failure(ValueError("boom"), "id", ["v1"], {}, None)  # só loga


@pytest.mark.parametrize(("args", "kwargs"), [(["job-1"], {}), ([], {"job_id": "job-1"})])
def test_a_failed_listing_task_marks_the_job_failed(
    monkeypatch: pytest.MonkeyPatch, args: list[str], kwargs: dict[str, str]
) -> None:
    statuses: list[tuple[str, str, str]] = []
    monkeypatch.setattr(tasks, "open_conn", lambda: FakeConn())
    monkeypatch.setattr(
        tasks,
        "set_job_status",
        lambda conn, job_id, status, error=None: statuses.append((job_id, status, error)),
    )
    tasks.JobTask().on_failure(RuntimeError("banco fora"), "id", args, kwargs, None)
    assert statuses == [("job-1", "failed", "RuntimeError: banco fora")]
