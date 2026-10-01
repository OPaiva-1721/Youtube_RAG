import asyncio
import json
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from uuid import UUID

from app.ingest.events import SseConfig, job_events
from app.ingest.jobs import JobProgress, JobStatus

JOB_ID = UUID("11111111-1111-1111-1111-111111111111")
CFG = SseConfig(interval_s=1.0, max_s=100.0, heartbeat_s=15.0)

Read = Callable[[], Awaitable[JobProgress | None]]
Disconnected = Callable[[], Awaitable[bool]]


def snap(
    status: JobStatus = "running",
    done: int = 0,
    failed: int = 0,
    pending: int = 5,
    error: str | None = None,
) -> JobProgress:
    return JobProgress(
        id=JOB_ID,
        channel_id="UCx",
        channel_title="Canal",
        status=status,
        max_videos=100,
        total=done + failed + pending,
        done=done,
        failed=failed,
        pending=pending,
        error=error,
        created_at=datetime(2026, 10, 1, tzinfo=UTC),
    )


class Clock:
    """Relógio falso: o `sleep` falso só avança o tempo, então nada espera de verdade."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += seconds


def reader(items: list[JobProgress | Exception | None]) -> Read:
    """Devolve os itens em sequência (o último se repete); uma exceção é levantada."""
    queue = list(items)

    async def read() -> JobProgress | None:
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, Exception):
            raise item
        return item

    return read


async def never_disconnected() -> bool:
    return False


def run(
    first: JobProgress,
    read: Read,
    disconnected: Disconnected = never_disconnected,
    cfg: SseConfig = CFG,
) -> list[str]:
    clock = Clock()

    async def collect() -> list[str]:
        return [
            chunk
            async for chunk in job_events(
                first, read, disconnected, cfg, clock=clock, sleep=clock.sleep
            )
        ]

    return asyncio.run(collect())


def parse(chunk: str) -> tuple[str, dict]:
    name, data = chunk.strip().split("\n")
    return name.removeprefix("event: "), json.loads(data.removeprefix("data: "))


def names(chunks: list[str]) -> list[str]:
    return [parse(c)[0] for c in chunks if c.startswith("event:")]


def test_emits_progress_only_when_something_changes() -> None:
    first = snap(done=1, pending=4)
    read = reader(
        [snap(done=1, pending=4), snap(done=2, pending=3), snap("done", done=5, pending=0)]
    )
    chunks = run(first, read)
    assert names(chunks) == ["progress", "progress", "end"]
    events = [parse(c) for c in chunks]
    assert events[0][1] == {
        "status": "running",
        "total": 5,
        "done": 1,
        "failed": 0,
        "pending": 4,
        "error": None,
    }
    assert events[1][1]["done"] == 2
    assert events[2][1]["status"] == "done"


def test_finished_job_sends_only_end() -> None:
    chunks = run(snap("done", done=5, pending=0), reader([snap("done", done=5, pending=0)]))
    assert names(chunks) == ["end"]


def test_failed_job_ends_with_the_error() -> None:
    first = snap("failed", pending=0, error="a fila não está disponível")
    name, data = parse(run(first, reader([first]))[0])
    assert (name, data["status"], data["error"]) == ("end", "failed", "a fila não está disponível")


def test_stops_when_the_client_disconnects() -> None:
    calls = 0

    async def disconnected() -> bool:
        nonlocal calls
        calls += 1
        return calls >= 2

    chunks = run(snap(), reader([snap()]), disconnected)
    assert names(chunks) == ["progress"]  # 1 só: depois o cliente foi embora
    assert calls == 2


def test_timeout_closes_the_stream() -> None:
    cfg = SseConfig(interval_s=1.0, max_s=5.0, heartbeat_s=1000.0)
    assert names(run(snap(), reader([snap()]), cfg=cfg)) == ["progress", "timeout"]


def test_heartbeat_when_nothing_changes() -> None:
    cfg = SseConfig(interval_s=1.0, max_s=100.0, heartbeat_s=3.0)
    read = reader([snap(), snap(), snap(), snap(), snap(), snap("done", done=5, pending=0)])
    chunks = run(snap(), read, cfg=cfg)
    assert ": keep-alive\n\n" in chunks
    assert names(chunks)[-1] == "end"


def test_read_failure_becomes_an_error_event() -> None:
    assert names(run(snap(), reader([RuntimeError("banco caiu")]))) == ["progress", "error"]


def test_job_deleted_midway_becomes_an_error_event() -> None:
    assert names(run(snap(), reader([None]))) == ["progress", "error"]
