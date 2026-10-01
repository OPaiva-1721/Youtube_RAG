from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime

import psycopg
import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings
from psycopg.types.json import Jsonb

from app.db import connect
from app.ingest.jobs import create_job, job_progress
from app.ingest.transcript import (
    NoCaptions,
    Segment,
    Transcript,
    TranscriptUnavailable,
    YouTubeBlocked,
)
from app.ingest.youtube import TransientYouTubeError, VideoMeta, YouTubeApiError
from app.worker import tasks
from app.worker.celery_app import celery_app

pytestmark = pytest.mark.db


def meta(video_id: str, day: int) -> VideoMeta:
    return VideoMeta(video_id, f"Vídeo {video_id}", datetime(2026, 9, day, tzinfo=UTC), 600)


def speech(seconds: int = 150) -> Transcript:
    segments = [Segment(float(t), float(t + 3), f"palavra{t}") for t in range(0, seconds, 3)]
    return Transcript(segments, "auto")


class FakeLister:
    """`errors` são levantados um por chamada, em ordem; depois a listagem funciona."""

    def __init__(self, videos: list[VideoMeta], *errors: Exception) -> None:
        self.videos, self.errors = videos, list(errors)
        self.calls = 0

    def list_recent(self, max_videos: int) -> list[VideoMeta]:
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return self.videos[:max_videos]


class FakeProvider:
    def __init__(self, outcomes: dict[str, Transcript | Exception]) -> None:
        self.outcomes = outcomes
        self.calls: list[str] = []

    def fetch(self, video_id: str) -> Transcript:
        self.calls.append(video_id)
        outcome = self.outcomes[video_id]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class FlakyEmbeddings(DeterministicFakeEmbedding):
    """Falha nas primeiras `failures_left` chamadas e depois funciona. É um modelo pydantic:
    os atributos novos precisam ser declarados como campos."""

    failures_left: int = 0
    calls: int = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        if self.failures_left > 0:
            self.failures_left -= 1
            raise RuntimeError("falha transitória nos embeddings")
        return super().embed_documents(texts)


@dataclass
class World:
    lister: FakeLister = field(default_factory=lambda: FakeLister([]))
    provider: FakeProvider = field(default_factory=lambda: FakeProvider({}))
    whisper: FakeProvider = field(default_factory=lambda: FakeProvider({}))
    embeddings: Embeddings = field(default_factory=lambda: DeterministicFakeEmbedding(size=1024))


@pytest.fixture
def world(
    monkeypatch: pytest.MonkeyPatch, test_db_url: str, db: psycopg.Connection
) -> Iterator[World]:
    """Roda as tarefas em modo eager (uma depois da outra, dentro do teste, sem Redis). Com
    `task_eager_propagates` no padrão `False`, os retries são reexecutados (sem esperar o
    countdown) e as falhas finais chamam o `on_failure`, como no worker de verdade."""
    w = World()
    monkeypatch.setattr(tasks, "open_conn", lambda: connect(test_db_url))
    monkeypatch.setattr(tasks, "get_lister", lambda channel_id: w.lister)
    monkeypatch.setattr(tasks, "get_provider", lambda: w.provider)
    monkeypatch.setattr(tasks, "get_whisper", lambda: w.whisper)
    monkeypatch.setattr(tasks, "get_embeddings", lambda: w.embeddings)
    before = celery_app.conf.task_always_eager
    celery_app.conf.task_always_eager = True
    yield w
    celery_app.conf.task_always_eager = before


def start_job(db: psycopg.Connection, max_videos: int = 10, retry_failed: bool = False) -> str:
    job_id = str(create_job(db, "UCtest", max_videos, retry_failed))
    tasks.list_channel.delay(job_id)
    return job_id


def statuses(db: psycopg.Connection) -> dict[str, str]:
    return dict(db.execute("SELECT id, status FROM videos").fetchall())


def test_the_whole_pipeline_ingests_the_videos(db: psycopg.Connection, world: World) -> None:
    world.lister = FakeLister([meta("a", 2), meta("b", 1)])
    world.provider = FakeProvider({"a": speech(), "b": speech(90)})
    job_id = start_job(db)
    assert statuses(db) == {"a": "done", "b": "done"}
    assert db.execute("SELECT count(*) FROM chunks").fetchone()[0] > 2
    assert db.execute("SELECT count(*) FROM video_work").fetchone() == (0,)
    progress = job_progress(db, job_id)
    assert (progress.status, progress.total, progress.done) == ("done", 2, 2)


def test_video_without_captions_fails_and_the_job_still_finishes(
    db: psycopg.Connection, world: World
) -> None:
    world.lister = FakeLister([meta("a", 2), meta("b", 1)])
    world.provider = FakeProvider({"a": TranscriptUnavailable("sem legenda"), "b": speech()})
    job_id = start_job(db)
    assert statuses(db) == {"a": "failed", "b": "done"}
    progress = job_progress(db, job_id)
    assert (progress.status, progress.done, progress.failed) == ("done", 1, 1)
    assert world.provider.calls == ["a", "b"]  # sem retry para falha permanente


def test_a_failed_listing_fails_the_job_without_retrying(
    db: psycopg.Connection, world: World
) -> None:
    world.lister = FakeLister([], YouTubeApiError("a YouTube Data API respondeu 403"))
    job_id = start_job(db)
    progress = job_progress(db, job_id)
    assert progress.status == "failed"
    assert "403" in progress.error
    assert statuses(db) == {}
    assert world.lister.calls == 1  # cota/chave: sem retry


def test_a_transient_listing_error_is_retried(db: psycopg.Connection, world: World) -> None:
    world.lister = FakeLister(
        [meta("a", 1)], TransientYouTubeError("a YouTube Data API respondeu 503")
    )
    world.provider = FakeProvider({"a": speech()})
    job_id = start_job(db)
    assert world.lister.calls == 2  # falhou com 503 e passou na 2ª tentativa
    assert job_progress(db, job_id).status == "done"
    assert statuses(db) == {"a": "done"}


def test_blocked_youtube_exhausts_retries_and_fails_the_video(
    db: psycopg.Connection, world: World
) -> None:
    world.lister = FakeLister([meta("a", 1)])
    world.provider = FakeProvider({"a": YouTubeBlocked("IpBlocked")})
    job_id = start_job(db)
    assert world.provider.calls == ["a"] * 6  # a tentativa inicial + 5 retries
    assert statuses(db) == {"a": "failed"}
    assert db.execute("SELECT error FROM videos WHERE id = 'a'").fetchone() == (
        "YouTubeBlocked: IpBlocked",
    )
    assert job_progress(db, job_id).status == "done"  # o job termina, com 1 falha


def test_embedding_retry_does_not_download_the_transcript_again(
    db: psycopg.Connection, world: World
) -> None:
    flaky = FlakyEmbeddings(size=1024, failures_left=2)
    world.embeddings = flaky
    world.lister = FakeLister([meta("a", 1)])
    world.provider = FakeProvider({"a": speech()})
    start_job(db)
    assert statuses(db) == {"a": "done"}
    assert flaky.calls == 3  # falhou 2 vezes e passou na 3ª
    assert world.provider.calls == ["a"]  # a legenda foi baixada UMA vez só


def test_exhausted_embedding_retries_keep_the_transcript_for_retry_failed(
    db: psycopg.Connection, world: World
) -> None:
    world.embeddings = FlakyEmbeddings(size=1024, failures_left=100)  # nunca funciona
    world.lister = FakeLister([meta("a", 1)])
    world.provider = FakeProvider({"a": speech()})
    start_job(db)
    assert statuses(db) == {"a": "failed"}
    # A legenda baixada continua na área de apoio...
    assert db.execute("SELECT segments IS NOT NULL FROM video_work").fetchall() == [(True,)]
    # ...e o retry_failed a reaproveita, sem baixar de novo.
    world.embeddings = DeterministicFakeEmbedding(size=1024)
    start_job(db, retry_failed=True)
    assert statuses(db) == {"a": "done"}
    assert world.provider.calls == ["a"]


def test_a_late_failure_does_not_demote_a_done_video(db: psycopg.Connection, world: World) -> None:
    # Uma cópia atrasada da mensagem esgota os retries depois que outra já concluiu o vídeo.
    world.lister = FakeLister([meta("a", 1)])
    world.provider = FakeProvider({"a": speech()})
    start_job(db)
    tasks.VideoTask().on_failure(RuntimeError("tarde demais"), "id", ["a"], {}, None)
    assert statuses(db) == {"a": "done"}
    assert db.execute("SELECT error FROM videos").fetchone() == (None,)


def test_duplicate_message_is_a_noop(db: psycopg.Connection, world: World) -> None:
    world.lister = FakeLister([meta("a", 1)])
    world.provider = FakeProvider({"a": speech()})
    start_job(db)
    chunks_before = db.execute("SELECT count(*) FROM chunks").fetchone()[0]
    for task in (tasks.transcribe_video, tasks.chunk_video, tasks.embed_video):
        task.delay("a")  # a fila entregou a mesma mensagem de novo
    assert world.provider.calls == ["a"]
    assert db.execute("SELECT count(*) FROM chunks").fetchone()[0] == chunks_before
    assert statuses(db) == {"a": "done"}


def test_resubmitting_resumes_from_the_work_row(db: psycopg.Connection, world: World) -> None:
    # Um vídeo que parou depois da transcrição (por exemplo, o banco caiu): a linha de apoio
    # tem a legenda, e reenviar o canal continua dali, sem baixar de novo.
    db.execute(
        "INSERT INTO videos (id, title, published_at, channel_id, duration_s)"
        " VALUES ('a', 'Vídeo a', now(), 'UCtest', 600)"
    )
    segments = [
        {"start": float(t), "end": float(t + 3), "text": f"palavra{t}"} for t in range(0, 150, 3)
    ]
    db.execute(
        "INSERT INTO video_work (video_id, transcript_source, segments) VALUES ('a', 'manual', %s)",
        (Jsonb(segments),),
    )
    world.lister = FakeLister([meta("a", 1)])
    world.provider = FakeProvider({})  # qualquer download seria um KeyError
    start_job(db)
    assert statuses(db) == {"a": "done"}
    assert world.provider.calls == []
    assert db.execute("SELECT transcript_source FROM videos WHERE id = 'a'").fetchone() == (
        "manual",
    )


def test_retry_failed_reprocesses_failed_videos(db: psycopg.Connection, world: World) -> None:
    world.lister = FakeLister([meta("a", 1)])
    world.provider = FakeProvider({"a": TranscriptUnavailable("sem legenda")})
    start_job(db)
    assert statuses(db) == {"a": "failed"}
    world.provider = FakeProvider({"a": speech()})  # a legenda apareceu
    job_id = start_job(db, retry_failed=True)
    assert statuses(db) == {"a": "done"}
    assert job_progress(db, job_id).status == "done"


# --- whisper --------------------------------------------------------------------------------


def test_a_video_without_captions_goes_through_whisper_and_is_ingested(
    db: psycopg.Connection, world: World
) -> None:
    world.lister = FakeLister([meta("a", 2)])
    world.provider = FakeProvider({"a": NoCaptions("sem legenda em português")})
    world.whisper = FakeProvider({"a": Transcript(speech().segments, "whisper")})
    start_job(db)
    assert statuses(db) == {"a": "done"}
    source = db.execute("SELECT transcript_source FROM videos WHERE id = 'a'").fetchone()
    assert source == ("whisper",)
    assert world.whisper.calls == ["a"]


def test_a_long_video_fails_in_the_whisper_stage_without_transcribing(
    db: psycopg.Connection, world: World
) -> None:
    world.lister = FakeLister([VideoMeta("a", "Vídeo a", datetime(2026, 9, 2, tzinfo=UTC), 6000)])
    world.provider = FakeProvider({"a": NoCaptions("sem legenda em português")})
    start_job(db)
    assert statuses(db) == {"a": "failed"}
    assert world.whisper.calls == []


def test_whisper_disabled_fails_a_video_without_captions(
    db: psycopg.Connection, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tasks.settings, "whisper_enabled", False)
    world.lister = FakeLister([meta("a", 2)])
    world.provider = FakeProvider({"a": NoCaptions("sem legenda em português")})
    start_job(db)
    assert statuses(db) == {"a": "failed"}
    assert world.whisper.calls == []


def test_a_blocked_audio_download_is_retried_and_then_succeeds(
    db: psycopg.Connection, world: World
) -> None:
    world.lister = FakeLister([meta("a", 2)])
    world.provider = FakeProvider({"a": NoCaptions("sem legenda em português")})
    outcomes = iter([YouTubeBlocked("yt-dlp"), Transcript(speech().segments, "whisper")])

    class Flaky:
        calls = 0

        def fetch(self, video_id: str) -> Transcript:
            Flaky.calls += 1
            outcome = next(outcomes)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    world.whisper = Flaky()  # type: ignore[assignment]
    start_job(db)
    assert statuses(db) == {"a": "done"}
    assert Flaky.calls == 2
