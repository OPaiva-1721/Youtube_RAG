from collections.abc import Callable
from datetime import UTC, datetime

import psycopg
import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings

from app.ingest.chunking import ChunkingParams, chunk_segments
from app.ingest.pipeline import IngestSummary, ingest, mark_failed, save_chunks, upsert_videos
from app.ingest.transcript import Segment, Transcript, TranscriptUnavailable, YouTubeBlocked
from app.ingest.youtube import VideoMeta

pytestmark = pytest.mark.db
PARAMS = ChunkingParams()


def meta(video_id: str, day: int) -> VideoMeta:
    published = datetime(2026, 9, day, tzinfo=UTC)
    return VideoMeta(id=video_id, title=f"Vídeo {video_id}", published_at=published, duration_s=600)


class FakeLister:
    def __init__(self, videos: list[VideoMeta]) -> None:
        self.videos = videos

    def list_recent(self, max_videos: int) -> list[VideoMeta]:
        return self.videos[:max_videos]


def speech(seconds: int) -> Transcript:
    """Fala contínua de `seconds` segundos, em segmentos de 3 s."""
    segments = [Segment(float(t), float(t + 3), f"palavra{t}") for t in range(0, seconds, 3)]
    return Transcript(segments, "auto")


class FakeProvider:
    """Para cada vídeo, devolve a transcrição ou levanta a exceção configurada."""

    def __init__(self, outcomes: dict[str, Transcript | Exception]) -> None:
        self.outcomes = outcomes
        self.calls: list[str] = []

    def fetch(self, video_id: str) -> Transcript:
        self.calls.append(video_id)
        outcome = self.outcomes[video_id]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def fake_embeddings() -> Embeddings:
    return DeterministicFakeEmbedding(size=1024)


def run(
    db: psycopg.Connection,
    lister: FakeLister,
    provider: FakeProvider,
    load_embeddings: Callable[[], Embeddings] = fake_embeddings,
    *,
    retry_failed: bool = False,
) -> IngestSummary:
    return ingest(
        db,
        lister,
        provider,
        load_embeddings,
        PARAMS,
        channel_id="UCtest",
        max_videos=10,
        retry_failed=retry_failed,
    )


def scalar(db: psycopg.Connection, sql: str) -> object:
    return db.execute(sql).fetchone()[0]


def statuses(db: psycopg.Connection) -> dict[str, str]:
    return dict(db.execute("SELECT id, status FROM videos").fetchall())


def test_ingests_videos_and_marks_them_done(db: psycopg.Connection) -> None:
    provider = FakeProvider({"a": speech(300), "b": speech(120)})
    summary = run(db, FakeLister([meta("a", 2), meta("b", 1)]), provider)
    assert summary == IngestSummary(done=2, failed=0, skipped=0, interrupted=False)
    assert statuses(db) == {"a": "done", "b": "done"}
    assert scalar(db, "SELECT count(*) FROM chunks WHERE video_id = 'a'") > 1
    assert scalar(db, "SELECT transcript_source FROM videos WHERE id = 'a'") == "auto"


def test_second_run_reprocesses_nothing_and_duplicates_nothing(db: psycopg.Connection) -> None:
    lister = FakeLister([meta("a", 2), meta("b", 1)])
    provider = FakeProvider({"a": speech(300), "b": speech(120)})
    run(db, lister, provider)
    chunks_before = scalar(db, "SELECT count(*) FROM chunks")
    summary = run(db, lister, provider)
    assert summary == IngestSummary(done=0, failed=0, skipped=2, interrupted=False)
    assert scalar(db, "SELECT count(*) FROM chunks") == chunks_before
    assert provider.calls == ["a", "b"]  # a segunda execução nem busca as legendas


def test_model_is_not_loaded_when_nothing_is_pending(db: psycopg.Connection) -> None:
    lister = FakeLister([meta("a", 1)])
    provider = FakeProvider({"a": speech(120)})
    run(db, lister, provider)
    loads: list[int] = []

    def counting_loader() -> Embeddings:
        loads.append(1)
        return fake_embeddings()

    run(db, lister, provider, counting_loader)
    assert loads == []


def test_video_without_captions_fails_and_the_rest_continues(db: psycopg.Connection) -> None:
    lister = FakeLister([meta("a", 3), meta("nocap", 2), meta("b", 1)])
    provider = FakeProvider(
        {
            "a": speech(120),
            "nocap": TranscriptUnavailable("sem legenda em português"),
            "b": speech(120),
        }
    )
    summary = run(db, lister, provider)
    assert (summary.done, summary.failed) == (2, 1)
    row = db.execute("SELECT status, error FROM videos WHERE id = 'nocap'").fetchone()
    assert row == ("failed", "sem legenda em português")
    assert scalar(db, "SELECT count(*) FROM chunks WHERE video_id = 'nocap'") == 0


def test_empty_transcript_is_a_failure_not_a_video_without_chunks(
    db: psycopg.Connection,
) -> None:
    provider = FakeProvider({"music": Transcript([], "auto")})
    run(db, FakeLister([meta("music", 1)]), provider)
    assert db.execute("SELECT status, error FROM videos").fetchone() == ("failed", "legenda vazia")


class BrokenEmbeddings(DeterministicFakeEmbedding):
    """Devolve um vetor com dimensão errada no 2º chunk: o INSERT falha no meio."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = super().embed_documents(texts)
        vectors[1] = vectors[1][:3]
        return vectors


def test_failure_in_the_middle_of_saving_leaves_no_partial_chunks(db: psycopg.Connection) -> None:
    provider = FakeProvider({"a": speech(300)})
    summary = run(db, FakeLister([meta("a", 1)]), provider, lambda: BrokenEmbeddings(size=1024))
    assert summary.failed == 1
    assert scalar(db, "SELECT count(*) FROM chunks") == 0
    status, error = db.execute("SELECT status, error FROM videos").fetchone()
    assert status == "failed"
    assert error.startswith("DataException")


def test_youtube_blocking_stops_the_run_and_keeps_the_rest_pending(
    db: psycopg.Connection,
) -> None:
    lister = FakeLister([meta("a", 3), meta("b", 2), meta("c", 1)])
    provider = FakeProvider(
        {"a": speech(120), "b": YouTubeBlocked("RequestBlocked"), "c": speech(120)}
    )
    summary = run(db, lister, provider)
    assert summary.interrupted is True
    assert statuses(db) == {"a": "done", "b": "pending", "c": "pending"}
    assert provider.calls == ["a", "b"]


def test_retry_failed_reprocesses_failed_videos(db: psycopg.Connection) -> None:
    lister = FakeLister([meta("a", 1)])
    run(db, lister, FakeProvider({"a": TranscriptUnavailable("sem legenda em português")}))
    summary = run(db, lister, FakeProvider({"a": speech(120)}), retry_failed=True)
    assert summary.done == 1
    assert db.execute("SELECT status, error FROM videos").fetchone() == ("done", None)


def test_failed_videos_are_skipped_without_the_retry_flag(db: psycopg.Connection) -> None:
    lister = FakeLister([meta("a", 1)])
    run(db, lister, FakeProvider({"a": TranscriptUnavailable("sem legenda em português")}))
    provider = FakeProvider({"a": speech(120)})
    summary = run(db, lister, provider)
    assert (summary.done, summary.skipped) == (0, 1)
    assert provider.calls == []


def test_saving_chunks_again_replaces_instead_of_duplicating(db: psycopg.Connection) -> None:
    upsert_videos(db, [meta("a", 1)], "UCtest")
    chunks = chunk_segments(speech(300).segments, PARAMS)
    vectors = fake_embeddings().embed_documents([chunk.text for chunk in chunks])
    save_chunks(db, "a", chunks, vectors, "auto")
    save_chunks(db, "a", chunks, vectors, "auto")
    assert scalar(db, "SELECT count(*) FROM chunks") == len(chunks)


def test_upsert_updates_metadata_and_keeps_status(db: psycopg.Connection) -> None:
    upsert_videos(db, [meta("a", 1)], "UCtest")
    db.execute("UPDATE videos SET status = 'done'")
    upsert_videos(
        db, [VideoMeta("a", "Título novo", datetime(2026, 9, 1, tzinfo=UTC), 700)], "UCtest"
    )
    row = db.execute("SELECT title, duration_s, status FROM videos").fetchone()
    assert row == ("Título novo", 700, "done")


def test_videos_are_processed_newest_first(db: psycopg.Connection) -> None:
    provider = FakeProvider({"old": speech(60), "new": speech(60)})
    run(db, FakeLister([meta("old", 1), meta("new", 5)]), provider)
    assert provider.calls == ["new", "old"]


def test_saving_chunks_removes_the_work_row_in_the_same_transaction(
    db: psycopg.Connection,
) -> None:
    upsert_videos(db, [meta("a", 1)], "UCtest")
    db.execute("INSERT INTO video_work (video_id, transcript_source) VALUES ('a', 'auto')")
    chunks = chunk_segments(speech(120).segments, PARAMS)
    vectors = fake_embeddings().embed_documents([c.text for c in chunks])
    save_chunks(db, "a", chunks, vectors, "auto")
    assert scalar(db, "SELECT count(*) FROM video_work") == 0
    assert statuses(db) == {"a": "done"}


@pytest.mark.parametrize(("only_pending", "expected"), [(False, "failed"), (True, "done")])
def test_mark_failed_only_pending_never_demotes_a_finished_video(
    db: psycopg.Connection, only_pending: bool, expected: str
) -> None:
    upsert_videos(db, [meta("a", 1)], "UCtest")
    db.execute("UPDATE videos SET status = 'done'")
    mark_failed(db, "a", "motivo", only_pending=only_pending)
    assert statuses(db) == {"a": expected}


def test_mark_failed_only_pending_fails_a_pending_video(db: psycopg.Connection) -> None:
    upsert_videos(db, [meta("a", 1)], "UCtest")
    mark_failed(db, "a", "motivo", only_pending=True)
    assert db.execute("SELECT status, error FROM videos").fetchone() == ("failed", "motivo")
