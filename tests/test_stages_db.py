from datetime import UTC, datetime

import psycopg
import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings
from psycopg.types.json import Jsonb

from app.ingest.chunking import ChunkingParams
from app.ingest.jobs import create_job, get_job, job_progress
from app.ingest.stages import (
    chunk_stage,
    embed_stage,
    fail_video,
    list_stage,
    transcribe_stage,
    video_status,
    whisper_stage,
)
from app.ingest.transcript import (
    NoCaptions,
    Segment,
    Transcript,
    TranscriptUnavailable,
    YouTubeBlocked,
)
from app.ingest.youtube import VideoMeta

pytestmark = pytest.mark.db
PARAMS = ChunkingParams()


def meta(video_id: str, day: int) -> VideoMeta:
    return VideoMeta(video_id, f"Vídeo {video_id}", datetime(2026, 9, day, tzinfo=UTC), 600)


class FakeLister:
    def __init__(self, videos: list[VideoMeta]) -> None:
        self.videos = videos

    def list_recent(self, max_videos: int) -> list[VideoMeta]:
        return self.videos[:max_videos]


def speech(seconds: int) -> Transcript:
    segments = [Segment(float(t), float(t + 3), f"palavra{t}") for t in range(0, seconds, 3)]
    return Transcript(segments, "auto")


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


def pending_video(db: psycopg.Connection, video_id: str = "a", status: str = "pending") -> None:
    db.execute(
        "INSERT INTO videos (id, title, published_at, channel_id, status)"
        " VALUES (%s, %s, now(), 'UCtest', %s)",
        (video_id, f"Vídeo {video_id}", status),
    )


def work(db: psycopg.Connection, video_id: str = "a") -> dict[str, object] | None:
    row = db.execute(
        "SELECT transcript_source, segments, chunks FROM video_work WHERE video_id = %s",
        (video_id,),
    ).fetchone()
    return None if row is None else {"source": row[0], "segments": row[1], "chunks": row[2]}


# --- listar ---------------------------------------------------------------------------------


def test_list_stage_links_videos_and_returns_the_pending_ones(db: psycopg.Connection) -> None:
    pending_video(db, "old", "done")  # já processado antes
    job_id = create_job(db, "UCtest", 10, retry_failed=False)
    todo = list_stage(
        db, FakeLister([meta("new", 3), meta("mid", 2), meta("old", 1)]), get_job(db, job_id)
    )
    assert todo == ["new", "mid"]  # só os pendentes, do mais novo para o mais antigo
    progress = job_progress(db, job_id)
    assert (progress.total, progress.done, progress.pending) == (3, 1, 2)
    assert progress.status == "running"
    assert db.execute("SELECT channel_id FROM videos WHERE id = 'new'").fetchone() == ("UCtest",)


def test_list_stage_with_nothing_to_do_finishes_the_job_right_away(db: psycopg.Connection) -> None:
    pending_video(db, "a", "done")
    job_id = create_job(db, "UCtest", 10, retry_failed=False)
    assert list_stage(db, FakeLister([meta("a", 1)]), get_job(db, job_id)) == []
    assert job_progress(db, job_id).status == "done"


def test_list_stage_skips_failed_videos_unless_retry_failed(db: psycopg.Connection) -> None:
    pending_video(db, "a", "failed")
    job_id = create_job(db, "UCtest", 10, retry_failed=False)
    assert list_stage(db, FakeLister([meta("a", 1)]), get_job(db, job_id)) == []

    retry_id = create_job(db, "UCtest", 10, retry_failed=True)
    assert list_stage(db, FakeLister([meta("a", 1)]), get_job(db, retry_id)) == ["a"]
    assert video_status(db, "a") == "pending"
    assert db.execute("SELECT error FROM videos WHERE id = 'a'").fetchone() == (None,)


def test_list_stage_respects_max_videos(db: psycopg.Connection) -> None:
    job_id = create_job(db, "UCtest", 1, retry_failed=False)
    todo = list_stage(db, FakeLister([meta("a", 3), meta("b", 2)]), get_job(db, job_id))
    assert todo == ["a"]


# --- transcrever ----------------------------------------------------------------------------


def test_transcribe_stage_saves_the_segments_and_the_source(db: psycopg.Connection) -> None:
    pending_video(db)
    provider = FakeProvider({"a": speech(30)})
    assert transcribe_stage(db, provider, "a") == "chunk"
    saved = work(db)
    assert saved["source"] == "auto"
    assert saved["segments"][0] == {"start": 0.0, "end": 3.0, "text": "palavra0"}
    assert len(saved["segments"]) == 10


def test_transcribe_stage_without_captions_fails_the_video(db: psycopg.Connection) -> None:
    pending_video(db)
    provider = FakeProvider({"a": TranscriptUnavailable("sem legenda em português")})
    assert transcribe_stage(db, provider, "a") is None
    assert video_status(db, "a") == "failed"
    assert db.execute("SELECT error FROM videos WHERE id = 'a'").fetchone() == (
        "sem legenda em português",
    )
    assert work(db) is None


def test_transcribe_stage_lets_a_youtube_block_propagate(db: psycopg.Connection) -> None:
    pending_video(db)
    with pytest.raises(YouTubeBlocked):
        transcribe_stage(db, FakeProvider({"a": YouTubeBlocked("IpBlocked")}), "a")
    assert video_status(db, "a") == "pending"  # a tarefa vai tentar de novo mais tarde


def test_transcribe_stage_does_not_download_again_when_segments_exist(
    db: psycopg.Connection,
) -> None:
    pending_video(db)
    db.execute(
        "INSERT INTO video_work (video_id, transcript_source, segments) VALUES ('a', 'manual', %s)",
        (Jsonb([{"start": 0.0, "end": 3.0, "text": "oi"}]),),
    )
    provider = FakeProvider({})
    assert transcribe_stage(db, provider, "a") == "chunk"
    assert provider.calls == []


@pytest.mark.parametrize("status", ["done", "failed"])
def test_transcribe_stage_ignores_videos_that_are_not_pending(
    db: psycopg.Connection, status: str
) -> None:
    pending_video(db, "a", status)
    provider = FakeProvider({"a": speech(30)})
    assert transcribe_stage(db, provider, "a") is None
    assert provider.calls == []


def test_transcribe_stage_ignores_an_unknown_video(db: psycopg.Connection) -> None:
    assert transcribe_stage(db, FakeProvider({}), "nao-existe") is None


def test_transcribe_stage_routes_to_whisper_when_there_are_no_captions(
    db: psycopg.Connection,
) -> None:
    pending_video(db)
    provider = FakeProvider({"a": NoCaptions("sem legenda em português")})
    assert transcribe_stage(db, provider, "a", whisper=True) == "whisper"
    assert video_status(db, "a") == "pending"  # ainda não falhou: o Whisper vai tentar
    assert db.execute("SELECT count(*) FROM video_work").fetchone() == (0,)


def test_transcribe_stage_fails_without_captions_when_whisper_is_off(
    db: psycopg.Connection,
) -> None:
    pending_video(db)
    provider = FakeProvider({"a": NoCaptions("sem legenda em português")})
    assert transcribe_stage(db, provider, "a", whisper=False) is None
    assert video_status(db, "a") == "failed"


def test_transcribe_stage_does_not_route_other_unavailability_to_whisper(
    db: psycopg.Connection,
) -> None:
    pending_video(db)
    provider = FakeProvider({"a": TranscriptUnavailable("vídeo indisponível")})
    assert transcribe_stage(db, provider, "a", whisper=True) is None
    assert video_status(db, "a") == "failed"


# --- whisper --------------------------------------------------------------------------------


def set_duration(db: psycopg.Connection, seconds: int | None) -> None:
    db.execute("UPDATE videos SET duration_s = %s WHERE id = 'a'", (seconds,))


def test_whisper_stage_saves_the_segments_with_the_whisper_source(db: psycopg.Connection) -> None:
    pending_video(db)
    set_duration(db, 600)
    provider = FakeProvider({"a": Transcript(speech(60).segments, "whisper")})
    assert whisper_stage(db, provider, "a", max_duration_s=5400) is True
    row = db.execute("SELECT transcript_source FROM video_work WHERE video_id = 'a'").fetchone()
    assert row == ("whisper",)


def test_whisper_stage_fails_a_video_that_is_too_long_without_transcribing(
    db: psycopg.Connection,
) -> None:
    pending_video(db)
    set_duration(db, 6000)
    provider = FakeProvider({})
    assert whisper_stage(db, provider, "a", max_duration_s=5400) is False
    assert provider.calls == []
    status, error = db.execute("SELECT status, error FROM videos WHERE id = 'a'").fetchone()
    assert status == "failed"
    assert error == "vídeo longo demais para o Whisper (100 min; o limite é 90 min)"


def test_whisper_stage_accepts_an_unknown_duration(db: psycopg.Connection) -> None:
    pending_video(db)
    set_duration(db, None)
    provider = FakeProvider({"a": Transcript(speech(60).segments, "whisper")})
    assert whisper_stage(db, provider, "a", max_duration_s=5400) is True


def test_whisper_stage_resumes_without_transcribing_again(db: psycopg.Connection) -> None:
    pending_video(db)
    db.execute(
        "INSERT INTO video_work (video_id, transcript_source, segments)"
        " VALUES ('a', 'whisper', %s)",
        (Jsonb([{"start": 0.0, "end": 1.0, "text": "x"}]),),
    )
    provider = FakeProvider({})
    assert whisper_stage(db, provider, "a", max_duration_s=5400) is True
    assert provider.calls == []


def test_whisper_stage_fails_the_video_when_the_audio_cannot_be_used(
    db: psycopg.Connection,
) -> None:
    pending_video(db)
    provider = FakeProvider({"a": TranscriptUnavailable("não foi possível baixar o áudio")})
    assert whisper_stage(db, provider, "a", max_duration_s=5400) is False
    assert video_status(db, "a") == "failed"


def test_whisper_stage_lets_a_youtube_block_propagate(db: psycopg.Connection) -> None:
    pending_video(db)
    with pytest.raises(YouTubeBlocked):
        whisper_stage(db, FakeProvider({"a": YouTubeBlocked("yt-dlp")}), "a", max_duration_s=5400)
    assert video_status(db, "a") == "pending"


def test_whisper_stage_ignores_videos_that_are_not_pending(db: psycopg.Connection) -> None:
    pending_video(db, status="done")
    provider = FakeProvider({})
    assert whisper_stage(db, provider, "a", max_duration_s=5400) is False
    assert provider.calls == []


# --- chunkar --------------------------------------------------------------------------------


def seeded_segments(db: psycopg.Connection, seconds: int = 150) -> None:
    segments = [
        {"start": float(t), "end": float(t + 3), "text": f"palavra{t}"}
        for t in range(0, seconds, 3)
    ]
    db.execute(
        "INSERT INTO video_work (video_id, transcript_source, segments) VALUES ('a', 'auto', %s)",
        (Jsonb(segments),),
    )


def test_chunk_stage_saves_the_chunks(db: psycopg.Connection) -> None:
    pending_video(db)
    seeded_segments(db)
    assert chunk_stage(db, PARAMS, "a") is True
    chunks = work(db)["chunks"]
    assert len(chunks) >= 2
    assert chunks[0]["index"] == 0 and chunks[0]["start_s"] == 0.0
    assert set(chunks[0]) == {"index", "start_s", "end_s", "text", "cut_reason"}


def test_chunk_stage_with_an_empty_transcript_fails_the_video(db: psycopg.Connection) -> None:
    pending_video(db)
    db.execute(
        "INSERT INTO video_work (video_id, transcript_source, segments) VALUES ('a', 'auto', %s)",
        (Jsonb([]),),
    )
    assert chunk_stage(db, PARAMS, "a") is False
    assert video_status(db, "a") == "failed"
    assert db.execute("SELECT error FROM videos WHERE id = 'a'").fetchone() == ("legenda vazia",)
    assert work(db) is None


def test_chunk_stage_keeps_chunks_that_already_exist(db: psycopg.Connection) -> None:
    pending_video(db)
    seeded_segments(db)
    chunk_stage(db, PARAMS, "a")
    first = work(db)["chunks"]
    assert chunk_stage(db, ChunkingParams(target_s=30, max_s=45, overlap_s=6), "a") is True
    assert work(db)["chunks"] == first  # retomada: não corta de novo


def test_chunk_stage_without_a_work_row_does_nothing(db: psycopg.Connection) -> None:
    pending_video(db)
    assert chunk_stage(db, PARAMS, "a") is False


# --- embedar --------------------------------------------------------------------------------


def never_loaded() -> Embeddings:
    raise AssertionError("o modelo não deveria ser carregado")


def fake_embeddings() -> Embeddings:
    return DeterministicFakeEmbedding(size=1024)


class BrokenEmbeddings(DeterministicFakeEmbedding):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("falha na etapa de embeddings")


def chunked_video(db: psycopg.Connection) -> None:
    pending_video(db)
    seeded_segments(db)
    chunk_stage(db, PARAMS, "a")


def test_embed_stage_saves_the_chunks_and_finishes_the_video(db: psycopg.Connection) -> None:
    chunked_video(db)
    assert embed_stage(db, fake_embeddings, "a") is True
    assert video_status(db, "a") == "done"
    assert db.execute("SELECT transcript_source FROM videos WHERE id = 'a'").fetchone() == ("auto",)
    assert db.execute("SELECT count(*) FROM chunks WHERE video_id = 'a'").fetchone()[0] >= 2
    assert work(db) is None  # a área de apoio foi limpa na mesma transação


def test_embed_stage_does_not_load_the_model_when_there_is_nothing_to_do(
    db: psycopg.Connection,
) -> None:
    pending_video(db, "a", "done")
    assert embed_stage(db, never_loaded, "a") is False


def test_embed_stage_failure_leaves_the_work_row_for_the_retry(db: psycopg.Connection) -> None:
    chunked_video(db)
    with pytest.raises(RuntimeError):
        embed_stage(db, lambda: BrokenEmbeddings(size=1024), "a")
    assert video_status(db, "a") == "pending"
    assert work(db)["chunks"] is not None
    assert db.execute("SELECT count(*) FROM chunks").fetchone() == (0,)


# --- falha ----------------------------------------------------------------------------------


def test_fail_video_marks_it_failed_and_cleans_the_work_row(db: psycopg.Connection) -> None:
    pending_video(db)
    seeded_segments(db)
    fail_video(db, "a", "ValueError: boom")
    assert video_status(db, "a") == "failed"
    assert db.execute("SELECT error FROM videos WHERE id = 'a'").fetchone() == ("ValueError: boom",)
    assert work(db) is None
