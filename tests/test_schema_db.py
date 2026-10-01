import numpy as np
import psycopg
import pytest

pytestmark = pytest.mark.db


def _insert_video(db: psycopg.Connection, video_id: str = "vid1") -> None:
    db.execute(
        "INSERT INTO videos (id, title, published_at, channel_id) VALUES (%s, %s, now(), 'UCtest')",
        (video_id, "Título"),
    )


def _insert_chunk(
    db: psycopg.Connection, index: int = 0, text: str = "texto", dims: int = 1024
) -> None:
    db.execute(
        "INSERT INTO chunks (video_id, chunk_index, start_s, end_s, text, embedding)"
        " VALUES ('vid1', %s, 0, 60, %s, %s)",
        (index, text, np.zeros(dims, dtype=np.float32)),
    )


def test_new_video_starts_pending(db: psycopg.Connection) -> None:
    _insert_video(db)
    assert db.execute("SELECT status FROM videos").fetchone() == ("pending",)


def test_status_only_accepts_known_values(db: psycopg.Connection) -> None:
    _insert_video(db)
    with pytest.raises(psycopg.errors.CheckViolation):
        db.execute("UPDATE videos SET status = 'processing'")


def test_database_rejects_duplicate_chunk(db: psycopg.Connection) -> None:
    _insert_video(db)
    _insert_chunk(db)
    with pytest.raises(psycopg.errors.UniqueViolation):
        _insert_chunk(db)


def test_embedding_must_have_1024_dimensions(db: psycopg.Connection) -> None:
    _insert_video(db)
    with pytest.raises(psycopg.errors.DataException):
        _insert_chunk(db, dims=3)


def test_deleting_a_video_deletes_its_chunks(db: psycopg.Connection) -> None:
    _insert_video(db)
    _insert_chunk(db)
    db.execute("DELETE FROM videos")
    assert db.execute("SELECT count(*) FROM chunks").fetchone() == (0,)


def test_text_is_indexed_for_portuguese_search(db: psycopg.Connection) -> None:
    _insert_video(db)
    _insert_chunk(db, text="Os títulos de renda fixa")
    found = db.execute(
        "SELECT count(*) FROM chunks WHERE tsv @@ to_tsquery('portuguese', 'título')"
    ).fetchone()
    assert found == (1,)


def test_video_requires_a_channel(db: psycopg.Connection) -> None:
    with pytest.raises(psycopg.errors.NotNullViolation):
        db.execute("INSERT INTO videos (id, title, published_at) VALUES ('x', 't', now())")


def test_video_rejects_an_unknown_channel(db: psycopg.Connection) -> None:
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        db.execute(
            "INSERT INTO videos (id, title, published_at, channel_id)"
            " VALUES ('x', 't', now(), 'UCnada')"
        )


def test_new_job_starts_queued_with_a_uuid(db: psycopg.Connection) -> None:
    row = db.execute(
        "INSERT INTO jobs (channel_id, max_videos) VALUES ('UCtest', 10) RETURNING id, status"
    ).fetchone()
    assert row[1] == "queued"
    assert len(str(row[0])) == 36


def test_job_status_only_accepts_known_values(db: psycopg.Connection) -> None:
    with pytest.raises(psycopg.errors.CheckViolation):
        db.execute(
            "INSERT INTO jobs (channel_id, max_videos, status) VALUES ('UCtest', 10, 'running')"
        )


@pytest.mark.parametrize("max_videos", [0, 501])
def test_job_max_videos_is_bounded(db: psycopg.Connection, max_videos: int) -> None:
    with pytest.raises(psycopg.errors.CheckViolation):
        db.execute("INSERT INTO jobs (channel_id, max_videos) VALUES ('UCtest', %s)", (max_videos,))


def test_deleting_a_video_cascades_to_job_videos_and_video_work(db: psycopg.Connection) -> None:
    _insert_video(db)
    job_id = db.execute(
        "INSERT INTO jobs (channel_id, max_videos) VALUES ('UCtest', 10) RETURNING id"
    ).fetchone()[0]
    db.execute("INSERT INTO job_videos (job_id, video_id) VALUES (%s, 'vid1')", (job_id,))
    db.execute("INSERT INTO video_work (video_id, transcript_source) VALUES ('vid1', 'auto')")
    db.execute("DELETE FROM videos WHERE id = 'vid1'")
    assert db.execute("SELECT count(*) FROM job_videos").fetchone() == (0,)
    assert db.execute("SELECT count(*) FROM video_work").fetchone() == (0,)


def test_video_work_only_accepts_known_sources(db: psycopg.Connection) -> None:
    _insert_video(db)
    with pytest.raises(psycopg.errors.CheckViolation):
        db.execute("INSERT INTO video_work (video_id, transcript_source) VALUES ('vid1', 'radio')")
