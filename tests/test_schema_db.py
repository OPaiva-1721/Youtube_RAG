import numpy as np
import psycopg
import pytest

pytestmark = pytest.mark.db


def _insert_video(db: psycopg.Connection, video_id: str = "vid1") -> None:
    db.execute(
        "INSERT INTO videos (id, title, published_at) VALUES (%s, %s, now())",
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
