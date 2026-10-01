from collections.abc import Iterator
from datetime import UTC, datetime

import numpy as np
import psycopg
import pytest
from langchain_core.embeddings import Embeddings
from psycopg_pool import ConnectionPool

from app.db import create_pool
from app.rag.agent_tools import DateRange, PgAgentStore

pytestmark = pytest.mark.db


def axis(i: int) -> list[float]:
    vector = [0.0] * 1024
    vector[i] = 1.0
    return vector


class AxisEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return axis(int(text.split()[-1]))


@pytest.fixture
def store(test_db_url: str, db: psycopg.Connection) -> Iterator[PgAgentStore]:
    pool: ConnectionPool = create_pool(test_db_url, max_size=2)
    yield PgAgentStore(pool=pool, embeddings=AxisEmbeddings())
    pool.close()


def video(
    db: psycopg.Connection, video_id: str, title: str, published: str, status: str = "done"
) -> None:
    db.execute(
        "INSERT INTO videos (id, title, published_at, duration_s, status, channel_id)"
        " VALUES (%s, %s, %s, 600, %s, 'UCtest')",
        (video_id, title, published, status),
    )


def chunk(db: psycopg.Connection, video_id: str, index: int) -> None:
    db.execute(
        "INSERT INTO chunks (video_id, chunk_index, start_s, end_s, text, embedding)"
        " VALUES (%s, %s, %s, %s, %s, %s)",
        (
            video_id,
            index,
            index * 60.0,
            index * 60.0 + 60,
            f"{video_id}-{index}",
            np.asarray(axis(index), np.float32),
        ),
    )


def test_search_uses_the_date_range(db: psycopg.Connection, store: PgAgentStore) -> None:
    video(db, "old", "Antigo", "2022-05-01T12:00:00Z")
    video(db, "new", "Novo", "2025-01-10T12:00:00Z")
    chunk(db, "old", 0)
    chunk(db, "new", 0)
    dates = DateRange(after=datetime(2024, 1, 1, tzinfo=UTC))
    found = store.search("eixo 0", 8, dates)
    assert [d.metadata["video_id"] for d in found] == ["new"]


def test_neighbors_come_in_order_without_the_center(
    db: psycopg.Connection, store: PgAgentStore
) -> None:
    video(db, "a", "Vídeo A", "2024-03-12T15:00:00Z")
    for index in range(6):
        chunk(db, "a", index)
    center = store.search("eixo 3", 1, DateRange())[0]
    found = store.neighbors(center, before=1, after=2)
    assert [d.metadata["chunk_index"] for d in found] == [2, 4, 5]
    assert found[0].page_content == "a-2"
    assert found[0].metadata["title"] == "Vídeo A"
    assert found[0].metadata["score"] is None


def test_list_videos_filters_and_skips_unfinished(
    db: psycopg.Connection, store: PgAgentStore
) -> None:
    video(db, "a", "Tudo sobre FIIs", "2023-06-01T12:00:00Z")
    video(db, "b", "CDB ou LCI?", "2024-06-01T12:00:00Z")
    video(db, "c", "FIIs em 2025", "2025-02-01T12:00:00Z", status="failed")
    assert [v.title for v in store.list_videos(None, DateRange())] == [
        "CDB ou LCI?",
        "Tudo sobre FIIs",
    ]
    assert [v.title for v in store.list_videos("fii", DateRange())] == ["Tudo sobre FIIs"]
    later = DateRange(after=datetime(2024, 1, 1, tzinfo=UTC))
    assert [v.title for v in store.list_videos(None, later)] == ["CDB ou LCI?"]
    assert store.list_videos(None, DateRange())[0].duration_s == 600
