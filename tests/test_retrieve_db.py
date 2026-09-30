from collections.abc import Iterator

import numpy as np
import psycopg
import pytest
from langchain_core.embeddings import Embeddings
from psycopg_pool import ConnectionPool

from app.db import create_pool
from app.rag.retrieve import PgVectorRetriever

pytestmark = pytest.mark.db


def axis(i: int) -> list[float]:
    """Vetor unitário no eixo i: fica fácil saber qual chunk é o mais próximo."""
    vector = [0.0] * 1024
    vector[i] = 1.0
    return vector


class AxisEmbeddings(Embeddings):
    """A pergunta 'eixo N' vira o vetor unitário do eixo N."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return axis(int(text.split()[-1]))


@pytest.fixture
def pool(test_db_url: str, db: psycopg.Connection) -> Iterator[ConnectionPool]:
    connection_pool = create_pool(test_db_url, max_size=2)
    yield connection_pool
    connection_pool.close()


def insert(
    db: psycopg.Connection, video_id: str, title: str, index: int, start: float, vector: list[float]
) -> None:
    db.execute(
        "INSERT INTO videos (id, title, published_at) VALUES (%s, %s, '2024-03-12T15:00:00Z')"
        " ON CONFLICT (id) DO NOTHING",
        (video_id, title),
    )
    db.execute(
        "INSERT INTO chunks (video_id, chunk_index, start_s, end_s, text, embedding)"
        " VALUES (%s, %s, %s, %s, %s, %s)",
        (
            video_id,
            index,
            start,
            start + 60,
            f"texto {video_id}-{index}",
            np.asarray(vector, np.float32),
        ),
    )


def test_nearest_chunk_comes_first_with_metadata(
    db: psycopg.Connection, pool: ConnectionPool
) -> None:
    insert(db, "a", "Vídeo A", 0, 0.0, axis(0))
    insert(db, "b", "Vídeo B", 0, 754.9, axis(1))
    documents = PgVectorRetriever(pool=pool, embeddings=AxisEmbeddings(), k=2).invoke("eixo 1")
    assert [d.metadata["video_id"] for d in documents] == ["b", "a"]
    first = documents[0]
    assert first.page_content == "texto b-0"
    assert first.metadata["title"] == "Vídeo B"
    assert first.metadata["start_s"] == pytest.approx(754.9)
    assert first.metadata["published_at"].year == 2024
    assert first.metadata["score"] == pytest.approx(1.0)


def test_k_limits_the_results(db: psycopg.Connection, pool: ConnectionPool) -> None:
    for i in range(5):
        insert(db, "a", "Vídeo A", i, i * 60.0, axis(i))
    retriever = PgVectorRetriever(pool=pool, embeddings=AxisEmbeddings(), k=3)
    assert len(retriever.invoke("eixo 0")) == 3


def test_empty_database_returns_nothing(db: psycopg.Connection, pool: ConnectionPool) -> None:
    retriever = PgVectorRetriever(pool=pool, embeddings=AxisEmbeddings(), k=8)
    assert retriever.invoke("eixo 0") == []
