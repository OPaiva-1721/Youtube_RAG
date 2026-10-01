"""Busca vetorial top-k no Postgres, exposta como um retriever do LangChain."""

from datetime import datetime
from typing import Any

import numpy as np
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

# O top-k sai do índice HNSW antes do JOIN: o ORDER BY ... LIMIT fica na tabela indexada.
# `{where}` é vazio ou um filtro de datas montado só com trechos fixos (os valores vão como
# parâmetros), então não há risco de SQL injection.
SEARCH_SQL = """
WITH top AS (
  SELECT id, video_id, chunk_index, start_s, end_s, text, embedding <=> %(q)s AS distance
  FROM chunks
  {where}
  ORDER BY distance
  LIMIT %(k)s
)
SELECT top.id, top.video_id, top.chunk_index, top.start_s, top.end_s, top.text, top.distance,
       v.title, v.published_at
FROM top JOIN videos v ON v.id = top.video_id
ORDER BY top.distance
"""


def search_chunks(
    pool: ConnectionPool,
    vector: np.ndarray,
    *,
    k: int,
    published_after: datetime | None = None,
    published_before: datetime | None = None,
) -> list[Document]:
    """Os k chunks mais próximos do vetor, opcionalmente só de vídeos publicados no intervalo."""
    params: dict[str, Any] = {"q": vector, "k": k}
    conditions = []
    if published_after is not None:
        conditions.append("published_at >= %(after)s")
        params["after"] = published_after
    if published_before is not None:
        conditions.append("published_at < %(before)s")
        params["before"] = published_before
    where = ""
    if conditions:
        where = f"WHERE video_id IN (SELECT id FROM videos WHERE {' AND '.join(conditions)})"

    with pool.connection() as conn, conn.transaction():
        if conditions:
            # O HNSW acha os k mais próximos e só depois aplica o filtro, então poderia devolver
            # menos de k linhas. Com a busca iterativa (pgvector >= 0.8), ele continua varrendo
            # o índice até completar k. O SET LOCAL vale só para esta transação.
            conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
        with conn.cursor(row_factory=dict_row) as cur:
            rows = cur.execute(SEARCH_SQL.format(where=where), params).fetchall()
    return [to_document(row) for row in rows]


class PgVectorRetriever(BaseRetriever):
    pool: ConnectionPool
    embeddings: Embeddings
    k: int = 8

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        vector = np.asarray(self.embeddings.embed_query(query), dtype=np.float32)
        return search_chunks(self.pool, vector, k=self.k)


def to_document(row: dict[str, Any]) -> Document:
    return Document(
        page_content=row["text"],
        metadata={
            "chunk_id": row["id"],
            "video_id": row["video_id"],
            "chunk_index": row["chunk_index"],
            "title": row["title"],
            "published_at": row["published_at"],
            "start_s": row["start_s"],
            "end_s": row["end_s"],
            # similaridade de cosseno; None quando o chunk não veio de uma busca (ex.: vizinhos)
            "score": None if row["distance"] is None else 1.0 - float(row["distance"]),
        },
    )
