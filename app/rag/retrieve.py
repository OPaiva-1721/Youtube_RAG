"""Busca vetorial top-k no Postgres, exposta como um retriever do LangChain."""

from typing import Any

import numpy as np
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

# O top-k sai do índice HNSW antes do JOIN: o ORDER BY ... LIMIT fica na tabela indexada.
SEARCH_SQL = """
WITH top AS (
  SELECT id, video_id, start_s, end_s, text, embedding <=> %(q)s AS distance
  FROM chunks
  ORDER BY distance
  LIMIT %(k)s
)
SELECT top.id, top.video_id, top.start_s, top.end_s, top.text, top.distance,
       v.title, v.published_at
FROM top JOIN videos v ON v.id = top.video_id
ORDER BY top.distance
"""


class PgVectorRetriever(BaseRetriever):
    pool: ConnectionPool
    embeddings: Embeddings
    k: int = 8

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        vector = np.asarray(self.embeddings.embed_query(query), dtype=np.float32)
        with self.pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            rows = cur.execute(SEARCH_SQL, {"q": vector, "k": self.k}).fetchall()
        return [_to_document(row) for row in rows]


def _to_document(row: dict[str, Any]) -> Document:
    return Document(
        page_content=row["text"],
        metadata={
            "chunk_id": row["id"],
            "video_id": row["video_id"],
            "title": row["title"],
            "published_at": row["published_at"],
            "start_s": row["start_s"],
            "end_s": row["end_s"],
            "score": 1.0 - float(row["distance"]),  # similaridade de cosseno
        },
    )
