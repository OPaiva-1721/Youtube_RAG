"""Pipeline da Fase 1: listar → transcrever → chunkar → embedar → gravar, vídeo a vídeo."""

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import psycopg
from langchain_core.embeddings import Embeddings

from app.ingest.chunking import Chunk, ChunkingParams, chunk_segments
from app.ingest.transcript import (
    SOURCE_LABELS,
    TranscriptProvider,
    TranscriptSource,
    TranscriptUnavailable,
    YouTubeBlocked,
)
from app.ingest.youtube import VideoLister, VideoMeta

log = logging.getLogger(__name__)


@dataclass
class IngestSummary:
    done: int = 0
    failed: int = 0
    skipped: int = 0  # já processados antes (ou com falha, sem --retry-failed)
    interrupted: bool = False


def upsert_videos(conn: psycopg.Connection, videos: Sequence[VideoMeta], channel_id: str) -> None:
    """Cria ou atualiza os metadados. O status nunca é alterado aqui."""
    with conn.transaction(), conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO videos (id, channel_id, title, published_at, duration_s)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (id) DO UPDATE
               SET channel_id = EXCLUDED.channel_id,
                   title = EXCLUDED.title,
                   published_at = EXCLUDED.published_at,
                   duration_s = EXCLUDED.duration_s,
                   updated_at = now()
            """,
            [(v.id, channel_id, v.title, v.published_at, v.duration_s) for v in videos],
        )


def select_to_process(
    conn: psycopg.Connection, video_ids: Sequence[str], *, retry_failed: bool
) -> list[str]:
    """Vídeos da listagem que ainda precisam ser processados, do mais novo para o mais antigo."""
    statuses = ["pending", "failed"] if retry_failed else ["pending"]
    rows = conn.execute(
        "SELECT id FROM videos WHERE id = ANY(%s) AND status = ANY(%s) ORDER BY published_at DESC",
        (list(video_ids), statuses),
    ).fetchall()
    return [row[0] for row in rows]


def save_chunks(
    conn: psycopg.Connection,
    video_id: str,
    chunks: Sequence[Chunk],
    vectors: Sequence[Sequence[float]],
    source: TranscriptSource,
) -> None:
    """Troca os chunks do vídeo e marca `done` numa transação só: ou grava tudo, ou nada."""
    rows = [
        (video_id, c.index, c.start_s, c.end_s, c.text, np.asarray(v, dtype=np.float32))
        for c, v in zip(chunks, vectors, strict=True)
    ]
    with conn.transaction():
        # Defensivo: só apaga algo quando reprocessamos um vídeo que já tinha chunks.
        conn.execute("DELETE FROM chunks WHERE video_id = %s", (video_id,))
        # A área de apoio da Fase 2 acaba aqui: os chunks finais já estão gravados.
        conn.execute("DELETE FROM video_work WHERE video_id = %s", (video_id,))
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (video_id, chunk_index, start_s, end_s, text, embedding)"
                " VALUES (%s, %s, %s, %s, %s, %s)",
                rows,
            )
        conn.execute(
            "UPDATE videos SET status = 'done', error = NULL, transcript_source = %s,"
            " updated_at = now() WHERE id = %s",
            (source, video_id),
        )


def mark_failed(
    conn: psycopg.Connection, video_id: str, reason: str, *, only_pending: bool = False
) -> None:
    """Marca o vídeo como `failed`. Com `only_pending`, só rebaixa um vídeo ainda `pending`:
    na fila (Fase 2), uma falha atrasada de uma mensagem repetida não pode desfazer um `done`."""
    sql = "UPDATE videos SET status = 'failed', error = %s, updated_at = now() WHERE id = %s"
    if only_pending:
        sql += " AND status = 'pending'"
    conn.execute(sql, (reason, video_id))


def ingest(
    conn: psycopg.Connection,
    lister: VideoLister,
    provider: TranscriptProvider,
    load_embeddings: Callable[[], Embeddings],
    params: ChunkingParams,
    *,
    channel_id: str,
    max_videos: int,
    retry_failed: bool = False,
) -> IngestSummary:
    videos = lister.list_recent(max_videos)
    upsert_videos(conn, videos, channel_id)
    listed_ids = [video.id for video in videos]
    todo = select_to_process(conn, listed_ids, retry_failed=retry_failed)
    summary = IngestSummary(skipped=len(listed_ids) - len(todo))
    if not todo:
        return summary

    # Só carrega o modelo (~2,3 GB) quando há vídeo para processar.
    # Um erro aqui interrompe tudo: a culpa não é de nenhum vídeo.
    embeddings = load_embeddings()

    for position, video_id in enumerate(todo, start=1):
        prefix = f"[{position}/{len(todo)}] {video_id}"
        started = time.monotonic()
        try:
            transcript = provider.fetch(video_id)
            chunks = chunk_segments(transcript.segments, params)
            if not chunks:
                raise TranscriptUnavailable("legenda vazia")
            # Os embeddings (a etapa lenta) ficam fora da transação.
            vectors = embeddings.embed_documents([chunk.text for chunk in chunks])
            save_chunks(conn, video_id, chunks, vectors, transcript.source)
        except YouTubeBlocked as exc:
            log.error(
                "%s: o YouTube bloqueou as requisições (%s). Execução interrompida;"
                " os vídeos restantes continuam pendentes.",
                prefix,
                exc,
            )
            summary.interrupted = True
            break
        except TranscriptUnavailable as exc:
            mark_failed(conn, video_id, str(exc))
            summary.failed += 1
            log.warning("%s: falhou: %s", prefix, exc)
        except psycopg.OperationalError:
            raise  # banco fora do ar: não adianta seguir
        except Exception as exc:  # um vídeo com problema não derruba a execução inteira
            mark_failed(conn, video_id, f"{type(exc).__name__}: {exc}")
            summary.failed += 1
            log.exception("%s: erro inesperado", prefix)
        else:
            summary.done += 1
            elapsed = time.monotonic() - started
            label = SOURCE_LABELS[transcript.source]
            log.info("%s: %d chunks (%s, %.0f s)", prefix, len(chunks), label, elapsed)
    return summary
