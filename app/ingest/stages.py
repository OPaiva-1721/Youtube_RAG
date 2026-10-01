"""As etapas do pipeline de ingestão: listar, transcrever, chunkar e embedar.

Cada função faz o trabalho de UMA etapa sobre uma conexão e devolve se a etapa seguinte deve
ser enfileirada. Elas não conhecem o Celery: as tarefas (app/worker/tasks.py) só as chamam.

O que uma etapa produz fica em `video_work`, e cada etapa começa olhando o que já existe ali.
Por isso o retry da etapa de embeddings não baixa a legenda de novo (o download é a etapa
frágil: o YouTube bloqueia e limita requisições), e reenviar um canal retoma cada vídeo de onde
ele parou. Toda etapa também vira um no-op se o vídeo já não está `pending`: a fila entrega
cada mensagem "pelo menos uma vez", então uma mensagem repetida não pode refazer o trabalho.
"""

import logging
from collections.abc import Callable
from dataclasses import asdict
from typing import Any, Literal

import psycopg
from langchain_core.embeddings import Embeddings
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app.ingest.chunking import Chunk, ChunkingParams, chunk_segments
from app.ingest.jobs import JobRow, link_videos, set_job_status
from app.ingest.pipeline import mark_failed, save_chunks, select_to_process, upsert_videos
from app.ingest.transcript import (
    NoCaptions,
    Segment,
    Transcript,
    TranscriptProvider,
    TranscriptUnavailable,
)
from app.ingest.youtube import VideoLister

log = logging.getLogger(__name__)

# O próximo passo depois da legenda: cortar em chunks ou, sem legenda, transcrever o áudio.
NextStep = Literal["chunk", "whisper"]


def video_status(conn: psycopg.Connection, video_id: str) -> str | None:
    row = conn.execute("SELECT status FROM videos WHERE id = %s", (video_id,)).fetchone()
    return row[0] if row else None


def _work(conn: psycopg.Connection, video_id: str) -> dict[str, Any] | None:
    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(
            "SELECT transcript_source, segments, chunks FROM video_work WHERE video_id = %s",
            (video_id,),
        ).fetchone()


def fail_video(conn: psycopg.Connection, video_id: str, reason: str) -> None:
    """Marca o vídeo como `failed` e limpa a área de apoio, numa transação só."""
    with conn.transaction():
        mark_failed(conn, video_id, reason)
        conn.execute("DELETE FROM video_work WHERE video_id = %s", (video_id,))


def list_stage(conn: psycopg.Connection, lister: VideoLister, job: JobRow) -> list[str]:
    """Lista os vídeos do canal, liga ao job e devolve os ids a processar (mais novos primeiro)."""
    set_job_status(conn, job.id, "listing")
    videos = lister.list_recent(job.max_videos)
    upsert_videos(conn, videos, job.channel_id)
    ids = [video.id for video in videos]
    link_videos(conn, job.id, ids)
    if job.retry_failed and ids:
        conn.execute(
            "UPDATE videos SET status = 'pending', error = NULL, updated_at = now()"
            " WHERE id = ANY(%s) AND status = 'failed'",
            (ids,),
        )
    todo = select_to_process(conn, ids, retry_failed=False)  # só os `pending`
    set_job_status(conn, job.id, "listed")
    return todo


def _save_segments(conn: psycopg.Connection, video_id: str, transcript: Transcript) -> None:
    segments = [asdict(segment) for segment in transcript.segments]
    conn.execute(
        "INSERT INTO video_work (video_id, transcript_source, segments) VALUES (%s, %s, %s)"
        " ON CONFLICT (video_id) DO UPDATE"
        " SET transcript_source = EXCLUDED.transcript_source,"
        "     segments = EXCLUDED.segments, chunks = NULL",
        (video_id, transcript.source, Jsonb(segments)),
    )


def transcribe_stage(
    conn: psycopg.Connection, provider: TranscriptProvider, video_id: str, *, whisper: bool = False
) -> NextStep | None:
    """Baixa a legenda. Devolve o próximo passo: `"chunk"`, `"whisper"` (sem legenda e o Whisper
    está ligado: o vídeo continua `pending`) ou `None` (nada a fazer ou o vídeo falhou)."""
    if video_status(conn, video_id) != "pending":
        return None
    work = _work(conn, video_id)
    if work is not None and work["segments"] is not None:
        return "chunk"  # retomada: a legenda (ou a transcrição) já foi obtida
    try:
        transcript = provider.fetch(video_id)
    except NoCaptions as exc:
        # Só "não há legenda utilizável" vai para o Whisper. Vídeo indisponível ou com restrição
        # cai no except de baixo: o yt-dlp falharia igual.
        if whisper:
            log.info("%s: %s; vai para o Whisper", video_id, exc)
            return "whisper"
        fail_video(conn, video_id, str(exc))
        log.warning("%s: falhou: %s", video_id, exc)
        return None
    except TranscriptUnavailable as exc:
        # Falha permanente (vídeo indisponível...): sem retry. O bloqueio do YouTube
        # (YouTubeBlocked) não é capturado aqui de propósito: a tarefa tenta de novo mais tarde.
        fail_video(conn, video_id, str(exc))
        log.warning("%s: falhou: %s", video_id, exc)
        return None
    _save_segments(conn, video_id, transcript)
    return "chunk"


def whisper_stage(
    conn: psycopg.Connection, provider: TranscriptProvider, video_id: str, max_duration_s: float
) -> bool:
    """Transcreve o áudio do vídeo sem legenda. Devolve se `chunk` deve ser enfileirado."""
    if video_status(conn, video_id) != "pending":
        return False
    work = _work(conn, video_id)
    if work is not None and work["segments"] is not None:
        return True  # retomada: já foi transcrito
    # O limite vem antes do download: um vídeo de horas prenderia o worker da fila whisper.
    # Duração desconhecida (NULL) é aceita.
    row = conn.execute("SELECT duration_s FROM videos WHERE id = %s", (video_id,)).fetchone()
    duration = row[0] if row else None
    if duration is not None and duration > max_duration_s:
        reason = (
            f"vídeo longo demais para o Whisper ({duration // 60:.0f} min; "
            f"o limite é {max_duration_s // 60:.0f} min)"
        )
        fail_video(conn, video_id, reason)
        log.warning("%s: falhou: %s", video_id, reason)
        return False
    try:
        transcript = provider.fetch(video_id)
    except TranscriptUnavailable as exc:  # YouTubeBlocked não é capturado: a tarefa tenta depois
        fail_video(conn, video_id, str(exc))
        log.warning("%s: falhou: %s", video_id, exc)
        return False
    _save_segments(conn, video_id, transcript)
    return True


def chunk_stage(conn: psycopg.Connection, params: ChunkingParams, video_id: str) -> bool:
    if video_status(conn, video_id) != "pending":
        return False
    work = _work(conn, video_id)
    if work is None or work["segments"] is None:
        log.warning("%s: sem legenda em video_work; reenvie o canal para retomar", video_id)
        return False
    if work["chunks"] is not None:
        return True  # retomada: já foi cortado
    chunks = chunk_segments([Segment(**s) for s in work["segments"]], params)
    if not chunks:
        fail_video(conn, video_id, "legenda vazia")
        log.warning("%s: falhou: legenda vazia", video_id)
        return False
    conn.execute(
        "UPDATE video_work SET chunks = %s WHERE video_id = %s",
        (Jsonb([asdict(chunk) for chunk in chunks]), video_id),
    )
    return True


def embed_stage(
    conn: psycopg.Connection, load_embeddings: Callable[[], Embeddings], video_id: str
) -> bool:
    """Gera os vetores e grava os chunks finais, marcando `done` e limpando `video_work` numa
    transação só (o `save_chunks` da Fase 1). O modelo (~2,3 GB) só carrega se houver trabalho."""
    if video_status(conn, video_id) != "pending":
        return False
    work = _work(conn, video_id)
    if work is None or work["chunks"] is None:
        log.warning("%s: sem chunks em video_work; reenvie o canal para retomar", video_id)
        return False
    chunks = [Chunk(**chunk) for chunk in work["chunks"]]
    vectors = load_embeddings().embed_documents([chunk.text for chunk in chunks])
    save_chunks(conn, video_id, chunks, vectors, work["transcript_source"])
    return True
