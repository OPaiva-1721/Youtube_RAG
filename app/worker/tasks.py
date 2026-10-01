"""As tarefas do Celery, uma por etapa. Cada uma abre a conexão, chama a função da etapa
(app/ingest/stages.py) e, se for o caso, enfileira a próxima.

A próxima etapa é enfileirada com `.delay()` DEPOIS do commit, e não com `chain`: uma tarefa
que tenta de novo não reenfileira as anteriores.
"""

import logging
import random
import time
from collections.abc import Callable
from typing import Any, NoReturn

import psycopg
from celery import Task
from langchain_core.embeddings import Embeddings

from app.db import connect
from app.ingest.jobs import get_job, set_job_status
from app.ingest.pipeline import mark_failed
from app.ingest.stages import (
    chunk_stage,
    embed_stage,
    list_stage,
    transcribe_stage,
    whisper_stage,
)
from app.ingest.transcript import TranscriptProvider, YouTubeBlocked, YouTubeCaptionsProvider
from app.ingest.whisper import build_whisper_provider
from app.ingest.youtube import (
    GoogleYouTubeApi,
    TransientYouTubeError,
    VideoLister,
    YouTubeApiError,
    YouTubeLister,
)
from app.rag.embed import build_embeddings
from app.worker.celery_app import MAX_COUNTDOWN_S, celery_app, settings

log = logging.getLogger(__name__)


# --- recursos (os testes trocam estas funções) ----------------------------------------------


def open_conn() -> psycopg.Connection:
    return connect(settings.database_url)


def get_provider() -> TranscriptProvider:
    return YouTubeCaptionsProvider()  # o Whisper tem tarefa e fila próprias (whisper_video)


_whisper: TranscriptProvider | None = None


def get_whisper() -> TranscriptProvider:
    """Um WhisperProvider por processo: o modelo (~500 MB) carrega na primeira transcrição."""
    global _whisper
    if _whisper is None:
        _whisper = build_whisper_provider(settings)
    return _whisper


_embeddings: Embeddings | None = None


def get_embeddings() -> Embeddings:
    """Carrega o bge-m3 (~2,3 GB) na primeira vez e reaproveita no resto da vida do worker."""
    global _embeddings
    if _embeddings is None:
        log.info("Carregando o modelo %s...", settings.embedding_model)
        _embeddings = build_embeddings(settings.embedding_model, settings.embedding_batch_size)
    return _embeddings


def get_lister(channel_id: str) -> VideoLister:
    if settings.youtube_api_key is None:
        raise YouTubeApiError("falta YOUTUBE_API_KEY no .env")
    return YouTubeLister(
        GoogleYouTubeApi(settings.youtube_api_key.get_secret_value()),
        channel_id,
        min_duration_s=settings.min_duration_s,
        max_pages=settings.max_pages,
    )


# --- política de retry ----------------------------------------------------------------------

# Erro transitório ou inesperado: backoff exponencial (2 s, 4 s, ... até 5 min) com jitter, até
# 5 retries. As falhas permanentes (sem legenda) não chegam aqui: as etapas as tratam.
RETRY: dict[str, Any] = {
    "autoretry_for": (Exception,),
    "retry_backoff": 2,
    "retry_backoff_max": 300,
    "retry_jitter": True,
    "max_retries": 5,
}


def blocked_countdown(retries: int, rng: Callable[[], float] = random.random) -> float:
    """Espera antes de tentar de novo depois de um bloqueio do YouTube: 5, 10, 20, 20, 20 min,
    com variação de ±20% (para os vídeos não voltarem todos juntos) e nunca acima do teto."""
    base = min(300 * 2**retries, MAX_COUNTDOWN_S)
    return min(base * (0.8 + 0.4 * rng()), MAX_COUNTDOWN_S)


def _retry_when_blocked(self: Task, video_id: str, exc: YouTubeBlocked) -> NoReturn:
    """Bloqueio do YouTube (legenda ou áudio): espera longa com jitter, em vez do backoff curto.
    NoReturn porque `self.retry` sempre levanta (Retry, ou a exceção se esgotou as tentativas)."""
    countdown = blocked_countdown(self.request.retries)
    log.warning("%s: o YouTube bloqueou; nova tentativa em %.0f s", video_id, countdown)
    raise self.retry(exc=exc, countdown=countdown) from exc


class VideoTask(Task):
    """Esgotadas as tentativas, o vídeo vira `failed` (o job continua com os outros).

    Usa mark_failed, e não fail_video: a área de apoio (video_work) fica intacta, para que o
    retry_failed reaproveite a legenda já baixada em vez de pedir de novo ao YouTube. A limpeza
    fica só para as falhas permanentes (sem legenda, legenda vazia), tratadas nas etapas."""

    def on_failure(self, exc: Exception, task_id: str, args: Any, kwargs: Any, einfo: Any) -> None:
        video_id = args[0] if args else kwargs.get("video_id")
        try:
            with open_conn() as conn:
                reason = f"{type(exc).__name__}: {exc}"
                mark_failed(conn, video_id, reason, only_pending=True)
        except Exception:
            # Banco fora: o vídeo continua `pending` e é retomado ao reenviar o canal.
            log.exception("%s: não foi possível gravar a falha", video_id)


class JobTask(Task):
    """Esgotadas as tentativas de listar, o job vira `failed`."""

    def on_failure(self, exc: Exception, task_id: str, args: Any, kwargs: Any, einfo: Any) -> None:
        job_id = args[0] if args else kwargs.get("job_id")
        try:
            with open_conn() as conn:
                set_job_status(conn, job_id, "failed", f"{type(exc).__name__}: {exc}")
        except Exception:
            log.exception("job %s: não foi possível gravar a falha", job_id)


# --- tarefas --------------------------------------------------------------------------------


@celery_app.task(name="list_channel", bind=True, base=JobTask, **RETRY)
def list_channel(self: Task, job_id: str) -> None:
    with open_conn() as conn:
        job = get_job(conn, job_id)
        if job is None:
            log.warning("job %s não existe", job_id)
            return
        try:
            todo = list_stage(conn, get_lister(job.channel_id), job)
        except TransientYouTubeError:
            raise  # 5xx/429: o autoretry_for tenta de novo com backoff
        except YouTubeApiError as exc:
            # Cota estourada, chave inválida: tentar de novo não resolve. O job falha com a causa.
            set_job_status(conn, job.id, "failed", str(exc))
            log.error("job %s: falha ao listar os vídeos: %s", job_id, exc)
            return
    # Se o .delay() abaixo falhar, a tarefa lista de novo e, esgotados os retries, o on_failure
    # troca o `listed` por `failed` mesmo com vídeos já enfileirados. Raro e aceito: o
    # andamento dos vídeos continua certo, e reenviar o canal não refaz o que está `done`.
    for video_id in todo:
        transcribe_video.delay(video_id)
    log.info("job %s: %d vídeos enfileirados", job_id, len(todo))


@celery_app.task(
    name="transcribe_video",
    bind=True,
    base=VideoTask,
    rate_limit=settings.transcribe_rate_limit,
    **RETRY,
)
def transcribe_video(self: Task, video_id: str) -> None:
    try:
        with open_conn() as conn:
            step = transcribe_stage(
                conn, get_provider(), video_id, whisper=settings.whisper_enabled
            )
    except YouTubeBlocked as exc:
        _retry_when_blocked(self, video_id, exc)
    if step == "chunk":
        chunk_video.delay(video_id)
    elif step == "whisper":
        whisper_video.delay(video_id)


# Sem rate_limit: a fila whisper já anda devagar (um vídeo por vez, minutos cada).
@celery_app.task(name="whisper_video", bind=True, base=VideoTask, **RETRY)
def whisper_video(self: Task, video_id: str) -> None:
    try:
        with open_conn() as conn:
            proceed = whisper_stage(conn, get_whisper(), video_id, settings.whisper_max_duration_s)
    except YouTubeBlocked as exc:
        _retry_when_blocked(self, video_id, exc)
    if proceed:
        chunk_video.delay(video_id)


@celery_app.task(name="chunk_video", bind=True, base=VideoTask, **RETRY)
def chunk_video(self: Task, video_id: str) -> None:
    with open_conn() as conn:
        proceed = chunk_stage(conn, settings.chunking_params(), video_id)
    if proceed:
        embed_video.delay(video_id)


@celery_app.task(name="embed_video", bind=True, base=VideoTask, **RETRY)
def embed_video(self: Task, video_id: str) -> None:
    started = time.monotonic()
    with open_conn() as conn:
        done = embed_stage(conn, get_embeddings, video_id)
    if done:
        log.info("%s: concluído (%.0f s)", video_id, time.monotonic() - started)
