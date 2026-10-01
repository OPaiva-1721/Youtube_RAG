"""Progresso de um job como eventos SSE, lendo o Postgres por polling.

Escolhemos polling em vez de Redis pub/sub porque o progresso já é derivado dos status dos
vídeos no banco: ler de lá nunca diverge, não acopla os workers a um canal de eventos e cada
evento é um estado completo (reconectar basta, sem Last-Event-ID).
"""

import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass

import anyio

from app.ingest.jobs import JobProgress
from app.sse import sse

log = logging.getLogger(__name__)

# `done` pode ter vídeos `failed`: o job acaba quando não há mais pendentes.
TERMINAL = ("done", "failed")


@dataclass(frozen=True)
class SseConfig:
    interval_s: float = 1.0
    max_s: float = 3600.0
    heartbeat_s: float = 15.0


def payload(progress: JobProgress) -> dict[str, object]:
    return {
        "status": progress.status,
        "total": progress.total,
        "done": progress.done,
        "failed": progress.failed,
        "pending": progress.pending,
        "error": progress.error,
    }


async def job_events(
    first: JobProgress,
    read: Callable[[], Awaitable[JobProgress | None]],
    is_disconnected: Callable[[], Awaitable[bool]],
    config: SseConfig,
    *,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Awaitable[None]] = anyio.sleep,
) -> AsyncIterator[str]:
    """Emite `progress` quando algo muda e `end` no status terminal.

    `first` é o snapshot lido antes de abrir o stream (para 404/503 serem status HTTP).
    Depois que o stream abre o status já foi 200, então falhas viram o evento `error`.
    Relógio e `sleep` são parâmetros para os testes não esperarem de verdade.
    """
    started = last_sent = clock()
    current = first
    last_payload: dict[str, object] | None = None
    while True:
        data = payload(current)
        if current.status in TERMINAL:
            yield sse("end", data)
            return
        if data != last_payload:
            yield sse("progress", data)
            last_payload, last_sent = data, clock()
        await sleep(config.interval_s)
        if await is_disconnected():
            return
        now = clock()
        if now - started >= config.max_s:
            yield sse("timeout", {"detail": "Tempo máximo do stream; reconecte."})
            return
        if now - last_sent >= config.heartbeat_s:
            yield ": keep-alive\n\n"  # comentário SSE: o cliente ignora, o proxy vê tráfego
            last_sent = now
        try:
            latest = await read()
        except Exception:  # banco fora no meio do stream: o cliente precisa saber que acabou
            log.exception("Falha ao ler o progresso do job")
            yield sse("error", {"detail": "Erro ao ler o progresso do job."})
            return
        if latest is None:
            yield sse("error", {"detail": "Job não encontrado."})
            return
        current = latest
