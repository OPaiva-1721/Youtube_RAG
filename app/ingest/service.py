"""O serviço de jobs que a API usa: criar o job de um canal e consultar o andamento."""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

from psycopg_pool import ConnectionPool

from app.ingest.channels import (
    ChannelApi,
    ChannelInfo,
    parse_channel_ref,
    resolve_channel,
    upsert_channel,
)
from app.ingest.jobs import JobProgress, create_job, job_progress, set_job_status
from app.ingest.youtube import YouTubeApiError

log = logging.getLogger(__name__)


class JobsUnavailable(Exception):
    """Não dá para criar jobs agora: sem chave do YouTube, API fora ou fila fora do ar."""


@dataclass(frozen=True)
class JobSubmitted:
    job_id: UUID
    channel: ChannelInfo
    status: str = "queued"


class JobsService(Protocol):
    def submit(self, url: str, max_videos: int, retry_failed: bool) -> JobSubmitted: ...

    def get(self, job_id: UUID) -> JobProgress | None: ...


class PgJobsService:
    def __init__(
        self, pool: ConnectionPool, api: ChannelApi | None, enqueue: Callable[[str], None]
    ) -> None:
        self._pool = pool
        self._api = api  # None quando não há YOUTUBE_API_KEY
        self._enqueue = enqueue  # recebe o id do job e enfileira o `list_channel`

    def submit(self, url: str, max_videos: int, retry_failed: bool) -> JobSubmitted:
        """Resolve a URL na hora (erro de URL ou de canal volta para quem pediu), grava o canal
        e o job e enfileira a listagem. Levanta InvalidChannelUrl, ChannelNotFound ou
        JobsUnavailable."""
        if self._api is None:
            raise JobsUnavailable("falta YOUTUBE_API_KEY no .env")
        ref = parse_channel_ref(url)
        try:
            channel = resolve_channel(self._api, ref)
        except YouTubeApiError as exc:
            raise JobsUnavailable(f"a YouTube Data API falhou: {exc}") from exc
        except OSError as exc:  # timeout ou conexão recusada/derrubada (TimeoutError é OSError)
            raise JobsUnavailable(f"não foi possível falar com o YouTube: {exc}") from exc
        with self._pool.connection() as conn:
            upsert_channel(conn, channel)
            job_id = create_job(conn, channel.id, max_videos, retry_failed)
            try:
                self._enqueue(str(job_id))
            except Exception as exc:  # Redis fora do ar, por exemplo
                log.exception("não foi possível enfileirar o job %s", job_id)
                set_job_status(conn, job_id, "failed", "a fila não está disponível")
                raise JobsUnavailable("a fila não está disponível (o Redis está no ar?)") from exc
        return JobSubmitted(job_id, channel)

    def get(self, job_id: UUID) -> JobProgress | None:
        with self._pool.connection() as conn:
            return job_progress(conn, job_id)
