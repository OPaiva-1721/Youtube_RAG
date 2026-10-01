"""Ingestão da Fase 1: lista os últimos vídeos longos do canal e grava os chunks com embeddings.

Uso: uv run python -m scripts.ingest [--max-videos N] [--retry-failed]
"""

import argparse
import logging
import sys

import psycopg
from langchain_core.embeddings import Embeddings

from app.cli import setup_cli
from app.config import Settings
from app.db import connect
from app.ingest.channels import ChannelNotFound, ChannelRef, resolve_channel, upsert_channel
from app.ingest.pipeline import ingest
from app.ingest.transcript import (
    FallbackTranscriptProvider,
    TranscriptProvider,
    YouTubeCaptionsProvider,
)
from app.ingest.whisper import build_whisper_provider
from app.ingest.youtube import GoogleYouTubeApi, YouTubeApiError, YouTubeLister
from app.rag.embed import build_embeddings

log = logging.getLogger("scripts.ingest")


def main(argv: list[str] | None = None) -> int:
    setup_cli()
    settings = Settings()
    parser = argparse.ArgumentParser(description="Ingere os últimos vídeos longos do canal.")
    parser.add_argument("--max-videos", type=int, default=settings.max_videos)
    parser.add_argument(
        "--retry-failed", action="store_true", help="reprocessa também os vídeos que falharam"
    )
    args = parser.parse_args(argv)

    if settings.youtube_api_key is None:
        log.error("Falta YOUTUBE_API_KEY no .env (o README explica como criar a chave).")
        return 2

    api = GoogleYouTubeApi(settings.youtube_api_key.get_secret_value())
    providers: list[TranscriptProvider] = [YouTubeCaptionsProvider()]
    if settings.whisper_enabled:
        # Só carrega o modelo se algum vídeo não tiver legenda. Aqui não há o limite de duração
        # (WHISPER_MAX_DURATION_S): ele vive na etapa da fila (whisper_stage).
        providers.append(build_whisper_provider(settings))
    provider = FallbackTranscriptProvider(providers)

    def load_embeddings() -> Embeddings:
        log.info("Carregando o modelo %s...", settings.embedding_model)
        return build_embeddings(settings.embedding_model, settings.embedding_batch_size)

    try:
        # O canal precisa existir em `channels` antes dos vídeos (chave estrangeira).
        channel = resolve_channel(api, ChannelRef("id", settings.youtube_channel_id))
        lister = YouTubeLister(
            api,
            channel.id,
            min_duration_s=settings.min_duration_s,
            max_pages=settings.max_pages,
        )
        with connect(settings.database_url) as conn:
            upsert_channel(conn, channel)
            summary = ingest(
                conn,
                lister,
                provider,
                load_embeddings,
                settings.chunking_params(),
                channel_id=channel.id,
                max_videos=args.max_videos,
                retry_failed=args.retry_failed,
            )
    except ChannelNotFound as exc:
        log.error("%s. Confira YOUTUBE_CHANNEL_ID no .env.", exc)
        return 2
    except YouTubeApiError as exc:
        log.error("Falha ao listar os vídeos: %s", exc)
        return 2
    except psycopg.OperationalError as exc:
        log.error("Banco indisponível (%s). Rode `docker compose up -d --wait`.", exc)
        return 2

    log.info(
        "Resumo: %d concluídos, %d com falha, %d já processados%s",
        summary.done,
        summary.failed,
        summary.skipped,
        " (interrompido pelo YouTube)" if summary.interrupted else "",
    )
    return 1 if summary.interrupted else 0


if __name__ == "__main__":
    sys.exit(main())
