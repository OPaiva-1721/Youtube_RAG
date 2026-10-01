"""Migração da Fase 2A: aplica db/migrations/002_fase_2a.sql no banco existente.

Uso: uv run python -m scripts.migrate

Busca o canal configurado em YOUTUBE_CHANNEL_ID na YouTube Data API (para ter o título),
grava em `channels`, liga a ele os vídeos que já existem e aplica o NOT NULL em
`videos.channel_id`. Pode rodar mais de uma vez.
"""

import logging
import sys
from pathlib import Path

import psycopg

from app.cli import setup_cli
from app.config import Settings
from app.db import connect
from app.ingest.channels import (
    ChannelInfo,
    ChannelNotFound,
    ChannelRef,
    resolve_channel,
    upsert_channel,
)
from app.ingest.youtube import GoogleYouTubeApi, YouTubeApiError

log = logging.getLogger("scripts.migrate")

MIGRATION = Path(__file__).resolve().parent.parent / "db" / "migrations" / "002_fase_2a.sql"


def apply_migration(conn: psycopg.Connection, channel: ChannelInfo) -> int:
    """Aplica a migração e devolve quantos vídeos foram ligados ao canal."""
    # Sem parâmetros, o psycopg aceita vários comandos separados por ";" numa chamada só.
    conn.execute(MIGRATION.read_text(encoding="utf-8"))
    with conn.transaction():
        upsert_channel(conn, channel)
        linked = conn.execute(
            "UPDATE videos SET channel_id = %s WHERE channel_id IS NULL", (channel.id,)
        ).rowcount
        conn.execute("ALTER TABLE videos ALTER COLUMN channel_id SET NOT NULL")
    return linked


def main() -> int:
    setup_cli()
    settings = Settings()
    if settings.youtube_api_key is None:
        log.error("Falta YOUTUBE_API_KEY no .env: a migração busca o título do canal na API.")
        return 2
    api = GoogleYouTubeApi(settings.youtube_api_key.get_secret_value())
    try:
        channel = resolve_channel(api, ChannelRef("id", settings.youtube_channel_id))
        with connect(settings.database_url) as conn:
            linked = apply_migration(conn, channel)
    except (ChannelNotFound, YouTubeApiError) as exc:
        log.error("Não foi possível buscar o canal: %s", exc)
        return 2
    except psycopg.OperationalError as exc:
        log.error("Banco indisponível (%s). Rode `docker compose up -d --wait`.", exc)
        return 2
    log.info("Migração aplicada. Canal %r; %d vídeos ligados a ele.", channel.title, linked)
    return 0


if __name__ == "__main__":
    sys.exit(main())
