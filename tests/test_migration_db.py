from collections.abc import Iterator

import psycopg
import pytest

from app.ingest.channels import ChannelInfo
from scripts.migrate import apply_migration

pytestmark = pytest.mark.db

# Como a tabela `videos` era antes da Fase 2A (sem channel_id).
OLD_VIDEOS = """
CREATE TABLE mig.videos (
  id TEXT PRIMARY KEY, title TEXT NOT NULL, published_at TIMESTAMPTZ NOT NULL,
  duration_s INT, status TEXT NOT NULL DEFAULT 'pending', error TEXT,
  transcript_source TEXT, updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
)
"""


@pytest.fixture
def old_db(db: psycopg.Connection) -> Iterator[psycopg.Connection]:
    """Um schema `mig` com o formato antigo de `videos` e dois vídeos dentro. O search_path
    aponta para ele, então a migração opera ali, sem tocar nas tabelas do teste."""
    db.execute("DROP SCHEMA IF EXISTS mig CASCADE")
    db.execute("CREATE SCHEMA mig")
    db.execute(OLD_VIDEOS)
    db.execute("SET search_path TO mig, public")
    db.execute(
        "INSERT INTO videos (id, title, published_at)"
        " VALUES ('v1', 'Um', now()), ('v2', 'Dois', now())"
    )
    yield db
    db.execute("SET search_path TO public")
    db.execute("DROP SCHEMA mig CASCADE")


CHANNEL = ChannelInfo("UCantigo", "Canal Antigo")


def test_migration_links_existing_videos_to_the_channel(old_db: psycopg.Connection) -> None:
    assert apply_migration(old_db, CHANNEL) == 2
    rows = old_db.execute("SELECT id, channel_id FROM videos ORDER BY id").fetchall()
    assert rows == [("v1", "UCantigo"), ("v2", "UCantigo")]
    assert old_db.execute("SELECT title FROM channels").fetchall() == [("Canal Antigo",)]


def test_migration_makes_channel_id_required(old_db: psycopg.Connection) -> None:
    apply_migration(old_db, CHANNEL)
    nullable = old_db.execute(
        "SELECT is_nullable FROM information_schema.columns"
        " WHERE table_schema = 'mig' AND table_name = 'videos' AND column_name = 'channel_id'"
    ).fetchone()
    assert nullable == ("NO",)


def test_migration_creates_the_new_tables(old_db: psycopg.Connection) -> None:
    apply_migration(old_db, CHANNEL)
    for table in ("channels", "jobs", "job_videos", "video_work"):
        assert old_db.execute("SELECT to_regclass(%s)", (f"mig.{table}",)).fetchone()[0]


def test_migration_is_idempotent(old_db: psycopg.Connection) -> None:
    apply_migration(old_db, CHANNEL)
    assert apply_migration(old_db, CHANNEL) == 0  # nada mais a preencher
    assert old_db.execute("SELECT count(*) FROM channels").fetchone() == (1,)
