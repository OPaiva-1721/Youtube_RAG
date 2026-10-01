import psycopg
import pytest

from app.ingest.channels import ChannelInfo, upsert_channel

pytestmark = pytest.mark.db


def test_upsert_inserts_and_then_updates_the_title(db: psycopg.Connection) -> None:
    upsert_channel(db, ChannelInfo("UCnovo", "Canal Novo"))
    upsert_channel(db, ChannelInfo("UCnovo", "Canal Renomeado"))
    rows = db.execute("SELECT id, title FROM channels WHERE id = 'UCnovo'").fetchall()
    assert rows == [("UCnovo", "Canal Renomeado")]
