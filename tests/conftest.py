"""Fixtures compartilhadas. As de banco só são usadas pelos testes marcados com `db`."""

from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest

from app.config import Settings
from app.db import connect

SCHEMA = Path(__file__).resolve().parent.parent / "db" / "schema.sql"


@pytest.fixture(scope="session")
def test_db_url() -> str:
    """Recria o schema do banco de testes uma vez por execução do pytest."""
    url = Settings().test_database_url
    try:
        with psycopg.connect(url, autocommit=True) as conn:
            conn.execute("DROP SCHEMA public CASCADE")
            conn.execute("CREATE SCHEMA public")
            # Sem parâmetros, o psycopg aceita vários comandos separados por ";" numa chamada só.
            conn.execute(SCHEMA.read_text(encoding="utf-8"))
    except psycopg.OperationalError as exc:
        pytest.fail(f"Banco de testes indisponível ({exc}). Rode `docker compose up -d --wait`.")
    return url


@pytest.fixture
def db(test_db_url: str) -> Iterator[psycopg.Connection]:
    """Uma conexão por teste, com as tabelas vazias."""
    with connect(test_db_url) as conn:
        conn.execute("TRUNCATE videos, chunks RESTART IDENTITY CASCADE")
        yield conn
