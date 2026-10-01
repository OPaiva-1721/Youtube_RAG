"""Fixtures compartilhadas. As de banco só são usadas pelos testes marcados com `db`."""

from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest

from app.config import Settings
from app.db import assert_is_test_database, connect

SCHEMA = Path(__file__).resolve().parent.parent / "db" / "schema.sql"


@pytest.fixture(scope="session")
def test_db_url() -> str:
    """Recria o schema do banco de testes uma vez por execução do pytest."""
    settings = Settings()
    url = settings.test_database_url
    assert_is_test_database(url, settings.database_url)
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
    """Uma conexão por teste, com as tabelas vazias e um canal padrão (`UCtest`) para os
    testes que inserem vídeos direto no banco."""
    with connect(test_db_url) as conn:
        conn.execute(
            "TRUNCATE channels, videos, chunks, jobs, job_videos, video_work"
            " RESTART IDENTITY CASCADE"
        )
        conn.execute("INSERT INTO channels (id, title) VALUES ('UCtest', 'Canal de teste')")
        yield conn


@pytest.fixture(autouse=True)
def _no_real_claude_cli(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Nenhum teste inicia o CLI `claude` de verdade: cada execução consome a assinatura do
    autor. Só os testes marcados com `cli` (opt-in: `uv run pytest -m cli`) passam direto."""
    if request.node.get_closest_marker("cli"):
        return

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError(
            "teste tentou iniciar o CLI claude de verdade; injete um processo falso"
        )

    monkeypatch.setattr("app.rag.claude_cli._popen", refuse)
    # Um taskkill de verdade poderia matar um PID alheio.
    monkeypatch.setattr("app.rag.claude_cli._run", refuse)
