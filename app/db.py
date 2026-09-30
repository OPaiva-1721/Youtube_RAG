"""Conexões com o Postgres.

Usamos autocommit: cada comando é confirmado na hora, e o que precisa ser atômico
fica explícito num bloco `with conn.transaction():`.
"""

import psycopg
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool


def assert_is_test_database(url: str, database_url: str) -> None:
    """Trava de segurança para fixtures que apagam o schema inteiro (ex.: `tests/conftest.py`).

    Sem isso, um `.env` com `TEST_DATABASE_URL` mal configurado faria os testes de banco
    derrubarem o schema da aplicação de verdade.
    """
    name = url.rsplit("/", 1)[-1]
    if not name.endswith("_test"):
        raise RuntimeError(
            f"TEST_DATABASE_URL aponta para {name!r}, que não termina em _test."
            " Corrija o .env: os testes de banco apagam o schema inteiro dessa URL."
        )
    if url == database_url:
        raise RuntimeError(
            "TEST_DATABASE_URL é igual a DATABASE_URL."
            " Corrija o .env: os testes de banco apagam o schema inteiro dessa URL."
        )


def connect(url: str) -> psycopg.Connection:
    """Uma conexão avulsa, para scripts e testes."""
    conn = psycopg.connect(url, autocommit=True)
    register_vector(conn)  # ensina o psycopg a converter numpy.ndarray <-> vector
    return conn


def create_pool(url: str, *, min_size: int = 1, max_size: int = 4) -> ConnectionPool:
    """Pool de conexões para a API: reaproveita conexões entre requisições."""
    return ConnectionPool(
        url,
        min_size=min_size,
        max_size=max_size,
        kwargs={"autocommit": True},
        configure=register_vector,
        open=True,
    )
