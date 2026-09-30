"""Conexões com o Postgres.

Usamos autocommit: cada comando é confirmado na hora, e o que precisa ser atômico
fica explícito num bloco `with conn.transaction():`.
"""

import psycopg
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool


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
