"""Ponta a ponta com o CLI `claude` de verdade: consome a assinatura do autor.

Opt-in: `uv run pytest -m cli`. Precisa do banco de testes (`docker compose up -d --wait`) e do
`claude` instalado e logado. Sobe a API num uvicorn real (o CLI precisa alcançar o /mcp/ por
HTTP), com embeddings falsos para não carregar o bge-m3.
"""

import json
import socket
import threading
import time
from collections.abc import Iterator

import httpx
import numpy as np
import psycopg
import pytest
import uvicorn
from langchain_core.embeddings import Embeddings

from app.config import Settings
from app.db import create_pool
from app.main import AppDeps, build_generation, create_app
from app.rag.agent_tools import PgAgentStore
from app.rag.retrieve import PgVectorRetriever

pytestmark = pytest.mark.cli

TEXT = (
    "O CDB que paga cem por cento do CDI tem a garantia do FGC, o Fundo Garantidor de"
    " Créditos, até duzentos e cinquenta mil reais por instituição."
)
QUESTION = "O CDB tem garantia do FGC?"


def unit_vector() -> list[float]:
    vector = [0.0] * 1024
    vector[0] = 1.0
    return vector


class ConstantEmbeddings(Embeddings):
    """Todo texto vira o mesmo vetor: a busca sempre acha o único chunk do banco."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [unit_vector() for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return unit_vector()


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def live_api(test_db_url: str, db: psycopg.Connection) -> Iterator[str]:
    db.execute(
        "INSERT INTO videos"
        " (id, title, published_at, duration_s, status, transcript_source, channel_id)"
        " VALUES ('cdb1', 'CDB vale a pena?', '2024-03-12T15:00:00Z', 900, 'done', 'auto',"
        " 'UCtest')"
    )
    db.execute(
        "INSERT INTO chunks (video_id, chunk_index, start_s, end_s, text, embedding)"
        " VALUES ('cdb1', 0, 754.9, 820.0, %s, %s)",
        (TEXT, np.asarray(unit_vector(), np.float32)),
    )
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    settings = Settings(_env_file=None, llm_provider="cli", mcp_base_url=base)
    pool = create_pool(test_db_url, max_size=4)
    embeddings = ConstantEmbeddings()
    retriever = PgVectorRetriever(pool=pool, embeddings=embeddings, k=8)
    generation = build_generation(
        settings, retriever, PgAgentStore(pool=pool, embeddings=embeddings)
    )
    assert generation.ask_graph is not None, "o CLI claude não está no PATH"
    deps = AppDeps(
        retriever=retriever,
        ask_graph=generation.ask_graph,
        check_db=lambda: True,
        agent_graph=generation.agent_graph,
        agent_input=generation.agent_input,
        mcp_http=generation.mcp_http,
    )
    server = uvicorn.Server(
        uvicorn.Config(create_app(deps), host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 15
    while not server.started:
        assert time.monotonic() < deadline, "o uvicorn não subiu"
        time.sleep(0.05)
    try:
        yield base
    finally:
        server.should_exit = True
        thread.join(timeout=15)
        pool.close()


def test_ask_answers_with_the_subscription(live_api: str) -> None:
    response = httpx.post(f"{live_api}/ask", json={"question": QUESTION}, timeout=240)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["covered"] is True
    assert body["sources"][0]["video_id"] == "cdb1"
    assert "youtube.com/watch?v=cdb1&t=752s" in body["answer"]


def test_agent_calls_the_mcp_tools_and_answers(live_api: str) -> None:
    with httpx.stream(
        "POST", f"{live_api}/ask/agent", json={"question": QUESTION}, timeout=300
    ) as response:
        body = "".join(response.iter_text())
    events = []
    for block in body.strip().split("\n\n"):
        event_line, data_line = block.split("\n")
        events.append((event_line.removeprefix("event: "), json.loads(data_line[len("data: ") :])))
    names = [name for name, _ in events]
    assert "tool_call" in names, names
    assert names[-1] == "answer", events
    answer = events[-1][1]
    assert answer["covered"] is True
    assert answer["sources"][0]["video_id"] == "cdb1"
