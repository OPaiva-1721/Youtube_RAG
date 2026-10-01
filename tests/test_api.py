import asyncio
import json
import threading
from collections.abc import Sequence
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import anyio
import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from app.config import Settings
from app.main import AppDeps, agent_events, build_generation, create_app
from app.rag.agent import build_agent_graph
from app.rag.agent_cli import build_agent_cli_graph, initial_cli_state
from app.rag.claude_cli import McpServer
from app.rag.generate import GenerationResult, GenerationUnavailable, Generator
from app.rag.graph import build_graph
from app.rag.mcp_server import TOKEN_HEADER, AgentSessions

DOC = Document(
    page_content="O CDB é renda fixa.",
    metadata={
        "chunk_id": 1,
        "video_id": "a",
        "title": "Vídeo A",
        "published_at": datetime(2024, 3, 12, tzinfo=UTC),
        "start_s": 754.9,
        "end_s": 820.0,
        "score": 0.83,
    },
)
LINK = "https://youtube.com/watch?v=a&t=752s"


class FakeRetriever:
    def invoke(self, input: str) -> list[Document]:
        return [DOC]


def answering(question: str, documents: Sequence[Document]) -> GenerationResult:
    return GenerationResult(covered=True, answer="O CDB é renda fixa [1].")


def failing(question: str, documents: Sequence[Document]) -> GenerationResult:
    raise GenerationUnavailable("erro na API da Anthropic")


def make_client(generator: Generator | None = answering, db_ok: bool = True) -> TestClient:
    retriever = FakeRetriever()
    graph = build_graph(retriever, generator) if generator is not None else None
    deps = AppDeps(retriever=retriever, ask_graph=graph, check_db=lambda: db_ok)
    return TestClient(create_app(deps))


def test_ask_returns_the_answer_with_sources() -> None:
    with make_client() as client:
        response = client.post("/ask", json={"question": "O que é CDB?"})
    assert response.status_code == 200
    body = response.json()
    assert body["covered"] is True
    assert body["answer"] == f"O CDB é renda fixa [Vídeo A, 12:34]({LINK})."
    assert body["sources"] == [
        {
            "video_id": "a",
            "title": "Vídeo A",
            "published_at": "2024-03-12",
            "start_s": 754.9,
            "timestamp": "12:34",
            "url": LINK,
        }
    ]
    assert "Não é recomendação de investimento" in body["disclaimer"]


@pytest.mark.parametrize("question", ["", "   ", "x" * 501])
def test_invalid_question_is_rejected(question: str) -> None:
    with make_client(generator=failing) as client:  # se chamasse o modelo, daria 503
        assert client.post("/ask", json={"question": question}).status_code == 422


def test_ask_without_anthropic_key_is_503_but_search_works() -> None:
    with make_client(generator=None) as client:
        ask_response = client.post("/ask", json={"question": "O que é CDB?"})
        search_response = client.post("/search", json={"question": "CDB"})
    assert ask_response.status_code == 503
    assert "não está configurada" in ask_response.json()["detail"]
    assert search_response.status_code == 200


def test_generation_failure_is_503() -> None:
    with make_client(generator=failing) as client:
        response = client.post("/ask", json={"question": "O que é CDB?"})
    assert response.status_code == 503


def test_search_returns_chunks_without_the_llm() -> None:
    with make_client(generator=failing) as client:
        response = client.post("/search", json={"question": "CDB"})
    assert response.status_code == 200
    assert response.json() == {
        "results": [
            {
                "video_id": "a",
                "title": "Vídeo A",
                "published_at": "2024-03-12",
                "start_s": 754.9,
                "end_s": 820.0,
                "timestamp": "12:34",
                "url": LINK,
                "score": 0.83,
                "text": "O CDB é renda fixa.",
            }
        ]
    }


def test_health_reports_the_database() -> None:
    with make_client() as client:
        assert client.get("/health").json() == {"status": "ok"}
    with make_client(db_ok=False) as client:
        assert client.get("/health").status_code == 503


class AgentStore:
    def search(self, query: str, k: int, dates: object) -> list[Document]:
        return [DOC]

    def neighbors(self, document: Document, before: int, after: int) -> list[Document]:
        return []

    def list_videos(self, title_contains: str | None, dates: object) -> list[object]:
        return []


class AgentLLM:
    """Primeiro busca, depois responde citando a fonte [1]."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.turns = [
            ("search_transcripts", {"query": "CDB"}),
            ("submit_answer", {"covered": True, "answer": "O CDB é renda fixa [1]."}),
        ]

    def respond(self, messages: object) -> SimpleNamespace:
        if self.fail:
            raise GenerationUnavailable("erro na API da Anthropic")
        name, tool_input = self.turns.pop(0)
        block = SimpleNamespace(type="tool_use", id=name, name=name, input=tool_input)
        return SimpleNamespace(content=[block], stop_reason="tool_use")


def agent_client(llm: AgentLLM | None) -> TestClient:
    retriever = FakeRetriever()
    agent = build_agent_graph(llm, AgentStore(), max_turns=6) if llm is not None else None
    deps = AppDeps(retriever=retriever, ask_graph=None, check_db=lambda: True, agent_graph=agent)
    return TestClient(create_app(deps))


def parse_sse(body: str) -> list[tuple[str, object]]:
    events = []
    for block in body.strip().split("\n\n"):
        event_line, data_line = block.split("\n")
        events.append((event_line.removeprefix("event: "), json.loads(data_line[len("data: ") :])))
    return events


def test_ask_agent_streams_progress_and_the_answer() -> None:
    with agent_client(AgentLLM()) as client:
        response = client.post("/ask/agent", json={"question": "O que é CDB?"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    assert [name for name, _ in events] == ["tool_call", "tool_result", "answer"]
    assert events[0][1] == {"name": "search_transcripts", "input": {"query": "CDB"}}
    answer = events[-1][1]
    assert answer["covered"] is True
    assert answer["answer"] == f"O CDB é renda fixa [Vídeo A, 12:34]({LINK})."
    assert answer["sources"][0]["published_at"] == "2024-03-12"


def test_ask_agent_api_failure_becomes_an_error_event() -> None:
    with agent_client(AgentLLM(fail=True)) as client:
        response = client.post("/ask/agent", json={"question": "O que é CDB?"})
    assert response.status_code == 200  # o stream já começou
    assert [name for name, _ in parse_sse(response.text)] == ["error"]


def test_ask_agent_without_anthropic_key_is_503() -> None:
    with agent_client(None) as client:
        assert client.post("/ask/agent", json={"question": "x"}).status_code == 503
        assert client.post("/ask/agent", json={"question": "  "}).status_code == 422


class CliAgent:
    """Faz o papel do CLI no /ask/agent: busca pela sessão e responde citando [1]."""

    def __init__(self, sessions: AgentSessions) -> None:
        self.sessions = sessions

    def run(
        self, prompt: str, *, system_prompt: str, json_schema: dict, mcp: McpServer | None = None
    ) -> dict[str, Any]:
        self.sessions.get(mcp.headers[TOKEN_HEADER]).call("search_transcripts", {"query": "CDB"})
        return {"covered": True, "answer": "O CDB é renda fixa [1]."}


def test_ask_agent_in_cli_mode_streams_progress_and_the_answer() -> None:
    sessions = AgentSessions(AgentStore(), max_calls=6)
    agent = build_agent_cli_graph(CliAgent(sessions), sessions, "http://127.0.0.1:8000/mcp/")
    deps = AppDeps(
        retriever=FakeRetriever(),
        ask_graph=None,
        check_db=lambda: True,
        agent_graph=agent,
        agent_input=initial_cli_state,
    )
    with TestClient(create_app(deps)) as client:
        response = client.post("/ask/agent", json={"question": "O que é CDB?"})
    events = parse_sse(response.text)
    assert [name for name, _ in events] == ["tool_call", "tool_result", "answer"]
    assert events[-1][1]["answer"] == f"O CDB é renda fixa [Vídeo A, 12:34]({LINK})."


def test_mcp_does_not_exist_in_api_mode() -> None:
    with make_client() as client:
        response = client.post("/mcp/", json={})
    assert response.status_code == 404
    assert response.json() == {"detail": "Not Found"}


def test_cli_mode_without_the_binary_disables_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.main.shutil.which", lambda name: None)
    settings = Settings(_env_file=None, llm_provider="cli")
    generation = build_generation(settings, FakeRetriever(), AgentStore())
    assert (generation.ask_graph, generation.agent_graph, generation.mcp_http) == (None, None, None)


def test_cli_mode_wires_both_graphs_and_the_mcp_server(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.main.shutil.which", lambda name: "C:/bin/claude.cmd")
    settings = Settings(_env_file=None, llm_provider="cli")
    generation = build_generation(settings, FakeRetriever(), AgentStore())
    assert generation.ask_graph is not None
    assert generation.agent_graph is not None
    assert generation.mcp_http is not None
    assert generation.agent_input("x") == {"question": "x"}


def test_api_mode_without_key_disables_generation() -> None:
    settings = Settings(_env_file=None, llm_provider="api", anthropic_api_key=None)
    generation = build_generation(settings, FakeRetriever(), AgentStore())
    assert (generation.ask_graph, generation.agent_graph, generation.mcp_http) == (None, None, None)


def test_mcp_mount_is_live_through_the_app_in_cli_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.main.shutil.which", lambda name: "C:/bin/claude.cmd")
    settings = Settings(_env_file=None, llm_provider="cli")
    generation = build_generation(settings, FakeRetriever(), AgentStore())
    deps = AppDeps(
        retriever=FakeRetriever(),
        ask_graph=None,
        check_db=lambda: True,
        mcp_http=generation.mcp_http,
    )
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "search_transcripts", "arguments": {"query": "CDB"}},
    }
    headers = {"Accept": "application/json, text/event-stream"}
    with TestClient(create_app(deps), base_url="http://127.0.0.1:8000") as client:
        response = client.post("/mcp/", json=body, headers=headers)
    assert response.status_code == 200, response.text
    assert response.json()["result"]["isError"] is True  # sem o X-Ask-Token: sessão desconhecida


def test_agent_events_closes_without_blocking_while_a_node_is_still_running() -> None:
    """Guarda contra a regressão do deadlock: ao fechar o stream (cliente desconectou) com um
    nó síncrono ainda rodando, o aclose() não pode ficar esperando o nó terminar."""
    release = threading.Event()

    def slow_node(state: dict) -> dict:
        get_stream_writer()({"event": "tool_call", "data": {"name": "x"}})
        release.wait(timeout=5)  # simula o CLI ainda rodando
        return {}

    builder = StateGraph(dict)
    builder.add_node("slow", slow_node)
    builder.add_edge(START, "slow")
    builder.add_edge("slow", END)
    graph = builder.compile()

    async def main() -> bool:
        gen = agent_events(graph, {})
        first = await anext(gen)
        assert first.startswith("event: tool_call")
        try:
            await asyncio.wait_for(gen.aclose(), timeout=1)  # TimeoutError se bloquear
            return release.is_set()
        finally:
            release.set()  # libera a thread do nó (o shutdown do loop espera por ela)

    assert anyio.run(main) is False  # fechou com o nó ainda preso
