import queue
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import anyio
import mcp_types as types
from langchain_core.documents import Document
from mcp.client import Client
from starlette.applications import Starlette
from starlette.routing import Mount
from starlette.testclient import TestClient

from app.rag.agent_tools import SUBMIT_ANSWER, TOOLS, DateRange, VideoInfo
from app.rag.mcp_server import (
    INTERNAL_ERROR_TEXT,
    LIMIT_TEXT,
    TOKEN_HEADER,
    UNKNOWN_SESSION_TEXT,
    AgentSessions,
    build_mcp_http,
    build_mcp_server,
)


def doc(chunk_id: int, index: int = 1) -> Document:
    return Document(
        page_content=f"texto {chunk_id}",
        metadata={
            "chunk_id": chunk_id,
            "video_id": "a",
            "chunk_index": index,
            "title": "Vídeo A",
            "published_at": datetime(2024, 3, 12, tzinfo=UTC),
            "start_s": 60.0 * index,
            "end_s": 60.0 * index + 60,
        },
    )


class FakeStore:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def search(self, query: str, k: int, dates: DateRange) -> list[Document]:
        self.queries.append(query)
        return [doc(10), doc(20, index=2)]

    def neighbors(self, document: Document, before: int, after: int) -> list[Document]:
        return []

    def list_videos(self, title_contains: str | None, dates: DateRange) -> list[VideoInfo]:
        return []


def call_tool(
    sessions: AgentSessions, token: str | None, name: str, arguments: dict[str, Any]
) -> types.CallToolResult:
    """Chama a ferramenta pelo protocolo MCP (cliente em processo). Em processo não há HTTP,
    então o token é injetado no lugar do header."""
    server = build_mcp_server(sessions, token_of=lambda ctx: token)

    async def main() -> types.CallToolResult:
        async with Client(server) as client:
            return await client.call_tool(name, arguments)

    return anyio.run(main)


def drain(events: queue.Queue) -> list[dict[str, Any]]:
    items = []
    while not events.empty():
        items.append(events.get_nowait())
    return items


def test_tools_are_the_agent_tools_without_submit_answer() -> None:
    server = build_mcp_server(AgentSessions(FakeStore(), max_calls=6))

    async def main() -> types.ListToolsResult:
        async with Client(server) as client:
            return await client.list_tools()

    tools = anyio.run(main).tools
    expected = [tool for tool in TOOLS if tool["name"] != SUBMIT_ANSWER]
    assert [tool.name for tool in tools] == [tool["name"] for tool in expected]
    assert [tool.input_schema for tool in tools] == [tool["input_schema"] for tool in expected]


def test_search_numbers_the_sources_and_queues_progress_events() -> None:
    sessions = AgentSessions(FakeStore(), max_calls=6)
    with sessions.open() as session:
        result = call_tool(sessions, session.token, "search_transcripts", {"query": "CDB"})
        events = drain(session.events)
    assert not result.is_error
    assert result.content[0].text.startswith('[1] "Vídeo A"')
    assert '[2] "Vídeo A"' in result.content[0].text
    assert events == [
        {"event": "tool_call", "data": {"name": "search_transcripts", "input": {"query": "CDB"}}},
        {
            "event": "tool_result",
            "data": {"name": "search_transcripts", "new_sources": 2, "error": False},
        },
    ]
    assert len(session.registry.documents) == 2


def test_numbers_are_stable_across_calls() -> None:
    sessions = AgentSessions(FakeStore(), max_calls=6)
    with sessions.open() as session:
        call_tool(sessions, session.token, "search_transcripts", {"query": "CDB"})
        second = call_tool(sessions, session.token, "search_transcripts", {"query": "LCI"})
        events = drain(session.events)
    assert second.content[0].text.startswith('[1] "Vídeo A"')
    assert events[-1]["data"]["new_sources"] == 0
    assert len(session.registry.documents) == 2


def test_unknown_token_is_a_tool_error() -> None:
    sessions = AgentSessions(FakeStore(), max_calls=6)
    result = call_tool(sessions, "token-inventado", "search_transcripts", {"query": "CDB"})
    assert result.is_error
    assert result.content[0].text == UNKNOWN_SESSION_TEXT


def test_closed_session_is_forgotten() -> None:
    sessions = AgentSessions(FakeStore(), max_calls=6)
    with sessions.open() as session:
        token = session.token
        assert sessions.get(token) is session
    assert sessions.get(token) is None
    assert sessions.get(None) is None


def test_calls_beyond_the_limit_are_refused_without_running() -> None:
    store = FakeStore()
    sessions = AgentSessions(store, max_calls=1)
    with sessions.open() as session:
        call_tool(sessions, session.token, "search_transcripts", {"query": "CDB"})
        refused = call_tool(sessions, session.token, "search_transcripts", {"query": "LCI"})
    assert refused.is_error
    assert refused.content[0].text == LIMIT_TEXT
    assert store.queries == ["CDB"]


def test_invalid_input_is_a_tool_error() -> None:
    sessions = AgentSessions(FakeStore(), max_calls=6)
    with sessions.open() as session:
        result = call_tool(sessions, session.token, "search_transcripts", {"k": 3})
    assert result.is_error


class BrokenStore(FakeStore):
    def search(self, query: str, k: int, dates: DateRange) -> list[Document]:
        raise RuntimeError("conexão recusada")


def test_infrastructure_failure_is_a_generic_tool_error_and_recorded() -> None:
    sessions = AgentSessions(BrokenStore(), max_calls=6)
    with sessions.open() as session:
        result = call_tool(sessions, session.token, "search_transcripts", {"query": "CDB"})
        events = drain(session.events)
    assert result.is_error
    assert result.content[0].text == INTERNAL_ERROR_TEXT
    assert [e["event"] for e in events] == ["tool_call", "tool_result"]
    assert events[1]["data"] == {"name": "search_transcripts", "new_sources": 0, "error": True}
    assert isinstance(session.failure, RuntimeError)


def rpc_call(client: TestClient, headers: dict[str, str]) -> dict[str, Any]:
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "search_transcripts", "arguments": {"query": "CDB"}},
    }
    response = client.post("/mcp/", json=body, headers=headers)
    assert response.status_code == 200, response.text
    return response.json()["result"]


def test_http_path_uses_the_token_header() -> None:
    """Caminho real: Mount em /mcp, barra final, checagem de Host e o header X-Ask-Token."""
    sessions = AgentSessions(FakeStore(), max_calls=6)
    mcp_http = build_mcp_http(sessions)

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        async with mcp_http.run():
            yield

    app = Starlette(routes=[Mount("/mcp", app=mcp_http.asgi)], lifespan=lifespan)
    base = {"Accept": "application/json, text/event-stream"}
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        with sessions.open() as session:
            ok = rpc_call(client, {**base, TOKEN_HEADER: session.token})
            assert not ok.get("isError")
            assert ok["content"][0]["text"].startswith('[1] "Vídeo A"')
            assert len(session.registry.documents) == 2
        anonymous = rpc_call(client, base)
        assert anonymous["isError"] is True
        assert anonymous["content"][0]["text"] == UNKNOWN_SESSION_TEXT
