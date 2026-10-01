import threading
import time
from datetime import UTC, datetime
from typing import Any

import pytest
from langchain_core.documents import Document

from app.rag.agent_cli import AGENT_CLI_SYSTEM_PROMPT, build_agent_cli_graph, initial_cli_state
from app.rag.agent_tools import DateRange, VideoInfo
from app.rag.citations import DISCLAIMER
from app.rag.claude_cli import ClaudeCliError, McpServer
from app.rag.generate import RESULT_SCHEMA, GenerationUnavailable
from app.rag.graph import DECLINE_TEXT, AskResponse
from app.rag.mcp_server import TOKEN_HEADER, AgentSessions

URL = "http://127.0.0.1:8000/mcp/"
LINK = "https://youtube.com/watch?v=a&t=58s"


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
    def search(self, query: str, k: int, dates: DateRange) -> list[Document]:
        return [doc(10), doc(20, index=2)]

    def neighbors(self, document: Document, before: int, after: int) -> list[Document]:
        return []

    def list_videos(self, title_contains: str | None, dates: DateRange) -> list[VideoInfo]:
        return []


class BrokenStore(FakeStore):
    def search(self, query: str, k: int, dates: DateRange) -> list[Document]:
        raise RuntimeError("conexão recusada")


class ScriptedCli:
    """Faz o papel do CLI: chama as ferramentas pela sessão (como o servidor MCP faria) e
    devolve a resposta final do --json-schema."""

    def __init__(
        self,
        sessions: AgentSessions,
        output: dict[str, Any] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.sessions, self.output, self.error = sessions, output, error
        self.seen: dict[str, Any] = {}

    def run(
        self,
        prompt: str,
        *,
        system_prompt: str,
        json_schema: dict[str, Any],
        mcp: McpServer | None = None,
    ) -> dict[str, Any]:
        self.seen = {
            "prompt": prompt,
            "system_prompt": system_prompt,
            "schema": json_schema,
            "mcp": mcp,
        }
        session = self.sessions.get(mcp.headers[TOKEN_HEADER])
        session.call("search_transcripts", {"query": "CDB"})
        if self.error is not None:
            raise self.error
        return self.output


def run(
    output: dict[str, Any] | None = None, error: Exception | None = None
) -> tuple[list[dict[str, Any]], AskResponse, ScriptedCli, AgentSessions]:
    sessions = AgentSessions(FakeStore(), max_calls=6)
    cli = ScriptedCli(sessions, output, error)
    graph = build_agent_cli_graph(cli, sessions, URL)
    events, final = [], None
    for mode, chunk in graph.stream(
        initial_cli_state("O que é CDB?"), stream_mode=["custom", "values"]
    ):
        if mode == "custom":
            events.append(chunk)
        else:
            final = chunk
    return events, final["response"], cli, sessions


def test_answer_cites_registered_sources_and_streams_progress() -> None:
    events, response, _, _ = run({"covered": True, "answer": "O CDB é renda fixa [1]."})
    assert [e["event"] for e in events] == ["tool_call", "tool_result"]
    assert events[1]["data"] == {"name": "search_transcripts", "new_sources": 2, "error": False}
    assert response.covered is True
    assert response.answer == f"O CDB é renda fixa [Vídeo A, 01:00]({LINK})."
    assert response.disclaimer == DISCLAIMER


def test_cli_receives_the_question_the_rules_the_schema_and_the_token() -> None:
    _, _, cli, _ = run({"covered": True, "answer": "O CDB é renda fixa [1]."})
    assert cli.seen["prompt"] == "Pergunta: O que é CDB?"
    assert cli.seen["system_prompt"] == AGENT_CLI_SYSTEM_PROMPT
    assert cli.seen["schema"] == RESULT_SCHEMA
    mcp = cli.seen["mcp"]
    assert (mcp.name, mcp.url) == ("rag", URL)
    assert len(mcp.headers[TOKEN_HEADER]) >= 32


def test_not_covered_declines() -> None:
    _, response, _, _ = run({"covered": False, "answer": ""})
    assert (response.covered, response.answer, response.sources) == (False, DECLINE_TEXT, [])


def test_answer_without_valid_citation_declines() -> None:
    _, response, _, _ = run({"covered": True, "answer": "O CDB é renda fixa [5]."})
    assert response.answer == DECLINE_TEXT


def test_cli_failure_raises_unavailable_and_closes_the_session() -> None:
    sessions = AgentSessions(FakeStore(), max_calls=6)
    cli = ScriptedCli(sessions, error=ClaudeCliError("deslogado"))
    graph = build_agent_cli_graph(cli, sessions, URL)
    with pytest.raises(GenerationUnavailable):
        graph.invoke(initial_cli_state("O que é CDB?"))
    assert sessions.get(cli.seen["mcp"].headers[TOKEN_HEADER]) is None


def test_output_outside_the_schema_raises_unavailable() -> None:
    with pytest.raises(GenerationUnavailable):
        run({"answer": "sem o covered"})


def test_tool_infrastructure_failure_raises_unavailable_not_a_refusal() -> None:
    # O modelo só viu um erro genérico e responderia covered = false; o usuário deve receber
    # um erro (evento `error` no SSE), não a recusa "o canal não tratou desse assunto".
    sessions = AgentSessions(BrokenStore(), max_calls=6)
    cli = ScriptedCli(sessions, output={"covered": False, "answer": ""})
    graph = build_agent_cli_graph(cli, sessions, URL)
    events = []
    with pytest.raises(GenerationUnavailable):
        for mode, chunk in graph.stream(
            initial_cli_state("O que é CDB?"), stream_mode=["custom", "values"]
        ):
            if mode == "custom":
                events.append(chunk)
    assert [e["event"] for e in events] == ["tool_call", "tool_result"]
    assert events[1]["data"]["error"] is True
    assert sessions.get(cli.seen["mcp"].headers[TOKEN_HEADER]) is None


class NoToolCli:
    """Responde sem chamar nenhuma ferramenta, como o CLI que não alcançou o /mcp/."""

    def run(
        self,
        prompt: str,
        *,
        system_prompt: str,
        json_schema: dict[str, Any],
        mcp: McpServer | None = None,
    ) -> dict[str, Any]:
        return {"covered": False, "answer": ""}


def test_cli_answering_without_calling_any_tool_raises_unavailable() -> None:
    # Zero chamadas nunca é legítimo (o prompt exige search_transcripts): é o /mcp/ inacessível.
    sessions = AgentSessions(FakeStore(), max_calls=6)
    graph = build_agent_cli_graph(NoToolCli(), sessions, URL)
    with pytest.raises(GenerationUnavailable):
        graph.invoke(initial_cli_state("O que é CDB?"))


class BlockingCli:
    """Chama uma ferramenta e fica bloqueado até o teste liberar, como o CLI real esperando o
    modelo."""

    def __init__(self, sessions: AgentSessions) -> None:
        self.sessions = sessions
        self.release = threading.Event()
        self.finished = False

    def run(
        self,
        prompt: str,
        *,
        system_prompt: str,
        json_schema: dict[str, Any],
        mcp: McpServer | None = None,
    ) -> dict[str, Any]:
        session = self.sessions.get(mcp.headers[TOKEN_HEADER])
        # A pausa garante que o evento só chega à fila depois do primeiro dreno do grafo: sem o
        # loop de polling, o progresso não sairia enquanto o CLI está bloqueado.
        time.sleep(0.3)
        session.call("search_transcripts", {"query": "CDB"})
        self.release.wait(timeout=5)
        self.finished = True
        return {"covered": True, "answer": "O CDB é renda fixa [1]."}


def test_progress_is_streamed_while_the_cli_is_still_running() -> None:
    sessions = AgentSessions(FakeStore(), max_calls=6)
    cli = BlockingCli(sessions)
    graph = build_agent_cli_graph(cli, sessions, URL)
    first_event_before_finish = None
    final = None
    for mode, chunk in graph.stream(
        initial_cli_state("O que é CDB?"), stream_mode=["custom", "values"]
    ):
        if mode == "custom":
            if first_event_before_finish is None:
                first_event_before_finish = not cli.finished
                cli.release.set()
        else:
            final = chunk
    assert first_event_before_finish is True
    assert final["response"].answer == f"O CDB é renda fixa [Vídeo A, 01:00]({LINK})."
