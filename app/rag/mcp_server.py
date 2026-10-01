"""Servidor MCP do /ask/agent no modo `cli`: expõe as ferramentas do agente ao CLI `claude`.

O CLI conecta por HTTP em /mcp/ (montado na própria API, ver app/main.py). Cada pergunta abre
uma sessão de agente com um token aleatório, que o CLI envia no header X-Ask-Token: é ele que
liga cada chamada de ferramenta ao registro de fontes [n] daquela pergunta. As sessões vivem em
memória, então o modo `cli` exige um único processo do uvicorn.
"""

import logging
import queue
import secrets
import threading
from collections.abc import Callable, Iterator
from contextlib import AbstractAsyncContextManager, contextmanager
from dataclasses import dataclass, field
from typing import Any

import anyio
import mcp_types as types
from mcp.server import Server, ServerRequestContext
from starlette.types import ASGIApp

from app.rag.agent_tools import (
    SUBMIT_ANSWER,
    TOOLS,
    AgentStore,
    SourceRegistry,
    ToolOutcome,
    run_tool,
)

log = logging.getLogger(__name__)

TOKEN_HEADER = "X-Ask-Token"
LIMIT_TEXT = (
    "Limite de buscas atingido. Responda agora com os trechos que você já tem"
    " (ou covered = false, se eles não bastarem)."
)
UNKNOWN_SESSION_TEXT = "Sessão desconhecida ou encerrada."
# Genérico de propósito: o texto cru do erro (psycopg etc.) não deve chegar ao modelo.
INTERNAL_ERROR_TEXT = "Erro interno ao executar a ferramenta."

# As mesmas ferramentas do modo api, menos submit_answer: aqui a resposta final sai pelo
# --json-schema do CLI.
MCP_TOOLS = [
    types.Tool(
        name=tool["name"], description=tool["description"], input_schema=tool["input_schema"]
    )
    for tool in TOOLS
    if tool["name"] != SUBMIT_ANSWER
]


@dataclass
class AgentSession:
    """Estado de uma pergunta: registro de fontes, contador de chamadas e fila de progresso."""

    token: str
    store: AgentStore
    max_calls: int
    registry: SourceRegistry = field(default_factory=SourceRegistry)
    events: queue.Queue[dict[str, Any]] = field(
        default_factory=queue.Queue
    )  # lida pelo grafo para o SSE
    calls: int = 0
    failure: Exception | None = None  # falha de infraestrutura; o grafo a transforma em erro
    # O CLI pode pedir duas ferramentas ao mesmo tempo (duas requisições HTTP em paralelo):
    # o lock serializa as chamadas para o registro numerar sem corrida.
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def call(self, name: str, arguments: dict[str, Any]) -> ToolOutcome:
        with self._lock:
            # O limite conta toda chamada, inclusive as recusadas por entrada inválida.
            if self.calls >= self.max_calls:
                return ToolOutcome(LIMIT_TEXT, is_error=True)
            self.calls += 1
            self.events.put({"event": "tool_call", "data": {"name": name, "input": arguments}})
            try:
                outcome = run_tool(name, arguments, self.store, self.registry)
            except Exception as exc:  # banco fora, bug: o grafo transforma em erro (não em recusa)
                log.exception("Falha ao executar a ferramenta %s", name)
                self.failure = exc
                outcome = ToolOutcome(INTERNAL_ERROR_TEXT, is_error=True)
            data = {"name": name, "new_sources": outcome.new_sources, "error": outcome.is_error}
            self.events.put({"event": "tool_result", "data": data})
            return outcome


class AgentSessions:
    """Sessões abertas, por token."""

    def __init__(self, store: AgentStore, max_calls: int) -> None:
        self._store = store
        self._max_calls = max_calls
        self._sessions: dict[str, AgentSession] = {}
        self._lock = threading.Lock()

    @contextmanager
    def open(self) -> Iterator[AgentSession]:
        """Abre uma sessão para uma pergunta e a remove no fim, mesmo com erro."""
        session = AgentSession(
            token=secrets.token_urlsafe(32), store=self._store, max_calls=self._max_calls
        )
        with self._lock:
            self._sessions[session.token] = session
        try:
            yield session
        finally:
            with self._lock:
                self._sessions.pop(session.token, None)

    def get(self, token: str | None) -> AgentSession | None:
        if token is None:
            return None
        with self._lock:
            return self._sessions.get(token)


def header_token(ctx: ServerRequestContext[Any, Any]) -> str | None:
    """O token da pergunta, vindo do header. Fora do HTTP (cliente em processo), não há request."""
    request = ctx.request
    return request.headers.get(TOKEN_HEADER) if request is not None else None


def _result(outcome: ToolOutcome) -> types.CallToolResult:
    return types.CallToolResult(
        content=[types.TextContent(text=outcome.content)], is_error=outcome.is_error
    )


def build_mcp_server(
    sessions: AgentSessions,
    token_of: Callable[[ServerRequestContext[Any, Any]], str | None] = header_token,
) -> Server:
    async def list_tools(
        ctx: ServerRequestContext[Any, Any], params: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        return types.ListToolsResult(tools=MCP_TOOLS)

    async def call_tool(
        ctx: ServerRequestContext[Any, Any], params: types.CallToolRequestParams
    ) -> types.CallToolResult:
        session = sessions.get(token_of(ctx))
        if session is None:
            return _result(ToolOutcome(UNKNOWN_SESSION_TEXT, is_error=True))
        # O bge-m3 e o psycopg são síncronos: numa thread, o event loop continua livre para
        # atender as outras requisições (inclusive o stream SSE desta mesma pergunta).
        outcome = await anyio.to_thread.run_sync(
            session.call, params.name, dict(params.arguments or {})
        )
        return _result(outcome)

    return Server("rag", on_list_tools=list_tools, on_call_tool=call_tool)


@dataclass(frozen=True)
class McpHttp:
    """O servidor MCP pronto para montar no FastAPI."""

    asgi: ASGIApp
    # O transporte HTTP precisa do gerenciador de sessões rodando enquanto a API vive.
    run: Callable[[], AbstractAsyncContextManager[None]]


def build_mcp_http(sessions: AgentSessions) -> McpHttp:
    server = build_mcp_server(sessions)
    # stateless + JSON: cada chamada do CLI é um POST independente, sem sessão MCP para
    # guardar; o estado da pergunta já está na nossa AgentSession.
    asgi = server.streamable_http_app(
        streamable_http_path="/", stateless_http=True, json_response=True
    )
    return McpHttp(asgi=asgi, run=server.session_manager.run)
