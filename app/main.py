"""API HTTP: POST /ask (resposta com citações), POST /ask/agent (o mesmo, com um agente e SSE),
POST /search (só a busca) e GET /health.
No modo LLM_PROVIDER=cli, monta também o /mcp/ (ferramentas do agente para o CLI)."""

import logging
import shutil
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Annotated, Any
from uuid import UUID

import anyio.to_thread
import truststore
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from langchain_core.documents import Document
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field, StringConstraints
from starlette.types import Receive, Scope, Send

from app.config import Settings
from app.db import create_pool
from app.ingest.channels import ChannelNotFound, InvalidChannelUrl
from app.ingest.events import SseConfig, job_events
from app.ingest.jobs import JobProgress
from app.ingest.service import JobsService, JobsUnavailable, PgJobsService
from app.ingest.youtube import GoogleYouTubeApi
from app.rag.agent import ClaudeAgentLLM, build_agent_graph, initial_state
from app.rag.agent_cli import build_agent_cli_graph, initial_cli_state
from app.rag.agent_tools import AgentStore, PgAgentStore
from app.rag.citations import format_timestamp, youtube_url
from app.rag.claude_cli import ClaudeCli
from app.rag.embed import build_embeddings
from app.rag.generate import GenerationUnavailable, build_claude_generator, build_cli_generator
from app.rag.graph import AskResponse, Retriever, ask, build_graph
from app.rag.mcp_server import AgentSessions, McpHttp, build_mcp_http
from app.rag.retrieve import PgVectorRetriever
from app.sse import sse
from app.worker.tasks import list_channel

log = logging.getLogger(__name__)

NOT_CONFIGURED = (
    "A geração de respostas não está configurada"
    " (falta ANTHROPIC_API_KEY ou, com LLM_PROVIDER=cli, o CLI claude)."
)

# Os espaços das pontas são removidos antes de validar: "   " vira "" e é recusado (422).
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]


class QuestionRequest(BaseModel):
    question: Question


class SearchHit(BaseModel):
    video_id: str
    title: str
    published_at: date
    start_s: float
    end_s: float
    timestamp: str
    url: str
    score: float
    text: str


class SearchResponse(BaseModel):
    results: list[SearchHit]


class ChannelRequest(BaseModel):
    url: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]
    max_videos: int = Field(default=100, ge=1, le=500)
    retry_failed: bool = False


class ChannelOut(BaseModel):
    id: str
    title: str


class JobCreated(BaseModel):
    job_id: UUID
    channel: ChannelOut
    status: str


class JobOut(BaseModel):
    id: UUID
    channel: ChannelOut
    status: str
    max_videos: int
    total: int
    done: int
    failed: int
    pending: int
    error: str | None
    created_at: datetime


@dataclass
class AppDeps:
    retriever: Retriever
    ask_graph: CompiledStateGraph | None  # None quando a geração não está configurada
    check_db: Callable[[], bool]
    agent_graph: CompiledStateGraph | None = None  # None quando a geração não está configurada
    agent_input: Callable[[str], Any] = initial_state  # estado inicial do grafo do agente
    mcp_http: McpHttp | None = None  # só no modo cli
    jobs: JobsService | None = None  # POST /channels e GET /jobs/{id}
    jobs_sse: SseConfig = field(default_factory=SseConfig)  # polling/timeout/keep-alive do SSE


@dataclass
class Generation:
    """O que depende do provider: os grafos do /ask e do /ask/agent e, no modo cli, o /mcp."""

    ask_graph: CompiledStateGraph | None = None
    agent_graph: CompiledStateGraph | None = None
    agent_input: Callable[[str], Any] = initial_state
    mcp_http: McpHttp | None = None


def build_generation(settings: Settings, retriever: Retriever, store: AgentStore) -> Generation:
    if settings.llm_provider == "cli":
        executable = shutil.which(settings.claude_cli)
        if executable is None:
            log.warning(
                "CLI %r não encontrado no PATH: /ask e /ask/agent respondem 503; /search funciona.",
                settings.claude_cli,
            )
            return Generation()
        cli = ClaudeCli(
            executable=executable, model=settings.claude_model, timeout_s=settings.claude_timeout
        )
        sessions = AgentSessions(store, max_calls=settings.agent_max_turns)
        mcp_url = f"{settings.mcp_base_url.rstrip('/')}/mcp/"
        log.info("Geração pelo CLI claude (assinatura); ferramentas do agente em %s", mcp_url)
        return Generation(
            ask_graph=build_graph(retriever, build_cli_generator(cli)),
            agent_graph=build_agent_cli_graph(cli, sessions, mcp_url),
            agent_input=initial_cli_state,
            mcp_http=build_mcp_http(sessions),
        )
    if settings.anthropic_api_key is None:
        log.warning("ANTHROPIC_API_KEY ausente: /ask e /ask/agent respondem 503; /search funciona.")
        return Generation()
    claude = {
        "api_key": settings.anthropic_api_key.get_secret_value(),
        "model": settings.anthropic_model,
        "effort": settings.anthropic_effort,
    }
    return Generation(
        ask_graph=build_graph(retriever, build_claude_generator(**claude)),
        agent_graph=build_agent_graph(ClaudeAgentLLM(**claude), store, settings.agent_max_turns),
    )


def enqueue_list_channel(job_id: str) -> None:
    """Enfileira a listagem. Com o Redis fora do ar, falha rápido (uma tentativa curta) para o
    POST /channels responder 503 em vez de travar."""
    list_channel.apply_async(
        args=[job_id],
        retry=True,
        retry_policy={
            "max_retries": 1,
            "interval_start": 0,
            "interval_step": 0.2,
            "interval_max": 0.5,
        },
    )


def build_deps(settings: Settings) -> tuple[AppDeps, Callable[[], None]]:
    """Monta as dependências reais e devolve também a função que libera os recursos."""
    truststore.inject_into_ssl()  # rede com inspeção de TLS: usa os certificados do sistema
    pool = create_pool(settings.database_url)
    embeddings = build_embeddings(settings.embedding_model, settings.embedding_batch_size)
    retriever = PgVectorRetriever(pool=pool, embeddings=embeddings, k=settings.top_k)
    store = PgAgentStore(pool=pool, embeddings=embeddings)
    generation = build_generation(settings, retriever, store)
    youtube = (
        GoogleYouTubeApi(settings.youtube_api_key.get_secret_value())
        if settings.youtube_api_key is not None
        else None
    )
    jobs = PgJobsService(pool, youtube, enqueue_list_channel)

    def check_db() -> bool:
        try:
            with pool.connection() as conn:
                conn.execute("SELECT 1")
            return True
        except Exception:  # qualquer falha de conexão conta como indisponível
            return False

    deps = AppDeps(
        retriever=retriever,
        ask_graph=generation.ask_graph,
        check_db=check_db,
        agent_graph=generation.agent_graph,
        agent_input=generation.agent_input,
        mcp_http=generation.mcp_http,
        jobs=jobs,
        jobs_sse=SseConfig(
            interval_s=settings.jobs_poll_interval_s,
            max_s=settings.jobs_sse_max_s,
            heartbeat_s=settings.jobs_sse_heartbeat_s,
        ),
    )
    return deps, pool.close


def _to_hit(document: Document) -> SearchHit:
    meta = document.metadata
    return SearchHit(
        video_id=meta["video_id"],
        title=meta["title"],
        published_at=meta["published_at"].date(),
        start_s=meta["start_s"],
        end_s=meta["end_s"],
        timestamp=format_timestamp(meta["start_s"]),
        url=youtube_url(meta["video_id"], meta["start_s"]),
        score=meta["score"],
        text=document.page_content,
    )


async def agent_events(graph: CompiledStateGraph, state: dict[str, Any]) -> AsyncIterator[str]:
    """Roda o agente e emite o progresso (`tool_call`, `tool_result`) e, no fim, `answer`.

    Quando o stream começa, o status HTTP já foi 200, então uma falha no meio do caminho
    vira o evento `error` em vez de um 503. É assíncrono para que o cancelamento (cliente
    que desconecta) não bloqueie o event loop, que também atende as chamadas /mcp/ do CLI.
    Na desconexão o stream termina sem bloquear, mas o CLI já em execução segue até acabar ou
    estourar CLAUDE_TIMEOUT (gastando cota da assinatura); a sessão é removida quando ele termina.
    """
    final = None
    try:
        async for mode, chunk in graph.astream(state, stream_mode=["custom", "values"]):
            if mode == "custom":
                yield sse(chunk["event"], chunk["data"])
            else:
                final = chunk  # o modo "values" traz o estado completo depois de cada nó
    except GenerationUnavailable:
        yield sse("error", {"detail": "Não foi possível gerar a resposta agora."})
        return
    except Exception:  # banco fora, bug: o cliente precisa saber que o stream acabou mal
        log.exception("Falha no /ask/agent")
        yield sse("error", {"detail": "Erro interno ao responder."})
        return
    yield sse("answer", final["response"].model_dump(mode="json"))


@asynccontextmanager
async def _mcp_running(deps: AppDeps) -> AsyncIterator[None]:
    """O transporte HTTP do MCP precisa do gerenciador de sessões rodando (só no modo cli).
    Sub-apps montadas não recebem o lifespan do FastAPI, então ele é ligado aqui."""
    if deps.mcp_http is None:
        yield
        return
    # session_manager.run() só pode ser entrado uma vez por McpHttp (mcp 2.2): cada
    # app/lifespan precisa do seu próprio build_mcp_http.
    async with deps.mcp_http.run():
        yield


async def mcp_endpoint(scope: Scope, receive: Receive, send: Send) -> None:
    """O /mcp/: repassa ao servidor MCP no modo cli; no modo api, não existe (404).
    A rota é montada sempre porque as dependências só são criadas no lifespan."""
    deps = getattr(scope["app"].state, "deps", None)
    if deps is None or deps.mcp_http is None:
        await JSONResponse({"detail": "Not Found"}, status_code=404)(scope, receive, send)
        return
    await deps.mcp_http.asgi(scope, receive, send)


def create_app(deps: AppDeps | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if deps is not None:  # os testes injetam dependências falsas
            app.state.deps = deps
            async with _mcp_running(deps):
                yield
            return
        app.state.deps, close = build_deps(Settings())
        try:
            async with _mcp_running(app.state.deps):
                yield
        finally:
            close()

    app = FastAPI(title="Pergunte ao Canal", lifespan=lifespan)
    app.mount("/mcp", mcp_endpoint)

    @app.post("/ask", response_model=AskResponse)
    def ask_endpoint(body: QuestionRequest, request: Request) -> AskResponse:
        current: AppDeps = request.app.state.deps
        if current.ask_graph is None:
            raise HTTPException(status_code=503, detail=NOT_CONFIGURED)
        try:
            return ask(current.ask_graph, body.question)
        except GenerationUnavailable as exc:
            raise HTTPException(
                status_code=503,
                detail="Não foi possível gerar a resposta agora. Tente de novo em instantes.",
            ) from exc

    @app.post("/ask/agent")
    def ask_agent_endpoint(body: QuestionRequest, request: Request) -> StreamingResponse:
        current: AppDeps = request.app.state.deps
        if current.agent_graph is None:
            raise HTTPException(status_code=503, detail=NOT_CONFIGURED)
        return StreamingResponse(
            agent_events(current.agent_graph, current.agent_input(body.question)),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
        )

    @app.post("/search", response_model=SearchResponse)
    def search_endpoint(body: QuestionRequest, request: Request) -> SearchResponse:
        current: AppDeps = request.app.state.deps
        return SearchResponse(results=[_to_hit(d) for d in current.retriever.invoke(body.question)])

    @app.post("/channels", response_model=JobCreated, status_code=202)
    def create_channel_job(body: ChannelRequest, request: Request) -> JobCreated:
        jobs = request.app.state.deps.jobs
        if jobs is None:
            raise HTTPException(status_code=503, detail="O serviço de jobs não está configurado.")
        try:
            submitted = jobs.submit(body.url, body.max_videos, body.retry_failed)
        except InvalidChannelUrl as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ChannelNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except JobsUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        channel = ChannelOut(id=submitted.channel.id, title=submitted.channel.title)
        return JobCreated(job_id=submitted.job_id, channel=channel, status=submitted.status)

    @app.get("/jobs/{job_id}", response_model=JobOut)
    def get_job_progress(job_id: UUID, request: Request) -> JobOut:
        jobs = request.app.state.deps.jobs
        if jobs is None:
            raise HTTPException(status_code=503, detail="O serviço de jobs não está configurado.")
        progress = jobs.get(job_id)
        if progress is None:
            raise HTTPException(status_code=404, detail="Job não encontrado.")
        return JobOut(
            id=progress.id,
            channel=ChannelOut(id=progress.channel_id, title=progress.channel_title),
            status=progress.status,
            max_videos=progress.max_videos,
            total=progress.total,
            done=progress.done,
            failed=progress.failed,
            pending=progress.pending,
            error=progress.error,
            created_at=progress.created_at,
        )

    @app.get("/jobs/{job_id}/events")
    async def job_progress_events(job_id: UUID, request: Request) -> StreamingResponse:
        current: AppDeps = request.app.state.deps
        jobs = current.jobs
        if jobs is None:
            raise HTTPException(status_code=503, detail="O serviço de jobs não está configurado.")

        async def read() -> JobProgress | None:
            # JobsService.get é síncrono (psycopg): roda em thread para não travar o event loop
            return await anyio.to_thread.run_sync(jobs.get, job_id)

        # A 1ª leitura é antes do stream: depois que ele abre o status HTTP já foi 200.
        try:
            first = await read()
        except Exception as exc:
            log.exception("Falha ao ler o job %s", job_id)
            raise HTTPException(status_code=503, detail="Banco de dados indisponível.") from exc
        if first is None:
            raise HTTPException(status_code=404, detail="Job não encontrado.")
        return StreamingResponse(
            job_events(first, read, request.is_disconnected, current.jobs_sse),
            media_type="text/event-stream",
            # X-Accel-Buffering: nginx e similares não seguram o stream em buffer
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/health")
    def health(request: Request) -> dict[str, str]:
        if not request.app.state.deps.check_db():
            raise HTTPException(status_code=503, detail="Banco de dados indisponível.")
        return {"status": "ok"}

    return app


app = create_app()
