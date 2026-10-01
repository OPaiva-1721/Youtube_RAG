"""API HTTP: POST /ask (resposta com citações), POST /ask/agent (o mesmo, com um agente e SSE),
POST /search (só a busca) e GET /health."""

import json
import logging
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import date
from typing import Annotated

import truststore
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from langchain_core.documents import Document
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, StringConstraints

from app.config import Settings
from app.db import create_pool
from app.rag.agent import ClaudeAgentLLM, build_agent_graph, initial_state
from app.rag.agent_tools import PgAgentStore
from app.rag.citations import format_timestamp, youtube_url
from app.rag.embed import build_embeddings
from app.rag.generate import GenerationUnavailable, build_claude_generator
from app.rag.graph import AskResponse, Retriever, ask, build_graph
from app.rag.retrieve import PgVectorRetriever

log = logging.getLogger(__name__)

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


@dataclass
class AppDeps:
    retriever: Retriever
    ask_graph: CompiledStateGraph | None  # None quando não há ANTHROPIC_API_KEY
    check_db: Callable[[], bool]
    agent_graph: CompiledStateGraph | None = None  # None quando não há ANTHROPIC_API_KEY


def build_deps(settings: Settings) -> tuple[AppDeps, Callable[[], None]]:
    """Monta as dependências reais e devolve também a função que libera os recursos."""
    truststore.inject_into_ssl()  # rede com inspeção de TLS: usa os certificados do sistema
    pool = create_pool(settings.database_url)
    embeddings = build_embeddings(settings.embedding_model, settings.embedding_batch_size)
    retriever = PgVectorRetriever(pool=pool, embeddings=embeddings, k=settings.top_k)
    graph = agent_graph = None
    if settings.anthropic_api_key is None:
        log.warning("ANTHROPIC_API_KEY ausente: /ask e /ask/agent respondem 503; /search funciona.")
    else:
        claude = {
            "api_key": settings.anthropic_api_key.get_secret_value(),
            "model": settings.anthropic_model,
            "effort": settings.anthropic_effort,
        }
        graph = build_graph(retriever, build_claude_generator(**claude))
        store = PgAgentStore(pool=pool, embeddings=embeddings)
        agent_graph = build_agent_graph(ClaudeAgentLLM(**claude), store, settings.agent_max_turns)

    def check_db() -> bool:
        try:
            with pool.connection() as conn:
                conn.execute("SELECT 1")
            return True
        except Exception:  # qualquer falha de conexão conta como indisponível
            return False

    deps = AppDeps(retriever=retriever, ask_graph=graph, check_db=check_db, agent_graph=agent_graph)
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


def _sse(event: str, data: object) -> str:
    """Um evento no formato Server-Sent Events: nome + uma linha de JSON + linha em branco."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def agent_events(graph: CompiledStateGraph, question: str) -> Iterator[str]:
    """Roda o agente e emite o progresso (`tool_call`, `tool_result`) e, no fim, `answer`.

    Quando o stream começa, o status HTTP já foi 200, então uma falha no meio do caminho
    vira o evento `error` em vez de um 503.
    """
    final = None
    try:
        for mode, chunk in graph.stream(initial_state(question), stream_mode=["custom", "values"]):
            if mode == "custom":
                yield _sse(chunk["event"], chunk["data"])
            else:
                final = chunk  # o modo "values" traz o estado completo depois de cada nó
    except GenerationUnavailable:
        yield _sse("error", {"detail": "Não foi possível gerar a resposta agora."})
        return
    except Exception:  # banco fora, bug: o cliente precisa saber que o stream acabou mal
        log.exception("Falha no /ask/agent")
        yield _sse("error", {"detail": "Erro interno ao responder."})
        return
    yield _sse("answer", final["response"].model_dump(mode="json"))


def create_app(deps: AppDeps | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if deps is not None:  # os testes injetam dependências falsas
            app.state.deps = deps
            yield
            return
        app.state.deps, close = build_deps(Settings())
        try:
            yield
        finally:
            close()

    app = FastAPI(title="Pergunte ao Canal", lifespan=lifespan)

    @app.post("/ask", response_model=AskResponse)
    def ask_endpoint(body: QuestionRequest, request: Request) -> AskResponse:
        current: AppDeps = request.app.state.deps
        if current.ask_graph is None:
            raise HTTPException(
                status_code=503,
                detail="A geração de respostas não está configurada (falta ANTHROPIC_API_KEY).",
            )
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
            raise HTTPException(
                status_code=503,
                detail="A geração de respostas não está configurada (falta ANTHROPIC_API_KEY).",
            )
        return StreamingResponse(
            agent_events(current.agent_graph, body.question),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
        )

    @app.post("/search", response_model=SearchResponse)
    def search_endpoint(body: QuestionRequest, request: Request) -> SearchResponse:
        current: AppDeps = request.app.state.deps
        return SearchResponse(results=[_to_hit(d) for d in current.retriever.invoke(body.question)])

    @app.get("/health")
    def health(request: Request) -> dict[str, str]:
        if not request.app.state.deps.check_db():
            raise HTTPException(status_code=503, detail="Banco de dados indisponível.")
        return {"status": "ok"}

    return app


app = create_app()
