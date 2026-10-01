"""Ferramentas do agente do /ask/agent: schemas, registro de fontes e execução sobre o nosso SQL."""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from typing import Any, Protocol

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, Field, ValidationError

from app.rag.generate import format_source
from app.rag.retrieve import search_chunks, to_document

SUBMIT_ANSWER = "submit_answer"
MAX_VIDEOS_LISTED = 50

_DATE = {"type": "string", "format": "date", "description": "data no formato AAAA-MM-DD"}

# A descrição de cada ferramenta é o que o modelo lê para decidir quando usá-la.
# A lista é fixa e sempre na mesma ordem: as ferramentas fazem parte do prefixo do cache.
TOOLS: list[dict[str, Any]] = [
    {
        "name": "search_transcripts",
        "description": (
            "Busca semântica nas transcrições dos vídeos do canal. Devolve trechos numerados [n]"
            " com título, data de publicação e horário. Reformule a busca ou faça várias buscas"
            " para perguntas compostas. Use published_after/published_before (inclusivos) para"
            " restringir a vídeos de um período."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "o que buscar, em português"},
                "k": {"type": "integer", "minimum": 1, "maximum": 20, "default": 8},
                "published_after": _DATE,
                "published_before": _DATE,
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_context",
        "description": (
            "Traz os trechos vizinhos (antes e depois) de uma fonte [n] já devolvida, do mesmo"
            " vídeo. Use quando o trecho começa ou termina no meio de um raciocínio."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "source": {"type": "integer", "minimum": 1, "description": "o número n da fonte"},
                "before": {"type": "integer", "minimum": 0, "maximum": 3, "default": 1},
                "after": {"type": "integer", "minimum": 0, "maximum": 3, "default": 1},
            },
            "required": ["source"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_videos",
        "description": (
            "Lista título, data e duração dos vídeos analisados (até 50, do mais novo para o"
            " mais antigo). Serve para se orientar; os vídeos listados não são fontes citáveis."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "title_contains": {"type": "string"},
                "published_after": _DATE,
                "published_before": _DATE,
            },
            "additionalProperties": False,
        },
    },
    {
        "name": SUBMIT_ANSWER,
        "description": (
            "Entrega a resposta final e encerra. Chame exatamente uma vez, no fim. Se os trechos"
            " encontrados não permitirem responder, use covered = false e answer vazio."
        ),
        # strict: a API garante que a entrada segue o schema (covered e answer sempre presentes).
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "covered": {
                    "type": "boolean",
                    "description": "true se os trechos permitem responder à pergunta",
                },
                "answer": {
                    "type": "string",
                    "description": "resposta em português com citações [n]; vazia se não coberta",
                },
            },
            "required": ["covered", "answer"],
            "additionalProperties": False,
        },
    },
]


class SearchInput(BaseModel):
    query: str = Field(min_length=1)
    k: int = Field(default=8, ge=1, le=20)
    published_after: date | None = None
    published_before: date | None = None


class ContextInput(BaseModel):
    source: int = Field(ge=1)
    before: int = Field(default=1, ge=0, le=3)
    after: int = Field(default=1, ge=0, le=3)


class ListVideosInput(BaseModel):
    title_contains: str | None = None
    published_after: date | None = None
    published_before: date | None = None


class SubmitInput(BaseModel):
    covered: bool
    answer: str


@dataclass(frozen=True)
class DateRange:
    """Intervalo [after, before) em UTC, convertido das datas inclusivas da ferramenta."""

    after: datetime | None = None
    before: datetime | None = None

    @classmethod
    def from_dates(cls, after: date | None, before: date | None) -> "DateRange":
        # published_before é inclusivo para o modelo ("até 31/12/2023"), então o limite
        # exclusivo do SQL é a meia-noite do dia seguinte.
        return cls(
            after=datetime.combine(after, time(), UTC) if after else None,
            before=datetime.combine(before + timedelta(days=1), time(), UTC) if before else None,
        )


@dataclass(frozen=True)
class VideoInfo:
    title: str
    published_at: datetime
    duration_s: int | None


class AgentStore(Protocol):
    """O acesso ao banco de que as ferramentas precisam (os testes usam um falso)."""

    def search(self, query: str, k: int, dates: DateRange) -> list[Document]: ...

    def neighbors(self, document: Document, before: int, after: int) -> list[Document]: ...

    def list_videos(self, title_contains: str | None, dates: DateRange) -> list[VideoInfo]: ...


@dataclass
class SourceRegistry:
    """Numera globalmente os trechos vistos pelo agente: o número [n] é estável na conversa."""

    documents: list[Document] = field(default_factory=list)
    _numbers: dict[int, int] = field(default_factory=dict)  # chunk_id → n

    def add(self, document: Document) -> tuple[int, bool]:
        """Devolve o número da fonte e se ela é nova."""
        chunk_id = document.metadata["chunk_id"]
        if chunk_id in self._numbers:
            return self._numbers[chunk_id], False
        self.documents.append(document)
        self._numbers[chunk_id] = len(self.documents)
        return len(self.documents), True

    def get(self, number: int) -> Document | None:
        return self.documents[number - 1] if 1 <= number <= len(self.documents) else None


@dataclass(frozen=True)
class ToolOutcome:
    content: str
    is_error: bool = False
    new_sources: int = 0


def _register(documents: list[Document], registry: SourceRegistry) -> ToolOutcome:
    if not documents:
        return ToolOutcome("Nenhum trecho encontrado.")
    blocks, new = [], 0
    for document in documents:
        number, is_new = registry.add(document)
        new += is_new
        blocks.append(format_source(number, document))
    return ToolOutcome("\n\n".join(blocks), new_sources=new)


def _search(args: SearchInput, store: AgentStore, registry: SourceRegistry) -> ToolOutcome:
    dates = DateRange.from_dates(args.published_after, args.published_before)
    return _register(store.search(args.query, args.k, dates), registry)


def _context(args: ContextInput, store: AgentStore, registry: SourceRegistry) -> ToolOutcome:
    document = registry.get(args.source)
    if document is None:
        return ToolOutcome(
            f"A fonte [{args.source}] não existe. Use um número devolvido por search_transcripts.",
            is_error=True,
        )
    return _register(store.neighbors(document, args.before, args.after), registry)


def _list_videos(args: ListVideosInput, store: AgentStore, registry: SourceRegistry) -> ToolOutcome:
    dates = DateRange.from_dates(args.published_after, args.published_before)
    videos = store.list_videos(args.title_contains, dates)
    if not videos:
        return ToolOutcome("Nenhum vídeo encontrado.")
    lines = []
    for video in videos:
        minutes = f", {round(video.duration_s / 60)} min" if video.duration_s else ""
        lines.append(f'- "{video.title}" ({video.published_at:%d/%m/%Y}{minutes})')
    return ToolOutcome("\n".join(lines))


_HANDLERS: dict[str, tuple[type[BaseModel], Callable[..., ToolOutcome]]] = {
    "search_transcripts": (SearchInput, _search),
    "get_context": (ContextInput, _context),
    "list_videos": (ListVideosInput, _list_videos),
}


def run_tool(
    name: str, raw_input: dict[str, Any], store: AgentStore, registry: SourceRegistry
) -> ToolOutcome:
    """Valida a entrada e executa a ferramenta. Erro de uso vira `is_error`, para o modelo
    corrigir na rodada seguinte; erro de infraestrutura (banco fora) sobe normalmente."""
    if name not in _HANDLERS:
        return ToolOutcome(f"Ferramenta desconhecida: {name}.", is_error=True)
    model, handler = _HANDLERS[name]
    try:
        args = model.model_validate(raw_input)
    except ValidationError as exc:
        return ToolOutcome(f"Entrada inválida para {name}: {exc}", is_error=True)
    return handler(args, store, registry)


NEIGHBORS_SQL = """
SELECT c.id, c.video_id, c.chunk_index, c.start_s, c.end_s, c.text, NULL AS distance,
       v.title, v.published_at
FROM chunks c JOIN videos v ON v.id = c.video_id
WHERE c.video_id = %(video_id)s
  AND c.chunk_index BETWEEN %(first)s AND %(last)s
  AND c.chunk_index <> %(center)s
ORDER BY c.chunk_index
"""

LIST_VIDEOS_SQL = """
SELECT title, published_at, duration_s
FROM videos
WHERE status = 'done'
  AND (%(title)s::text IS NULL OR title ILIKE '%%' || %(title)s || '%%')
  AND (%(after)s::timestamptz IS NULL OR published_at >= %(after)s)
  AND (%(before)s::timestamptz IS NULL OR published_at < %(before)s)
ORDER BY published_at DESC
LIMIT %(limit)s
"""


@dataclass
class PgAgentStore:
    pool: ConnectionPool
    embeddings: Embeddings

    def search(self, query: str, k: int, dates: DateRange) -> list[Document]:
        vector = np.asarray(self.embeddings.embed_query(query), dtype=np.float32)
        return search_chunks(
            self.pool, vector, k=k, published_after=dates.after, published_before=dates.before
        )

    def neighbors(self, document: Document, before: int, after: int) -> list[Document]:
        center = document.metadata["chunk_index"]
        params = {
            "video_id": document.metadata["video_id"],
            "first": center - before,
            "last": center + after,
            "center": center,
        }
        with self.pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            rows = cur.execute(NEIGHBORS_SQL, params).fetchall()
        return [to_document(row) for row in rows]

    def list_videos(self, title_contains: str | None, dates: DateRange) -> list[VideoInfo]:
        params = {
            "title": title_contains,
            "after": dates.after,
            "before": dates.before,
            "limit": MAX_VIDEOS_LISTED,
        }
        with self.pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            rows = cur.execute(LIST_VIDEOS_SQL, params).fetchall()
        return [VideoInfo(r["title"], r["published_at"], r["duration_s"]) for r in rows]
