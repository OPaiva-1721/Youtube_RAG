from collections.abc import Sequence
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from app.main import AppDeps, create_app
from app.rag.generate import GenerationResult, GenerationUnavailable, Generator
from app.rag.graph import build_graph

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
