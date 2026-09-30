from collections.abc import Sequence
from datetime import UTC, datetime

from langchain_core.documents import Document

from app.rag.citations import DISCLAIMER
from app.rag.generate import GenerationResult
from app.rag.graph import DECLINE_TEXT, ask, build_graph

DOC = Document(
    page_content="O CDB é renda fixa.",
    metadata={
        "video_id": "a",
        "title": "Vídeo A",
        "published_at": datetime(2024, 3, 12, tzinfo=UTC),
        "start_s": 754.9,
        "end_s": 820.0,
    },
)


class FakeRetriever:
    def __init__(self, documents: list[Document]) -> None:
        self.documents = documents

    def invoke(self, input: str) -> list[Document]:
        return self.documents


class FakeGenerator:
    def __init__(self, result: GenerationResult) -> None:
        self.result = result
        self.calls = 0

    def __call__(self, question: str, documents: Sequence[Document]) -> GenerationResult:
        self.calls += 1
        return self.result


def test_covered_answer_gets_links_sources_and_disclaimer() -> None:
    generator = FakeGenerator(GenerationResult(covered=True, answer="O CDB é renda fixa [1]."))
    response = ask(build_graph(FakeRetriever([DOC]), generator), "O que é CDB?")
    assert response.covered is True
    assert response.answer == (
        "O CDB é renda fixa [Vídeo A, 12:34](https://youtube.com/watch?v=a&t=752s)."
    )
    assert [source.video_id for source in response.sources] == ["a"]
    assert response.disclaimer == DISCLAIMER


def test_no_documents_declines_without_calling_the_model() -> None:
    generator = FakeGenerator(GenerationResult(covered=True, answer="x [1]"))
    response = ask(build_graph(FakeRetriever([]), generator), "Receita de bolo?")
    assert (response.covered, response.answer, response.sources) == (False, DECLINE_TEXT, [])
    assert generator.calls == 0


def test_not_covered_declines() -> None:
    generator = FakeGenerator(GenerationResult(covered=False, answer=""))
    response = ask(build_graph(FakeRetriever([DOC]), generator), "Receita de bolo?")
    assert (response.covered, response.answer) == (False, DECLINE_TEXT)
    assert response.disclaimer == DISCLAIMER


def test_answer_without_a_valid_citation_declines() -> None:
    generator = FakeGenerator(GenerationResult(covered=True, answer="Resposta sem fonte [7]."))
    response = ask(build_graph(FakeRetriever([DOC]), generator), "O que é CDB?")
    assert (response.covered, response.answer) == (False, DECLINE_TEXT)
