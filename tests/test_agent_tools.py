from datetime import UTC, date, datetime

from langchain_core.documents import Document

from app.rag.agent_tools import (
    TOOLS,
    DateRange,
    SourceRegistry,
    VideoInfo,
    run_tool,
)


def doc(chunk_id: int, index: int = 0, video_id: str = "a") -> Document:
    return Document(
        page_content=f"texto {chunk_id}",
        metadata={
            "chunk_id": chunk_id,
            "video_id": video_id,
            "chunk_index": index,
            "title": "Vídeo A",
            "published_at": datetime(2024, 3, 12, tzinfo=UTC),
            "start_s": 60.0 * index,
            "end_s": 60.0 * index + 60,
        },
    )


class FakeStore:
    def __init__(self, found: list[Document] | None = None) -> None:
        self.found = found or []
        self.calls: list[tuple] = []

    def search(self, query: str, k: int, dates: DateRange) -> list[Document]:
        self.calls.append(("search", query, k, dates))
        return self.found

    def neighbors(self, document: Document, before: int, after: int) -> list[Document]:
        self.calls.append(("neighbors", document.metadata["chunk_id"], before, after))
        return [doc(99, index=document.metadata["chunk_index"] + 1)]

    def list_videos(self, title_contains: str | None, dates: DateRange) -> list[VideoInfo]:
        self.calls.append(("list_videos", title_contains, dates))
        return [VideoInfo("Vídeo A", datetime(2024, 3, 12, tzinfo=UTC), 1500)]


def test_tool_names_are_unique_and_submit_answer_is_strict() -> None:
    names = [tool["name"] for tool in TOOLS]
    assert len(names) == len(set(names))
    submit = next(tool for tool in TOOLS if tool["name"] == "submit_answer")
    assert submit["strict"] is True


def test_registry_numbers_are_global_and_stable() -> None:
    registry = SourceRegistry()
    assert registry.add(doc(10)) == (1, True)
    assert registry.add(doc(20)) == (2, True)
    assert registry.add(doc(10)) == (1, False)  # o mesmo chunk mantém o número
    assert registry.get(2).metadata["chunk_id"] == 20
    assert registry.get(3) is None
    assert registry.get(0) is None


def test_search_numbers_sources_across_calls() -> None:
    registry = SourceRegistry()
    store = FakeStore([doc(10), doc(20)])
    first = run_tool("search_transcripts", {"query": "CDB"}, store, registry)
    assert first.new_sources == 2
    assert first.content.startswith('[1] "Vídeo A" (publicado em 12/03/2024), trecho 00:00–01:00')
    store.found = [doc(20), doc(30)]
    second = run_tool("search_transcripts", {"query": "LCI"}, store, registry)
    assert second.new_sources == 1
    assert "[2] " in second.content and "[3] " in second.content


def test_search_dates_are_inclusive_days_in_utc() -> None:
    store = FakeStore()
    raw = {
        "query": "CDB",
        "k": 3,
        "published_after": "2023-01-01",
        "published_before": "2023-12-31",
    }
    outcome = run_tool("search_transcripts", raw, store, SourceRegistry())
    assert outcome.content == "Nenhum trecho encontrado."
    assert store.calls == [
        (
            "search",
            "CDB",
            3,
            DateRange(
                after=datetime(2023, 1, 1, tzinfo=UTC), before=datetime(2024, 1, 1, tzinfo=UTC)
            ),
        )
    ]


def test_invalid_input_is_reported_to_the_model() -> None:
    store = FakeStore()
    outcome = run_tool("search_transcripts", {"query": "CDB", "k": 99}, store, SourceRegistry())
    assert outcome.is_error is True
    assert "Entrada inválida" in outcome.content
    assert store.calls == []


def test_unknown_tool_is_an_error() -> None:
    outcome = run_tool("rm_rf", {}, FakeStore(), SourceRegistry())
    assert outcome.is_error is True


def test_get_context_registers_the_neighbors() -> None:
    registry = SourceRegistry()
    registry.add(doc(10, index=4))
    store = FakeStore()
    outcome = run_tool("get_context", {"source": 1, "after": 2}, store, registry)
    assert store.calls == [("neighbors", 10, 1, 2)]
    assert outcome.new_sources == 1
    assert outcome.content.startswith('[2] "Vídeo A"')


def test_get_context_of_an_unknown_source_is_an_error() -> None:
    outcome = run_tool("get_context", {"source": 5}, FakeStore(), SourceRegistry())
    assert outcome.is_error is True
    assert "[5] não existe" in outcome.content


def test_list_videos_shows_title_date_and_minutes() -> None:
    store = FakeStore()
    outcome = run_tool("list_videos", {"title_contains": "FII"}, store, SourceRegistry())
    assert outcome.content == '- "Vídeo A" (12/03/2024, 25 min)'
    assert store.calls == [("list_videos", "FII", DateRange())]


def test_date_range_from_open_dates() -> None:
    assert DateRange.from_dates(None, None) == DateRange()
    assert DateRange.from_dates(date(2024, 2, 29), None).after == datetime(2024, 2, 29, tzinfo=UTC)
