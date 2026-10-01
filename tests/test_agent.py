from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import anthropic
import pytest
from langchain_core.documents import Document

from app.rag.agent import (
    AGENT_SYSTEM_PROMPT,
    LAST_TURN_REMINDER,
    ClaudeAgentLLM,
    build_agent_graph,
    initial_state,
)
from app.rag.agent_tools import TOOLS, DateRange, VideoInfo
from app.rag.citations import DISCLAIMER
from app.rag.generate import FALLBACK_BETA, GenerationUnavailable
from app.rag.graph import DECLINE_TEXT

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
    def __init__(self) -> None:
        self.queries: list[str] = []

    def search(self, query: str, k: int, dates: DateRange) -> list[Document]:
        self.queries.append(query)
        return [doc(10), doc(20, index=2)]

    def neighbors(self, document: Document, before: int, after: int) -> list[Document]:
        return []

    def list_videos(self, title_contains: str | None, dates: DateRange) -> list[VideoInfo]:
        return []


def tool_use(name: str, tool_input: dict[str, Any], id: str = "t1") -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=id, name=name, input=tool_input)


def turn(*blocks: SimpleNamespace, stop_reason: str = "tool_use") -> SimpleNamespace:
    thinking = SimpleNamespace(type="thinking", thinking="", signature="sig")
    return SimpleNamespace(content=[thinking, *blocks], stop_reason=stop_reason)


def search(query: str, id: str = "t1") -> SimpleNamespace:
    return turn(tool_use("search_transcripts", {"query": query}, id=id))


def submit(answer: str, covered: bool = True) -> SimpleNamespace:
    return turn(tool_use("submit_answer", {"covered": covered, "answer": answer}, id="end"))


class ScriptedLLM:
    """Devolve as respostas na ordem e guarda o histórico que recebeu em cada rodada."""

    def __init__(self, *responses: SimpleNamespace) -> None:
        self.responses = list(responses)
        self.seen: list[list[dict[str, Any]]] = []

    def respond(self, messages: list[dict[str, Any]]) -> SimpleNamespace:
        self.seen.append(list(messages))
        return self.responses.pop(0)


def run(llm: ScriptedLLM, store: FakeStore | None = None, max_turns: int = 6) -> Any:
    graph = build_agent_graph(llm, store or FakeStore(), max_turns)
    return graph.invoke(initial_state("O que é CDB?"))["response"]


def test_search_then_answer_renders_links_from_the_registry() -> None:
    llm = ScriptedLLM(search("CDB"), submit("O CDB é renda fixa [1]."))
    response = run(llm)
    assert response.covered is True
    assert response.answer == f"O CDB é renda fixa [Vídeo A, 01:00]({LINK})."
    assert [s.start_s for s in response.sources] == [60.0]
    assert response.disclaimer == DISCLAIMER


def test_history_keeps_full_content_and_returns_all_results_in_one_message() -> None:
    parallel = turn(
        tool_use("search_transcripts", {"query": "CDB"}, id="a"),
        tool_use("search_transcripts", {"query": "LCI"}, id="b"),
    )
    llm = ScriptedLLM(parallel, submit("Comparação [1][2]."))
    store = FakeStore()
    run(llm, store)
    assert store.queries == ["CDB", "LCI"]
    first, assistant, results = llm.seen[1]
    assert first == {"role": "user", "content": "Pergunta: O que é CDB?"}
    assert assistant == {"role": "assistant", "content": parallel.content}  # sem edição
    assert [r["tool_use_id"] for r in results["content"]] == ["a", "b"]
    # a 2ª busca devolve os mesmos chunks: mesmos números, nada novo
    assert results["content"][1]["content"].startswith('[1] "Vídeo A"')


def test_tool_errors_go_back_to_the_model() -> None:
    bad = turn(tool_use("get_context", {"source": 7}))
    llm = ScriptedLLM(bad, search("CDB", id="t2"), submit("Ok [1]."))
    response = run(llm)
    error = llm.seen[1][-1]["content"][0]
    assert error["is_error"] is True
    assert response.covered is True


def test_not_covered_declines() -> None:
    response = run(ScriptedLLM(search("bolo"), submit("", covered=False)))
    assert (response.covered, response.answer, response.sources) == (False, DECLINE_TEXT, [])


def test_answer_without_a_valid_citation_declines() -> None:
    response = run(ScriptedLLM(search("CDB"), submit("Sem fonte [9].")))
    assert (response.covered, response.answer) == (False, DECLINE_TEXT)


@pytest.mark.parametrize("stop_reason", ["end_turn", "refusal", "max_tokens"])
def test_stopping_without_submit_answer_declines(stop_reason: str) -> None:
    text = SimpleNamespace(type="text", text="O CDB é renda fixa [1].")
    llm = ScriptedLLM(search("CDB"), turn(text, stop_reason=stop_reason))
    response = run(llm)
    assert (response.covered, response.answer) == (False, DECLINE_TEXT)


def test_last_turn_gets_a_reminder_and_the_limit_is_enforced() -> None:
    llm = ScriptedLLM(search("a", "1"), search("b", "2"), search("c", "3"))
    response = run(llm, max_turns=3)
    assert len(llm.seen) == 3  # não há 4ª rodada
    second_results = llm.seen[1][-1]["content"]
    last_results = llm.seen[2][-1]["content"]
    assert all(block["type"] == "tool_result" for block in second_results)
    assert last_results[-1] == {"type": "text", "text": LAST_TURN_REMINDER}
    assert (response.covered, response.answer) == (False, DECLINE_TEXT)


def test_answer_on_the_last_turn_is_accepted() -> None:
    llm = ScriptedLLM(search("a", "1"), search("b", "2"), submit("Ok [1]."))
    assert run(llm, max_turns=3).covered is True


def test_progress_events_are_streamed() -> None:
    llm = ScriptedLLM(search("CDB"), submit("Ok [1]."))
    graph = build_agent_graph(llm, FakeStore(), max_turns=6)
    events = [chunk for chunk in graph.stream(initial_state("x"), stream_mode="custom")]
    assert events == [
        {"event": "tool_call", "data": {"name": "search_transcripts", "input": {"query": "CDB"}}},
        {
            "event": "tool_result",
            "data": {"name": "search_transcripts", "new_sources": 2, "error": False},
        },
    ]


def test_claude_agent_llm_request(monkeypatch: pytest.MonkeyPatch) -> None:
    """Confere os argumentos enviados ao SDK oficial, sem rede."""
    captured: dict[str, Any] = {}
    usage = SimpleNamespace(
        input_tokens=10, cache_read_input_tokens=900, cache_creation_input_tokens=0, output_tokens=5
    )
    reply = SimpleNamespace(content=[], stop_reason="end_turn", usage=usage)

    class FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

        def _create(self, **kwargs: Any) -> SimpleNamespace:
            captured.update(kwargs)
            return reply

    monkeypatch.setattr(anthropic, "Anthropic", FakeClient)
    llm = ClaudeAgentLLM(api_key="sk-test", model="claude-opus-5-5", effort="medium")
    messages = [{"role": "user", "content": "Pergunta: x"}]
    assert llm.respond(messages) is reply
    assert captured["model"] == "claude-opus-5-5"
    assert captured["system"] == AGENT_SYSTEM_PROMPT
    assert captured["tools"] == TOOLS
    assert captured["messages"] is messages
    assert captured["output_config"] == {"effort": "medium"}
    assert captured["cache_control"] == {"type": "ephemeral"}
    assert (captured["betas"], captured["fallbacks"]) == ([FALLBACK_BETA], "default")
    assert "tool_choice" not in captured  # forçar ferramenta dá 400 no Opus 5.5
    assert "thinking" not in captured  # o Opus 5.5 não aceita desligar o thinking


def test_claude_agent_llm_api_error_is_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

        def _create(self, **kwargs: Any) -> None:
            raise anthropic.APIConnectionError(request=Mock())

    monkeypatch.setattr(anthropic, "Anthropic", FakeClient)
    llm = ClaudeAgentLLM(api_key="sk-test", model="claude-opus-5-5", effort="medium")
    with pytest.raises(GenerationUnavailable):
        llm.respond([])
