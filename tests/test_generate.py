from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import anthropic
import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from app.rag.claude_cli import ClaudeCliError, McpServer
from app.rag.generate import (
    FALLBACK_BETA,
    RESULT_SCHEMA,
    SYSTEM_PROMPT,
    ClaudeGenerator,
    GenerationResult,
    GenerationUnavailable,
    build_claude_generator,
    build_cli_generator,
    build_messages,
    format_sources,
)

DOC = Document(
    page_content="O CDB é um título de renda fixa.",
    metadata={
        "video_id": "a",
        "title": "Vídeo A",
        "published_at": datetime(2024, 3, 12, 15, 0, tzinfo=UTC),
        "start_s": 754.9,
        "end_s": 820.0,
    },
)


def test_sources_are_numbered_with_title_date_and_span() -> None:
    assert format_sources([DOC]) == (
        '[1] "Vídeo A" (publicado em 12/03/2024), trecho 12:34–13:40\n'
        "O CDB é um título de renda fixa."
    )


def test_messages_carry_the_rules_the_question_and_the_sources() -> None:
    system, human = build_messages("O que é CDB?", [DOC])
    assert system.content == SYSTEM_PROMPT
    assert human.content.startswith("Pergunta: O que é CDB?\n\nTrechos:\n\n[1] ")


class FakeStructuredLLM:
    """Imita `with_structured_output(..., include_raw=True)`:
    devolve {raw, parsed, parsing_error}."""

    def __init__(
        self, output: dict[str, Any] | None = None, error: Exception | None = None
    ) -> None:
        self.output = output
        self.error = error

    def invoke(self, messages: object) -> dict[str, Any]:
        if self.error is not None:
            raise self.error
        assert self.output is not None
        return self.output


def raw_message(stop_reason: str = "end_turn") -> AIMessage:
    return AIMessage(content="", response_metadata={"stop_reason": stop_reason})


def test_parsed_result_is_returned() -> None:
    expected = GenerationResult(covered=True, answer="É renda fixa [1].")
    llm = FakeStructuredLLM({"raw": raw_message(), "parsed": expected, "parsing_error": None})
    assert ClaudeGenerator(llm)("O que é CDB?", [DOC]) == expected


def test_refusal_becomes_not_covered() -> None:
    output = {"raw": raw_message("refusal"), "parsed": None, "parsing_error": None}
    result = ClaudeGenerator(FakeStructuredLLM(output))("pergunta", [DOC])
    assert result == GenerationResult(covered=False, answer="")


def test_unparseable_output_raises_unavailable() -> None:
    output = {"raw": raw_message(), "parsed": None, "parsing_error": ValueError("json")}
    with pytest.raises(GenerationUnavailable):
        ClaudeGenerator(FakeStructuredLLM(output))("pergunta", [DOC])


def test_connection_error_raises_unavailable() -> None:
    llm = FakeStructuredLLM(error=anthropic.APIConnectionError(request=Mock()))
    with pytest.raises(GenerationUnavailable):
        ClaudeGenerator(llm)("pergunta", [DOC])


def test_invalid_key_raises_unavailable() -> None:
    response = Mock(status_code=401, headers={})
    error = anthropic.AuthenticationError("invalid x-api-key", response=response, body=None)
    with pytest.raises(GenerationUnavailable, match="chave"):
        ClaudeGenerator(FakeStructuredLLM(error=error))("pergunta", [DOC])


class _StopBeforeNetwork(Exception):
    pass


def test_request_follows_the_opus_5_5_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    """V1, parte offline (plano B): confere os argumentos enviados ao SDK oficial."""
    captured: dict[str, Any] = {}

    class FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

        def _create(self, **kwargs: Any) -> None:
            captured.update(kwargs)
            raise _StopBeforeNetwork

    monkeypatch.setattr(anthropic, "Anthropic", FakeClient)
    generator = build_claude_generator(api_key="sk-test", model="claude-opus-5-5", effort="medium")
    with pytest.raises(_StopBeforeNetwork):
        generator("O que é CDB?", [DOC])

    assert captured["model"] == "claude-opus-5-5"
    assert captured["max_tokens"] == 16_000
    assert captured["output_config"]["effort"] == "medium"
    assert captured["output_config"]["format"]["type"] == "json_schema"
    assert FALLBACK_BETA in captured["betas"]
    assert captured["extra_body"] == {"fallbacks": "default"}
    for forbidden in ("temperature", "top_p", "top_k", "tool_choice", "tools", "thinking"):
        assert forbidden not in captured, forbidden


def fake_response(
    stop_reason: str = "end_turn", blocks: list[Any] | None = None
) -> SimpleNamespace:
    default_blocks = [SimpleNamespace(type="text", text='{"covered": true, "answer": "ok [1]."}')]
    return SimpleNamespace(stop_reason=stop_reason, content=blocks or default_blocks)


def build_generator_with_fake_response(
    monkeypatch: pytest.MonkeyPatch, response: SimpleNamespace
) -> Any:
    """Faz `_SdkStructuredLLM` de verdade rodar contra uma resposta falsa do SDK."""

    class FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            self.beta = SimpleNamespace(messages=SimpleNamespace(create=lambda **_: response))

    monkeypatch.setattr(anthropic, "Anthropic", FakeClient)
    return build_claude_generator(api_key="sk-test", model="claude-opus-5-5", effort="medium")


def test_sdk_adapter_parses_a_valid_json_response(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercita o `_SdkStructuredLLM` de verdade (não o `FakeStructuredLLM`), com uma
    resposta no formato real do SDK: `response.content` com blocos `type`/`text`."""
    generator = build_generator_with_fake_response(monkeypatch, fake_response())
    assert generator("O que é CDB?", [DOC]) == GenerationResult(covered=True, answer="ok [1].")


def test_sdk_adapter_maps_refusal_stop_reason_to_not_covered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = fake_response(stop_reason="refusal", blocks=[])
    generator = build_generator_with_fake_response(monkeypatch, response)
    assert generator("pergunta", [DOC]) == GenerationResult(covered=False, answer="")


def test_sdk_adapter_raises_on_malformed_json(monkeypatch: pytest.MonkeyPatch) -> None:
    blocks = [SimpleNamespace(type="text", text="isto não é json")]
    generator = build_generator_with_fake_response(monkeypatch, fake_response(blocks=blocks))
    with pytest.raises(GenerationUnavailable):
        generator("pergunta", [DOC])


def test_sdk_adapter_raises_when_there_is_no_text_block(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resposta só com bloco de raciocínio (thinking), sem texto para fazer parse."""
    blocks = [SimpleNamespace(type="thinking", text="raciocinando...")]
    generator = build_generator_with_fake_response(monkeypatch, fake_response(blocks=blocks))
    with pytest.raises(GenerationUnavailable):
        generator("pergunta", [DOC])


class FakeCli:
    def __init__(self, output: dict[str, Any] | None = None, error: Exception | None = None):
        self.output, self.error = output, error
        self.calls: list[dict[str, Any]] = []

    def run(
        self,
        prompt: str,
        *,
        system_prompt: str,
        json_schema: dict[str, Any],
        mcp: McpServer | None = None,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "prompt": prompt,
                "system_prompt": system_prompt,
                "json_schema": json_schema,
                "mcp": mcp,
            }
        )
        if self.error is not None:
            raise self.error
        return self.output


def test_cli_generator_sends_the_rules_and_sources_and_parses_the_result() -> None:
    cli = FakeCli({"covered": True, "answer": "Renda fixa [1]."})
    result = build_cli_generator(cli)("O que é CDB?", [DOC])
    assert result == GenerationResult(covered=True, answer="Renda fixa [1].")
    call = cli.calls[0]
    assert call["system_prompt"] == SYSTEM_PROMPT
    assert call["prompt"].startswith("Pergunta: O que é CDB?")
    assert '[1] "Vídeo A"' in call["prompt"]
    assert call["json_schema"] == RESULT_SCHEMA
    assert call["mcp"] is None


def test_cli_failure_raises_unavailable() -> None:
    with pytest.raises(GenerationUnavailable):
        build_cli_generator(FakeCli(error=ClaudeCliError("deslogado")))("x", [DOC])


def test_cli_output_outside_the_schema_raises_unavailable() -> None:
    with pytest.raises(GenerationUnavailable):
        build_cli_generator(FakeCli({"answer": "sem o covered"}))("x", [DOC])
