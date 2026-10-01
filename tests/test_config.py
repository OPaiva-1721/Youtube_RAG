import pytest
from pydantic import ValidationError

from app.config import Settings


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ignora variáveis que existam na máquina: os testes partem só dos padrões."""
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)


def test_defaults_match_the_spec() -> None:
    settings = Settings(_env_file=None)
    assert settings.database_url == "postgresql://rag:rag@localhost:5433/rag"
    assert settings.test_database_url == "postgresql://rag:rag@localhost:5433/rag_test"
    assert settings.youtube_channel_id == "UCM3vJxmuJJkk1r0yzFI9eZg"
    assert (settings.anthropic_model, settings.anthropic_effort) == ("claude-opus-5-5", "medium")
    assert (settings.embedding_model, settings.embedding_batch_size) == ("BAAI/bge-m3", 16)
    assert (settings.max_videos, settings.max_pages, settings.min_duration_s) == (100, 10, 180)
    assert (
        settings.chunk_target_s,
        settings.chunk_max_s,
        settings.chunk_overlap_s,
        settings.chunk_pause_s,
    ) == (60.0, 90.0, 12.0, 1.0)
    assert settings.top_k == 8
    assert settings.youtube_api_key is None
    assert settings.anthropic_api_key is None


def test_environment_overrides_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TOP_K", "5")
    assert Settings(_env_file=None).top_k == 5


def test_empty_api_keys_count_as_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setenv("YOUTUBE_API_KEY", "")
    settings = Settings(_env_file=None)
    assert settings.anthropic_api_key is None
    assert settings.youtube_api_key is None


def test_api_key_does_not_leak_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-segredo")
    settings = Settings(_env_file=None)
    assert "sk-segredo" not in repr(settings)
    assert settings.anthropic_api_key is not None
    assert settings.anthropic_api_key.get_secret_value() == "sk-segredo"


def test_chunking_params_come_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.ingest.chunking import ChunkingParams

    monkeypatch.setenv("CHUNK_OVERLAP_S", "30")
    params = Settings(_env_file=None).chunking_params()
    assert params == ChunkingParams(target_s=60.0, max_s=90.0, overlap_s=30.0, pause_s=1.0)


def test_cli_provider_defaults() -> None:
    settings = Settings(_env_file=None)
    assert settings.llm_provider == "api"
    assert (settings.claude_cli, settings.claude_model) == ("claude", "")
    assert settings.claude_timeout == 180.0
    assert settings.mcp_base_url == "http://127.0.0.1:8000"


def test_unknown_llm_provider_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_queue_defaults() -> None:
    settings = Settings(_env_file=None)
    assert settings.redis_url == "redis://localhost:6380/0"
    assert settings.transcribe_rate_limit == "20/m"


def test_sse_defaults() -> None:
    settings = Settings(_env_file=None)
    assert settings.jobs_poll_interval_s == 1.0
    assert settings.jobs_sse_max_s == 3600.0
    assert settings.jobs_sse_heartbeat_s == 15.0


def test_whisper_defaults() -> None:
    settings = Settings(_env_file=None)
    assert settings.whisper_enabled is True
    assert settings.whisper_model == "small"
    assert settings.whisper_compute_type == "int8"
    assert settings.whisper_language == "pt"
    assert settings.whisper_max_duration_s == 5400.0
