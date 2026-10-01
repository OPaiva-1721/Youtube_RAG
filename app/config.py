"""Configuração da aplicação, lida de variáveis de ambiente e do arquivo .env."""

from typing import Literal

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.ingest.chunking import ChunkingParams


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = "postgresql://rag:rag@localhost:5433/rag"
    test_database_url: str = "postgresql://rag:rag@localhost:5433/rag_test"

    youtube_api_key: SecretStr | None = None
    youtube_channel_id: str = "UCM3vJxmuJJkk1r0yzFI9eZg"  # Investidor Sardinha (Raul Sena)

    anthropic_api_key: SecretStr | None = None
    anthropic_model: str = "claude-opus-5-5"
    anthropic_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"

    # "api" = SDK anthropic (cobrança por token); "cli" = CLI `claude` com a assinatura Pro/Max,
    # só para uso local (ver docs/specs/2026-10-01-claude-cli-design.md).
    llm_provider: Literal["api", "cli"] = "api"
    claude_cli: str = "claude"
    claude_model: str = ""  # vazio = modelo padrão do CLI
    claude_timeout: float = 180.0  # segundos por execução; o agente faz várias rodadas
    # Onde o CLI acha o /mcp desta API. Use 127.0.0.1 ou localhost COM porta explícita: a
    # proteção contra DNS rebinding do SDK MCP recusa outros Hosts com 421.
    mcp_base_url: str = "http://127.0.0.1:8000"

    embedding_model: str = "BAAI/bge-m3"
    embedding_batch_size: int = 16

    max_videos: int = 100
    max_pages: int = 10
    min_duration_s: int = 180

    chunk_target_s: float = 60.0
    chunk_max_s: float = 90.0
    chunk_overlap_s: float = 12.0
    chunk_pause_s: float = 1.0

    top_k: int = 8
    agent_max_turns: int = 6  # rodadas do /ask/agent (chamadas ao modelo) antes da recusa;
    # no modo cli conta chamadas de ferramenta (o modelo é avisado para responder com o que tem)

    # Fila da Fase 2 (Redis do docker compose, publicado na porta 6380 do host).
    redis_url: str = "redis://localhost:6380/0"
    transcribe_rate_limit: str = "20/m"  # tarefas por minuto, para o YouTube não bloquear

    # Progresso por SSE (GET /jobs/{id}/events): polling no banco, ver
    # docs/specs/2026-10-01-fase-2b-sse-design.md.
    jobs_poll_interval_s: float = 1.0
    jobs_sse_max_s: float = (
        3600.0  # passou disso, o stream fecha com `timeout`; o cliente reconecta
    )
    jobs_sse_heartbeat_s: float = 15.0  # comentário keep-alive para proxies não derrubarem

    # Fallback de transcrição (Fase 2C): faster-whisper local, em CPU. Ver
    # docs/specs/2026-10-01-fase-2c-whisper-design.md.
    whisper_enabled: bool = True
    whisper_model: str = "small"
    whisper_compute_type: str = "int8"
    whisper_language: str = "pt"
    whisper_max_duration_s: float = 5400.0  # 90 min; acima disso o vídeo falha, sem baixar áudio

    @field_validator("youtube_api_key", "anthropic_api_key", mode="before")
    @classmethod
    def _empty_key_is_missing(cls, value: object) -> object:
        # `ANTHROPIC_API_KEY=` vazio no .env conta como chave ausente.
        return value or None

    def chunking_params(self) -> ChunkingParams:
        return ChunkingParams(
            target_s=self.chunk_target_s,
            max_s=self.chunk_max_s,
            overlap_s=self.chunk_overlap_s,
            pause_s=self.chunk_pause_s,
        )
