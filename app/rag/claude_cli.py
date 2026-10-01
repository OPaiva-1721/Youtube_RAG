"""Execução do CLI `claude` em modo headless (`claude -p`), autenticado pela assinatura Pro/Max.

É o único ponto do projeto que inicia o CLI. Decisões (spec 2026-10-01, validação V5):
- o prompt vai por stdin e o system prompt por arquivo: no Windows o `claude` é um `.cmd`, e
  texto multilinha (ou com `%`) como argumento quebra o parsing do cmd.exe;
- cwd = diretório temporário vazio: no diretório do projeto, o CLI leria o CLAUDE.md e as configs;
- ambiente filtrado: sem ANTHROPIC_*, o CLI não troca a assinatura por cobrança por token;
- no timeout, a árvore inteira morre: no Windows, matar o .cmd deixaria o Node vivo.
"""

import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

# Pontos de troca para os testes: nenhum teste comum inicia o CLI (ver tests/conftest.py).
_popen = subprocess.Popen
_run = subprocess.run

_KEEP = frozenset({"CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_CONFIG_DIR", "CLAUDE_CONFIG_DIR"})
_EXCERPT = 500  # caracteres do stderr/result que entram na mensagem de erro


class ClaudeCliError(Exception):
    """O CLI falhou: não iniciou, deslogado, timeout, erro ou saída fora do esperado."""


@dataclass(frozen=True)
class McpServer:
    """Um servidor MCP via HTTP para o CLI. As ferramentas aparecem como `mcp__<name>__<tool>`."""

    name: str
    url: str
    headers: dict[str, str] = field(default_factory=dict)


class CliRunner(Protocol):
    """O que o resto do código precisa do CLI (os testes passam versões falsas)."""

    def run(
        self,
        prompt: str,
        *,
        system_prompt: str,
        json_schema: dict[str, Any],
        mcp: McpServer | None = None,
    ) -> dict[str, Any]: ...


def filtered_env(environ: Mapping[str, str]) -> dict[str, str]:
    """Copia o ambiente sem as variáveis que tirariam o CLI da assinatura Pro/Max
    (API key, Bedrock/Vertex, pulos de autenticação)."""
    env: dict[str, str] = {}
    for name, value in environ.items():
        switches_auth = name.startswith(("ANTHROPIC_", "CLAUDE_CODE_USE_")) or (
            name.startswith("CLAUDE_CODE_SKIP_") and name.endswith("_AUTH")
        )
        if switches_auth and name not in _KEEP:
            continue
        env[name] = value
    return env


def parse_envelope(returncode: int, stdout: str, stderr: str) -> dict[str, Any]:
    """Lê o envelope do `--output-format json` e devolve o `structured_output`."""
    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError:
        payload = None
    if not isinstance(payload, dict):
        raise ClaudeCliError(
            f"a saída não é um envelope JSON (código {returncode}); stderr: {stderr[:_EXCERPT]!r}"
        )
    if returncode != 0 or payload.get("is_error"):
        detail = str(payload.get("result", ""))[:_EXCERPT]
        raise ClaudeCliError(
            f"o CLI terminou com erro (código {returncode}): {detail!r}; "
            f"stderr: {stderr[:_EXCERPT]!r}"
        )
    structured = payload.get("structured_output")
    if not isinstance(structured, dict):
        raise ClaudeCliError("o envelope não trouxe structured_output")
    return structured


def _kill_tree(process: Any, platform: str = sys.platform) -> None:
    """Mata o processo e os filhos. No Windows, `kill()` só mataria o wrapper .cmd, e o Node
    (talvez travado numa chamada de rede) continuaria vivo."""
    if platform == "win32":
        _run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True, check=False)
    else:
        process.kill()


@dataclass(frozen=True)
class ClaudeCli:
    executable: str  # caminho completo, de shutil.which (no Windows, o claude.cmd)
    model: str = ""  # vazio = modelo padrão do CLI
    timeout_s: float = 180.0

    def build_command(
        self, system_prompt_file: Path, json_schema: dict[str, Any], mcp: McpServer | None
    ) -> list[str]:
        command = [
            self.executable,
            "-p",
            "--output-format", "json",  # envelope com is_error e structured_output
            "--system-prompt-file", str(system_prompt_file),
            "--setting-sources", "",  # ignora as settings do usuário e do projeto
            "--no-session-persistence",
            "--tools", "",  # nenhuma ferramenta embutida (Bash, Read, ...)
            "--json-schema", json.dumps(json_schema),
        ]  # fmt: skip
        if self.model:
            command += ["--model", self.model]
        if mcp is not None:
            server = {"type": "http", "url": mcp.url, "headers": mcp.headers}
            command += [
                "--mcp-config", json.dumps({"mcpServers": {mcp.name: server}}),
                "--strict-mcp-config",  # ignora os servidores MCP configurados na máquina
                "--allowedTools", f"mcp__{mcp.name}__*",  # libera as nossas sem pedir permissão
            ]  # fmt: skip
        return command

    def run(
        self,
        prompt: str,
        *,
        system_prompt: str,
        json_schema: dict[str, Any],
        mcp: McpServer | None = None,
    ) -> dict[str, Any]:
        """Roda o CLI e devolve o objeto validado pelo `--json-schema`."""
        # ignore_cleanup_errors: no Windows, um processo recém-morto ainda pode segurar a pasta.
        with tempfile.TemporaryDirectory(prefix="claude-cli-", ignore_cleanup_errors=True) as cwd:
            system_file = Path(cwd, "system.txt")
            system_file.write_text(system_prompt, encoding="utf-8")
            command = self.build_command(system_file, json_schema, mcp)
            try:
                process = _popen(
                    command,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    cwd=cwd,
                    env=filtered_env(os.environ),
                )
            except OSError as exc:
                raise ClaudeCliError(f"não foi possível iniciar {self.executable}: {exc}") from exc
            try:
                stdout, stderr = process.communicate(prompt, timeout=self.timeout_s)
            except subprocess.TimeoutExpired as exc:
                _kill_tree(process)
                process.communicate()  # recolhe o processo morto
                raise ClaudeCliError(f"o CLI passou do timeout de {self.timeout_s:.0f} s") from exc
        return parse_envelope(process.returncode, stdout, stderr)
