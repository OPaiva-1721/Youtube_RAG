"""Execução do CLI `claude` em modo headless (`claude -p`), autenticado pela assinatura Pro/Max.

É o único ponto do projeto que inicia o CLI. Decisões (spec 2026-10-01, validação V5):
- o prompt vai por stdin e o system prompt por arquivo: no Windows o `claude` é um `.cmd`, e
  texto multilinha (ou com `%`) como argumento quebra o parsing do cmd.exe;
- cwd = diretório temporário vazio: no diretório do projeto, o CLI leria o CLAUDE.md e as configs;
- ambiente filtrado: sem ANTHROPIC_*, o CLI não troca a assinatura por cobrança por token;
  sem as variáveis de uma sessão pai do Claude Code, ele não se anexa a ela nem muda de
  comportamento;
- no timeout, a árvore inteira morre: no Windows, matar o .cmd deixaria o Node vivo;
- os argumentos JSON são seguros no cmd.exe: o schema escapa &|<>^%! como \\uXXXX e a config
  do MCP vai por arquivo (também tira o token da linha de comando do processo).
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

# Variáveis que o filho não herda: provedores/API key (tiram o CLI da assinatura) e as de uma
# sessão pai do Claude Code (o filho se anexaria a ela). Ver `filtered_env`.
_DROP_PREFIXES = ("ANTHROPIC_", "CLAUDE_CODE_", "CLAUDE_AGENT_SDK_", "MCP_")
_DROP_NAMES = frozenset({"CLAUDECODE", "CLAUDE_PID", "CLAUDE_EFFORT"})
_KEEP = frozenset({"CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_CONFIG_DIR", "CLAUDE_CONFIG_DIR"})
_REAP_TIMEOUT_S = 5  # espera máxima para recolher o processo morto depois do timeout
_EXCERPT = 500  # caracteres do stderr/result que entram na mensagem de erro
# O cmd.exe interpreta estes caracteres mesmo entre aspas; a escape unicode é o mesmo JSON.
_CMD_UNSAFE = str.maketrans({c: f"\\u{ord(c):04x}" for c in "&|<>^%!"})


def _argv_json(value: Any) -> str:
    """JSON seguro para o argv do claude.cmd: o cmd.exe interpretaria &|<>^%!."""
    return json.dumps(value).translate(_CMD_UNSAFE)


class ClaudeCliError(Exception):
    """O CLI falhou: não iniciou, deslogado, timeout, erro ou saída fora do esperado."""


@dataclass(frozen=True)
class McpServer:
    """Um servidor MCP via HTTP para o CLI. As ferramentas aparecem como `mcp__<name>__<tool>`."""

    name: str
    url: str
    headers: dict[str, str] = field(default_factory=dict, repr=False)  # tem o token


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
    """Copia o ambiente sem duas famílias de variáveis:
    1. as que tirariam o CLI da assinatura Pro/Max (API key, Bedrock/Vertex, pulos de
       autenticação, outros provedores);
    2. as de uma sessão pai do Claude Code (quando a API sobe de dentro dele): o filho tentaria
       se anexar a ela ou mudaria de comportamento (ex.: MCP conectando em segundo plano, e o
       primeiro turno ficaria sem as ferramentas).
    O token OAuth e os diretórios de config ficam (`_KEEP`)."""
    return {
        name: value
        for name, value in environ.items()
        if name in _KEEP or not (name in _DROP_NAMES or name.startswith(_DROP_PREFIXES))
    }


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
        self, workdir: Path, json_schema: dict[str, Any], mcp: McpServer | None
    ) -> list[str]:
        """Monta o comando. Só referencia arquivos de `workdir` (quem os grava é o `run`)."""
        command = [
            self.executable,
            "-p",
            "--output-format", "json",  # envelope com is_error e structured_output
            "--system-prompt-file", str(workdir / "system.txt"),
            "--setting-sources", "",  # ignora as settings do usuário e do projeto
            "--no-session-persistence",
            "--tools", "",  # nenhuma ferramenta embutida (Bash, Read, ...)
            "--json-schema", _argv_json(json_schema),
        ]  # fmt: skip
        if self.model:
            command += ["--model", self.model]
        if mcp is not None:
            command += [
                "--mcp-config", str(workdir / "mcp.json"),  # arquivo: o token não vai no argv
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
            workdir = Path(cwd)
            (workdir / "system.txt").write_text(system_prompt, encoding="utf-8")
            if mcp is not None:
                server = {"type": "http", "url": mcp.url, "headers": mcp.headers}
                config = json.dumps({"mcpServers": {mcp.name: server}})
                (workdir / "mcp.json").write_text(config, encoding="utf-8")
            command = self.build_command(workdir, json_schema, mcp)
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
                try:
                    _kill_tree(process)
                except OSError:
                    process.kill()  # sem taskkill, ao menos o wrapper morre
                try:
                    process.communicate(timeout=_REAP_TIMEOUT_S)  # recolhe sem travar de novo
                except subprocess.TimeoutExpired:
                    pass  # um neto preso segurando os pipes: desistimos de recolher
                raise ClaudeCliError(f"o CLI passou do timeout de {self.timeout_s:.0f} s") from exc
        return parse_envelope(process.returncode, stdout, stderr)
