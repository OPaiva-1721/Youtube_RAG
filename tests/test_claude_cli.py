import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from app.rag import claude_cli
from app.rag.claude_cli import ClaudeCli, ClaudeCliError, McpServer, filtered_env, parse_envelope

SCHEMA = {"type": "object", "properties": {"covered": {"type": "boolean"}}, "required": ["covered"]}


def envelope(**overrides: Any) -> str:
    payload = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": '{"covered": true}',
        "structured_output": {"covered": True},
    }
    return json.dumps({**payload, **overrides})


class FakeProcess:
    pid = 4321

    def __init__(
        self, stdout: str = "", stderr: str = "", returncode: int = 0, hang: bool = False
    ) -> None:
        self.stdout, self.stderr, self.returncode, self.hang = stdout, stderr, returncode, hang
        self.inputs: list[str] = []
        self.killed = False

    def communicate(self, input: str | None = None, timeout: float | None = None) -> tuple:
        if input is not None:
            self.inputs.append(input)
        if self.hang and timeout is not None:  # trava na chamada com timeout
            raise subprocess.TimeoutExpired("claude", timeout)
        return self.stdout, self.stderr

    def kill(self) -> None:
        self.killed = True


@pytest.fixture
def spawn(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Instala um processo falso no lugar do Popen e guarda como ele foi chamado."""

    def install(process: FakeProcess) -> dict[str, Any]:
        seen: dict[str, Any] = {}

        def popen(command: list[str], **kwargs: Any) -> FakeProcess:
            seen.update(kwargs, command=command)
            # O diretório temporário some depois do run: o system prompt é lido aqui.
            seen["system_prompt"] = Path(flag(command, "--system-prompt-file")).read_text("utf-8")
            if "--mcp-config" in command:
                seen["mcp_config"] = json.loads(
                    Path(flag(command, "--mcp-config")).read_text("utf-8")
                )
            return process

        monkeypatch.setattr(claude_cli, "_popen", popen)
        return seen

    return install


def flag(command: list[str], name: str) -> str:
    return command[command.index(name) + 1]


def test_command_isolates_the_cli_and_sends_the_prompt_by_stdin(spawn: Any) -> None:
    process = FakeProcess(stdout=envelope())
    seen = spawn(process)
    ClaudeCli("C:/bin/claude.cmd").run(
        "Pergunta: x", system_prompt="Regra 1\nRegra 2 100%", json_schema=SCHEMA
    )
    command = seen["command"]
    assert command[:2] == ["C:/bin/claude.cmd", "-p"]
    assert flag(command, "--output-format") == "json"
    assert flag(command, "--tools") == ""
    assert flag(command, "--setting-sources") == ""
    assert "--no-session-persistence" in command
    assert json.loads(flag(command, "--json-schema")) == SCHEMA
    assert "--model" not in command and "--mcp-config" not in command
    assert seen["system_prompt"] == "Regra 1\nRegra 2 100%"
    assert process.inputs == ["Pergunta: x"]
    assert Path(seen["cwd"]) != Path.cwd()
    assert not Path(seen["cwd"]).exists()  # o diretório temporário é removido


def test_schema_is_escaped_for_cmd_exe(spawn: Any) -> None:
    schema = {"type": "object", "description": "a & b 100% <x> | ^!"}
    seen = spawn(FakeProcess(stdout=envelope()))
    ClaudeCli("claude").run("x", system_prompt="s", json_schema=schema)
    raw = flag(seen["command"], "--json-schema")
    assert json.loads(raw) == schema
    assert not any(char in raw for char in "&%<>|^!")


def test_model_is_passed_only_when_set(spawn: Any) -> None:
    seen = spawn(FakeProcess(stdout=envelope()))
    ClaudeCli("claude", model="claude-opus-5-5").run("x", system_prompt="s", json_schema=SCHEMA)
    assert flag(seen["command"], "--model") == "claude-opus-5-5"


def test_mcp_server_is_the_only_one_and_its_tools_are_allowed(spawn: Any) -> None:
    seen = spawn(FakeProcess(stdout=envelope()))
    mcp = McpServer(name="rag", url="http://127.0.0.1:8000/mcp/", headers={"X-Ask-Token": "tok"})
    ClaudeCli("claude").run("x", system_prompt="s", json_schema=SCHEMA, mcp=mcp)
    command = seen["command"]
    assert seen["mcp_config"] == {
        "mcpServers": {
            "rag": {
                "type": "http",
                "url": "http://127.0.0.1:8000/mcp/",
                "headers": {"X-Ask-Token": "tok"},
            }
        }
    }
    assert not any("tok" in part for part in command)  # o token não vai no argv
    assert "--strict-mcp-config" in command
    assert flag(command, "--allowedTools") == "mcp__rag__*"


def test_env_drops_the_variables_that_switch_away_from_the_subscription() -> None:
    env = filtered_env(
        {
            "PATH": "/bin",
            "ANTHROPIC_API_KEY": "sk-ant-x",
            "ANTHROPIC_BASE_URL": "http://proxy",
            "CLAUDE_CODE_USE_BEDROCK": "1",
            "CLAUDE_CODE_SKIP_BEDROCK_AUTH": "1",
            "CLAUDE_CODE_OAUTH_TOKEN": "oauth",
            "ANTHROPIC_CONFIG_DIR": "/cfg",
            "CLAUDE_CONFIG_DIR": "/cfg2",
        }
    )
    assert env == {
        "PATH": "/bin",
        "CLAUDE_CODE_OAUTH_TOKEN": "oauth",
        "ANTHROPIC_CONFIG_DIR": "/cfg",
        "CLAUDE_CONFIG_DIR": "/cfg2",
    }


def test_env_drops_the_variables_of_a_parent_claude_code_session() -> None:
    env = filtered_env(
        {
            "PATH": "/bin",
            "USERPROFILE": "C:/Users/x",
            "CLAUDECODE": "1",
            "CLAUDE_CODE_ENTRYPOINT": "cli",
            "CLAUDE_CODE_SESSION_ID": "abc",
            "CLAUDE_CODE_CHILD_SESSION": "1",
            "CLAUDE_CODE_MESSAGING_SOCKET": "sock",
            "CLAUDE_CODE_MESSAGING_TOKEN": "tok",
            "CLAUDE_PID": "123",
            "CLAUDE_EFFORT": "high",
            "MCP_CONNECTION_NONBLOCKING": "1",
            "CLAUDE_AGENT_SDK_VERSION": "1.0",
            "CLAUDE_CODE_OAUTH_TOKEN": "oauth",
        }
    )
    assert env == {"PATH": "/bin", "USERPROFILE": "C:/Users/x", "CLAUDE_CODE_OAUTH_TOKEN": "oauth"}


def test_run_passes_the_filtered_environment(spawn: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-do-env")
    seen = spawn(FakeProcess(stdout=envelope()))
    ClaudeCli("claude").run("x", system_prompt="s", json_schema=SCHEMA)
    assert "ANTHROPIC_API_KEY" not in seen["env"]
    assert seen["env"]["PATH"] == os.environ["PATH"]


def test_structured_output_is_returned(spawn: Any) -> None:
    spawn(FakeProcess(stdout=envelope(structured_output={"covered": False})))
    output = ClaudeCli("claude").run("x", system_prompt="s", json_schema=SCHEMA)
    assert output == {"covered": False}


@pytest.mark.parametrize(
    ("returncode", "stdout"),
    [
        (0, envelope(is_error=True, result="Not logged in")),
        (1, envelope()),
        (0, "isto não é JSON"),
        (0, "null"),
        (0, envelope(structured_output=None)),
    ],
    ids=["is_error", "returncode", "not-json", "not-an-object", "no-structured-output"],
)
def test_bad_envelopes_raise(returncode: int, stdout: str) -> None:
    with pytest.raises(ClaudeCliError):
        parse_envelope(returncode, stdout, "stderr")


def test_is_error_message_has_the_cli_result() -> None:
    with pytest.raises(ClaudeCliError, match="Not logged in"):
        parse_envelope(0, envelope(is_error=True, result="Not logged in"), "")


def test_long_stderr_is_truncated_in_the_error() -> None:
    with pytest.raises(ClaudeCliError) as info:
        parse_envelope(1, "isto não é JSON", "e" * 10_000)
    assert len(str(info.value)) < 1_500


def test_mcp_headers_are_not_in_the_repr() -> None:
    assert "tok" not in repr(McpServer("rag", "http://x", {"X-Ask-Token": "tok"}))


def test_timeout_kills_the_process_tree(spawn: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    killed: list[int] = []
    monkeypatch.setattr(claude_cli, "_kill_tree", lambda process: killed.append(process.pid))
    spawn(FakeProcess(hang=True))
    with pytest.raises(ClaudeCliError, match="timeout"):
        ClaudeCli("claude", timeout_s=1).run("x", system_prompt="s", json_schema=SCHEMA)
    assert killed == [4321]


def test_kill_tree_uses_taskkill_on_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    commands: list[list[str]] = []
    monkeypatch.setattr(claude_cli, "_run", lambda command, **kwargs: commands.append(command))
    process = FakeProcess()
    claude_cli._kill_tree(process, platform="win32")
    assert commands == [["taskkill", "/T", "/F", "/PID", "4321"]]
    assert not process.killed


def test_kill_tree_kills_the_process_elsewhere() -> None:
    process = FakeProcess()
    claude_cli._kill_tree(process, platform="linux")
    assert process.killed


def test_missing_executable_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def popen(command: list[str], **kwargs: Any) -> None:
        raise FileNotFoundError(command[0])

    monkeypatch.setattr(claude_cli, "_popen", popen)
    with pytest.raises(ClaudeCliError, match="não foi possível iniciar"):
        ClaudeCli("nao-existe").run("x", system_prompt="s", json_schema=SCHEMA)


def test_timeout_does_not_hang_when_the_reap_hangs_too(
    spawn: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(claude_cli, "_kill_tree", lambda process: None)
    spawn(FakeProcess(hang=True))  # também trava no communicate(timeout=...) de recolher
    with pytest.raises(ClaudeCliError, match="timeout"):
        ClaudeCli("claude", timeout_s=1).run("x", system_prompt="s", json_schema=SCHEMA)


def test_timeout_falls_back_to_kill_when_taskkill_fails(
    spawn: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(process: Any) -> None:
        raise FileNotFoundError("taskkill")

    monkeypatch.setattr(claude_cli, "_kill_tree", broken)
    process = FakeProcess(hang=True)
    spawn(process)
    with pytest.raises(ClaudeCliError, match="timeout"):
        ClaudeCli("claude", timeout_s=1).run("x", system_prompt="s", json_schema=SCHEMA)
    assert process.killed
