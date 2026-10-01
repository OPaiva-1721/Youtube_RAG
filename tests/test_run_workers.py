import socket
import sys

import pytest

import scripts.run_workers as run_workers
from app.worker.celery_app import QUEUES


class FakeProcess:
    """Sai sozinho depois de `exits_after` consultas ao poll, ou nunca (None)."""

    def __init__(self, exits_after: int | None) -> None:
        self.exits_after = exits_after
        self.polls = 0

    def poll(self) -> int | None:
        self.polls += 1
        if self.exits_after is not None and self.polls > self.exits_after:
            return 0
        return None


class Clock:
    """Tempo falso: cada `sleep` avança o relógio, sem esperar de verdade."""

    def __init__(self) -> None:
        self.now = 0.0

    def sleep(self, seconds: float) -> None:
        self.now += seconds

    def monotonic(self) -> float:
        return self.now


def test_worker_command_runs_one_solo_worker_for_the_queue() -> None:
    command = run_workers.worker_command("embed")
    assert command[:3] == [sys.executable, "-m", "celery"]
    assert command[command.index("-A") + 1] == "app.worker.celery_app:celery_app"
    assert command[command.index("-Q") + 1] == "embed"
    assert "--pool=solo" in command
    assert command[command.index("-n") + 1] == f"embed@{socket.gethostname()}"


def test_there_is_one_worker_per_queue() -> None:
    assert run_workers.QUEUES == QUEUES == ("list", "transcribe", "whisper", "chunk", "embed")


def test_shutdown_is_clean_when_the_workers_exit_in_time() -> None:
    clock = Clock()
    processes = {"list": FakeProcess(2), "embed": FakeProcess(5)}
    broadcasts: list[list[str]] = []
    killed: list[object] = []
    run_workers.shutdown_workers(
        processes,
        broadcast=broadcasts.append,
        kill=killed.append,
        wait_s=30,
        sleep=clock.sleep,
        clock=clock.monotonic,
    )
    host = socket.gethostname()
    assert broadcasts == [[f"list@{host}", f"embed@{host}"]]
    assert killed == []


def test_shutdown_kills_only_the_workers_that_do_not_leave_in_time() -> None:
    clock = Clock()
    stuck, polite = FakeProcess(None), FakeProcess(1)
    killed: list[object] = []
    run_workers.shutdown_workers(
        {"embed": stuck, "list": polite},
        broadcast=lambda nodes: None,
        kill=killed.append,
        wait_s=10,
        sleep=clock.sleep,
        clock=clock.monotonic,
    )
    assert killed == [stuck]
    assert clock.now >= 10


def test_shutdown_kills_everyone_when_the_broadcast_fails() -> None:
    def broken(nodes: list[str]) -> None:
        raise ConnectionError("Redis fora do ar")

    clock = Clock()
    first, second = FakeProcess(None), FakeProcess(None)
    killed: list[object] = []
    run_workers.shutdown_workers(
        {"list": first, "embed": second},
        broadcast=broken,
        kill=killed.append,
        wait_s=10,
        sleep=clock.sleep,
        clock=clock.monotonic,
    )
    assert killed == [first, second]
    assert clock.now == 0  # sem o pedido de encerramento limpo, não adianta esperar


def test_shutdown_ignores_workers_that_already_exited() -> None:
    broadcasts: list[list[str]] = []
    run_workers.shutdown_workers(
        {"list": FakeProcess(0)},
        broadcast=broadcasts.append,
        kill=lambda p: pytest.fail("não deveria matar"),
        wait_s=10,
        sleep=lambda s: None,
        clock=Clock().monotonic,
    )
    assert broadcasts == []


def test_kill_tree_uses_taskkill_on_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    commands: list[list[str]] = []
    monkeypatch.setattr(
        run_workers.subprocess, "run", lambda command, **kwargs: commands.append(command)
    )

    class Proc:
        pid = 99

        def kill(self) -> None:
            raise AssertionError("no Windows é o taskkill que mata a árvore")

    run_workers.kill_tree(Proc(), platform="win32")
    assert commands == [["taskkill", "/T", "/F", "/PID", "99"]]


def test_kill_tree_kills_the_process_elsewhere() -> None:
    killed: list[bool] = []

    class Proc:
        pid = 99

        def kill(self) -> None:
            killed.append(True)

    run_workers.kill_tree(Proc(), platform="linux")
    assert killed == [True]
