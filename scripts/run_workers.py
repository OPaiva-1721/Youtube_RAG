"""Sobe os 5 workers do Celery (um por etapa) e os encerra juntos no Ctrl+C.

Uso: uv run python -m scripts.run_workers   (com o Redis e o Postgres no ar)

Cada worker usa `--pool=solo`: o Celery não suporta o pool padrão (prefork) no Windows. Os
workers são iniciados num grupo de processos novo, então o Ctrl+C do terminal só chega aqui; o
encerramento é pedido pelo `broadcast("shutdown")` do Celery, que deixa cada worker terminar a
tarefa em andamento (validação V6). O `CTRL_BREAK_EVENT` não serve: no Windows ele mata o
worker na hora, no meio da tarefa.
"""

import logging
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from typing import Any

from app.cli import setup_cli
from app.worker.celery_app import QUEUES, celery_app

log = logging.getLogger("scripts.run_workers")

# Etapas curtas; a do Whisper pode levar bem mais e, se não sair em 120 s, é morta (a etapa
# recomeça do zero ao reenviar o canal).
SHUTDOWN_WAIT_S = 120


def node_name(queue: str) -> str:
    return f"{queue}@{socket.gethostname()}"


def worker_command(queue: str) -> list[str]:
    return [
        sys.executable,
        "-m",
        "celery",
        "-A",
        "app.worker.celery_app:celery_app",
        "worker",
        "-Q",
        queue,
        "--pool=solo",
        "--loglevel=warning",
        "-n",
        node_name(queue),
    ]


def kill_tree(process: Any, platform: str = sys.platform) -> None:
    """Mata o worker e os filhos (no Windows, `kill()` só mataria o wrapper)."""
    if platform == "win32":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True)
    else:
        process.kill()


def shutdown_workers(
    processes: Mapping[str, Any],
    *,
    broadcast: Callable[[list[str]], None],
    kill: Callable[[Any], None],
    wait_s: float = SHUTDOWN_WAIT_S,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    """Pede o encerramento limpo, espera até `wait_s` e mata só o que não saiu."""
    alive = {queue: p for queue, p in processes.items() if p.poll() is None}
    if not alive:
        return
    log.info("Encerrando os workers (cada um termina a tarefa em andamento)...")
    try:
        broadcast([node_name(queue) for queue in alive])
    except Exception:
        log.exception("Não foi possível pedir o encerramento limpo; matando os workers")
        for process in alive.values():
            kill(process)
        return
    deadline = clock() + wait_s
    while alive and clock() < deadline:
        sleep(0.5)
        alive = {queue: p for queue, p in alive.items() if p.poll() is None}
    for queue, process in alive.items():
        log.warning("O worker %s não saiu em %.0f s; matando", queue, wait_s)
        kill(process)


def _broadcast_shutdown(nodes: list[str]) -> None:
    celery_app.control.broadcast("shutdown", destination=nodes)


def main() -> int:
    setup_cli()
    new_group = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    processes = {
        queue: subprocess.Popen(worker_command(queue), creationflags=new_group) for queue in QUEUES
    }
    log.info("Workers no ar: %s. Ctrl+C para encerrar.", ", ".join(QUEUES))
    code = 0
    try:
        while all(process.poll() is None for process in processes.values()):
            time.sleep(1)
        died = [queue for queue, p in processes.items() if p.poll() is not None]
        log.error("Worker(s) %s saíram sozinhos; encerrando os outros.", ", ".join(died))
        code = 1
    except KeyboardInterrupt:
        log.info("Ctrl+C recebido.")
    try:
        shutdown_workers(processes, broadcast=_broadcast_shutdown, kill=kill_tree)
    except KeyboardInterrupt:  # segundo Ctrl+C: sem esperar mais
        log.warning("Segundo Ctrl+C: matando os workers agora.")
        for process in processes.values():
            if process.poll() is None:
                kill_tree(process)
    return code


if __name__ == "__main__":
    sys.exit(main())
