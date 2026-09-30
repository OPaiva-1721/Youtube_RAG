"""Preparação comum dos scripts de linha de comando."""

import io
import logging
import sys

import truststore


def setup_cli() -> None:
    # A rede pode inspecionar o TLS (proxy corporativo): usa os certificados do sistema.
    truststore.inject_into_ssl()
    # No Windows, a saída redirecionada usa cp1252; UTF-8 evita erro com caracteres fora dele.
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8")
    # Bibliotecas ficam em WARNING; nossos módulos (app.*, scripts.*) mostram INFO.
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    for name in ("app", "scripts"):
        logging.getLogger(name).setLevel(logging.INFO)
