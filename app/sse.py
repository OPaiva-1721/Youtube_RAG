"""Formato Server-Sent Events usado pelos endpoints de streaming."""

import json


def sse(event: str, data: object) -> str:
    """Um evento SSE: nome + uma linha de JSON + linha em branco."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
