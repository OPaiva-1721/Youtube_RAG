"""Mostra como a legenda de um vídeo vira chunks, sem gravar nada no banco.

Uso: uv run python -m scripts.preview_chunks VIDEO_ID
"""

import argparse
import sys
from collections import Counter
from itertools import pairwise

from app.cli import setup_cli
from app.config import Settings
from app.ingest.chunking import chunk_segments
from app.ingest.transcript import (
    SOURCE_LABELS,
    TranscriptUnavailable,
    YouTubeBlocked,
    YouTubeCaptionsProvider,
)
from app.rag.citations import format_timestamp, youtube_url

CUT_LABELS = {"pause": "pausa", "max": "máximo", "end": "fim"}


def main(argv: list[str] | None = None) -> int:
    setup_cli()
    parser = argparse.ArgumentParser(description="Mostra os chunks de um vídeo, sem gravar nada.")
    parser.add_argument("video_id", help="ID do vídeo (o trecho depois de v= na URL)")
    args = parser.parse_args(argv)

    params = Settings().chunking_params()
    try:
        transcript = YouTubeCaptionsProvider().fetch(args.video_id)
    except (TranscriptUnavailable, YouTubeBlocked) as exc:
        print(f"Sem transcrição para {args.video_id}: {exc}", file=sys.stderr)
        return 1

    segments = transcript.segments
    pauses = sum(1 for a, b in pairwise(segments) if b.start - a.end >= params.pause_s)
    chunks = chunk_segments(segments, params)
    print(
        f"{SOURCE_LABELS[transcript.source]}: {len(segments)} segmentos, "
        f"{pauses} pausas de {params.pause_s:g} s ou mais, {len(chunks)} chunks"
    )
    for chunk in chunks:
        span = f"{format_timestamp(chunk.start_s)}–{format_timestamp(chunk.end_s)}"
        duration = chunk.end_s - chunk.start_s
        print(
            f"[{chunk.index:02d}] {span} ({duration:.0f} s, corte: "
            f"{CUT_LABELS[chunk.cut_reason]}) {youtube_url(args.video_id, chunk.start_s)}"
        )
        print(f"     {chunk.text[:100]}...")
    cuts = Counter(chunk.cut_reason for chunk in chunks)
    print(f"Cortes: {cuts['pause']} por pausa, {cuts['max']} no máximo, {cuts['end']} no fim")
    return 0


if __name__ == "__main__":
    sys.exit(main())
