"""Chunking: agrupa os segmentos da legenda em trechos de ~1 minuto, preservando os timestamps."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from app.ingest.transcript import Segment

CutReason = Literal["pause", "max", "end"]


@dataclass(frozen=True)
class ChunkingParams:
    target_s: float = 60.0  # a partir daqui, corta na primeira pausa
    max_s: float = 90.0  # corta aqui mesmo sem pausa
    overlap_s: float = 12.0  # o próximo chunk repete os segmentos dos últimos 12 s
    pause_s: float = 1.0  # intervalo mínimo entre segmentos para contar como pausa

    def __post_init__(self) -> None:
        if not 0 <= self.overlap_s < self.target_s <= self.max_s:
            raise ValueError("parâmetros inválidos: exigido 0 <= overlap_s < target_s <= max_s")
        if self.pause_s < 0:
            raise ValueError("pause_s não pode ser negativo")


@dataclass(frozen=True)
class Chunk:
    index: int
    start_s: float
    end_s: float
    text: str
    cut_reason: CutReason  # diagnóstico para o preview_chunks; não vai para o banco


def _make_chunk(index: int, segments: Sequence[Segment], cut_reason: CutReason) -> Chunk:
    return Chunk(
        index=index,
        start_s=segments[0].start,
        end_s=segments[-1].end,
        text=" ".join(segment.text for segment in segments),
        cut_reason=cut_reason,
    )


def chunk_segments(segments: Sequence[Segment], params: ChunkingParams) -> list[Chunk]:
    chunks: list[Chunk] = []
    current: list[Segment] = []

    for segment in segments:
        if current:
            duration = current[-1].end - current[0].start
            pause = segment.start - current[-1].end
            cut_at_pause = duration >= params.target_s and pause >= params.pause_s
            exceeds_max = segment.end - current[0].start > params.max_s
            if cut_at_pause or exceeds_max:
                chunks.append(_make_chunk(len(chunks), current, "pause" if cut_at_pause else "max"))
                # Overlap: o próximo chunk começa com os segmentos dos últimos `overlap_s`
                # segundos, para que uma resposta na fronteira apareça inteira em algum chunk.
                end = current[-1].end
                if params.overlap_s > 0:
                    current = [s for s in current if s.start >= end - params.overlap_s]
                else:
                    current = []
                if current and segment.end - current[0].start > params.max_s:
                    current = []  # o segmento novo não cabe nem com o overlap
        current.append(segment)

    if current:
        # Um chunk só fecha *antes* de receber um segmento novo; por isso o último
        # sempre tem conteúdo inédito, nunca só repetição.
        chunks.append(_make_chunk(len(chunks), current, "end"))
    return chunks
