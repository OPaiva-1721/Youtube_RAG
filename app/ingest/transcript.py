"""Transcrição: busca a legenda de um vídeo e a devolve como segmentos com timestamps."""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from youtube_transcript_api import (
    AgeRestricted,
    CouldNotRetrieveTranscript,
    NoTranscriptFound,
    RequestBlocked,
    TranscriptsDisabled,
    VideoUnavailable,
    VideoUnplayable,
    YouTubeTranscriptApi,
)

TranscriptSource = Literal["manual", "auto", "whisper"]

SOURCE_LABELS: dict[str, str] = {
    "manual": "legenda manual",
    "auto": "legenda automática",
    "whisper": "Whisper",
}

# Ordem de preferência. O canal é brasileiro; "pt" cobre legendas sem região definida.
PORTUGUESE: tuple[str, ...] = ("pt-BR", "pt")


@dataclass(frozen=True)
class Segment:
    start: float  # segundos
    end: float
    text: str


@dataclass(frozen=True)
class Transcript:
    segments: list[Segment]
    source: TranscriptSource


class TranscriptUnavailable(Exception):
    """O vídeo não tem transcrição utilizável; ele é marcado como `failed`."""


class NoCaptions(TranscriptUnavailable):
    """O vídeo existe, mas não tem legenda utilizável (sem faixa em português ou legendas
    desativadas). É o único caso em que o Whisper pode ajudar: vídeo indisponível ou com
    restrição de idade falharia igual no download do áudio."""


class YouTubeBlocked(Exception):
    """O YouTube bloqueou as requisições; a ingestão inteira precisa parar."""


class TranscriptProvider(Protocol):
    def fetch(self, video_id: str) -> Transcript: ...


class CaptionTrack(Protocol):
    """O que usamos de `youtube_transcript_api.Transcript`."""

    language_code: str
    is_generated: bool


_ANNOTATION = re.compile(r"\[[^\]]*\]")  # [Música], [Aplausos], [ __ ]
_SPACES = re.compile(r"\s+")


def normalize_segments(raw: Iterable[tuple[float, float, str]]) -> list[Segment]:
    """Converte (início, duração, texto) em segmentos limpos e ordenados.

    Na legenda automática, a duração de cada linha costuma passar do início da seguinte
    (as linhas ficam na tela em rolagem). Cortamos o fim no início do próximo segmento
    para o `end` refletir a fala, e não o tempo em que a linha ficou na tela.
    """
    cleaned: list[tuple[float, float, str]] = []
    for start, duration, text in raw:
        text = _SPACES.sub(" ", _ANNOTATION.sub(" ", text)).strip()
        if text:
            cleaned.append((start, start + duration, text))
    cleaned.sort(key=lambda item: item[0])

    segments: list[Segment] = []
    for i, (start, end, text) in enumerate(cleaned):
        if i + 1 < len(cleaned):
            end = min(end, cleaned[i + 1][0])
        segments.append(Segment(start=start, end=max(end, start), text=text))
    return segments


def pick_transcript[T: CaptionTrack](
    available: Sequence[T], languages: Sequence[str] = PORTUGUESE
) -> T | None:
    """Legenda manual tem prioridade sobre a automática; em cada tipo, vale a ordem de
    `languages`."""
    for generated in (False, True):
        for language in languages:
            for track in available:
                if track.is_generated == generated and track.language_code == language:
                    return track
    return None


_REASONS: dict[type[Exception], str] = {
    TranscriptsDisabled: "legendas desativadas",
    NoTranscriptFound: "sem legenda em português",
    VideoUnavailable: "vídeo indisponível",
    VideoUnplayable: "vídeo não reproduzível",
    AgeRestricted: "vídeo com restrição de idade",
}


class YouTubeCaptionsProvider:
    """Legendas do próprio YouTube: manual em português; se não houver, a automática."""

    def __init__(
        self, api: YouTubeTranscriptApi | None = None, languages: Sequence[str] = PORTUGUESE
    ) -> None:
        self._api = api or YouTubeTranscriptApi()
        self._languages = languages

    def fetch(self, video_id: str) -> Transcript:
        try:
            chosen = pick_transcript(list(self._api.list(video_id)), self._languages)
            if chosen is None:
                raise NoCaptions("sem legenda em português")
            fetched = chosen.fetch()
        except RequestBlocked as exc:  # IpBlocked é subclasse de RequestBlocked
            raise YouTubeBlocked(type(exc).__name__) from exc
        except CouldNotRetrieveTranscript as exc:
            reason = _REASONS.get(type(exc), type(exc).__name__)
            if isinstance(exc, (NoTranscriptFound, TranscriptsDisabled)):
                raise NoCaptions(reason) from exc
            raise TranscriptUnavailable(reason) from exc

        segments = normalize_segments((s.start, s.duration, s.text) for s in fetched.snippets)
        return Transcript(segments=segments, source="auto" if chosen.is_generated else "manual")


class FallbackTranscriptProvider:
    """Tenta os providers em ordem; se todos falharem, junta os motivos."""

    def __init__(self, providers: Sequence[TranscriptProvider]) -> None:
        self._providers = list(providers)

    def fetch(self, video_id: str) -> Transcript:
        reasons: list[str] = []
        for provider in self._providers:
            try:
                return provider.fetch(video_id)
            except TranscriptUnavailable as exc:
                reasons.append(str(exc))
        raise TranscriptUnavailable("; ".join(reasons))
