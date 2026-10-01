"""Fallback de transcrição: baixa o áudio com o yt-dlp e transcreve com o faster-whisper.

As duas partes pesadas (baixar e transcrever) ficam atrás de interfaces pequenas para os
testes não baixarem áudio nem modelo. Os imports de `yt_dlp` e `faster_whisper` são
preguiçosos: quem só usa as legendas não paga o custo de importá-los.
"""

import logging
import tempfile
import time
from pathlib import Path
from typing import Protocol

from app.config import Settings
from app.ingest.transcript import (
    Transcript,
    TranscriptUnavailable,
    YouTubeBlocked,
    normalize_segments,
)

log = logging.getLogger(__name__)

# Trechos das mensagens do yt-dlp quando o YouTube barra o download (confira com um bloqueio
# real, se acontecer: a lista é só o que o yt-dlp costuma dizer).
_BLOCK_MARKERS = ("not a bot", "429", "too many requests")


def classify_download_error(message: str) -> Exception:
    """Bloqueio vira `YouTubeBlocked` (a tarefa tenta de novo mais tarde); o resto é falha
    permanente do vídeo."""
    lowered = message.lower()
    if any(marker in lowered for marker in _BLOCK_MARKERS):
        return YouTubeBlocked("yt-dlp bloqueado pelo YouTube")
    return TranscriptUnavailable("não foi possível baixar o áudio")


class AudioDownloader(Protocol):
    def download(self, video_id: str, dest_dir: Path) -> Path: ...


class Transcriber(Protocol):
    def transcribe(self, path: Path) -> list[tuple[float, float, str]]:
        """Devolve (início, fim, texto) de cada trecho falado."""
        ...


class YtDlpDownloader:
    def download(self, video_id: str, dest_dir: Path) -> Path:
        from yt_dlp import YoutubeDL
        from yt_dlp.utils import DownloadError

        options = {
            "format": "bestaudio/best",  # só o áudio; o faster-whisper decodifica pelo PyAV
            "outtmpl": str(dest_dir / "%(id)s.%(ext)s"),
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
        }
        try:
            with YoutubeDL(options) as ydl:
                info = ydl.extract_info(
                    f"https://www.youtube.com/watch?v={video_id}", download=True
                )
                return Path(ydl.prepare_filename(info))
        except DownloadError as exc:
            raise classify_download_error(str(exc)) from exc


class FasterWhisperTranscriber:
    def __init__(self, model: str, compute_type: str, language: str) -> None:
        self._model_name, self._compute_type, self._language = model, compute_type, language
        self._model = None  # carregado na primeira transcrição e reaproveitado no processo

    def _load(self):  # o tipo vem de uma importação preguiçosa
        if self._model is None:
            from faster_whisper import WhisperModel

            log.info("Carregando o modelo Whisper %s (%s)...", self._model_name, self._compute_type)
            self._model = WhisperModel(
                self._model_name, device="cpu", compute_type=self._compute_type
            )
        return self._model

    def transcribe(self, path: Path) -> list[tuple[float, float, str]]:
        # vad_filter pula os silêncios (menos tempo e menos alucinação em trechos mudos).
        segments, _info = self._load().transcribe(
            str(path), language=self._language, vad_filter=True
        )
        return [(s.start, s.end, s.text) for s in segments]  # `segments` é um gerador


class WhisperProvider:
    def __init__(self, downloader: AudioDownloader, transcriber: Transcriber) -> None:
        self._downloader, self._transcriber = downloader, transcriber

    def fetch(self, video_id: str) -> Transcript:
        started = time.monotonic()
        # O diretório temporário some ao sair do `with`, inclusive quando há erro.
        with tempfile.TemporaryDirectory(prefix="whisper-") as tmp:
            audio = self._downloader.download(video_id, Path(tmp))
            raw = self._transcriber.transcribe(audio)
        segments = normalize_segments((start, end - start, text) for start, end, text in raw)
        if not segments:
            raise TranscriptUnavailable("o Whisper não encontrou fala no áudio")
        spoken = segments[-1].end
        elapsed = time.monotonic() - started
        log.info(
            "%s: Whisper transcreveu %.0f s de áudio em %.0f s (%.2fx o tempo real)",
            video_id,
            spoken,
            elapsed,
            elapsed / spoken if spoken else 0,
        )
        return Transcript(segments=segments, source="whisper")


def build_whisper_provider(settings: Settings) -> WhisperProvider:
    return WhisperProvider(
        YtDlpDownloader(),
        FasterWhisperTranscriber(
            settings.whisper_model, settings.whisper_compute_type, settings.whisper_language
        ),
    )
