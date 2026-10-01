from pathlib import Path

import pytest

from app.ingest.transcript import Segment, TranscriptUnavailable, YouTubeBlocked
from app.ingest.whisper import WhisperProvider, classify_download_error


class FakeDownloader:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.dest: Path | None = None

    def download(self, video_id: str, dest_dir: Path) -> Path:
        self.dest = dest_dir
        if self.error is not None:
            raise self.error
        audio = dest_dir / f"{video_id}.m4a"
        audio.write_bytes(b"audio")
        return audio


class FakeTranscriber:
    def __init__(self, items: list[tuple[float, float, str]], error: Exception | None = None):
        self.items, self.error = items, error
        self.paths: list[Path] = []

    def transcribe(self, path: Path) -> list[tuple[float, float, str]]:
        self.paths.append(path)
        if self.error is not None:
            raise self.error
        return self.items


def test_fetch_turns_whisper_segments_into_a_whisper_transcript() -> None:
    items = [(0.0, 6.5, " Olá, pessoal."), (6.5, 14.0, "Hoje falamos de CDB.")]
    transcript = WhisperProvider(FakeDownloader(), FakeTranscriber(items)).fetch("vid")
    assert transcript.source == "whisper"
    assert transcript.segments == [
        Segment(0.0, 6.5, "Olá, pessoal."),
        Segment(6.5, 14.0, "Hoje falamos de CDB."),
    ]


def test_the_temporary_audio_is_deleted_after_success() -> None:
    downloader = FakeDownloader()
    WhisperProvider(downloader, FakeTranscriber([(0.0, 1.0, "x")])).fetch("vid")
    assert downloader.dest is not None and not downloader.dest.exists()


def test_the_temporary_audio_is_deleted_after_a_transcription_error() -> None:
    downloader = FakeDownloader()
    provider = WhisperProvider(downloader, FakeTranscriber([], error=RuntimeError("modelo")))
    with pytest.raises(RuntimeError):
        provider.fetch("vid")
    assert downloader.dest is not None and not downloader.dest.exists()


def test_a_download_failure_propagates_as_it_was_classified() -> None:
    provider = WhisperProvider(FakeDownloader(TranscriptUnavailable("x")), FakeTranscriber([]))
    with pytest.raises(TranscriptUnavailable):
        provider.fetch("vid")


def test_empty_transcription_is_unavailable() -> None:
    with pytest.raises(TranscriptUnavailable):
        WhisperProvider(FakeDownloader(), FakeTranscriber([])).fetch("vid")


@pytest.mark.parametrize(
    "message",
    [
        "ERROR: [youtube] abc: Sign in to confirm you’re not a bot",
        "HTTP Error 429: Too Many Requests",
    ],
)
def test_block_messages_are_classified_as_blocked(message: str) -> None:
    assert isinstance(classify_download_error(message), YouTubeBlocked)


def test_other_download_errors_are_unavailable() -> None:
    error = classify_download_error("ERROR: Video unavailable")
    assert isinstance(error, TranscriptUnavailable)
    assert "baixar o áudio" in str(error)
