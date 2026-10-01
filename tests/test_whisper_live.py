import pytest

from app.config import Settings
from app.ingest.whisper import build_whisper_provider

pytestmark = pytest.mark.whisper

# Vídeo curto e público; ajuste se sair do ar.
VIDEO_ID = "jNQXAC9IVRw"  # "Me at the zoo", 19 s, em inglês: só prova o encanamento


def test_real_transcription_returns_segments() -> None:
    provider = build_whisper_provider(Settings(whisper_model="tiny", whisper_language="en"))
    transcript = provider.fetch(VIDEO_ID)
    assert transcript.source == "whisper"
    assert transcript.segments
    assert "elephant" in " ".join(s.text.lower() for s in transcript.segments)
