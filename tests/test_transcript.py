from dataclasses import dataclass, field

import pytest
from youtube_transcript_api import (
    IpBlocked,
    NoTranscriptFound,
    RequestBlocked,
    TranscriptsDisabled,
    VideoUnavailable,
)

from app.ingest.transcript import (
    FallbackTranscriptProvider,
    NoCaptions,
    Segment,
    Transcript,
    TranscriptUnavailable,
    YouTubeBlocked,
    YouTubeCaptionsProvider,
    normalize_segments,
    pick_transcript,
)


@dataclass
class FakeSnippet:
    text: str
    start: float
    duration: float


@dataclass
class FakeFetched:
    snippets: list[FakeSnippet]


@dataclass
class FakeTrack:
    """Imita youtube_transcript_api.Transcript: idioma, tipo e fetch()."""

    language_code: str
    is_generated: bool
    snippets: list[FakeSnippet] = field(default_factory=list)

    def fetch(self) -> FakeFetched:
        return FakeFetched(self.snippets)


class FakeApi:
    def __init__(self, tracks: list[FakeTrack] | None = None, error: Exception | None = None):
        self.tracks = tracks or []
        self.error = error

    def list(self, video_id: str) -> list[FakeTrack]:
        if self.error is not None:
            raise self.error
        return self.tracks


# --- normalização ---


def test_end_is_cut_at_next_start_when_captions_overlap() -> None:
    segments = normalize_segments([(0.0, 4.0, "olá pessoal"), (2.5, 4.0, "tudo bem")])
    assert segments == [Segment(0.0, 2.5, "olá pessoal"), Segment(2.5, 6.5, "tudo bem")]


def test_real_gap_between_segments_is_preserved() -> None:
    segments = normalize_segments([(0.0, 2.0, "primeira"), (3.5, 2.0, "segunda")])
    assert segments[0].end == 2.0
    assert segments[1].start - segments[0].end == 1.5


def test_annotations_and_extra_spaces_are_removed() -> None:
    segments = normalize_segments([(0.0, 2.0, "[Música]"), (2.0, 2.0, "  renda\nfixa [Aplausos] ")])
    assert segments == [Segment(2.0, 4.0, "renda fixa")]


def test_empty_input_gives_no_segments() -> None:
    assert normalize_segments([]) == []


# --- escolha da legenda ---


def test_manual_caption_wins_over_auto() -> None:
    auto = FakeTrack("pt", is_generated=True)
    manual = FakeTrack("pt-BR", is_generated=False)
    assert pick_transcript([auto, manual]) is manual


def test_auto_caption_is_used_when_there_is_no_manual() -> None:
    auto = FakeTrack("pt", is_generated=True)
    assert pick_transcript([FakeTrack("en", is_generated=False), auto]) is auto


def test_language_order_is_respected() -> None:
    pt = FakeTrack("pt", is_generated=False)
    pt_br = FakeTrack("pt-BR", is_generated=False)
    assert pick_transcript([pt, pt_br]) is pt_br


def test_no_portuguese_caption_returns_none() -> None:
    tracks = [FakeTrack("en", is_generated=False), FakeTrack("es", is_generated=True)]
    assert pick_transcript(tracks) is None


# --- provider de legendas ---


def test_provider_returns_normalized_auto_transcript() -> None:
    track = FakeTrack("pt", True, [FakeSnippet("a", 0.0, 4.0), FakeSnippet("b", 2.0, 3.0)])
    transcript = YouTubeCaptionsProvider(api=FakeApi([track])).fetch("vid")
    assert transcript == Transcript([Segment(0.0, 2.0, "a"), Segment(2.0, 5.0, "b")], "auto")


def test_provider_marks_manual_caption_source() -> None:
    track = FakeTrack("pt-BR", False, [FakeSnippet("a", 0.0, 1.0)])
    assert YouTubeCaptionsProvider(api=FakeApi([track])).fetch("vid").source == "manual"


def test_provider_without_portuguese_caption_is_unavailable() -> None:
    provider = YouTubeCaptionsProvider(api=FakeApi([FakeTrack("en", is_generated=False)]))
    with pytest.raises(TranscriptUnavailable, match="sem legenda em português"):
        provider.fetch("vid")


def test_disabled_captions_become_unavailable() -> None:
    provider = YouTubeCaptionsProvider(api=FakeApi(error=TranscriptsDisabled("vid")))
    with pytest.raises(TranscriptUnavailable, match="legendas desativadas"):
        provider.fetch("vid")


@pytest.mark.parametrize("error", [RequestBlocked("vid"), IpBlocked("vid")])
def test_blocking_errors_stop_everything(error: Exception) -> None:
    with pytest.raises(YouTubeBlocked):
        YouTubeCaptionsProvider(api=FakeApi(error=error)).fetch("vid")


# --- fallback ---


class _Unavailable:
    def __init__(self, reason: str) -> None:
        self.reason = reason

    def fetch(self, video_id: str) -> Transcript:
        raise TranscriptUnavailable(self.reason)


class _Returns:
    def __init__(self, transcript: Transcript) -> None:
        self.transcript = transcript

    def fetch(self, video_id: str) -> Transcript:
        return self.transcript


class _Blocked:
    def fetch(self, video_id: str) -> Transcript:
        raise YouTubeBlocked("RequestBlocked")


def test_fallback_uses_the_next_provider() -> None:
    expected = Transcript([Segment(0.0, 1.0, "x")], "whisper")
    provider = FallbackTranscriptProvider([_Unavailable("sem legenda"), _Returns(expected)])
    assert provider.fetch("vid") == expected


def test_fallback_joins_reasons_when_all_fail() -> None:
    provider = FallbackTranscriptProvider(
        [_Unavailable("sem legenda em português"), _Unavailable("não foi possível baixar o áudio")]
    )
    with pytest.raises(TranscriptUnavailable) as info:
        provider.fetch("vid")
    assert str(info.value) == "sem legenda em português; não foi possível baixar o áudio"


def test_fallback_does_not_hide_blocking() -> None:
    with pytest.raises(YouTubeBlocked):
        FallbackTranscriptProvider([_Blocked(), _Unavailable("x")]).fetch("vid")


# --- NoCaptions: só "sem legenda" deixa o Whisper entrar ---


def test_no_portuguese_track_is_no_captions() -> None:
    provider = YouTubeCaptionsProvider(api=FakeApi([FakeTrack("en", is_generated=False)]))
    with pytest.raises(NoCaptions):
        provider.fetch("vid")


@pytest.mark.parametrize(
    "error",
    [TranscriptsDisabled("vid"), NoTranscriptFound("vid", ["pt"], [])],  # type: ignore[arg-type]
)
def test_disabled_or_missing_captions_is_no_captions(error: Exception) -> None:
    provider = YouTubeCaptionsProvider(api=FakeApi(error=error))
    with pytest.raises(NoCaptions):
        provider.fetch("vid")


def test_unavailable_video_is_not_no_captions() -> None:
    provider = YouTubeCaptionsProvider(api=FakeApi(error=VideoUnavailable("vid")))
    with pytest.raises(TranscriptUnavailable) as info:
        provider.fetch("vid")
    assert not isinstance(info.value, NoCaptions)
