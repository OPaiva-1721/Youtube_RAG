from datetime import UTC, datetime
from typing import Any

import httplib2
import pytest
from googleapiclient.errors import HttpError

from app.ingest.youtube import (
    GoogleYouTubeApi,
    TransientYouTubeError,
    VideoMeta,
    YouTubeApiError,
    YouTubeLister,
    parse_duration,
    uploads_playlist_id,
)


@pytest.mark.parametrize(
    ("value", "seconds"),
    [
        ("PT15M33S", 933),
        ("PT1H2M3S", 3723),
        ("PT45S", 45),
        ("P1DT2H", 93600),
        ("P0D", 0),
        ("PT0S", 0),
    ],
)
def test_parse_duration(value: str, seconds: int) -> None:
    assert parse_duration(value) == seconds


def test_parse_duration_rejects_garbage() -> None:
    with pytest.raises(ValueError):
        parse_duration("15 minutos")


def test_uploads_playlist_swaps_the_prefix() -> None:
    assert uploads_playlist_id("UCM3vJxmuJJkk1r0yzFI9eZg") == "UUM3vJxmuJJkk1r0yzFI9eZg"


def test_uploads_playlist_rejects_a_handle() -> None:
    with pytest.raises(ValueError):
        uploads_playlist_id("@investidorsardinha")


def video(
    video_id: str,
    duration: str = "PT20M",
    live: str = "none",
    published: str = "2026-09-01T12:00:00Z",
    title: str | None = None,
) -> dict[str, Any]:
    return {
        "id": video_id,
        "snippet": {
            "title": title or f"Vídeo {video_id}",
            "publishedAt": published,
            "liveBroadcastContent": live,
        },
        "contentDetails": {"duration": duration},
    }


class FakeYouTubeApi:
    """Cada página é uma lista de vídeos. Os IDs em `hidden` somem do videos.list,
    como acontece com vídeos privados ou apagados."""

    def __init__(self, pages: list[list[dict[str, Any]]], hidden: set[str] | None = None):
        self.pages = pages
        self.hidden = hidden or set()
        self.page_calls = 0

    def playlist_page(self, playlist_id: str, page_token: str | None) -> dict[str, Any]:
        assert playlist_id == "UUabc"
        index = int(page_token or 0)
        self.page_calls += 1
        page: dict[str, Any] = {
            "items": [{"contentDetails": {"videoId": v["id"]}} for v in self.pages[index]]
        }
        if index + 1 < len(self.pages):
            page["nextPageToken"] = str(index + 1)
        return page

    def videos(self, video_ids: list[str]) -> list[dict[str, Any]]:
        by_id = {v["id"]: v for page in self.pages for v in page}
        return [by_id[i] for i in video_ids if i not in self.hidden]


def lister(api: FakeYouTubeApi, max_pages: int = 10) -> YouTubeLister:
    return YouTubeLister(api, "UCabc", min_duration_s=180, max_pages=max_pages)


def test_shorts_and_short_videos_are_skipped() -> None:
    page = [video("a"), video("short", "PT59S"), video("edge", "PT3M"), video("b", "PT3M1S")]
    assert [v.id for v in lister(FakeYouTubeApi([page])).list_recent(10)] == ["a", "b"]


def test_live_and_upcoming_are_skipped() -> None:
    page = [video("live", live="live"), video("soon", "P0D", live="upcoming"), video("a")]
    assert [v.id for v in lister(FakeYouTubeApi([page])).list_recent(10)] == ["a"]


def test_counts_only_long_videos_and_keeps_playlist_order() -> None:
    api = FakeYouTubeApi([[video("a"), video("s1", "PT30S"), video("b")], [video("c"), video("d")]])
    assert [v.id for v in lister(api).list_recent(3)] == ["a", "b", "c"]


def test_stops_at_max_pages() -> None:
    api = FakeYouTubeApi([[video(f"p{i}")] for i in range(20)])
    assert len(lister(api, max_pages=3).list_recent(100)) == 3
    assert api.page_calls == 3


def test_returns_what_exists_when_the_channel_has_fewer_videos() -> None:
    api = FakeYouTubeApi([[video("a"), video("b")]])
    assert [v.id for v in lister(api).list_recent(100)] == ["a", "b"]


def test_private_or_deleted_videos_are_ignored() -> None:
    api = FakeYouTubeApi([[video("a"), video("gone"), video("b")]], hidden={"gone"})
    assert [v.id for v in lister(api).list_recent(10)] == ["a", "b"]


def test_metadata_is_converted() -> None:
    raw = video("a", "PT1H2M3S", published="2024-03-12T15:00:07Z", title="Como investir")
    assert lister(FakeYouTubeApi([[raw]])).list_recent(1) == [
        VideoMeta(
            id="a",
            title="Como investir",
            published_at=datetime(2024, 3, 12, 15, 0, 7, tzinfo=UTC),
            duration_s=3723,
        )
    ]


class FailingRequest:
    def __init__(self, status: int, reason: str) -> None:
        response = httplib2.Response({"status": status})
        response.reason = reason
        self.error = HttpError(response, b"{}")

    def execute(self) -> dict[str, Any]:
        raise self.error


@pytest.mark.parametrize("status", [500, 503, 429])
def test_server_errors_and_throttling_are_transient(status: int) -> None:
    # 5xx e 429 passam sozinhos: a tarefa tenta de novo com backoff.
    with pytest.raises(TransientYouTubeError, match=str(status)):
        GoogleYouTubeApi._execute(FailingRequest(status, "Service Unavailable"))


@pytest.mark.parametrize("status", [400, 403, 404])
def test_quota_and_key_errors_are_permanent(status: int) -> None:
    with pytest.raises(YouTubeApiError, match=str(status)) as info:
        GoogleYouTubeApi._execute(FailingRequest(status, "quotaExceeded"))
    assert not isinstance(info.value, TransientYouTubeError)


def test_transient_errors_are_still_api_errors() -> None:
    # Quem só conhece YouTubeApiError (o POST /channels, que responde 503) continua pegando.
    assert issubclass(TransientYouTubeError, YouTubeApiError)
