from typing import Any

import pytest

from app.ingest.channels import (
    ChannelInfo,
    ChannelNotFound,
    ChannelRef,
    InvalidChannelUrl,
    parse_channel_ref,
    resolve_channel,
)
from app.ingest.youtube import GoogleYouTubeApi

ID = "UCM3vJxmuJJkk1r0yzFI9eZg"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (ID, ChannelRef("id", ID)),
        (f"https://www.youtube.com/channel/{ID}", ChannelRef("id", ID)),
        (f"youtube.com/channel/{ID}/videos", ChannelRef("id", ID)),
        ("https://www.youtube.com/@investidorsardinha", ChannelRef("handle", "investidorsardinha")),
        ("@investidorsardinha", ChannelRef("handle", "investidorsardinha")),
        (
            " youtube.com/@investidorsardinha/videos?x=1 ",
            ChannelRef("handle", "investidorsardinha"),
        ),
        ("https://m.youtube.com/@Caf%C3%A9", ChannelRef("handle", "Café")),
    ],
)
def test_parse_channel_ref(text: str, expected: ChannelRef) -> None:
    assert parse_channel_ref(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "texto qualquer",
        "@",
        "UCcurto",
        "https://www.youtube.com/",
        "https://example.com/@sardinha",
        f"https://example.com/channel/{ID}",
        "https://www.youtube.com/watch?v=abc",
        "https://www.youtube.com/channel/curto",
    ],
)
def test_parse_channel_ref_rejects_what_is_not_a_channel(text: str) -> None:
    with pytest.raises(InvalidChannelUrl):
        parse_channel_ref(text)


@pytest.mark.parametrize(
    "text", ["https://www.youtube.com/c/investidor", "https://www.youtube.com/user/investidor"]
)
def test_legacy_urls_get_a_specific_message(text: str) -> None:
    with pytest.raises(InvalidChannelUrl, match="@handle"):
        parse_channel_ref(text)


class FakeApi:
    def __init__(self, item: dict[str, Any] | None) -> None:
        self.item = item
        self.calls: list[tuple[str | None, str | None]] = []

    def channel(
        self, *, channel_id: str | None = None, handle: str | None = None
    ) -> dict[str, Any] | None:
        self.calls.append((channel_id, handle))
        return self.item


def test_resolve_by_id() -> None:
    api = FakeApi({"id": ID, "snippet": {"title": "Canal"}})
    assert resolve_channel(api, ChannelRef("id", ID)) == ChannelInfo(ID, "Canal")
    assert api.calls == [(ID, None)]


def test_resolve_by_handle_returns_the_real_id() -> None:
    api = FakeApi({"id": ID, "snippet": {"title": "Canal"}})
    assert resolve_channel(api, ChannelRef("handle", "sardinha")) == ChannelInfo(ID, "Canal")
    assert api.calls == [(None, "sardinha")]


def test_resolve_unknown_channel_raises() -> None:
    with pytest.raises(ChannelNotFound):
        resolve_channel(FakeApi(None), ChannelRef("id", ID))


class FakeRequest:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def execute(self) -> dict[str, Any]:
        return self.payload


class FakeChannels:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload
        self.params: dict[str, Any] = {}

    def list(self, **params: Any) -> FakeRequest:
        self.params = params
        return FakeRequest(self.payload)


class FakeClient:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.channels_resource = FakeChannels(payload)

    def channels(self) -> FakeChannels:
        return self.channels_resource


def adapter(payload: dict[str, Any]) -> tuple[GoogleYouTubeApi, FakeClient]:
    api = object.__new__(GoogleYouTubeApi)  # sem chamar o __init__: não criamos o cliente real
    client = FakeClient(payload)
    api._client = client
    return api, client


def test_adapter_looks_up_by_id() -> None:
    api, client = adapter({"items": [{"id": ID, "snippet": {"title": "Canal"}}]})
    assert api.channel(channel_id=ID) == {"id": ID, "snippet": {"title": "Canal"}}
    assert client.channels_resource.params == {"part": "snippet", "id": ID}


def test_adapter_looks_up_by_handle_with_the_at_sign() -> None:
    api, client = adapter({"items": [{"id": ID, "snippet": {"title": "Canal"}}]})
    api.channel(handle="sardinha")
    assert client.channels_resource.params == {"part": "snippet", "forHandle": "@sardinha"}


def test_adapter_returns_none_when_there_is_no_channel() -> None:
    api, _ = adapter({})  # a API omite "items" quando nada é encontrado
    assert api.channel(channel_id=ID) is None
