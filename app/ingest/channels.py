"""Canais do YouTube: interpretar a URL, resolver pela API e gravar no banco."""

import re
from dataclasses import dataclass
from typing import Any, Literal, Protocol
from urllib.parse import unquote, urlparse

import psycopg

# O ID de um canal é "UC" + 22 caracteres (24 no total).
_CHANNEL_ID = re.compile(r"^UC[0-9A-Za-z_-]{22}$")
_HANDLE = re.compile(r"^[^\s/@?#]+$")
_YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com"}


class InvalidChannelUrl(ValueError):
    """O texto não é uma referência de canal que a gente saiba resolver."""


class ChannelNotFound(Exception):
    """A API do YouTube não conhece o canal."""


@dataclass(frozen=True)
class ChannelRef:
    kind: Literal["id", "handle"]
    value: str  # o ID "UC..." ou o handle, sem o "@"


@dataclass(frozen=True)
class ChannelInfo:
    id: str
    title: str


def _handle(name: str) -> ChannelRef:
    if not _HANDLE.match(name):
        raise InvalidChannelUrl("handle de canal inválido")
    return ChannelRef("handle", name)


def parse_channel_ref(text: str) -> ChannelRef:
    """Aceita o ID `UC...`, `@handle` e URLs `youtube.com/@handle` e `youtube.com/channel/UC...`.

    As URLs antigas (`/c/nome` e `/user/nome`) não dão o ID nem o handle: só a API de busca
    (cara em cota) as resolveria, então pedimos a URL nova.
    """
    text = text.strip()
    if _CHANNEL_ID.match(text):
        return ChannelRef("id", text)
    if text.startswith("@"):
        return _handle(text[1:])
    parsed = urlparse(text if "://" in text else f"https://{text}")
    if (parsed.hostname or "").lower() not in _YOUTUBE_HOSTS:
        raise InvalidChannelUrl("não parece uma URL de canal do YouTube")
    parts = [unquote(part) for part in parsed.path.split("/") if part]
    if not parts:
        raise InvalidChannelUrl("a URL não aponta para um canal")
    first = parts[0]
    if first.startswith("@"):
        return _handle(first[1:])
    if first == "channel" and len(parts) > 1 and _CHANNEL_ID.match(parts[1]):
        return ChannelRef("id", parts[1])
    if first in ("c", "user"):
        raise InvalidChannelUrl(
            "URLs /c/ e /user/ não são suportadas; use a URL com @handle ou /channel/UC..."
        )
    raise InvalidChannelUrl("a URL não aponta para um canal")


class ChannelApi(Protocol):
    def channel(
        self, *, channel_id: str | None = None, handle: str | None = None
    ) -> dict[str, Any] | None: ...


def resolve_channel(api: ChannelApi, ref: ChannelRef) -> ChannelInfo:
    """Busca o canal na API (1 unidade de cota). O `@handle` vira o ID real."""
    if ref.kind == "id":
        item = api.channel(channel_id=ref.value)
    else:
        item = api.channel(handle=ref.value)
    if item is None:
        raise ChannelNotFound(f"canal não encontrado: {ref.value}")
    return ChannelInfo(id=item["id"], title=item["snippet"]["title"])


def upsert_channel(conn: psycopg.Connection, channel: ChannelInfo) -> None:
    conn.execute(
        "INSERT INTO channels (id, title) VALUES (%s, %s)"
        " ON CONFLICT (id) DO UPDATE SET title = EXCLUDED.title",
        (channel.id, channel.title),
    )
