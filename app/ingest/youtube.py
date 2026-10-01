"""Listagem dos últimos vídeos longos de um canal pela YouTube Data API v3."""

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

_DURATION = re.compile(
    r"^P(?:(?P<days>\d+)D)?(?:T(?:(?P<hours>\d+)H)?(?:(?P<minutes>\d+)M)?(?:(?P<seconds>\d+)S)?)?$"
)


@dataclass(frozen=True)
class VideoMeta:
    id: str
    title: str
    published_at: datetime
    duration_s: int


class VideoLister(Protocol):
    def list_recent(self, max_videos: int) -> list[VideoMeta]: ...


class YouTubeApi(Protocol):
    def playlist_page(self, playlist_id: str, page_token: str | None) -> dict[str, Any]: ...

    def videos(self, video_ids: list[str]) -> list[dict[str, Any]]: ...


class YouTubeApiError(Exception):
    """Erro da YouTube Data API: chave inválida, cota estourada etc."""


class TransientYouTubeError(YouTubeApiError):
    """Erro passageiro da API (5xx, 429): vale tentar de novo mais tarde. É subclasse de
    YouTubeApiError para quem não distingue os dois (o POST /channels responde 503 em ambos)."""


def _is_transient(status: int) -> bool:
    # 5xx: problema do lado do Google; 429: limite de requisições por segundo.
    # Os 4xx restantes (403 de cota ou chave, 400, 404) não mudam com retry.
    return status >= 500 or status == 429


def parse_duration(value: str) -> int:
    """Converte a duração ISO 8601 do YouTube (ex.: PT15M33S) em segundos."""
    match = _DURATION.match(value)
    if match is None:
        raise ValueError(f"duração inválida: {value!r}")
    parts = {name: int(number) if number else 0 for name, number in match.groupdict().items()}
    return parts["days"] * 86400 + parts["hours"] * 3600 + parts["minutes"] * 60 + parts["seconds"]


def uploads_playlist_id(channel_id: str) -> str:
    """A playlist de uploads é o ID do canal com o prefixo UC trocado por UU."""
    if not channel_id.startswith("UC"):
        raise ValueError(f"ID de canal inesperado: {channel_id!r}")
    return "UU" + channel_id[2:]


class YouTubeLister:
    def __init__(
        self, api: YouTubeApi, channel_id: str, *, min_duration_s: int, max_pages: int
    ) -> None:
        self._api = api
        self._playlist_id = uploads_playlist_id(channel_id)
        self._min_duration_s = min_duration_s
        self._max_pages = max_pages

    def list_recent(self, max_videos: int) -> list[VideoMeta]:
        """Os `max_videos` vídeos longos mais recentes, do mais novo para o mais antigo."""
        found: list[VideoMeta] = []
        page_token: str | None = None
        for _ in range(self._max_pages):  # trava: não pagina o canal inteiro
            page = self._api.playlist_page(self._playlist_id, page_token)
            ids = [item["contentDetails"]["videoId"] for item in page.get("items", [])]
            details = {v["id"]: v for v in self._api.videos(ids)} if ids else {}
            for video_id in ids:  # mantém a ordem da playlist (mais novo primeiro)
                video = details.get(video_id)  # privados e apagados não voltam em videos.list
                if video is not None and self._is_long_video(video):
                    found.append(_to_meta(video))
            page_token = page.get("nextPageToken")
            if len(found) >= max_videos or page_token is None:
                break
        return found[:max_videos]

    def _is_long_video(self, video: dict[str, Any]) -> bool:
        # Lives em andamento ou agendadas ainda não têm legenda nem duração final.
        live = video["snippet"].get("liveBroadcastContent", "none")
        duration = parse_duration(video["contentDetails"]["duration"])
        return live == "none" and duration > self._min_duration_s


def _to_meta(video: dict[str, Any]) -> VideoMeta:
    return VideoMeta(
        id=video["id"],
        title=video["snippet"]["title"],
        published_at=datetime.fromisoformat(video["snippet"]["publishedAt"]),
        duration_s=parse_duration(video["contentDetails"]["duration"]),
    )


class GoogleYouTubeApi:
    """Adaptador fino sobre o google-api-python-client (a verificar na ingestão real)."""

    def __init__(self, api_key: str) -> None:
        self._client = build("youtube", "v3", developerKey=api_key, cache_discovery=False)

    def playlist_page(self, playlist_id: str, page_token: str | None) -> dict[str, Any]:
        params: dict[str, Any] = {
            "part": "contentDetails",
            "playlistId": playlist_id,
            "maxResults": 50,
        }
        if page_token:
            params["pageToken"] = page_token
        return self._execute(self._client.playlistItems().list(**params))

    def videos(self, video_ids: list[str]) -> list[dict[str, Any]]:
        request = self._client.videos().list(
            part="snippet,contentDetails", id=",".join(video_ids), maxResults=50
        )
        return self._execute(request).get("items", [])

    def channel(
        self, *, channel_id: str | None = None, handle: str | None = None
    ) -> dict[str, Any] | None:
        """O canal pelo ID ou pelo handle (`forHandle`). Devolve None se não existir."""
        params: dict[str, Any] = {"part": "snippet"}
        if channel_id is not None:
            params["id"] = channel_id
        else:
            params["forHandle"] = f"@{handle}"
        items = self._execute(self._client.channels().list(**params)).get("items", [])
        return items[0] if items else None

    @staticmethod
    def _execute(request: Any) -> dict[str, Any]:
        try:
            return request.execute()
        except HttpError as exc:
            error = TransientYouTubeError if _is_transient(exc.status_code) else YouTubeApiError
            raise error(f"a YouTube Data API respondeu {exc.status_code}: {exc.reason}") from exc
