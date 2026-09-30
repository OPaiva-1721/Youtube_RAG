import pytest

from app.rag.citations import format_timestamp, youtube_url


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(0, "00:00"), (5.9, "00:05"), (754.9, "12:34"), (3599, "59:59"), (3725, "1:02:05")],
)
def test_format_timestamp(seconds: float, expected: str) -> None:
    assert format_timestamp(seconds) == expected


@pytest.mark.parametrize(("start", "t"), [(754.9, 752), (1.5, 0), (0, 0), (2.0, 0), (3.0, 1)])
def test_youtube_url_starts_two_seconds_earlier(start: float, t: int) -> None:
    assert youtube_url("abc", start) == f"https://youtube.com/watch?v=abc&t={t}s"
