from datetime import UTC, date, datetime

import pytest
from langchain_core.documents import Document

from app.rag.citations import (
    Source,
    cited_numbers,
    format_timestamp,
    has_valid_citation,
    render_answer,
    youtube_url,
)


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(0, "00:00"), (5.9, "00:05"), (754.9, "12:34"), (3599, "59:59"), (3725, "1:02:05")],
)
def test_format_timestamp(seconds: float, expected: str) -> None:
    assert format_timestamp(seconds) == expected


@pytest.mark.parametrize(("start", "t"), [(754.9, 752), (1.5, 0), (0, 0), (2.0, 0), (3.0, 1)])
def test_youtube_url_starts_two_seconds_earlier(start: float, t: int) -> None:
    assert youtube_url("abc", start) == f"https://youtube.com/watch?v=abc&t={t}s"


def doc(video_id: str, title: str, start_s: float) -> Document:
    return Document(
        page_content="...",
        metadata={
            "video_id": video_id,
            "title": title,
            "published_at": datetime(2024, 3, 12, 15, 0, tzinfo=UTC),
            "start_s": start_s,
            "end_s": start_s + 60,
        },
    )


DOCS = [doc("a", "Vídeo A", 754.9), doc("b", "Vídeo B", 10.0), doc("c", "Vídeo C", 3725.0)]
LINK_A = "[Vídeo A, 12:34](https://youtube.com/watch?v=a&t=752s)"
LINK_B = "[Vídeo B, 00:10](https://youtube.com/watch?v=b&t=8s)"
LINK_C = "[Vídeo C, 1:02:05](https://youtube.com/watch?v=c&t=3723s)"


def test_cited_numbers_come_in_order() -> None:
    assert cited_numbers("x [1] y [2, 3] z [1][4].") == [1, 2, 3, 1, 4]


def test_years_in_brackets_are_not_citations() -> None:
    assert cited_numbers("Em [2023] a Selic subiu [1].") == [1]


def test_has_valid_citation() -> None:
    assert has_valid_citation("texto [2]", 3)
    assert not has_valid_citation("texto [9]", 3)
    assert not has_valid_citation("texto sem citação", 3)


def test_single_citation_becomes_a_link() -> None:
    text, sources = render_answer("O CDB rende pós-fixado [1].", DOCS)
    assert text == f"O CDB rende pós-fixado {LINK_A}."
    assert [s.video_id for s in sources] == ["a"]


def test_grouped_and_adjacent_citations() -> None:
    text, _ = render_answer("Ambos [1, 2] e [2][3].", DOCS)
    assert text == f"Ambos {LINK_A} {LINK_B} e {LINK_B} {LINK_C}."


def test_invalid_citation_is_removed() -> None:
    text, sources = render_answer("Algo [9]. Outra coisa [2].", DOCS)
    assert text == f"Algo. Outra coisa {LINK_B}."
    assert [s.video_id for s in sources] == ["b"]


def test_sources_follow_the_first_citation_without_repeats() -> None:
    _, sources = render_answer("x [3] y [1] z [3]", DOCS)
    assert [s.video_id for s in sources] == ["c", "a"]


def test_source_fields() -> None:
    _, [source] = render_answer("x [1]", DOCS)
    assert source == Source(
        video_id="a",
        title="Vídeo A",
        published_at=date(2024, 3, 12),
        start_s=754.9,
        timestamp="12:34",
        url="https://youtube.com/watch?v=a&t=752s",
    )


def test_brackets_in_the_title_are_escaped() -> None:
    text, _ = render_answer("x [1]", [doc("a", "[AO VIVO] Selic", 0.0)])
    assert text == "x [\\[AO VIVO\\] Selic, 00:00](https://youtube.com/watch?v=a&t=0s)"
