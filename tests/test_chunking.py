import pytest

from app.ingest.chunking import Chunk, ChunkingParams, chunk_segments
from app.ingest.transcript import Segment

DEFAULT = ChunkingParams()
NO_OVERLAP = ChunkingParams(overlap_s=0)


def continuous(start: float, end: float, step: float = 3.0) -> list[Segment]:
    """Segmentos colados (sem pausa) de `step` segundos; o texto é `s` + o início."""
    segments = []
    t = start
    while t < end:
        segments.append(Segment(start=t, end=t + step, text=f"s{int(t)}"))
        t += step
    return segments


def test_empty_input_gives_no_chunks() -> None:
    assert chunk_segments([], DEFAULT) == []


def test_short_video_becomes_a_single_chunk() -> None:
    text = " ".join(f"s{t}" for t in range(0, 30, 3))
    assert chunk_segments(continuous(0, 30), DEFAULT) == [Chunk(0, 0.0, 30.0, text, "end")]


def test_chunk_times_come_from_first_and_last_segment() -> None:
    [chunk] = chunk_segments(continuous(5, 35), DEFAULT)
    assert (chunk.start_s, chunk.end_s) == (5.0, 35.0)


def test_cuts_at_first_pause_after_target() -> None:
    segments = continuous(0, 63) + continuous(64.5, 100.5)  # pausa de 1,5 s aos 63 s
    chunks = chunk_segments(segments, NO_OVERLAP)
    assert (chunks[0].end_s, chunks[0].cut_reason) == (63.0, "pause")
    assert chunks[1].start_s == 64.5


def test_pause_before_target_does_not_cut() -> None:
    segments = continuous(0, 30) + continuous(32, 50)  # pausa de 2 s aos 30 s
    assert len(chunk_segments(segments, NO_OVERLAP)) == 1


def test_cut_is_forced_at_max_without_pauses() -> None:
    chunks = chunk_segments(continuous(0, 120), NO_OVERLAP)
    assert [(c.start_s, c.end_s, c.cut_reason) for c in chunks] == [
        (0.0, 90.0, "max"),
        (90.0, 120.0, "end"),
    ]


def test_no_chunk_exceeds_max_on_regular_segments() -> None:
    chunks = chunk_segments(continuous(0, 600), DEFAULT)
    assert all(c.end_s - c.start_s <= DEFAULT.max_s for c in chunks)


def test_next_chunk_repeats_segments_from_last_12_seconds() -> None:
    chunks = chunk_segments(continuous(0, 120), DEFAULT)
    assert chunks[0].end_s == 90.0
    assert chunks[1].start_s == 78.0  # segmentos que começam em 78, 81, 84 e 87
    assert chunks[1].text.startswith("s78 s81 s84 s87 s90")


def test_zero_overlap_repeats_nothing() -> None:
    chunks = chunk_segments(continuous(0, 120), NO_OVERLAP)
    assert chunks[1].start_s == chunks[0].end_s


def test_segment_longer_than_max_becomes_its_own_chunk() -> None:
    segments = [
        Segment(0.0, 3.0, "a"),
        Segment(3.0, 6.0, "b"),
        Segment(6.0, 106.0, "longo"),
        Segment(106.0, 109.0, "c"),
    ]
    chunks = chunk_segments(segments, DEFAULT)
    assert [(c.start_s, c.end_s, c.text) for c in chunks] == [
        (0.0, 6.0, "a b"),
        (6.0, 106.0, "longo"),
        (106.0, 109.0, "c"),
    ]


def test_last_chunk_always_brings_new_content() -> None:
    chunks = chunk_segments(continuous(0, 93), DEFAULT)
    assert chunks[-1].end_s > chunks[-2].end_s


def test_every_segment_lands_in_some_chunk() -> None:
    segments = []
    t = 0.0
    for i in range(200):
        duration = 2.0 + (i % 4)  # de 2 a 5 s
        t += 1.5 if i % 17 == 0 else 0.0  # uma pausa de vez em quando
        segments.append(Segment(t, t + duration, f"w{i}"))
        t += duration
    chunks = chunk_segments(segments, DEFAULT)
    for segment in segments:
        assert any(
            c.start_s <= segment.start
            and segment.end <= c.end_s
            and f" {segment.text} " in f" {c.text} "
            for c in chunks
        ), segment


def test_indexes_are_sequential() -> None:
    chunks = chunk_segments(continuous(0, 600), DEFAULT)
    assert [c.index for c in chunks] == list(range(len(chunks)))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"overlap_s": 60.0},  # o overlap não pode alcançar o alvo
        {"target_s": 100.0},  # alvo acima do máximo
        {"overlap_s": -1.0},
        {"pause_s": -0.5},
    ],
)
def test_invalid_params_are_rejected(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        ChunkingParams(**kwargs)
