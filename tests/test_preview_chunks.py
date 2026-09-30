import pytest

import scripts.preview_chunks as preview
from app.config import Settings
from app.ingest.transcript import Segment, Transcript

SPEECH = Transcript([Segment(float(t), float(t + 3), f"p{t}") for t in range(0, 120, 3)], "auto")


class FakeProvider:
    def fetch(self, video_id: str) -> Transcript:
        return SPEECH


def test_preview_prints_chunks_and_cut_summary(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(preview, "setup_cli", lambda: None)
    monkeypatch.setattr(preview, "YouTubeCaptionsProvider", FakeProvider)
    monkeypatch.setattr(preview, "Settings", lambda: Settings(_env_file=None))

    assert preview.main(["abc"]) == 0

    out = capsys.readouterr().out
    assert "legenda automática: 40 segmentos, 0 pausas" in out
    assert "https://youtube.com/watch?v=abc&t=0s" in out
    assert "Cortes: 0 por pausa, 1 no máximo, 1 no fim" in out
