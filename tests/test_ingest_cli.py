import pytest

import scripts.ingest as ingest_script
from app.config import Settings


def test_missing_youtube_key_exits_with_a_clear_message(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("YOUTUBE_API_KEY", raising=False)
    monkeypatch.setattr(ingest_script, "setup_cli", lambda: None)
    monkeypatch.setattr(ingest_script, "Settings", lambda: Settings(_env_file=None))
    with caplog.at_level("ERROR"):
        assert ingest_script.main([]) == 2
    assert "YOUTUBE_API_KEY" in caplog.text
