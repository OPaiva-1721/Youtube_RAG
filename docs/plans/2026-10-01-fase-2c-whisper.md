# Fase 2C — Whisper de verdade — Plano de implementação

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** vídeos sem legenda em português passam a ser transcritos pelo `faster-whisper` (local, CPU), numa fila `whisper` própria, e seguem para `chunk` e `embed` como os demais.

**Architecture:** `WhisperProvider` (novo módulo `app/ingest/whisper.py`) junta um `AudioDownloader` (yt-dlp) e um `Transcriber` (faster-whisper), ambos injetáveis. `transcribe_stage` passa a devolver o próximo passo (`"chunk"`, `"whisper"` ou `None`); com `NoCaptions` e o Whisper ligado ele enfileira `whisper_video`, cuja etapa (`whisper_stage`) aplica o limite de duração, grava `video_work` com fonte `whisper` e segue a cadeia. Spec: [docs/specs/2026-10-01-fase-2c-whisper-design.md](../specs/2026-10-01-fase-2c-whisper-design.md).

**Tech Stack:** `faster-whisper` e `yt-dlp` (novos), Celery, pytest.

**Regras do projeto (valem para todo commit):** mensagens em português; **nunca** `Co-Authored-By` nem "Generated with Claude Code"; nunca commitar `claude-integration.md`; sem push; comentários curtos explicando decisões não óbvias; `uv run ruff format .` e `uv run ruff check .` limpos (linhas ≤ 100 colunas: E501). Dependências novas só as duas da spec, justificadas no corpo do commit. A suíte padrão **nunca** baixa áudio nem modelo.

---

## Estrutura de arquivos

| Arquivo | Responsabilidade |
|---|---|
| `app/ingest/transcript.py` | `NoCaptions`; sai o stub `WhisperProvider`. |
| `app/ingest/whisper.py` (novo) | `AudioDownloader`/`Transcriber` (protocolos), `YtDlpDownloader`, `FasterWhisperTranscriber`, `WhisperProvider`, `build_whisper_provider`. Os imports pesados são preguiçosos. |
| `app/ingest/stages.py` | `transcribe_stage` devolve o próximo passo; nova `whisper_stage`. |
| `app/config.py`, `.env.example`, `pyproject.toml` | settings `WHISPER_*`, dependências, marcador `whisper`. |
| `app/worker/celery_app.py` | fila `whisper`, rota, `VISIBILITY_TIMEOUT_S = 14400`. |
| `app/worker/tasks.py` | `get_whisper`, tarefa `whisper_video`, `transcribe_video` roteando. |
| `scripts/run_workers.py` | só a docstring/espera (as filas vêm de `QUEUES`). |
| `scripts/ingest.py` | cadeia `[legendas, whisper]` se `WHISPER_ENABLED`. |
| `tests/…`, `README.md`, `CLAUDE.md`, `docs/validacoes.md` | testes, docs, verificação real. |

---

### Task 1: Dependências, settings e marcador

**Files:** `pyproject.toml`, `uv.lock`, `app/config.py`, `.env.example`, `tests/test_config.py` (o arquivo que já tem `test_sse_defaults`)

- [ ] **Step 1: Teste (falha)**

```python
def test_whisper_defaults() -> None:
    settings = Settings(_env_file=None)
    assert settings.whisper_enabled is True
    assert settings.whisper_model == "small"
    assert settings.whisper_compute_type == "int8"
    assert settings.whisper_language == "pt"
    assert settings.whisper_max_duration_s == 5400.0
```

Run: `uv run pytest tests -k test_whisper_defaults -v` → FAIL (`AttributeError`).

- [ ] **Step 2: Dependências**

`uv add faster-whisper yt-dlp`. Confirme: `uv run python -c "import faster_whisper, yt_dlp; print('ok')"`. Se o `uv add` mexer em versões de pacotes já existentes no `uv.lock` (ex.: `torch`, `numpy`, `onnxruntime`), **pare e relate** (o projeto fixa `torch<2.14`).

Em `pyproject.toml`, na lista `markers`, acrescente `"whisper: baixa o modelo do Whisper e transcreve áudio de verdade (lento; precisa de rede)"` e troque o `addopts` para `"-m 'not db and not slow and not cli and not whisper'"`.

- [ ] **Step 3: Settings**

Em `app/config.py`, depois das settings do SSE:

```python
    # Fallback de transcrição (Fase 2C): faster-whisper local, em CPU. Ver
    # docs/specs/2026-10-01-fase-2c-whisper-design.md.
    whisper_enabled: bool = True
    whisper_model: str = "small"
    whisper_compute_type: str = "int8"
    whisper_language: str = "pt"
    whisper_max_duration_s: float = 5400.0  # 90 min; acima disso o vídeo falha, sem baixar áudio
```

Em `.env.example`, junto da fila:

```
# WHISPER_ENABLED=true
# WHISPER_MODEL=small
# WHISPER_COMPUTE_TYPE=int8
# WHISPER_MAX_DURATION_S=5400
```

- [ ] **Step 4: Verificar**

`uv run pytest -q` verde; `uv run ruff format . && uv run ruff check .`.

- [ ] **Step 5: Commit** (o corpo justifica as duas dependências: `faster-whisper` é o motor local de transcrição e não exige `torch`; `yt-dlp` é a ferramenta padrão para baixar o áudio, sem alternativa estável em Python puro)

```bash
git add pyproject.toml uv.lock app/config.py .env.example tests
git commit -m "Adiciona faster-whisper e yt-dlp, as settings do Whisper e o marcador whisper"
```

---

### Task 2: `NoCaptions` e fim do stub

**Files:** `app/ingest/transcript.py`, `tests/test_transcript.py`

- [ ] **Step 1: Testes (falham)**

Em `tests/test_transcript.py`, **troque** os dois testes que usam `WhisperProvider()` (hoje `test_fallback_joins_reasons_when_all_fail` e `test_fallback_does_not_hide_blocking`) por versões com um fake local, e acrescente os de `NoCaptions`. Fake e testes:

```python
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
```

Para o `NoCaptions`, veja como o arquivo já testa o `YouTubeCaptionsProvider` com uma API falsa (procure `YouTubeCaptionsProvider(` e o fake de `list`) e reuse o mesmo padrão:

```python
def test_no_portuguese_track_is_no_captions() -> None:
    # API falsa que lista só uma faixa em inglês
    ...
    with pytest.raises(NoCaptions):
        provider.fetch("vid")


@pytest.mark.parametrize("error", [TranscriptsDisabled("v"), NoTranscriptFound("v", ["pt"], [])])
def test_disabled_or_missing_captions_is_no_captions(error: Exception) -> None:
    # API falsa cujo `list` levanta `error`
    ...
    with pytest.raises(NoCaptions):
        provider.fetch("vid")


def test_unavailable_video_is_not_no_captions() -> None:
    # API falsa cujo `list` levanta VideoUnavailable("v")
    ...
    with pytest.raises(TranscriptUnavailable) as info:
        provider.fetch("vid")
    assert not isinstance(info.value, NoCaptions)
```

(Complete as reticências com o mesmo tipo de fake que o arquivo já usa; construtores das exceções do `youtube_transcript_api` mudam entre versões, então confira a assinatura com `uv run python -c "import inspect, youtube_transcript_api as y; print(inspect.signature(y.NoTranscriptFound.__init__))"`.) Importe `NoCaptions` e remova o import de `WhisperProvider`.

Run: `uv run pytest tests/test_transcript.py -v` → FAIL.

- [ ] **Step 2: Implementar em `app/ingest/transcript.py`**

Depois de `TranscriptUnavailable`:

```python
class NoCaptions(TranscriptUnavailable):
    """O vídeo existe, mas não tem legenda utilizável (sem faixa em português ou legendas
    desativadas). É o único caso em que o Whisper pode ajudar: vídeo indisponível ou com
    restrição de idade falharia igual no download do áudio."""
```

No `YouTubeCaptionsProvider.fetch`: `raise TranscriptUnavailable("sem legenda em português")` vira `raise NoCaptions("sem legenda em português")`, e o segundo `except` fica:

```python
        except CouldNotRetrieveTranscript as exc:
            reason = _REASONS.get(type(exc), type(exc).__name__)
            if isinstance(exc, (NoTranscriptFound, TranscriptsDisabled)):
                raise NoCaptions(reason) from exc
            raise TranscriptUnavailable(reason) from exc
```

**Apague** a classe `WhisperProvider` (stub) deste arquivo. `grep -rn "WhisperProvider" app scripts` deve listar só `app/worker/tasks.py` e `scripts/ingest.py`; eles são ajustados nas Tasks 5 e 6, então **por ora** troque nesses dois arquivos a cadeia por `FallbackTranscriptProvider([YouTubeCaptionsProvider()])` e remova o import, só para o código seguir importável.

- [ ] **Step 3: Verificar** — `uv run pytest -q` e `uv run pytest -m db -q` verdes; ruff.

- [ ] **Step 4: Commit**

```bash
git add app tests scripts
git commit -m "Distingue vídeo sem legenda (NoCaptions) dos outros motivos e remove o stub do Whisper"
```

---

### Task 3: `WhisperProvider`, baixador e transcritor

**Files:** `app/ingest/whisper.py` (novo), `tests/test_whisper.py` (novo), `tests/test_whisper_live.py` (novo, marcador `whisper`)

- [ ] **Step 1: Testes (falham)**

```python
from pathlib import Path

import pytest

from app.ingest.transcript import Segment, TranscriptUnavailable, YouTubeBlocked
from app.ingest.whisper import WhisperProvider, classify_download_error


class FakeDownloader:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.dest: Path | None = None

    def download(self, video_id: str, dest_dir: Path) -> Path:
        self.dest = dest_dir
        if self.error is not None:
            raise self.error
        audio = dest_dir / f"{video_id}.m4a"
        audio.write_bytes(b"audio")
        return audio


class FakeTranscriber:
    def __init__(self, items: list[tuple[float, float, str]], error: Exception | None = None):
        self.items, self.error = items, error
        self.paths: list[Path] = []

    def transcribe(self, path: Path) -> list[tuple[float, float, str]]:
        self.paths.append(path)
        if self.error is not None:
            raise self.error
        return self.items


def test_fetch_turns_whisper_segments_into_a_whisper_transcript() -> None:
    items = [(0.0, 6.5, " Olá, pessoal."), (6.5, 14.0, "Hoje falamos de CDB.")]
    transcript = WhisperProvider(FakeDownloader(), FakeTranscriber(items)).fetch("vid")
    assert transcript.source == "whisper"
    assert transcript.segments == [
        Segment(0.0, 6.5, "Olá, pessoal."),
        Segment(6.5, 14.0, "Hoje falamos de CDB."),
    ]


def test_the_temporary_audio_is_deleted_after_success() -> None:
    downloader = FakeDownloader()
    WhisperProvider(downloader, FakeTranscriber([(0.0, 1.0, "x")])).fetch("vid")
    assert downloader.dest is not None and not downloader.dest.exists()


def test_the_temporary_audio_is_deleted_after_a_transcription_error() -> None:
    downloader = FakeDownloader()
    provider = WhisperProvider(downloader, FakeTranscriber([], error=RuntimeError("modelo")))
    with pytest.raises(RuntimeError):
        provider.fetch("vid")
    assert downloader.dest is not None and not downloader.dest.exists()


def test_a_download_failure_propagates_as_it_was_classified() -> None:
    provider = WhisperProvider(FakeDownloader(TranscriptUnavailable("x")), FakeTranscriber([]))
    with pytest.raises(TranscriptUnavailable):
        provider.fetch("vid")


def test_empty_transcription_is_unavailable() -> None:
    with pytest.raises(TranscriptUnavailable):
        WhisperProvider(FakeDownloader(), FakeTranscriber([])).fetch("vid")


@pytest.mark.parametrize(
    "message",
    [
        "ERROR: [youtube] abc: Sign in to confirm you’re not a bot",
        "HTTP Error 429: Too Many Requests",
    ],
)
def test_block_messages_are_classified_as_blocked(message: str) -> None:
    assert isinstance(classify_download_error(message), YouTubeBlocked)


def test_other_download_errors_are_unavailable() -> None:
    error = classify_download_error("ERROR: Video unavailable")
    assert isinstance(error, TranscriptUnavailable)
    assert "baixar o áudio" in str(error)
```

Teste real, `tests/test_whisper_live.py` (fora do padrão; só roda com `uv run pytest -m whisper`):

```python
import pytest

from app.config import Settings
from app.ingest.whisper import build_whisper_provider

pytestmark = pytest.mark.whisper

# Vídeo curto e público; ajuste se sair do ar.
VIDEO_ID = "jNQXAC9IVRw"  # "Me at the zoo", 19 s, em inglês: só prova o encanamento


def test_real_transcription_returns_segments() -> None:
    provider = build_whisper_provider(Settings(whisper_model="tiny", whisper_language="en"))
    transcript = provider.fetch(VIDEO_ID)
    assert transcript.source == "whisper"
    assert transcript.segments
    assert "elephant" in " ".join(s.text.lower() for s in transcript.segments)
```

Run: `uv run pytest tests/test_whisper.py -v` → FAIL (`ModuleNotFoundError`).

- [ ] **Step 2: Implementar `app/ingest/whisper.py`**

```python
"""Fallback de transcrição: baixa o áudio com o yt-dlp e transcreve com o faster-whisper.

As duas partes pesadas (baixar e transcrever) ficam atrás de interfaces pequenas para os
testes não baixarem áudio nem modelo. Os imports de `yt_dlp` e `faster_whisper` são
preguiçosos: quem só usa as legendas não paga o custo de importá-los.
"""

import logging
import tempfile
import time
from pathlib import Path
from typing import Protocol

from app.config import Settings
from app.ingest.transcript import (
    Transcript,
    TranscriptUnavailable,
    YouTubeBlocked,
    normalize_segments,
)

log = logging.getLogger(__name__)

# Trechos das mensagens do yt-dlp quando o YouTube barra o download (confira com um bloqueio
# real, se acontecer: a lista é só o que o yt-dlp costuma dizer).
_BLOCK_MARKERS = ("not a bot", "429", "too many requests")


def classify_download_error(message: str) -> Exception:
    """Bloqueio vira `YouTubeBlocked` (a tarefa tenta de novo mais tarde); o resto é falha
    permanente do vídeo."""
    lowered = message.lower()
    if any(marker in lowered for marker in _BLOCK_MARKERS):
        return YouTubeBlocked("yt-dlp bloqueado pelo YouTube")
    return TranscriptUnavailable("não foi possível baixar o áudio")


class AudioDownloader(Protocol):
    def download(self, video_id: str, dest_dir: Path) -> Path: ...


class Transcriber(Protocol):
    def transcribe(self, path: Path) -> list[tuple[float, float, str]]:
        """Devolve (início, fim, texto) de cada trecho falado."""
        ...


class YtDlpDownloader:
    def download(self, video_id: str, dest_dir: Path) -> Path:
        from yt_dlp import YoutubeDL
        from yt_dlp.utils import DownloadError

        options = {
            "format": "bestaudio/best",  # só o áudio; o faster-whisper decodifica pelo PyAV
            "outtmpl": str(dest_dir / "%(id)s.%(ext)s"),
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
        }
        try:
            with YoutubeDL(options) as ydl:
                info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=True)
                return Path(ydl.prepare_filename(info))
        except DownloadError as exc:
            raise classify_download_error(str(exc)) from exc


class FasterWhisperTranscriber:
    def __init__(self, model: str, compute_type: str, language: str) -> None:
        self._model_name, self._compute_type, self._language = model, compute_type, language
        self._model = None  # carregado na primeira transcrição e reaproveitado no processo

    def _load(self):  # noqa: ANN202  (o tipo vem de uma importação preguiçosa)
        if self._model is None:
            from faster_whisper import WhisperModel

            log.info("Carregando o modelo Whisper %s (%s)...", self._model_name, self._compute_type)
            self._model = WhisperModel(
                self._model_name, device="cpu", compute_type=self._compute_type
            )
        return self._model

    def transcribe(self, path: Path) -> list[tuple[float, float, str]]:
        # vad_filter pula os silêncios (menos tempo e menos alucinação em trechos mudos).
        segments, _info = self._load().transcribe(
            str(path), language=self._language, vad_filter=True
        )
        return [(s.start, s.end, s.text) for s in segments]  # `segments` é um gerador


class WhisperProvider:
    def __init__(self, downloader: AudioDownloader, transcriber: Transcriber) -> None:
        self._downloader, self._transcriber = downloader, transcriber

    def fetch(self, video_id: str) -> Transcript:
        started = time.monotonic()
        # O diretório temporário some ao sair do `with`, inclusive quando há erro.
        with tempfile.TemporaryDirectory(prefix="whisper-") as tmp:
            audio = self._downloader.download(video_id, Path(tmp))
            raw = self._transcriber.transcribe(audio)
        segments = normalize_segments((start, end - start, text) for start, end, text in raw)
        if not segments:
            raise TranscriptUnavailable("o Whisper não encontrou fala no áudio")
        spoken = segments[-1].end
        elapsed = time.monotonic() - started
        log.info(
            "%s: Whisper transcreveu %.0f s de áudio em %.0f s (%.2fx o tempo real)",
            video_id,
            spoken,
            elapsed,
            elapsed / spoken if spoken else 0,
        )
        return Transcript(segments=segments, source="whisper")


def build_whisper_provider(settings: Settings) -> WhisperProvider:
    return WhisperProvider(
        YtDlpDownloader(),
        FasterWhisperTranscriber(
            settings.whisper_model, settings.whisper_compute_type, settings.whisper_language
        ),
    )
```

Atenção: o transcritor tem estado (o modelo carregado). `build_whisper_provider` cria uma instância nova a cada chamada; quem quiser reaproveitar o modelo (o worker) guarda o provider (Task 5).

- [ ] **Step 3: Verificar** — `uv run pytest tests/test_whisper.py -v` → 9 passed; `uv run pytest -q`; ruff (o `# noqa: ANN202` só vale se o projeto habilitar a regra ANN; senão apague o comentário). Não rode o teste `whisper` (baixa modelo e áudio).

- [ ] **Step 4: Commit**

```bash
git add app/ingest/whisper.py tests/test_whisper.py tests/test_whisper_live.py
git commit -m "Adiciona o WhisperProvider com baixador yt-dlp e transcritor faster-whisper"
```

---

### Task 4: As etapas: `transcribe_stage` roteia e `whisper_stage`

**Files:** `app/ingest/stages.py`, `tests/test_stages_db.py`

- [ ] **Step 1: Testes (falham)**

Em `tests/test_stages_db.py`: importe `NoCaptions` e `whisper_stage`; **atualize** os testes existentes do `transcribe_stage` (`is True` → `== "chunk"`, `is False` → `is None`) e acrescente (o helper `pending_video` já existe; ele não grava `duration_s`, então os testes de duração atualizam a coluna):

```python
def test_transcribe_stage_routes_to_whisper_when_there_are_no_captions(
    db: psycopg.Connection,
) -> None:
    pending_video(db)
    provider = FakeProvider({"a": NoCaptions("sem legenda em português")})
    assert transcribe_stage(db, provider, "a", whisper=True) == "whisper"
    assert video_status(db, "a") == "pending"  # ainda não falhou: o Whisper vai tentar
    assert db.execute("SELECT count(*) FROM video_work").fetchone() == (0,)


def test_transcribe_stage_fails_without_captions_when_whisper_is_off(
    db: psycopg.Connection,
) -> None:
    pending_video(db)
    provider = FakeProvider({"a": NoCaptions("sem legenda em português")})
    assert transcribe_stage(db, provider, "a", whisper=False) is None
    assert video_status(db, "a") == "failed"


def test_transcribe_stage_does_not_route_other_unavailability_to_whisper(
    db: psycopg.Connection,
) -> None:
    pending_video(db)
    provider = FakeProvider({"a": TranscriptUnavailable("vídeo indisponível")})
    assert transcribe_stage(db, provider, "a", whisper=True) is None
    assert video_status(db, "a") == "failed"


def set_duration(db: psycopg.Connection, seconds: int | None) -> None:
    db.execute("UPDATE videos SET duration_s = %s WHERE id = 'a'", (seconds,))


def test_whisper_stage_saves_the_segments_with_the_whisper_source(db: psycopg.Connection) -> None:
    pending_video(db)
    set_duration(db, 600)
    provider = FakeProvider({"a": Transcript(speech(60).segments, "whisper")})
    assert whisper_stage(db, provider, "a", max_duration_s=5400) is True
    row = db.execute("SELECT transcript_source FROM video_work WHERE video_id = 'a'").fetchone()
    assert row == ("whisper",)


def test_whisper_stage_fails_a_video_that_is_too_long_without_transcribing(
    db: psycopg.Connection,
) -> None:
    pending_video(db)
    set_duration(db, 6000)
    provider = FakeProvider({})
    assert whisper_stage(db, provider, "a", max_duration_s=5400) is False
    assert provider.calls == []
    status, error = db.execute("SELECT status, error FROM videos WHERE id = 'a'").fetchone()
    assert status == "failed"
    assert error == "vídeo longo demais para o Whisper (100 min; o limite é 90 min)"


def test_whisper_stage_accepts_an_unknown_duration(db: psycopg.Connection) -> None:
    pending_video(db)
    set_duration(db, None)
    provider = FakeProvider({"a": Transcript(speech(60).segments, "whisper")})
    assert whisper_stage(db, provider, "a", max_duration_s=5400) is True


def test_whisper_stage_resumes_without_transcribing_again(db: psycopg.Connection) -> None:
    pending_video(db)
    db.execute(
        "INSERT INTO video_work (video_id, transcript_source, segments) VALUES ('a', 'whisper', %s)",
        (Jsonb([{"start": 0.0, "end": 1.0, "text": "x"}]),),
    )
    provider = FakeProvider({})
    assert whisper_stage(db, provider, "a", max_duration_s=5400) is True
    assert provider.calls == []


def test_whisper_stage_fails_the_video_when_the_audio_cannot_be_used(
    db: psycopg.Connection,
) -> None:
    pending_video(db)
    provider = FakeProvider({"a": TranscriptUnavailable("não foi possível baixar o áudio")})
    assert whisper_stage(db, provider, "a", max_duration_s=5400) is False
    assert video_status(db, "a") == "failed"


def test_whisper_stage_lets_a_youtube_block_propagate(db: psycopg.Connection) -> None:
    pending_video(db)
    with pytest.raises(YouTubeBlocked):
        whisper_stage(db, FakeProvider({"a": YouTubeBlocked("yt-dlp")}), "a", max_duration_s=5400)


def test_whisper_stage_ignores_videos_that_are_not_pending(db: psycopg.Connection) -> None:
    pending_video(db, status="done")
    provider = FakeProvider({})
    assert whisper_stage(db, provider, "a", max_duration_s=5400) is False
    assert provider.calls == []
```

Run: `uv run pytest -m db tests/test_stages_db.py -v` → FAIL.

- [ ] **Step 2: Implementar em `app/ingest/stages.py`**

Imports: `from typing import Any, Literal`, `NoCaptions` de `app.ingest.transcript`. Defina perto do topo `NextStep = Literal["chunk", "whisper"]`.

Extraia a gravação de `video_work` para um helper e reescreva `transcribe_stage`:

```python
def _save_segments(conn: psycopg.Connection, video_id: str, transcript: Transcript) -> None:
    segments = [asdict(segment) for segment in transcript.segments]
    conn.execute(
        "INSERT INTO video_work (video_id, transcript_source, segments) VALUES (%s, %s, %s)"
        " ON CONFLICT (video_id) DO UPDATE"
        " SET transcript_source = EXCLUDED.transcript_source,"
        "     segments = EXCLUDED.segments, chunks = NULL",
        (video_id, transcript.source, Jsonb(segments)),
    )


def transcribe_stage(
    conn: psycopg.Connection, provider: TranscriptProvider, video_id: str, *, whisper: bool = False
) -> NextStep | None:
    """Baixa a legenda. Devolve o próximo passo: `"chunk"`, `"whisper"` (sem legenda e o Whisper
    está ligado: o vídeo continua `pending`) ou `None` (nada a fazer ou o vídeo falhou)."""
    if video_status(conn, video_id) != "pending":
        return None
    work = _work(conn, video_id)
    if work is not None and work["segments"] is not None:
        return "chunk"  # retomada: a legenda (ou a transcrição) já foi obtida
    try:
        transcript = provider.fetch(video_id)
    except NoCaptions as exc:
        if whisper:
            log.info("%s: %s; vai para o Whisper", video_id, exc)
            return "whisper"
        fail_video(conn, video_id, str(exc))
        log.warning("%s: falhou: %s", video_id, exc)
        return None
    except TranscriptUnavailable as exc:
        # Falha permanente (vídeo indisponível...): sem retry. O bloqueio do YouTube
        # (YouTubeBlocked) não é capturado aqui de propósito: a tarefa tenta de novo mais tarde.
        fail_video(conn, video_id, str(exc))
        log.warning("%s: falhou: %s", video_id, exc)
        return None
    _save_segments(conn, video_id, transcript)
    return "chunk"


def whisper_stage(
    conn: psycopg.Connection, provider: TranscriptProvider, video_id: str, max_duration_s: float
) -> bool:
    """Transcreve o áudio do vídeo sem legenda. Devolve se `chunk` deve ser enfileirado."""
    if video_status(conn, video_id) != "pending":
        return False
    work = _work(conn, video_id)
    if work is not None and work["segments"] is not None:
        return True  # retomada: já foi transcrito
    row = conn.execute("SELECT duration_s FROM videos WHERE id = %s", (video_id,)).fetchone()
    duration = row[0] if row else None
    if duration is not None and duration > max_duration_s:
        reason = (
            f"vídeo longo demais para o Whisper ({duration // 60:.0f} min; "
            f"o limite é {max_duration_s // 60:.0f} min)"
        )
        fail_video(conn, video_id, reason)
        log.warning("%s: falhou: %s", video_id, reason)
        return False
    try:
        transcript = provider.fetch(video_id)
    except TranscriptUnavailable as exc:  # YouTubeBlocked não é capturado: a tarefa tenta depois
        fail_video(conn, video_id, str(exc))
        log.warning("%s: falhou: %s", video_id, exc)
        return False
    _save_segments(conn, video_id, transcript)
    return True
```

Importe `Transcript` de `app.ingest.transcript`. Confira a mensagem de duração com o teste (6000 s → "100 min", 5400 s → "90 min").

- [ ] **Step 3: Verificar** — `uv run pytest -m db -q` e `uv run pytest -q`; ruff. O `tasks.py` ainda trata o retorno de `transcribe_stage` como booleano: **ajuste agora o mínimo** para continuar funcionando (`proceed = ... == "chunk"`); a Task 5 refaz isso direito.

- [ ] **Step 4: Commit**

```bash
git add app tests
git commit -m "Roteia vídeos sem legenda para o Whisper e adiciona a etapa de transcrição do áudio"
```

---

### Task 5: Fila `whisper`, tarefa e workers

**Files:** `app/worker/celery_app.py`, `app/worker/tasks.py`, `scripts/run_workers.py`, `tests/test_worker_policy.py`, `tests/test_run_workers.py`, `tests/test_worker_tasks_db.py`

- [ ] **Step 1: Testes (falham)**

`tests/test_worker_policy.py`: `QUEUES == ("list", "transcribe", "whisper", "chunk", "embed")` e `VISIBILITY_TIMEOUT_S == 14400` (o teste lê `conf.broker_transport_options["visibility_timeout"] == VISIBILITY_TIMEOUT_S == 14400`); a invariante `MAX_COUNTDOWN_S < VISIBILITY_TIMEOUT_S` continua. Acrescente:

```python
def test_whisper_video_goes_to_its_own_queue() -> None:
    assert celery_app.conf.task_routes["whisper_video"] == {"queue": "whisper"}


def test_whisper_video_has_the_video_retry_policy() -> None:
    task = celery_app.tasks["whisper_video"]
    assert task.max_retries == 5
    assert task.acks_late is True
```

`tests/test_run_workers.py`: o teste `test_there_is_one_worker_per_queue` passa a esperar a tupla nova com `"whisper"` entre `transcribe` e `chunk`.

`tests/test_worker_tasks_db.py`: adicione ao `World` um `whisper: FakeProvider` (campo novo com `default_factory=lambda: FakeProvider({})`), monkeypatch `tasks.get_whisper` na fixture (`monkeypatch.setattr(tasks, "get_whisper", lambda: w.whisper)`) e acrescente:

```python
def test_a_video_without_captions_goes_through_whisper_and_is_ingested(
    db: psycopg.Connection, world: World
) -> None:
    world.lister = FakeLister([meta("a", 2)])
    world.provider = FakeProvider({"a": NoCaptions("sem legenda em português")})
    world.whisper = FakeProvider({"a": Transcript(speech().segments, "whisper")})
    start_job(db)
    assert statuses(db) == {"a": "done"}
    assert db.execute("SELECT transcript_source FROM videos WHERE id = 'a'").fetchone() == ("whisper",)
    assert world.whisper.calls == ["a"]


def test_a_long_video_fails_in_the_whisper_stage_without_transcribing(
    db: psycopg.Connection, world: World
) -> None:
    world.lister = FakeLister([VideoMeta("a", "Vídeo a", datetime(2026, 9, 2, tzinfo=UTC), 6000)])
    world.provider = FakeProvider({"a": NoCaptions("sem legenda em português")})
    start_job(db)
    assert statuses(db) == {"a": "failed"}
    assert world.whisper.calls == []


def test_whisper_disabled_fails_a_video_without_captions(
    db: psycopg.Connection, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tasks.settings, "whisper_enabled", False)
    world.lister = FakeLister([meta("a", 2)])
    world.provider = FakeProvider({"a": NoCaptions("sem legenda em português")})
    start_job(db)
    assert statuses(db) == {"a": "failed"}
    assert world.whisper.calls == []


def test_a_blocked_audio_download_is_retried_and_then_succeeds(
    db: psycopg.Connection, world: World
) -> None:
    world.lister = FakeLister([meta("a", 2)])
    world.provider = FakeProvider({"a": NoCaptions("sem legenda em português")})
    outcomes = iter([YouTubeBlocked("yt-dlp"), Transcript(speech().segments, "whisper")])

    class Flaky:
        calls = 0

        def fetch(self, video_id: str) -> Transcript:
            Flaky.calls += 1
            outcome = next(outcomes)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    world.whisper = Flaky()  # type: ignore[assignment]
    start_job(db)
    assert statuses(db) == {"a": "done"}
    assert Flaky.calls == 2
```

Importe `NoCaptions`. Run: `uv run pytest tests/test_worker_policy.py tests/test_run_workers.py -v` e `uv run pytest -m db tests/test_worker_tasks_db.py -v` → FAIL.

- [ ] **Step 2: `app/worker/celery_app.py`**

`QUEUES = ("list", "transcribe", "whisper", "chunk", "embed")`; `VISIBILITY_TIMEOUT_S = 14400` com este comentário (substitui o da constante anterior e ajusta a docstring do módulo onde cita "1 h"):

```python
# 4 h: a tarefa do Whisper pode levar dezenas de minutos EM EXECUÇÃO, e o Redis conta a tarefa
# em execução como "não confirmada" (acks_late) até o fim. Custo: depois de uma queda brusca do
# worker, a reentrega só vem depois de 4 h (reenviar o canal resolve na hora).
VISIBILITY_TIMEOUT_S = 14400
```

Em `task_routes`, acrescente `"whisper_video": {"queue": "whisper"},`.

- [ ] **Step 3: `app/worker/tasks.py`**

Imports: troque o de `transcript` (sem `FallbackTranscriptProvider` e `WhisperProvider`), importe `whisper_stage` de `stages` e `build_whisper_provider` de `app.ingest.whisper`.

```python
def get_provider() -> TranscriptProvider:
    return YouTubeCaptionsProvider()  # o Whisper tem tarefa e fila próprias (whisper_video)


_whisper: TranscriptProvider | None = None


def get_whisper() -> TranscriptProvider:
    """Um WhisperProvider por processo: o modelo (~500 MB) carrega na primeira transcrição."""
    global _whisper
    if _whisper is None:
        _whisper = build_whisper_provider(settings)
    return _whisper
```

`transcribe_video` e a nova tarefa (o `blocked` é igual nas duas; extraia o tratamento para não duplicar):

```python
def _retry_when_blocked(self: Task, video_id: str, exc: YouTubeBlocked) -> None:
    countdown = blocked_countdown(self.request.retries)
    log.warning("%s: o YouTube bloqueou; nova tentativa em %.0f s", video_id, countdown)
    raise self.retry(exc=exc, countdown=countdown) from exc


def transcribe_video(self: Task, video_id: str) -> None:
    try:
        with open_conn() as conn:
            step = transcribe_stage(
                conn, get_provider(), video_id, whisper=settings.whisper_enabled
            )
    except YouTubeBlocked as exc:
        _retry_when_blocked(self, video_id, exc)
    if step == "chunk":
        chunk_video.delay(video_id)
    elif step == "whisper":
        whisper_video.delay(video_id)


@celery_app.task(name="whisper_video", bind=True, base=VideoTask, **RETRY)
def whisper_video(self: Task, video_id: str) -> None:
    try:
        with open_conn() as conn:
            proceed = whisper_stage(
                conn, get_whisper(), video_id, settings.whisper_max_duration_s
            )
    except YouTubeBlocked as exc:
        _retry_when_blocked(self, video_id, exc)
    if proceed:
        chunk_video.delay(video_id)
```

(Mantenha o decorador `@celery_app.task(...)` de `transcribe_video` como está; o mypy/ruff podem reclamar de `step`/`proceed` "possivelmente indefinidos" depois do `raise` dentro do helper: se reclamarem, faça o helper devolver `NoReturn` — `from typing import NoReturn` e `-> NoReturn` —, que é o certo, pois ele sempre levanta.) Desfaça o ajuste provisório da Task 4 (`== "chunk"`).

- [ ] **Step 4: `scripts/run_workers.py`**

Sem mudança de código (as filas vêm de `QUEUES`). Ajuste o comentário de `SHUTDOWN_WAIT_S`: `# etapas curtas; a do Whisper pode levar bem mais e, se não sair em 120 s, é morta (a etapa recomeça do zero ao reenviar o canal)`.

- [ ] **Step 5: Verificar** — `uv run pytest -q`, `uv run pytest -m db -q`, ruff.

- [ ] **Step 6: Commit**

```bash
git add app scripts tests
git commit -m "Adiciona a fila whisper, a tarefa whisper_video e sobe o visibility_timeout para 4 h"
```

---

### Task 6: `scripts/ingest.py`, README e CLAUDE.md

**Files:** `scripts/ingest.py`, `tests/test_ingest_cli.py` (só se já testar a cadeia de providers), `README.md`, `CLAUDE.md`

- [ ] **Step 1: `scripts/ingest.py`**

Troque a cadeia provisória da Task 2 por:

```python
    providers: list[TranscriptProvider] = [YouTubeCaptionsProvider()]
    if settings.whisper_enabled:
        providers.append(build_whisper_provider(settings))  # só carrega o modelo se for usado
    provider = FallbackTranscriptProvider(providers)
```

Imports: `TranscriptProvider`, `build_whisper_provider`. Esta ingestão sequencial não tem o limite de duração (ele vive na fila); diga isso num comentário curto.

- [ ] **Step 2: Docs**

README: na seção da fila, acrescente um parágrafo "Vídeos sem legenda (Fase 2C)": o fallback `faster-whisper` (modelo `small`, CPU, `int8`), o fluxo `transcribe` → `whisper` → `chunk` → `embed`, o limite `WHISPER_MAX_DURATION_S` (90 min), que o modelo (~500 MB) baixa na primeira transcrição, que a razão tempo de áudio / tempo gasto aparece no log do worker, que bloqueio do YouTube segue o backoff, e que são 5 workers agora. Troque no roadmap "2C (Whisper de verdade) pendente" por implementada. Em `docs/`/README cite o teste real: `uv run pytest -m whisper`.

CLAUDE.md: marque 2C `[x]` no roadmap com o link da spec; na tabela de stack, `Transcrição` → `faster-whisper` + `yt-dlp` (fallback); acrescente `app/ingest/whisper.py` na árvore.

- [ ] **Step 3: Verificar** — `uv run pytest -q`, ruff.

- [ ] **Step 4: Commit**

```bash
git add scripts README.md CLAUDE.md tests
git commit -m "Liga o Whisper à ingestão sequencial e documenta a Fase 2C"
```

---

### Task 7: Verificação real (controlador)

Feita pelo controlador: baixa o modelo (~500 MB) e áudio do YouTube; usa CPU; sem LLM e sem a assinatura.

- [ ] **Step 1:** `ruff`, `uv run pytest -q`, `uv run pytest -m db -q`.
- [ ] **Step 2:** `uv run pytest -m whisper -v` (modelo `tiny`, vídeo de 19 s): passa; anote o tempo.
- [ ] **Step 3:** escolher um vídeo curto do canal (3–6 min) **que tem legenda** e comparar `WhisperProvider` (modelo `small`) com a legenda: script em `scratchpad` imprime a razão tempo de áudio / tempo gasto, os 5 primeiros segmentos dos dois lados e a contagem de palavras. Se o YouTube bloquear o `yt-dlp` neste IP, registre isso (é um resultado: a política de backoff cobre).
- [ ] **Step 4:** cadeia completa: subir `run_workers` (5 workers) e a API (porta 8001); numa conexão de banco, apagar de `chunks`/`videos` UM vídeo curto já ingerido e reinseri-lo como `pending`; o jeito mais simples e honesto: com `WHISPER_ENABLED=true`, marcar o provider de legendas para levantar `NoCaptions` para esse vídeo **só no script de verificação** (chamando `tasks.whisper_video.delay(video_id)` diretamente com o vídeo `pending`). Conferir: `videos.transcript_source = 'whisper'`, chunks novos, `video_work` vazio, log do worker `whisper` com a razão de tempo.
- [ ] **Step 5:** vídeo acima de 90 min: forçar `WHISPER_MAX_DURATION_S=60` no ambiente do worker e conferir a falha com o motivo "vídeo longo demais para o Whisper".
- [ ] **Step 6:** encerrar os workers (`broadcast("shutdown")`) e conferir 0 processos `celery`.
- [ ] **Step 7:** registrar em `docs/validacoes.md` (parágrafo "Fase 2C", com data, contagens de testes, razão de tempo real, comparação com a legenda, o que o `yt-dlp` fez). Commit `Registra a verificação real da Fase 2C`.
