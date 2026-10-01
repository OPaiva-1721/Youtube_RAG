# Fase 2C — Whisper de verdade (fallback de transcrição)

Terceira parte da Fase 2 (2A: fila de ingestão; 2B: progresso por SSE; ambas mescladas).
Esta fase troca o stub `WhisperProvider` por uma transcrição real do áudio, usada quando o
vídeo não tem legenda em português.

## Decisões

- **Motor: `faster-whisper` local, em CPU.** Sem custo, sem chave e consistente com os
  embeddings locais. Esta máquina não tem GPU: o modelo `small` em `int8` roda em ~0,3–0,5× do
  tempo real (um vídeo de 20 min leva ~6–10 min). Descartada a API de transcrição (custa por
  minuto, exige chave e manda o áudio a terceiros) e a opção "os dois por config" (o backend
  de API só seria verificável com gasto real).
- **Áudio: `yt-dlp`** para um arquivo temporário. O `faster-whisper` decodifica o áudio pelo
  PyAV que já vem com ele, então o `ffmpeg` não é necessário.
- **Fila própria `whisper`**, com um worker próprio. Uma transcrição de minutos não pode travar
  a fila `transcribe` (legendas), que leva segundos por vídeo.
- **Limite de duração + `visibility_timeout` maior.** Whisper só aceita vídeos até
  `WHISPER_MAX_DURATION_S` (padrão 5400 s = 90 min); acima disso o vídeo falha com motivo claro,
  sem baixar nada. O `visibility_timeout` sobe de 1 h para 4 h (14400 s) para uma tarefa longa
  em execução não ser reentregue em duplicidade (o Redis conta como "não confirmada" também a
  tarefa que está rodando). Custo: depois de uma queda brusca do worker, o Redis só reentrega
  após 4 h; reenviar o canal continua resolvendo na hora (as etapas são idempotentes).
  Os retries por bloqueio continuam abaixo de 20 min (`MAX_COUNTDOWN_S`), que é bem menos que
  as 4 h. Descartadas: só subir o timeout (um vídeo de 4 h bloquearia a fila por horas) e
  dividir o áudio em pedaços (mais robusto, mas bem mais complexo; fica para depois se o
  limite de 90 min incomodar).
- **Bloqueio do YouTube não aciona o Whisper.** O download do áudio sofreria o mesmo bloqueio,
  então o vídeo segue o backoff de hoje. Também não aciona o Whisper o vídeo indisponível,
  não reproduzível ou com restrição de idade: o `yt-dlp` falharia igual.

## Fluxo

```
transcribe_video ──legenda ok──▶ chunk_video ▶ embed_video
        │
        └─ sem legenda em pt / legendas desativadas ──▶ whisper_video (fila whisper) ▶ chunk_video …
```

- `transcribe_stage` passa a devolver **qual é o próximo passo** (`"chunk"`, `"whisper"` ou
  `None` para parar), em vez de um booleano. Com `NoCaptions` e o Whisper habilitado, ele não
  falha o vídeo: devolve `"whisper"` e a tarefa enfileira `whisper_video`.
- Nova exceção `NoCaptions(TranscriptUnavailable)`, levantada pelo `YouTubeCaptionsProvider` só
  quando não há legenda utilizável (`NoTranscriptFound`, `TranscriptsDisabled` ou nenhuma
  faixa em pt). As outras causas continuam `TranscriptUnavailable` simples e falham o vídeo.
- Nova etapa `whisper_stage(conn, provider, video_id, max_duration_s)`:
  - não faz nada se o vídeo não está `pending`; retoma sem transcrever de novo se
    `video_work.segments` já existe;
  - lê `videos.duration_s`; se maior que o limite, `fail_video` com
    `"vídeo longo demais para o Whisper (N min; o limite é M min)"`; duração desconhecida
    (`NULL`) é aceita;
  - chama `WhisperProvider.fetch`, grava `video_work` com `transcript_source = 'whisper'` e
    devolve `True` (a tarefa enfileira `chunk_video`);
  - `TranscriptUnavailable` do provider (ex.: falha de download que não é bloqueio) →
    `fail_video` com o motivo; `YouTubeBlocked` sobe para a tarefa, que usa `blocked_countdown`.
- A tarefa `whisper_video` segue o padrão das outras (`VideoTask`, `RETRY`, `on_failure`),
  sem `rate_limit`.
- Sem mudança de schema: `videos.transcript_source` já aceita `whisper`.

## `WhisperProvider`

Implementa o `TranscriptProvider` (`fetch(video_id) -> Transcript`), então serve também ao
`scripts/ingest.py` da Fase 1 (cadeia `[legendas, whisper]`, ligada por `WHISPER_ENABLED`).
Duas partes injetáveis, para testar sem baixar nada:

- `AudioDownloader` (`download(video_id, dest_dir) -> Path`): `YtDlpDownloader`. Mapeia o erro
  de "confirme que você não é um robô" / HTTP 429 para `YouTubeBlocked`; qualquer outra falha
  de download para `TranscriptUnavailable("não foi possível baixar o áudio")`.
- `Transcriber` (`transcribe(path) -> list[tuple[start, end, text]]`): `FasterWhisperTranscriber`,
  que carrega o modelo na primeira chamada e reaproveita no resto da vida do processo (como o
  bge-m3). Idioma fixo `pt`, filtro de silêncio (VAD) ligado.

O áudio fica num diretório temporário apagado ao fim (também em caso de erro). O resultado
passa por `normalize_segments`, como as legendas. Os segmentos do Whisper são mais longos
(5–30 s) que os das legendas (2–5 s); o chunking funciona igual, mas a granularidade dos
timestamps dentro de um chunk é menor. É uma limitação conhecida, a medir na Fase 3.
O log de cada transcrição inclui a razão tempo de áudio / tempo gasto.

## Configuração

`WHISPER_ENABLED=true`, `WHISPER_MODEL=small`, `WHISPER_COMPUTE_TYPE=int8`,
`WHISPER_LANGUAGE=pt`, `WHISPER_MAX_DURATION_S=5400`. O modelo (~500 MB) baixa na primeira
transcrição real. `scripts/run_workers.py` passa a subir o worker `whisper` (5 processos);
`QUEUES` ganha `whisper` e `VISIBILITY_TIMEOUT_S` vai a 14400.

## Dependências novas

- `faster-whisper`: o motor. Traz `ctranslate2`, `tokenizers` e PyAV; não exige `torch`
  (que o projeto já tem por causa do `sentence-transformers`).
- `yt-dlp`: baixa o áudio. Não há alternativa estável em Python puro; é a ferramenta padrão.

## Testes

Baixador e transcritor falsos; a suíte padrão não baixa áudio nem modelo.

- Provider: segmentos do transcritor viram `Transcript(source="whisper")`; a falha de download
  vira `TranscriptUnavailable`; o bloqueio vira `YouTubeBlocked`; o diretório temporário some,
  inclusive quando há erro.
- `YouTubeCaptionsProvider`: `NoTranscriptFound`/`TranscriptsDisabled`/sem faixa pt →
  `NoCaptions`; `VideoUnavailable` → `TranscriptUnavailable` simples.
- `transcribe_stage`: `NoCaptions` com Whisper ligado → `"whisper"` e o vídeo continua `pending`;
  com Whisper desligado → falha como hoje; `TranscriptUnavailable` simples → falha.
- `whisper_stage`: grava `video_work` com fonte `whisper`; vídeo longo falha com o motivo;
  duração `NULL` é aceita; retomada com `segments` existente não transcreve de novo.
- Tarefas (modo eager): sem legenda → passa por `whisper_video` → `chunk` → `embed` → `done`;
  bloqueio no download → retry com backoff; esgotados os retries só o vídeo falha.
- Configuração: `QUEUES`, `VISIBILITY_TIMEOUT_S`, roteamento da fila `whisper`,
  `worker_command("whisper")`.
- Teste real (marcador `whisper`, fora do padrão): transcreve um áudio curto.

Verificação real, pelo controlador: o Whisper transcrever um vídeo curto do canal que **tem**
legenda, comparando o texto com o da legenda (a razão tempo de áudio / tempo gasto vai para
`docs/validacoes.md`); depois a cadeia completa (`whisper_video` → `chunk` → `embed`) em um
vídeo real.

## Fora de escopo

API de transcrição, GPU, dividir o áudio em pedaços, normalização de tickers/siglas, trocar de
modelo por vídeo, diarização, cache do áudio baixado.
