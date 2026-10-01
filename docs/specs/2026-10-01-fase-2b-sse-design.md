# Fase 2B — Progresso de jobs por SSE

Segunda parte da Fase 2 (2A: fila de ingestão, já mesclada; 2C: Whisper real). Esta fase só
**expõe** o progresso que a 2A já calcula: `GET /jobs/{id}/events`.

## Decisão: polling no banco

O endpoint relê `job_progress` a cada intervalo e emite um evento só quando algo muda.
Alternativa descartada: Redis pub/sub (workers publicam eventos). Seria mais "tempo real" e
mostraria a etapa por vídeo, mas acopla os workers ao canal de eventos, perde eventos quando o
cliente reconecta e cria uma segunda fonte de verdade. O progresso já é derivado dos status
dos vídeos no Postgres; ler de lá nunca diverge.

## Endpoint

`GET /jobs/{job_id}/events` → `text/event-stream`.

| Caso | Resposta |
|---|---|
| `job_id` não é UUID | 422 (antes do stream) |
| job não existe | 404 (antes do stream) |
| serviço de jobs não configurado / banco fora na 1ª leitura | 503 (antes do stream) |

A 1ª leitura é feita **antes** de abrir o stream, para que 404/503 sejam status HTTP de verdade.
Depois que o stream abre, o status já é 200: uma falha no meio vira o evento `error`
(mesmo padrão do `/ask/agent`).

## Eventos

Formato do `_sse` já existente em `app/main.py` (`event:` + uma linha JSON de `data:`).

- `progress` — `{status, total, done, failed, pending, error}`. Sai na conexão e depois só
  quando algum desses campos muda.
- `end` — mesmo payload, quando o status passa a `done` ou `failed`. O servidor fecha o stream.
  (Um job `done` pode ter vídeos `failed`: o job termina quando não há mais pendentes.)
- `timeout` — o stream passou de `JOBS_SSE_MAX_S` (padrão 3600). Fecha; o cliente reconecta.
  Evita que um job preso em `running` (ex.: `video_work` perdido, ver README da 2A) mantenha
  a conexão aberta para sempre.
- `error` — `{detail}` se a leitura do banco falhar no meio do stream; fecha.
- Comentário `: keep-alive` a cada 15 s, para proxies não derrubarem uma conexão silenciosa
  (por exemplo, durante um backoff de 20 min).

Um job que já terminou: 1 evento `end` e fecha.

## Mecânica

- Gerador assíncrono `job_events(jobs, job_id, request, *, interval, max_s, heartbeat_s)` em
  `app/ingest/events.py`. Cada leitura roda em thread (`anyio.to_thread.run_sync`) porque o
  `JobsService.get` é síncrono (psycopg); não bloqueia o event loop.
- Entre leituras: `await asyncio.sleep(interval)`; antes de cada leitura checa
  `await request.is_disconnected()` e sai se o cliente foi embora.
- **Sem estado:** reconectar manda o snapshot atual. Não há `Last-Event-ID`, porque cada
  evento é um estado completo, não um delta.
- Configuração (`app/config.py`): `jobs_poll_interval_s=1.0`, `jobs_sse_max_s=3600`,
  `jobs_sse_heartbeat_s=15.0`.
- Zero mudança nos workers e no schema.

## Testes

Serviço falso com uma sequência de `JobProgress`, intervalo 0, relógio injetável:

- só emite quando muda (leituras repetidas não geram evento);
- status terminal (`done` e `failed`) emite `end` e fecha;
- job já terminado: só `end`;
- 404, 422, 503 como status HTTP;
- desconexão do cliente para o loop;
- `timeout` ao passar de `max_s`;
- `error` quando `get` levanta no meio;
- heartbeat emitido após `heartbeat_s` sem mudança.

Verificação real: `curl -N` em `/jobs/{id}/events` durante um job (a fila só gasta CPU e cota
mínima da YouTube Data API; nenhum LLM).

## Fora de escopo

Etapa por vídeo (`transcribing`, `embedding`…), Redis pub/sub, UI/página de progresso,
cancelamento de job.
