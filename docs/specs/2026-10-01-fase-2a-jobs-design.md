# Fase 2A — Jobs e fila de ingestão (Celery + Redis)

Data: 2026-10-01. Status: aprovado com o autor (dados, tarefas e fluxo, erros e retry, API e execução revisados em seções). A Fase 2 foi dividida em 2A (esta), 2B (SSE de progresso) e 2C (Whisper de verdade).

## Motivação

Hoje a ingestão é um script sequencial: um vídeo por vez, num processo só, sem retry e sem como acompanhar o andamento de fora. A Fase 2A transforma a ingestão em um serviço: `POST /channels` cria um **job** para um canal, e o trabalho passa por quatro etapas (listar, transcrever, chunkar, embedar), cada uma com seu worker do Celery, com retry e backoff.

O diferencial para o portfólio é o backend: etapas independentes, estado durável no Postgres, retomada de onde parou e tratamento diferente para cada tipo de falha.

## Decisões

- **Dados entre etapas ficam no Postgres, não nas mensagens.** As mensagens do Celery levam só ids. Motivo: baixar a legenda é a etapa frágil (o YouTube bloqueia e limita requisições); se a etapa de embeddings falhar e tentar de novo, ela não baixa a legenda outra vez.
- **O canal é guardado, mas as consultas continuam globais.** `channels` e `videos.channel_id` deixam os dados corretos; `/ask`, `/search` e o agente seguem buscando em todos os vídeos. Filtro por canal e prompts com o nome do canal ficam para depois da 2C.
- **Progresso calculado, não guardado.** Nenhum contador pode ficar dessincronizado se uma tarefa morrer no meio.
- **Windows:** o Celery não suporta o pool padrão (prefork) no Windows; os workers rodam com `--pool=solo`, um processo por fila.

## Dados

Novas tabelas (em `db/schema.sql` e na migração):

| Tabela | Colunas |
|---|---|
| `channels` | `id TEXT PK` (o `UC...`), `title TEXT NOT NULL`, `created_at` |
| `jobs` | `id UUID PK`, `channel_id → channels`, `max_videos INT`, `retry_failed BOOL`, `status TEXT` (`queued`, `listing`, `listed`, `failed`), `error TEXT`, `created_at`, `updated_at` |
| `job_videos` | `job_id → jobs`, `video_id → videos`, PK composta; `ON DELETE CASCADE` nos dois |
| `video_work` | `video_id TEXT PK → videos ON DELETE CASCADE`, `transcript_source TEXT`, `segments JSONB`, `chunks JSONB` (todos anuláveis; a fonte da legenda precisa chegar até o `save_chunks`) |

`videos` ganha `channel_id TEXT NOT NULL → channels`. O `CHECK` de `status` (`pending | done | failed`) não muda.

- **`video_work`** é a área de apoio: a transcrição grava `segments`, o chunking grava `chunks`, a etapa de embeddings lê `chunks`. A linha é apagada **na mesma transação** que grava os `chunks` finais e marca `done` (o `save_chunks` da Fase 1 ganha esse `DELETE`), então a idempotência da Fase 1 continua valendo e a área não cresce.
- **Estado do job** (na API, não no banco): `queued`, `listing` e `failed` vêm de `jobs.status`. Com `listed`, o job é `running` enquanto houver `job_videos` cujo vídeo está `pending`, e `done` quando não houver. `total`, `done`, `failed` e `pending` são contagens dos `job_videos` agrupados pelo `videos.status`. Um job `done` pode ter vídeos `failed`.
- **Vídeos já `done` ao enviar o canal** entram no job e contam como `done`.

### Migração

`db/schema.sql` só roda com o volume vazio, e o banco já tem dados. Entram:

- `db/migrations/002_fase_2a.sql`: idempotente (`CREATE TABLE IF NOT EXISTS`, `ADD COLUMN IF NOT EXISTS`); `videos.channel_id` nasce anulável.
- `scripts/migrate.py`: aplica o SQL, busca o canal configurado em `YOUTUBE_CHANNEL_ID` na YouTube Data API (título incluído), cria a linha em `channels`, preenche `videos.channel_id` dos vídeos existentes e então aplica `SET NOT NULL`. Exige `YOUTUBE_API_KEY`.

`schema.sql` é atualizado para instalações novas e para o banco de testes. O `scripts/ingest.py` (Fase 1) passa a resolver e gravar o canal antes de listar, para continuar funcionando com `channel_id NOT NULL`.

## Tarefas e fluxo

```
POST /channels ─(resolve a URL, grava canal, cria job)─→ list_channel(job_id)   fila "list"
                              ┌───────────────────────────────┘ 1 mensagem por vídeo pendente
                              ▼
   transcribe_video(video_id) ──→ chunk_video(video_id) ──→ embed_video(video_id)
        fila "transcribe"            fila "chunk"                fila "embed"
```

- **`list_channel(job_id)`:** `jobs.status = 'listing'`; lista os `max_videos` mais recentes com o `YouTubeLister` (agora criado por job, com o canal do job); faz o upsert dos vídeos com `channel_id`; grava `job_videos`; `jobs.status = 'listed'`; enfileira `transcribe_video` para os vídeos `pending` (e `failed`, se `retry_failed`).
- **`transcribe_video(video_id)`:** pula o download se `video_work.segments` já existir; senão, usa o provedor atual (legendas, depois o stub do Whisper) e grava `segments`. Depois enfileira `chunk_video`.
- **`chunk_video(video_id)`:** pula o chunking se `video_work.chunks` já existir; senão aplica `chunk_segments` e grava `chunks`. Lista vazia → `failed` com "legenda vazia". Depois enfileira `embed_video`.
- **`embed_video(video_id)`:** carrega o bge-m3 **uma vez por processo** (na primeira tarefa); embeda os textos dos `chunks`; chama `save_chunks` (grava, marca `done` e apaga o `video_work`).
- A etapa seguinte é enfileirada com `.delay()` explícito **depois do commit**, não com `chain`: uma tarefa que tenta de novo não reenfileira as anteriores.
- **Idempotência:** toda tarefa começa checando o estado; se o vídeo já está `done`, não faz nada (o `acks_late` pode entregar a mesma mensagem duas vezes).
- A lógica de cada etapa fica em funções simples (`app/ingest/stages.py`), sem depender do Celery; as tarefas em `app/worker/tasks.py` são wrappers finos.

## Erros e retry

| Situação | Tratamento |
|---|---|
| `TranscriptUnavailable` (sem legenda, vídeo indisponível), legenda vazia | Sem retry. `failed` com o motivo; não segue para a próxima etapa |
| Rede, 5xx, `psycopg.OperationalError`, Redis | Backoff exponencial (2 s → máximo de 5 min), com jitter; até 5 tentativas |
| `YouTubeBlocked` | Backoff longo (5, 10, 20, 20, 20 min: a espera é limitada a 20 min), com jitter, até 5 tentativas; a fila `transcribe` tem `rate_limit` (`TRANSCRIBE_RATE_LIMIT`, padrão `20/m`) |
| Erro inesperado | Mesmo retry; esgotadas as tentativas, `failed` com `TipoDoErro: mensagem` (`on_failure`). Se gravar a falha também der erro (banco fora), só loga: o vídeo continua `pending` e é retomado ao reenviar o canal |
| `YouTubeApiError` ao listar (cota, chave) | Sem retry. `jobs.status = 'failed'`, com a mensagem em `error` |
| Encerramento limpo do worker (`scripts/run_workers.py`) | Termina a tarefa em andamento e sai; nada fica pendente no Redis |
| Queda brusca do worker (kill, falta de energia) | No Redis, a mensagem fica em `unacked` e só volta depois do `visibility_timeout` (1 h). Para recuperar na hora, reenvie o canal; a mensagem que voltar depois é um *no-op*, pela checagem de estado |

- **Retomada:** reenviar o canal enfileira de novo os vídeos `pending`, e cada tarefa continua da etapa em que parou (pelo `video_work`), sem baixar a legenda de novo.
- **`visibility_timeout` = 3600 s (explícito).** Uma tarefa agendada para o futuro (retry com espera) fica `unacked` no worker até a hora de rodar; se a espera passasse do `visibility_timeout`, o Redis a reentregaria em duplicidade. Por isso nenhuma espera passa de 20 min. A 2C (Whisper) terá de rever isso.

## API

- **`POST /channels`** `{url, max_videos = 100 (1 a 500), retry_failed = false}` → **202** `{job_id, channel: {id, title}, status: "queued"}`.
  - Formatos de URL: `@handle` (com ou sem `youtube.com/`), `youtube.com/channel/UC...` e o ID `UC...` puro. `/c/nome` e `/user/nome` → 422 com mensagem clara.
  - 422: URL inválida ou `max_videos` fora de 1–500. 404: canal não encontrado. 503: falta `YOUTUBE_API_KEY` ou o Redis não responde.
  - A resolução da URL é síncrona (uma chamada `channels.list`, 1 unidade de cota); `parse_channel_ref` é uma função pura.
- **`GET /jobs/{id}`** → `{id, channel, status, max_videos, total, done, failed, pending, error, created_at}`; 404 se não existir; 422 se o id não for um UUID.
- Como o `POST /channels` gasta cota da YouTube Data API e não tem autenticação, a API é só para uso local por enquanto.

## Execução

- `docker-compose.yml` ganha `redis:7-alpine`, na porta **6380** do host (a 6379 pode estar em uso por outro projeto, como a 5432), com healthcheck. Nova variável `REDIS_URL` (padrão `redis://localhost:6380/0`).
- `app/worker/celery_app.py`: app do Celery, as 4 filas e as rotas, `task_acks_late`, `task_ignore_result` (sem result backend; o estado vive no Postgres), `worker_prefetch_multiplier = 1`.
- `scripts/run_workers.py`: sobe os 4 workers como processos `celery -A app.worker.celery_app worker -Q <fila> --pool=solo -n <fila>@<host>` (`CREATE_NEW_PROCESS_GROUP`, para o Ctrl+C do terminal não derrubá-los de imediato). No Ctrl+C, envia `app.control.broadcast("shutdown")` a cada worker (encerramento limpo: termina a tarefa em andamento) e espera até 120 s; depois disso, ou num segundo Ctrl+C, mata o que sobrou com `taskkill /T /F`. O `CTRL_BREAK_EVENT` não serve: no Windows ele mata o worker na hora, no meio da tarefa.
- A API só enfileira (`list_channel.delay`); não importa o modelo de embeddings.

## Configuração

| Variável | Padrão |
|---|---|
| `REDIS_URL` | `redis://localhost:6380/0` |
| `TRANSCRIBE_RATE_LIMIT` | `20/m` |

## Testes

- **Unitários (sem rede, sem banco, sem Redis):** `parse_channel_ref`; cada função de etapa com fakes; a política de retry (opções das tarefas e o `on_failure` marcando `failed`); os endpoints com um serviço de jobs falso (202, 404, 422, 503).
- **Banco (`-m db`):** o pipeline completo em modo *eager* (`task_always_eager`, com `task_eager_propagates` no padrão `False`: com `True`, o `Retry` escapa pelo `.delay()` em vez de ser reexecutado; as tarefas rodam em sequência dentro do teste, sem Redis, e a espera dos retries é ignorada), com provedor e embeddings falsos. Cobre: vídeo `done` ao final e `video_work` apagado; retomada pelo `video_work` (sem novo download); mensagem duplicada (no-op); contagens do job; `jobs.status = 'failed'` quando a listagem falha; vídeo com legenda ausente virando `failed` sem derrubar o job.
- **Real, manual:** Redis + 4 workers + `POST /channels` + `GET /jobs/{id}` até `done`. Registrado em `docs/validacoes.md`.
- A fixture do banco de testes passa a truncar também as tabelas novas.

## Dependências novas

`celery[redis]` (Celery e o cliente `redis`). O roadmap já fixa Celery + Redis; uma fila com retry, backoff, limite de taxa e reentrega à mão não compensa.

## Validação V6 (feita em 01/10/2026, antes do código)

Spike com Celery 5.6.3 e redis-py 6.4.0 no Windows, Redis 7 em Docker na porta 6380 (container descartado depois), registrado em `docs/validacoes.md`:

1. ✅ Um worker `--pool=solo` consome de uma fila do Redis e executa tarefas enfileiradas por outro processo.
2. ✅ `autoretry_for` + `retry_backoff` + `retry_jitter`: uma tarefa que falha 2 vezes passa na 3ª; o `.delay()` de dentro da tarefa, para outra fila, funciona. (Com jitter a espera é sorteada entre 0 e o teto, então pode ser quase nula.)
3. ✅ `rate_limit="30/m"` vale com o pool `solo` (uma tarefa a cada 2 s depois do primeiro par).
4. ✅ `task_always_eager` executa os retries e o `.delay()` encadeado, desde que `task_eager_propagates` fique `False`.
5. ⚠️ **Queda brusca do worker:** depois de um kill no meio da tarefa e de um novo worker, a tarefa não foi reentregue em 20 s; a mensagem ficou em `unacked` (reentrega só após o `visibility_timeout`). Daí a linha na tabela de erros.
6. ⚠️ **Encerramento:** `CTRL_BREAK_EVENT` matou o worker em 0 s, com a tarefa no meio (código `0xC000013A`). Já `app.control.broadcast("shutdown", destination=[...])` fez o encerramento limpo: o worker terminou a tarefa em andamento (10 s depois), saiu com código 0 e deixou o `unacked` vazio.

## Fora do escopo

SSE de progresso (2B); Whisper de verdade (2C); filtro por canal e prompts com o nome do canal em `/ask`, `/search` e no agente; autenticação e limite de uso do `POST /channels`; cancelamento de job; mais de uma tarefa em paralelo por worker; monitoramento (Flower).
