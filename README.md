# Pergunte ao Canal

Um RAG que responde perguntas sobre os vídeos de um canal do YouTube e **cita, em cada afirmação, o vídeo e o momento exato**, com link direto para o trecho (`youtube.com/watch?v=ID&t=752s`).

Canal usado nos testes: **O Investidor Sardinha** (finanças e investimentos, em português).

> **Status:** a Fase 1 (MVP) está implementada e verificada com dados reais: 10 vídeos do canal ingeridos (200 chunks) e perguntas respondidas pelo `/ask` e pelo `/ask/agent`, com as citações conferidas contra o texto das legendas. A geração roda pela API da Anthropic ou, localmente, pela assinatura Claude (ver abaixo). Os resultados e o que ainda falta validar (ingestão de 20 ou mais vídeos e a parte ao vivo do modo `api`) estão em [docs/validacoes.md](docs/validacoes.md). As próximas fases trazem fila com workers (Fase 2) e qualidade medida com avaliação e busca híbrida (Fase 3).

## Como funciona

```
INGESTÃO: scripts/ingest.py (tudo à mão)
  YouTube Data API → youtube.py → tabela videos (upsert)
                                    │ para cada vídeo pending
  legendas → transcript.py → chunking.py → embed.py → tabela chunks
             (os chunks e o status 'done' são gravados na mesma transação)

CONSULTA: POST /ask (LangChain + LangGraph)
  pergunta → graph.py: retrieve → generate → format_answer → resposta + fontes
                          └──(nada relevante)──→ decline

CONSULTA COM AGENTE: POST /ask/agent (LangGraph + SDK oficial, resposta em SSE)
  pergunta → agent.py: agent ⇄ tools (search_transcripts, get_context, list_videos)
                         └──submit_answer──→ format_answer → resposta + fontes
```

- **Ingestão, escrita à mão.**
  - Lista os últimos vídeos longos pela YouTube Data API e baixa as legendas.
  - Agrupa os segmentos em chunks de cerca de 1 minuto, preservando os timestamps: corta em pausas e repete os últimos 12 s no chunk seguinte.
  - Gera os embeddings com o `BAAI/bge-m3` e grava tudo no Postgres + pgvector.
  - Cada vídeo é gravado numa única transação, então rodar de novo nunca duplica nada.
- **Consulta, com LangChain + LangGraph.**
  - Um `BaseRetriever` próprio roda o SQL da busca vetorial.
  - Um grafo do LangGraph recupera os trechos e pede a resposta ao Claude, com as fontes numeradas.
  - Cada citação `[n]` vira `[Título do vídeo, mm:ss](link)`.
  - Se os trechos não cobrem a pergunta, a resposta é uma recusa fixa: nada de inventar.
- **Consulta com agente (`/ask/agent`).**
  - O Claude decide o que buscar: reformula a pergunta, faz uma busca para cada parte de uma comparação, filtra por data ou pede os trechos vizinhos. É o loop de ferramentas dos harnesses de agente (`tool_use` → `tool_result` → ...), explícito num grafo do LangGraph.
  - Toda fonte vista ganha um número `[n]` global; a resposta final continua citada e convertida pelo backend, com a mesma recusa fixa.
  - O progresso sai em tempo real por Server-Sent Events. O `/ask` fixo continua existindo para a Fase 3 comparar as duas estratégias.

As decisões e seus motivos estão na [spec da Fase 1](docs/specs/2026-09-30-fase-1-design.md). Os resultados das validações estão em [docs/validacoes.md](docs/validacoes.md).

## Como rodar

### Pré-requisitos

- Docker Desktop
- [uv](https://docs.astral.sh/uv/), que instala o Python 3.12 sozinho
- Cerca de 3 GB livres para o modelo de embeddings

### 1. Chaves de API

**YouTube Data API v3 (gratuita)**
1. Acesse https://console.cloud.google.com/ e crie um projeto.
2. Em **APIs e serviços → Biblioteca**, ative a **YouTube Data API v3**.
3. Em **APIs e serviços → Credenciais → Criar credenciais → Chave de API**, crie a chave. Recomendado: restrinja a chave à YouTube Data API v3.

**Anthropic (paga)**
1. Acesse https://platform.claude.com, adicione crédito em **Billing** e crie uma chave em **API Keys**.
2. Cada pergunta custa de US$ 0,02 a US$ 0,06 com o Claude Opus 5.5.

### 2. Configuração

```bash
cp .env.example .env   # preencha YOUTUBE_API_KEY e ANTHROPIC_API_KEY
uv sync
```

### 3. Banco

```bash
docker compose up -d --wait
```

### 4. Ingestão

```bash
uv run python -m scripts.ingest --max-videos 20
```

Na primeira execução, o modelo bge-m3 (cerca de 2,3 GB) é baixado. Na CPU, cada vídeo leva de 20 a 60 s. Rodar de novo só processa o que falta, e `--retry-failed` tenta de novo os vídeos que falharam.

Para ver como um vídeo vira chunks, sem gravar nada:

```bash
uv run python -m scripts.preview_chunks VIDEO_ID
```

### 5. API

```bash
uv run uvicorn app.main:app --port 8000
```

```bash
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "Vale a pena investir em CDB?"}'
curl -X POST localhost:8000/search -H "Content-Type: application/json" \
  -d '{"question": "CDB"}'
```

Com o agente, a resposta chega como Server-Sent Events (`-N` desliga o buffer do curl):

```bash
curl -N -X POST localhost:8000/ask/agent -H "Content-Type: application/json"   -d '{"question": "O que ele dizia sobre FIIs em 2023?"}'
```

```
event: tool_call
data: {"name": "search_transcripts", "input": {"query": "FIIs", "published_after": "2023-01-01", "published_before": "2023-12-31"}}

event: tool_result
data: {"name": "search_transcripts", "new_sources": 8, "error": false}

event: answer
data: {"answer": "...", "covered": true, "sources": [...], "disclaimer": "..."}
```

Se a geração falhar (API ou CLI) no meio do caminho, o último evento é `error`. O agente faz no máximo `AGENT_MAX_TURNS` chamadas ao modelo (padrão 6); no modo cli, o limite conta chamadas de ferramenta.

A documentação interativa fica em http://localhost:8000/docs. A resposta do `/ask` tem este formato:

```json
{
  "answer": "... [Título do vídeo, 12:34](https://youtube.com/watch?v=ID&t=752s)",
  "covered": true,
  "sources": [{"video_id": "ID", "title": "...", "published_at": "2024-03-12",
               "start_s": 754.9, "timestamp": "12:34", "url": "..."}],
  "disclaimer": "Conteúdo educativo baseado nos vídeos do canal O Investidor Sardinha. ..."
}
```

Sem a `ANTHROPIC_API_KEY`, o `/ask` e o `/ask/agent` respondem 503 e o `/search` continua funcionando.

### Alternativa: gerar com a assinatura Claude (sem API key, só local)

Com o [Claude Code](https://claude.com/claude-code) instalado e logado na sua conta Pro/Max, o `/ask` e o `/ask/agent` podem gerar as respostas pelo CLI `claude`, consumindo o limite da assinatura em vez de crédito da API:

```bash
npm i -g @anthropic-ai/claude-code   # uma vez
claude                               # faça login uma vez e saia
```

No `.env`, defina `LLM_PROVIDER=cli` (a `ANTHROPIC_API_KEY` não é usada nesse modo) e suba a API normalmente. Os detalhes estão na [spec](docs/specs/2026-10-01-claude-cli-design.md).

- O `/ask/agent` usa as ferramentas pelo servidor MCP em `/mcp/`, montado na própria API. Se você mudar a porta do uvicorn, ajuste `MCP_BASE_URL` (sempre `127.0.0.1` ou `localhost`, com a porta).
- Uma recusa por política do modelo volta do CLI como erro (503 / evento `error`); no modo api é a recusa fixa. Um agente que responde sem chamar nenhuma ferramenta também é tratado como erro (geralmente `MCP_BASE_URL` ou porta errados).
- Rode o uvicorn com um único processo (o padrão): as sessões do agente vivem em memória.
- Se o cliente desconectar no meio do `/ask/agent`, o CLI que já está rodando vai até o fim (ou até `CLAUDE_TIMEOUT`) e ainda consome a assinatura.
- **É só para uso local.** Não use esse modo numa demo pública: os outros usuários estariam consumindo a sua assinatura pessoal.

### Ingestão em fila (Fase 2A)

Além do `scripts/ingest.py` (sequencial, um canal só), a API cria **jobs** de ingestão: o trabalho passa por quatro etapas (listar, transcrever, chunkar, embedar), cada uma com seu worker do Celery, com retry e backoff. Os detalhes estão na [spec](docs/specs/2026-10-01-fase-2a-jobs-design.md).

```powershell
docker compose up -d --wait                  # Postgres e Redis (porta 6380 do host)
uv run python -m scripts.migrate             # uma vez, no banco que já existia (precisa da YOUTUBE_API_KEY)
uv run python -m scripts.run_workers         # num terminal: sobe os 5 workers
uv run uvicorn app.main:app --port 8000      # em outro terminal
```

```powershell
curl -X POST localhost:8000/channels -H "Content-Type: application/json" `
  -d '{\"url\": \"@investidorsardinha\", \"max_videos\": 20}'
curl localhost:8000/jobs/<job_id>
```

- `POST /channels` aceita `@handle`, `youtube.com/@handle`, `youtube.com/channel/UC...` e o ID `UC...`, e responde 202 com o `job_id`. `GET /jobs/{id}` mostra `status` (`queued`, `listing`, `running`, `done` ou `failed`) e as contagens `total`, `done`, `failed` e `pending`.
- Reenviar o mesmo canal não reprocessa o que já está `done`. Um vídeo que parou no meio é retomado da etapa em que estava, sem baixar a legenda de novo. `retry_failed: true` reprocessa também os que falharam (aproveitando a legenda já baixada, se a falha veio depois dela).
- Se a área de apoio (`video_work`) de um vídeo `pending` sumir no meio do caminho, a etapa seguinte só registra um aviso e o job fica em `running`; reenviar o canal resolve.
- Os workers rodam com `--pool=solo` (o Celery não suporta o pool padrão no Windows). O Ctrl+C no `run_workers` encerra com limpeza: cada worker termina a tarefa em andamento. Uma queda brusca de um worker só devolve a tarefa à fila depois de 4 h (prazo longo por causa do Whisper); para recuperar na hora, reenvie o canal.
- O `POST /channels` gasta cota da YouTube Data API e não tem autenticação: use só localmente.

**Vídeos sem legenda (Fase 2C).** Quando o vídeo não tem legenda em português, a etapa `transcribe` o manda para a fila `whisper`, que baixa o áudio com o `yt-dlp` e o transcreve localmente com o `faster-whisper` (modelo `small`, CPU, `int8`). O fluxo fica `transcribe` → `whisper` → `chunk` → `embed`, e a fonte gravada é `whisper`. A fila tem worker próprio (são 5 workers agora) para uma transcrição de minutos não travar as legendas. Vídeos acima de `WHISPER_MAX_DURATION_S` (padrão 5400 s = 90 min) falham com o motivo, sem baixar nada. O modelo (~500 MB) baixa na primeira transcrição, e o log do worker mostra a razão tempo gasto / tempo de áudio de cada vídeo. Se o YouTube bloquear o download do áudio, o vídeo segue o mesmo backoff do bloqueio de legendas. Vídeo indisponível ou com restrição não vai para o Whisper (o download falharia igual). Para desligar: `WHISPER_ENABLED=false`. O `scripts/ingest.py` sequencial também usa o Whisper como fallback (sem o limite de duração). Detalhes na [spec](docs/specs/2026-10-01-fase-2c-whisper-design.md).

Para acompanhar sem ficar consultando, `GET /jobs/<job_id>/events` transmite o progresso por SSE:

```bash
curl -N localhost:8000/jobs/<job_id>/events
```

Eventos: `progress` (`status`, `total`, `done`, `failed`, `pending`, `error`; só quando algo muda), `end` (status final, `done` ou `failed`; o servidor fecha), `timeout` (passou de `JOBS_SSE_MAX_S`, 1 h; reconecte) e `error`. Há um comentário `: keep-alive` a cada 15 s. É stateless: reconectar manda o estado atual. O servidor lê o Postgres por polling (`JOBS_POLL_INTERVAL_S`, 1 s), então os workers não mudam.

### Redes com inspeção de TLS

Em redes corporativas que inspecionam TLS, defina `UV_SYSTEM_CERTS=true` antes de usar o uv. O código já usa os certificados do sistema operacional (`truststore`). Se o download do modelo falhar por certificado, rode com `HF_HUB_DISABLE_XET=1`.

## Testes

```bash
uv run pytest            # unitários (sem rede e sem banco)
uv run pytest -m db      # integração com o Postgres (docker compose up -d --wait)
uv run pytest -m slow    # carrega o bge-m3 de verdade
uv run pytest -m cli     # ponta a ponta com o CLI claude de verdade (consome a assinatura)
uv run pytest -m whisper # baixa o modelo do Whisper e transcreve um áudio curto de verdade
uv run ruff check . && uv run ruff format --check .
```

## Limitações conhecidas

- As legendas automáticas erram números, tickers e siglas (por exemplo, "ita quatro" em vez de ITSA4). A busca híbrida da Fase 3 deve ajudar.
- Os embeddings rodam na CPU e levam de 30 a 60 min para 100 vídeos numa máquina de 4 núcleos.
- O YouTube bloqueia IPs de provedores de nuvem, então a ingestão roda na máquina local.
- Corte em pausa: nos 3 vídeos medidos, 0 cortes caíram em pausas e 62 no máximo de 90 s (ver [V2](docs/validacoes.md)).

## Roadmap

- **Fase 2, backend de verdade:** 2A (jobs e fila com Celery + Redis: `POST /channels`, `GET /jobs/{id}`) implementada; 2B (progresso por SSE) implementada; 2C (Whisper de verdade como fallback de transcrição) implementada.
- **Fase 3, qualidade medida:**
  - dataset de avaliação, com hit@k (tolerância de ±30 s) e MRR;
  - busca híbrida com RRF e reranker;
  - a tabela comparativa no README.
- **Fase 4, diferenciais:** chunking por tópico, perguntas com recorte de data, observabilidade e deploy da demo.
