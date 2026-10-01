# RAG de Vídeos — "Pergunte ao Canal"

Projeto de portfólio: um sistema de RAG que responde perguntas sobre os vídeos de um canal do YouTube, **citando o vídeo e o timestamp exato** (link `youtube.com/watch?v=ID&t=754s`).

- **Canal de teste:** O Investidor Sardinha (finanças e investimentos, em português).
- **Público-alvo do portfólio:** recrutadores de vagas de **backend + IA**. O diferencial do projeto é o backend (pipeline de ingestão robusto) e a **qualidade medida** (avaliação com números), não o frontend.
- **Design detalhado da Fase 1:** [docs/specs/2026-09-30-fase-1-design.md](docs/specs/2026-09-30-fase-1-design.md). Em caso de conflito com este arquivo, vale a spec.

## Modo de trabalho

- O autor está aprendendo com o projeto. **Explique as decisões não óbvias** (em comentários curtos ou no resumo da tarefa), sem código "mágico".
- Trabalhe **por fase**, na ordem do roadmap. Não adiante fases sem pedido.
- Mudanças pequenas e revisáveis; um commit por passo lógico, mensagens em português.
- **Núcleo à mão; LangChain + LangGraph na consulta.** Ingestão (listagem, transcrição, chunking com timestamps, SQL, idempotência) e avaliação são escritas à mão: é o diferencial do projeto. Na consulta, use as interfaces do LangChain (`Embeddings`, um `BaseRetriever` próprio sobre o nosso SQL) e orquestre o `/ask` com LangGraph. Não use loaders, text splitters nem vector stores do LangChain: eles perdem os timestamps e impõem o schema deles. Não use LlamaIndex. **A geração usa o SDK oficial `anthropic` diretamente, não `ChatAnthropic`:** o `ChatAnthropic` (langchain-anthropic) injeta um campo `thinking` que o Opus 5.5 recusa (validação V1, ver [docs/validacoes.md](docs/validacoes.md)).
- **Modo cli:** nunca passe variáveis ANTHROPIC_* ao subprocesso do CLI (tirariam a assinatura), e nenhum teste comum pode iniciar o CLI de verdade (fixture _no_real_claude_cli); os testes reais ficam no marcador cli (uv run pytest -m cli).
- **Fila (Fase 2):** as mensagens do Celery levam só ids; o que uma etapa produz fica em video_work, para o retry não repetir as anteriores. Os testes do Celery usam o modo eager com task_eager_propagates False; nenhum teste comum sobe Redis ou worker.
- Antes de adicionar uma dependência nova, justifique.

## Stack

| Camada | Escolha |
|---|---|
| Linguagem | Python 3.12 |
| API | FastAPI |
| Banco | Postgres 16 + pgvector (imagem `pgvector/pgvector:pg16`) |
| Busca lexical | Full-text do Postgres (`tsvector`, config `portuguese`) |
| Embeddings | `BAAI/bge-m3` local via `sentence-transformers` (1024 dim, multilíngue), exposto como `HuggingFaceEmbeddings` (`langchain-huggingface`) |
| Geração | Claude via o SDK oficial `anthropic` (`client.beta.messages.create`); modelo configurável, padrão `claude-opus-5-5`; com `LLM_PROVIDER=cli`, pelo CLI `claude -p` (assinatura Pro/Max, só local) |
| Orquestração da consulta | LangGraph |
| Interfaces de RAG | `langchain-core` (`Document`, `BaseRetriever`, `Embeddings`) |
| Listagem de vídeos | YouTube Data API v3 (`google-api-python-client`) |
| Transcrição | `youtube-transcript-api` (legendas) → fallback `faster-whisper` local (CPU, `small`/`int8`), áudio baixado com `yt-dlp` (Fase 2C, fila `whisper` própria) |
| Fila (Fase 2) | Redis + Celery (Fase 2A: workers --pool=solo no Windows) |
| Infra | Docker Compose (Postgres na porta 5433 e Redis na 6380 do host; a app e os workers rodam local via uv) |

## Estrutura do repositório

```
RAG/                          # raiz do repositório
├── CLAUDE.md
├── README.md
├── docker-compose.yml        # Fase 1: só o Postgres
├── pyproject.toml, uv.lock
├── .env.example              # chaves, DATABASE_URL e parâmetros (ver a spec)
├── db/
│   ├── schema.sql
│   └── create_test_db.sql    # banco vazio rag_test para os testes
├── docs/specs/               # designs aprovados
├── app/
│   ├── main.py               # FastAPI: /ask, /ask/agent, /search, /health
│   ├── config.py
│   ├── db.py                 # pool de conexões
│   ├── sse.py                # formato dos eventos SSE
│   ├── ingest/
│   │   ├── youtube.py        # listar últimos N vídeos + metadados
│   │   ├── transcript.py     # TranscriptProvider (legenda → fallback Whisper)
│   │   ├── whisper.py        # WhisperProvider: yt-dlp (áudio) + faster-whisper
│   │   ├── chunking.py       # agrupar segmentos em chunks
│   │   ├── pipeline.py       # loop por vídeo + transação
│   │   ├── channels.py       # URL do canal → ID, resolução pela API
│   │   ├── jobs.py           # SQL dos jobs e progresso calculado
│   │   ├── events.py         # progresso do job como eventos SSE (polling)
│   │   ├── stages.py         # as etapas (listar, transcrever, whisper, chunkar, embedar)
│   │   └── service.py        # serviço de jobs usado pela API
│   ├── worker/
│   │   ├── celery_app.py     # app do Celery, filas, configuração
│   │   └── tasks.py          # uma tarefa por etapa + política de retry
│   └── rag/
│       ├── embed.py
│       ├── retrieve.py       # BaseRetriever sobre o nosso SQL
│       ├── generate.py
│       ├── citations.py      # [n] → [Título, mm:ss](link)
│       ├── graph.py          # LangGraph do /ask
│       ├── agent_tools.py    # ferramentas do agente + registro global de fontes
│       ├── agent.py          # LangGraph do /ask/agent (loop de tool_use, SSE)
│       ├── claude_cli.py     # único ponto que inicia o CLI claude (modo cli)
│       ├── mcp_server.py     # ferramentas do agente via MCP para o CLI (modo cli)
│       └── agent_cli.py      # LangGraph do /ask/agent no modo cli
├── scripts/
│   ├── ingest.py             # Fase 1: pipeline sequencial, sem fila
│   ├── preview_chunks.py     # inspecionar os chunks de um vídeo
│   ├── migrate.py            # migração da Fase 2A
│   └── run_workers.py        # sobe os 4 workers
├── eval/
│   ├── dataset.jsonl         # perguntas + vídeo/timestamp esperado
│   └── run_eval.py
└── tests/
```

## Banco de dados

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE videos (
  id                TEXT PRIMARY KEY,               -- videoId do YouTube
  title             TEXT NOT NULL,
  published_at      TIMESTAMPTZ NOT NULL,
  duration_s        INT,
  status            TEXT NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'done', 'failed')),
  error             TEXT,                           -- motivo da falha quando status = 'failed'
  transcript_source TEXT
                    CHECK (transcript_source IN ('manual', 'auto', 'whisper')),
  updated_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE chunks (
  id          BIGSERIAL PRIMARY KEY,
  video_id    TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
  chunk_index INT  NOT NULL,                        -- ordem do chunk dentro do vídeo
  start_s     REAL NOT NULL,
  end_s       REAL NOT NULL,
  text        TEXT NOT NULL,
  embedding   vector(1024) NOT NULL,
  tsv         tsvector GENERATED ALWAYS AS (to_tsvector('portuguese', text)) STORED,
  UNIQUE (video_id, chunk_index)                    -- o banco também recusa chunk duplicado
);

CREATE INDEX ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX ON chunks USING gin (tsv);
```

## Especificações do pipeline

### Listagem de vídeos (`ingest/youtube.py`)
- A playlist de uploads de um canal tem o ID do canal com o prefixo `UC` trocado por `UU`. Ela vem do mais novo para o mais antigo.
- Pagine `playlistItems.list` (50 por página) até atingir `max_videos` (parâmetro, padrão 100).
- Busque metadados com `videos.list(part="snippet,contentDetails")`: título, data e duração.
- **Descarte Shorts e vídeos muito curtos** (duração ≤ 180 s). Considere também excluir lives, se atrapalharem.
- **Ingestão incremental:** vídeos que já existem em `videos` com `status = 'done'` não são reprocessados.

### Transcrição (`ingest/transcript.py`)
- Interface `TranscriptProvider` com o método `fetch(video_id) -> list[Segment]`.
- Implementações: `YouTubeCaptionsProvider` (preferir legenda manual em pt; senão, a automática em pt; sem legenda utilizável levanta `NoCaptions`) e `WhisperProvider` (`app/ingest/whisper.py`).
- Um provider composto tenta as implementações em ordem (fallback).
- `Segment = {start: float, end: float, text: str}`, em segundos.
- As legendas automáticas erram números, tickers e siglas (ex.: "ita quatro" em vez de ITSA4). Na Fase 1, só registre os casos; a normalização fica para depois.

### Chunking (`ingest/chunking.py`)
Agrupe os segmentos (2–5 s cada) em chunks, **preservando os timestamps**:
- `chunk.start` = `start` do primeiro segmento; `chunk.end` = `end` do último.
- **Tamanho-alvo** de 60 s e **máximo** de 90 s.
- Ao passar do alvo, **corte numa pausa** (intervalo ≥ 1,0 s entre segmentos); ao atingir o máximo, corte de qualquer jeito.
- **Overlap de 12 s:** o próximo chunk começa com os segmentos dos últimos 12 s do anterior, para que respostas na fronteira não se percam.
- Todos os parâmetros são configuráveis, porque serão comparados na avaliação.

### Link de citação
`https://youtube.com/watch?v={video_id}&t={max(0, int(start) - 2)}s` (2 s antes, para não começar no meio da palavra).

### Script de ingestão (`scripts/ingest.py`, Fase 1)
1. Listar os últimos N vídeos e fazer upsert em `videos`.
2. Para cada vídeo `pending`: transcrição → chunking → embeddings em lote → insert em `chunks`.
3. **Idempotência:** o insert dos chunks de um vídeo e a mudança de status para `done` acontecem **na mesma transação**. Em caso de falha, faça rollback e marque `failed` com o motivo (ex.: sem legenda). Rodar o script duas vezes nunca duplica chunks.
4. Log do progresso (`[12/100] VIDEO_ID: 34 chunks`).

### Geração (`rag/generate.py`)
- O prompt recebe os top-k chunks com o título, a **data do vídeo** e o timestamp.
- A resposta **cita todas as afirmações**. O modelo cita pelo número da fonte (`[n]`), e o backend converte em `[título do vídeo, mm:ss](link)`. O título e o timestamp vêm do banco, nunca do modelo.
- Se os chunks não cobrirem a pergunta, o modelo sinaliza `covered = false` e o backend responde com um texto fixo dizendo que o canal não trata do assunto. Nada de inventar.
- Como é conteúdo de investimentos: **sempre mostre a data** das fontes e inclua um aviso fixo de que o conteúdo não é recomendação de investimento e pode estar desatualizado.

## Roadmap

### Fase 1 — MVP (implementada e verificada com dados reais em 01/10/2026; ver [docs/validacoes.md](docs/validacoes.md))
- [x] `docker-compose.yml` + `db/schema.sql` + `.env.example`
- [x] `youtube.py`: listar os últimos N vídeos com filtro de Shorts
- [x] `transcript.py`: provider de legendas (Whisper pode ficar como stub)
- [x] `chunking.py` + testes unitários (timestamps, overlap, corte em pausa) + `scripts/preview_chunks.py`
- [x] `embed.py` com bge-m3
- [x] `scripts/ingest.py` idempotente
- [x] `retrieve.py`: busca vetorial top-k + endpoint `POST /search` (sem LLM)
- [x] `generate.py` + `graph.py` (LangGraph) + endpoint `POST /ask {question}` → resposta + fontes com link
- [x] README com instruções para rodar
- [x] Extra: `POST /ask/agent`, agente com ferramentas e SSE ([spec](docs/specs/2026-09-30-ask-agent-design.md))
- [x] Extra: modo LLM_PROVIDER=cli, geração local pela assinatura via CLI claude + MCP ([spec](docs/specs/2026-10-01-claude-cli-design.md))

### Fase 2 — Backend de verdade
- [x] 2A: `POST /channels {url, max_videos}` cria um job; Redis + Celery com um worker por etapa (listar, transcrever, chunkar, embedar), retry e backoff ([spec](docs/specs/2026-10-01-fase-2a-jobs-design.md))
- [x] 2B: progresso de jobs em tempo real via SSE, `GET /jobs/{id}/events` (`142/300 vídeos processados`) ([spec](docs/specs/2026-10-01-fase-2b-sse-design.md))
- [x] 2C: fallback real para Whisper (`faster-whisper` local + `yt-dlp`, fila `whisper` própria) ([spec](docs/specs/2026-10-01-fase-2c-whisper-design.md))

### Fase 3 — Qualidade medida
- `eval/dataset.jsonl` com 50–100 perguntas: `{question, video_id, timestamp_s}`.
- Métrica principal: **hit@k com tolerância de ±30 s**, ou seja, algum chunk do top-k é do vídeo certo e cobre o timestamp esperado com ±30 s de folga. Métricas secundárias: MRR e fidelidade da resposta (LLM-as-judge).
- Busca híbrida: vetor + `ts_rank`, combinados com Reciprocal Rank Fusion. Tickers e siglas (ITSA4, CDB, LCI) devem melhorar com BM25.
- Reranker (bge-reranker-v2-m3).
- Citação precisa: apontar para o segmento dentro do chunk mais parecido com a pergunta.
- **Tabela comparativa no README** (configuração × métricas): overlap 0/12/30 s, vetor vs. híbrido, com e sem reranker.

### Fase 4 — Diferenciais
- Chunking por tópico (quebra quando a similaridade entre frases consecutivas cai).
- Perguntas com recorte temporal ("como a visão sobre X mudou entre 2022 e 2025"): filtro por `published_at` e síntese entre vídeos.
- Observabilidade: log por query com os chunks recuperados, latência e custo.
- Deploy da demo + GIF no README.

## Convenções

- Type hints em tudo; `ruff` para lint e formatação; `pytest` para testes.
- Configuração via variáveis de ambiente (`pydantic-settings`); nenhum segredo no código.
- SQL com `psycopg` (v3), queries parametrizadas, sem ORM na Fase 1.
- Identificadores em inglês; comentários, logs e README em português.
- Os pontos de entrada (`app/main.py`, `scripts/*.py`) chamam `truststore.inject_into_ssl()` antes de criar clientes HTTP, para usar os certificados do sistema operacional (necessário em redes com inspeção de TLS).
