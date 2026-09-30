# Pergunte ao Canal

Um RAG que responde perguntas sobre os vídeos de um canal do YouTube e **cita, em cada afirmação, o vídeo e o momento exato**, com link direto para o trecho (`youtube.com/watch?v=ID&t=752s`).

Canal usado nos testes: **O Investidor Sardinha** (finanças e investimentos, em português).

> **Status:** a Fase 1 (MVP) está implementada e com toda a suíte de testes passando (unitários, integração com Postgres e o carregamento real do bge-m3). A verificação com dados reais (ingestão de vídeos de verdade e perguntas ao vivo pelo `/ask`) está pendente porque as chaves de API ainda não foram criadas neste ambiente — ver [docs/validacoes.md](docs/validacoes.md). As próximas fases trazem fila com workers (Fase 2) e qualidade medida com avaliação e busca híbrida (Fase 3).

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

Sem a `ANTHROPIC_API_KEY`, o `/ask` responde 503 e o `/search` continua funcionando.

### Redes com inspeção de TLS

Em redes corporativas que inspecionam TLS, defina `UV_SYSTEM_CERTS=true` antes de usar o uv. O código já usa os certificados do sistema operacional (`truststore`). Se o download do modelo falhar por certificado, rode com `HF_HUB_DISABLE_XET=1`.

## Testes

```bash
uv run pytest            # unitários (sem rede e sem banco)
uv run pytest -m db      # integração com o Postgres (docker compose up -d --wait)
uv run pytest -m slow    # carrega o bge-m3 de verdade
uv run ruff check . && uv run ruff format --check .
```

## Limitações conhecidas

- As legendas automáticas erram números, tickers e siglas (por exemplo, "ita quatro" em vez de ITSA4). A busca híbrida da Fase 3 deve ajudar.
- Os embeddings rodam na CPU e levam de 30 a 60 min para 100 vídeos numa máquina de 4 núcleos.
- O YouTube bloqueia IPs de provedores de nuvem, então a ingestão roda na máquina local.
- Corte em pausa: nos 3 vídeos medidos, 0 cortes caíram em pausas e 62 no máximo de 90 s (ver [V2](docs/validacoes.md)).

## Roadmap

- **Fase 2, backend de verdade:** `POST /channels`, fila com Redis + Celery, status via SSE e Whisper de verdade.
- **Fase 3, qualidade medida:**
  - dataset de avaliação, com hit@k (tolerância de ±30 s) e MRR;
  - busca híbrida com RRF e reranker;
  - a tabela comparativa no README.
- **Fase 4, diferenciais:** chunking por tópico, perguntas com recorte de data, observabilidade e deploy da demo.
