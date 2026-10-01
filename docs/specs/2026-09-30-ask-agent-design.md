# /ask/agent — o /ask com um agente que decide o que buscar

Data: 2026-09-30. Status: aprovado (seção de componentes revisada com o autor; o resto decidido na implementação e registrado aqui).

## Motivação

O `/ask` atual é um pipeline fixo: uma busca com a pergunta crua, uma chamada ao Claude, formatação. Perguntas compostas ("CDB ou LCI?"), com recorte de data ("o que ele dizia em 2023?") ou que precisam do trecho vizinho ficam mal atendidas por uma busca só.

O modo agente aplica o loop de ferramentas que harnesses como o Claude Code usam sobre a mesma `POST /v1/messages`: o modelo pede ferramentas (`tool_use`), o backend executa e devolve `tool_result`, e o ciclo se repete até o modelo encerrar. Aqui o loop é explícito num grafo do LangGraph, com as nossas ferramentas sobre o nosso SQL.

O pipeline continua no `/ask`. As duas estratégias convivem para a Fase 3 comparar hit@k, custo e latência.

## Componentes

| Arquivo | Papel |
|---|---|
| `app/rag/retrieve.py` | `search_chunks(...)` com filtro opcional de data; o `PgVectorRetriever` passa a usá-lo. Metadata ganha `chunk_index`. |
| `app/rag/agent_tools.py` | Schemas das ferramentas, `SourceRegistry`, `PgAgentStore` (SQL) e `run_tool` (valida a entrada e executa). |
| `app/rag/agent.py` | Prompt do agente, `ClaudeAgentLLM` (SDK oficial) e o grafo `agent ↔ tools → format_answer / decline`. |
| `app/main.py` | `POST /ask/agent` com resposta em SSE. |

### Ferramentas

- `search_transcripts(query, k?, published_after?, published_before?)`: busca vetorial top-k (k padrão 8, máximo 20). As datas filtram por `videos.published_at`.
- `get_context(source, before?, after?)`: chunks vizinhos (`chunk_index ± n`, padrão 1, máximo 3) da fonte `[source]`, que já precisa estar no registro.
- `list_videos(title_contains?, published_after?, published_before?)`: título, data e duração dos vídeos ingeridos (até 50). Não gera fontes citáveis: só orienta as próximas buscas.
- `submit_answer(covered, answer)`: ferramenta terminal, com `strict: true`. Encerra o loop.

As entradas são validadas com pydantic no backend. Entrada inválida ou fonte inexistente vira `tool_result` com `is_error: true`, e o modelo pode corrigir na rodada seguinte.

### Registro de fontes

Todo chunk devolvido por `search_transcripts` ou `get_context` entra no `SourceRegistry` e ganha um número global `[n]`, estável durante a conversa (o mesmo `chunk_id` mantém o número). O modelo vê cada fonte no mesmo formato do pipeline (`[n] "Título" (publicado em dd/mm/aaaa), trecho mm:ss–mm:ss`). A resposta final é convertida por `render_answer` usando o registro: título, data e timestamp continuam vindo do banco.

## Fluxo

```
START → agent ──tool_use──→ tools ──→ agent ...
          │                   └─(submit_answer)─→ format_answer / decline → END
          └─(end_turn sem submit_answer, refusal)─→ decline
```

- O histórico guarda o `response.content` completo de cada rodada (inclui os blocos de thinking e de fallback), sem editar nada: o Opus 5.5 invalida o raciocínio anterior se o histórico for alterado.
- Vários `tool_use` na mesma rodada são executados em ordem e voltam todos numa única mensagem `user`.
- **Limite de rodadas** (`AGENT_MAX_TURNS`, padrão 6). O Opus 5.5 recusa `tool_choice` forçado (400), então, na última rodada, a mensagem com os `tool_result` leva também um texto pedindo `submit_answer` imediatamente. Se o modelo ainda assim não encerrar, a resposta é a recusa fixa.
- **"Nada de inventar" continua no código:** `covered = false`, resposta sem citação válida, `end_turn` sem `submit_answer` ou `stop_reason = refusal` levam à recusa fixa (`DECLINE_TEXT`).

## Chamada à API

- `client.beta.messages.create` com `claude-opus-5-5` (configurável), `output_config.effort`, `max_tokens=16000` e fallback do lado do servidor (`fallbacks="default"`, beta `server-side-fallback-2026-07-01`), como na geração atual.
- **Cache:** `cache_control={"type": "ephemeral"}` no topo da requisição (cache automático no último bloco). Cada rodada relê do cache o prefixo da anterior (ferramentas + system + histórico). O mínimo cacheável no Opus 5.5 é de 512 tokens. O uso (`cache_read_input_tokens`) é logado por rodada para conferir.

## SSE

`POST /ask/agent {question}` responde `text/event-stream`. Os eventos saem do `graph.stream(..., stream_mode="custom")`:

| Evento | Dados |
|---|---|
| `tool_call` | `{"name", "input"}` |
| `tool_result` | `{"name", "new_sources", "error"}` |
| `answer` | `AskResponse` (o mesmo JSON do `/ask`) |
| `error` | `{"detail"}`, quando a API da Anthropic falha no meio do loop |

Sem `ANTHROPIC_API_KEY`, o endpoint responde 503 antes de abrir o stream. Depois de aberto, o status já é 200, então falhas viram o evento `error`.

## Testes

- Unitários (sem rede e sem banco): grafo com LLM e store falsos (loop, registro, limite de rodadas, recusas, erro de ferramenta), validação das ferramentas e o SSE pela API.
- Integração (`-m db`): `search_chunks` com filtro de data e o SQL do `PgAgentStore`.

## Fora do escopo

Streaming de tokens da resposta, histórico entre perguntas (chat), compactação e subagentes.
