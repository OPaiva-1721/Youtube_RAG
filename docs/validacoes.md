# Validações da Fase 1

Resultados das validações da seção 10 da [spec](specs/2026-09-30-fase-1-design.md).

| # | Pergunta | Status | Resultado e decisão |
|---|---|---|---|
| V1 | O `ChatAnthropic` segue as regras do Opus 5.5? | Parte offline feita em 30/09/2026 | O `ChatAnthropic` (langchain-anthropic 1.7.5) injeta um campo `thinking` no payload, que o Opus 5.5 recusa — a checagem offline capturou isso antes de qualquer chamada real. Ativado o plano B da spec: `build_claude_generator` chama o SDK oficial `anthropic` diretamente (`client.beta.messages.create`), mantendo `output_config.effort`, a saída `json_schema`, a beta `server-side-fallback-2026-07-01` via `extra_body` e nenhum parâmetro de amostragem. `8 passed`. Parte ao vivo pendente até existir `ANTHROPIC_API_KEY` (tarefa 15). |
| V2 | Com que frequência o corte em pausa acontece na legenda automática? | Feita em 30/09/2026 | Vídeos `01glnuBawPk` (944 segmentos, 26 chunks), `1HNWCxq6z7c` (850 segmentos, 22 chunks), `4qjWkDOQ0G8` (732 segmentos, 17 chunks): 0 pausas ≥ 1,0 s nos três; cortes: 0 por pausa, 62 no máximo, 3 no fim. Decisão: confirma a previsão da spec — a legenda automática deste canal não tem gaps reais entre segmentos (as linhas se sobrepõem em rolagem contínua), então o corte cai sempre no máximo de 90 s. Nada muda na Fase 1; um sinal alternativo de pausa (ex.: análise prosódica ou pontuação) fica como experimento da Fase 3, medido pela avaliação. |
| V3 | Quais legendas os vídeos do canal têm? | Feita em 30/09/2026 | Os mesmos 3 vídeos só têm legenda automática em `pt` (nenhum manual, nenhum `pt-BR`). `PORTUGUESE = ("pt-BR", "pt")` já cobre `pt`; nenhum ajuste necessário no `YouTubeCaptionsProvider`. |
| V4 | O download do bge-m3 passa pela rede corporativa? | Feita em 30/09/2026 | Download direto pela rede corporativa funcionou de primeira, sem `HF_HUB_DISABLE_XET=1` nem o plano B (pasta local): `uv run pytest -m slow -v` baixou o modelo e rodou os 2 testes em 2m48s, `2 passed`. Único efeito colateral: aviso de que o cache do Hugging Face não usa symlinks no Windows sem o Modo de Desenvolvedor (cosmético; só ocupa mais disco, sem afetar o funcionamento). |
| V5 | O CLI `claude -p` serve para a geração local (spec [claude-cli](specs/2026-10-01-claude-cli-design.md))? | Feita em 01/10/2026 | Protótipo: servidor MCP lowlevel (SDK `mcp` 2.2.0, streamable HTTP stateless) montado num FastAPI + CLI 2.1.263 como subprocesso, com `cwd` temporário e ambiente filtrado. (1) Autentica pela assinatura. (2) Com `--json-schema`, o objeto validado vem em `structured_output` (o `result` traz o mesmo JSON como texto). (3) O header `X-Ask-Token` do `--mcp-config` chega ao handler; com `--strict-mcp-config`, `--tools ""` e `--allowedTools "mcp__rag__*"` a ferramenta é chamada sem pedido de permissão. (4) `--json-schema` funciona junto com as ferramentas MCP. Extras: `--system-prompt-file` (fora do `--help`) aceita texto multilinha com `%`; mesmo com uma `ANTHROPIC_API_KEY` falsa no ambiente, o CLI usou a assinatura, mas o filtro de ambiente fica por precaução. `--safe-mode` não serve (desliga MCP) e `--bare` também não (só API key). |

## Bateria completa (tarefa 15)

Feita em 30/09/2026: `ruff format --check .` e `ruff check .` limpos; `uv run pytest -v` → `96 passed, 23 deselected`; `uv run pytest -m db -v` → `21 passed, 98 deselected`; `uv run pytest -m slow -v` → `2 passed, 117 deselected`. 0 falhas em qualquer suíte.

Modo cli (01/10/2026, branch `feat/claude-cli`): `ruff format --check .` e `ruff check .` limpos; `uv run pytest -q` → `181 passed, 29 deselected`; `uv run pytest -m db -q` → `25 passed`; `uv run pytest -m cli -v` (CLI `claude` 2.1.263 de verdade, assinatura) → `2 passed` em 19 s: o `/ask` respondeu com citação do chunk de teste e o `/ask/agent` chamou as ferramentas pelo `/mcp/` e respondeu `covered = true`.

## Verificações com dados reais

- **Ingestão real: feita em 01/10/2026.** `uv run python -m scripts.ingest --max-videos 10`: 10 concluídos, 0 com falha, 200 chunks (13 a 30 por vídeo, 17 a 41 s por vídeo na CPU), todos com legenda automática. Vídeos de 20/09 a 30/09/2026. Segunda execução: "0 concluídos, 0 com falha, 10 já processados" em 3 s, sem carregar o modelo; 0 pares `(video_id, chunk_index)` duplicados. No primeiro uso, o `sentence-transformers` baixou o bge-m3 em dois formatos (`pytorch_model.bin` e `model.safetensors`, ~4,5 GB); ficam em cache. Pendente: `--max-videos 20`.
- **Perguntas reais: feitas em 01/10/2026, no modo `LLM_PROVIDER=cli`** (CLI `claude` 2.1.286, `CLAUDE_MODEL=claude-opus-5-5`; a 2.1.263 recusava esse modelo com "version 2.1.280 or newer is required" — o erro virou 503/evento `error`, como projetado).

  | Pergunta | `/ask` | `/ask/agent` |
  |---|---|---|
  | O que é renda fixa? | `covered`, 6 fontes, 3 vídeos | `covered`, 11 fontes citadas de 20 vistas; 4 buscas + 1 `get_context` |
  | Vale a pena investir em ações para receber dividendos? | **recusa** | `covered`, 15 fontes; 6 buscas (o limite) |
  | O que o canal fala sobre fundos imobiliários? | `covered`, 2 fontes (1 vídeo) | — |
  | Qual a melhor receita de bolo de chocolate? (fora do tema) | recusa fixa | — |
  | O que aconteceu com OIBR3? (ticker) | `covered`, 4 fontes | `covered`, 5 fontes; 2 buscas |

  Observações:
  - **Dividendos:** a busca não falhou — o top-8 do `/search` trouxe 5 chunks que mencionam dividendos (todos do vídeo "Comprei TODAS as ações da moda"). O pipeline, com uma busca só pela pergunta crua, julgou que não cobriam a pergunta; o agente reformulou (viver de dividendos, dividend yield, tributação…) e respondeu com contraexemplos (Banco do Brasil x Petrobras). Primeiro dado concreto para a comparação pipeline x agente da Fase 3.
  - **Ticker:** só `OIBR3` aparece escrito nas legendas destes 10 vídeos; a busca vetorial achou os trechos mesmo assim (o vídeo fala da Oi pelo nome). Tickers falados por extenso continuam o caso que a busca híbrida da Fase 3 deve cobrir.
  - **Citações conferidas no texto dos chunks:** as duas citações que pareciam divergir entre os modos na pergunta de renda fixa (06:29 e 20:45 para "pré-fixado e IPCA+ valorizaram na marcação a mercado") estão corretas — o trecho de 20:45 diz isso literalmente. Os números 14,72% → 13,86%, 13,75% e 8,45% estão nos trechos. A legenda automática traz "PCA mais" (IPCA+), "CELIC" e "préfixado"; o modelo normalizou ao responder.
  - A data aparece nas fontes (`sources[].published_at`) e, quando há divergência temporal, no texto ("Num vídeo de 21/09/2026"); não aparece dentro de cada link `[Título, mm:ss]`.
  - **V1 ao vivo continua pendente:** estas perguntas usaram o CLI, não o SDK `anthropic`; a parte ao vivo da V1 só fecha com `ANTHROPIC_API_KEY`.
