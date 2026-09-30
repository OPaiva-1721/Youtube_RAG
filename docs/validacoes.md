# Validações da Fase 1

Resultados das validações da seção 10 da [spec](specs/2026-09-30-fase-1-design.md).

| # | Pergunta | Status | Resultado e decisão |
|---|---|---|---|
| V1 | O `ChatAnthropic` segue as regras do Opus 5.5? | Parte offline feita em 30/09/2026 | O `ChatAnthropic` (langchain-anthropic 1.7.5) injeta um campo `thinking` no payload, que o Opus 5.5 recusa — a checagem offline capturou isso antes de qualquer chamada real. Ativado o plano B da spec: `build_claude_generator` chama o SDK oficial `anthropic` diretamente (`client.beta.messages.create`), mantendo `output_config.effort`, a saída `json_schema`, a beta `server-side-fallback-2026-07-01` via `extra_body` e nenhum parâmetro de amostragem. `8 passed`. Parte ao vivo pendente até existir `ANTHROPIC_API_KEY` (tarefa 15). |
| V2 | Com que frequência o corte em pausa acontece na legenda automática? | Feita em 30/09/2026 | Vídeos `01glnuBawPk` (944 segmentos, 26 chunks), `1HNWCxq6z7c` (850 segmentos, 22 chunks), `4qjWkDOQ0G8` (732 segmentos, 17 chunks): 0 pausas ≥ 1,0 s nos três; cortes: 0 por pausa, 62 no máximo, 3 no fim. Decisão: confirma a previsão da spec — a legenda automática deste canal não tem gaps reais entre segmentos (as linhas se sobrepõem em rolagem contínua), então o corte cai sempre no máximo de 90 s. Nada muda na Fase 1; um sinal alternativo de pausa (ex.: análise prosódica ou pontuação) fica como experimento da Fase 3, medido pela avaliação. |
| V3 | Quais legendas os vídeos do canal têm? | Feita em 30/09/2026 | Os mesmos 3 vídeos só têm legenda automática em `pt` (nenhum manual, nenhum `pt-BR`). `PORTUGUESE = ("pt-BR", "pt")` já cobre `pt`; nenhum ajuste necessário no `YouTubeCaptionsProvider`. |
| V4 | O download do bge-m3 passa pela rede corporativa? | Feita em 30/09/2026 | Download direto pela rede corporativa funcionou de primeira, sem `HF_HUB_DISABLE_XET=1` nem o plano B (pasta local): `uv run pytest -m slow -v` baixou o modelo e rodou os 2 testes em 2m48s, `2 passed`. Único efeito colateral: aviso de que o cache do Hugging Face não usa symlinks no Windows sem o Modo de Desenvolvedor (cosmético; só ocupa mais disco, sem afetar o funcionamento). |

## Verificações com dados reais

- **Ingestão real (tarefa 9): pendente.** `YOUTUBE_API_KEY` ainda não está no `.env`. Assim que a chave existir, rodar `docker compose up -d --wait` e `uv run python -m scripts.ingest --max-videos 10` duas vezes (a segunda deve dar "0 concluídos ... já processados") e registrar aqui a data, os status finais e o total de chunks. Retomada na tarefa 15.
