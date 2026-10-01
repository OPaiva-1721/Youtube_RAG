# Geração pelo CLI `claude` (assinatura Pro/Max), só para uso local

Data: 2026-10-01. Status: implementado (decisões das revisões de código registradas abaixo).

## Motivação

Hoje o `/ask` e o `/ask/agent` exigem `ANTHROPIC_API_KEY`, com cobrança por token. Para rodar o projeto localmente sem custo por pergunta, a geração passa a poder usar o CLI `claude` em modo headless (`claude -p`), autenticado pela assinatura Claude Pro/Max do autor. Consome o limite de uso da assinatura, não crédito da API.

O modo é **só local**. Uma demo pública (Fase 4) faria terceiros consumirem a assinatura pessoal do autor, o que os termos de uso não preveem; por isso o SDK `anthropic` continua sendo o caminho padrão, e o provider é escolhido por variável de ambiente.

Referência de origem: o `_ClaudeCli` de outro projeto do autor (prompt por stdin, `cwd` temporário, ambiente filtrado, kill da árvore de processos no Windows, envelope JSON). Este design adapta essas ideias, com duas diferenças verificadas no `claude --help` (2.1.263):

- `--safe-mode` desliga servidores MCP, então não serve para o agente. O isolamento vem de `--strict-mcp-config`, `--tools ""`, `--setting-sources ""` e `cwd` temporário.
- `--json-schema` existe: a saída estruturada é validada pelo próprio CLI, no lugar do regex `\{.*\}`.

`--bare` foi descartado: nele a autenticação é estritamente por API key (OAuth nunca é lido).

## Configuração

| Variável | Padrão | Descrição |
|---|---|---|
| `LLM_PROVIDER` | `api` | `api` = SDK `anthropic` (comportamento atual); `cli` = CLI `claude` |
| `CLAUDE_CLI` | `claude` | binário ou caminho do CLI |
| `CLAUDE_MODEL` | `""` | vazio = modelo padrão do CLI; senão, passado em `--model` |
| `CLAUDE_TIMEOUT` | `180` | segundos por execução do CLI (o agente faz várias rodadas) |
| `MCP_BASE_URL` | `http://127.0.0.1:8000` | onde o CLI encontra o `/mcp` da própria app |

`AGENT_MAX_TURNS` (já existe) vale para os dois providers.

## Componentes

| Arquivo | Papel |
|---|---|
| `app/rag/claude_cli.py` | `ClaudeCli`: único ponto que inicia o `claude`. Monta o comando, filtra o ambiente, roda num `cwd` temporário, passa o prompt por stdin, mata a árvore no timeout e lê o envelope JSON. |
| `app/rag/generate.py` | `_CliStructuredLLM`: cumpre o protocolo `StructuredLLM` (o mesmo do `_SdkStructuredLLM`) usando o `ClaudeCli` com `--json-schema`. `build_cli_generator(...)`. |
| `app/rag/mcp_server.py` | Servidor MCP (SDK `mcp`, transporte streamable HTTP) montado em `/mcp`. Ferramentas `search_transcripts`, `get_context`, `list_videos`. Registro de sessões de agente por token. |
| `app/rag/agent_cli.py` | Grafo do `/ask/agent` no modo `cli`: `run_cli → format_answer \| decline`. |
| `app/main.py` | `build_deps` escolhe o provider; no modo `cli`, monta o `/mcp`. |

### `ClaudeCli`

Comando base:

```
claude -p --output-format json --system-prompt-file <cwd>/system.txt --setting-sources ""
       --no-session-persistence --tools "" --json-schema <schema> [--model <CLAUDE_MODEL>]
       [--mcp-config <cwd>/mcp.json --strict-mcp-config --allowedTools "mcp__rag__*"]
```

- `--tools ""` sempre: nenhuma ferramenta embutida (Bash, Read...).
- **Com MCP** (agente): mais `--mcp-config <cwd>/mcp.json`, `--strict-mcp-config` e `--allowedTools "mcp__rag__*"`. A config vai como arquivo (`mcp.json` no `cwd` temporário), o que também mantém o token da pergunta fora da linha de comando do processo. Já o `--json-schema` vai inline, com os metacaracteres do `cmd.exe` (`&|<>^%!`) escapados como `\uXXXX` (continua JSON válido).
- **Prompt por stdin e system prompt por arquivo:** no Windows o `claude` é um `.cmd`, e um texto multilinha (ou com `%`) como argumento quebra o parsing do `cmd.exe`. O system prompt vai em `system.txt` dentro do `cwd` temporário (`--system-prompt-file`, que não aparece no `--help` mas funciona; ver V5).
- **`cwd` = diretório temporário vazio:** no diretório do projeto, o CLI leria o `CLAUDE.md` e as configs locais, contaminando a saída.
- **Ambiente filtrado:** remove toda variável que começa com `ANTHROPIC_`, `CLAUDE_CODE_`, `CLAUDE_AGENT_SDK_` ou `MCP_`, e os nomes `CLAUDECODE`, `CLAUDE_PID` e `CLAUDE_EFFORT`. Preserva `CLAUDE_CODE_OAUTH_TOKEN`, `ANTHROPIC_CONFIG_DIR` e `CLAUDE_CONFIG_DIR`. Motivos: (1) a `ANTHROPIC_API_KEY` do `.env` (ou outro provedor) faria o CLI trocar a assinatura por cobrança por token; (2) variáveis de uma sessão pai do Claude Code (quando a API sobe de dentro dele) fariam o filho se anexar a ela ou mudar de comportamento, por exemplo conectando o MCP em segundo plano, e o primeiro turno ficaria sem as ferramentas.
- **Timeout:** `CLAUDE_TIMEOUT`. No Windows, `proc.kill()` só mata o wrapper `.cmd` e o Node continua vivo; por isso `taskkill /T /F /PID <pid>`. Depois do kill, o processo é recolhido com limite de 5 s; se o `taskkill` falhar, cai para `proc.kill()`. Em outros sistemas, `proc.kill()`.
- **Envelope:** `--output-format json` devolve `{"result": ..., "is_error": ..., ...}`. Erro se `is_error`, returncode ≠ 0 ou stdout não for JSON. Com `--json-schema`, o objeto validado vem em `structured_output` (V5).
- **Erros** viram `GenerationUnavailable` (a exceção que os endpoints já tratam). O log inclui o stderr, cortado em 500 caracteres.

### Servidor MCP e sessões

- Montado em `/mcp` no FastAPI só quando `LLM_PROVIDER=cli`.
- As ferramentas reaproveitam as descrições e os `input_schema` de `TOOLS` (menos `submit_answer`) e executam `run_tool`, sem duplicar validação nem SQL.
- **Sessão de agente** (`AgentSession`): token, `SourceRegistry`, contador de chamadas e fila de eventos. Criada pelo endpoint, guardada num dicionário com lock (`AgentSessions`), removida num `finally`.
- O token (`secrets.token_urlsafe(32)`) chega ao CLI no header `X-Ask-Token` do `--mcp-config`. O handler acha a sessão por ele.
- Os handlers rodam em thread (`anyio.to_thread.run_sync`): o bge-m3 e o psycopg são síncronos e não podem travar o event loop, que atende também o stream SSE.
- Cada chamada emite `tool_call` e `tool_result` (com `new_sources`) na fila da sessão.
- **Limite de rodadas:** depois de `AGENT_MAX_TURNS` chamadas, a ferramenta devolve um aviso para responder agora com o que já tem (ou `covered = false`), sem executar.
- Token desconhecido: a ferramenta devolve erro de uso (`isError`), não uma exceção.
- Exceção de infraestrutura dentro de uma ferramenta (ex.: banco fora): é logada, registrada em `session.failure`, e o modelo recebe um texto de erro genérico (nunca o texto cru do banco).

### Grafo do agente no modo `cli`

```
START → run_cli ──covered e citação válida──→ format_answer → END
           └──────────── senão ───────────→ decline → END
```

- `run_cli` cria a sessão, inicia o `ClaudeCli` numa thread e, enquanto o processo vive, esvazia a fila da sessão para o `get_stream_writer` (a cada 0,2 s). No fim, esvazia o resto.
- Se `session.failure` estiver definido, `run_cli` levanta `GenerationUnavailable` (erro, não recusa), mesmo que o modelo tenha respondido.
- A resposta final vem do `--json-schema` (`{covered, answer}`); não há `submit_answer` no MCP.
- "Nada de inventar" continua no código: `covered = false` ou resposta sem citação válida contra o registro levam à recusa fixa.
- O SSE do `/ask/agent` é idêntico ao do modo `api` (`tool_call`, `tool_result`, `answer`, `error`).
- O loop de ferramentas roda dentro do CLI, não no LangGraph. É o custo assumido desta escolha; o loop explícito continua no modo `api`.

## Erros

| Situação | Resultado |
|---|---|
| `claude` fora do PATH na subida | aviso no log; `/ask` e `/ask/agent` respondem 503 citando o CLI |
| CLI deslogado, `is_error`, returncode ≠ 0, stdout não-JSON | `GenerationUnavailable` → 503 no `/ask`, evento `error` no SSE |
| Timeout | kill da árvore → `GenerationUnavailable` |
| Saída fora do schema | `GenerationUnavailable` ("resposta fora do formato") |
| Token desconhecido no `/mcp` | erro de uso na ferramenta; o modelo vê, não quebra |
| Limite de rodadas | aviso na ferramenta; o modelo responde ou recusa |
| `covered` sem citação válida | recusa fixa |
| O CLI responde sem chamar nenhuma ferramenta (MCP inacessível) | `GenerationUnavailable` → evento `error`; log aponta `MCP_BASE_URL` |
| Recusa por política do modelo (modo cli) | chega como `is_error` → 503 / evento `error` (no modo api é a recusa fixa) |
| Falha de infraestrutura numa ferramenta (ex.: banco fora) | erro genérico para o modelo; `GenerationUnavailable` → evento `error` no SSE, mesmo que o modelo responda |
| Cliente desconecta no meio do `/ask/agent` | o stream termina sem travar o event loop (`/ask/agent` é assíncrono); o CLI em andamento vai até o fim ou até `CLAUDE_TIMEOUT` |

## Segurança e limitações

- Uvicorn em `127.0.0.1` (padrão). Token de 32 bytes, válido só durante a pergunta.
- O modo `cli` exige **um único processo** do uvicorn: as sessões vivem em memória.
- Só local. Não usar em deploy público.
- **Execução órfã:** se o cliente desconecta, o CLI já iniciado não é interrompido: roda até terminar ou até `CLAUDE_TIMEOUT`, consumindo a assinatura, e a sessão é removida no fim.
- `MCP_BASE_URL` precisa ser `127.0.0.1` ou `localhost`, com porta explícita: a proteção contra DNS rebinding do SDK `mcp` responde 421 para outro host.

## Validação V5 (feita em 01/10/2026, antes do código)

Spike com um protótipo (servidor MCP lowlevel do SDK `mcp` 2.2.0 montado num FastAPI + CLI 2.1.263 como subprocesso), registrado em `docs/validacoes.md`. As quatro suposições se confirmaram:

1. `claude -p` como subprocesso, com o ambiente filtrado e `--setting-sources ""`, autentica pela assinatura.
2. Com `--json-schema`, em que campo do envelope vem o objeto validado (`structured_output` ou `result`).
3. MCP HTTP com `headers` no `--mcp-config` + `--strict-mcp-config` + `--tools ""` + `--allowedTools "mcp__rag__*"` chama as ferramentas no `-p` sem pedir permissão.
4. `--json-schema` funciona junto com ferramentas MCP na mesma execução.

Resultados: (1) sim; (2) `structured_output` (o `result` traz o mesmo JSON como texto); (3) sim, o header chega ao handler e não há pedido de permissão; (4) sim. Extra: mesmo sem o filtro de ambiente e com uma `ANTHROPIC_API_KEY` falsa, o CLI usou a assinatura; o filtro fica por precaução (uma chave real aprovada na config do CLI pode se comportar diferente). `--system-prompt-file` aceitou texto multilinha com `%`.

## Testes

- **Proteção da assinatura:** fixture autouse `_no_real_claude_cli` em `tests/conftest.py` substitui o `subprocess.Popen` de `app.rag.claude_cli` por uma função que falha o teste. Testes que usam o runner injetam um processo falso.
- **Unitários:** comando e flags, filtro de ambiente, envelope (ok, `is_error`, returncode, JSON inválido), timeout com kill da árvore (`taskkill` falso); `_CliStructuredLLM`; ferramentas MCP via cliente em memória do SDK `mcp` com store falso (numeração estável, eventos, token desconhecido, limite); grafo `agent_cli` com runner falso (ordem do SSE, `format_answer`, recusas, limpeza da sessão em erro); API (503 sem binário, escolha do provider).
- **Integração opt-in:** marcador `cli`, fora do `addopts` padrão. `uv run pytest -m cli` faz uma pergunta real ao `/ask` e ao `/ask/agent` sobre o banco de testes com chunks fixos. Consome a assinatura.

## Dependência nova

`mcp` (SDK oficial do Model Context Protocol em Python): implementa o protocolo e o transporte streamable HTTP. Escrever o JSON-RPC e o transporte à mão não compensa.

## Fora do escopo

Deploy com o modo `cli`, vários processos do uvicorn, streaming de tokens da resposta, troca de provider em tempo de execução, cancelar o CLI quando o cliente desconecta.
