<a id="english"></a>

**English** | [Русский](#russian)

# Drug LLM 3.0 — RAG Assistant for Antidepressants

Drug LLM 3.0 is a continuation of **Drug LLM 2.0**. It is a RAG chat for
questions about antidepressants: answers are built from
**retrieved evidence**, not from the model's memory: vector fragments of drug
leaflets (**Qdrant**) plus a typed knowledge graph of drug–ingredient–effect
relations (**Neo4j**). If the retrieved context is not enough, the assistant
either says so or falls back to a web search with an explicit source block.

The LLM runs through an **OpenAI-compatible API** — OpenRouter with
`nvidia/nemotron-3.5-super-vl:free` is the default setup (`LLM_NEMOTRON=True`).
Groq and any custom OpenAI-compatible endpoint (for example DeepSeek) are
supported as alternatives via `LLM_NEMOTRON=False` and the `LLM_PROVIDER`
variables in `.env`, with no code changes. Embeddings stay local.

The project uses **three models**:

- `intfloat/multilingual-e5-large` — local RAG embeddings only: it turns
  chunks and questions into vectors for Qdrant and does not generate text (CPU);
- `nvidia/nemotron-3.5-super-vl:free` via OpenRouter — all LLM roles of chat
  and RAG: `main`, `extract`, `grader` (`#1 extract_query`, `#4 generate`,
  `#5 grade`, `#9 generate_web`);
- `gemini-3.5-flash-lite` via Google AI Studio — eval judge of a different
  family, limited to 3 requests/min (`EVAL_JUDGE_MIN_INTERVAL=21`).

> ⚠️ **Not a substitute for a doctor.** For severe depression or suicidal
> thoughts, contact emergency services. The assistant is designed to redirect
> to professional help and to avoid unsupported medical claims.

---

## What's new in 3.0 (continuation of 2.0)

- **Moved to remote LLM models.** The local Ollama runtime was replaced with
  OpenAI-compatible APIs: OpenRouter + Nemotron
  (`nvidia/nemotron-3.5-super-vl:free`) is the default for all chat and RAG
  roles (`#1 extract`, `#4 generate`, `#5 grade`, `#9 web`, `LLM_NEMOTRON=True`);
  Groq and a custom endpoint (e.g. DeepSeek) are supported as alternatives.
  Switching is a single flag or `LLM_PROVIDER` in `.env`; RAG embeddings
  (`intfloat/multilingual-e5-large`) remain local.
- **MCP server for third-party clients.** The FastAPI app exposes a standard
  Streamable HTTP MCP endpoint at `/mcp` with two tools: `rag_search`
  (retrieved context as text) and `ask_assistant` (full pipeline answer). Any
  MCP client can connect — directly over Streamable HTTP (Cursor, Windsurf,
  etc.), via the `mcp-remote` stdio bridge (Claude Desktop and other
  stdio-only clients), or through a local Zoo Code / Roo Code config; see the
  tutorial above.
- **Evaluation suite: LLM as judge, golden tests, Phoenix tracing.** The
  project includes a golden dataset (`eval/golden.jsonl`), an LLM judge of a
  different model family, code metrics (branch, verdict, citations, format and
  more), reference run reports in `docs/eval/`, and Phoenix traces for every
  turn (nodes `#1–#9`, grader verdict, search query, tokens). Phoenix runs
  permanently; eval is started manually.

---

## What's new in 2.0

- **LangGraph instead of LangChain chains.** A turn is now an explicit state
  machine (`#0–#10`) with declared nodes and routes. `langchain-openai`
  is the API client; orchestration is handled by LangGraph.
- **Tavily web search.** When the draft is incomplete, `#7` searches the web
  and `#9` builds an answer from the retrieved pages. Purchase questions are
  routed to a pharmacy search.
- **LLM grader in the pipeline.** `#5` uses the LLM as a grader: it checks
  the draft against the same chunks the generator saw and returns `ok`,
  `incomplete`, or `hallucination`.
- **Dynamic RAG scenarios.** The route depends on the question and the
  verdict: vector + graph, graph-only, web fallback, or a safe refusal.
  There is no single fixed chain anymore.

---

## Features

- **Hybrid RAG** — vector search over leaflet chunks + graph traversal over
  typed relations (`TREATS`, `CAUSES`, `INTERACTS_WITH`, `CONTAINS`).
- **Grounded answers** — every answer is generated from retrieved chunks;
  the grader (`#5`) checks the draft for hallucinations and incomplete coverage.
- **Safe fallback** — if the draft is incomplete, the pipeline goes to web
  search (`#7`) and then to a web-grounded answer (`#9`). If nothing is found,
  the user gets an honest “no answer” message instead of an invention.
- **Purchase questions** — “where to buy” is routed to the web branch with a
  pharmacy query; addresses are checked against the retrieved web context.
- **Streaming UI** — the final web-generation branch (`#9`, which is not
  graded) streams tokens into the browser as they arrive; other answers are
  sent in word-safe chunks. While the model is thinking, a horizontal
  pendulum indicator is shown.
- **Hybrid deployment** — Qdrant, Neo4j and embeddings run locally; only LLM
  requests leave the host and go to the configured API provider.
- **MCP server for third-party clients** — Streamable HTTP endpoint at `/mcp`
  with `rag_search` and `ask_assistant`, compatible with external MCP clients.
- **Evaluation and tracing** — golden dataset, LLM-as-judge, code metrics and
  Phoenix tracing of every pipeline turn.
- **Docker bootstrap** — the graph and vector databases are downloaded
  automatically from Hugging Face on first start.

---

## Tech stack

| Layer | Technology | Role |
|---|---|---|
| LLM | OpenRouter / `nvidia/nemotron-3.5-super-vl:free` (OpenAI-compatible API) | all chat and RAG roles: query extraction, generation, grading, web answers; JSON mode, streaming |
| Eval judge | Google AI Studio / `gemini-3.5-flash-lite` | faithfulness, relevance, completeness (≤3 requests/min) |
| Orchestration | [LangGraph](https://langchain-ai.github.io/langgraph/) | the `#0–#10` turn graph |
| LLM client | `langchain-openai` | prompts, JSON mode, streaming |
| Vector search | [Qdrant](https://qdrant.tech) | leaflet chunks and embeddings |
| Knowledge graph | [Neo4j](https://neo4j.com) | typed drug relations |
| Embeddings | `intfloat/multilingual-e5-large` (local, CPU) | RAG embeddings only: indexing and queries |
| Backend | [FastAPI](https://fastapi.tiangolo.com) | HTTP/WebSocket, UI, streaming |
| Frontend | Jinja2 + vanilla JS + `marked` | chat and embeddable widget |

Python 3.12 · Docker Compose · CPU-friendly by default.

---

## Architecture

One turn is a LangGraph state machine:

```mermaid
flowchart TD
    A["#0 intake"] --> B["#1 extract"]
    B -->|entities| C["#2 retrieve"]
    B -->|no entities| D["#3 context"]
    C --> D
    D --> E["#4 generate"]
    E --> F["#5 grade"]
    F -->|ok| G["#10 stream"]
    F -->|hallucination| H["#6 fixed reply"]
    H --> G
    F -->|incomplete| I["#7 web search"]
    I -->|no results| J["#8 no answer"]
    J --> G
    I -->|web context| K["#9 generate web"]
    K --> G
```

- `#1` extracts entities and relation types from the question.
- `#2` retrieves chunks from Qdrant and expands them through Neo4j.
- `#3` stores the turn in the dialogue context and freezes a snapshot.
- `#4` writes a draft from the retrieved chunks.
- `#5` grades the draft: `ok`, `hallucination`, or `incomplete`.
- `#7` searches the web when the draft is incomplete.
- `#9` writes the final answer from web context plus the draft.
- `#10` sends the finished text to the browser in chunks.

A visual version is in [`New circuit.drawio.xml`](New%20circuit.drawio.xml)
and [`assets/images/circuit.png`](assets/images/circuit.png). The textual
description is in [`New circuit langgraph.md`](New%20circuit%20langgraph.md).

---

## Interfaces

| Interface | URL | Purpose |
|---|---|---|
| Standalone chat | `http://127.0.0.1:8000/ui_lg` | full-page chat with dialogue memory |
| Widget | `http://127.0.0.1:8000/widget` | compact embeddable version |
| WebSocket | `ws://127.0.0.1:8000/ws_lg` | text protocol used by both UIs |
| MCP | `http://YOUR_DOMAIN:8000/mcp` | tools for MCP clients (Zoo Code, Roo Code, …) |
| Nginx (`--profile full`) | `http://127.0.0.1/` (`NGINX_PORT`, default `80`) | reverse proxy to `app:8000`: UI, `/ws_lg`, `/mcp` |

### Embed the widget

```html
<iframe src="http://YOUR_DOMAIN:8000/widget"
        style="position: fixed; right: 20px; bottom: 20px;
               width: 380px; height: 600px; border: none;
               border-radius: 12px; box-shadow: 0 4px 20px rgba(0,0,0,0.15);">
</iframe>
```

### MCP server

The MCP server is mounted into the same FastAPI process at `/mcp`
(Streamable HTTP), so it shares the embedding model and the LLM slots with the
chat. Two tools are exposed:

- `rag_search` — the same context that would be sent to the LLM, but as ready
  text: numbered instruction chunks with document and section names. If the
  question has no entities, it returns a single sentence saying that nothing
  was found.
- `ask_assistant` — a full pipeline answer: RAG, graph, optional web search or
  a refusal. The reply may be mixed.

Both tools return plain text only, without JSON or metadata. The server runs in
stateless mode: it keeps no sessions, so an application restart or a stale
`Mcp-Session-Id` does not cause `Session not found`.

### Tutorial: connect a third-party MCP client

The server speaks standard **Streamable HTTP**, so any MCP client can use it;
no project-local files are required.

#### 1. Start the server and check the endpoint

Start FastAPI on the host (or with the Docker `full` profile) so the client can
reach port `8000`:

```bash
uvicorn LLM_app.main:app --host 127.0.0.1 --port 8000
```

- Endpoint: `http://YOUR_DOMAIN:8000/mcp` (Streamable HTTP); replace
  `YOUR_DOMAIN` with the server host — `127.0.0.1` for a local run or your
  server domain
- Tools: `rag_search`, `ask_assistant`
- Auth: if `MCP_API_KEY` is set in `.env`, every request must send the header
  `X-API-Key: <MCP_API_KEY>`; if it is empty, no header is needed
- Host check: localhost/`127.0.0.1` with or without a port are allowed by
  default; behind nginx on a domain, set `MCP_ALLOWED_HOSTS` to your domain(s)
  (comma-separated) and `MCP_ALLOWED_ORIGINS` if a browser client is used,
  otherwise MCP answers `421 Invalid Host header`
- If `MCP_PATH` was changed in `.env`, use that path instead of `/mcp`

#### 2. Add the server to the client

**Option A — client supports Streamable HTTP directly (Cursor, Windsurf,
etc.).** Add a remote/HTTP MCP server in the client's MCP config. Example for
Cursor (`.cursor/mcp.json`):

```json
{
  "mcpServers": {
    "drug-llm": {
      "url": "http://YOUR_DOMAIN:8000/mcp",
      "headers": {
        "X-API-Key": "<your-MCP_API_KEY>"
      }
    }
  }
}
```

Field names depend on the client: some expect `"type": "streamable-http"` or
`"type": "http"` or `"transport": "streamable-http"`. If the client has a
remote-MCP UI, choose “Streamable HTTP” and paste the URL and header. Omit
`headers` when `MCP_API_KEY` is empty.

**Option B — client supports only stdio servers (older Claude Desktop and
similar).** Bridge HTTP to stdio with
[`mcp-remote`](https://www.npmjs.com/package/mcp-remote) (requires Node.js
18+). Add to the client config, for example Claude Desktop
(`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "drug-llm": {
      "command": "npx",
      "args": [
        "-y",
        "mcp-remote",
        "http://YOUR_DOMAIN:8000/mcp",
        "--header",
        "X-API-Key: <your-MCP_API_KEY>"
      ]
    }
  }
}
```

If `MCP_API_KEY` is empty, remove the `--header` argument (and the key line
above). Restart the client after editing its config.

**Option C — Zoo Code / Roo Code.** Create a local `.roo/mcp.json` (the
`.roo/` directory is ignored by git and is not shipped with the repository):

```json
{
  "mcpServers": {
    "drug-llm": {
      "type": "streamable-http",
      "url": "http://YOUR_DOMAIN:8000/mcp",
      "headers": {
        "X-API-Key": "<your-MCP_API_KEY>"
      },
      "alwaysAllow": ["rag_search", "ask_assistant"],
      "timeout": 3600
    }
  }
}
```

`timeout` is raised because RAG + web + grading can take minutes; omit
`headers` if `MCP_API_KEY` is empty.

#### 3. Verify the connection

After restarting the client, check that the server exposes both tools and ask:
“Какие побочные эффекты у сертралина?” — the model should call
`ask_assistant` and return the text. Ask “Покажи источники по венлафаксину” to
trigger `rag_search`. The text returned by the tools is ready for the user; do
not wrap it in JSON or add extra fields.

If the client cannot connect:

- `401 unauthorized` — `MCP_API_KEY` is set on the server but missing or wrong
  in the `X-API-Key` header on the client.
- `Connection refused` — the app is not running or port `8000` is blocked.
- Client runs in Docker on Linux — use `host.docker.internal` as the host
  instead of `YOUR_DOMAIN`.
- Timeout — raise the client's MCP tool timeout (RAG + web may take minutes).

---

## Screenshots

### Full-page chat

![Chat: Alventa overview and alcohol interaction](assets/images/chat.png)
![Chat: Alventa and beer, pharmacy and doctor search in Minsk](assets/images/chat0.png)
![Chat: depression and treatment](assets/images/chat2.png)
![Chat: buying sertraline in Minsk](assets/images/chat4.png)
![Chat: safety and reviews](assets/images/chat5.png)
![Chat: web search — real patient reviews](assets/images/chat6.png)

### Embeddable widget

![Widget: sertraline](assets/images/chat1.png)
![Widget: sertraline and wine](assets/images/chat3.png)

### MCP server in Zoo Code

![MCP tool ask_assistant in Zoo Code: sertraline side effects](assets/images/mcp-server.png)
![MCP tool rag_search in Zoo Code: venlafaxine contraindications](assets/images/mcp-server1.png)

### Phoenix tracing and evaluation

![Phoenix: drug-llm-eval traces and latency](assets/images/phoenix.png)

### LangGraph pipeline

![LangGraph pipeline diagram](assets/images/circuit.png)

### Knowledge graph

![Graph: symptom relations](assets/images/graph.png)
![Graph: psychiatric terms and drug relations](assets/images/graph1.png)
![Graph: cluster view](assets/images/graph3.png)
![Graph: Neo4j Browser nodes and relationships](assets/images/graph4.png)

### Vector search

![Vector clusters by drug](assets/images/vector.png)
![Vector clusters by section](assets/images/vector1.png)

---

## Requirements

- Docker Engine 24+ / Docker Desktop with Compose v2
- API keys: `OPENROUTER_API_KEY` for the default OpenRouter / Nemotron setup;
  `EVAL_JUDGE_API_KEY` for the Gemini eval judge (optional with `--no-judge`)
- RAM: 8 GB minimum, 16 GB recommended
- Disk: ~2 GB for databases + ~2 GB for the embedding model cache
- Free ports: `80` (nginx in the `full` profile), `8000`, `6333`, `6334`, `7474`, `7687`

---

## Quick start

### 1. Clone

```bash
git clone https://github.com/OlegChausov/Drug_LLM_3.0.git
cd Drug_LLM_3.0
```

### 2. Create `.env`

```bash
cp .env.example .env      # Windows: copy .env.example .env
```

At minimum, check:

- `NEO4J_PASSWORD` — at least 8 characters, Latin letters/digits/`_` only
  (no `$`, quotes or spaces).
- `OPENROUTER_API_KEY` — API key for the default OpenRouter / Nemotron setup.
- `EVAL_JUDGE_API_KEY` — optional; key for the Gemini eval judge (without it
  run eval with `--no-judge`).
- `LLM_API_KEY` / `GROQ_API_KEY` — only if you set `LLM_NEMOTRON=False` and
  switch to `custom` / `groq`.
- `TAVILY_API_KEY` — optional; without it the web branch is disabled.
- `HF_TOKEN` — optional for the public dataset.

The file must be **UTF-8 without BOM** with **LF** line endings. If you edit it
in Notepad and save as CRLF, a `\r` can end up in the Neo4j password.

### 3. Start the stack

```bash
docker compose up -d
```

This starts `storage-init` (one-off database download), `qdrant`, `neo4j` and
`phoenix`. The first storage download is ~740 MB and is skipped on later starts
while `storage/.ready` exists.

Track progress:

```bash
docker compose logs -f storage-init
```

### 4. Run the app on the host

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
uvicorn LLM_app.main:app --host 127.0.0.1 --port 8000
```

The first request downloads the embedding model (~2 GB) into the Hugging Face
cache. This is expected.

### 5. Open

- Chat: <http://127.0.0.1:8000/ui_lg>
- Widget: <http://127.0.0.1:8000/widget>

### Full Docker mode

To run the FastAPI app in Docker as well:

```bash
docker compose --profile full up -d --build
```

The container receives the same `.env` as the host; Qdrant and Neo4j addresses
are overridden to the Compose service names automatically. On the first run of
the `full` or `eval` profile, the `hf-init` service downloads the embedding
model (~2 GB) into the `hf_cache` volume once: RAG opens it with
`local_files_only=True`, so an empty cache would fail in Docker.

The `full` profile also starts `nginx` — a reverse proxy in front of the app
(`nginx/nginx.conf`). It listens on `NGINX_PORT` (default `80`) bound to
`NGINX_BIND` (default `127.0.0.1`; set `0.0.0.0` to expose it to the network)
and proxies UI, WebSocket `/ws_lg` and MCP `/mcp` to `app:8000` with WebSocket
upgrade, no response buffering and long timeouts for streaming answers. The app
itself stays on `127.0.0.1:8000`; through nginx open <http://127.0.0.1/ui_lg>.

### Phoenix and eval

Phoenix collects traces for every turn: the question, nodes #1–#9, grader
verdict, search query, chunks and LLM tokens. UI: <http://127.0.0.1:6006>.
The port is published on localhost only. Phoenix 21+ enables authentication in
Docker by default; locally it is disabled (`PHOENIX_ENABLE_AUTH=false`) because
the UI is not exposed to the network.

Eval is a manual one-shot container (there is no scheduler):

```bash
# full golden set with the LLM judge
docker compose --profile eval run --rm eval python -m eval

# quick pass without the judge
docker compose --profile eval run --rm eval python -m eval --limit 5 --no-judge

# resume an interrupted run
docker compose --profile eval run --rm eval python -m eval --resume --run-id <id>
```

Report: `eval/results/report-<run_id>.md`, summary: `summary-<run_id>.json`.
Code metrics (branch, verdict, `missing`, format, citations) are computed
without an LLM; the judge adds `faithfulness / relevance / completeness`.
The judge receives RAG chunks and web sources with separate limits
(`EVAL_JUDGE_CONTEXT_MAX_CHARS` and `EVAL_JUDGE_WEB_CONTEXT_MAX_CHARS`);
otherwise long chunks push the web context out and web answers get f=0.
`--resume` continues the run: failed generation cases are started again, and
cases whose judge call failed are re-scored. To recompute the judge entirely,
delete `eval/results/judge-<run_id>.jsonl` and run the same `--run-id --resume`.
In Docker, `EVAL_GENERATOR_MODEL` is an API model id: with `LLM_NEMOTRON=True`
it defaults to `LLM_NEMOTRON_MODEL`; otherwise it defaults to `GROQ_MODEL`,
`OPENROUTER_MODEL` or `LLM_MODEL` depending on `LLM_PROVIDER`.

---

## Demo walkthrough

A 5–10 minute script that stays inside the free API quotas.

### 1. Start the stack

```bash
docker compose up -d            # qdrant, neo4j, phoenix + HF storage download
.venv\Scripts\python.exe -m uvicorn LLM_app.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000/ui_lg>.

### 2. Show an answer and its path

Ask something like "What are the side effects of sertraline?", then open the
`turn` trace in Phoenix (<http://127.0.0.1:6006>, project `drug-llm`):

| span | what to look at |
|---|---|
| `node.extract` | `ner.entities` — what the model pulled out of the question |
| `node.retrieve` | `rag.chunks`, `rag.documents` — what Qdrant and the graph returned |
| `node.generate` | `answer.chars` — answer length |
| `node.grade` | `grader.verdict`, `grader.search_query` — why it went (or did not go) to the web |
| LLM spans | prompt, answer, `llm.input_tokens` / `llm.output_tokens` |

HTTP spans (`GET /ui_lg`, static files) are disabled
(`PHOENIX_INSTRUMENT_HTTP=0`). FastAPI 0.143's built-in telemetry is disabled
as well (`FastAPI(..., telemetry={"tracing": False})` in `LLM_app/main.py`):
otherwise it adds `WS /ws_lg`, `fastapi.endpoint` and `fastapi.dependencies`
spans of its own. The project keeps meaningful traces only.

### 3. Show eval

```bash
python -m eval --limit 5
```

Five cases ≈ 15 LLM calls and ~3–4 minutes: the judge is throttled by
`EVAL_JUDGE_MIN_INTERVAL=21` s to stay inside the Google free tier
(3 requests/min). Eval traces go to a separate `drug-llm-eval` project, so
live traffic and eval never mix in the dashboard.

What the report `eval/results/report-<run_id>.md` contains:

| metric | meaning |
|---|---|
| `branch` | actual route (`ok` / `web` / `unverified` / `failed`) matches the expected one |
| `verdict` | grader verdict vs expected (`ok` / `incomplete` / `hallucination`) |
| `answer.nonempty` | `ok/web/unverified` turns produced non-empty text |
| `web.citation` | the web answer cites a URL that was actually in the sources |
| `missing.terms` | expected terms made it into the web search query |
| `faithfulness / relevance / completeness` | LLM judge scores (0–1), different model family |

A full run (15 cases, ~45–50 calls) with its numbers is committed under
[`docs/eval/`](docs/eval/README.md), so it can be shown without spending quota.

### 4. When something breaks

```bash
python -m eval --no-judge            # code metrics only, no external API
python -m eval --resume --run-id <id> # continue an interrupted run
python -m unittest discover -s tests  # metric tests, no network
```

---

## Configuration

The main variables are documented in `.env.example`. The most important ones:

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `custom` | `openrouter`, `groq` or `custom` — selects the API provider when `LLM_NEMOTRON=False` |
| `LLM_NEMOTRON` | `True` | `True` — all chat and RAG LLM roles (`main`, `extract`, `grader`; steps `#1/#4/#5/#9`) are forced to the free Nemotron on OpenRouter (`LLM_NEMOTRON_MODEL`), ignoring `LLM_PROVIDER`/`LLM_MODEL*`; `False` — normal `LLM_PROVIDER` mode |
| `OPENROUTER_API_KEY` | — | API key for the default OpenRouter / Nemotron setup |
| `LLM_API_BASE_URL` / `LLM_API_KEY` | — | endpoint and key when `LLM_NEMOTRON=False` + `LLM_PROVIDER=custom` (e.g. DeepSeek) |
| `LLM_MODEL` | `deepseek-v4-pro` | model for all roles when `custom`; `extract`/`grader` inherit it (`LLM_MODEL_EXTRACT` / `LLM_MODEL_GRADER` are optional overrides) |
| `OPENROUTER_MODEL` | `nvidia/nemotron-3.5-super-vl:free` | API model for the default Nemotron setup and `LLM_PROVIDER=openrouter` |
| `OPENROUTER_EXTRA_BODY` | `{"reasoning": {"enabled": false}}` | extra OpenRouter request body; disables Nemotron reasoning for all roles (`main`, `extract`, `grader`) so answers are faster |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | API model when `LLM_PROVIDER=groq` |
| `LLM_API_PREDICT_MULTIPLIER` | `6` | multiplies the fallback token limit: reasoning models spend it on thinking |
| `LLM_API_MAX_TOKENS` / `_EXTRACT` / `_GRADER` | `2048` / `1024` / `512` | explicit per-role token limits for `custom` (override the multiplier) |
| `OPENROUTER_MAX_TOKENS` / `_EXTRACT` / `_GRADER` | `4096` / `4000` / `2500` | same for OpenRouter |
| `GROQ_MAX_TOKENS` / `_EXTRACT` / `_GRADER` | `2048` / `1024` / `512` | same for Groq |
| `LLM_API_EXTRA_BODY_*` | see `.env.example` | optional provider-specific JSON fields for `custom` (e.g. DeepSeek thinking mode) |
| `EVAL_JUDGE_MODEL` | `gemini-3.5-flash-lite` | eval judge model (Google AI Studio, different family) |
| `EVAL_JUDGE_MIN_INTERVAL` | `21` | pause between judge calls, seconds (free tier: 3 requests/min) |
| `LLM_API_FORCE_IPV4` | `1` | force IPv4 for API HTTP transport (avoids IPv6 timeout under VPN) |
| `LLM_MAX_CONCURRENT` | `2` | how many LLM calls may run at once |
| `LLM_REQUESTS_CONCURRENT` | `4` | how many whole requests are served at once |
| `QDRANT_URL` / `QDRANT_COLLECTION` | `http://127.0.0.1:6333` / `drugs` | vector database |
| `NEO4J_URI` / `NEO4J_USER` / `NEO4J_PASSWORD` | `bolt://127.0.0.1:7687` / `neo4j` / — | graph database |
| `EMBED_MODEL_NAME` | `intfloat/multilingual-e5-large` | local embedding model |
| `TOP_K_CHUNKS` | `6` | vector fragments per question |
| `MAX_GRAPH_EDGES` | `40` | cap on graph relations in the prompt |
| `TAVILY_API_KEY` | empty | web search for the fallback branch |
| `HF_REPO_ID` | `OlegChausov/drug-llm-storage` | dataset with the databases |
| `DEEP_SEEK_API_KEY` | empty | ETL only; not needed at runtime |

### Models and LLM provider

The project uses three models:

| Model | Where it runs | Role |
|---|---|---|
| `intfloat/multilingual-e5-large` | local, CPU | RAG embeddings only: queries and indexing (not an LLM) |
| `nvidia/nemotron-3.5-super-vl:free` | OpenRouter (`OPENROUTER_*`), OpenAI-compatible API | all chat and RAG LLM roles (`main`, `extract`, `grader`): `#1 extract`, `#4 generate`, `#5 grade`, `#9 web` |
| `gemini-3.5-flash-lite` | Google AI Studio (`EVAL_JUDGE_*`) | eval judge of a different family, 3 requests/min |

All chat and RAG LLM roles (`main`, `extract`, `grader`) use one
OpenAI-compatible API. By default `LLM_NEMOTRON=True`: the provider and all
role models are forced to OpenRouter with `LLM_NEMOTRON_MODEL`
(`nvidia/nemotron-3.5-super-vl:free`), the endpoint and key come from
`OPENROUTER_*`, and `LLM_API_EXTRA_BODY*` fields are ignored. Reasoning is
disabled for all Nemotron roles via
`OPENROUTER_EXTRA_BODY={"reasoning": {"enabled": false}}`: a live turn no
longer spends 6–12 seconds per call on hidden thinking, so answers arrive in a
few seconds. A per-role override can be set with `OPENROUTER_EXTRA_BODY_<ROLE>`.
`LLM_NEMOTRON=False` returns to the normal `LLM_PROVIDER` setup:

```env
LLM_NEMOTRON=False
LLM_PROVIDER=custom      # or openrouter, groq
```

| provider | quota | when to pick it |
|---|---|---|
| `openrouter` | free models: 20 requests/min; 50 requests/day per account on the free tier, 1000 requests/day after a one-time top-up of $10+ (resets 00:00 UTC; `:free` calls do not spend credits) | the default setup: Nemotron for chat and RAG via `LLM_NEMOTRON=True` |
| `custom` | depends on the provider; DeepSeek is paid | fallback without the free-model daily cap (e.g. DeepSeek) |
| `groq` | RPM/TPM limits, no shared daily counter | if signup goes through: demo and eval do not take quota from each other |

For `custom` set `LLM_API_BASE_URL` (for example `https://api.deepseek.com/v1`),
`LLM_API_KEY` and `LLM_MODEL` (one model for all roles; `LLM_MODEL_EXTRACT` /
`LLM_MODEL_GRADER` are optional per-role overrides). Nothing is tied to
DeepSeek: switching provider is a three-line change. For `groq` the key comes
from `GROQ_API_KEY`
(<https://console.groq.com/keys>) and the model from `GROQ_MODEL`. For
`openrouter` use `OPENROUTER_API_KEY` (or `openrouter_api_key`) and
`OPENROUTER_MODEL`. RAG embeddings stay local, and `rag.py`, the graph and the
prompts are unchanged. If the model does not accept `response_format=json_object`,
set `LLM_API_JSON_MODE=0`. An explicit `python -m eval --generator-model ...`
wins over `LLM_NEMOTRON`.

The eval judge is configured separately and must be of a different family than
the generator: `gemini-3.5-flash-lite` via Google AI Studio
(`EVAL_JUDGE_API_URL=https://generativelanguage.googleapis.com/v1beta/openai/chat/completions`,
key in `EVAL_JUDGE_API_KEY`; needs a VPN locally, not on EC2). The free tier
allows about 3 requests/min, hence `EVAL_JUDGE_MIN_INTERVAL=21` s. Any other
OpenAI-compatible endpoint also works, for example OpenRouter
(`z-ai/glm-5.3:free`, no VPN; if the URL contains `openrouter.ai` and
`EVAL_JUDGE_API_KEY` is empty, `OPENROUTER_API_KEY` is used). On `429` the
judge retries with backoff (`EVAL_JUDGE_MAX_RETRIES`, `EVAL_JUDGE_RETRY_BACKOFF`)
and checks API availability before the judge stage starts.

---

## Data

The ready-to-use Qdrant collection and Neo4j database are published as a
Hugging Face dataset:

<https://huggingface.co/datasets/OlegChausov/drug-llm-storage>

`storage-init` downloads them into `./storage`. The folder is not tracked in
git. To force a re-download, remove `storage/.ready` and run:

```bash
docker compose down
docker compose run --rm storage-init
docker compose up -d
```

### ETL

The graph-building pipeline (`Data_making/`) is **local-only** and is not part
of this repository. It uses DeepSeek for entity/relation extraction and writes
`canonical_nodes.json` + `edges.json`, which are then loaded into Neo4j. The
runtime app does not import anything from `Data_making/`.

---

## Project structure

```text
LLM_app/
  main.py              # FastAPI app and static mounting
  config.py            # project paths and Jinja2 templates
  llm.py               # ChatOpenAI instances, concurrency slots
  routers/
    ui_lg.py           # /ui_lg and /widget
    ws_lg.py           # /ws_lg WebSocket: reader + worker
  templates/
    index_lg.html      # full-page chat
    widget.html        # embeddable widget
  langgraph/
    intake.py          # #0 question intake and 0.5 s merge window
    rag.py             # #1 extract_query, #2 retrieve
    context.py         # #3 dialogue journal
    generate.py        # #4 generate, #9 generate_web
    grader.py          # #5 grade
    web_search.py      # #7 Tavily search and formatting
    stream.py          # #10 word-safe chunking
    graph.py           # LangGraph nodes and routes
    turn.py            # run_turn: graph + commit + reply
    message.py         # Chunk / UserMessage / AssistantMessage
  mcp_server/
    server.py          # MCP app, /mcp mount, API-key check
    tools.py           # rag_search, ask_assistant
static/                # CSS, JS, logo
assets/images/         # screenshots and the architecture image
docs/eval/             # reference eval run: report and summary
tests/                 # unittest: eval code metrics and judge answer parsing
.github/workflows/     # CI (tests + image build) and GHCR publishing
nginx/nginx.conf       # reverse proxy in front of the app (full profile)
Dockerfile
docker-compose.yml     # storage-init + hf-init + qdrant + neo4j + phoenix (+ app/nginx/eval profiles)
requirements.txt
```

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `env file .env not found` | run `cp .env.example .env` |
| `NEO4J_PASSWORD must be set in .env` | password is empty/missing |
| `storage-init` exited with an error | no internet or HF rate limit — set `HF_TOKEN`, then `docker compose run --rm storage-init` |
| `app` cannot start, `neo4j` unhealthy | wrong password or an older Neo4j image than the data format — check `NEO4J_VERSION` |
| `API error` / 401 / 429 | check the active provider variables (`LLM_API_KEY` or `OPENROUTER_API_KEY` / `GROQ_API_KEY`, model id, quota) |
| Slow first answer | the embedding model (~2 GB) is being downloaded |
| Port already in use | change `PHOENIX_PORT`, `QDRANT_HTTP_PORT`, `NEO4J_HTTP_PORT`, etc. in `.env` |
| Web answers without a pharmacy list | the page did not contain a list; the assistant returns a source link instead of inventing addresses |

---

## License

Code is released under the [MIT License](LICENSE).

Drug leaflet texts and the published database snapshot may have their own
terms; check the Hugging Face dataset card before redistributing them.

---

<a id="russian"></a>

[English](#english) | **Русский**

# Drug LLM 3.0 — RAG-помощник по антидепрессантам

Drug LLM 3.0 — продолжение версии **Drug LLM 2.0**. Это RAG-чат для вопросов
об антидепрессантах: ответы строятся не по
«памяти» модели, а по **найденным источникам**: фрагментам инструкций из
**Qdrant** и типизированному графу связей «препарат — вещество — эффект» в
**Neo4j**. Если найденного контекста не хватает, ассистент либо честно
говорит об этом, либо уходит в веб-поиск и показывает источники.

LLM работает через **OpenAI-совместимый API** — по умолчанию OpenRouter с
`nvidia/nemotron-3.5-super-vl:free` (`LLM_NEMOTRON=True`). Альтернативы —
Groq и любой кастомный OpenAI-совместимый endpoint (например DeepSeek) через
`LLM_NEMOTRON=False` и переменные `LLM_PROVIDER` в `.env`, без правок кода.
Эмбеддинги считаются локально.

В проекте используются **три модели**:

- `intfloat/multilingual-e5-large` — только локальные эмбеддинги RAG: кодирует
  чанки и вопросы в векторы для Qdrant, текст не генерирует (CPU);
- `nvidia/nemotron-3.5-super-vl:free` через OpenRouter — все роли LLM чата и
  RAG: `main`, `extract`, `grader` (`#1 extract_query`, `#4 generate`,
  `#5 grade`, `#9 generate_web`);
- `gemini-3.5-flash-lite` через Google AI Studio — судья eval другого
  семейства с лимитом 3 запроса/мин (`EVAL_JUDGE_MIN_INTERVAL=21`).

> ⚠️ **Это не замена врачу.** При тяжёлой депрессии или мыслях о суициде
> обращайтесь в экстренные службы. Ассистент специально направляет к
> специалисту и старается не выдавать неподтверждённые медицинские факты.

---

## Что нового в 3.0 (продолжение 2.0)

- **Перенос на удалённые LLM-модели.** Локальный рантайм Ollama заменён
  OpenAI-совместимыми API: по умолчанию все роли чата и RAG идут через
  OpenRouter + Nemotron (`nvidia/nemotron-3.5-super-vl:free`, `LLM_NEMOTRON=True`,
  шаги `#1 extract`, `#4 generate`, `#5 grade`, `#9 web`); альтернативы —
  Groq и кастомный endpoint (например DeepSeek). Переключение — один флаг или
  `LLM_PROVIDER` в `.env`; эмбеддинги RAG (`intfloat/multilingual-e5-large`)
  остаются локальными.
- **MCP-сервер для сторонних клиентов.** Приложение FastAPI отдаёт
  стандартный Streamable HTTP MCP endpoint `/mcp` с двумя инструментами:
  `rag_search` (найденный контекст текстом) и `ask_assistant` (полный ответ
  пайплайна). Подключить можно любой MCP-клиент: напрямую по Streamable HTTP
  (Cursor, Windsurf и др.), через stdio-мост `mcp-remote` (Claude Desktop и
  другие stdio-клиенты) или локальным конфигом Zoo Code / Roo Code — см.
  туториал выше.
- **Eval-контур: LLM as judge, golden-тесты, Phoenix tracing.** В проекте есть
  golden-набор (`eval/golden.jsonl`), LLM-судья другого семейства моделей,
  код-метрики (маршрут, вердикт, цитаты, формат и др.), эталонные отчёты
  прогонов в `docs/eval/` и трейсы Phoenix на каждом ходе (узлы `#1–#9`,
  вердикт градера, поисковый запрос, токены). Phoenix работает постоянно,
  eval запускается вручную.

---

## Что нового в 2.0

- **LangGraph вместо цепочек LangChain.** Ход теперь — явная машина
  состояний (`#0–#10`) с объявленными узлами и переходами. `langchain-openai`
  — клиент API; оркестрация — на LangGraph.
- **Веб-поиск Tavily.** Если черновик неполный, `#7` ищет в вебе, а `#9`
  собирает ответ по найденным страницам. Вопросы «где купить» уходят в
  поиск аптек.
- **LLM-градер в пайплайне.** `#5` использует модель как градера: сверяет
  черновик с теми же чанками, которые видел генератор, и выносит вердикт
  `ok`, `incomplete` или `hallucination`.
- **Динамические сценарии RAG.** Маршрут зависит от вопроса и вердикта:
  вектор + граф, только граф, веб-fallback или безопасный отказ. Одной
  фиксированной цепочки больше нет.

---

## Возможности

- **Гибридный RAG** — векторный поиск по чанкам инструкций и обход графа по
  типизированным связям (`TREATS`, `CAUSES`, `INTERACTS_WITH`, `CONTAINS`).
- **Ответы по источникам** — генерация идёт по найденным чанкам, а градер
  (`#5`) проверяет черновик на галлюцинации и неполноту.
- **Безопасный fallback** — если черновик неполный, ход уходит в веб-поиск
  (`#7`), затем в ответ по веб-источникам (`#9`). Если ничего не найдено,
  пользователь получает честное «ответа не нашлось», а не выдумку.
- **Вопросы о покупке** — «где купить» уходит в веб-ветку с запросом про
  аптеки; адреса проверяются по найденному веб-контексту.
- **Потоковый интерфейс** — финальная ветка ответа по веб-источникам (`#9`,
  она не проходит градер) стримит токены в браузер по мере генерации;
  остальные ответы отправляются кусками по словам. Пока модель думает,
  показывается горизонтальный спиннер-маятник.
- **Гибридный запуск** — Qdrant, Neo4j и эмбеддинги работают локально; наружу
  уходят только запросы к выбранному API-провайдеру LLM.
- **MCP-сервер для сторонних клиентов** — Streamable HTTP endpoint `/mcp` с
  инструментами `rag_search` и `ask_assistant`, совместимый с внешними
  MCP-клиентами.
- **Eval и трейсинг** — golden-набор, LLM-судья, код-метрики и трейсы
  Phoenix на каждом ходе пайплайна.
- **Docker-запуск** — граф и векторная база автоматически скачиваются с
  Hugging Face при первом старте.

---

## Стек

| Слой | Технология | Роль |
|---|---|---|
| LLM | OpenRouter / `nvidia/nemotron-3.5-super-vl:free` (OpenAI-совместимый API) | все роли чата и RAG: разбор запроса, генерация, градинг, веб-ответы; JSON-режим, стриминг |
| Судья eval | Google AI Studio / `gemini-3.5-flash-lite` | faithfulness, relevance, completeness (≤3 запроса/мин) |
| Оркестрация | [LangGraph](https://langchain-ai.github.io/langgraph/) | граф хода `#0–#10` |
| Клиент LLM | `langchain-openai` | промпты, JSON-режим, стриминг |
| Векторный поиск | [Qdrant](https://qdrant.tech) | чанки инструкций и эмбеддинги |
| Граф знаний | [Neo4j](https://neo4j.com) | типизированные связи препаратов |
| Эмбеддинги | `intfloat/multilingual-e5-large` (локально, CPU) | только эмбеддинги RAG: индексация и запросы |
| Backend | [FastAPI](https://fastapi.tiangolo.com) | HTTP/WebSocket, UI, стриминг |
| Frontend | Jinja2 + vanilla JS + `marked` | чат и встраиваемый виджет |

Python 3.12 · Docker Compose · по умолчанию рассчитано на CPU.

---

## Архитектура

Один ход — это машина состояний LangGraph:

```mermaid
flowchart TD
    A["#0 intake"] --> B["#1 extract"]
    B -->|есть сущности| C["#2 retrieve"]
    B -->|нет сущностей| D["#3 context"]
    C --> D
    D --> E["#4 generate"]
    E --> F["#5 grade"]
    F -->|ok| G["#10 stream"]
    F -->|hallucination| H["#6 фиксированный ответ"]
    H --> G
    F -->|incomplete| I["#7 web search"]
    I -->|ничего не найдено| J["#8 ответа нет"]
    J --> G
    I -->|есть веб-контекст| K["#9 generate web"]
    K --> G
```

- `#1` извлекает сущности и типы связей из вопроса.
- `#2` ищет чанки в Qdrant и расширяет их через Neo4j.
- `#3` сохраняет ход в контекст диалога и замораживает снимок.
- `#4` пишет черновик по найденным чанкам.
- `#5` оценивает черновик: `ok`, `hallucination` или `incomplete`.
- `#7` ищет в вебе, если черновик неполный.
- `#9` пишет финальный ответ по веб-контексту и черновику.
- `#10` отправляет готовый текст в браузер кусками.

Визуальная версия — в [`New circuit.drawio.xml`](New%20circuit.drawio.xml)
и [`assets/images/circuit.png`](assets/images/circuit.png). Текстовое
описание — в [`New circuit langgraph.md`](New%20circuit%20langgraph.md).

---

## Интерфейсы

| Интерфейс | URL | Назначение |
|---|---|---|
| Полноэкранный чат | `http://127.0.0.1:8000/ui_lg` | чат с памятью диалога |
| Виджет | `http://127.0.0.1:8000/widget` | компактная версия для встраивания |
| WebSocket | `ws://127.0.0.1:8000/ws_lg` | текстовый протокол обоих UI |
| MCP | `http://YOUR_DOMAIN:8000/mcp` | тулзы для MCP-клиентов (Zoo Code, Roo Code, …) |
| Nginx (`--profile full`) | `http://127.0.0.1/` (`NGINX_PORT`, по умолчанию `80`) | reverse proxy на `app:8000`: UI, `/ws_lg`, `/mcp` |

### Встраивание виджета

```html
<iframe src="http://YOUR_DOMAIN:8000/widget"
        style="position: fixed; right: 20px; bottom: 20px;
               width: 380px; height: 600px; border: none;
               border-radius: 12px; box-shadow: 0 4px 20px rgba(0,0,0,0.15);">
</iframe>
```

### MCP-сервер

MCP-сервер смонтирован в тот же процесс FastAPI по пути `/mcp`
(Streamable HTTP), поэтому делит с чатом модель эмбеддингов и слоты LLM.
Доступны две тулзы:

- `rag_search` — тот же контекст, что ушёл бы в LLM, но в виде готового
  текста: пронумерованные фрагменты инструкций с названием документа и
  раздела. Если сущностей нет, возвращает одну фразу о том, что информации
  не найдено.
- `ask_assistant` — готовый текст ответа пайплайна: RAG, граф, при
  необходимости веб-поиск или отказ. Ответ может быть смешанным.

Обе тулзы возвращают только текст, без JSON и метаданных. Сервер работает в
stateless-режиме: сессии не хранятся, поэтому рестарт приложения и устаревший
`Mcp-Session-Id` не приводят к ошибке `Session not found`.

### Туториал: подключение стороннего MCP-клиента

Сервер говорит по стандартному **Streamable HTTP**, поэтому к нему можно
подключить любой MCP-клиент; проектные файлы для этого не нужны.

#### 1. Запустить сервер и проверить endpoint

Запустите FastAPI на хосте (или в Docker-профиле `full`), чтобы клиент видел
порт `8000`:

```bash
uvicorn LLM_app.main:app --host 127.0.0.1 --port 8000
```

- Endpoint: `http://YOUR_DOMAIN:8000/mcp` (Streamable HTTP); замените
  `YOUR_DOMAIN` на хост сервера — `127.0.0.1` для локального запуска или
  домен вашего сервера
- Тулзы: `rag_search`, `ask_assistant`
- Авторизация: если в `.env` задан `MCP_API_KEY`, каждый запрос должен нести
  заголовок `X-API-Key: <MCP_API_KEY>`; если значение пустое, заголовок не
  нужен
- Проверка Host: localhost/`127.0.0.1` с портом и без разрешены по умолчанию;
  за nginx на домене укажите `MCP_ALLOWED_HOSTS` со своими доменами (через
  запятую) и `MCP_ALLOWED_ORIGINS`, если используется браузерный клиент —
  иначе MCP ответит `421 Invalid Host header`
- Если в `.env` изменён `MCP_PATH`, используйте этот путь вместо `/mcp`

#### 2. Добавить сервер в клиент

**Вариант A — клиент поддерживает Streamable HTTP напрямую (Cursor,
Windsurf и др.).** Добавьте удалённый/HTTP MCP-сервер в MCP-конфиг клиента.
Пример для Cursor (`.cursor/mcp.json`):

```json
{
  "mcpServers": {
    "drug-llm": {
      "url": "http://YOUR_DOMAIN:8000/mcp",
      "headers": {
        "X-API-Key": "<ваш-MCP_API_KEY>"
      }
    }
  }
}
```

Имена полей зависят от клиента: у некоторых нужен `"type": "streamable-http"`,
`"type": "http"` или `"transport": "streamable-http"`. Если в клиенте есть
UI для удалённых MCP — выберите «Streamable HTTP», вставьте URL и заголовок.
Если `MCP_API_KEY` пустой, `headers` не нужен.

**Вариант B — клиент умеет только stdio (старые версии Claude Desktop и
аналоги).** Подключите HTTP через мост
[`mcp-remote`](https://www.npmjs.com/package/mcp-remote) (нужен Node.js 18+).
Добавьте в конфиг клиента, например Claude Desktop
(`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "drug-llm": {
      "command": "npx",
      "args": [
        "-y",
        "mcp-remote",
        "http://YOUR_DOMAIN:8000/mcp",
        "--header",
        "X-API-Key: <ваш-MCP_API_KEY>"
      ]
    }
  }
}
```

Если `MCP_API_KEY` пустой, удалите аргумент `--header` (и строку с ключом
выше). После правки конфига перезапустите клиент.

**Вариант C — Zoo Code / Roo Code.** Создайте локальный `.roo/mcp.json`
(папка `.roo/` в `.gitignore` и в репозиторий не входит):

```json
{
  "mcpServers": {
    "drug-llm": {
      "type": "streamable-http",
      "url": "http://YOUR_DOMAIN:8000/mcp",
      "headers": {
        "X-API-Key": "<ваш-MCP_API_KEY>"
      },
      "alwaysAllow": ["rag_search", "ask_assistant"],
      "timeout": 3600
    }
  }
}
```

`timeout` увеличен: RAG + веб + градер могут отвечать минутами. Если
`MCP_API_KEY` пустой, `headers` не нужен.

#### 3. Проверить подключение

После перезапуска клиента убедитесь, что сервер показывает обе тулзы, и
спросите: «Какие побочные эффекты у сертралина?» — модель должна вызвать
`ask_assistant` и вернуть текст. Запрос «Покажи источники по венлафаксину»
должен вызвать `rag_search`. Текст тулз готов для пользователя: не
оборачивайте его в JSON и не добавляйте лишние поля.

Если клиент не подключается:

- `401 unauthorized` — на сервере задан `MCP_API_KEY`, но в заголовке
  `X-API-Key` клиента ключ отсутствует или неверен.
- `Connection refused` — приложение не запущено или порт `8000` недоступен.
- Клиент работает в Docker на Linux — используйте `host.docker.internal` как
  хост вместо `YOUR_DOMAIN`.
- Timeout — увеличьте таймаут MCP-тулзы в клиенте (RAG + веб могут занимать
  минуты).

---

## Скриншоты

### Полноэкранный чат

![Чат: Алвента — обзор и совместимость с алкоголем](assets/images/chat.png)
![Чат: Алвента и пиво, поиск аптеки и врача в Минске](assets/images/chat0.png)
![Чат: депрессия и лечение](assets/images/chat2.png)
![Чат: покупка сертралина в Минске](assets/images/chat4.png)
![Чат: безопасность и отзывы](assets/images/chat5.png)
![Чат: веб-поиск реальных отзывов](assets/images/chat6.png)

### Встраиваемый виджет

![Виджет: сертралин](assets/images/chat1.png)
![Виджет: сертралин и вино](assets/images/chat3.png)

### MCP-сервер в Zoo Code

![MCP-инструмент ask_assistant в Zoo Code: побочные эффекты сертралина](assets/images/mcp-server.png)
![MCP-инструмент rag_search в Zoo Code: противопоказания венлафаксина](assets/images/mcp-server1.png)

### Трейсинг и eval в Phoenix

![Phoenix: трейсы и latency проекта drug-llm-eval](assets/images/phoenix.png)

### Пайплайн LangGraph

![Схема пайплайна LangGraph](assets/images/circuit.png)

### Граф знаний

![Граф: связи симптомов](assets/images/graph.png)
![Граф: психиатрические термины и связи препаратов](assets/images/graph1.png)
![Граф: кластер](assets/images/graph3.png)
![Граф: Neo4j Browser — узлы и связи](assets/images/graph4.png)

### Векторный поиск

![Кластеры по препаратам](assets/images/vector.png)
![Кластеры по разделам](assets/images/vector1.png)

---

## Требования

- Docker Engine 24+ / Docker Desktop с Compose v2
- Ключи API: `OPENROUTER_API_KEY` для дефолтной схемы OpenRouter / Nemotron;
  `EVAL_JUDGE_API_KEY` для судьи eval Gemini (опционально при `--no-judge`)
- RAM: минимум 8 ГБ, рекомендуется 16 ГБ
- Диск: ~2 ГБ под базы + ~2 ГБ под кэш модели эмбеддингов
- Свободные порты: `80` (nginx в профиле `full`), `8000`, `6333`, `6334`, `7474`, `7687`

---

## Быстрый старт

### 1. Клонировать репозиторий

```bash
git clone https://github.com/OlegChausov/Drug_LLM_3.0.git
cd Drug_LLM_3.0
```

### 2. Создать `.env`

```bash
cp .env.example .env      # Windows: copy .env.example .env
```

Как минимум проверьте:

- `NEO4J_PASSWORD` — не короче 8 символов, только латиница, цифры и `_`
  (без `$`, кавычек и пробелов).
- `OPENROUTER_API_KEY` — ключ API для дефолтной схемы OpenRouter / Nemotron.
- `EVAL_JUDGE_API_KEY` — опционально; ключ судьи eval Gemini (без него
  запускайте eval с `--no-judge`).
- `LLM_API_KEY` / `GROQ_API_KEY` — только если поставить `LLM_NEMOTRON=False`
  и переключиться на `custom` / `groq`.
- `TAVILY_API_KEY` — опционально; без него веб-ветка отключена.
- `HF_TOKEN` — опционально для публичного датасета.

Файл должен быть в **UTF-8 без BOM** с переводами строк **LF**. Если сохранить
его в Notepad как CRLF, в пароль Neo4j может попасть `\r`.

### 3. Запустить стек

```bash
docker compose up -d
```

Поднимаются `storage-init` (разовая загрузка баз), `qdrant`, `neo4j` и
`phoenix`. Первая загрузка баз — ~740 МБ; повторно она пропускается, пока
существует `storage/.ready`.

Прогресс:

```bash
docker compose logs -f storage-init
```

### 4. Запустить приложение на хосте

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
uvicorn LLM_app.main:app --host 127.0.0.1 --port 8000
```

При первом запросе скачается модель эмбеддингов (~2 ГБ) в кэш Hugging Face.
Это ожидаемо.

### 5. Открыть

- Чат: <http://127.0.0.1:8000/ui_lg>
- Виджет: <http://127.0.0.1:8000/widget>

### Полный Docker-режим

Чтобы запустить в Docker ещё и FastAPI:

```bash
docker compose --profile full up -d --build
```

Контейнер получает тот же `.env`, что и хост; адреса Qdrant и Neo4j
переопределяются на имена сервисов Compose автоматически. При первом запуске
профилей `full` или `eval` сервис `hf-init` один раз скачивает модель
эмбеддингов (~2 ГБ) в volume `hf_cache`: RAG открывает её с
`local_files_only=True` и без кэша упал бы в контейнере.

Профиль `full` поднимает ещё и `nginx` — reverse proxy перед приложением
(`nginx/nginx.conf`). Он слушает `NGINX_PORT` (по умолчанию `80`) на адресе
`NGINX_BIND` (по умолчанию `127.0.0.1`; `0.0.0.0` — доступ из сети) и
проксирует UI, WebSocket `/ws_lg` и MCP `/mcp` на `app:8000` с поддержкой
WebSocket upgrade, без буферизации ответа и с длинными таймаутами для
стриминга. Само приложение остаётся на `127.0.0.1:8000`; через nginx
открывайте <http://127.0.0.1/ui_lg>.

### Phoenix и eval

Phoenix собирает трейсы всех ходов: вопрос, узлы #1–#9, вердикт градера,
поисковый запрос, чанки и токены LLM. UI: <http://127.0.0.1:6006>.
Порт опубликован только на localhost. Phoenix 21+ в Docker включает
авторизацию по умолчанию; локально она выключена (`PHOENIX_ENABLE_AUTH=false`),
потому что UI не выставляется в сеть.

Eval запускается вручную отдельным одноразовым контейнером (планировщика нет):

```bash
# весь golden-набор, с LLM-судьёй
docker compose --profile eval run --rm eval python -m eval

# быстрая проверка без судьи
docker compose --profile eval run --rm eval python -m eval --limit 5 --no-judge

# продолжить прерванный прогон
docker compose --profile eval run --rm eval python -m eval --resume --run-id <id>
```

Отчёт: `eval/results/report-<run_id>.md`, сводка: `summary-<run_id>.json`.
Кодовые метрики (маршрут, вердикт, `missing`, формат, цитаты) считаются без
LLM; судья добавляет `faithfulness / relevance / completeness`.
Судье отдаются RAG-чанки и веб-источники с раздельными лимитами
(`EVAL_JUDGE_CONTEXT_MAX_CHARS` и `EVAL_JUDGE_WEB_CONTEXT_MAX_CHARS`), иначе
длинные чанки вытесняют веб-контекст и faithfulness веб-ответов падает в ноль.
`--resume` продолжает прогон: упавшие кейсы генерации запускаются заново,
кейсы с ошибкой судьи переоцениваются. Чтобы пересчитать судью целиком,
удалите `eval/results/judge-<run_id>.jsonl` и запустите тот же
`--run-id --resume`.
В Docker `EVAL_GENERATOR_MODEL` — это id модели API: при `LLM_NEMOTRON=True`
по умолчанию берётся `LLM_NEMOTRON_MODEL`, иначе — `GROQ_MODEL`,
`OPENROUTER_MODEL` или `LLM_MODEL` в зависимости от `LLM_PROVIDER`.

---

## Демонстрация

Сценарий рассчитан на 5–10 минут и не упирается в бесплатные квоты.

### 1. Поднять стек

```bash
docker compose up -d            # qdrant, neo4j, phoenix + загрузка storage с HF
.venv\Scripts\python.exe -m uvicorn LLM_app.main:app --host 127.0.0.1 --port 8000
```

Открыть <http://127.0.0.1:8000/ui_lg>.

### 2. Показать ответ и его путь

Задать вопрос, например «Какие нежелательные реакции у сертралина?».
Затем в Phoenix (<http://127.0.0.1:6006>, проект `drug-llm`) открыть трейс
`turn`. В нём видно, что именно произошло:

| спан | на что смотреть |
|---|---|
| `node.extract` | `ner.entities` — что модель вытащила из вопроса |
| `node.retrieve` | `rag.chunks`, `rag.documents` — что нашлось в Qdrant и графе |
| `node.generate` | `answer.chars` — сколько символов ответа |
| `node.grade` | `grader.verdict`, `grader.search_query` — почему ушли (или не ушли) в веб |
| LLM-спаны | промпт, ответ, `llm.input_tokens` / `llm.output_tokens` |

HTTP-спаны (`GET /ui_lg`, статика) отключены (`PHOENIX_INSTRUMENT_HTTP=0`).
Встроенная телеметрия FastAPI 0.143 тоже выключена
(`FastAPI(..., telemetry={"tracing": False})` в `LLM_app/main.py`): иначе она
сама добавляет в трейс `WS /ws_lg`, `fastapi.endpoint`, `fastapi.dependencies`.
В проекте остаются только содержательные трейсы.

### 3. Показать eval

```bash
python -m eval --limit 5
```

Пять кейсов ≈ 15 LLM-вызовов и ~4–5 минут: судья вызывается с паузой
`EVAL_JUDGE_MIN_INTERVAL=21` с, чтобы уложиться в лимит Google free
(3 запроса/мин). Трейсы прогона идут в отдельный проект `drug-llm-eval`,
поэтому живой трафик и eval в дашборде не смешиваются.

Что появляется в отчёте `eval/results/report-<run_id>.md`:

| метрика | что означает |
|---|---|
| `branch` | совпал ли фактический маршрут (`ok` / `web` / `unverified` / `failed`) с ожидаемым |
| `verdict` | вердикт градера против ожидаемого (`ok` / `incomplete` / `hallucination`) |
| `answer.nonempty` | у веток `ok/web/unverified` ответ не пустой |
| `web.citation` | в веб-ответе есть URL, который реально был в источниках |
| `missing.terms` | в поисковый запрос попали ожидаемые термины |
| `faithfulness / relevance / completeness` | оценки LLM-судьи (0–1), другое семейство моделей |

Полный прогон (15 кейсов, ~45–50 вызовов) и его цифры зафиксированы в
[`docs/eval/`](docs/eval/README.md) — их можно смотреть, не тратя квоту.

### 4. Если что-то сломалось

```bash
python -m eval --no-judge            # только код-метрики, без внешнего API
python -m eval --resume --run-id <id> # добрать прерванный прогон
python -m unittest discover -s tests  # тесты метрик, без сети
```

---

## Конфигурация

Основные переменные описаны в `.env.example`. Самые важные:

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `LLM_PROVIDER` | `custom` | `openrouter`, `groq` или `custom` — провайдер API при `LLM_NEMOTRON=False` |
| `LLM_NEMOTRON` | `True` | `True` — все роли LLM чата и RAG (`main`, `extract`, `grader`; шаги `#1/#4/#5/#9`) принудительно на бесплатную Nemotron в OpenRouter (`LLM_NEMOTRON_MODEL`), `LLM_PROVIDER`/`LLM_MODEL*` игнорируются; `False` — обычный режим `LLM_PROVIDER` |
| `OPENROUTER_API_KEY` | — | ключ API для дефолтной схемы OpenRouter / Nemotron |
| `LLM_API_BASE_URL` / `LLM_API_KEY` | — | endpoint и ключ при `LLM_NEMOTRON=False` + `LLM_PROVIDER=custom` (например DeepSeek) |
| `LLM_MODEL` | `deepseek-v4-pro` | модель на все роли при `custom`; `extract`/`grader` наследуют её (`LLM_MODEL_EXTRACT` / `LLM_MODEL_GRADER` — необязательные переопределения) |
| `OPENROUTER_MODEL` | `nvidia/nemotron-3.5-super-vl:free` | модель API для дефолтной схемы Nemotron и `LLM_PROVIDER=openrouter` |
| `OPENROUTER_EXTRA_BODY` | `{"reasoning": {"enabled": false}}` | доп. тело запроса OpenRouter; отключает reasoning Nemotron для всех ролей (`main`, `extract`, `grader`), чтобы ответы были быстрее |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | модель API при `LLM_PROVIDER=groq` |
| `LLM_API_PREDICT_MULTIPLIER` | `6` | множитель лимита токенов по умолчанию: reasoning-модели тратят его на «размышления» |
| `LLM_API_MAX_TOKENS` / `_EXTRACT` / `_GRADER` | `2048` / `1024` / `512` | явный лимит токенов на роль при `custom` (перекрывает множитель) |
| `OPENROUTER_MAX_TOKENS` / `_EXTRACT` / `_GRADER` | `4096` / `4000` / `2500` | то же для OpenRouter |
| `GROQ_MAX_TOKENS` / `_EXTRACT` / `_GRADER` | `2048` / `1024` / `512` | то же для Groq |
| `LLM_API_EXTRA_BODY_*` | см. `.env.example` | опциональные JSON-поля провайдера для `custom` (например, режим мышления DeepSeek) |
| `EVAL_JUDGE_MODEL` | `gemini-3.5-flash-lite` | модель-судья eval (Google AI Studio, другое семейство) |
| `EVAL_JUDGE_MIN_INTERVAL` | `21` | пауза между вызовами судьи, с (free-тариф: 3 запроса/мин) |
| `LLM_API_FORCE_IPV4` | `1` | IPv4-транспорт для API (убирает IPv6-таймаут под VPN) |
| `LLM_MAX_CONCURRENT` | `2` | сколько LLM-вызовов идёт одновременно |
| `LLM_REQUESTS_CONCURRENT` | `4` | сколько запросов обслуживается целиком одновременно |
| `QDRANT_URL` / `QDRANT_COLLECTION` | `http://127.0.0.1:6333` / `drugs` | векторная база |
| `NEO4J_URI` / `NEO4J_USER` / `NEO4J_PASSWORD` | `bolt://127.0.0.1:7687` / `neo4j` / — | графовая база |
| `EMBED_MODEL_NAME` | `intfloat/multilingual-e5-large` | локальная модель эмбеддингов |
| `TOP_K_CHUNKS` | `6` | сколько векторных фрагментов брать на вопрос |
| `MAX_GRAPH_EDGES` | `40` | потолок связей графа в промпте |
| `TAVILY_API_KEY` | пусто | веб-поиск для fallback-ветки |
| `HF_REPO_ID` | `OlegChausov/drug-llm-storage` | датасет с базами |
| `DEEP_SEEK_API_KEY` | пусто | только для ETL; рантайму не нужен |

### Модели и провайдер LLM

В проекте используются три модели:

| Модель | Где работает | Роль |
|---|---|---|
| `intfloat/multilingual-e5-large` | локально, CPU | только эмбеддинги RAG: запросы и индексация (не LLM) |
| `nvidia/nemotron-3.5-super-vl:free` | OpenRouter (`OPENROUTER_*`), OpenAI-совместимый API | все роли LLM чата и RAG (`main`, `extract`, `grader`): `#1 extract`, `#4 generate`, `#5 grade`, `#9 web` |
| `gemini-3.5-flash-lite` | Google AI Studio (`EVAL_JUDGE_*`) | судья eval другого семейства, 3 запроса/мин |

Все роли LLM чата и RAG (`main`, `extract`, `grader`) идут в один
OpenAI-совместимый API. По умолчанию `LLM_NEMOTRON=True`: провайдер и модели
всех ролей принудительно переводятся на OpenRouter с `LLM_NEMOTRON_MODEL`
(`nvidia/nemotron-3.5-super-vl:free`), адрес и ключ берутся из
`OPENROUTER_*`, а поля `LLM_API_EXTRA_BODY*` игнорируются. Reasoning отключён
для всех ролей Nemotron через
`OPENROUTER_EXTRA_BODY={"reasoning": {"enabled": false}}`: живой ход больше не
тратит 6–12 секунд на скрытые «размышления» на каждом вызове, ответ приходит
за несколько секунд. Для отдельной роли можно задать переопределение
`OPENROUTER_EXTRA_BODY_<ROLE>`.
`LLM_NEMOTRON=False` возвращает обычную схему `LLM_PROVIDER`:

```env
LLM_NEMOTRON=False
LLM_PROVIDER=custom      # или openrouter, groq
```

| провайдер | лимиты | когда выбирать |
|---|---|---|
| `openrouter` | free-модели: 20 запросов/мин; 50 запросов/день на аккаунт на free-тарифе, 1000 запросов/день после разового пополнения от $10 (сброс 00:00 UTC; вызовы `:free` кредиты не тратят) | дефолтная схема: Nemotron для чата и RAG через `LLM_NEMOTRON=True` |
| `custom` | зависит от провайдера; DeepSeek платный | запасной вариант без дневного потолка free-моделей (например DeepSeek) |
| `groq` | лимит по RPM/TPM, без общего дневного счётчика | если регистрация проходит: демо и eval не отбирают квоту друг у друга |

Для `custom` задаются `LLM_API_BASE_URL` (например
`https://api.deepseek.com/v1`), `LLM_API_KEY` и `LLM_MODEL` (одна модель на
все роли; `LLM_MODEL_EXTRACT` / `LLM_MODEL_GRADER` — необязательные
переопределения). Ничего не привязано к DeepSeek: смена провайдера — правка
трёх строк. Для `groq` ключ берётся из
`GROQ_API_KEY` (<https://console.groq.com/keys>), модель — из `GROQ_MODEL`.
Для `openrouter` — `OPENROUTER_API_KEY` (или `openrouter_api_key`) и
`OPENROUTER_MODEL`. RAG-эмбеддинги остаются локальными, `rag.py`, граф и
промпты не меняются. Если модель не принимает `response_format=json_object`,
поставьте `LLM_API_JSON_MODE=0`. Явный
`python -m eval --generator-model ...` важнее `LLM_NEMOTRON`.

Судья eval настраивается отдельно и должен быть другого семейства, чем
генератор: `gemini-3.5-flash-lite` через Google AI Studio
(`EVAL_JUDGE_API_URL=https://generativelanguage.googleapis.com/v1beta/openai/chat/completions`,
ключ — в `EVAL_JUDGE_API_KEY`; локально нужен VPN, на EC2 нет). Free-тариф
даёт около 3 запросов/мин, поэтому `EVAL_JUDGE_MIN_INTERVAL=21` с. Подходит
и любой другой OpenAI-совместимый endpoint, например OpenRouter
(`z-ai/glm-5.3:free`, VPN не нужен; если URL содержит `openrouter.ai`, а
`EVAL_JUDGE_API_KEY` пуст, берётся `OPENROUTER_API_KEY`). На `429` судья
повторяет запрос с backoff (`EVAL_JUDGE_MAX_RETRIES`,
`EVAL_JUDGE_RETRY_BACKOFF`) и проверяет доступность API до начала стадии judge.

---

## Данные

Готовая коллекция Qdrant и база Neo4j опубликованы как датасет Hugging Face:

<https://huggingface.co/datasets/OlegChausov/drug-llm-storage>

`storage-init` скачивает их в `./storage`. Папка не отслеживается git. Чтобы
принудительно скачать заново, удалите `storage/.ready` и выполните:

```bash
docker compose down
docker compose run --rm storage-init
docker compose up -d
```

### ETL

Пайплайн сборки графа (`Data_making/`) — **локальный** и не входит в этот
репозиторий. Он использует DeepSeek для извлечения сущностей и связей и
пишет `canonical_nodes.json` + `edges.json`, которые затем загружаются в
Neo4j. Рантайм приложения ничего из `Data_making/` не импортирует.

---

## Структура проекта

```text
LLM_app/
  main.py              # FastAPI и подключение статики
  config.py            # пути проекта и Jinja2-шаблоны
  llm.py               # ChatOpenAI, семафоры конкурентности
  routers/
    ui_lg.py           # /ui_lg и /widget
    ws_lg.py           # /ws_lg: reader + worker
  templates/
    index_lg.html      # полноэкранный чат
    widget.html        # встраиваемый виджет
  langgraph/
    intake.py          # #0 приём вопроса и склейка 0.5 с
    rag.py             # #1 extract_query, #2 retrieve
    context.py         # #3 журнал диалога
    generate.py        # #4 generate, #9 generate_web
    grader.py          # #5 grade
    web_search.py      # #7 поиск Tavily и форматирование
    stream.py          # #10 нарезка ответа по словам
    graph.py           # узлы и маршруты LangGraph
    turn.py            # run_turn: граф + commit + reply
    message.py         # Chunk / UserMessage / AssistantMessage
  mcp_server/
    server.py          # MCP-приложение, монтирование /mcp, проверка ключа
    tools.py           # rag_search, ask_assistant
static/                # CSS, JS, логотип
assets/images/         # скриншоты и схема архитектуры
docs/eval/             # эталонный прогон eval: отчёт и summary
tests/                 # unittest: код-метрики eval и разбор ответа судьи
.github/workflows/     # CI (тесты + сборка образов) и публикация в GHCR
nginx/nginx.conf       # reverse proxy перед приложением (профиль full)
Dockerfile
docker-compose.yml     # storage-init + hf-init + qdrant + neo4j + phoenix (+ профили app/nginx/eval)
requirements.txt
```

---

## Траблшутинг

| Симптом | Причина / решение |
|---|---|
| `env file .env not found` | выполните `cp .env.example .env` |
| `NEO4J_PASSWORD must be set in .env` | пароль пустой или отсутствует |
| `storage-init` завершился с ошибкой | нет интернета или лимит HF — задайте `HF_TOKEN`, затем `docker compose run --rm storage-init` |
| `app` не стартует, `neo4j` unhealthy | неверный пароль или образ Neo4j старее формата данных — проверьте `NEO4J_VERSION` |
| `API error` / 401 / 429 | проверьте переменные активного провайдера (`LLM_API_KEY` или `OPENROUTER_API_KEY` / `GROQ_API_KEY`, id модели, квоты) |
| Первый ответ долгий | скачивается модель эмбеддингов (~2 ГБ) |
| Порт занят | измените `PHOENIX_PORT`, `QDRANT_HTTP_PORT`, `NEO4J_HTTP_PORT` и т.п. в `.env` |
| Веб-ответ без списка аптек | на странице не было списка; ассистент вернёт ссылку, а не выдуманные адреса |

---

## Лицензия

Код распространяется по [MIT License](LICENSE).

Тексты инструкций и опубликованный снимок базы могут иметь свои условия;
перед распространением проверьте карточку датасета на Hugging Face.
