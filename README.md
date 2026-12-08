# 10-K Research Agent (L2)

A LangGraph agent that researches companies' Form 10-K annual reports. It extends L1's simple RAG:
instead of one fixed retrieve-then-answer step, the agent plans its own steps, calls tools over
MCP, checks its own draft, stops cleanly at safety limits, and remembers the conversation.

Questions it can handle that L1 could not:

- "Compare Apple's and Amazon's net income in their latest 10-Ks and compute each growth rate."
- "What does Apple's 10-K say about its reliance on China, and is there recent tariff news?"
- "And how did that compare to last year?" (follow-up, uses chat memory)
- "Write that up as a report." (saves a markdown file to `reports/`)

## How it works

```
START → agent ──(tool calls?)──► tools ──► guard ──► agent
          │                                  │
          │ (no tool calls: draft answer)    └─(limit hit)─► finalize
          ▼
        reflect ──(ok, or already revised once)──► finalize → END
          └──(needs revision)──► agent  (reviewer critique added)
```

- **agent**: Groq `openai/gpt-oss-120b` with all MCP tools bound.
- **tools**: runs the requested MCP tool calls.
- **guard**: stop conditions, checked after every tool round: max steps (8), max tool calls
  (12), max cost ($0.05) per question.
- **reflect**: a second LLM call reviews the draft: does it answer the question, is every
  filing figure cited, do the numbers match the tool results? One revision at most.
- **finalize**: if a limit was hit, writes the best answer from what was gathered and says
  which limit stopped it.

Tools come from two MCP servers, both over stdio, with a persistent session each:

| Server | Tool | What it does |
|---|---|---|
| `src/mcp_server.py` (own, FastMCP) | `search_filings(query, company?)` | Vector search over ingested 10-Ks; company name is fuzzy-matched ("Apple Inc." → "Apple"); unknown company → lists what is ingested |
| | `list_filings()` | Companies and files in the knowledge base |
| | `ingest_filing(path)` | Ingest a local 10-K PDF |
| | `calculate(expression)` | Arithmetic only (AST whitelist, no `eval`) |
| | `save_report(title, markdown)` | Writes into `reports/` only, never overwrites |
| `tavily-mcp` (Tavily, via `npx`) | `tavily_search`, `tavily_extract` | Web search and page reading for information not in the filings |

Answers cite filings as `[file.pdf p.N]` and web facts by URL.

## L2 brief coverage

| Requirement | Where |
|---|---|
| Working MCP server | `src/mcp_server.py` |
| MCP tools: knowledge base, web retrieval, task runner | `search_filings`/`list_filings`; Tavily; `calculate`/`save_report` |
| Reflection | `reflect` node in `src/agent.py` |
| Stop conditions | `guard` + `finalize` nodes; limits in `src/config.py` |
| Instrumented logs | `src/log.py` → `logs/<date>.jsonl`, one line per step |
| Small evaluation | `evals/` |
| Safety | task runner can't run code or write outside `reports/`; Tavily server gets only its own key |
| Cost awareness | tokens and cost per step and per question, cost limit |

## Project structure

```
src/
  config.py      # settings loaded from .env (keys, limits, prices)
  kb.py          # ingest (parse, 10-K check + company, chunk, embed, store) and search
  mcp_server.py  # own MCP server: knowledge base + task runner tools
  agent.py       # LangGraph graph, MCP wiring, run(), CLI
  log.py         # JSONL step logs and cost
  app.py         # Gradio UI
evals/
  questions.jsonl  # eval cases
  run_eval.py      # runs and scores them
tests/             # unit tests, no network
```

## Setup

Requires Python 3.11+ and Node.js >= 18 (LiteParse and the Tavily MCP server).

```bash
uv venv .venv && source .venv/bin/activate   # or: python3 -m venv .venv
uv pip install -e ".[dev]"                   # or: pip install -e ".[dev]"
cp .env.example .env   # then fill in your keys
```

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `GROQ_API_KEY` | yes | | Groq API key |
| `JINA_API_KEY` | yes | | Jina AI API key (embeddings) |
| `QDRANT_URL` | yes | | Qdrant Cloud cluster URL |
| `QDRANT_API_KEY` | yes | | Qdrant Cloud API key |
| `QDRANT_COLLECTION_NAME` | no | `filings_l2` | L2's own collection (L1's is untouched) |
| `TAVILY_API_KEY` | no | | Tavily key; without it web search is disabled |
| `MAX_STEPS` / `MAX_TOOL_CALLS` / `MAX_COST_USD` | no | `8` / `12` / `0.05` | Stop conditions per question |
| `MAX_REFLECTIONS` | no | `1` | Revisions the reviewer may request |
| `PRICE_IN_PER_M` / `PRICE_OUT_PER_M` | no | `0.33` / `0.71` | Groq USD per million tokens, for cost estimates |

## Run

Web UI (http://localhost:7860): upload a 10-K PDF, click **Ingest**, then chat. Expand
**Steps** under an answer to see every tool call, the reflection verdict, tokens and cost.

```bash
python -m src.app
```

Command line:

```bash
python -m src.agent "What was Apple's revenue growth last year?"   # one question
python -m src.agent                                                # chat with memory
```

MCP server on its own (e.g. with the MCP Inspector):

```bash
npx @modelcontextprotocol/inspector .venv/bin/python -m src.mcp_server
```

Tests and eval:

```bash
pytest
python -m evals.run_eval
```

## Evaluation

`evals/questions.jsonl` holds 10 cases across lookups, cross-company comparisons, arithmetic,
an out-of-scope company, a web question and a deliberately limited run. Each is scored without
an LLM judge: expected facts found in the answer, citation present, expected tools used, plus
steps, tokens, cost and latency. Results are saved to `evals/results-<timestamp>.json`.

Latest run (2026-12-08, Apple FY2026 and Amazon FY2025 10-Ks, Groq `openai/gpt-oss-120b`):

| Case | Kind | Facts | Cited | Tools | Steps | Tokens | Cost | Latency |
|---|---|---|---|---|---|---|---|---|
| aapl_iphone | lookup | 100% | yes | yes | 4 | 12,393 | $0.0043 | 11.0s |
| amzn_employees | lookup | 100% | yes | yes | 5 | 25,146 | $0.0086 | 18.2s |
| aapl_eps | lookup | 100% | yes | yes | 4 | 11,587 | $0.0040 | 11.5s |
| cmp_net_income | compare | 100% | yes | yes | 7 | 35,131 | $0.0123 | 19.6s |
| cmp_eps | compare | 100% | yes | yes | 5 | 21,569 | $0.0076 | 18.8s |
| aapl_rd_growth | arithmetic | 100% | yes | yes | 5 | 13,143 | $0.0047 | 11.6s |
| amzn_net_margin | arithmetic | 100% | yes | yes | 5 | 16,058 | $0.0058 | 13.7s |
| msft_out_of_scope | out of scope | 100% | yes | yes | 4 | 14,275 | $0.0051 | 10.5s |
| web_aws_news | web | 100% | yes | yes | 7 | 68,014 | $0.0239 | 23.7s |
| limit_compare | limit (1 tool call) | 100% | n/a | yes | 2 | 7,050 | $0.0025 | 9.2s |
| **Total** | | **100%** | **10/10** | **10/10** | | **224,366** | **$0.079** | **14.8s avg** |

An earlier run scored 90%: asked about Microsoft (not ingested), the agent answered from the web
without saying so and cited a search-result ID. The system and reviewer prompts now require
saying the filing is missing, labelling web figures, and citing full URLs.

## Limitations

- Groq only; no local model.
- Chat memory lives in process memory and is lost on restart.
- PDF only, and only Form 10-K annual reports; filings are not fetched from the web.
- The task runner is deliberately narrow: arithmetic and saving reports, no code execution.
- Tavily credit use is approximated by the number of Tavily tool calls in the logs.
- Web pages read with `tavily_extract` are long, so web questions cost the most tokens.
