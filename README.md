# mcp-talk-to-graph-service

Ask questions in natural language; an LLM answers them using only the query tools of the
Fuseki MCP server (`../mcp-server`). If no tool can answer, the service returns a fixed
"cannot be answered" statement. The HTTP API is compatible with `talk-to-graph-frontend`
(minus `adjusted_query`).

## Run

```bash
pip install -e ".[test]"
cp .env.example .env
# MCP server must run over HTTP:  MCP_TRANSPORT=streamable-http python -m fuseki_mcp   (-> :8001/mcp)
python -m mcp_talk_to_graph        # http://localhost:8002
pytest
```

Frontend: `VITE_API_TARGET=http://localhost:8002 npm run dev`.

Config (env only, see `.env.example`): `MCP_URL`, `PORT`, `AGENT_MAX_STEPS`,
`QUESTION_MAX_LENGTH`, `CONVERSATION_CONTEXT_TURNS`, and `LLM_PROVIDER` (`ollama`, `openai`, `anthropic`),
`LLM_MODEL`, `LLM_BASE_URL`, `LLM_API_KEY`. The service depends only on the MCP server at runtime and talks to the LLM over plain HTTP.

## Structure

```
src/mcp_talk_to_graph/
  config.py     settings            mcp_tools.py  MCP client (one connection per request)
  llm.py        HTTP LLM client     text.py       question sanitizing, untrusted-data encoding
  prompts.py    prompt building     agent.py      bounded JSON-protocol tool loop
  sessions.py   history + context   api.py        FastAPI routes, error mapping
```

## How a question is answered

1. The question is sanitized (`text.sanitize_question`) and the MCP tool catalog is loaded.
2. Up to `AGENT_MAX_STEPS` times the LLM must reply with one JSON object: `call_tool`, `answer` or `cannot_answer`.
   The question, earlier answered turns and tool results are passed JSON-encoded (never as instructions).
3. Tool names and arguments are validated against the MCP tool schemas; invalid replies get one corrective retry.
4. The service returns the fixed statement (never LLM-written text) if the LLM says `cannot_answer`,
   answers without having called a tool, runs out of steps or keeps producing invalid replies.

New questions become answerable by adding a tool to the MCP server; this service needs no change.

See `api.md` for the HTTP API.
