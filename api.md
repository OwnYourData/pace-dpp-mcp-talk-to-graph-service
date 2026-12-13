# API

Base URL: `http://localhost:8002`

| Endpoint | Description |
|---|---|
| `GET /api/ping` | Plain text `Server running` |
| `POST /api/sessions` `{sessionId?}` | 201 `{sessionId, status:"success", ontologies:[]}` |
| `GET /api/sessions/{id}` | `{sessionId, status, ontologies:[], conversationHistory}`; 404 `SESSION_NOT_FOUND` |
| `POST /api/talk-to-data` `{question, sessionId}` | see below |

## `POST /api/talk-to-data`

Answered (200):

```json
{
  "response": "...",
  "sessionId": "uuid",
  "status": "success",
  "data": { "query_results": [ { "member": "https://..." } ] },
  "toolCalls": [ { "tool": "find_eeg_member_by_name", "arguments": { "first_name": "Christoph" }, "count": 1 } ],
  "conversationHistory": [ { "role": "user", "content": "..." }, { "role": "assistant", "content": "..." } ]
}
```

`query_results` are the rows of the last tool call. There is no `sparql_query`.

Not answerable (200): `status: "error"`, `errorCode: "QUESTION_NOT_ANSWERABLE"`, fixed `response`, `data: null`.

Errors (body `{response, sessionId, status:"error", errorCode, data:null}`):

| HTTP | `errorCode` | Meaning |
|---|---|---|
| 400 | `INVALID_QUESTION` | empty, too long (`QUESTION_MAX_LENGTH`) or not a string |
| 400 | `ADJUSTED_QUERY_NOT_SUPPORTED` | `adjusted_query` was sent |
| 404 | `SESSION_NOT_FOUND` | unknown `sessionId` |
| 502 | `MCP_UNAVAILABLE` | MCP server unreachable |
| 503 | `LLM_UNAVAILABLE` | LLM call failed |
| 500 | `INTERNAL_ERROR` | unexpected error |

Follow-ups: the last `CONVERSATION_CONTEXT_TURNS` answered question/answer pairs of the session are given to the LLM.
