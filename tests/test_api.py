import pytest
from fastapi.testclient import TestClient

from mcp_talk_to_graph.api import NOT_ANSWERABLE, create_app
from mcp_talk_to_graph.config import Settings
from mcp_talk_to_graph.llm import LlmError
from mcp_talk_to_graph.mcp_tools import McpUnavailableError

from .fakes import CANNOT, FakeBackend, ScriptedLlm, answer, call_tool, connector


def make(llm, **kw):
    app = create_app(Settings(), llm_call=llm, connector=connector(FakeBackend(), **kw))
    return TestClient(app)


def session(client):
    return client.post("/api/sessions", json={}).json()["sessionId"]


def ask(client, sid, question="Who is Christoph?", **extra):
    return client.post("/api/talk-to-data", json={"question": question, "sessionId": sid, **extra})


def test_ping():
    assert make(ScriptedLlm()).get("/api/ping").text == "Server running"


def test_session_lifecycle():
    client = make(ScriptedLlm())
    created = client.post("/api/sessions", json={})
    assert created.status_code == 201 and created.json()["ontologies"] == []
    sid = created.json()["sessionId"]
    assert client.get(f"/api/sessions/{sid}").json()["conversationHistory"] == []
    assert client.get("/api/sessions/unknown").status_code == 404


def test_answered_matches_frontend_shape():
    client = make(ScriptedLlm(call_tool(), answer()))
    body = ask(client, session(client)).json()
    assert body["status"] == "success" and body["response"] == "Member m1."
    assert body["data"] == {"query_results": [{"member": "urn:m1"}]}
    assert "sparql_query" not in body["data"]
    assert [m["role"] for m in body["conversationHistory"]] == ["user", "assistant"]


def test_not_answerable_is_http_200_with_fixed_text():
    client = make(ScriptedLlm(CANNOT))
    res = ask(client, session(client))
    body = res.json()
    assert res.status_code == 200
    assert body["status"] == "error" and body["errorCode"] == "QUESTION_NOT_ANSWERABLE"
    assert body["response"] == NOT_ANSWERABLE and body["data"] is None


def test_follow_up_uses_only_answered_turns():
    llm = ScriptedLlm(call_tool(), answer(), CANNOT, CANNOT)
    client = make(llm)
    sid = session(client)
    ask(client, sid, "first")
    ask(client, sid, "unanswerable")
    ask(client, sid, "third")
    assert llm.user_messages[-1]["context"] == [{"question": "first", "answer": "Member m1."}]


def test_adjusted_query_rejected():
    client = make(ScriptedLlm())
    res = ask(client, session(client), adjusted_query="SELECT * WHERE {?s ?p ?o}")
    assert res.status_code == 400 and res.json()["errorCode"] == "ADJUSTED_QUERY_NOT_SUPPORTED"


@pytest.mark.parametrize("question", ["", "   ", "x" * 5000, 42])
def test_invalid_question(question):
    client = make(ScriptedLlm())
    res = ask(client, session(client), question)
    assert res.status_code == 400 and res.json()["errorCode"] == "INVALID_QUESTION"


def test_unknown_session_and_missing_session_id():
    client = make(ScriptedLlm())
    assert ask(client, "nope").status_code == 404
    assert client.post("/api/talk-to-data", json={"question": "q"}).status_code == 400


def test_mcp_unavailable_is_502():
    client = make(ScriptedLlm(), error=McpUnavailableError("down"))
    assert ask(client, session(client)).status_code == 502


def test_llm_unavailable_is_503():
    def broken(system, user):
        raise LlmError("no key")

    client = make(broken)
    res = ask(client, session(client))
    assert res.status_code == 503 and res.json()["errorCode"] == "LLM_UNAVAILABLE"
