import httpx
import pytest

from mcp_talk_to_graph import llm
from mcp_talk_to_graph.llm import LlmClient, LlmError
from mcp_talk_to_graph.text import InvalidQuestionError, sanitize_question


def fake_post(payload, status=200, seen=None):
    def post(url, headers=None, json=None, timeout=None):
        if seen is not None:
            seen.update(url=url, headers=headers, json=json)
        return httpx.Response(status, json=payload, request=httpx.Request("POST", url))

    return post


def test_openai_compatible(monkeypatch):
    seen = {}
    monkeypatch.setattr(llm.httpx, "post", fake_post({"choices": [{"message": {"content": "hi"}}]}, seen=seen))
    client = LlmClient(provider="ollama", model="m")
    assert client.call("sys", "usr") == "hi"
    assert seen["url"] == "http://localhost:11434/v1/chat/completions"
    assert seen["json"]["messages"][0] == {"role": "system", "content": "sys"}


def test_anthropic(monkeypatch):
    seen = {}
    monkeypatch.setattr(llm.httpx, "post", fake_post({"content": [{"text": "hi"}]}, seen=seen))
    assert LlmClient(provider="anthropic", model="m", api_key="k").call("sys", "usr") == "hi"
    assert seen["url"].endswith("/messages") and seen["json"]["system"] == "sys"
    assert seen["headers"]["x-api-key"] == "k"


def test_http_error_becomes_llm_error(monkeypatch):
    monkeypatch.setattr(llm.httpx, "post", fake_post({}, status=500))
    with pytest.raises(LlmError):
        LlmClient(provider="ollama").call("s", "u")


def test_misconfiguration():
    with pytest.raises(LlmError):
        LlmClient(provider="openai", api_key="")
    with pytest.raises(LlmError):
        LlmClient(provider="nope")


def test_sanitize_question():
    assert sanitize_question("  a\u200b \n b ") == "a b"
    with pytest.raises(InvalidQuestionError):
        sanitize_question("\u200b ")
