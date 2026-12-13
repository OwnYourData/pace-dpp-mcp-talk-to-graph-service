from mcp_talk_to_graph.agent import run_agent

from .fakes import CANNOT, FakeBackend, ScriptedLlm, answer, call_tool


async def run(llm, backend=None, steps=5, context=()):
    backend = backend or FakeBackend()
    return await run_agent("Who is Christoph?", list(context), backend, llm, steps), backend


async def test_tool_call_then_answer():
    result, backend = await run(ScriptedLlm(call_tool(), answer()))
    assert result.answered and result.answer == "Member m1."
    assert result.rows == [{"member": "urn:m1"}]
    assert backend.calls == [("find_eeg_member_by_name", {"first_name": "Christoph"})]
    assert result.tool_calls[0]["count"] == 1


async def test_cannot_answer():
    result, backend = await run(ScriptedLlm(CANNOT))
    assert not result.answered and backend.calls == []


async def test_answer_without_tool_call_is_rejected():
    result, _ = await run(ScriptedLlm(answer("Paris")))
    assert not result.answered


async def test_unknown_tool_feedback_then_recovers():
    llm = ScriptedLlm(call_tool(tool="nope"), call_tool(), answer())
    result, backend = await run(llm)
    assert result.answered
    assert "Unknown tool" in llm.user_messages[1]["feedback"]
    assert len(backend.calls) == 1


async def test_invalid_arguments_not_sent_to_tool():
    llm = ScriptedLlm({"action": "call_tool", "tool": "find_eeg_member_by_name", "arguments": {}}, CANNOT)
    result, backend = await run(llm)
    assert not result.answered and backend.calls == []
    assert "Invalid arguments" in llm.user_messages[1]["feedback"]


async def test_invalid_json_recovers_once():
    llm = ScriptedLlm("sure!", call_tool(), answer())
    result, _ = await run(llm)
    assert result.answered
    assert llm.user_messages[1]["feedback"]


async def test_invalid_json_twice_gives_up():
    result, _ = await run(ScriptedLlm("x", "y", call_tool()))
    assert not result.answered


async def test_fenced_json_is_accepted():
    result, _ = await run(ScriptedLlm("```json\n{\"action\": \"cannot_answer\"}\n```"))
    assert not result.answered


async def test_step_limit():
    result, backend = await run(ScriptedLlm(call_tool(), call_tool(), call_tool()), steps=3)
    assert not result.answered and len(backend.calls) == 3


async def test_tool_error_is_observation():
    llm = ScriptedLlm(call_tool(), CANNOT)
    result, _ = await run(llm, FakeBackend(error="boom"))
    assert not result.answered
    assert llm.user_messages[1]["observations"][0]["error"] == "boom"


async def test_context_is_passed():
    llm = ScriptedLlm(CANNOT)
    await run(llm, context=[{"question": "q", "answer": "a"}])
    assert llm.user_messages[0]["context"] == [{"question": "q", "answer": "a"}]
