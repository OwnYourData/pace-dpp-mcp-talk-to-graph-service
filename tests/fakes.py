import json
from contextlib import asynccontextmanager

from mcp_talk_to_graph.mcp_tools import ToolCallError

TOOLS = [
    {
        "name": "find_eeg_member_by_name",
        "description": "Find EEG members by first name.",
        "inputSchema": {
            "type": "object",
            "properties": {"first_name": {"type": "string"}},
            "required": ["first_name"],
        },
    }
]


class FakeBackend:
    def __init__(self, result=None, error=None):
        self.tools = TOOLS
        self.calls = []
        self._result = result if result is not None else {"count": 1, "truncated": False, "results": [{"member": "urn:m1"}]}
        self._error = error

    async def call(self, name, arguments):
        self.calls.append((name, arguments))
        if self._error:
            raise ToolCallError(self._error)
        return self._result


class ScriptedLlm:
    """Returns the scripted replies in order; records the user messages."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.user_messages = []

    def __call__(self, system, user):
        self.user_messages.append(json.loads(user))
        reply = self.replies.pop(0)
        return reply if isinstance(reply, str) else json.dumps(reply)


def call_tool(first_name="Christoph", tool="find_eeg_member_by_name"):
    return {"action": "call_tool", "tool": tool, "arguments": {"first_name": first_name}}


def answer(text="Member m1."):
    return {"action": "answer", "answer": text}


CANNOT = {"action": "cannot_answer"}


def connector(backend=None, error=None):
    @asynccontextmanager
    async def _connect(url):
        if error:
            raise error
        yield backend

    return _connect
