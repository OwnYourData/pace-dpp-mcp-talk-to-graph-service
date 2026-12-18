"""Bounded LLM tool loop: the LLM picks MCP tools until it can answer or give up."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from jsonschema import ValidationError, validate

from .mcp_tools import ToolBackend, ToolCallError
from .prompts import ANSWER_SYSTEM, answer_message, system_prompt, user_message

logger = logging.getLogger(__name__)

LlmCall = Callable[[str, str], str]  # (system_prompt, user_message) -> raw text
MAX_INVALID_REPLIES = 1
MAX_ANSWER_ROWS = 50


@dataclass
class AgentResult:
    answered: bool
    answer: str = ""
    rows: Optional[List[Dict[str, Any]]] = None
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)


class ProtocolError(ValueError):
    pass


def parse_reply(raw: str) -> Dict[str, Any]:
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end <= start:
        raise ProtocolError("Reply must be a single JSON object.")
    try:
        reply = json.loads(raw[start : end + 1])
    except ValueError as exc:
        raise ProtocolError(f"Reply is not valid JSON: {exc}") from exc
    action = reply.get("action") if isinstance(reply, dict) else None
    if action == "call_tool":
        if not isinstance(reply.get("tool"), str) or not isinstance(reply.get("arguments", {}), dict):
            raise ProtocolError("call_tool needs a string 'tool' and an object 'arguments'.")
    elif action == "answer":
        if not isinstance(reply.get("answer"), str) or not reply["answer"].strip():
            raise ProtocolError("answer needs a non-empty string 'answer'.")
    elif action != "cannot_answer":
        raise ProtocolError("'action' must be call_tool, answer or cannot_answer.")
    return reply


def _rows(result: Any) -> Optional[List[Dict[str, Any]]]:
    if isinstance(result, dict) and "results" not in result and isinstance(result.get("result"), dict):
        result = result["result"]  # structured content wrapped as {"result": {...}}
    rows = result.get("results") if isinstance(result, dict) else None
    return rows if isinstance(rows, list) else None


async def run_agent(
    question: str,
    context: List[Dict[str, str]],
    backend: ToolBackend,
    llm_call: LlmCall,
    max_steps: int,
) -> AgentResult:
    schemas = {t["name"]: t["inputSchema"] for t in backend.tools}
    system = system_prompt(backend.tools)
    observations: List[Dict[str, Any]] = []
    tool_calls: List[Dict[str, Any]] = []
    last_rows: Optional[List[Dict[str, Any]]] = None
    feedback: Optional[str] = None
    invalid = 0
    gave_up = False

    logger.info("Agent started (max_steps=%d, context_turns=%d, tools=%d)", max_steps, len(context), len(schemas))
    for step in range(1, max_steps + 1):
        logger.info("Agent step %d/%d: asking LLM", step, max_steps)
        raw = await asyncio.to_thread(llm_call, system, user_message(question, context, observations, feedback))
        feedback = None
        try:
            reply = parse_reply(raw)
        except ProtocolError as exc:
            invalid += 1
            logger.warning("Agent step %d: invalid LLM reply: %s", step, exc)
            if invalid > MAX_INVALID_REPLIES:
                break
            feedback = str(exc)
            continue

        action = reply["action"]
        logger.info("Agent step %d: LLM action=%s", step, action)
        if action == "cannot_answer":
            gave_up = True
            break
        if action == "answer":
            if not tool_calls:  # never answer from the model's own knowledge
                logger.warning("Agent step %d: answer without any tool call rejected", step)
                break
            logger.info("Agent answered after %d tool call(s)", len(tool_calls))
            return AgentResult(True, reply["answer"].strip(), last_rows, tool_calls)

        name, arguments = reply["tool"], reply.get("arguments", {})
        logger.info("Agent step %d: calling tool %s with arguments=%s", step, name, arguments)
        if name not in schemas:
            logger.warning("Agent step %d: unknown tool %r", step, name)
            feedback = f"Unknown tool {name!r}. Use one of: {', '.join(schemas)}."
            continue
        try:
            validate(arguments, schemas[name])
            result = await backend.call(name, arguments)
        except ValidationError as exc:
            logger.warning("Agent step %d: invalid arguments for %s: %s (arguments=%s)", step, name, exc.message, arguments)
            feedback = f"Invalid arguments for {name}: {exc.message}"
            continue
        except ToolCallError as exc:
            logger.warning("Agent step %d: tool %s failed: %s (arguments=%s)", step, name, exc, arguments)
            observations.append({"tool": name, "arguments": arguments, "error": str(exc)})
            continue
        observations.append({"tool": name, "arguments": arguments, "result": result})
        rows = _rows(result)
        logger.info("Agent step %d: tool %s (arguments=%s) returned %s row(s)", step, name, arguments, len(rows) if rows is not None else "n/a")
        tool_calls.append({"tool": name, "arguments": arguments, "count": len(rows) if rows is not None else None})
        if rows is not None:
            last_rows = rows

    if last_rows and not gave_up:
        # Tools returned data but the LLM never produced an answer: write one from the rows.
        logger.info("Agent: no answer from loop, generating natural-language answer from %d row(s)", len(last_rows))
        try:
            text = await asyncio.to_thread(
                llm_call, ANSWER_SYSTEM, answer_message(question, last_rows, MAX_ANSWER_ROWS)
            )
        except Exception:
            logger.exception("Agent: answer generation failed")
            text = ""
        if text.strip():
            return AgentResult(True, text.strip(), last_rows, tool_calls)

    logger.info("Question not answerable after %d tool call(s).", len(tool_calls))
    return AgentResult(False, tool_calls=tool_calls)
