"""FastAPI app, compatible with the talk-to-graph-frontend (without adjusted_query)."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any, Callable, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse

from .agent import LlmCall, run_agent
from .config import Settings
from .llm import LlmClient, LlmError
from .mcp_tools import McpUnavailableError, connect
from .sessions import SessionStore
from .text import InvalidQuestionError, sanitize_question

logger = logging.getLogger(__name__)

NOT_ANSWERABLE = "The question cannot be answered with the available data interfaces."

Connector = Callable[[str], Any]  # url -> async context manager yielding a ToolBackend


def _error(status: int, code: str, message: str, session_id: Optional[str] = None) -> JSONResponse:
    return JSONResponse(
        {"response": message, "sessionId": session_id, "status": "error", "errorCode": code, "data": None},
        status_code=status,
    )


def create_app(
    settings: Optional[Settings] = None,
    llm_call: Optional[LlmCall] = None,
    connector: Connector = connect,
) -> FastAPI:
    settings = settings or Settings.from_env()
    logger.info("Creating app (mcp_url=%s)", settings.mcp_url)
    sessions = SessionStore(settings.context_turns)
    app = FastAPI(title="mcp-talk-to-graph-service")
    llm: dict = {}

    def get_llm() -> LlmCall:
        if llm_call is not None:
            return llm_call
        if "client" not in llm:
            llm["client"] = LlmClient()
        return llm["client"].call

    @app.get("/api/ping", response_class=PlainTextResponse)
    async def ping() -> str:
        logger.debug("GET /api/ping")
        return "Server running"

    @app.post("/api/sessions")
    async def create_session(request: Request) -> JSONResponse:
        logger.info("POST /api/sessions")
        body = await _json(request)
        sid = body.get("sessionId") if isinstance(body, dict) else None
        if sid is not None and not isinstance(sid, str):
            return JSONResponse({"error": "sessionId must be a string", "status": "error"}, status_code=400)
        session = sessions.create(sid or None)
        return JSONResponse({"sessionId": session.id, "status": "success", "ontologies": []}, status_code=201)

    @app.get("/api/sessions/{session_id}")
    async def get_session(session_id: str) -> JSONResponse:
        logger.info("GET /api/sessions/%s", session_id)
        session = sessions.get(session_id)
        if session is None:
            logger.warning("Session %s not found", session_id)
            return _error(404, "SESSION_NOT_FOUND", "Session not found. Start a session first.", session_id)
        return JSONResponse(
            {"sessionId": session.id, "status": "success", "ontologies": [], "conversationHistory": session.history}
        )

    @app.post("/api/talk-to-data")
    async def talk_to_data(request: Request) -> JSONResponse:
        logger.info("POST /api/talk-to-data")
        body = await _json(request)
        if not isinstance(body, dict):
            return JSONResponse({"error": "Request body is required", "status": "error"}, status_code=400)
        sid = body.get("sessionId")
        if not isinstance(sid, str) or not sid:
            return JSONResponse({"error": "sessionId is required", "status": "error"}, status_code=400)
        if body.get("adjusted_query") is not None:
            logger.warning("Session %s: adjusted_query rejected", sid)
            return _error(400, "ADJUSTED_QUERY_NOT_SUPPORTED", "adjusted_query is not supported.", sid)
        session = sessions.get(sid)
        if session is None:
            logger.warning("Session %s not found", sid)
            return _error(404, "SESSION_NOT_FOUND", "Session not found. Start a session first.", sid)
        try:
            question = sanitize_question(body.get("question"))
        except InvalidQuestionError as exc:
            logger.warning("Session %s: invalid question: %s", sid, exc)
            return _error(400, "INVALID_QUESTION", str(exc), sid)

        logger.info("Session %s: question accepted (%d chars)", sid, len(question))
        try:
            async with connector(settings.mcp_url) as backend:
                result = await run_agent(
                    question, sessions.context(session), backend, get_llm(), settings.max_steps
                )
        except McpUnavailableError:
            logger.error("Session %s: MCP unavailable", sid)
            return _error(502, "MCP_UNAVAILABLE", "The data interface is not reachable.", sid)
        except LlmError:
            logger.exception("LLM unavailable")
            return _error(503, "LLM_UNAVAILABLE", "The language model is not available.", sid)
        except Exception:
            logger.exception("Unhandled error in talk-to-data")
            return _error(500, "INTERNAL_ERROR", "An internal error occurred.", sid)

        logger.info("Session %s: answered=%s, tool_calls=%d", sid, result.answered, len(result.tool_calls))
        answer = result.answer if result.answered else NOT_ANSWERABLE
        sessions.record(session, question, answer, result.answered)
        payload = {
            "response": answer,
            "sessionId": sid,
            "status": "success" if result.answered else "error",
            "data": {"query_results": result.rows or []} if result.answered else None,
            "toolCalls": result.tool_calls,
            "conversationHistory": session.history,
        }
        if not result.answered:
            payload["errorCode"] = "QUESTION_NOT_ANSWERABLE"
        return JSONResponse(payload)

    return app


async def _json(request: Request) -> Any:
    try:
        return await request.json()
    except ValueError:
        return None
