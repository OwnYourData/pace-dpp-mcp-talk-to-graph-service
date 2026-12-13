"""Runtime settings, loaded from environment variables only."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    return int(raw) if raw else default


@dataclass(frozen=True)
class Settings:
    mcp_url: str = "http://localhost:8001/mcp"
    port: int = 8002
    max_steps: int = 5
    context_turns: int = 3

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            mcp_url=os.getenv("MCP_URL", "").strip() or cls.mcp_url,
            port=_int("PORT", cls.port),
            max_steps=_int("AGENT_MAX_STEPS", cls.max_steps),
            context_turns=_int("CONVERSATION_CONTEXT_TURNS", cls.context_turns),
        )
