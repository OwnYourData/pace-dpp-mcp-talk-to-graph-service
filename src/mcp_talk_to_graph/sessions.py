"""In-memory sessions: chat history and the last answered turns used as follow-up context."""

from __future__ import annotations

import logging
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class Session:
    id: str
    history: List[Dict[str, str]] = field(default_factory=list)
    turns: Deque[Dict[str, str]] = field(default_factory=deque)


class SessionStore:
    def __init__(self, context_turns: int) -> None:
        self._sessions: Dict[str, Session] = {}
        self._context_turns = context_turns

    def create(self, session_id: Optional[str] = None) -> Session:
        sid = session_id or str(uuid.uuid4())
        if sid in self._sessions:
            logger.info("Session %s already exists; reusing", sid)
        else:
            logger.info("Session %s created", sid)
        return self._sessions.setdefault(sid, Session(id=sid))

    def get(self, session_id: str) -> Optional[Session]:
        return self._sessions.get(session_id)

    def context(self, session: Session) -> List[Dict[str, str]]:
        return list(session.turns)[-self._context_turns:] if self._context_turns > 0 else []

    def record(self, session: Session, question: str, answer: str, answered: bool) -> None:
        logger.info("Session %s: recording turn (answered=%s)", session.id, answered)
        session.history.append({"role": "user", "content": question})
        session.history.append({"role": "assistant", "content": answer})
        if answered:
            session.turns.append({"question": question, "answer": answer})
            while len(session.turns) > max(self._context_turns, 0):
                session.turns.popleft()
