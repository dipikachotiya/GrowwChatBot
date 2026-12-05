"""P5a — in-memory session context keyed by a SHA-256 session hash.

Only the last resolved fund and intent are stored, for anaphora inheritance.
Question and answer text are never stored. The TTL is checked on every access.
"""

from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import dataclass
from typing import Callable

from app.config import settings
from app.logging import get_logger
from app.models.schemas import Intent

log = get_logger(__name__)


@dataclass
class SessionState:
    last_fund: str | None
    last_intent: Intent | None
    expires_at: float


class SessionStore:
    """Thread-safe, TTL-bounded session store with hashed keys."""

    def __init__(
        self,
        *,
        ttl_s: float | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.ttl_s = settings.session_ttl_s if ttl_s is None else ttl_s
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._states: dict[str, SessionState] = {}

    @staticmethod
    def hash_session(session_id: str) -> str:
        return hashlib.sha256(session_id.encode("utf-8")).hexdigest()

    def _prune_locked(self) -> None:
        now = self._clock()
        expired = [key for key, state in self._states.items() if state.expires_at <= now]
        for key in expired:
            self._states.pop(key, None)

    def get(self, session_id: str | None) -> SessionState | None:
        if not session_id:
            return None
        key = self.hash_session(session_id)
        with self._lock:
            self._prune_locked()
            state = self._states.get(key)
            if state is None:
                return None
            state.expires_at = self._clock() + self.ttl_s
            return state

    def get_last_fund(self, session_id: str | None) -> str | None:
        state = self.get(session_id)
        return state.last_fund if state else None

    def remember(
        self,
        session_id: str | None,
        *,
        fund_slug: str | None,
        intent: Intent | None = None,
    ) -> None:
        if not session_id:
            return
        key = self.hash_session(session_id)
        with self._lock:
            self._prune_locked()
            self._states[key] = SessionState(
                last_fund=fund_slug,
                last_intent=intent,
                expires_at=self._clock() + self.ttl_s,
            )
        log.debug(
            "session_remembered",
            session=key[:12],
            fund_slug=fund_slug,
            intent=intent.value if intent else None,
        )

    def clear(self, session_id: str | None) -> None:
        if not session_id:
            return
        key = self.hash_session(session_id)
        with self._lock:
            self._states.pop(key, None)

    def reset(self) -> None:
        """Test helper: drop every session."""
        with self._lock:
            self._states.clear()

    def __len__(self) -> int:
        with self._lock:
            self._prune_locked()
            return len(self._states)


SESSION_STORE = SessionStore()


__all__ = ["SESSION_STORE", "SessionState", "SessionStore"]
