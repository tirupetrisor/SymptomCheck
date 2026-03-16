import uuid
import time
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class DiagnosticSession:
    session_id: str
    observed: Dict[str, int]
    asked_symptoms: List[str]
    question_count: int
    created_at: float
    last_active: float
    MAX_QUESTIONS: int = 10
    CONFIDENCE_THRESHOLD: float = 0.80

    def record_answer(self, symptom: str, answer: Optional[int]) -> None:
        """
        Înregistrează răspunsul utilizatorului.
        answer=1 → simptom prezent
        answer=0 → simptom absent
        answer=None → "Nu știu" — simptomul e ignorat complet din observed
        """
        self.asked_symptoms.append(symptom)
        self.question_count += 1
        self.touch()
        if answer is not None:
            self.observed[symptom] = answer

    def should_stop(self, posteriors: Dict[str, float]) -> bool:
        if self.question_count >= self.MAX_QUESTIONS:
            return True
        if posteriors and max(posteriors.values()) >= self.CONFIDENCE_THRESHOLD:
            return True
        return False

    def touch(self) -> None:
        self.last_active = time.time()


class SessionManager:
    SESSION_TTL_SECONDS: int = 1800  # 30 minute

    def __init__(self):
        self._sessions: Dict[str, DiagnosticSession] = {}
        self._lock = threading.Lock()

    def create_session(self) -> DiagnosticSession:
        now = time.time()
        sess = DiagnosticSession(
            session_id=str(uuid.uuid4()),
            observed={},
            asked_symptoms=[],
            question_count=0,
            created_at=now,
            last_active=now,
        )
        with self._lock:
            self._sessions[sess.session_id] = sess
        return sess

    def get_session(self, session_id: str) -> Optional[DiagnosticSession]:
        with self._lock:
            sess = self._sessions.get(session_id)
        if sess is None:
            return None
        if time.time() - sess.last_active > self.SESSION_TTL_SECONDS:
            self.delete_session(session_id)
            return None
        return sess

    def delete_session(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def cleanup_expired(self) -> int:
        now = time.time()
        with self._lock:
            expired = [
                sid for sid, sess in self._sessions.items()
                if now - sess.last_active > self.SESSION_TTL_SECONDS
            ]
            for sid in expired:
                del self._sessions[sid]
        return len(expired)
