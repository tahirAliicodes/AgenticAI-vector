"""
session_store.py
------------------
Handles "cross-session sync": making sure memory persists not just
within one run of your script, but across different sessions — e.g.
you close PyCharm today, reopen tomorrow, start a new session_id, and
the agent can STILL recall things you told it yesterday.

HOW IT WORKS:
- Every run of your program gets a session_id (a timestamp-based string).
- Every message worth remembering long-term gets stored in VectorMemory,
  tagged with that session_id.
- When a NEW session starts, we do NOT replay yesterday's raw messages
  into context (that would defeat the point of compression). Instead we
  let vector recall pull in only what's RELEVANT to the current message,
  searching across ALL past sessions, not just the current one.
"""

import json  # reads/writes the small file that tracks known session IDs
import os  # checks whether that file exists yet
from datetime import datetime  # generates human-readable session IDs
from vector_memory import VectorMemory  # our vector store, defined in vector_memory.py


class SessionManager:
    """
    Tracks the current session and provides helpers to store/retrieve
    memories that span multiple sessions.
    """

    def __init__(self, sessions_file: str = "./sessions.json", memory: VectorMemory | None = None):
        self.sessions_file = sessions_file  # path to a small JSON file listing past sessions
        # Reuse an existing VectorMemory if one was passed in, otherwise create a new one.
        # Sharing ONE VectorMemory means every session writes into the SAME underlying
        # ChromaDB collection — which is exactly what makes "cross-session" recall possible.
        self.memory = memory or VectorMemory()
        self.session_id = self._start_new_session()  # every run of the program gets a fresh session_id

    def _start_new_session(self) -> str:
        """Create a new session ID and append it to the sessions file on disk."""
        # Human-readable + unique enough for a learning project, e.g. "session-2026-06-17-153000".
        session_id = f"session-{datetime.now().strftime('%Y-%m-%d-%H%M%S')}"

        # Load the existing list of past sessions, if the file already exists.
        sessions = []
        if os.path.exists(self.sessions_file):
            with open(self.sessions_file, "r") as f:
                sessions = json.load(f)

        sessions.append({"id": session_id, "started_at": datetime.now().isoformat()})

        # Write the updated list back so future runs can see this session existed.
        with open(self.sessions_file, "w") as f:
            json.dump(sessions, f, indent=2)

        return session_id

    def remember_for_session(self, text: str, role: str = "user") -> None:
        """Store text as a long-term memory, tagged with the CURRENT session_id."""
        self.memory.remember(text, metadata={"session_id": self.session_id, "role": role})

    def recall_across_sessions(self, query: str, k: int = 3) -> list[dict]:
        """
        Search memories from EVERY session (no metadata filter applied), so the
        agent can recall something said last week even though today's session_id differs.
        """
        return self.memory.recall(query, k=k)  # no `where` filter = search all sessions

    def recall_this_session(self, query: str, k: int = 3) -> list[dict]:
        """Search only within the current session — useful when you want to ignore older context."""
        return self.memory.recall(query, k=k, where={"session_id": self.session_id})
