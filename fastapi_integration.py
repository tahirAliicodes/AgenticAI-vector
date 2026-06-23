"""
fastapi_integration.py
------------------------
Stage 1 gave you a FastAPI streaming chat server talking to Ollama.
This file shows the MINIMAL changes needed to bolt Stage 4's memory
system onto that pattern. It's not meant to replace your Stage 1
server — copy the pieces you need into it.

KEY IDEA:
HTTP is stateless, so unlike memory_agent.py's while-loop, a FastAPI
server can't keep `history` as a plain Python variable across requests
(it would reset whenever the server restarts, and would mix up
different users/sessions if more than one person used it at once).
Instead, the CLIENT sends a session_id with every request, and we use
it to keep each conversation's state separate while still sharing one
underlying long-term VectorMemory.
"""

from fastapi import FastAPI  # the web framework you already used in Stage 1
from pydantic import BaseModel  # for request/response validation, same as Stage 3
import requests  # to call Ollama, same as your existing server

from session_store import SessionManager  # cross-session memory tracking
from vector_memory import VectorMemory  # shared long-term memory store
from context_compressor import ContextCompressor  # keeps each session's window short

app = FastAPI()  # same pattern as your Stage 1 app

# One shared VectorMemory for the whole server process — every session_id writes
# into this same ChromaDB collection, which is what enables cross-session recall.
shared_memory = VectorMemory()

# In-memory per-session state. NOTE: this resets if the server restarts — for a
# learning project that's fine; Stage11 (Production Deployment) is where you'd
# move this into Redis or a database for real persistence across server restarts.
session_histories: dict[str, list[dict]] = {}
session_compressors: dict[str, ContextCompressor] = {}


class ChatRequest(BaseModel):
    """Defines the shape of an incoming chat request — validated automatically by Pydantic."""
    session_id: str  # the client picks/generates this and reuses it across a conversation
    message: str  # the user's new message


class ChatResponse(BaseModel):
    """Defines the shape of the response we send back."""
    reply: str  # the assistant's reply text
    recalled_memories: list[str]  # what we pulled from long-term memory, for transparency/debugging


@app.post("/chat", response_model=ChatResponse)
def chat_with_memory(req: ChatRequest) -> ChatResponse:
    """
    A memory-aware chat endpoint. Compare this to your Stage 1 endpoint:
    the Ollama call itself is unchanged — what's new is the memory
    plumbing around it.
    """
    # Get (or create) this session's SessionManager. We reuse `shared_memory`
    # so every session reads/writes the SAME long-term store.
    # A real SessionManager normally starts a brand-new session_id itself;
    # here we override it with the client-provided one so the SAME conversation
    # maps to the SAME session_id across multiple HTTP requests.
    session = SessionManager(memory=shared_memory)
    session.session_id = req.session_id  # use the client's session_id instead of a freshly generated one

    # Get (or create) this session's compressor and in-RAM history.
    if req.session_id not in session_histories:
        session_histories[req.session_id] = []
        session_compressors[req.session_id] = ContextCompressor(keep_recent=6)
    history = session_histories[req.session_id]
    compressor = session_compressors[req.session_id]

    # Same 5-step flow as memory_agent.py, just inside a request handler instead of a while-loop.
    session.remember_for_session(req.message, role="user")
    recalled = session.recall_across_sessions(req.message, k=3)
    compressed_history = compressor.add_and_compress(history)

    messages = list(compressed_history)
    if recalled:
        memory_lines = "\n".join(f"- {m['text']}" for m in recalled)
        messages.append({"role": "system", "content": f"Relevant past context:\n{memory_lines}"})
    messages.append({"role": "user", "content": req.message})

    ollama_response = requests.post(
        "http://localhost:11434/api/chat",
        json={"model": "llama3.1", "messages": messages, "stream": False},
    )
    ollama_response.raise_for_status()
    reply = ollama_response.json()["message"]["content"]

    # Update this session's state and long-term memory for next time.
    history.append({"role": "user", "content": req.message})
    history.append({"role": "assistant", "content": reply})
    session.remember_for_session(reply, role="assistant")

    return ChatResponse(reply=reply, recalled_memories=[m["text"] for m in recalled])
