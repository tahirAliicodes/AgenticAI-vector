# Stage 4 — Memory + State Management

Local, free, no paid APIs. Built on top of your existing Ollama + FastAPI + Pydantic + Rich stack.

## What's in here

| File | Role |
|---|---|
| `embeddings.py` | Turns text into vectors using a local Ollama embedding model |
| `vector_memory.py` | Wraps ChromaDB: `remember(text)` / `recall(query)` |
| `context_compressor.py` | Keeps the active prompt window short by summarizing old turns |
| `session_store.py` | Tags memories with a session_id and enables cross-session recall |
| `memory_agent.py` | Runnable CLI demo combining all of the above |
| `fastapi_integration.py` | Shows how to add a memory-aware endpoint to a Stage 1-style server |

## Setup

```bash
pip install -r requirements.txt
ollama pull nomic-embed-text   # embedding model — separate from your chat model
ollama pull llama3.1           # you likely already have this from Stages 1-3
```

## The three concepts, and why they're separate

**Vector memory** (`vector_memory.py`) answers "what relevant thing did I learn before?"
It converts text into vectors and does nearest-neighbor search, so the agent can recall
something even if today's wording doesn't match yesterday's wording at all.

**Context compression** (`context_compressor.py`) answers "how do I keep today's conversation
from blowing past the context window?" It has nothing to do with long-term recall — it's
purely about keeping the *active* prompt short by folding old turns into a running summary.

**Cross-session sync** (`session_store.py`) answers "how does memory survive between separate
runs of my program?" It tags every memory with a session_id and writes to a ChromaDB
collection that's persisted to disk (`./chroma_memory/`), so a new process can still query
memories written by an old one.

A full agent typically uses all three together: compression keeps *this turn's* prompt
small, vector memory pulls in *specific relevant facts* from anywhere (including past
sessions), and the session store is what makes "anywhere" include yesterday.

## Try it

```bash
python memory_agent.py
```

Tell it something specific (e.g. "I'm using ChromaDB with nomic-embed-text for this
project"), then type `exit`. Run it again — it'll print a *new* session_id, but if you
ask a related question, you should see it recall that detail from the previous session.
You can confirm what's stored by inspecting `chroma_memory/` (Chroma's on-disk database)
or by calling `VectorMemory().count()` from a Python shell.

## Wiring into your Stage 1 server

`fastapi_integration.py` shows the pattern: the client sends a `session_id` with each
request (instead of relying on an in-process Python variable, which would reset on
restart and mix up concurrent users). Copy the relevant pieces into your existing
streaming server — the Ollama call itself doesn't change, only the memory plumbing
around it.

## Notes / things to know going in

- **ChromaDB vs FAISS**: your roadmap mentioned both. ChromaDB was used here because it
  handles persistence, metadata filtering, and the embedding-function interface out of
  the box — less boilerplate for a first pass. FAISS is a lower-level, faster library
  that's worth revisiting later if you outgrow Chroma or want to understand the raw
  nearest-neighbor algorithms directly.
- **Compression quality**: `ContextCompressor` calls your chat model itself to summarize.
  That's an extra LLM call per compression — fine for learning, but something to be
  aware of for latency/cost once you're not running fully local.
- **In `fastapi_integration.py`**, `session_histories` is a plain Python dict, so it
  resets on server restart. That's intentional for now — Stage 11 (Production
  Deployment) is the natural place to swap it for Redis or a database.
- **Distance, not similarity**: `recall()` returns a `distance` field — smaller means
  more relevant (it's a vector distance, not a 0-1 similarity score). Worth printing
  these while you experiment so you get a feel for what "relevant enough" looks like
  with your embedding model.

## Natural next step into Stage 5

Stage 5 (ReAct loops, plan-and-execute, self-reflection) will want to call `recall()`
as a **tool** the agent decides to invoke mid-reasoning, rather than something injected
automatically before every call. Worth keeping `VectorMemory` exactly as-is — it already
exposes the right interface (`remember` / `recall`) to wrap as a tool definition similar
to your Stage 3 weather/calculator/time tools.
