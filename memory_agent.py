"""
memory_agent.py
-----------------
A runnable demo that ties every Stage 4 piece together into one loop:

  user message
       |
       v
  [1] store the message in vector memory, tagged with this session   (session_store.py)
       |
       v
  [2] recall relevant memories from ANY past session                  (session_store.py -> vector_memory.py)
       |
       v
  [3] compress the active conversation window if it's grown too long  (context_compressor.py)
       |
       v
  [4] build the final prompt = compressed history + recalled memories + new message
       |
       v
  [5] send it to Ollama (llama3.1) and print the reply with Rich

RUN IT:
    python memory_agent.py
Type 'exit' to quit. Run it once, say something memorable, quit, then
run it again and ask about it — you'll see vector recall pull it back
in from the PREVIOUS session, proving cross-session memory works.
"""

import requests  # calls Ollama's chat endpoint for the actual reply
from rich.console import Console  # nice colored terminal output, consistent with your Stages 1-3 stack
from rich.markdown import Markdown  # renders the assistant's reply as formatted markdown

from session_store import SessionManager  # cross-session memory tracking
from context_compressor import ContextCompressor  # keeps the active prompt window short

console = Console()  # single Rich console instance used for all printing below

OLLAMA_URL = "http://localhost:11434"  # your local Ollama server address
CHAT_MODEL = "llama3.1"  # the model you already pulled and used in Stages 1-3


def build_prompt(history: list[dict], recalled_memories: list[dict], user_message: str) -> list[dict]:
    """
    Assemble the final message list to send to the LLM:
    compressed history + a synthetic system message listing recalled
    memories + the brand-new user message.
    """
    messages = list(history)  # copy so we never mutate the caller's list by accident

    if recalled_memories:
        # Turn recalled memories into a short bullet list the model can actually use.
        memory_lines = "\n".join(f"- {m['text']}" for m in recalled_memories)
        messages.append({
            "role": "system",
            "content": f"Relevant things you remember from past conversations:\n{memory_lines}",
        })

    messages.append({"role": "user", "content": user_message})
    return messages


def chat(messages: list[dict]) -> str:
    """Send messages to Ollama and return the assistant's full reply text (kept non-streaming for clarity)."""
    response = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={"model": CHAT_MODEL, "messages": messages, "stream": False},
    )
    response.raise_for_status()  # surface Ollama errors loudly instead of failing silently
    return response.json()["message"]["content"]


def main():
    # Set up memory + compression — both persist to disk automatically, no extra wiring needed.
    session = SessionManager()  # opens/creates the ChromaDB collection and records a new session_id
    compressor = ContextCompressor(model=CHAT_MODEL, keep_recent=6)  # keep the last 6 messages verbatim
    history: list[dict] = []  # the in-RAM running list of THIS session's messages (not yet compressed)

    console.print(f"[bold green]Memory agent ready.[/bold green] Session: {session.session_id}")
    console.print("Type 'exit' to quit.\n")

    while True:
        user_message = console.input("[bold cyan]You:[/bold cyan] ")
        if user_message.strip().lower() == "exit":
            break

        # Step 1: permanently store this message in vector memory, tagged with this session.
        session.remember_for_session(user_message, role="user")

        # Step 2: search ALL past sessions for anything semantically relevant to this message.
        recalled = session.recall_across_sessions(user_message, k=3)

        # Step 3: compress the in-RAM history once it grows past the keep_recent threshold.
        compressed_history = compressor.add_and_compress(history)

        # Step 4: combine compressed history + recalled memories + the new message into one prompt.
        prompt_messages = build_prompt(compressed_history, recalled, user_message)

        # Step 5: get the reply from the local LLM and display it.
        reply = chat(prompt_messages)
        console.print("[bold magenta]Agent:[/bold magenta]")
        console.print(Markdown(reply))

        # Update the in-RAM history with both turns, so the compressor sees the full picture next time.
        history.append({"role": "user", "content": user_message})
        history.append({"role": "assistant", "content": reply})

        # Also store the assistant's own reply in vector memory, so future sessions can recall
        # what the AGENT said, not only what the user said.
        session.remember_for_session(reply, role="assistant")


if __name__ == "__main__":
    main()
