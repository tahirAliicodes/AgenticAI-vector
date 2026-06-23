"""
context_compressor.py
-----------------------
PROBLEM THIS SOLVES:
Every LLM has a finite context window. If your agent keeps appending
every single message to the prompt forever, you'll either hit the
context limit or pay extra latency reprocessing a huge wall of text
on every single turn.

SOLUTION — CONTEXT COMPRESSION:
Once the conversation grows past a certain size, we take the OLDER
messages and ask the LLM to compress them into a short running
summary, while keeping only the most RECENT messages verbatim. The
summary preserves the gist (e.g. "user is building a FastAPI agent,
prefers concise answers") without keeping every word.

HOW THIS DIFFERS FROM vector_memory.py:
Vector memory is for retrieving SPECIFIC relevant facts on demand from
anywhere in history (including past sessions). Compression is about
keeping the ACTIVE conversation window short so every turn stays fast
and fits inside the model's context limit. Stage 4's full design uses
BOTH together — see memory_agent.py.
"""

import requests  # used to call Ollama's local chat endpoint directly for summarization


class ContextCompressor:
    """
    Manages a rolling conversation window: keeps the last N messages
    verbatim, and folds everything older into one running summary.
    """

    def __init__(self, model: str = "llama3.1", base_url: str = "http://localhost:11434", keep_recent: int = 6):
        self.model = model  # which Ollama model to use for summarizing — reuse your existing chat model
        self.base_url = base_url  # local Ollama server address
        self.keep_recent = keep_recent  # how many of the newest messages always stay word-for-word
        self.summary = ""  # the running summary of everything older than the recent window; starts empty

    def add_and_compress(self, messages: list[dict]) -> list[dict]:
        """
        Given the full message history so far, return a SHORTER version:
        [summary message, if any] + [last `keep_recent` messages].

        Parameters:
            messages: list of {"role": "user"/"assistant", "content": str}

        Returns:
            a trimmed list of messages, safe to send to the LLM as the prompt
        """
        # If the conversation is still short, there's nothing to compress yet.
        if len(messages) <= self.keep_recent:
            return messages

        # Split into the "old" part (needs compressing) and "recent" part (kept verbatim).
        old_messages = messages[: -self.keep_recent]
        recent_messages = messages[-self.keep_recent:]

        # Flatten the old messages into one block of plain text for the summarizer prompt.
        old_text = "\n".join(f"{m['role']}: {m['content']}" for m in old_messages)

        # Ask the LLM to fold the old text INTO the existing summary (not replace it),
        # so information doesn't get lost across many rounds of summarizing-a-summary.
        summary_prompt = (
            "Update the running summary of this conversation given new content. "
            "Keep it short (3-5 sentences) but preserve key facts, decisions, and user preferences.\n\n"
            f"EXISTING SUMMARY:\n{self.summary or '(none yet)'}\n\n"
            f"NEW CONTENT TO FOLD IN:\n{old_text}\n\n"
            "UPDATED SUMMARY:"
        )

        # Call Ollama's chat endpoint to produce the new summary. We send one
        # user-role message because this is an internal utility call, not part
        # of the conversation the user actually sees.
        response = requests.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": summary_prompt}],
                "stream": False,  # we want the whole summary back at once, not streamed token-by-token
            },
        )
        response.raise_for_status()  # raise an error if Ollama failed, so problems don't fail silently
        self.summary = response.json()["message"]["content"].strip()  # save updated summary for next call

        # Rebuild the trimmed message list: a synthetic system message carrying
        # the summary, followed by the verbatim recent messages.
        compressed = [{"role": "system", "content": f"Conversation summary so far: {self.summary}"}]
        compressed.extend(recent_messages)
        return compressed
