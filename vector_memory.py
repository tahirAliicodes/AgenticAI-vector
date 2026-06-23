"""
vector_memory.py
-----------------
This file wraps ChromaDB so the rest of your agent code never has to
think about embeddings, collections, or vector math directly — it just
calls remember() and recall().

CONCEPT RECAP:
"Vector memory" means: instead of storing raw text in a Python list and
searching it with exact string matching (or not searching it at all,
just keeping a sliding window of recent turns), we convert every memory
into a vector — a point in high-dimensional space — and store it in a
database optimized for "find the nearest points to this query vector,"
i.e. semantic similarity search. This lets your agent recall something
relevant even when the user's new message shares no exact words with
the stored memory.
"""

import chromadb  # the vector database library
from embeddings import OllamaEmbeddingFunction  # our custom embedder, defined in embeddings.py
import uuid  # generates unique IDs for each memory we store
import time  # timestamps memories so we know when they were created


class VectorMemory:
    """
    A thin wrapper around a single ChromaDB collection representing
    one agent's long-term memory store.
    """

    def __init__(self, persist_directory: str = "./chroma_memory", collection_name: str = "agent_memory"):
        # PersistentClient writes the database to disk so memories survive
        # restarts — this is what makes memory "cross-session": close your
        # script, reopen it tomorrow, and the same memories are still there.
        self.client = chromadb.PersistentClient(path=persist_directory)

        # get_or_create_collection either opens an existing collection (if this
        # is not the first run) or creates a brand-new one (if it is). A
        # "collection" in Chroma is roughly like a table in SQL: a named bucket
        # of vectors + the original text + metadata.
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=OllamaEmbeddingFunction(),  # tells Chroma HOW to turn text into vectors
        )

    def remember(self, text: str, metadata: dict | None = None) -> str:
        """
        Store a new memory.

        Parameters:
            text: the content to remember (a fact, a past message, a summary, etc.)
            metadata: optional extra info to attach (e.g. session_id, role) —
                      useful for filtering recall later

        Returns:
            the unique ID assigned to this memory
        """
        memory_id = str(uuid.uuid4())  # random unique ID for this specific memory

        # Always stamp every memory with its creation time — useful for
        # debugging and for any future "forget things older than X days" logic.
        full_metadata = {"created_at": time.time(), **(metadata or {})}

        # add() embeds the text AND stores it in one call — Chroma calls our
        # OllamaEmbeddingFunction internally, we never touch vectors by hand.
        self.collection.add(
            ids=[memory_id],
            documents=[text],
            metadatas=[full_metadata],
        )
        return memory_id

    def recall(self, query: str, k: int = 3, where: dict | None = None) -> list[dict]:
        """
        Search memory for the items most semantically similar to `query`.

        Parameters:
            query: the text to search for (e.g. the user's latest message)
            k: how many results to return (top-k nearest neighbors)
            where: optional metadata filter, e.g. {"session_id": "abc"} to
                   restrict the search to one session's memories

        Returns:
            a list of dicts: [{"text": ..., "metadata": ..., "distance": ...}, ...],
            ordered from most relevant (smallest distance) to least relevant
        """
        results = self.collection.query(
            query_texts=[query],  # Chroma embeds this with the SAME embedding function used to store docs
            n_results=k,
            where=where,  # None = search everything; a dict = filter first, then search
        )

        # Chroma returns parallel lists wrapped in an extra layer (because you
        # COULD send multiple queries at once) — we sent one query, so we index [0]
        # and zip the three lists together into a friendlier list of dicts.
        memories = []
        for text, meta, dist in zip(
            results["documents"][0], results["metadatas"][0], results["distances"][0]
        ):
            memories.append({"text": text, "metadata": meta, "distance": dist})
        return memories

    def forget(self, memory_id: str) -> None:
        """Delete a single memory by ID — useful for corrections or privacy/right-to-be-forgotten cases."""
        self.collection.delete(ids=[memory_id])

    def count(self) -> int:
        """Return how many memories are currently stored — handy for debugging and logging."""
        return self.collection.count()
