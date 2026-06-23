"""
embeddings.py
--------------
This file defines a custom "embedding function" that ChromaDB will use
to turn text into vectors (lists of numbers that capture meaning).

WHY WE NEED THIS:
ChromaDB needs some way to convert text -> vectors before it can store
or search them. By default it can download a small model the first time
you use it. Since you're already running Ollama locally, we reuse an
Ollama embedding model instead, so there's no new infrastructure and no
paid API involved — everything stays inside your existing stack.

ONE-TIME SETUP (run this in your terminal before using this file):
    ollama pull nomic-embed-text
"""

import requests  # plain HTTP requests to talk to Ollama's local server (same server you use for chat)
from chromadb import Documents, EmbeddingFunction, Embeddings  # base types ChromaDB expects us to implement


class OllamaEmbeddingFunction(EmbeddingFunction):
    """
    A custom embedding function for ChromaDB.

    ChromaDB calls instances of this class like a function:
        vectors = ef(["some text", "more text"])
    and expects a list of vectors back (one vector per input string).
    We satisfy that contract by calling Ollama's local /api/embeddings endpoint.
    """

    def __init__(self, model: str = "nomic-embed-text", base_url: str = "http://localhost:11434"):
        # The embedding model running inside Ollama. nomic-embed-text is small,
        # fast, free, and runs entirely on your machine — good fit for a learning project.
        self.model = model
        # Where your local Ollama server listens. 11434 is Ollama's default port.
        self.base_url = base_url

    def __call__(self, input: Documents) -> Embeddings:
        """
        ChromaDB calls this automatically both when you ADD documents
        and when you QUERY — so embeddings stay consistent on both sides.

        Parameters:
            input: a list of strings to embed (Chroma's "Documents" type)

        Returns:
            a list of vectors (lists of floats), one per input string,
            in the same order as `input`
        """
        vectors = []  # collects one embedding vector per input string

        for text in input:
            # POST the text to Ollama's embeddings endpoint and get back a vector.
            response = requests.post(
                f"{self.base_url}/api/embeddings",
                json={"model": self.model, "prompt": text},
            )
            response.raise_for_status()  # raise an exception if Ollama returned an error status code
            data = response.json()  # parse the JSON body of the response
            vectors.append(data["embedding"])  # pull out the actual vector and add it to our results

        return vectors
