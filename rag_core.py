import json
import math
import os
import sqlite3
import sys

from foundry_local_sdk import Configuration, FoundryLocalManager

DATABASE_FILE = "chunk_database.db"
EMBEDDING_MODEL_NAME = "qwen3-embedding-0.6b"
CHAT_MODEL_NAME = "qwen2.5-0.5b"

SYSTEM_PROMPT_TEMPLATE = (
    "Answer the user's question using only the provided context. "
    "If the context doesn't contain enough information, say so.\n\n"
    "Context:\n{context}"
)


def load_chunks_from_database():
    """Load pre-computed chunks and embeddings from the SQLite database."""
    if not os.path.exists(DATABASE_FILE):
        sys.exit(
            f"'{DATABASE_FILE}' not found. Run 'python ingest.py' first to build the knowledge base."
        )

    conn = sqlite3.connect(DATABASE_FILE)
    cursor = conn.cursor()
    cursor.execute("SELECT Content, Embedding, Source FROM CHUNK")
    rows = cursor.fetchall()
    conn.close()

    contents = [row[0] for row in rows]
    embeddings = [json.loads(row[1]) for row in rows]
    sources = [row[2] for row in rows]
    return contents, embeddings, sources


def cosine_similarity(a, b):
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


def find_relevant(query_embedding, doc_embeddings, top_k=2):
    """Return the indices and scores of the top-k most similar documents."""
    scores = []
    for i, doc_emb in enumerate(doc_embeddings):
        score = cosine_similarity(query_embedding, doc_emb)
        scores.append((i, score))
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_k]


def initialize_manager():
    """Start the Foundry Local SDK and return the manager instance."""
    config = Configuration(app_name="foundry_local_rag")
    FoundryLocalManager.initialize(config)
    return FoundryLocalManager.instance


def load_embedding_model(manager, on_progress=None):
    """Download and load the embedding model, returning (model, client)."""
    embedding_model = manager.catalog.get_model(EMBEDDING_MODEL_NAME)
    embedding_model.download(on_progress or (lambda p: None))
    embedding_model.load()
    return embedding_model, embedding_model.get_embedding_client()


def load_chat_model(manager, on_progress=None):
    """Download and load the chat model, returning (model, client)."""
    chat_model = manager.catalog.get_model(CHAT_MODEL_NAME)
    chat_model.download(on_progress or (lambda p: None))
    chat_model.load()
    return chat_model, chat_model.get_chat_client()


def build_context(documents, sources, results):
    """Format retrieved chunks as a citation-tagged context block."""
    return "\n".join(f"- ({sources[i]}) {documents[i]}" for i, _ in results)


def build_messages(query, context):
    """Build the system and user chat messages for a grounded answer."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT_TEMPLATE.format(context=context)},
        {"role": "user", "content": query},
    ]
