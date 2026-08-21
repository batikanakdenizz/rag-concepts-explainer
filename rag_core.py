import json
import math
import os
import sqlite3
from collections import namedtuple

from foundry_local_sdk import Configuration, FoundryLocalManager

DATABASE_FILE = "chunk_database.db"
EMBEDDING_MODEL_NAME = "qwen3-embedding-0.6b"
CHAT_MODEL_NAME = "qwen2.5-0.5b"

# How many chunks are retrieved and handed to the chat model as context.
TOP_K = 2

# Cosine similarity below which the best-matching chunk counts as unrelated to the
# question. Calibrated against the fixed test set in EVALUATION.md, where off-topic
# questions peaked at 0.63 and on-topic ones bottomed out at 0.69; the margin is
# narrow, so this needs recalibrating if the knowledge base changes.
SIMILARITY_THRESHOLD = 0.66

# Sent instead of a generated answer when nothing retrieved clears the threshold.
NO_ANSWER_REPLY = "I don't have information about that in my knowledge base."

SYSTEM_PROMPT_TEMPLATE = (
    "Answer the user's question using only the provided context. "
    "If the context doesn't contain enough information, say so.\n\n"
    "Context:\n{context}"
)

# The knowledge base as loaded from SQLite: three lists that share an index, so
# documents[i], embeddings[i] and sources[i] all describe the same chunk.
KnowledgeBase = namedtuple("KnowledgeBase", "documents embeddings sources")

# One answered question. `grounded` is False when retrieval found nothing relevant
# enough, in which case the chat model was never called. `stream` yields the reply
# piece by piece, so each caller decides whether to print, render or collect it.
Answer = namedtuple("Answer", "sources best_score grounded stream")


class RagError(Exception):
    """A setup problem the user can act on.

    Raised instead of letting the underlying error escape, so the entry points can
    print one clear sentence rather than a traceback from inside the SDK.
    """


def load_chunks_from_database():
    """Load pre-computed chunks and embeddings from the SQLite database."""
    if not os.path.exists(DATABASE_FILE):
        raise RagError(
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
    return KnowledgeBase(contents, embeddings, sources)


def cosine_similarity(a, b):
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


def find_relevant(query_embedding, doc_embeddings, top_k=TOP_K):
    """Return the indices and scores of the top-k most similar documents."""
    scores = []
    for i, doc_emb in enumerate(doc_embeddings):
        score = cosine_similarity(query_embedding, doc_emb)
        scores.append((i, score))
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_k]


def initialize_manager():
    """Start the Foundry Local SDK and return the manager instance."""
    try:
        config = Configuration(app_name="foundry_local_rag")
        FoundryLocalManager.initialize(config)
        return FoundryLocalManager.instance
    except Exception as error:
        raise RagError(
            "Could not start Foundry Local. Check that the SDK for this platform is "
            "installed, as described in the Setup section of the README."
        ) from error


def download_and_load_model(manager, model_name, on_progress):
    """Fetch one model from the catalog and load it into memory."""
    try:
        model = manager.catalog.get_model(model_name)
        model.download(on_progress or (lambda p: None))
        model.load()
        return model
    except Exception as error:
        raise RagError(
            f"Could not download or load the model '{model_name}'. The first run needs "
            "an internet connection and enough free disk space; later runs work offline."
        ) from error


def load_embedding_model(manager, on_progress=None):
    """Download and load the embedding model, returning (model, client)."""
    embedding_model = download_and_load_model(manager, EMBEDDING_MODEL_NAME, on_progress)
    return embedding_model, embedding_model.get_embedding_client()


def load_chat_model(manager, on_progress=None):
    """Download and load the chat model, returning (model, client)."""
    chat_model = download_and_load_model(manager, CHAT_MODEL_NAME, on_progress)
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


def stream_chat(chat_client, messages):
    """Yield the chat model's reply one piece at a time."""
    for chunk in chat_client.complete_streaming_chat(messages):
        if chunk.choices:
            content = chunk.choices[0].delta.content
            if content:
                yield content


def answer_query(query, embedding_client, chat_client, knowledge_base, top_k=TOP_K):
    """Run the full retrieve-then-generate pipeline for a single question.

    This is the one place the pipeline lives: embed the question, rank the stored
    chunks against it, turn the best ones into a grounded prompt, and stream the
    model's reply back. The CLI, the web UI and the evaluation script all call it.
    """
    query_response = embedding_client.generate_embedding(query)
    query_embedding = query_response.data[0].embedding

    results = find_relevant(query_embedding, knowledge_base.embeddings, top_k)
    best_score = results[0][1] if results else 0.0

    if best_score < SIMILARITY_THRESHOLD:
        # Guardrail: the top chunk is not close enough to the question, so the
        # chat model is never asked. Left to itself a small model answers such
        # questions from its own training data even though the system prompt
        # tells it to use the context only, which is exactly the behaviour the
        # evaluation run exposed. No sources are reported, because the chunks
        # that were ranked highest are not actually about the question.
        return Answer([], best_score, False, iter([NO_ANSWER_REPLY]))

    # dict.fromkeys removes duplicates while keeping the ranking order, which a
    # set would lose.
    used_sources = list(dict.fromkeys(knowledge_base.sources[i] for i, _ in results))

    context = build_context(knowledge_base.documents, knowledge_base.sources, results)
    messages = build_messages(query, context)
    return Answer(used_sources, best_score, True, stream_chat(chat_client, messages))
