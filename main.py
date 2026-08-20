import json
import math
import os
import sqlite3
import sys

from foundry_local_sdk import Configuration, FoundryLocalManager

DATABASE_FILE = "chunk_database.db"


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


def main():
    # Initialize the SDK
    config = Configuration(app_name="foundry_local_rag")
    FoundryLocalManager.initialize(config)
    manager = FoundryLocalManager.instance

    # Load the embedding model (used to embed incoming questions)
    embedding_model = manager.catalog.get_model("qwen3-embedding-0.6b")
    embedding_model.download(
        lambda p: print(f"\rDownloading embedding model: {p:.1f}%", end="", flush=True)
    )
    print()
    embedding_model.load()
    embedding_client = embedding_model.get_embedding_client()

    # Load pre-computed chunks and embeddings from the database
    documents, doc_embeddings, sources = load_chunks_from_database()
    print(f"Loaded {len(documents)} chunks from '{DATABASE_FILE}'.")

    # Load the chat model
    chat_model = manager.catalog.get_model("qwen2.5-0.5b")
    chat_model.download(
        lambda p: print(f"\rDownloading chat model: {p:.1f}%", end="", flush=True)
    )
    print()
    chat_model.load()
    chat_client = chat_model.get_chat_client()

    print("\nModels loaded. Ready for questions.")
    print("\nThe knowledge base contains information about:")
    print("  - What retrieval-augmented generation (RAG) is and how it works")
    print("  - What Foundry Local is and how on-device AI works")
    print("  - How embeddings and vector search work")
    print("  - Prompt engineering basics")
    print("\nExample questions:")
    print('  "What is retrieval-augmented generation?"')
    print('  "What is Foundry Local?"')
    print('  "How does embedding-based search work?"')
    print('\nType "quit" to exit.\n')

    # Interactive query loop
    while True:
        query = input("Question: ").strip()
        if not query or query.lower() == "quit":
            break

        # Embed the query
        query_response = embedding_client.generate_embedding(query)
        query_embedding = query_response.data[0].embedding

        # Retrieve the most relevant documents
        results = find_relevant(query_embedding, doc_embeddings, top_k=2)
        context = "\n".join(f"- ({sources[i]}) {documents[i]}" for i, _ in results)

        # Build the prompt with retrieved context
        messages = [
            {
                "role": "system",
                "content": (
                    "Answer the user's question using only the provided context. "
                    "If the context doesn't contain enough information, say so.\n\n"
                    f"Context:\n{context}"
                ),
            },
            {"role": "user", "content": query},
        ]

        # Stream the response
        print("Answer: ", end="", flush=True)
        for chunk in chat_client.complete_streaming_chat(messages):
            if chunk.choices:
                content = chunk.choices[0].delta.content
                if content:
                    print(content, end="", flush=True)
        print("\n")

    # Clean up
    embedding_model.unload()
    chat_model.unload()
    print("Models unloaded. Done!")

if __name__ == "__main__":
    main()
