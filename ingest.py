import json
import os
import sqlite3

from foundry_local_sdk import Configuration, FoundryLocalManager

DATA_FOLDER = "data"
DATABASE_FILE = "chunk_database.db"

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS CHUNK (
    Content TEXT,
    Embedding TEXT,
    Source TEXT,
    Id INTEGER PRIMARY KEY
);
"""

DELETE_ALL_CHUNKS_SQL = "DELETE FROM CHUNK"
INSERT_CHUNK_SQL = "INSERT INTO CHUNK (Content, Embedding, Source) VALUES (?, ?, ?)"


def create_database():
    # IF NOT EXISTS makes this safe to run every time, not just once.
    conn = sqlite3.connect(DATABASE_FILE)
    cursor = conn.cursor()
    cursor.execute(CREATE_TABLE_SQL)
    conn.commit()
    conn.close()


def load_chunks():
    # Read every file in data/ and split it into (content, source) pairs by "##" heading.
    chunks = []
    for file_name in os.listdir(DATA_FOLDER):
        file_path = os.path.join(DATA_FOLDER, file_name)
        with open(file_path, "r", encoding="utf-8") as file:
            content = file.read()
        for piece in content.split("##"):
            chunks.append((piece, file_name))
    return chunks


def save_chunks(chunks):
    # Only the text is sent for embedding; the source tag is reattached after.
    contents = [content for content, _ in chunks]

    # Same Foundry Local setup as main.py: start the SDK, load the embedding model.
    config = Configuration(app_name="foundry_local_rag")
    FoundryLocalManager.initialize(config)
    manager = FoundryLocalManager.instance

    embedding_model = manager.catalog.get_model("qwen3-embedding-0.6b")
    embedding_model.download(
        lambda p: print(f"\rDownloading embedding model: {p:.1f}%", end="", flush=True)
    )
    print()
    embedding_model.load()
    embedding_client = embedding_model.get_embedding_client()

    # Batch call: embed every chunk in one request instead of one call per chunk.
    response = embedding_client.generate_embeddings(contents)
    embeddings = [item.embedding for item in response.data]

    conn = sqlite3.connect(DATABASE_FILE)
    cursor = conn.cursor()

    # Clear old rows first so re-running this script doesn't duplicate chunks.
    cursor.execute(DELETE_ALL_CHUNKS_SQL)

    # zip pairs each chunk with its embedding by position, since generate_embeddings
    # returns vectors in the same order the text was sent in.
    for (content, source), embedding in zip(chunks, embeddings):
        # SQLite has no vector column type, so the embedding is stored as a JSON string.
        embedding_json = json.dumps(embedding)
        cursor.execute(INSERT_CHUNK_SQL, (content, embedding_json, source))

    # Commit once after the loop, not per row.
    conn.commit()
    conn.close()

    embedding_model.unload()


if __name__ == "__main__":
    create_database()
    chunks = load_chunks()
    print(f"Loaded {len(chunks)} chunks from '{DATA_FOLDER}'.")
    save_chunks(chunks)
    print(f"Saved {len(chunks)} chunks to '{DATABASE_FILE}'.")
