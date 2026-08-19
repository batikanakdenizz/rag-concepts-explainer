import os
import sqlite3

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


def create_database():
    conn = sqlite3.connect(DATABASE_FILE)
    cursor = conn.cursor()
    cursor.execute(CREATE_TABLE_SQL)
    conn.commit()
    conn.close()


def load_chunks():
    chunks = []
    for file_name in os.listdir(DATA_FOLDER):
        file_path = os.path.join(DATA_FOLDER, file_name)
        with open(file_path, "r", encoding="utf-8") as file:
            content = file.read()
        for piece in content.split("##"):
            chunks.append((piece, file_name))
    return chunks


if __name__ == "__main__":
    create_database()
    chunks = load_chunks()
    print(f"Loaded {len(chunks)} chunks from '{DATA_FOLDER}'.")
