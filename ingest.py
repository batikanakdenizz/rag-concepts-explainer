import sqlite3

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


if __name__ == "__main__":
    create_database()
