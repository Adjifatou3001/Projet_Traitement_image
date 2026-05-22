import sqlite3
from pathlib import Path

DB_PATH = Path("attendance.db")

def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn

def init_db():
    conn = get_conn()
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL UNIQUE
    );
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS embeddings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        embedding BLOB NOT NULL,
        dim INTEGER NOT NULL,
        dtype TEXT NOT NULL,
        FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
    );
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS attendance (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        timestamp TEXT NOT NULL,
        score REAL,
        FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
    );
    """)

    conn.commit()
    conn.close()

def add_user(name: str) -> int:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("INSERT OR IGNORE INTO users(name) VALUES (?)", (name,))
    conn.commit()
    cur.execute("SELECT id FROM users WHERE name=?", (name,))
    user_id = cur.fetchone()[0]
    conn.close()
    return user_id

def save_embedding(user_id: int, emb):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO embeddings(user_id, embedding, dim, dtype) VALUES (?, ?, ?, ?)",
        (user_id, emb.tobytes(), int(emb.size), str(emb.dtype))
    )
    conn.commit()
    conn.close()

def load_users_and_embeddings():
    import numpy as np
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        SELECT u.id, u.name, e.embedding, e.dim, e.dtype
        FROM users u
        JOIN embeddings e ON e.user_id = u.id
    """)
    rows = cur.fetchall()
    conn.close()

    user_ids, names, embs = [], [], []
    for uid, name, blob, dim, dtype in rows:
        arr = np.frombuffer(blob, dtype=np.dtype(dtype)).reshape((dim,))
        user_ids.append(uid)
        names.append(name)
        embs.append(arr)
    return user_ids, names, embs

def log_attendance(user_id: int, timestamp_iso: str, score: float | None = None):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO attendance(user_id, timestamp, score) VALUES (?, ?, ?)",
        (user_id, timestamp_iso, score)
    )
    conn.commit()
    conn.close()