"""
Database layer — SQLite in WAL (Write-Ahead Logging) mode.

WAL mode is used because the camera/recognition loop is continuously writing
attendance records while the dashboard simultaneously reads them to display
live logs. In SQLite's default rollback-journal mode, writers block readers;
WAL mode lets reads proceed concurrently with a single writer, which matters
here since both happen on (near) every frame.
"""
import sqlite3
import time
import numpy as np
from contextlib import contextmanager
from app import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS students (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    roll_no TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    enrolled_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS embeddings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL,
    vector BLOB NOT NULL,
    source_image TEXT,
    created_at REAL NOT NULL,
    FOREIGN KEY (student_id) REFERENCES students (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS attendance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER,
    name_snapshot TEXT NOT NULL,
    status TEXT NOT NULL,          -- 'confident' | 'ambiguous'
    score REAL NOT NULL,
    liveness_variance REAL,
    marked_at REAL NOT NULL,
    FOREIGN KEY (student_id) REFERENCES students (id)
);
"""


def get_connection():
    conn = sqlite3.connect(config.DB_PATH, timeout=10, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    conn.executescript(SCHEMA)
    conn.commit()
    conn.close()


@contextmanager
def db_cursor():
    conn = get_connection()
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


# ---------------- Students ----------------

def add_student(roll_no: str, name: str) -> int:
    with db_cursor() as conn:
        cur = conn.execute(
            "INSERT INTO students (roll_no, name, enrolled_at) VALUES (?, ?, ?)",
            (roll_no, name, time.time()),
        )
        return cur.lastrowid


def get_student_by_roll(roll_no: str):
    with db_cursor() as conn:
        row = conn.execute("SELECT * FROM students WHERE roll_no = ?", (roll_no,)).fetchone()
        return dict(row) if row else None


def list_students():
    with db_cursor() as conn:
        rows = conn.execute("SELECT * FROM students ORDER BY name").fetchall()
        return [dict(r) for r in rows]


# ---------------- Embeddings ----------------

def add_embedding(student_id: int, vector: np.ndarray, source_image: str = ""):
    with db_cursor() as conn:
        conn.execute(
            "INSERT INTO embeddings (student_id, vector, source_image, created_at) VALUES (?, ?, ?, ?)",
            (student_id, vector.astype(np.float32).tobytes(), source_image, time.time()),
        )


def load_gallery():
    """
    Loads every enrolled embedding, joined with student name/id, ready to be
    passed straight into matcher.match_face(). Multiple embeddings per student
    (different lighting/angles/expressions) are all included as separate
    gallery entries — the matcher just takes whichever scores highest.
    """
    with db_cursor() as conn:
        rows = conn.execute(
            """
            SELECT e.vector, s.id as student_id, s.name as name
            FROM embeddings e JOIN students s ON e.student_id = s.id
            """
        ).fetchall()
    gallery = []
    for row in rows:
        vec = np.frombuffer(row["vector"], dtype=np.float32)
        gallery.append({"student_id": row["student_id"], "name": row["name"], "embedding": vec})
    return gallery


# ---------------- Attendance ----------------

def already_marked_recently(student_id: int, cooldown_seconds: int) -> bool:
    with db_cursor() as conn:
        row = conn.execute(
            "SELECT marked_at FROM attendance WHERE student_id = ? ORDER BY marked_at DESC LIMIT 1",
            (student_id,),
        ).fetchone()
    if not row:
        return False
    return (time.time() - row["marked_at"]) < cooldown_seconds


def mark_attendance(student_id, name_snapshot, status, score, liveness_variance):
    with db_cursor() as conn:
        conn.execute(
            """INSERT INTO attendance (student_id, name_snapshot, status, score, liveness_variance, marked_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (student_id, name_snapshot, status, score, liveness_variance, time.time()),
        )


def get_todays_attendance():
    import datetime
    start_of_day = datetime.datetime.combine(datetime.date.today(), datetime.time.min).timestamp()
    with db_cursor() as conn:
        rows = conn.execute(
            "SELECT * FROM attendance WHERE marked_at >= ? ORDER BY marked_at DESC", (start_of_day,)
        ).fetchall()
    return [dict(r) for r in rows]
