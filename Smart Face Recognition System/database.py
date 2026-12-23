"""Local SQLite database: consented profiles, ArcFace vectors and attempt history."""
from pathlib import Path
from datetime import datetime, timezone
from contextlib import contextmanager
import sqlite3
import uuid
import os
import numpy as np

DATABASE_PATH = Path(os.environ.get("FACE_DB_PATH", Path(__file__).with_name("faces.db")))
MODEL_ID = "buffalo_l"

def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

@contextmanager
def connect():
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DATABASE_PATH, timeout=10)
    try:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("PRAGMA secure_delete = ON")
        with db:
            yield db
    finally:
        db.close()

def init_db():
    with connect() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS profiles (
          participant_id TEXT PRIMARY KEY, name TEXT NOT NULL,
          consented_at TEXT NOT NULL, model_id TEXT NOT NULL,
          vector BLOB NOT NULL
        );
        CREATE TABLE IF NOT EXISTS recognition_history (
          attempt_id INTEGER PRIMARY KEY AUTOINCREMENT, time TEXT NOT NULL,
          participant_id TEXT REFERENCES profiles(participant_id) ON DELETE CASCADE,
          result TEXT NOT NULL, similarity REAL, quality TEXT NOT NULL,
          anti_spoofing TEXT NOT NULL, processing_seconds REAL NOT NULL
        );
        """)

def normalize(value):
    v = np.asarray(value, dtype=np.float32).reshape(-1)
    n = np.linalg.norm(v)
    if v.size != 512 or not np.isfinite(v).all() or n <= 1e-12:
        raise ValueError("Expected a finite nonzero 512-dimensional ArcFace embedding.")
    return v/n

def profiles():
    with connect() as db:
        return [dict(row) for row in db.execute("SELECT participant_id,name,consented_at,model_id FROM profiles ORDER BY consented_at DESC")]

def load_embeddings():
    with connect() as db:
        rows = db.execute("SELECT participant_id,vector FROM profiles WHERE model_id=?", (MODEL_ID,)).fetchall()
    valid = {}
    for row in rows:
        try:
            valid[row["participant_id"]] = [normalize(np.frombuffer(row["vector"], dtype=np.float32))]
        except (ValueError, TypeError):
            continue
    return valid

def get_profile(participant_id):
    with connect() as db:
        row = db.execute("SELECT participant_id,name FROM profiles WHERE participant_id=?", (participant_id,)).fetchone()
        return dict(row) if row else None

def add_profile(name, vector, consent, duplicate_threshold=0.50):
    if not consent:
        raise ValueError("Participant consent is required.")
    name = name.strip()
    if not name or len(name)>100:
        raise ValueError("Enter a name of 1–100 characters.")
    vector = normalize(vector)
    from face_recognition import cosine_similarity
    with connect() as db:
        db.execute("BEGIN IMMEDIATE")
        rows = db.execute("SELECT vector FROM profiles WHERE model_id=?", (MODEL_ID,)).fetchall()
        for row in rows:
            try:
                other = normalize(np.frombuffer(row["vector"], dtype=np.float32))
            except (ValueError, TypeError):
                continue
            if cosine_similarity(vector,other) >= duplicate_threshold:
                raise ValueError("This face may already be registered. Review existing profiles.")
        participant_id = "P"+uuid.uuid4().hex[:8].upper()
        db.execute("INSERT INTO profiles VALUES(?,?,?,?,?)",(participant_id,name,now(),MODEL_ID,sqlite3.Binary(vector.tobytes())))
    return participant_id

def delete_profile(participant_id):
    with connect() as db:
        return db.execute("DELETE FROM profiles WHERE participant_id=?", (participant_id,)).rowcount == 1

def add_history(result, participant_id, similarity, quality, spoofing, seconds):
    with connect() as db:
        if participant_id and not db.execute("SELECT 1 FROM profiles WHERE participant_id=?", (participant_id,)).fetchone():
            participant_id = None
        db.execute("INSERT INTO recognition_history(time,participant_id,result,similarity,quality,anti_spoofing,processing_seconds) VALUES(?,?,?,?,?,?,?)",(now(),participant_id,result,similarity,quality,spoofing,seconds))

def history(limit=100):
    with connect() as db:
        return [dict(row) for row in db.execute("""
        SELECT h.time, h.participant_id, p.name, h.result, h.similarity, h.quality, h.anti_spoofing, h.processing_seconds
        FROM recognition_history h LEFT JOIN profiles p ON h.participant_id=p.participant_id
        ORDER BY attempt_id DESC LIMIT ?""",(int(limit),))]

def clear_history():
    with connect() as db:
        db.execute("DELETE FROM recognition_history")
