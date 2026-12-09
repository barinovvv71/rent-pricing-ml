"""SQLite-хранилище сервиса и реестр развёртываний."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sqlite3

DEFAULT_DB = Path("data/service/rent.sqlite")

SCHEMA = """
CREATE TABLE IF NOT EXISTS models (
    version TEXT PRIMARY KEY, path TEXT NOT NULL, sha256 TEXT NOT NULL,
    details TEXT NOT NULL, approved INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS deployments (
    id INTEGER PRIMARY KEY, version TEXT REFERENCES models NOT NULL,
    previous TEXT REFERENCES models, reason TEXT NOT NULL,
    created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY, filename TEXT NOT NULL, sha256 TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('accepted', 'rejected', 'skipped')),
    elapsed_s REAL NOT NULL, report TEXT NOT NULL,
    created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE UNIQUE INDEX IF NOT EXISTS accepted_content ON runs(sha256)
    WHERE status = 'accepted';
CREATE TABLE IF NOT EXISTS seen_ids (offer_id INTEGER PRIMARY KEY);
CREATE TABLE IF NOT EXISTS seen_flats (flat_hash TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS offers (
    offer_id INTEGER PRIMARY KEY, run_id INTEGER REFERENCES runs, district TEXT NOT NULL,
    okrug TEXT NOT NULL, published TEXT NOT NULL, ppm REAL NOT NULL,
    house_hash TEXT, features TEXT
);
CREATE INDEX IF NOT EXISTS offers_published ON offers(published);
CREATE TABLE IF NOT EXISTS forecasts (
    offer_id INTEGER PRIMARY KEY REFERENCES offers, version TEXT REFERENCES models NOT NULL,
    prediction REAL NOT NULL, deviation_pct REAL NOT NULL, shap TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS metrics (
    run_id INTEGER PRIMARY KEY REFERENCES runs, version TEXT REFERENCES models NOT NULL,
    as_of TEXT NOT NULL, median REAL NOT NULL, median_change REAL,
    rows_in INTEGER NOT NULL, rows_out INTEGER NOT NULL, excluded_pct REAL NOT NULL,
    over_pct REAL NOT NULL, mape REAL NOT NULL, mae REAL NOT NULL, hit10 REAL NOT NULL,
    bias REAL NOT NULL, psi TEXT NOT NULL, alerts TEXT NOT NULL, retrain INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS market (
    run_id INTEGER REFERENCES runs, level TEXT, location TEXT, batch_n INTEGER,
    window_n INTEGER, median REAL, change REAL, over_pct REAL,
    PRIMARY KEY (run_id, level, location)
);
CREATE TABLE IF NOT EXISTS factors (
    run_id INTEGER REFERENCES runs, district TEXT, n INTEGER, feature TEXT, importance REAL,
    PRIMARY KEY (run_id, district, feature)
);
CREATE TABLE IF NOT EXISTS repair (
    run_id INTEGER REFERENCES runs, district TEXT, design_n INTEGER, cosmetic_n INTEGER,
    premium REAL, PRIMARY KEY (run_id, district)
);
"""


def database_path():
    return Path(os.environ.get("RENT_DB", DEFAULT_DB))


def json_text(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


@contextmanager
def connect(path, *, write=False, create=False):
    path = Path(path)
    if not create and not path.is_file():
        raise FileNotFoundError(f"Сначала создайте хранилище: {path}")
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=60)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        if write:
            conn.execute("BEGIN IMMEDIATE")
        elif not create:
            conn.execute("BEGIN")
        yield conn
        if write or create:
            conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def active_model(conn):
    row = conn.execute("""
        SELECT models.*, deployments.previous FROM models
        JOIN deployments USING(version) ORDER BY deployments.id DESC LIMIT 1
    """).fetchone()
    if row is None:
        raise ValueError("Нет действующей версии модели")
    return row


def add_deployment(conn, version, previous, reason):
    conn.execute(
        "INSERT INTO deployments(version, previous, reason) VALUES (?, ?, ?)",
        (version, previous, reason),
    )
