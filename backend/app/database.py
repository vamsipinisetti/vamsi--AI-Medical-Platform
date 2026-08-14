"""Very small SQLite helper - no ORM, easy to read."""

import json
import sqlite3
from datetime import datetime

from .config import DB_PATH


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                image_type    TEXT NOT NULL,
                prediction    TEXT NOT NULL,
                confidence    REAL NOT NULL,
                probabilities TEXT NOT NULL,
                model_name    TEXT NOT NULL,
                image_path    TEXT,
                gradcam_path  TEXT,
                report        TEXT,
                created_at    TEXT NOT NULL
            )
            """
        )


def save_prediction(image_type, prediction, confidence, probabilities,
                    model_name, image_path):
    with get_connection() as conn:
        cur = conn.execute(
            """INSERT INTO predictions
               (image_type, prediction, confidence, probabilities,
                model_name, image_path, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                image_type,
                prediction,
                float(confidence),
                json.dumps(probabilities),
                model_name,
                image_path,
                datetime.utcnow().isoformat(timespec="seconds"),
            ),
        )
        return cur.lastrowid


def update_gradcam(prediction_id: int, gradcam_path: str):
    with get_connection() as conn:
        conn.execute(
            "UPDATE predictions SET gradcam_path = ? WHERE id = ?",
            (gradcam_path, prediction_id),
        )


def update_report(prediction_id: int, report: str):
    with get_connection() as conn:
        conn.execute(
            "UPDATE predictions SET report = ? WHERE id = ?",
            (report, prediction_id),
        )


def _row_to_dict(row):
    item = dict(row)
    item["probabilities"] = json.loads(item["probabilities"])
    return item


def list_predictions(limit: int = 100):
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_prediction(prediction_id: int):
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM predictions WHERE id = ?", (prediction_id,)
        ).fetchone()
    return _row_to_dict(row) if row else None
