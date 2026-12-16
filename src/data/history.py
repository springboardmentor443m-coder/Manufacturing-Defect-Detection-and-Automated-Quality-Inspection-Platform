
import sqlite3
from pathlib import Path
from datetime import datetime


DB_PATH = Path("artifacts/inspection_history.db")


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def initialize_database():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS inspections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                category TEXT NOT NULL,
                inspected_at TEXT NOT NULL,
                unet_defect_area REAL,
                patchcore_anomaly_score REAL,
                patchcore_defect_area REAL,
                decision TEXT
            )
        """)


def save_inspection(
    filename,
    category,
    unet_defect_area,
    patchcore_anomaly_score,
    patchcore_defect_area,
    decision="REVIEW_REQUIRED"
):
    inspected_at = datetime.now().astimezone().isoformat(
        timespec="seconds"
    )

    with get_connection() as conn:
        cursor = conn.execute("""
            INSERT INTO inspections (
                filename,
                category,
                inspected_at,
                unet_defect_area,
                patchcore_anomaly_score,
                patchcore_defect_area,
                decision
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            filename,
            category,
            inspected_at,
            unet_defect_area,
            patchcore_anomaly_score,
            patchcore_defect_area,
            decision
        ))

        return cursor.lastrowid


def get_inspection_history(limit=100):
    with get_connection() as conn:
        conn.row_factory = sqlite3.Row

        rows = conn.execute("""
            SELECT *
            FROM inspections
            ORDER BY id DESC
            LIMIT ?
        """, (limit,)).fetchall()

        return [dict(row) for row in rows]
