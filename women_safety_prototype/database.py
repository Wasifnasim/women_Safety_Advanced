"""
database.py
-----------
Stores every alert in a local SQLite database (no server needed).
Creates the database file automatically on first run.
"""

import sqlite3
import os
import pandas as pd
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "data", "alerts.db")


def init_db():
    """Create the database and table if they don't exist."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS alerts (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp  TEXT    NOT NULL,
            alert_type TEXT    NOT NULL,
            severity   TEXT    NOT NULL,
            camera     TEXT    NOT NULL,
            message    TEXT    NOT NULL,
            hour       INTEGER NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def log_alert(alert: dict):
    """Insert one alert record."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """INSERT INTO alerts (timestamp, alert_type, severity, camera, message, hour)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            alert.get("type", "unknown"),
            alert.get("severity", "low"),
            alert.get("camera", "CAM-01"),
            alert.get("message", ""),
            datetime.now().hour,
        ),
    )
    conn.commit()
    conn.close()


def get_recent_alerts(limit: int = 30) -> pd.DataFrame:
    """Return the most recent alerts as a DataFrame."""
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql(
        f"SELECT * FROM alerts ORDER BY id DESC LIMIT {limit}", conn
    )
    conn.close()
    return df


def get_hourly_counts() -> pd.DataFrame:
    """Return alert counts grouped by hour for the bar chart."""
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql(
        """SELECT hour, alert_type, COUNT(*) as count
           FROM alerts
           GROUP BY hour, alert_type
           ORDER BY hour""",
        conn,
    )
    conn.close()
    return df


def clear_all():
    """Wipe all alerts (useful for demos)."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("DELETE FROM alerts")
    conn.commit()
    conn.close()
