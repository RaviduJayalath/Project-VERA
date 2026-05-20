import sqlite3
import time
from pathlib import Path

DB_PATH = Path(__file__).parent / "vera_logs.db"

def init_db():
    try:
        conn = sqlite3.connect(str(DB_PATH))
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS query_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                user_query TEXT,
                intent TEXT,
                response_time_ms REAL,
                status TEXT,
                error_message TEXT
            )
        """)
        conn.commit()
        conn.close()
        print("  ✓  Monitoring database initialized")
    except Exception as e:
        print(f"  ⚠  Failed to initialize monitoring DB: {e}")

def log_query(user_query: str, intent: str, response_time_ms: float, status: str = "success", error_message: str = ""):
    try:
        conn = sqlite3.connect(str(DB_PATH))
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO query_logs (user_query, intent, response_time_ms, status, error_message)
            VALUES (?, ?, ?, ?, ?)
        """, (user_query, intent, response_time_ms, status, error_message))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Monitoring Log Error: {e}")

# Initialize db on module load
init_db()
