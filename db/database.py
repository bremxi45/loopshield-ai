"""SQLite storage: one table for runs, one for step-by-step events."""
import sqlite3
from contextlib import closing
from datetime import datetime

DB_PATH = "loopshield.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    scenario TEXT NOT NULL,
    mode TEXT NOT NULL,
    status TEXT NOT NULL,
    termination_reason TEXT NOT NULL,
    message TEXT NOT NULL,
    steps INTEGER NOT NULL,
    api_calls INTEGER NOT NULL,
    llm_calls INTEGER NOT NULL,
    tool_calls INTEGER NOT NULL,
    tokens INTEGER NOT NULL,
    cost REAL NOT NULL,
    cost_saved REAL NOT NULL,
    final_output TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES runs(id),
    step INTEGER NOT NULL,
    event_type TEXT NOT NULL,
    detail TEXT NOT NULL
);
"""

RUN_FIELDS = (
    "scenario", "mode", "status", "termination_reason", "message", "steps",
    "api_calls", "llm_calls", "tool_calls", "tokens", "cost", "cost_saved",
    "final_output",
)


def connect(path=DB_PATH):
    """Open the database and create the tables if they do not exist."""
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def save_run(record, events, path=DB_PATH):
    """Save one run and its events in a single transaction. Returns run id."""
    columns = ("created_at",) + RUN_FIELDS
    values = [datetime.now().isoformat(timespec="seconds")]
    values += [record[name] for name in RUN_FIELDS]
    marks = ", ".join("?" for _ in columns)
    with closing(connect(path)) as conn, conn:
        cursor = conn.execute(
            f"INSERT INTO runs ({', '.join(columns)}) VALUES ({marks})",
            values,
        )
        run_id = cursor.lastrowid
        conn.executemany(
            "INSERT INTO events (run_id, step, event_type, detail) "
            "VALUES (?, ?, ?, ?)",
            [(run_id, e["step"], e["type"], e["detail"]) for e in events],
        )
    return run_id


def _query(sql, args=(), path=DB_PATH):
    with closing(connect(path)) as conn:
        return [dict(row) for row in conn.execute(sql, args)]


def get_runs(path=DB_PATH):
    return _query("SELECT * FROM runs ORDER BY id DESC", path=path)


def get_events(run_id, path=DB_PATH):
    return _query(
        "SELECT step, event_type, detail FROM events "
        "WHERE run_id = ? ORDER BY id",
        (run_id,), path,
    )


def get_alerts(path=DB_PATH):
    return _query(
        "SELECT id AS run_id, created_at, scenario, termination_reason, "
        "message FROM runs WHERE status = 'TERMINATED' ORDER BY id DESC",
        path=path,
    )


def get_summary(path=DB_PATH):
    """Totals shown at the top of the dashboard."""
    rows = _query(
        """
        SELECT COUNT(*) AS total_runs,
          COALESCE(SUM(termination_reason = 'LOOP_DETECTED'), 0)
            AS blocked_loops,
          COALESCE(SUM(termination_reason = 'BUDGET_EXCEEDED'), 0)
            AS budget_stops,
          COALESCE(SUM(cost), 0) AS total_cost,
          COALESCE(SUM(cost_saved), 0) AS total_saved
        FROM runs
        """,
        path=path,
    )
    return rows[0]


def clear_all(path=DB_PATH):
    with closing(connect(path)) as conn, conn:
        conn.execute("DELETE FROM events")
        conn.execute("DELETE FROM runs")
