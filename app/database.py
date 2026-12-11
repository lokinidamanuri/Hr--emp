"""SQLite storage for the HR assistant: employees, leave requests and IT tickets."""
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.getenv("HR_DB_PATH", ROOT / "data" / "enterprise.db"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS employees (
    employee_id          TEXT PRIMARY KEY,
    employee_name        TEXT NOT NULL,
    department           TEXT NOT NULL,
    annual_leave_balance INTEGER NOT NULL,
    sick_leave_balance   INTEGER NOT NULL,
    monthly_salary       REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS leave_requests (
    request_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id  TEXT NOT NULL REFERENCES employees(employee_id),
    leave_type   TEXT NOT NULL CHECK (leave_type IN ('annual', 'sick')),
    start_date   TEXT NOT NULL,
    days         INTEGER NOT NULL CHECK (days > 0),
    status       TEXT NOT NULL DEFAULT 'APPROVED',
    created_at   TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);

CREATE TABLE IF NOT EXISTS it_tickets (
    ticket_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id  TEXT NOT NULL REFERENCES employees(employee_id),
    category     TEXT NOT NULL,
    description  TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'OPEN',
    created_at   TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);
"""

SEED_EMPLOYEES = [
    # id, name, department, annual, sick, monthly salary (INR)
    ("E1001", "Asha Rao", "Finance", 18, 10, 75000),
    ("E1002", "Rahul Mehta", "Engineering", 12, 8, 120000),
    ("E1003", "Priya Nair", "HR", 5, 10, 90000),
]


def set_db_path(path) -> None:
    """Point the app at a different SQLite file (used by tests and the eval tab)."""
    global DB_PATH
    DB_PATH = Path(path)


@contextmanager
def use_db(path):
    """Temporarily switch to another database file."""
    old = DB_PATH
    set_db_path(path)
    try:
        initialize_database()
        yield
    finally:
        set_db_path(old)


def get_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def initialize_database() -> None:
    with get_connection() as conn:
        conn.executescript(SCHEMA)
        conn.executemany(
            "INSERT OR IGNORE INTO employees VALUES (?, ?, ?, ?, ?, ?)", SEED_EMPLOYEES
        )


def reset_database() -> None:
    """Drop all demo data and re-seed."""
    with get_connection() as conn:
        conn.executescript(
            "DROP TABLE IF EXISTS it_tickets;"
            "DROP TABLE IF EXISTS leave_requests;"
            "DROP TABLE IF EXISTS employees;"
        )
    initialize_database()


def list_employees() -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM employees ORDER BY employee_id").fetchall()
    return [dict(r) for r in rows]
