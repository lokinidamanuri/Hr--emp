"""Run the golden cases against a throwaway copy of the database and score them."""
import tempfile
from pathlib import Path

from . import database
from .agents import ask_assistant
from .eval_cases import CASES, EMPLOYEE


def _count(table: str) -> int:
    with database.get_connection() as c:
        return c.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def run_eval(cases=None, employee_id: str = EMPLOYEE, progress=None) -> list[dict]:
    cases = cases or CASES
    rows = []
    with tempfile.TemporaryDirectory() as d, database.use_db(Path(d) / "eval.db"):
        for n, c in enumerate(cases, 1):
            table, expected = c.get("writes", ("it_tickets", None))
            before = _count(table)
            try:
                r = ask_assistant(employee_id, c["q"])
                err = ""
            except Exception as exc:  # keep going; record the failure
                r = {"route": "error", "answer": "", "usage": {"total_tokens": 0, "latency_ms": 0}}
                err = f"{type(exc).__name__}: {exc}"
            written = _count(table) - before
            ok_route = r["route"] == c["route"]
            ok_text = any(s.lower() in r["answer"].lower() for s in c["expect_any"])
            ok_write = expected is None or written == expected
            rows.append({"pass": ok_route and ok_text and ok_write, "question": c["q"],
                         "expected_route": c["route"], "actual_route": r["route"],
                         "route_ok": ok_route, "answer_ok": ok_text, "writes_ok": ok_write,
                         "rows_written": f"{written} {table}" if expected is not None else "",
                         "tokens": r["usage"]["total_tokens"], "latency_ms": r["usage"]["latency_ms"],
                         "answer": r["answer"] or err})
            if progress:
                progress(n, len(cases))
    return rows
