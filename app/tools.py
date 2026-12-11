"""SQL-backed tools called by the LLM agents. employee_id always comes from the signed-in user,
never from the LLM. Every tool returns {"answer": str, "sql": [ ...executed statements... ]}
so the UI can show exactly which SQL ran, with which parameters, and what came back."""
from datetime import date
from .database import get_connection


def _exec(conn, log, query, params=(), fetch="one"):
    cur = conn.execute(query, params)
    if fetch == "one":
        row = cur.fetchone()
        result = dict(row) if row else None
    elif fetch == "all":
        result = [dict(r) for r in cur.fetchall()]
    else:  # write
        result = {"rowcount": cur.rowcount, "lastrowid": cur.lastrowid}
    log.append({"query": " ".join(query.split()), "params": list(params), "result": result})
    return result


# ---------------- Leave ----------------
def get_leave_balance(employee_id: str) -> dict:
    log = []
    with get_connection() as conn:
        row = _exec(conn, log,
            "SELECT employee_name, annual_leave_balance, sick_leave_balance "
            "FROM employees WHERE employee_id = ?", (employee_id,))
    if row is None:
        return {"answer": f"No employee found for ID {employee_id}.", "sql": log}
    return {"answer": f"{row['employee_name']} ({employee_id}) has {row['annual_leave_balance']} "
                      f"annual leave days and {row['sick_leave_balance']} sick leave days remaining.",
            "sql": log}


def apply_leave(employee_id: str, days: int, leave_type: str = "annual", start_date: str | None = None) -> dict:
    log = []
    start_date = start_date or date.today().isoformat()
    column = "annual_leave_balance" if leave_type == "annual" else "sick_leave_balance"
    if days <= 0:
        return {"answer": "Number of leave days must be at least 1.", "sql": log}
    with get_connection() as conn:
        row = _exec(conn, log, f"SELECT {column} AS balance FROM employees WHERE employee_id = ?", (employee_id,))
        if row is None:
            return {"answer": f"No employee found for ID {employee_id}.", "sql": log}
        if row["balance"] < days:
            return {"answer": f"Leave not applied: you asked for {days} {leave_type} day(s) "
                              f"but only {row['balance']} remain.", "sql": log}
        ins = _exec(conn, log,
            "INSERT INTO leave_requests (employee_id, leave_type, start_date, days) VALUES (?, ?, ?, ?)",
            (employee_id, leave_type, start_date, days), fetch="write")
        _exec(conn, log, f"UPDATE employees SET {column} = {column} - ? WHERE employee_id = ?",
              (days, employee_id), fetch="write")
        conn.commit()
    return {"answer": f"Leave request #{ins['lastrowid']} approved: {days} {leave_type} day(s) from "
                      f"{start_date}. Remaining {leave_type} balance: {row['balance'] - days} day(s).",
            "sql": log}


def list_leave_requests(employee_id: str) -> dict:
    log = []
    with get_connection() as conn:
        rows = _exec(conn, log,
            "SELECT request_id, leave_type, start_date, days, status FROM leave_requests "
            "WHERE employee_id = ? ORDER BY request_id DESC", (employee_id,), fetch="all")
    if not rows:
        return {"answer": "You have no leave requests on record.", "sql": log}
    lines = [f"#{r['request_id']}: {r['days']} {r['leave_type']} day(s) from {r['start_date']} — {r['status']}" for r in rows]
    return {"answer": "Your leave requests:\n" + "\n".join(lines), "sql": log}


# ---------------- Salary ----------------
def estimate_salary_deduction(employee_id: str, unpaid_days: int) -> dict:
    log = []
    if unpaid_days <= 0:
        return {"answer": "Unpaid days must be at least 1.", "sql": log}
    if unpaid_days > 31:
        return {"answer": "Please enter 31 unpaid days or fewer.", "sql": log}
    with get_connection() as conn:
        row = _exec(conn, log, "SELECT monthly_salary FROM employees WHERE employee_id = ?", (employee_id,))
    if row is None:
        return {"answer": f"No employee found for ID {employee_id}.", "sql": log}
    deduction = row["monthly_salary"] / 30 * unpaid_days
    return {"answer": f"Estimated deduction for {unpaid_days} unpaid day(s): INR {deduction:,.2f} "
                      f"(monthly salary / 30 x {unpaid_days}). This is an estimate; payroll must confirm.",
            "sql": log}


# ---------------- IT ----------------
CATEGORIES = {"Hardware", "Network", "Access", "Email", "Software", "General"}


def create_it_ticket(employee_id: str, description: str, category: str = "General") -> dict:
    log = []
    category = category if category in CATEGORIES else "General"
    with get_connection() as conn:
        exists = _exec(conn, log, "SELECT employee_id FROM employees WHERE employee_id = ?", (employee_id,))
        if exists is None:
            return {"answer": f"No employee found for ID {employee_id}; ticket not created.", "sql": log}
        ins = _exec(conn, log,
            "INSERT INTO it_tickets (employee_id, category, description) VALUES (?, ?, ?)",
            (employee_id, category, description), fetch="write")
        conn.commit()
    return {"answer": f"IT ticket #{ins['lastrowid']} created ({category}) with status OPEN.", "sql": log}


def list_it_tickets(employee_id: str) -> dict:
    log = []
    with get_connection() as conn:
        rows = _exec(conn, log,
            "SELECT ticket_id, category, status, description FROM it_tickets "
            "WHERE employee_id = ? ORDER BY ticket_id DESC", (employee_id,), fetch="all")
    if not rows:
        return {"answer": "You have no IT tickets.", "sql": log}
    lines = [f"#{r['ticket_id']} [{r['category']}] {r['status']} — {r['description']}" for r in rows]
    return {"answer": "Your IT tickets:\n" + "\n".join(lines), "sql": log}
