"""SQL tools: deterministic, no LLM."""
from app import tools
from app.database import get_connection


def test_leave_balance():
    assert "18 annual leave days" in tools.get_leave_balance("E1001")["answer"]


def test_apply_leave_updates_balance_and_history():
    r = tools.apply_leave("E1001", 2, "annual", "2026-12-24")
    assert "Remaining annual balance: 16" in r["answer"]
    assert [s["query"].split()[0] for s in r["sql"]] == ["SELECT", "INSERT", "UPDATE"]
    assert "2026-12-24" in tools.list_leave_requests("E1001")["answer"]


def test_apply_leave_insufficient_balance_writes_nothing():
    r = tools.apply_leave("E1003", 10, "annual")      # Priya has 5
    assert "Leave not applied" in r["answer"]
    with get_connection() as c:
        assert c.execute("SELECT COUNT(*) FROM leave_requests").fetchone()[0] == 0


def test_salary_deduction():
    assert "INR 5,000.00" in tools.estimate_salary_deduction("E1001", 2)["answer"]
    assert "31 unpaid days or fewer" in tools.estimate_salary_deduction("E1001", 45)["answer"]


def test_it_ticket_create_and_list():
    assert "#1 created (Network)" in tools.create_it_ticket("E1001", "VPN drops", "Network")["answer"]
    assert "VPN drops" in tools.list_it_tickets("E1001")["answer"]


def test_unknown_employee():
    assert "No employee found" in tools.get_leave_balance("E9999")["answer"]
