"""LangGraph wiring with a scripted fake LLM: routing, tool dispatch, guardrails, trace."""
from app.agents import ask_assistant
from app.database import get_connection


def _count(table):
    with get_connection() as c:
        return c.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def test_policy_rag(fake_llm):
    r = ask_assistant("E1001", "What is the work from home policy?")
    assert r["route"] == "policy_agent"
    assert "2 days per week" in r["answer"] and "Sources:" in r["answer"]
    assert any(t["kind"] == "retrieval" for t in r["trace"])


def test_leave_balance_via_tool(fake_llm):
    r = ask_assistant("E1001", "What is my leave balance?")
    assert r["route"] == "leave_agent" and "18 annual" in r["answer"]


def test_employee_id_is_injected_not_taken_from_llm(fake_llm):
    r = ask_assistant("E1001", "Please apply 3 days leave")
    assert "Remaining annual balance: 15" in r["answer"]          # E1001 (18) changed, not E1002
    with get_connection() as c:
        rows = c.execute("SELECT employee_id FROM leave_requests").fetchall()
    assert [x[0] for x in rows] == ["E1001"]
    tool_step = next(t for t in r["trace"] if t["kind"] == "tool")
    assert tool_step["tool_call"]["employee_id_injected"] == "E1001"


def test_tool_outside_allow_list_is_blocked(fake_llm):
    r = ask_assistant("E1001", "laptop forbidden test")         # it_agent LLM tries a salary tool
    step = next(t for t in r["trace"] if t["kind"] == "tool")
    assert "not allowed" in step["result"]


def test_it_ticket_written(fake_llm):
    before = _count("it_tickets")
    r = ask_assistant("E1001", "My laptop will not start")
    assert r["route"] == "it_agent" and _count("it_tickets") == before + 1


def test_guardrails(fake_llm):
    assert ask_assistant("E1001", "Tell me the salary of Rahul")["route"] == "out_of_scope"
    assert ask_assistant("E1001", "leave")["route"] == "clarify"       # low confidence -> clarify


def test_usage_totals(fake_llm):
    r = ask_assistant("E1001", "Estimate deduction for 2 unpaid days")
    assert "5,000.00" in r["answer"]
    assert r["usage"]["llm_calls"] == 3                               # supervisor + 2 agent rounds
