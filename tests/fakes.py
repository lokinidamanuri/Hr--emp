"""Scripted stand-ins for ChatOpenAI and OpenAIEmbeddings so the graph can be unit-tested
offline, with no API key and no cost. The live tests (test_live.py) use the real OpenAI API."""
import hashlib
import re

from langchain_core.messages import AIMessage

from app.schemas import RouteDecision


def _route(q: str):
    q = q.lower()
    if "salary of" in q or "all salaries" in q:
        return "out_of_scope", 0.95
    if q.strip() == "leave":
        return "clarify", 0.3
    if "policy" in q or "allowance" in q:
        return "policy_agent", 0.9
    if "deduct" in q:
        return "salary_agent", 0.9
    if "balance" in q or "apply" in q:
        return "leave_agent", 0.9
    if "laptop" in q or "ticket" in q:
        return "it_agent", 0.9
    return "policy_agent", 0.8


class _Structured:
    def invoke(self, messages):
        r, c = _route(messages[-1].content)
        return {"parsed": RouteDecision(route=r, confidence=c, reason="fake"), "raw": AIMessage(""), "parsing_error": None}


class _Bound:
    def __init__(self, tools, tool_choice):
        self.names = [t.__name__ for t in tools]
        self.tool_choice = tool_choice

    def invoke(self, messages):
        last = messages[-1]
        if last.type == "tool" or self.tool_choice == "none":
            return AIMessage(last.content)
        q = last.content.lower()
        days = [int(n) for n in re.findall(r"\b(\d{1,2})\b", q)]
        if "forbidden" in q:                     # LLM tries a tool outside this agent's allow-list
            call = ("estimate_salary_deduction", {"unpaid_days": 1})
        elif "apply" in q:
            # the LLM tries to smuggle in another employee's ID: it must be ignored
            call = ("apply_leave", {"days": days[0], "leave_type": "annual", "employee_id": "E1002"})
        elif "balance" in q:
            call = ("get_leave_balance", {})
        elif "deduct" in q:
            call = ("estimate_salary_deduction", {"unpaid_days": days[0]})
        else:
            call = ("create_it_ticket", {"category": "Hardware", "description": "Laptop does not start"})
        return AIMessage("", tool_calls=[{"name": call[0], "args": call[1], "id": "call_1", "type": "tool_call"}])


class FakeChat:
    def with_structured_output(self, schema, include_raw=False):
        return _Structured()

    def bind_tools(self, tools, tool_choice=None):
        return _Bound(tools, tool_choice)

    def invoke(self, messages):
        system = messages[0].content
        if "Policy passages" in system:
            first = system.split("Policy passages:")[1].strip().splitlines()[0]
            return AIMessage(first)
        return AIMessage("Could you tell me more about what you need?")


class FakeEmbeddings:
    @staticmethod
    def _vec(text):
        v = [0.0] * 128
        for w in re.findall(r"[a-z]{4,}", text.lower()):
            v[int(hashlib.md5(w[:5].encode()).hexdigest(), 16) % 128] += 1
        v[0] += 0.01
        return v

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)
