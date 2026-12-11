"""LangGraph workflow, LLM-driven end to end.

  START → supervisor (LLM, structured output: route + confidence)
        ├─ policy_agent  : OpenAI embeddings retrieval → LLM grounded answer with citations
        ├─ leave_agent   : LLM tool calling → get_leave_balance / apply_leave / list_leave_requests → SQLite
        ├─ salary_agent  : LLM tool calling → estimate_salary_deduction → SQLite
        ├─ it_agent      : LLM tool calling → create_it_ticket / list_it_tickets → SQLite
        ├─ clarify       : LLM asks one clarifying question (low confidence or vague)
        └─ out_of_scope  : fixed refusal, no LLM call
  → END

Every node appends entries to state["trace"]: LLM prompts and responses, tool calls, SQL and retrieval scores.
"""
import json
import operator
from datetime import date
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from . import config, prompts, retriever, schemas, tools
from .database import get_connection
from .llm import call_chat, call_structured

AGENTS = ["policy_agent", "leave_agent", "salary_agent", "it_agent"]
ROUTES = AGENTS + ["clarify", "out_of_scope"]


class AssistantState(TypedDict, total=False):
    employee_id: str
    employee_name: str
    question: str
    history: list            # recent chat turns: [{"role": "user"|"assistant", "content": str}]
    route: str
    confidence: float
    reason: str
    answer: str
    trace: Annotated[list, operator.add]


def _history_messages(state) -> list:
    msgs = []
    for h in (state.get("history") or [])[-config.HISTORY_TURNS:]:
        msgs.append(HumanMessage(h["content"]) if h["role"] == "user" else AIMessage(h["content"]))
    return msgs


# ---------------------------------------------------------------- supervisor
def supervisor(state: AssistantState):
    messages = [SystemMessage(prompts.SUPERVISOR), *_history_messages(state), HumanMessage(state["question"])]
    decision, entry = call_structured(schemas.RouteDecision, messages, "supervisor", "Supervisor LLM: intent routing")
    decision.confidence = max(0.0, min(1.0, decision.confidence))
    route, note = decision.route, ""
    if route in AGENTS and decision.confidence < config.ROUTER_MIN_CONFIDENCE:
        route, note = "clarify", f" (confidence {decision.confidence:.2f} < {config.ROUTER_MIN_CONFIDENCE} → clarify)"
    entry["decision"] = {"route": route, "llm_route": decision.route, "confidence": decision.confidence,
                         "reason": decision.reason + note}
    return {"route": route, "confidence": decision.confidence, "reason": decision.reason + note, "trace": [entry]}


# ---------------------------------------------------------------- tool-calling agents
DISPATCH = {
    "get_leave_balance": lambda emp, a: tools.get_leave_balance(emp),
    "apply_leave": lambda emp, a: tools.apply_leave(emp, a.days, a.leave_type, a.start_date),
    "list_leave_requests": lambda emp, a: tools.list_leave_requests(emp),
    "estimate_salary_deduction": lambda emp, a: tools.estimate_salary_deduction(emp, a.unpaid_days),
    "create_it_ticket": lambda emp, a: tools.create_it_ticket(emp, a.description, a.category),
    "list_it_tickets": lambda emp, a: tools.list_it_tickets(emp),
}
SCHEMA_BY_NAME = {s.__name__: s for s in schemas.LEAVE_TOOLS + schemas.SALARY_TOOLS + schemas.IT_TOOLS}


def run_tool_agent(state: AssistantState, node: str, system_prompt: str, allowed: list) -> dict:
    """Standard tool-calling loop: LLM → tool(s) → LLM … until the LLM replies without a tool call."""
    emp = state["employee_id"]
    allowed_names = {t.__name__ for t in allowed}
    messages = [SystemMessage(system_prompt.format(employee_id=emp, employee_name=state.get("employee_name", emp),
                                                   today=date.today().isoformat())),
                *_history_messages(state), HumanMessage(state["question"])]
    trace = []
    ai = None
    for rnd in range(1, config.MAX_TOOL_ROUNDS + 2):
        last_round = rnd > config.MAX_TOOL_ROUNDS
        # last round: tools stay declared but tool_choice="none" forces a final text answer
        ai, entry = call_chat(messages, node, f"{node} LLM (round {rnd})", allowed,
                              tool_choice="none" if last_round else None)
        trace.append(entry)
        messages.append(ai)
        if not ai.tool_calls:
            break
        for tc in ai.tool_calls:
            name = tc["name"]
            step = {"node": node, "title": f"Tool: {name}", "kind": "tool",
                    "tool_call": {"name": name, "args_from_llm": tc["args"], "employee_id_injected": emp}}
            try:
                if name not in allowed_names:
                    raise PermissionError(f"Tool {name} is not allowed for {node}.")
                args = SCHEMA_BY_NAME[name](**tc["args"])
                result = DISPATCH[name](emp, args)
                step.update(result=result["answer"], sql=result["sql"])
                content = result["answer"]
            except (ValidationError, PermissionError, TypeError) as exc:
                content = f"Tool error: {exc}"
                step.update(result=content, sql=[])
            trace.append(step)
            messages.append(ToolMessage(content=content, tool_call_id=tc["id"]))
    return {"answer": ai.content if ai else "", "trace": trace}


def leave_agent(state):
    return run_tool_agent(state, "leave_agent", prompts.LEAVE_AGENT, schemas.LEAVE_TOOLS)


def salary_agent(state):
    return run_tool_agent(state, "salary_agent", prompts.SALARY_AGENT, schemas.SALARY_TOOLS)


def it_agent(state):
    return run_tool_agent(state, "it_agent", prompts.IT_AGENT, schemas.IT_TOOLS)


# ---------------------------------------------------------------- RAG policy agent
def policy_agent(state: AssistantState):
    hits = retriever.search(state["question"])
    rstep = {"node": "policy_agent", "title": "Retrieval: OpenAI embeddings + cosine", "kind": "retrieval", **hits}
    if not hits["selected"]:
        return {"answer": "I couldn't find that in the HR policy. Please contact HR.", "trace": [rstep]}
    context = "\n".join(f"[{h['title']}] {h['passage']}" for h in hits["selected"])
    messages = [SystemMessage(prompts.POLICY_AGENT.format(context=context)),
                *_history_messages(state), HumanMessage(state["question"])]
    ai, entry = call_chat(messages, "policy_agent", "Policy LLM: grounded answer")
    answer = ai.content
    if "couldn't find" not in answer.lower():
        titles = [h["title"] for h in hits["selected"]]
        cited = [t for t in titles if f"[{t}]" in answer] or titles   # prefer what the LLM actually cited
        answer += "\n\nSources: " + ", ".join(cited) + " (data/hr_policy.txt)"
    return {"answer": answer, "trace": [rstep, entry]}


# ---------------------------------------------------------------- clarify / out of scope
def clarify(state: AssistantState):
    messages = [SystemMessage(prompts.CLARIFY), *_history_messages(state), HumanMessage(state["question"])]
    ai, entry = call_chat(messages, "clarify", "Clarify LLM: ask one question")
    return {"answer": ai.content, "trace": [entry]}


def out_of_scope(state: AssistantState):
    return {"answer": prompts.OUT_OF_SCOPE,
            "trace": [{"node": "out_of_scope", "title": "Guardrail: out of scope", "kind": "guardrail",
                       "result": prompts.OUT_OF_SCOPE}]}


# ---------------------------------------------------------------- graph
def build_graph():
    g = StateGraph(AssistantState)
    g.add_node("supervisor", supervisor)
    for name, fn in [("policy_agent", policy_agent), ("leave_agent", leave_agent), ("salary_agent", salary_agent),
                     ("it_agent", it_agent), ("clarify", clarify), ("out_of_scope", out_of_scope)]:
        g.add_node(name, fn)
        g.add_edge(name, END)
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", lambda s: s["route"], {r: r for r in ROUTES})
    return g.compile()


assistant_graph = build_graph()


def _employee_name(emp: str) -> str:
    with get_connection() as c:
        row = c.execute("SELECT employee_name FROM employees WHERE employee_id = ?", (emp,)).fetchone()
    return row["employee_name"] if row else emp


def ask_assistant(employee_id: str, question: str, history: list | None = None) -> dict:
    initial = {"employee_id": employee_id, "employee_name": _employee_name(employee_id),
               "question": question, "history": history or [], "trace": []}
    result = assistant_graph.invoke(initial)
    trace = [{"node": "start", "title": "Prompt received", "kind": "input",
              "state": {k: v for k, v in initial.items() if k != "trace"}}] + result["trace"]
    usage = {"llm_calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "latency_ms": 0}
    for t in trace:
        if t.get("kind") == "llm":
            usage["llm_calls"] += 1
            usage["latency_ms"] += t["latency_ms"]
            for k in ("input_tokens", "output_tokens", "total_tokens"):
                usage[k] += t["usage"].get(k, 0)
    return {"route": result["route"], "confidence": result.get("confidence"), "reason": result.get("reason"),
            "answer": result["answer"], "trace": trace, "usage": usage}
