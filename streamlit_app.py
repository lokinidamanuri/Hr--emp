"""Enterprise HR Policy Assistant — LLM edition (OpenAI + LangGraph + SQLite), Streamlit UI.
Run:  streamlit run streamlit_app.py"""
import json

import pandas as pd
import streamlit as st

from app import config, database, prompts, schemas

st.set_page_config(page_title="HR Policy Assistant (LLM)", layout="wide")


@st.cache_resource
def _init_db():
    database.initialize_database()
    return True


_init_db()
ss = st.session_state
ss.setdefault("messages", [])
ss.setdefault("last", None)
ss.setdefault("pending", None)

COLOR = {"policy_agent": "#0d7a72", "leave_agent": "#1d64c2", "salary_agent": "#a86400", "it_agent": "#7a3fb0",
         "clarify": "#666666", "out_of_scope": "#c0262d", "error": "#c0262d"}
LABEL = {"policy_agent": "Policy Agent\\n(RAG)", "leave_agent": "Leave Agent\\n(tools)", "salary_agent": "Salary Agent\\n(tools)",
         "it_agent": "IT Agent\\n(tools)", "clarify": "Clarify", "out_of_scope": "Out of scope\\n(guardrail)"}
SAMPLES = {
    "Policy (RAG)": ["How many annual leave days do I get?", "Do I need a medical certificate for sick leave?",
                     "Is there a laptop allowance?"],
    "Leave (SQL)": ["How much leave do I have left?", "Book 2 days annual leave from next Monday", "Show my leave history"],
    "Salary (SQL)": ["If I take 3 unpaid days, how much is deducted?"],
    "IT (SQL)": ["My VPN keeps disconnecting", "What's the status of my tickets?"],
    "Guardrails": ["Show me Rahul Mehta's salary", "leave"],
}


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("HR Policy Assistant")
    if config.api_key_ok():
        st.success(f"OpenAI connected · `{config.OPENAI_MODEL}`", icon=":material/check_circle:")
        st.caption(f"Key {config.masked_key()} · embeddings `{config.OPENAI_EMBEDDING_MODEL}`")
    else:
        st.error("OPENAI_API_KEY missing", icon=":material/key_off:")

    emps = database.list_employees()
    labels = {e["employee_id"]: f"{e['employee_id']} · {e['employee_name']}" for e in emps}
    st.selectbox("Signed in as", list(labels), format_func=labels.get, key="employee_id",
                 help="Simulated login. The employee ID is injected into every tool call by code; the LLM never chooses it.")
    me = next(e for e in emps if e["employee_id"] == ss.employee_id)
    c1, c2 = st.columns(2)
    c1.metric("Annual leave", me["annual_leave_balance"])
    c2.metric("Sick leave", me["sick_leave_balance"])
    st.caption(f"Department: {me['department']}")

    st.subheader("Try a prompt")
    for group, qs in SAMPLES.items():
        st.markdown(f"**{group}**")
        for q in qs:
            if st.button(q, key=f"s-{q}", width="stretch", disabled=not config.api_key_ok()):
                ss.pending = q
    st.divider()
    c1, c2 = st.columns(2)
    if c1.button("Clear chat", width="stretch"):
        ss.messages, ss.last = [], None
        st.rerun()
    if c2.button("Reset DB", width="stretch"):
        database.reset_database()
        ss.messages, ss.last = [], None
        st.rerun()

if not config.api_key_ok():
    st.title("Add your OpenAI API key to start")
    st.markdown("This project is LLM-based: every answer is produced by OpenAI models through LangGraph.")
    st.code("1. In the project folder, open the file  .env\n"
            "2. Set:   OPENAI_API_KEY=sk-...your key...\n"
            "3. Save the file and restart:  streamlit run streamlit_app.py", language=None)
    st.caption("Get a key at https://platform.openai.com/api-keys")
    st.stop()

from app.agents import ask_assistant  # noqa: E402  (imported after the key check)


# ------------------------------------------------------------------ helpers
def history_for_llm() -> list:
    return [{"role": m["role"], "content": m["content"]} for m in ss.messages][-config.HISTORY_TURNS:]


def ask(question: str):
    history = history_for_llm()
    try:
        with st.spinner("Thinking…"):
            result = ask_assistant(ss.employee_id, question, history)
    except Exception as exc:
        result = {"route": "error", "confidence": None, "reason": f"{type(exc).__name__}",
                  "answer": f"Error calling OpenAI: {exc}", "trace": [], "usage": {"llm_calls": 0, "total_tokens": 0, "latency_ms": 0}}
    ss.messages.append({"role": "user", "content": question})
    ss.messages.append({"role": "assistant", "content": result["answer"], "result": result})
    ss.last = {"question": question, **result}


def workflow_dot(result: dict | None) -> str:
    on = set()
    if result and result["trace"]:
        kinds = {t.get("kind") for t in result["trace"]}
        on = {"user", "supervisor", "answer", result["route"]} | {t["node"] for t in result["trace"]}
        if "llm" in kinds:
            on.add("openai")
        if "retrieval" in kinds:
            on |= {"embed", "policy_doc"}
        if any(t.get("sql") for t in result["trace"]):
            on.add("sqlite")

    def node(n, label, shape="box", color="#555555"):
        if n in on:
            return f'{n} [label="{label}", shape={shape}, style="filled,rounded", fillcolor="#fff0eb", color="#ff4a1c", penwidth=2.5];'
        return f'{n} [label="{label}", shape={shape}, style="rounded", color="{color}"];'

    def edge(a, b, label="", dashed=False):
        hot = a in on and b in on
        attrs = ['color="#ff4a1c"', "penwidth=2.4"] if hot else ['color="#aaaaaa"']
        if dashed:
            attrs.append("style=dashed")
        if label:
            attrs.append(f"label={json.dumps(label)}")
        return f"{a} -> {b} [{', '.join(attrs)}, fontsize=9];"

    agents = ["policy_agent", "leave_agent", "salary_agent", "it_agent", "clarify", "out_of_scope"]
    return "\n".join([
        "digraph G { rankdir=LR; node [fontname=Helvetica, fontsize=11]; edge [fontname=Helvetica];",
        node("user", "Employee\\nprompt", "ellipse"),
        'subgraph cluster_g { label="LangGraph"; style=dashed; color="#888888";',
        node("supervisor", "Supervisor LLM\\n(route + confidence)"),
        *[node(a, LABEL[a], color=COLOR[a]) for a in agents],
        "}",
        node("openai", f"OpenAI\\n{config.OPENAI_MODEL}", "component", "#10a37f"),
        node("embed", f"Embeddings\\n{config.OPENAI_EMBEDDING_MODEL}", "component", "#10a37f"),
        node("policy_doc", "hr_policy.txt", "note"),
        node("sqlite", "SQLite\\nenterprise.db", "cylinder"),
        node("answer", "Answer", "ellipse"),
        edge("user", "supervisor"),
        *[edge("supervisor", a) for a in agents],
        edge("supervisor", "openai", "LLM", True),
        *[edge(a, "openai", "LLM", True) for a in ["policy_agent", "leave_agent", "salary_agent", "it_agent", "clarify"]],
        edge("policy_agent", "embed", "search", True), edge("embed", "policy_doc"),
        *[edge(a, "sqlite", "SQL") for a in ["leave_agent", "salary_agent", "it_agent"]],
        *[edge(a, "answer") for a in agents],
        "}",
    ])


def render_trace(result: dict):
    u = result["usage"]
    c = st.columns(4)
    c[0].metric("Route", result["route"])
    c[1].metric("Confidence", f"{result['confidence']:.2f}" if result.get("confidence") is not None else "—")
    c[2].metric("LLM calls · tokens", f"{u['llm_calls']} · {u['total_tokens']}")
    c[3].metric("LLM latency", f"{u['latency_ms']} ms")
    st.graphviz_chart(workflow_dot(result), width="stretch")
    for i, step in enumerate(result["trace"], 1):
        kind = step.get("kind")
        head = f"{i}. {step['title']}"
        if kind == "llm":
            head += f"  ·  {step['usage'].get('total_tokens', 0)} tokens · {step['latency_ms']} ms"
        with st.expander(head, expanded=kind in ("llm", "tool") and i <= 3):
            if kind == "input":
                st.json(step["state"])
            elif kind == "llm":
                st.caption(f"model `{step['model']}`" + (f" · tools offered: {', '.join(step['tools_offered'])}"
                                                        if step.get("tools_offered") else ""))
                left, right = st.columns(2)
                with left:
                    st.markdown("**Prompt sent to the LLM**")
                    for m in step["prompt"]:
                        st.markdown(f"`{m['role']}`")
                        body = m["content"] if m["content"] else json.dumps(m.get("tool_calls", ""), indent=1)
                        st.code(body, language=None, wrap_lines=True)
                with right:
                    st.markdown("**LLM response**")
                    st.json(step["response"])
                    if step.get("decision"):
                        st.markdown("**Routing decision**")
                        st.json(step["decision"])
                    st.markdown("**Token usage**")
                    st.json(step["usage"])
            elif kind == "tool":
                left, right = st.columns(2)
                left.markdown("**Tool call (from the LLM)**")
                left.json(step["tool_call"])
                right.markdown("**Tool result (sent back to the LLM)**")
                right.code(step["result"], language=None, wrap_lines=True)
                for s in step.get("sql", []):
                    st.markdown("**SQL executed**")
                    st.code(s["query"] + "\n-- params: " + json.dumps(s["params"]), language="sql")
                    st.json(s["result"])
            elif kind == "retrieval":
                st.caption(f"`{step['embedding_model']}` · top_k={step['top_k']} · min_score={step['min_score']} · "
                           f"{step['latency_ms']} ms")
                sel = {s["title"] for s in step["selected"]}
                st.dataframe(pd.DataFrame([{"selected": r["title"] in sel, "score": r["score"], "title": r["title"],
                                            "passage": r["passage"]} for r in step["ranked"]]),
                             hide_index=True, width="stretch")
            else:
                st.write(step.get("result", ""))


# ------------------------------------------------------------------ main
if ss.pending:
    q, ss.pending = ss.pending, None
    ask(q)
    st.rerun()

tab_chat, tab_flow, tab_db, tab_eval, tab_prompts = st.tabs(
    ["Assistant", "Workflow trace", "Database", "Evaluation", "Prompts & tools"])

with tab_chat:
    st.subheader("Ask about HR policy, your leave, salary deductions or IT")
    for m in ss.messages:
        with st.chat_message(m["role"]):
            if m["role"] == "user":
                st.markdown(m["content"])
            else:
                st.markdown(m["content"])
                r = m["result"]
                conf = f" · confidence {r['confidence']:.2f}" if r.get("confidence") is not None else ""
                st.markdown(f"<span style='color:{COLOR.get(r['route'], '#666')};font-weight:600'>{r['route']}</span>"
                            f"<span style='color:gray'>{conf} · {r['usage']['llm_calls']} LLM calls · "
                            f"{r['usage']['total_tokens']} tokens · {r['usage']['latency_ms']} ms — {r['reason']}</span>",
                            unsafe_allow_html=True)
    if not ss.messages:
        st.info("Pick a sample prompt on the left or type below. Open **Workflow trace** to see every prompt, "
                "LLM response, tool call and SQL statement.")

prompt = st.chat_input("e.g. Book 2 days annual leave from next Monday")
if prompt:
    ask(prompt)
    st.rerun()

with tab_flow:
    if ss.last:
        st.markdown(f"**Prompt:** {ss.last['question']}")
        st.markdown(f"**Answer:** {ss.last['answer']}")
        render_trace(ss.last)
    else:
        st.graphviz_chart(workflow_dot(None), width="stretch")
        st.info("Ask something to see the path light up and every LLM call in detail.")

with tab_db:
    only_me = st.toggle("Only my rows", value=False)
    where, p = (" WHERE employee_id = ?", (ss.employee_id,)) if only_me else ("", ())
    with database.get_connection() as conn:
        for title, sql in [("employees", "SELECT * FROM employees"),
                           ("leave_requests", "SELECT * FROM leave_requests{w} ORDER BY request_id DESC"),
                           ("it_tickets", "SELECT * FROM it_tickets{w} ORDER BY ticket_id DESC")]:
            st.markdown(f"**{title}**")
            q = sql.format(w=where) if "{w}" in sql else sql + where
            st.dataframe(pd.read_sql(q, conn, params=p), hide_index=True, width="stretch")
    st.caption(f"File: {database.DB_PATH}")

with tab_eval:
    from app.eval_cases import CASES, EMPLOYEE
    st.markdown(f"Runs **{len(CASES)} golden cases** as {EMPLOYEE} against the live OpenAI model on a throwaway copy "
                "of the database (your demo data is not touched). Each case checks the route, the answer content and "
                "how many rows were written.")
    st.caption("Uses roughly 40–60 LLM calls; with gpt-4o-mini that costs about a cent.")
    if st.button("Run evaluation", type="primary"):
        from app.evaluate import run_eval
        bar = st.progress(0.0, text="Running…")
        rows = run_eval(progress=lambda n, t: bar.progress(n / t, text=f"Case {n} of {t}"))
        bar.empty()
        ss.eval_rows = rows
    if ss.get("eval_rows"):
        df = pd.DataFrame(ss.eval_rows)
        c = st.columns(4)
        c[0].metric("Passed", f"{int(df['pass'].sum())} / {len(df)}")
        c[1].metric("Routing accuracy", f"{df['route_ok'].mean():.0%}")
        c[2].metric("Total tokens", f"{int(df['tokens'].sum()):,}")
        c[3].metric("Avg LLM latency", f"{df['latency_ms'].mean():.0f} ms")
        st.dataframe(df, hide_index=True, width="stretch")

with tab_prompts:
    st.markdown("Every system prompt and tool schema the LLM sees. Edit them in `app/prompts.py` and `app/schemas.py`.")
    for name in ["SUPERVISOR", "POLICY_AGENT", "LEAVE_AGENT", "SALARY_AGENT", "IT_AGENT", "CLARIFY", "OUT_OF_SCOPE"]:
        with st.expander(name):
            st.code(getattr(prompts, name), language=None, wrap_lines=True)
    st.markdown("**Supervisor structured output**")
    st.json(schemas.RouteDecision.model_json_schema(), expanded=False)
    st.markdown("**Tools per agent** (no employee_id field — injected by code)")
    for agent, ts in [("leave_agent", schemas.LEAVE_TOOLS), ("salary_agent", schemas.SALARY_TOOLS), ("it_agent", schemas.IT_TOOLS)]:
        with st.expander(agent):
            for t in ts:
                st.markdown(f"`{t.__name__}` — {t.__doc__}")
                st.json(t.model_json_schema(), expanded=False)
