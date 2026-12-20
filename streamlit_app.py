"""Enterprise HR Policy Assistant — LLM edition (OpenAI + LangGraph + SQLite), Streamlit UI.
Run:  streamlit run streamlit_app.py"""
import json

import pandas as pd
import streamlit as st

from app import config, database, prompts, schemas

st.set_page_config(page_title="HR Policy Assistant (LLM)", layout="wide", page_icon="✦")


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


def history_for_llm() -> list:
    return [{"role": m["role"], "content": m["content"]} for m in ss.messages][-config.HISTORY_TURNS:]


def ask(question: str):
    history = history_for_llm()
    try:
        from app.agents import ask_assistant
        with st.spinner("Thinking…"):
            result = ask_assistant(ss.employee_id, question, history)
    except Exception as exc:
        result = {"route": "error", "confidence": None, "reason": f"{type(exc).__name__}",
                  "answer": "Could not complete the request. Check your connection and API configuration. Verify any changes before retrying.", "trace": [], "usage": {"llm_calls": 0, "total_tokens": 0, "latency_ms": 0}}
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


PAGES = ["Assistant", "Workflow trace", "Database", "Evaluation", "Prompts & tools"]
ss.setdefault("page", PAGES[0])
ready = config.api_key_ok()

st.html("""
<style>
@media (prefers-color-scheme: light) {
.stApp, [data-testid="stHeader"] {background:#f7f8fc;color:#17213b}
[data-testid="stSidebar"] {background:white;border-right:1px solid #e2e6f0}
}
.stMainBlockContainer {max-width:960px;padding-top:4rem;padding-bottom:3rem}
.stApp button[kind="secondary"], .stApp button[kind="primary"] {
    min-height:44px;border-radius:10px;border:1px solid #e2e6f0;
    background:white;color:#17213b;font-weight:600}
.stApp button[kind="primary"] {background:#5046dc;color:white;border-color:#5046dc}
.stApp button[kind="secondary"]:hover {background:#ecebff;color:#4436b8;border-color:#5046dc}
.stApp button[kind="primary"]:hover {background:#4338ca}
.stApp button:active:not(:disabled) {transform:translateY(1px)}
.stApp button:focus-visible {outline:3px solid #5046dc;outline-offset:3px}
.stApp button:disabled {opacity:.6;cursor:not-allowed}
.st-key-annual,.st-key-sick {padding:16px 24px;border-radius:16px}
.st-key-annual {background:#ecebff;color:#4436b8}
.st-key-sick {background:#def6ef;color:#08735d}
.st-key-quick button[kind="secondary"] {min-height:88px;justify-content:flex-start;
    text-align:left;padding:16px;border-radius:14px;box-shadow:0 3px 8px #17213b08}
.st-key-quick button p {text-align:left}
.st-key-menu button[kind] {justify-content:flex-start;border:0;text-align:left}
.st-key-menu button[kind="primary"] {background:#ecebff;color:#4436b8}
[data-testid="stChatMessage"] {background:white;border-radius:16px}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {background:#ecebff}
[data-testid="stChatInput"] {border-radius:16px;border:1px solid #c7cbe0}
@media(max-width:640px){
.stMainBlockContainer {padding:4rem 1rem 2rem}
.stApp h1 {font-size:1.65rem}
.st-key-quick button[kind="secondary"] {min-height:52px}
.st-key-balances [data-testid="stColumn"] {min-width:0!important;width:46%!important;flex:1 1 46%!important}
.st-key-sick,.st-key-annual {padding:12px}
.st-key-balances [data-testid="stMetricValue"] {font-size:1.4rem}
}
</style>
""")


def navigate(page):
    ss.page = page


def clear_chat():
    ss.messages, ss.last, ss.pending = [], None, None
    navigate("Assistant")


def submit(question):
    ss.pending = question
    navigate("Assistant")


@st.dialog("Reset the demo database?")
def confirm_reset():
    st.warning("This deletes all demo leave requests and IT tickets and restores employee balances for everyone.")
    if st.button("Reset all demo data", type="primary"):
        database.reset_database()
        clear_chat()
        ss.pop("eval_rows", None)
        st.rerun()
    if st.button("Cancel"):
        st.rerun()


employees = {e["employee_id"]: e for e in database.list_employees()}
with st.sidebar:
    st.markdown("## :violet[✦] PeopleDesk")
    st.button("New chat", icon=":material/add:", type="primary", width="stretch", on_click=clear_chat)
    st.caption("WORKSPACE")
    with st.container(key="menu"):
        for page, icon in zip(PAGES, ["chat_bubble", "account_tree", "database", "bar_chart", "code"]):
            st.button(page, icon=f":material/{icon}:", width="stretch",
                      type="primary" if page == ss.page else "secondary",
                      on_click=navigate, args=(page,))
    st.divider()
    eid = st.selectbox("Demo employee", list(employees), key="employee_id",
                       format_func=lambda k: employees[k]["employee_name"], on_change=clear_chat)
    me = employees[eid]
    st.caption(f"{eid} · {me['department']} · Simulated login")
    left, right = st.columns(2)
    left.button("Clear chat", on_click=clear_chat, width="stretch")
    if right.button("Reset DB", width="stretch"):
        confirm_reset()

if ready and ss.pending:
    question, ss.pending = ss.pending, None
    ask(question)
    st.rerun()

st.markdown("**HR Policy Assistant**　 " + (":green[● API key configured]" if ready else "· Demo mode"))
st.divider()
if not ready:
    st.info("Set OPENAI_API_KEY in your environment or Streamlit secrets and restart to enable chat and evaluation.")

if ss.page == "Assistant":
    if not ss.messages:
        st.title("Hello, " + me["employee_name"].split()[0])
        st.write("What can I help you with today?")
        with st.container(key="balances"):
            for column, kind in zip(st.columns(2), ["annual", "sick"]):
                with column.container(key=kind):
                    days = me[kind + "_leave_balance"]
                    st.metric(kind.capitalize() + " leave", f"{days} day" + ("" if days == 1 else "s"))
        st.subheader("Quick questions")
        shortcuts = [
            ("Leave", "How much annual leave do I have left?"),
            ("Policy", "What is the laptop allowance?"),
            ("Pay", "If I take 3 unpaid days, how much is deducted?"),
            ("IT support", "What's the status of my tickets?"),
        ]
        with st.container(key="quick"):
            for index, (label, q) in enumerate(shortcuts):
                if index % 2 == 0:
                    pair = st.columns(2)
                pair[index % 2].button(f"**{label}**  \n{q}", icon=":material/north_east:",
                                       width="stretch", disabled=not ready, on_click=submit, args=(q,))
        with st.expander("More sample questions"):
            for group, questions in SAMPLES.items():
                st.caption(group)
                for q in questions:
                    st.button(q, key="sample-" + q, disabled=not ready, on_click=submit, args=(q,))
    else:
        st.title("Conversation")
        for message in ss.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if "result" in message:
                    r = message["result"]
                    usage = r["usage"]
                    st.caption(f"{r['route']} · {usage['llm_calls']} calls · {usage['total_tokens']} tokens · {usage['latency_ms']} ms")
        st.button("View workflow", on_click=navigate, args=("Workflow trace",))
        if ss.last["route"] == "leave_agent":
            c1, c2 = st.columns(2)
            c1.button("Show leave history", on_click=submit, args=("Show my leave history",), disabled=not ready)
            c2.button("Apply for leave", on_click=submit, args=("I want to apply for leave. What details do you need?",), disabled=not ready)
    with st.container():
        question = st.chat_input("Ask about leave, pay, policies or IT…", disabled=not ready)
        if question and question.strip():
            submit(question.strip())
            st.rerun()
        st.caption("Check important decisions with HR.")
else:
    st.title(ss.page)

if ss.page == "Workflow trace":
    if ss.last:
        st.markdown(f"**Prompt:** {ss.last['question']}")
        st.markdown(f"**Answer:** {ss.last['answer']}")
        render_trace(ss.last)
    else:
        st.graphviz_chart(workflow_dot(None), width="stretch")
        st.info("Ask something to see the path light up and every LLM call in detail.")

elif ss.page == "Database":
    table = st.radio("Records", ["Employees", "Leave requests", "IT tickets"], horizontal=True)
    only_me = st.toggle("Only my rows", value=False)
    where, p = (" WHERE employee_id = ?", (ss.employee_id,)) if only_me else ("", ())
    with database.get_connection() as conn:
        for title, sql in [("employees", "SELECT * FROM employees"),
                           ("leave_requests", "SELECT * FROM leave_requests{w} ORDER BY request_id DESC"),
                           ("it_tickets", "SELECT * FROM it_tickets{w} ORDER BY ticket_id DESC")]:
            if title != table.lower().replace(" ", "_"):
                continue
            q = sql.format(w=where) if "{w}" in sql else sql + where
            st.dataframe(pd.read_sql(q, conn, params=p), hide_index=True, width="stretch")
    st.caption(f"File: {database.DB_PATH}")

elif ss.page == "Evaluation":
    from app.eval_cases import CASES, EMPLOYEE
    st.markdown(f"Runs **{len(CASES)} golden cases** as {EMPLOYEE} against the live OpenAI model on a throwaway copy "
                "of the database (your demo data is not touched). Each case checks the route, the answer content and "
                "how many rows were written.")
    st.caption("Uses roughly 40–60 LLM calls; with gpt-4o-mini that costs about a cent.")
    if st.button("Run evaluation", type="primary", disabled=not ready):
        from app.evaluate import run_eval
        bar = st.progress(0.0, text="Running…")
        try:
            rows = run_eval(progress=lambda n, t: bar.progress(n / t, text=f"Case {n} of {t}"))
        except Exception:
            st.error("Evaluation failed. Check model access and try again.")
            st.stop()
        bar.empty()
        ss.eval_rows = rows
    if ss.get("eval_rows"):
        df = pd.DataFrame(ss.eval_rows)
        c = st.columns(4)
        c[0].metric("Passed", f"{int(df['pass'].sum())} / {len(df)}")
        c[1].metric("Routing accuracy", f"{df['route_ok'].mean():.0%}")
        c[2].metric("Total tokens", f"{int(df['tokens'].sum()):,}")
        c[3].metric("Avg LLM latency", f"{df['latency_ms'].mean():.0f} ms")
        st.subheader("Cases passed by route")
        st.bar_chart(df.groupby("expected_route")["pass"].sum(), color="#5046DC", height=240)
        st.dataframe(df, hide_index=True, width="stretch")

elif ss.page == "Prompts & tools":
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
