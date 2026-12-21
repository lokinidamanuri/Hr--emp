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

with st.sidebar:
    st.markdown("## :violet[✦] PeopleDesk")
    dark = st.toggle("Dark mode", value=False, key="dark_mode", help="Switch between light and dark colors.")

dark_palette = """
.stApp {
    --canvas:#101629; --panel:#192239; --ink:#f3f6ff; --muted:#c2cde3;
    --rule:#465675; --selected:#333763; --on-selected:#e0dfff;
    --lavender:#302e60; --purple:#e1dcff; --mint:#123e3b; --teal:#9ff4d8;
}
""" if dark else ""

st.html("""
<style>
.stApp {
    --canvas:#f5f7fc; --panel:#ffffff; --ink:#182139; --muted:#465570;
    --rule:#ced6e4; --selected:#e7e5ff; --on-selected:#322b95;
    --lavender:#e9e7ff; --purple:#33248b; --mint:#d8f6ec; --teal:#075644;
}
DARK_OVERRIDES
.stApp, .stApp [data-testid="stHeader"], .stApp [data-testid="stMain"] {
    background:var(--canvas);color:var(--ink)}
.stApp [data-testid="stSidebar"] {background:var(--panel);color:var(--ink);border-right:1px solid var(--rule)}
.stApp :is(h1,h2,h3,h4,[data-testid="stWidgetLabel"],[data-testid="stMetricValue"],
    [data-testid="stCaptionContainer"],[data-testid="stSidebarCollapseButton"] button,
    [data-testid="stExpandSidebarButton"] button) {color:var(--ink)!important}
.stApp [data-testid="stCaptionContainer"] p {color:var(--muted)!important}
.stApp [data-testid="stMarkdownContainer"]:not(button *,summary *,pre *) {color:inherit}
.stApp :is(button[kind="secondary"],details,[data-testid="stChatMessage"],[data-testid="stChatInput"],
    [data-testid="stChatInput"] textarea,[data-baseweb="select"]>div) {
    color:var(--ink);background:var(--panel);border-color:var(--rule)}
.stApp [data-testid="stChatInput"] div {background-color:transparent}
.stApp [data-testid="stChatInput"] textarea::placeholder {color:var(--muted);opacity:1}
.stApp :is([data-testid="stChatInputSubmitButton"],[data-baseweb="select"] svg,summary) {color:var(--ink);fill:currentColor}
.stApp details summary:hover,.stApp button[kind="secondary"]:hover {background:var(--selected);color:var(--on-selected)}
.stApp .st-key-quick button[kind] :is(p,div,span) {
    white-space:normal!important;overflow-wrap:anywhere;-webkit-line-clamp:unset!important;
    max-height:none!important;text-overflow:clip!important}
.stApp .st-key-menu button[kind="secondary"] {color:var(--ink);background:transparent}
.stApp .st-key-menu button[kind]:hover,.stApp .st-key-menu button[kind="primary"] {
    background:var(--selected);color:var(--on-selected);border:1px solid var(--rule)}
.stApp .st-key-quick button[kind]:disabled {color:var(--ink);background:var(--panel)}
.stApp .balance.annual {background:var(--lavender);color:var(--purple)}
.stApp .balance.sick {background:var(--mint);color:var(--teal)}
.stApp .st-key-quick button[kind] {border-color:var(--rule);box-shadow:0 2px 5px #10182808}

.stMainBlockContainer {max-width:1056px;padding:4.5rem clamp(1rem,4vw,4rem) 3rem}
.stApp h1 {font-size:clamp(1.8rem,3.2vw,2.5rem);letter-spacing:-.035em;line-height:1.2;padding:.35rem 0}
.stApp h3 {font-size:1.3rem;letter-spacing:-.02em;padding:1rem 0 .25rem}
.stApp button:is([kind="primary"],[kind="secondary"]) {
    min-height:46px;border-radius:12px;font-weight:600}
.stApp button[kind="primary"] {background:#493ac9;color:white;border-color:#493ac9}
.stApp button[kind="primary"]:hover {background:#392ba6}
.stApp button:focus-visible {outline:3px solid #847aff;outline-offset:3px}
.stApp button:active:not(:disabled) {transform:translateY(1px)}
.st-key-menu button[kind],.st-key-quick button[kind] {justify-content:flex-start;text-align:left;padding:12px 16px}
.st-key-menu button[kind] {border:1px solid transparent;background:transparent;color:inherit}
.st-key-menu button[kind="primary"],.st-key-menu button[kind]:hover {
    background:var(--selected);color:var(--on-selected);border-color:var(--rule)}
.st-key-menu button[kind] p {font-weight:600}
.st-key-menu button[kind] :is(p,span,div),.st-key-quick button[kind] :is(p,span,div,strong) {
    color:inherit!important;text-align:left;justify-content:flex-start}
.st-key-menu button[kind]>div,.st-key-quick button[kind]>div {width:100%}
.balance {padding:22px 24px;border-radius:18px;display:flex;flex-direction:column;gap:8px}
.balance.annual {background:var(--lavender);color:var(--purple)}
.balance.sick {background:var(--mint);color:var(--teal)}
.balance .label {font-weight:600;font-size:1rem}
.balance .value {font-weight:700;font-size:2.3rem;line-height:1.15;letter-spacing:-.035em}
.balance .unit {font-size:1.1rem;font-weight:500;letter-spacing:0}
.balance span {color:inherit!important}
.st-key-quick button[kind] {min-height:94px;border:1px solid #858aa480;border-radius:16px}
.st-key-quick button[kind] p {font-size:1rem;line-height:1.6}
.st-key-quick button[kind] strong {font-size:1.08rem}
.st-key-quick button[kind]:hover:not(:disabled) {color:var(--on-selected);background:var(--selected);border-color:#7466ef}
.st-key-quick button[kind]:disabled {opacity:1;color:var(--ink);background:var(--panel);border-style:dashed;cursor:not-allowed}
.st-key-quick button[kind]:disabled * {opacity:1!important;-webkit-text-fill-color:currentColor}
[data-testid="stChatMessage"] {border:1px solid #858aa470;border-radius:16px;padding:1rem}
[data-testid="stChatInput"] {border-radius:16px;border:1px solid #858aa4}
@media(max-width:640px){
.stMainBlockContainer {padding:4rem 1rem 2rem}
.st-key-quick button[kind] {min-height:64px;padding:10px 14px}
.st-key-balances [data-testid="stColumn"] {min-width:0!important;width:46%!important;flex:1 1 46%!important}
.balance {padding:16px 12px}
.balance .value {font-size:1.75rem}
.balance .label,.balance .unit {font-size:.94rem}
}
.stApp [data-testid="stChatInput"] textarea {
    color:var(--ink)!important;-webkit-text-fill-color:var(--ink)!important;opacity:1!important}
.stApp [data-testid="stChatInput"] textarea::placeholder {
    color:var(--muted)!important;-webkit-text-fill-color:var(--muted)!important;opacity:1!important}
.stApp [data-testid="stCaptionContainer"],.stApp [data-testid="stCaptionContainer"] *,
.stApp [data-testid="stCaption"],.stApp [data-testid="stCaption"] * {
    color:var(--muted)!important;opacity:1!important}
.stApp [data-testid="stHeader"] button:not([kind="primary"]),
.stApp [data-testid="stSidebarHeader"] button {
    background:var(--panel)!important;color:var(--ink)!important;opacity:1!important}
.stApp [data-testid="stHeader"] button svg,.stApp [data-testid="stSidebarHeader"] button svg {
    fill:var(--ink)!important}
.stApp [data-testid="stSelectbox"] [data-baseweb="select"] div {
    background:var(--panel)!important;color:var(--ink)!important}
.stApp [data-testid="stSidebar"] [role="switch"] {outline:1px solid var(--muted)}
.stApp [data-testid="stMetric"] {color:var(--ink)}
.stApp [data-testid="stChatMessage"] p {color:var(--ink)}
.stApp [data-testid="stHeader"] button *,
.stApp [data-testid="stSidebarHeader"] button *,
.stApp [data-testid="stSidebarCollapseButton"] *,
.stApp [data-testid="stExpandSidebarButton"] * {
    color:var(--ink)!important;opacity:1!important}
/* Keep selected and hovered controls visually distinct in both palettes. */
@media (hover: hover) {
    .stApp button:is([kind="primary"],[kind="secondary"]):enabled:hover,
    .stApp details summary:hover,
    .stApp [data-testid="stToggle"] label:hover,
    .stApp [data-testid="stRadio"] label:hover,
    .stApp [data-baseweb="select"]:hover,
    .stApp [data-testid="stChatInput"]:hover {
        box-shadow:0 0 0 2px #8978f0;
        border-radius:10px;
        cursor:pointer;
    }
    .stApp [data-testid="stChatInput"]:hover {cursor:text}
    .stApp .st-key-menu button[kind="primary"]:hover {
        background:#4133b4;color:white;
    }
}
.stApp :is(summary,button):focus-visible,
.stApp :is([data-testid="stChatInput"],[data-baseweb="select"]):focus-within {
    outline:3px solid #8978f0;outline-offset:2px;
}
.stApp .st-key-quick button[kind]:disabled:hover {
    background:var(--panel);color:var(--ink);cursor:not-allowed;
}
</style>
""".replace("DARK_OVERRIDES", dark_palette))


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
if not ready:
    st.caption("Chat and evaluation are off. Set OPENAI_API_KEY in Streamlit secrets and restart to enable them.")

if ss.page == "Assistant":
    if not ss.messages:
        st.title("Hello, " + me["employee_name"].split()[0])
        st.write("Check your leave balance or ask about pay, HR policies and IT support.")
        with st.container(key="balances"):
            for column, kind in zip(st.columns(2), ["annual", "sick"]):
                with column.container(key=kind):
                    days = me[kind + "_leave_balance"]
                    unit = "day" if days == 1 else "days"
                    st.html(
                        f'<div class="balance {kind}">'
                        f'<span class="label">{kind.capitalize()} leave</span>'
                        f'<span class="value">{int(days)} <span class="unit">{unit}</span></span></div>'
                    )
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
                pair[index % 2].button(f"**{label}**  \n{q}", icon=(":material/north_east:" if ready else ":material/lock:"),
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
