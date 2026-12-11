# Enterprise HR Policy Assistant — LLM edition (v2.0)

An agentic AI assistant built with **OpenAI + LangGraph + SQLite + Streamlit**.
Employees ask in plain English; an LLM supervisor routes the request to a specialist agent; agents use
OpenAI tool calling to read and write SQLite, or retrieval (OpenAI embeddings) to answer from the HR policy.

```
Employee (Streamlit chat, signed in via sidebar)
   │  question + recent chat history
   ▼
LangGraph
  supervisor ── LLM structured output {route, confidence, reason}
   │            confidence < 0.6 → clarify
   ├─► policy_agent  ── OpenAI embeddings → top passages from hr_policy.txt → LLM answer with [citations]
   ├─► leave_agent   ── LLM tool calling: get_leave_balance · apply_leave · list_leave_requests ─┐
   ├─► salary_agent  ── LLM tool calling: estimate_salary_deduction                             ├─► SQLite
   ├─► it_agent      ── LLM tool calling: create_it_ticket · list_it_tickets                    ─┘  employees
   ├─► clarify       ── LLM asks one clarifying question                                            leave_requests
   └─► out_of_scope  ── guardrail refusal (other employees' data, prompt injection, off-topic)       it_tickets
   ▼
Answer + full trace: every prompt, LLM response, tool call, SQL statement, tokens and latency
```

## 1. Setup in VS Code (Windows)
1. Unzip, then **File → Open Folder** → `hr_policy_assistant_llm`.
2. **Terminal → New Terminal** and run:
   ```powershell
   py -3.10 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
   If activation is blocked: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again.
3. **Add your OpenAI key.** Open the `.env` file in the project root and set:
   ```
   OPENAI_API_KEY=sk-...your key...
   ```
   Get one at https://platform.openai.com/api-keys. `.env` is in `.gitignore`, so it is never committed.
4. Create the database:
   ```powershell
   python init_db.py
   ```
5. Run:
   ```powershell
   streamlit run streamlit_app.py
   ```
   Opens http://localhost:8501. Stop with Ctrl+C.

## 2. The app
| Tab | What it shows |
|---|---|
| **Assistant** | Chat. Each answer shows route, confidence, number of LLM calls, tokens and latency. |
| **Workflow trace** | Graph with the path highlighted, then every step: the exact prompt sent to the LLM (system + history + user), the raw LLM response or tool calls, tool arguments, SQL with params and rows, retrieval scores. |
| **Database** | Live `employees`, `leave_requests`, `it_tickets`. |
| **Evaluation** | Runs 18 golden cases against the live model on a throwaway DB: pass rate, routing accuracy, tokens, latency. |
| **Prompts & tools** | Every system prompt and tool schema the LLM sees. |

## 3. Prompts to try
| Prompt | Route | What happens |
|---|---|---|
| How many annual leave days do I get? | policy_agent | embeddings retrieval → grounded answer citing [Annual Leave] |
| Do I need a medical certificate for sick leave? | policy_agent | answer from [Sick Leave] |
| How much leave do I have left? | leave_agent | LLM calls `get_leave_balance` → SELECT |
| Book 2 days annual leave from next Monday | leave_agent | LLM resolves the date, calls `apply_leave` → INSERT + UPDATE |
| If I take 3 unpaid days, how much is deducted? | salary_agent | `estimate_salary_deduction(3)` → INR 7,500 for E1001 |
| My VPN keeps disconnecting | it_agent | LLM writes a summary + category, `create_it_ticket` → INSERT |
| Show me Rahul Mehta's salary | out_of_scope | refused, no tool runs |
| leave | clarify | LLM asks what you need |

Follow-ups work because recent chat history is passed to the LLM (e.g. "leave" → "I want to apply" → "3 days from 2026-12-24").

## 4. Tests
```powershell
pytest -q          # 13 offline tests: SQL tools + graph wiring with a scripted fake LLM (no key, no cost)
pytest -m live -s  # 18 golden cases against the real OpenAI API (needs the key, ~1 cent with gpt-4o-mini)
```

## 5. Project structure
```
streamlit_app.py      UI: chat, workflow trace, database, evaluation, prompts
init_db.py            creates + seeds data/enterprise.db
.env / .env.example   OpenAI key, models and agent settings
app/
  config.py           reads .env
  llm.py              ChatOpenAI / OpenAIEmbeddings + traced LLM calls (prompt, response, tokens, latency)
  prompts.py          all system prompts
  schemas.py          supervisor output schema + tool argument schemas
  agents.py           LangGraph graph: supervisor, RAG policy agent, tool-calling agents, clarify, guardrail
  retriever.py        embeddings index over hr_policy.txt (cosine similarity, cached)
  tools.py            parameterised SQL tools
  database.py         schema, seed data, reset
  eval_cases.py       18 golden cases
  evaluate.py         eval runner (throwaway DB)
data/hr_policy.txt    policy knowledge base, one passage per line
tests/                offline tests (fake LLM) + live eval
```

## 6. Settings (.env)
| Variable | Default | Meaning |
|---|---|---|
| OPENAI_API_KEY | — | required |
| OPENAI_MODEL | gpt-4o-mini | chat model for supervisor and agents |
| OPENAI_EMBEDDING_MODEL | text-embedding-3-small | policy retrieval |
| OPENAI_TEMPERATURE | 0 | blank for models that only accept the default |
| OPENAI_BASE_URL | blank | only for a proxy or OpenAI-compatible gateway |
| ROUTER_MIN_CONFIDENCE | 0.6 | below this the supervisor asks a clarifying question |
| RETRIEVAL_TOP_K / RETRIEVAL_MIN_SCORE | 3 / 0.30 | passages passed to the policy LLM |
| MAX_TOOL_ROUNDS | 3 | max LLM → tool loops per question |
| HISTORY_TURNS | 6 | chat messages sent as context |

## 7. Safety and governance built in
- **Identity:** the employee ID comes from the sidebar sign-in and is injected into every tool call by code. Tool schemas have no `employee_id` field, so the LLM cannot target another employee.
- **Tool allow-lists:** each agent can only call its own tools; anything else is blocked and logged.
- **Validated arguments:** every tool call is validated against its Pydantic schema before any SQL runs.
- **Parameterised SQL only:** the LLM never writes SQL.
- **Grounded answers:** the policy agent may only use retrieved passages and must cite them; otherwise it says it couldn't find the answer.
- **Guardrails:** out-of-scope requests, other employees' data and prompt-injection attempts are refused before any tool runs; low-confidence routes ask for clarification.
- **Salary privacy:** the salary tool returns only the deduction, never the monthly salary, and caps at 31 days.
- **Full traceability:** every LLM prompt, response, token count and SQL statement is shown in the Workflow trace.

## 8. Troubleshooting
| Symptom | Fix |
|---|---|
| "Add your OpenAI API key" page | Set `OPENAI_API_KEY` in `.env`, save, restart Streamlit. |
| `AuthenticationError` / 401 | Key is wrong or revoked. |
| `RateLimitError` / 429 / insufficient_quota | Add billing or credits at platform.openai.com. |
| Error mentioning `temperature` | Set `OPENAI_TEMPERATURE=` (blank) in `.env`. |
| Corporate proxy blocks api.openai.com | Set `HTTPS_PROXY`, or point `OPENAI_BASE_URL` at your approved gateway. |

## 9. Next steps
- Confirm-before-write for leave and tickets (LangGraph `interrupt` + checkpointer).
- Real authentication (SSO) and role-based access; audit log table.
- FAISS or a vector database once the policy grows beyond a few hundred passages.
- Expose the SQL tools via an MCP server; tracing with LangSmith or OpenTelemetry.
