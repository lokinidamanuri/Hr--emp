"""OpenAI clients plus helpers that record every LLM call (prompt, response, tokens, latency)
into the workflow trace shown in the Streamlit UI."""
import time
from functools import lru_cache

from langchain_core.messages import AIMessage, BaseMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from . import config


class MissingAPIKey(RuntimeError):
    pass


DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"


def _check_key():
    if not config.api_key_ok():
        raise MissingAPIKey("OPENAI_API_KEY is not set. Put your key in the .env file in the project root.")


@lru_cache(maxsize=1)
def get_chat_model() -> ChatOpenAI:
    _check_key()
    kwargs = dict(
        model=config.OPENAI_MODEL,
        api_key=config.OPENAI_API_KEY,
        base_url=config.OPENAI_BASE_URL or DEFAULT_OPENAI_BASE_URL,
        timeout=60,
        max_retries=2,
    )
    if config.OPENAI_TEMPERATURE is not None:
        kwargs["temperature"] = config.OPENAI_TEMPERATURE
    return ChatOpenAI(**kwargs)


@lru_cache(maxsize=1)
def get_embeddings() -> OpenAIEmbeddings:
    _check_key()
    # Policy passages are short, so skip client-side token counting (avoids a tiktoken download behind proxies).
    kwargs = dict(
        model=config.OPENAI_EMBEDDING_MODEL,
        api_key=config.OPENAI_API_KEY,
        base_url=config.OPENAI_BASE_URL or DEFAULT_OPENAI_BASE_URL,
        check_embedding_ctx_length=False,
    )
    return OpenAIEmbeddings(**kwargs)


# ---------------------------------------------------------------- trace helpers
def message_to_dict(m: BaseMessage) -> dict:
    d = {"role": {"system": "system", "human": "user", "ai": "assistant", "tool": "tool"}.get(m.type, m.type),
         "content": m.content}
    if isinstance(m, AIMessage) and m.tool_calls:
        d["tool_calls"] = [{"name": t["name"], "args": t["args"]} for t in m.tool_calls]
    if m.type == "tool":
        d["tool_call_id"] = getattr(m, "tool_call_id", None)
    return d


def _usage(msg) -> dict:
    u = getattr(msg, "usage_metadata", None) or {}
    return {k: u.get(k, 0) for k in ("input_tokens", "output_tokens", "total_tokens")}


def call_structured(schema, messages: list, node: str, title: str):
    """LLM call that must return an instance of `schema`. Returns (parsed, trace_entry)."""
    llm = get_chat_model().with_structured_output(schema, include_raw=True)
    t0 = time.perf_counter()
    out = llm.invoke(messages)
    ms = round((time.perf_counter() - t0) * 1000)
    parsed = out["parsed"]
    if parsed is None:
        raise ValueError(f"LLM output could not be parsed as {schema.__name__}: {out.get('parsing_error')}")
    entry = {"node": node, "title": title, "kind": "llm", "model": config.OPENAI_MODEL,
             "prompt": [message_to_dict(m) for m in messages],
             "response": parsed.model_dump(), "usage": _usage(out["raw"]), "latency_ms": ms}
    return parsed, entry


def call_chat(messages: list, node: str, title: str, tools: list | None = None, tool_choice: str | None = None):
    """Plain or tool-calling LLM call. Returns (AIMessage, trace_entry)."""
    llm = get_chat_model()
    if tools:
        llm = llm.bind_tools(tools, tool_choice=tool_choice) if tool_choice else llm.bind_tools(tools)
    t0 = time.perf_counter()
    ai = llm.invoke(messages)
    ms = round((time.perf_counter() - t0) * 1000)
    entry = {"node": node, "title": title, "kind": "llm", "model": config.OPENAI_MODEL,
             "tools_offered": [t.__name__ for t in tools] if tools else [],
             "prompt": [message_to_dict(m) for m in messages],
             "response": message_to_dict(ai), "usage": _usage(ai), "latency_ms": ms}
    return ai, entry
