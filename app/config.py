"""Settings loaded from the .env file in the project root."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env", override=False)

PLACEHOLDERS = {"", "paste-your-openai-api-key-here", "sk-...", "your_key_here"}


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small").strip()
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "").strip() or None   # leave blank for api.openai.com
# Some reasoning models only accept the default temperature: set OPENAI_TEMPERATURE= (blank) for those.
_temp = os.getenv("OPENAI_TEMPERATURE", "0").strip()
OPENAI_TEMPERATURE = float(_temp) if _temp else None

ROUTER_MIN_CONFIDENCE = _float("ROUTER_MIN_CONFIDENCE", 0.6)   # below this -> ask a clarifying question
RETRIEVAL_TOP_K = int(_float("RETRIEVAL_TOP_K", 3))
RETRIEVAL_MIN_SCORE = _float("RETRIEVAL_MIN_SCORE", 0.30)      # cosine similarity floor
MAX_TOOL_ROUNDS = int(_float("MAX_TOOL_ROUNDS", 3))
HISTORY_TURNS = int(_float("HISTORY_TURNS", 6))                # chat messages passed to the LLM


def api_key_ok() -> bool:
    return OPENAI_API_KEY not in PLACEHOLDERS


def masked_key() -> str:
    k = OPENAI_API_KEY
    return f"{k[:7]}…{k[-4:]}" if len(k) > 12 else "(not set)"
