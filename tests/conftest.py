import pytest

from app import database


@pytest.fixture(autouse=True)
def temp_db(tmp_path):
    """Every test gets a fresh SQLite file; your demo database is never touched."""
    with database.use_db(tmp_path / "test.db"):
        yield


@pytest.fixture
def fake_llm(monkeypatch):
    """Swap OpenAI for scripted fakes (offline, no key needed)."""
    from app import agents, llm, retriever
    from tests.fakes import FakeChat, FakeEmbeddings
    monkeypatch.setattr(llm, "get_chat_model", lambda: FakeChat())
    monkeypatch.setattr(retriever, "get_embeddings", lambda: FakeEmbeddings())
    retriever._cache["key"] = None
    yield


def pytest_configure(config):
    config.addinivalue_line("markers", "live: calls the real OpenAI API (needs OPENAI_API_KEY in .env)")
