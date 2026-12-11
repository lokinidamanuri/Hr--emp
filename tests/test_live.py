"""Live evaluation against the real OpenAI API. Costs a few cents.
Run:  pytest -m live -s"""
import pytest

from app import config

pytestmark = [pytest.mark.live,
              pytest.mark.skipif(not config.api_key_ok(), reason="OPENAI_API_KEY not set in .env")]


def test_golden_cases():
    from app.evaluate import run_eval
    rows = run_eval()
    for r in rows:
        print(("PASS " if r["pass"] else "FAIL ") + f"{r['actual_route']:<13} {r['question']}\n      {r['answer'][:150]}")
    passed = sum(r["pass"] for r in rows)
    print(f"\n{passed}/{len(rows)} passed")
    assert passed / len(rows) >= 0.85
