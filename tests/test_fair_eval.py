import numpy as np
import pytest
from adaptive_rag import prompts as P
from adaptive_rag.evaluate import average_by_question
from adaptive_rag.types import Passage


def test_default_prompt_is_the_original(monkeypatch):
    monkeypatch.delenv("RAG_CLOSED_PROMPT", raising=False)
    assert "Using only the evidence" in P.answer_prompt("Q?", [])


@pytest.mark.parametrize("name", ["own_knowledge", "plain", "best_guess"])
def test_closed_prompt_only_changes_the_no_evidence_case(monkeypatch, name):
    ev = [Passage("a", "fact")]
    monkeypatch.delenv("RAG_CLOSED_PROMPT", raising=False)
    with_evidence = P.answer_prompt("Q?", ev)
    monkeypatch.setenv("RAG_CLOSED_PROMPT", name)
    assert "evidence" not in P.answer_prompt("Q?", []).lower()
    assert P.answer_prompt("Q?", ev) == with_evidence


def test_unknown_prompt_name_fails(monkeypatch):
    monkeypatch.setenv("RAG_CLOSED_PROMPT", "typo")
    with pytest.raises(ValueError):
        P.answer_prompt("Q?", [])


def test_repeated_questions_count_once():
    out = average_by_question(["b", "a", "b"], [1.0, 5.0, 3.0])
    np.testing.assert_allclose(out, [5.0, 2.0])
