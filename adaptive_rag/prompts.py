"""Prompt templates and output parsers shared by the tiers, decision maker and any LLM backend."""
from __future__ import annotations
import os, re

_SHORT = "Reply with ONLY the short final answer (a few words, no explanation)."
# Wording used when there is NO evidence (the Direct tier and the probes). "evidence_only" is the original prompt.
CLOSED_PROMPTS = {
    "evidence_only": None,
    "own_knowledge": "Answer from your own knowledge. " + _SHORT,
    "plain": _SHORT,
    "best_guess": "If you are not sure, give your best guess. " + _SHORT,
}


def closed_prompt_name() -> str:
    name = os.environ.get("RAG_CLOSED_PROMPT", "evidence_only")
    if name not in CLOSED_PROMPTS:
        raise ValueError(f"RAG_CLOSED_PROMPT={name!r}; choose one of {list(CLOSED_PROMPTS)}")
    return name


def fmt_evidence(ev) -> str:
    return "\n".join(f"- {p.text}" for p in ev) if ev else "- (none)"


_PLAN_EXAMPLE = (
    "Example\n"
    "Question: Which is older, the Eiffel Tower or the Statue of Liberty?\n"
    "Evidence:\n- The Eiffel Tower was completed in 1889.\n"
    "Missing fact: when the Statue of Liberty was completed.\n"
    "Search query: Statue of Liberty completion date\n\n"
)


def plan_prompt(q, ev, allow_done: bool = True) -> str:
    """Planner prompt. `allow_done=False` removes the DONE option: a small model otherwise answers DONE
    immediately (seen on the first real run), which turned the Multi-Agent tier into Basic + wasted calls."""
    head = (f"[PLAN]\n{_PLAN_EXAMPLE}Now your turn.\nQuestion: {q}\nEvidence:\n{fmt_evidence(ev)}\n"
            "First decide which fact the question still needs that the evidence does not state "
            "(for example the second entity, or a property of an entity found in the evidence). ")
    if allow_done:
        return head + ("Then reply with ONLY a short search query for that fact (one line). "
                       "Reply DONE only if the evidence already states the final answer itself.")
    return head + "Reply with ONLY a short search query for that fact (one line). Do not reply DONE."


def filter_prompt(q, passages) -> str:
    lines = "\n".join(f"[{i}] {p.text}" for i, p in enumerate(passages, 1))   # 1-based: more natural for LLMs
    return (f"[FILTER]\nQuestion: {q}\nPassages:\n{lines}\n"
            "Reply with ONLY the numbers of the useful passages, comma separated, or NONE.")


def sufficient_prompt(q, ev) -> str:
    return (f"[SUFFICIENT]\nQuestion: {q}\nEvidence:\n{fmt_evidence(ev)}\n"
            "Reply with exactly one word, YES or NO: can the question be fully answered from this evidence?")


def answer_prompt(q, ev) -> str:
    closed = CLOSED_PROMPTS[closed_prompt_name()]
    if not ev and closed:
        return f"[ANSWER]\nQuestion: {q}\n{closed}"
    return f"[ANSWER]\nQuestion: {q}\nEvidence:\n{fmt_evidence(ev)}\nUsing only the evidence, reply with ONLY the short final answer (a few words, no explanation)."


def parse_indices(text: str, n: int) -> list:
    """Passage numbers in the prompt are 1-based; returns sorted 0-based indices."""
    return sorted({int(i) - 1 for i in re.findall(r"\d+", text) if 1 <= int(i) <= n})


def parse_yes(text: str) -> bool:
    return text.strip().upper().startswith("YES")


def parse_plan(text: str):
    t = text.strip().splitlines()[0].strip() if text.strip() else ""
    t = re.sub(r"^(next\s+)?(search\s+)?query\s*[:\-]\s*", "", t, flags=re.I).strip().strip('"\'`')
    return None if (not t or t.upper().startswith("DONE")) else t
