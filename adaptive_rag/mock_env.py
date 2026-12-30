"""Synthetic multi-hop world + deterministic mock retriever/LLM.

PURPOSE: unit-test the logic (tiers, loop, cost accounting, training). Results on
this environment say nothing about real RAG performance and must NOT be reported
as research results. The mock LLM resolves the entity chain with regexes (an
oracle for planning/sufficiency), so it only validates plumbing.
"""
from __future__ import annotations
import math, random, re, zlib
import numpy as np
from collections import defaultdict
from dataclasses import dataclass
from .types import Passage
from .components import LLMResult

RELS = ["founder", "successor", "mentor", "sponsor", "capital", "rival"]
_SYL = ["zor", "vik", "bel", "tan", "mor", "lex", "dun", "qui", "fal", "nar"]
_STOP = {"the", "of", "is", "what"}
_FACT = re.compile(r"the (\w+) of (\w+) is (\w+)")


def _tok(s):
    return [t for t in re.findall(r"\w+", s.lower()) if t not in _STOP]


@dataclass
class QA:
    question: str
    gold: str
    hops: int


def build_world(n_questions=400, n_filler=600, seed=0, hop_weights=(0.35, 0.30, 0.25, 0.10)):
    rng = random.Random(seed)
    counter = [0]

    def ent():
        counter[0] += 1
        return f"{rng.choice(_SYL)}{rng.choice(_SYL)}{counter[0]}"

    texts, qas = [], []
    for _ in range(n_questions):
        h = rng.choices([1, 2, 3, 4], weights=hop_weights)[0]
        es = [ent() for _ in range(h + 1)]
        rs = [rng.choice(RELS) for _ in range(h)]
        for i in range(h):
            texts.append(f"The {rs[i]} of {es[i]} is {es[i+1]}.")
            for _ in range(rng.choice([0, 1, 2])):                      # same-subject distractors
                r2 = rng.choice([r for r in RELS if r != rs[i]])
                texts.append(f"The {r2} of {es[i]} is {ent()}.")
        q = "What is the " + " of the ".join(reversed(rs)) + f" of {es[0].capitalize()}?"
        qas.append(QA(q, es[h], h))
    for _ in range(n_filler):
        texts.append(f"The {rng.choice(RELS)} of {ent()} is {ent()}.")
    rng.shuffle(texts)
    return [Passage(f"p{i}", t) for i, t in enumerate(texts)], qas


class MockRetriever:
    """IDF-weighted token-overlap retriever."""
    sim_latency = 0.05

    def embed_queries(self, texts, dim=64):
        """Deterministic hashed bag-of-words embedding (stand-in for a dense query encoder in tests)."""
        import hashlib
        out = np.zeros((len(texts), dim))
        for i, t in enumerate(texts):
            for w in _tok(t):
                h = int(hashlib.md5(w.encode()).hexdigest(), 16)
                out[i, h % dim] += 1.0 if (h >> 8) & 1 else -1.0
            n = np.linalg.norm(out[i])
            out[i] /= n if n else 1.0
        return out

    def __init__(self, passages):
        self.passages = passages
        self.tokens = [set(_tok(p.text)) for p in passages]
        df = defaultdict(int)
        for ts in self.tokens:
            for t in ts:
                df[t] += 1
        n = len(passages)
        self.idf = {t: math.log(1 + n / d) for t, d in df.items()}
        self.inv = defaultdict(list)
        for i, ts in enumerate(self.tokens):
            for t in ts:
                self.inv[t].append(i)

    def search(self, query, k):
        scores = defaultdict(float)
        for t in set(_tok(query)):
            for i in self.inv.get(t, ()):
                scores[i] += self.idf[t]
        top = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return [Passage(self.passages[i].pid, self.passages[i].text, s) for i, s in top]


class MockLLM:
    sim_latency = 0.4

    def __init__(self, judge_noise: float = 0.0):
        # probability that the sufficiency judge's YES/NO is flipped (deterministic per prompt)
        self.judge_noise = judge_noise

    def generate(self, prompt: str, max_tokens: int = 128) -> LLMResult:
        text = self._respond(prompt)
        return LLMResult(text, len(prompt.split()), len(text.split()), logprob=self._conf(prompt))

    def hidden(self, prompt, dim=64):
        """Mock prompt-only hidden state: hashed bag of words of the question (stands in for an LLM hidden state in tests)."""
        import hashlib
        from .components import HiddenResult
        q = re.findall(r"Question: (.*)", prompt)
        v = np.zeros(dim)
        for w in _tok(q[-1] if q else prompt):
            h = int(hashlib.md5(w.encode()).hexdigest(), 16)
            v[h % dim] += 1.0 if (h >> 8) & 1 else -1.0
        n = np.linalg.norm(v)
        return HiddenResult(v / (n if n else 1.0), len(prompt.split()))

    def _conf(self, prompt):
        """Mock confidence: high when the evidence resolves every hop (or the question is trivially answerable), low otherwise."""
        try:
            tag = prompt.split("]", 1)[0][1:]
            if tag != "ANSWER" and "Evidence:" not in prompt:
                return None
            q, rels, e0 = self._question(prompt)
            _, solved = self._resolve(rels, e0, self._evidence(prompt))
            return -0.15 if solved == len(rels) else -1.8
        except Exception:
            return None

    # ---- helpers -------------------------------------------------------------
    @staticmethod
    def _question(prompt):
        q = re.findall(r"Question: (.*)", prompt)[-1].lower()   # last one: PLAN prompts contain a few-shot example
        rels = list(reversed(re.findall(r"the (\w+) of", q)))      # r1..rh
        e0 = re.search(r"of (\w+)\?$", q).group(1)
        return q, rels, e0

    @staticmethod
    def _evidence(prompt):
        part = prompt.split("Evidence:\n")[-1]
        return [l[2:].lower() for l in part.split("\n") if l.startswith("- ")]

    def _resolve(self, rels, e0, ev):
        facts = {}
        for line in ev:
            m = _FACT.search(line)
            if m:
                facts[(m.group(1), m.group(2))] = m.group(3)
        cur = e0
        for i, r in enumerate(rels):
            if (r, cur) not in facts:
                return cur, i
            cur = facts[(r, cur)]
        return cur, len(rels)

    def _respond(self, prompt):
        tag = prompt.split("]", 1)[0][1:]
        q, rels, e0 = self._question(prompt)
        if tag == "FILTER":
            lines = re.findall(r"\[(\d+)\] (.*)", prompt.split("Passages:\n", 1)[1])
            keep = [i for i, t in lines if (m := _FACT.search(t.lower())) and m.group(1) in rels]
            return ",".join(keep) if keep else "NONE"
        ev = self._evidence(prompt)
        cur, solved = self._resolve(rels, e0, ev)
        if tag == "PLAN":
            return "DONE" if solved == len(rels) else f"What is the {rels[solved]} of {cur}?"
        if tag == "SUFFICIENT":
            ans = solved == len(rels)
            if self.judge_noise and (zlib.crc32(prompt.encode()) % 1000) / 1000 < self.judge_noise:
                ans = not ans
            return "YES" if ans else "NO"
        if tag == "ANSWER":
            return cur if solved == len(rels) else "unknown"
        raise ValueError(tag)
