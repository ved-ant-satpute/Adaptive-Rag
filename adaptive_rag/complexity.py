"""Query Complexity Analyzer: cheap, rule-based complexity signal (no LLM call).

Not claimed as novel; replace with a learned classifier if desired.
"""
from __future__ import annotations
import re
import numpy as np
from .types import ComplexitySignal

FEATURE_DIM = 6
_CONJ = re.compile(r"\b(and|or|both|than|between|versus|vs|compare|while)\b")
_WH = re.compile(r"\b(who|what|when|where|which|how|why)\b")


class QueryComplexityAnalyzer:
    def __call__(self, query: str) -> ComplexitySignal:
        low = query.lower()
        toks = query.split()
        n_of = len(re.findall(r"\bof\b", low))
        n_conj = len(_CONJ.findall(low))
        n_cap = sum(1 for t in toks[1:] if t[:1].isupper())
        n_wh = len(_WH.findall(low))
        feats = np.array([
            min(len(toks) / 40, 1.0),
            min(n_of / 4, 1.0),
            min(n_conj / 3, 1.0),
            min(n_cap / 4, 1.0),
            float(any(ch.isdigit() for ch in query)),
            min(n_wh / 3, 1.0),
        ])
        score = min(1.0, 0.25 * n_of + 0.15 * n_conj + 0.1 * (len(toks) > 15) + 0.1 * (n_cap >= 2))
        return ComplexitySignal(score=score, features=feats, est_hops=max(1, min(4, n_of + n_conj)))
