"""SQuAD-style EM / F1."""
from __future__ import annotations
import re, string
from collections import Counter
from typing import Sequence, Union

_PUNCT = set(string.punctuation)


def normalize(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _golds(g: Union[str, Sequence[str]]):
    return [g] if isinstance(g, str) else list(g)


def exact_match(pred: str, gold) -> float:
    return float(any(normalize(pred) == normalize(g) for g in _golds(gold)))


def _f1(pred: str, gold: str) -> float:
    p, g = normalize(pred).split(), normalize(gold).split()
    common = Counter(p) & Counter(g)
    n = sum(common.values())
    if n == 0:
        return 0.0
    prec, rec = n / len(p), n / len(g)
    return 2 * prec * rec / (prec + rec)


def f1_score(pred: str, gold) -> float:
    return max(_f1(pred, g) for g in _golds(gold))


def quality(pred: str, gold, metric: str = "f1") -> float:
    return exact_match(pred, gold) if metric == "em" else f1_score(pred, gold)
