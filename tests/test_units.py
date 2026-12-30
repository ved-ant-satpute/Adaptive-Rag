import numpy as np, pytest
from adaptive_rag.metrics import exact_match, f1_score, normalize
from adaptive_rag.cost import CostConfig, CostMeter
from adaptive_rag.complexity import QueryComplexityAnalyzer
from adaptive_rag.tiers import EvidenceFilter
from adaptive_rag.types import Passage
from adaptive_rag import prompts as P
from adaptive_rag.evaluate import pareto_front, paired_bootstrap


def test_normalize_and_em_f1():
    assert normalize("The  Eiffel, Tower!") == "eiffel tower"
    assert exact_match("the Eiffel Tower", "Eiffel tower") == 1.0
    assert exact_match("a", ["b", "a"]) == 1.0
    assert f1_score("big red dog", "red dog") == pytest.approx(0.8)
    assert f1_score("x", "y") == 0.0


def test_cost_normalisation_prevents_token_domination():
    cfg = CostConfig()
    m1 = CostMeter(agent_calls=3)
    m2 = CostMeter(prompt_tokens=300)
    assert m1.normalized(cfg) > m2.normalized(cfg)           # 3 agent calls cost more than 300 tokens
    assert CostMeter().normalized(cfg) == 0
    with pytest.raises(AssertionError):
        CostConfig(weights={"agent": 1})


def test_complexity_monotone_in_hops():
    a = QueryComplexityAnalyzer()
    s1 = a("What is the founder of Zor1?").score
    s2 = a("What is the successor of the founder of Zor1?").score
    s3 = a("What is the rival of the successor of the founder of Zor1?").score
    assert s1 < s2 < s3


def test_filter_dedup_cap_and_order():
    f = EvidenceFilter(max_evidence=2)
    out = f.consolidate([Passage("a", "x", 1.0)], [Passage("a", "x", 3.0), Passage("b", "y", 2.0), Passage("c", "z", 0.5)])
    assert [p.pid for p in out] == ["a", "b"] and out[0].score == 3.0


def test_parsers():
    assert P.parse_indices("1, 3, 9, 0", 3) == [0, 2]
    assert P.parse_plan("Query: \"who founded X\"") == "who founded X"
    assert P.parse_yes(" yes.") and not P.parse_yes("No")
    assert P.parse_plan("DONE") is None and P.parse_plan("find x") == "find x"


def test_pareto_and_bootstrap():
    pts = [("a", 0.1, 0.5), ("b", 0.2, 0.9), ("c", 0.3, 0.8), ("d", 0.1, 0.4)]
    assert set(pareto_front(pts)) == {"a", "b"}
    d, lo, hi, p = paired_bootstrap(np.ones(50), np.zeros(50))
    assert d == 1.0 and lo == 1.0 and p == 0.0
