"""Learned value-of-computation (VoC) model for the Stop/Continue decision (Eq. 3.1).

Predicts, from the current state, the quality gain dQ and the cost dC of ONE MORE
deepest-tier round, so that CONTINUE iff  dQ_hat > lambda * dC_hat  with no hand-set
constants. Two ridge regressions on logged data; calibration is reported by
`calibration_table` (predicted vs realised gain), which a reviewer will ask for.
"""
from __future__ import annotations
import numpy as np
from .types import State, Tier
from .controllers import state_features, PHI_DIM
from .complexity import QueryComplexityAnalyzer
from .tiers import TierExecutor, EvidenceFilter
from .cost import CostMeter
from .components import MeteredLLM, MeteredRetriever
from .metrics import quality as quality_fn
from . import prompts as P


class VoCModel:
    def __init__(self, max_rounds: int, budget: float, ridge: float = 1.0):
        self.max_rounds, self.budget, self.ridge = max_rounds, budget, ridge
        self.wq = np.zeros(PHI_DIM + 1)
        self.wc = np.zeros(PHI_DIM + 1)

    def features(self, state: State, judge_yes: bool) -> np.ndarray:
        return np.concatenate([state_features(state, self.max_rounds, self.budget), [float(judge_yes)]])

    def fit(self, X, dq, dc):
        X, A = np.asarray(X), X.T @ X + self.ridge * np.eye(X.shape[1])
        self.wq = np.linalg.solve(A, X.T @ np.asarray(dq))
        self.wc = np.linalg.solve(A, X.T @ np.asarray(dc))
        return self

    def predict(self, x):
        return float(x @ self.wq), max(float(x @ self.wc), 1e-6)


def collect_voc_data(retriever, llm, items, cfg, seed=0):
    """Offline logging. For each query, roll out random tiers; at every round record the
    state and the REALISED gain/cost of one extra MULTI round (probe) from that state.
    Answers used to measure quality here are not charged to the cost meter (training-only)."""
    rng = np.random.default_rng(seed)
    analyzer = QueryComplexityAnalyzer()
    X, DQ, DC = [], [], []
    model = VoCModel(cfg.max_rounds, cfg.budget)
    for it in items:
        meter = CostMeter()
        mllm, mret = MeteredLLM(llm, meter), MeteredRetriever(retriever, meter)
        ex = TierExecutor(mret, mllm, cfg.tiers)
        filt = EvidenceFilter(cfg.tiers.max_evidence, cap=cfg.tiers.use_llm_filter)
        c, ev, prev, new_last = analyzer(it.question), [], None, 0

        def q_of(e):
            return quality_fn(llm.generate(P.answer_prompt(it.question, e), 32).text.strip(), it.gold, cfg.metric)

        for t in range(cfg.max_rounds):
            tier = Tier(int(rng.integers(1, len(Tier))))      # retrieving tiers only
            known = {p.pid for p in ev}
            ev = filt.consolidate(ev, ex.run(tier, it.question, ev))
            new_last, prev = len({p.pid for p in ev} - known), tier
            judge_yes = P.parse_yes(llm.generate(P.sufficient_prompt(it.question, ev), 4).text)
            st = State(it.question, c, ev, meter.normalized(cfg.cost), t + 1, prev, new_last)
            # probe: one more MULTI round (+ the judge call that would follow it)
            pm = CostMeter()
            pll, pre = MeteredLLM(llm, pm), MeteredRetriever(retriever, pm)
            ev2 = filt.consolidate(ev, TierExecutor(pre, pll, cfg.tiers).run(Tier.MULTI, it.question, ev))
            pll.generate(P.sufficient_prompt(it.question, ev2), 4)
            X.append(model.features(st, judge_yes))
            DQ.append(q_of(ev2) - q_of(ev))
            DC.append(pm.normalized(cfg.cost))
    return np.array(X), np.array(DQ), np.array(DC)


def calibration_table(model: VoCModel, X, dq, bins=5):
    pred = np.array([model.predict(x)[0] for x in X])
    edges = np.quantile(pred, np.linspace(0, 1, bins + 1))
    rows = []
    for i in range(bins):
        m = (pred >= edges[i]) & (pred <= edges[i + 1])
        if m.any():
            rows.append((float(pred[m].mean()), float(np.asarray(dq)[m].mean()), int(m.sum())))
    return rows        # (mean predicted dQ, mean realised dQ, n) - should lie near the diagonal
