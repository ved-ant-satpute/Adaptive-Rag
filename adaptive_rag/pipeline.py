"""Algorithm 4.1: adaptive computation allocation at inference."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import numpy as np
from .types import State, Episode, Tier
from .cost import CostConfig, CostMeter
from .components import MeteredLLM, MeteredRetriever
from .complexity import QueryComplexityAnalyzer
from .tiers import TierConfig, TierExecutor, EvidenceFilter
from .decision import DecisionConfig, DecisionMaker, LearnedDecisionMaker, CapGateDecisionMaker, StabilityDecisionMaker
from .metrics import quality as quality_fn
from . import prompts as P


@dataclass
class PipelineConfig:
    lam: float = 0.5
    budget: float = 1.0
    max_rounds: int = 3
    metric: str = "f1"
    use_stop_loop: bool = True      # False -> single round, no decision maker (fixed/one-shot baselines)
    reuse_planner_signal: bool = True   # Multi-tier 'DONE' doubles as a free sufficiency signal (skips the judge call)
    probe_hidden: bool = False       # prompt-only hidden-state probe (one forward pass of the question, charged as prefill tokens) -> State.emb
    probe_first: bool = False        # X-Router-style probe BEFORE routing: 1 retrieval + 1 short no-retrieval draft (both charged and reused)
    stop_on_repeat: bool = True      # choosing a non-Multi tier no deeper than the previous one cannot add evidence -> treat as STOP
    stop_rule: str = "heuristic"    # 'heuristic' | 'learned' (needs voc) | 'cap_gate' (RAG-on-a-Diet-style baseline) | 'stability' (judge-free)
    cost: CostConfig = field(default_factory=CostConfig)
    tiers: TierConfig = field(default_factory=TierConfig)
    decision: DecisionConfig = field(default_factory=DecisionConfig)


def nqc_of(evidence) -> float:
    """Normalised query commitment of the retrieved set: std/|mean| of retrieval scores (a query-performance-prediction
    signal: peaked score distributions = the retriever is committed to a few passages). 0 if fewer than 2 passages."""
    sc = [p.score for p in evidence][:8]
    if len(sc) < 2:
        return 0.0
    m = float(np.mean(sc))
    return float(np.std(sc) / abs(m)) if abs(m) > 1e-9 else 0.0


class AdaptivePipeline:
    def __init__(self, retriever, llm, controller, cfg: PipelineConfig = None, analyzer=None, voc=None):
        self.retriever, self.llm, self.controller, self.voc = retriever, llm, controller, voc
        self.cfg = cfg or PipelineConfig()
        self.analyzer = analyzer or QueryComplexityAnalyzer()

    def probe_features(self, query: str):
        """(nqc, conf) the probe would produce for `query`; unmetered, used to build supervised training features."""
        hits = self.retriever.search(query, self.cfg.tiers.basic_k)
        d = self.llm.generate(P.answer_prompt(query, []), 32)
        return nqc_of(hits), (d.logprob or 0.0)

    def run(self, query: str, gold=None, explore: bool = False, rng=None, lam=None) -> Episode:
        cfg = self.cfg
        lam = cfg.lam if lam is None else lam
        meter = CostMeter()
        llm, ret = MeteredLLM(self.llm, meter), MeteredRetriever(self.retriever, meter)
        executor = TierExecutor(ret, llm, cfg.tiers)
        filt = EvidenceFilter(cfg.tiers.max_evidence, cap=cfg.tiers.use_llm_filter)
        if not cfg.use_stop_loop:
            dm = None
        elif cfg.stop_rule == "learned":
            assert self.voc is not None, "stop_rule='learned' needs a fitted VoCModel"
            dm = LearnedDecisionMaker(self.voc, lam, cfg.budget, cfg.max_rounds)
        elif cfg.stop_rule == "cap_gate":
            dm = CapGateDecisionMaker(lam, cfg.budget, cfg.max_rounds)
        elif cfg.stop_rule == "stability":
            dm = StabilityDecisionMaker(cfg.decision, lam, cfg.budget, cfg.max_rounds)
        else:
            dm = DecisionMaker(cfg.decision, lam, cfg.budget, cfg.max_rounds)
        norm = lambda: meter.normalized(cfg.cost)

        c = self.analyzer(query)
        evidence, prev, new_last, steps, trace, rounds = [], None, 0, [], [], 0
        nqc, conf, probe_hits, probe_draft = 0.0, 0.0, None, None
        emb = self.embedder.transform(query) if (getattr(self, "embedder", None) is not None and not cfg.probe_hidden) else None
        if cfg.probe_hidden and getattr(self, "embedder", None) is not None:
            emb = self.embedder.project(llm.hidden(P.answer_prompt(query, [])).vec)
        if cfg.probe_first:                       # paid probes: one top-k retrieval and one short no-retrieval draft
            probe_hits = ret.search(query, cfg.tiers.basic_k)
            probe_draft = llm.generate(P.answer_prompt(query, []), 32, role="answer")
            nqc, conf = nqc_of(probe_hits), (probe_draft.logprob or 0.0)
        while True:
            state = State(query, c, evidence, norm(), rounds, prev, new_last, lam, nqc, conf, emb)
            tier, step = self.controller.select(state, rng=rng, explore=explore)
            steps.append(step)
            if cfg.stop_on_repeat and rounds >= 1 and tier != Tier.MULTI and prev is not None and tier <= prev:
                # Basic/Moderate retrieve from the query alone, so re-running them returns the same passages:
                # the controller picking a no-deeper tier at a continue point is an implicit STOP (no wasted round).
                trace.append({"round": rounds + 1, "tier": tier.name, "n_evidence": len(evidence), "new": 0, "why": "repeat_tier"})
                break
            known = {p.pid for p in evidence}
            if probe_hits is not None and rounds == 0 and tier == Tier.DIRECT:
                new_hits = []                     # the paid draft is the answer
            elif probe_hits is not None and rounds == 0 and tier == Tier.BASIC:
                new_hits = probe_hits             # reuse the paid probe retrieval
            else:
                new_hits = executor.run(tier, query, evidence)
            evidence = filt.consolidate(evidence, new_hits)
            nqc = nqc_of(evidence)
            new_last = len({p.pid for p in evidence} - known)
            rounds, prev = rounds + 1, tier
            rec = {"round": rounds, "tier": tier.name, "n_evidence": len(evidence), "new": new_last}
            if dm is None:
                trace.append(rec)
                break
            free = True if (cfg.reuse_planner_signal and tier == Tier.MULTI and executor.last_planner_done) else None
            stop, info = dm.decide(State(query, c, evidence, norm(), rounds, prev, new_last, lam, nqc, conf, emb), llm, norm, free_yes=free)
            if getattr(dm, "last_logprob", None) is not None:
                conf = dm.last_logprob            # confidence of the latest answer feeds the next routing decision
            rec.update(info)
            trace.append(rec)
            if stop:
                break

        if dm is not None and getattr(dm, "last_key", None) == tuple(p.pid for p in evidence):
            answer = dm.last_answer          # stability rule already answered from exactly this evidence (and paid for it)
        elif probe_draft is not None and not evidence:
            answer = probe_draft.text.strip()    # DIRECT chosen after the probe: reuse the draft (already paid)
        else:
            answer = llm.generate(P.answer_prompt(query, evidence), 32, role="answer").text.strip()
        cost = norm()
        q = quality_fn(answer, gold, cfg.metric) if gold is not None else None
        reward = None if q is None else q - lam * cost
        return Episode(query, answer, gold, q, cost, meter.as_dict(), reward, steps, trace, rounds, lam,
                       evidence_pids=[x.pid for x in evidence])
