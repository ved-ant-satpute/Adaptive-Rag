"""Execution tiers (Table 4.1) and the shared Evidence/Information Filter."""
from __future__ import annotations
from dataclasses import dataclass
from .types import Tier, Passage
from . import prompts as P


@dataclass
class TierConfig:
    basic_k: int = 3
    moderate_k: int = 8
    multi_k: int = 4
    multi_max_steps: int = 4
    multi_min_steps: int = 1        # planner-written searches required before DONE is allowed (real runs: 2)
    use_llm_filter: bool = True     # ablation switch: "remove the evidence filter"
    max_evidence: int = 10


class EvidenceFilter:
    """Consolidation: de-duplicate, rank by retrieval score, cap size."""

    def __init__(self, max_evidence: int = 10, cap: bool = True):
        self.max_evidence, self.cap = max_evidence, cap

    def consolidate(self, evidence, new):
        best = {}
        for p in list(evidence) + list(new):
            if p.pid not in best or p.score > best[p.pid].score:
                best[p.pid] = p
        merged = sorted(best.values(), key=lambda p: (-p.score, p.pid))
        return merged[: self.max_evidence] if self.cap else merged


class TierExecutor:
    def __init__(self, retriever, llm, cfg: TierConfig):
        self.retriever, self.llm, self.cfg = retriever, llm, cfg
        self.log = None                  # set to a list to record every planner step (used by --stage trace)
        self.last_planner_done = False   # True iff the last MULTI run ended because the planner said DONE

    def run(self, tier: Tier, query: str, evidence: list) -> list:
        if tier == Tier.DIRECT:
            return []                    # no retrieval: the final answer is generated from the LLM's own knowledge
        if tier == Tier.BASIC:
            return self.retriever.search(query, self.cfg.basic_k)
        if tier == Tier.MODERATE:
            hits = self.retriever.search(query, self.cfg.moderate_k)
            if not self.cfg.use_llm_filter or not hits:
                return hits
            text = self.llm.generate(P.filter_prompt(query, hits), 32).text
            keep = set(P.parse_indices(text, len(hits))) | {0, 1}
            # Safeguard (found on a real 3B model, whose filter often drops gold passages): the two
            # top-ranked passages are always kept, so the filter can prune noise but never empty the evidence.
            return [hits[i] for i in sorted(keep) if i < len(hits)]
        if tier == Tier.MULTI:
            known = {p.pid: p for p in evidence}
            new = []
            self.last_planner_done = False
            for step in range(self.cfg.multi_max_steps):
                allow_done = bool(known) and step >= self.cfg.multi_min_steps
                raw = self.llm.generate(P.plan_prompt(query, list(known.values()), allow_done), 48).text
                sub = P.parse_plan(raw)
                if self.log is not None:
                    self.log.append({"raw": raw, "parsed": sub, "n_known": len(known), "allow_done": allow_done})
                if sub is None:
                    if allow_done:
                        self.last_planner_done = True    # a DONE that came after real planner-driven searches
                        break
                    if known:
                        break                            # planner refused to write a query: stop, judge decides
                    sub = query          # nothing retrieved yet: a planner may not stop here, search the question itself
                hits = self.retriever.search(sub, self.cfg.multi_k)
                fresh = [h for h in hits if h.pid not in known]
                if self.log is not None:
                    self.log[-1].update({"query": sub, "hits": [h.text[:80] for h in hits], "n_fresh": len(fresh)})
                if not fresh:          # no progress -> stop iterating
                    break
                for h in fresh:
                    known[h.pid] = h
                new.extend(fresh)
            return new
        raise ValueError(tier)
