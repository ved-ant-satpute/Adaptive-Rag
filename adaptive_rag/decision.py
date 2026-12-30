"""Cost-Aware Decision Maker (Eq. 3.1).

STOP if budget/round limit reached, or the sufficiency judge says the evidence
suffices, or the estimated quality gain of another round does not exceed
lambda * (estimated cost of that round).

E[dQ] = (1 - p_sufficient) * q_gain * p_progress, where p_progress depends on whether
the last round added new evidence. The constants are heuristics that should be
calibrated on validation data (see README, 'Known limitations').
"""
from __future__ import annotations
from dataclasses import dataclass
from . import prompts as P
from .metrics import normalize
from .types import Tier


@dataclass
class DecisionConfig:
    q_gain: float = 1.0            # max quality recoverable by further computation
    p_yes: float = 0.9             # P(sufficient | judge says YES)
    p_no: float = 0.1              # P(sufficient | judge says NO)
    p_progress: float = 0.8        # chance another round helps if last round added evidence
    p_stall: float = 0.3           # ... if last round added nothing
    next_step_cost: float = 0.15   # estimated normalised cost of one more round (+judge)
    defer_to_controller: bool = False   # stability maker: skip the gain-vs-cost stop and let the controller decide (repeat tier = STOP)


class DecisionMaker:
    def __init__(self, cfg: DecisionConfig, lam: float, budget: float, max_rounds: int):
        self.cfg, self.lam, self.budget, self.max_rounds = cfg, lam, budget, max_rounds

    def expected_gain(self, p_sufficient: float, new_last: int) -> float:
        prog = self.cfg.p_progress if new_last > 0 else self.cfg.p_stall
        return (1.0 - p_sufficient) * self.cfg.q_gain * prog

    def decide(self, state, llm, meter_norm_fn, free_yes=None):
        """Returns (stop: bool, info: dict). `llm` is the metered LLM (judge call is charged)."""
        if state.round_idx >= self.max_rounds:
            return True, {"why": "max_rounds"}
        if meter_norm_fn() >= self.budget:
            return True, {"why": "budget"}
        yes = free_yes if free_yes is not None else P.parse_yes(llm.generate(P.sufficient_prompt(state.query, state.evidence), 4).text)
        p = self.cfg.p_yes if yes else self.cfg.p_no
        if yes:
            return True, {"why": "sufficient", "p": p}
        gain = self.expected_gain(p, state.new_last)
        stop = gain <= self.lam * self.cfg.next_step_cost
        return stop, {"why": "gain<=cost" if stop else "continue", "p": p, "gain": gain}


class LearnedDecisionMaker(DecisionMaker):
    """CONTINUE iff VoC-predicted gain > lambda * VoC-predicted cost (no hand-set constants)."""

    def __init__(self, voc, lam, budget, max_rounds):
        self.voc, self.lam, self.budget, self.max_rounds = voc, lam, budget, max_rounds

    def decide(self, state, llm, meter_norm_fn, free_yes=None):
        if state.round_idx >= self.max_rounds:
            return True, {"why": "max_rounds"}
        if meter_norm_fn() >= self.budget:
            return True, {"why": "budget"}
        yes = free_yes if free_yes is not None else P.parse_yes(llm.generate(P.sufficient_prompt(state.query, state.evidence), 4).text)
        dq, dc = self.voc.predict(self.voc.features(state, yes))
        stop = dq <= self.lam * dc
        return stop, {"why": "voc<=cost" if stop else "continue", "dq_hat": dq, "dc_hat": dc}


class CapGateDecisionMaker(DecisionMaker):
    """Baseline adapted from the two-tier termination of RAG-on-a-Diet (Ding & Zhao, ACL 2026):
    hard round cap + a gate that ends unproductive chains. ADAPTATION, not a reproduction:
    their gate uses the agent's internal answer confidence; here it is 'judge says sufficient'
    or 'last round added no new evidence'. Ignores lambda by design."""

    def __init__(self, lam, budget, max_rounds):
        self.lam, self.budget, self.max_rounds = lam, budget, max_rounds

    def decide(self, state, llm, meter_norm_fn, free_yes=None):
        if state.round_idx >= self.max_rounds:
            return True, {"why": "cap"}
        if meter_norm_fn() >= self.budget:
            return True, {"why": "budget"}
        if (free_yes if free_yes is not None else P.parse_yes(llm.generate(P.sufficient_prompt(state.query, state.evidence), 4).text)):
            return True, {"why": "sufficient"}
        if state.new_last == 0:
            return True, {"why": "stall"}
        return False, {"why": "continue"}


class StabilityDecisionMaker(DecisionMaker):
    """Judge-free stopping (the YES/NO judge of a 3B model said NO to every question in the 2nd real run).

    After each round the frozen LLM answers from the current evidence. If this answer equals the previous
    round's answer the evidence has stopped changing the outcome -> STOP ('stable'). A Multi-tier planner
    DONE (after real searches) is a free STOP too. Otherwise the usual economics apply: continue only if
    expected gain > lambda * next-step cost, and stop when the last round added no new evidence.
    The answer is cached so that, if the loop stops on this evidence, the pipeline reuses it as the final
    answer instead of paying for a second answer call. Overhead = (rounds - 1) extra short answer calls.
    """

    def __init__(self, cfg, lam, budget, max_rounds):
        super().__init__(cfg, lam, budget, max_rounds)
        self.prev = None
        self.last_answer = None
        self.last_key = None
        self.last_logprob = None

    def decide(self, state, llm, meter_norm_fn, free_yes=None):
        if state.round_idx >= self.max_rounds:
            return True, {"why": "max_rounds"}
        if meter_norm_fn() >= self.budget:
            return True, {"why": "budget"}
        res = llm.generate(P.answer_prompt(state.query, state.evidence), 32, role="answer")
        ans = res.text.strip()
        self.last_answer, self.last_key = ans, tuple(p.pid for p in state.evidence)
        self.last_logprob = getattr(res, "logprob", None)
        stable = self.prev is not None and normalize(ans) == normalize(self.prev)
        self.prev = ans
        if stable:
            return True, {"why": "stable"}
        if free_yes:
            return True, {"why": "sufficient"}
        if self.cfg.defer_to_controller:
            return False, {"why": "defer"}                      # continue; the controller stops by repeating a shallow tier
        after_direct = state.prev_tier == Tier.DIRECT          # a no-retrieval round adds no evidence by design: not a stall
        if state.new_last == 0 and not after_direct:
            return True, {"why": "stall"}
        gain = self.expected_gain(self.cfg.p_no, 3 if after_direct else state.new_last)
        stop = gain <= self.lam * self.cfg.next_step_cost
        return stop, {"why": "gain<=cost" if stop else "continue", "gain": gain}
