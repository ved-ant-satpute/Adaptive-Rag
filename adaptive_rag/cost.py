"""Cost model (Eq. 3.2) with explicit normalisation.

Each raw resource count is divided by a reference scale (the amount regarded as
"a full unit" of that resource) before weighting, so that tokens cannot swamp
agent/retrieval calls merely because their raw numbers are larger.
"""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class CostConfig:
    weights: dict = field(default_factory=lambda: {
        "agent": 0.25, "retrieval": 0.25, "tokens": 0.40, "latency": 0.10})
    scales: dict = field(default_factory=lambda: {
        "agent": 6.0, "retrieval": 6.0, "tokens": 3000.0, "latency": 6.0})

    def __post_init__(self):
        assert set(self.weights) == set(self.scales) == {"agent", "retrieval", "tokens", "latency"}
        assert all(w >= 0 for w in self.weights.values())
        assert all(s > 0 for s in self.scales.values())


@dataclass
class CostMeter:
    agent_calls: int = 0
    retrieval_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0

    @property
    def tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def normalized(self, cfg: CostConfig) -> float:
        raw = {"agent": self.agent_calls, "retrieval": self.retrieval_calls,
               "tokens": self.tokens, "latency": self.latency_s}
        return sum(cfg.weights[k] * raw[k] / cfg.scales[k] for k in raw)

    def as_dict(self) -> dict:
        return {"agent_calls": self.agent_calls, "retrieval_calls": self.retrieval_calls,
                "tokens": self.tokens, "latency_s": round(self.latency_s, 4)}
