from __future__ import annotations
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional
import numpy as np


class Tier(IntEnum):
    DIRECT = 0     # NO retrieval: the frozen LLM answers from its own memory (cheapest; Forge / X-Router style arm)
    BASIC = 1      # single retrieval, direct answer
    MODERATE = 2   # wider retrieval + one LLM filtering pass
    MULTI = 3      # iterative plan -> retrieve loop


@dataclass(frozen=True)
class Passage:
    pid: str
    text: str
    score: float = 0.0


@dataclass
class ComplexitySignal:
    score: float              # scalar in [0, 1]
    features: np.ndarray      # raw feature vector
    est_hops: int


@dataclass
class State:
    query: str
    complexity: ComplexitySignal
    evidence: list
    cost_norm: float          # accumulated normalised cost
    round_idx: int
    prev_tier: Optional[Tier]
    new_last: int             # number of new passages added by the last round
    lam: float = 0.0          # cost weight in force (used by lambda-conditioned controllers)
    nqc: float = 0.0          # retrieval-score dispersion of the evidence so far (std/|mean|; 0 = no evidence yet)
    conf: float = 0.0         # mean token log-prob of the latest answer (0 = no answer yet; closer to 0 = more confident)
    emb: object = None        # low-dimensional query-embedding features (PCA of the retriever's query encoder), or None


@dataclass
class Step:
    features: Optional[np.ndarray]   # controller input (None for non-learned controllers)
    action: int


@dataclass
class Episode:
    query: str
    answer: str
    gold: object
    quality: Optional[float]
    cost: float                      # normalised cost (Eq. 3.2)
    cost_raw: dict
    reward: Optional[float]          # Eq. 3.3
    steps: list = field(default_factory=list)
    trace: list = field(default_factory=list)
    rounds: int = 0
    lam: float = 0.0
    evidence_pids: list = field(default_factory=list)
    evidence_recall: Optional[float] = None
