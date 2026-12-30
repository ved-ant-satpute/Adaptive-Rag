"""Tier-selection policies.

* HeuristicController  - rule-based fallback / heuristic-routing baseline
* FixedController      - always one tier (fixed-tier baselines)
* SoftmaxController    - linear softmax policy; trained with REINFORCE (train.py)
                         or supervised (Adaptive-RAG-style router baseline)

Design decision (resolves a Stage-I ambiguity): the learned action space is the
tier choice only. STOP/CONTINUE is owned by the Cost-Aware Decision Maker.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Optional
import numpy as np
from .types import Tier, Step, State
from .complexity import FEATURE_DIM

N_TIERS = len(Tier)
EMB_DIM_ = 8
PHI_DIM = 2 + FEATURE_DIM + 6 + N_TIERS + EMB_DIM_     # bias, score, feats, 6 dynamics (incl. NQC + answer confidence), prev-tier one-hot


def state_features(state: State, max_rounds: int, budget: float, mask_complexity: bool = False) -> np.ndarray:
    c = state.complexity
    prev = np.zeros(N_TIERS)
    if state.prev_tier is not None:
        prev[int(state.prev_tier)] = 1.0
    comp = np.concatenate([[c.score], c.features])
    if mask_complexity:
        comp = np.zeros_like(comp)
    dyn = [state.round_idx / max(max_rounds, 1), min(state.cost_norm / budget, 1.0),
           min(len(state.evidence), 10) / 10, float(state.new_last > 0),
           min(state.nqc, 2.0) / 2.0, max(min(state.conf, 0.0), -5.0) / 5.0]
    emb = np.zeros(EMB_DIM_) if state.emb is None else np.asarray(state.emb, dtype=float)[:EMB_DIM_]
    return np.concatenate([[1.0], comp, dyn, prev, emb])


class Controller(ABC):
    @abstractmethod
    def select(self, state: State, rng=None, explore: bool = False):
        """Return (Tier, Step)."""


class FixedController(Controller):
    def __init__(self, tier: Tier):
        self.tier = tier

    def select(self, state, rng=None, explore=False):
        return self.tier, Step(None, int(self.tier))


class LadderController(Controller):
    """Confidence-gated escalation (a cascade): start at the cheapest rung (usually DIRECT, no retrieval); after each round the
    frozen LLM's confidence in its latest answer (mean token log-prob, `state.conf`) is compared with a lambda-specific threshold:
    confident -> stop (repeat the shallow tier = implicit STOP), unsure -> climb to the next rung. `taus` maps lambda -> threshold
    and is fitted on the VALIDATION split (see methods.build_ladder). Use with DecisionConfig.defer_to_controller=True."""

    def __init__(self, rungs=(Tier.DIRECT, Tier.BASIC), taus=None):
        self.rungs, self.taus = tuple(rungs), dict(taus or {})

    def tau(self, lam):
        if not self.taus:
            return -1.0
        key = min(self.taus, key=lambda l: abs(l - (lam or 0.0)))
        return self.taus[key]

    def select(self, state, rng=None, explore=False):
        if state.prev_tier is None:
            t = self.rungs[0]
        elif state.conf >= self.tau(state.lam) or state.prev_tier not in self.rungs or state.prev_tier == self.rungs[-1]:
            t = self.rungs[0]                         # confident, or nothing deeper left: STOP (no-deeper tier = implicit stop)
        else:
            t = self.rungs[self.rungs.index(state.prev_tier) + 1]
        return t, Step(None, int(t))


class HeuristicController(Controller):
    """Threshold rule on the complexity score; escalates to MULTI on later rounds."""

    def __init__(self, low: float = 0.3, high: float = 0.6):
        self.low, self.high = low, high

    def select(self, state, rng=None, explore=False):
        if state.round_idx > 0:
            t = Tier.MULTI
        else:
            s = state.complexity.score
            t = Tier.BASIC if s < self.low else (Tier.MODERATE if s < self.high else Tier.MULTI)
        return t, Step(None, int(t))


class SoftmaxController(Controller):
    def __init__(self, max_rounds: int, budget: float, mask_complexity: bool = False, seed: int = 0):
        self.max_rounds, self.budget, self.mask = max_rounds, budget, mask_complexity
        self.W = np.zeros((N_TIERS, self.feature_dim()))
        self.rng = np.random.default_rng(seed)

    def feature_dim(self):
        return PHI_DIM

    def phi(self, state):
        return state_features(state, self.max_rounds, self.budget, self.mask)

    def probs(self, phi: np.ndarray) -> np.ndarray:
        z = self.W @ phi
        z = z - z.max()
        e = np.exp(z)
        return e / e.sum()

    def select(self, state, rng=None, explore=False):
        phi = self.phi(state)
        p = self.probs(phi)
        if explore:
            a = int((rng or self.rng).choice(N_TIERS, p=p))
        else:
            a = int(np.argmax(p))
        return Tier(a), Step(phi, a)

    def save(self, path):
        np.savez(path, W=self.W)

    def load(self, path):
        self.W = np.load(path)["W"]

    def fit_supervised(self, X: np.ndarray, y: np.ndarray, epochs: int = 300, lr: float = 0.5, l2: float = 1e-3):
        """Multinomial logistic regression (Adaptive-RAG-style classifier). `y` is either integer labels (hard)
        or an (n, N_TIERS) matrix of soft targets (e.g. Boltzmann targets): cross-entropy == KL up to a constant."""
        n = len(y)
        Y = np.asarray(y, dtype=float) if np.ndim(y) == 2 else np.eye(N_TIERS)[y]
        for _ in range(epochs):
            Z = X @ self.W.T
            Z -= Z.max(axis=1, keepdims=True)
            Pm = np.exp(Z)
            Pm /= Pm.sum(axis=1, keepdims=True)
            self.W -= lr * ((Pm - Y).T @ X / n + l2 * self.W)


class LambdaConditionedController(SoftmaxController):
    """One policy for every cost weight: lambda enters as an input, with full
    interactions (kron([1, l, l^2], phi), l = lam/lam_max), so the policy can change *how* it
    uses each feature as lambda changes. Train once with lambda sampled per episode
    (train.py, lam_grid=...); choose the trade-off at inference by setting lambda."""

    def __init__(self, max_rounds, budget, lam_max=2.0, mask_complexity=False, seed=0):
        self.lam_max = lam_max
        super().__init__(max_rounds, budget, mask_complexity, seed)

    def feature_dim(self):
        return 3 * PHI_DIM

    def phi(self, state):
        l = state.lam / self.lam_max
        return np.kron([1.0, l, l * l], super().phi(state))


class MLPController(LambdaConditionedController):
    """Small one-hidden-layer router trained ONLY by soft-target distillation (Boltzmann utility targets), no REINFORCE:
    REINFORCE did not improve validation reward over the warm start in the real runs. Same features as the linear
    lambda-conditioned controller; it can model interactions (e.g. low confidence AND high lambda) that a linear policy cannot."""

    def __init__(self, max_rounds, budget, lam_max=2.0, hidden=32, mask_complexity=False, seed=0):
        super().__init__(max_rounds, budget, lam_max, mask_complexity, seed)
        D = self.W.shape[1]
        r = np.random.default_rng(seed)
        self.W1, self.b1 = r.normal(0.0, 1.0 / np.sqrt(D), (hidden, D)), np.zeros(hidden)
        self.W2, self.b2 = np.zeros((N_TIERS, hidden)), np.zeros(N_TIERS)

    def probs(self, phi):
        h = np.tanh(self.W1 @ phi + self.b1)
        z = self.W2 @ h + self.b2
        z = z - z.max()
        e = np.exp(z)
        return e / e.sum()

    def fit_supervised(self, X, y, epochs=400, lr=0.3, l2=1e-3):
        n = len(y)
        Y = np.asarray(y, dtype=float) if np.ndim(y) == 2 else np.eye(N_TIERS)[y]
        for _ in range(epochs):
            H = np.tanh(X @ self.W1.T + self.b1)
            Z = H @ self.W2.T + self.b2
            Z -= Z.max(1, keepdims=True)
            P = np.exp(Z)
            P /= P.sum(1, keepdims=True)
            G = (P - Y) / n
            dH = (G @ self.W2) * (1.0 - H * H)
            self.W2 -= lr * (G.T @ H + l2 * self.W2)
            self.b2 -= lr * G.sum(0)
            self.W1 -= lr * (dH.T @ X + l2 * self.W1)
            self.b1 -= lr * dH.sum(0)


def gain_features(state) -> np.ndarray:
    """Feature vector of the gain-regression router: complexity score + cues, query-embedding PCA, retrieval dispersion, draft confidence."""
    comp = np.concatenate([[state.complexity.score], np.asarray(state.complexity.features, dtype=float)])
    emb = np.zeros(EMB_DIM_) if state.emb is None else np.asarray(state.emb, dtype=float)[:EMB_DIM_]
    return np.concatenate([comp, emb, [state.nqc, state.conf]])


class GainRouterController(Controller):
    """Regression router: ridge regression predicts each tier's QUALITY from cheap features; the tier maximising
    Q_hat_t - lambda * C_hat_t is chosen (C_hat = training mean cost of the tier). One model serves every lambda, ties and
    near-ties are handled by the arithmetic instead of by hard classification labels (the cause of the 'always Basic' collapse).
    Single-shot: any later round is an implicit STOP."""

    def __init__(self, model, cost_means):
        self.model, self.cost_means = model, np.asarray(cost_means, dtype=float)

    def select(self, state, rng=None, explore=False):
        if state.prev_tier is not None:
            return Tier.DIRECT, Step(None, 0)
        from .ceiling import predict
        q = predict(self.model, gain_features(state)[None, :])[0]
        t = Tier(int(np.argmax(q - state.lam * self.cost_means)))
        return t, Step(None, int(t))
