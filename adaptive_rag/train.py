"""REINFORCE training of the tier-selection policy against R = Quality - lambda * Cost.

Reward is terminal (one scalar per episode); every tier choice in the episode
shares it (Monte-Carlo return). A moving-average baseline and an entropy bonus
reduce variance and keep exploration. Validation reward selects the best weights.

lam_grid=None  -> fixed lambda (pipeline.cfg.lam).
lam_grid=[...] -> lambda sampled per episode (train ONE lambda-conditioned policy);
                  baselines are kept per lambda because reward scales differ with lambda.
"""
from __future__ import annotations
import numpy as np
from .controllers import SoftmaxController, N_TIERS
from .pipeline import AdaptivePipeline


def evaluate_reward(pipeline, items, lam_grid=None):
    """Mean reward; with lam_grid, the mean over the grid of per-lambda mean rewards."""
    grid = lam_grid if lam_grid is not None else [None]
    per = []
    for lam in grid:
        eps = [pipeline.run(it.question, it.gold, lam=lam) for it in items]
        per.append(float(np.mean([e.reward for e in eps])))
    return float(np.mean(per)), per


def train_controller(pipeline: AdaptivePipeline, train_items, val_items, epochs=30, batch=32,
                     lr=1.0, entropy=0.02, seed=0, verbose=True, normalize_adv=True, lam_grid=None, eval_init=True):
    ctrl: SoftmaxController = pipeline.controller
    rng = np.random.default_rng(seed)
    baselines = {}
    best_val, best_W, history = -np.inf, ctrl.W.copy(), []
    if eval_init:       # the starting policy (e.g. warm-started) is a candidate: never return something worse than it
        best_val, _ = evaluate_reward(pipeline, val_items, lam_grid)
        if verbose:
            print(f"initial policy: val R={best_val:.3f}")
    n = len(train_items)
    batch = max(1, min(batch, n))          # small (e.g. --quick) training sets: never ask for more than we have
    for ep in range(epochs):
        order = rng.permutation(n)
        stats = []
        for b0 in range(0, n - batch + 1, batch):
            lams = [None if lam_grid is None else float(rng.choice(lam_grid)) for _ in range(batch)]
            eps = [pipeline.run(train_items[i].question, train_items[i].gold, explore=True, rng=rng, lam=l)
                   for i, l in zip(order[b0:b0 + batch], lams)]
            R = np.array([e.reward for e in eps])
            keys = [e.lam for e in eps]
            for k in set(keys):
                m = np.array([kk == k for kk in keys])
                baselines[k] = R[m].mean() if k not in baselines else 0.9 * baselines[k] + 0.1 * R[m].mean()
            adv = R - np.array([baselines[k] for k in keys])
            if normalize_adv:
                adv = adv / max(adv.std(), 0.1)   # floor avoids noise blow-up when rewards are nearly identical
            grad = np.zeros_like(ctrl.W)
            n_steps = 0
            for e, a in zip(eps, adv):
                for s in e.steps:
                    p = ctrl.probs(s.features)
                    g = -np.outer(p, s.features)
                    g[s.action] += s.features
                    grad += a * g
                    H = -(p * np.log(p + 1e-12)).sum()
                    grad += entropy * np.outer(-p * (np.log(p + 1e-12) + H), s.features)
                    n_steps += 1
            ctrl.W += lr * grad / max(n_steps, 1)
            stats.append((R.mean(), np.mean([e.quality for e in eps]), np.mean([e.cost for e in eps])))
        val_r, _ = evaluate_reward(pipeline, val_items, lam_grid)
        tr = np.mean(stats, axis=0)
        history.append({"epoch": ep, "train_reward": tr[0], "train_quality": tr[1], "train_cost": tr[2], "val_reward": val_r})
        if verbose:
            print(f"epoch {ep:02d} train R={tr[0]:.3f} Q={tr[1]:.3f} C={tr[2]:.3f} | val R={val_r:.3f}")
        if val_r > best_val:
            best_val, best_W = val_r, ctrl.W.copy()
    ctrl.W = best_W
    return history, best_val


def label_best_tier(fixed_pipelines: dict, items):
    """Adaptive-RAG-style labels: cheapest tier reaching the best quality for each query."""
    labels = []
    for it in items:
        res = []
        for t in range(N_TIERS):
            e = fixed_pipelines[t].run(it.question, it.gold)
            res.append((e.quality, e.cost))
        best_q = max(q for q, _ in res)
        labels.append(min((c, t) for t, (q, c) in enumerate(res) if q >= best_q - 1e-9)[1])
    return np.array(labels)
