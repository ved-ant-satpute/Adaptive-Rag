"""Evaluation: aggregate metrics, bootstrap CIs, Pareto front, plots."""
from __future__ import annotations
import numpy as np
from .metrics import exact_match


def attach_recall(ep, item):
    s = getattr(item, "support", None)
    if s:
        ep.evidence_recall = len(set(s) & set(ep.evidence_pids)) / len(s)
    return ep


def run_method(pipeline, items, lam=None):
    return [attach_recall(pipeline.run(it.question, it.gold, lam=lam), it) for it in items]


def summarize(eps, lam=None):
    tier_counts = {}
    for e in eps:
        for r in e.trace:
            tier_counts[r["tier"]] = tier_counts.get(r["tier"], 0) + 1
    tot = max(sum(tier_counts.values()), 1)
    out = {
        "EM": float(np.mean([exact_match(e.answer, e.gold) for e in eps])),
        "F1": float(np.mean([e.quality for e in eps])),
        "cost": float(np.mean([e.cost for e in eps])),
        "agent_calls": float(np.mean([e.cost_raw["agent_calls"] for e in eps])),
        "retrieval_calls": float(np.mean([e.cost_raw["retrieval_calls"] for e in eps])),
        "tokens": float(np.mean([e.cost_raw["tokens"] for e in eps])),
        "latency_s": float(np.mean([e.cost_raw["latency_s"] for e in eps])),
        "rounds": float(np.mean([e.rounds for e in eps])),
        "tier_mix": {k: round(v / tot, 3) for k, v in sorted(tier_counts.items())},
    }
    rec = [x.evidence_recall for x in eps if x.evidence_recall is not None]
    if rec:
        out["evidence_recall"] = float(np.mean(rec))
    if lam is not None:
        out["reward"] = out["F1"] - lam * out["cost"]
    return out


def bootstrap_ci(x, n_boot=2000, alpha=0.05, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n_boot)])
    return float(x.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def average_by_question(ids, values):
    """Mean value per unique question id, so repeats across seeds are not counted as independent samples."""
    _, inv = np.unique(np.asarray(ids), return_inverse=True)
    return np.bincount(inv, weights=np.asarray(values, float)) / np.bincount(inv)


def paired_bootstrap(a, b, n_boot=2000, seed=0):
    """CI for mean(a - b) over the same queries, and a two-sided bootstrap p-value for diff == 0."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    means = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return float(d.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)), float(min(p, 1.0))


def pareto_front(points):
    """points: list of (name, cost, quality). Returns names not dominated (lower cost, higher quality)."""
    front = []
    for n, c, q in points:
        if not any((c2 <= c and q2 >= q) and (c2 < c or q2 > q) for _, c2, q2 in points):
            front.append(n)
    return front


def plot_pareto(points, path, title="Quality-cost trade-off"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    front = set(pareto_front(points))
    for n, c, q in points:
        ax.scatter(c, q, marker="o" if n in front else "x", s=45)
        ax.annotate(n, (c, q), fontsize=7, xytext=(4, 3), textcoords="offset points")
    fs = sorted([(c, q) for n, c, q in points if n in front])
    if len(fs) > 1:
        ax.plot(*zip(*fs), "--", lw=0.8, color="gray")
    ax.set_xlabel("Normalised cost")
    ax.set_ylabel("Quality (F1)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---- cost-model sensitivity --------------------------------------------------------
def recost(eps, cost_cfg):
    """Re-price already-run episodes under a different cost model (raw counts are logged)."""
    from .cost import CostMeter
    out = []
    for e in eps:
        r = e.cost_raw
        m = CostMeter(agent_calls=r["agent_calls"], retrieval_calls=r["retrieval_calls"],
                      prompt_tokens=r["tokens"], completion_tokens=0, latency_s=r["latency_s"])
        out.append(m.normalized(cost_cfg))
    return np.array(out)


def kendall_tau(a, b):
    a, b, n, s = list(a), list(b), len(a), 0
    for i in range(n):
        for j in range(i + 1, n):
            s += np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
    return s / (n * (n - 1) / 2)


def ranking_under_cost_models(method_eps: dict, cost_models: dict, lam: float):
    """method_eps: name -> episodes. Returns {cost_model: {method: mean(F1 - lam*cost)}} and
    Kendall tau of each cost model's method ranking vs the first one."""
    table = {}
    for cname, ccfg in cost_models.items():
        table[cname] = {m: float(np.mean([e.quality for e in eps]) - lam * np.mean(recost(eps, ccfg)))
                        for m, eps in method_eps.items()}
    names, ref = list(method_eps), list(cost_models)[0]
    taus = {c: kendall_tau([table[ref][m] for m in names], [table[c][m] for m in names]) for c in cost_models}
    return table, taus
