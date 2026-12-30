"""One-number stop-or-escalate rules, fixed before any result was seen.
draft_conf:    keep the no-retrieval draft if its mean token log-probability >= t, else Basic.
basic_to_mod:  keep the Basic answer if its log-probability >= t, else Moderate.
basic_to_multi: keep the Basic answer if its log-probability >= t, else Multi.
retrieval_gap: Basic if (top-1 minus top-2 retrieval score) >= t, else Moderate.
t is chosen per lambda on the training folds (21 quantiles plus 'never'), so each rule may reduce to a fixed tier.
Comparators: best fixed tier overall and per dataset, chosen on the training folds. Every signal is charged."""
import numpy as np
from . import prompts as P
from .cost import CostMeter
from .evaluate import paired_bootstrap


def rules(sig, C, ret_cost):
    """name -> (signal, tier if signal >= t, tier otherwise, (n, 2) charged costs). Tiers: 0 Direct 1 Basic 2 Moderate 3 Multi."""
    d, b, mo, mu = C.T
    return {"draft_conf": (sig["draft"], 0, 1, np.stack([d, d + b], 1)),
            "basic_to_mod": (sig["basic"], 1, 2, np.stack([b, b + mo], 1)),
            "basic_to_multi": (sig["basic"], 1, 3, np.stack([b, b + mu], 1)),
            "retrieval_gap": (sig["gap"], 1, 2, np.stack([b, mo + ret_cost], 1))}


def evaluate(sig, Q, C, groups, lams, ret_cost=0.0, k=5, repeats=3, seed=0):
    n, groups = len(Q), np.asarray(groups)
    R = rules(sig, C, ret_cost)
    rng = np.random.default_rng(seed)
    acc = {(m, l): np.zeros((repeats, n)) for m in [*R, "_global", "_dataset"] for l in lams}
    for r in range(repeats):
        folds = np.array_split(rng.permutation(n), k)
        for i, te in enumerate(folds):
            tr = np.concatenate([f for j, f in enumerate(folds) if j != i])
            for l in lams:
                F = Q - l * C
                acc["_global", l][r, te] = F[te, F[tr].mean(0).argmax()]
                for g in np.unique(groups[te]):
                    sel = tr[groups[tr] == g]
                    sel = sel if len(sel) else tr
                    idx = te[groups[te] == g]
                    acc["_dataset", l][r, idx] = F[idx, F[sel].mean(0).argmax()]
                for m, (s, hi, lo, cost) in R.items():
                    two = np.stack([Q[:, hi] - l * cost[:, 0], Q[:, lo] - l * cost[:, 1]], 1)
                    cuts = np.append(np.quantile(s[tr], np.linspace(0, 1, 21)), np.inf)
                    t = max(cuts, key=lambda c: np.where(s[tr] >= c, two[tr, 0], two[tr, 1]).mean())
                    acc[m, l][r, te] = np.where(s[te] >= t, two[te, 0], two[te, 1])
    mean = {key: v.mean(0) for key, v in acc.items()}
    out = {str(l): {} for l in lams}
    for comp in ("_global", "_dataset"):
        rows = []
        for l in lams:
            for m in R:
                w = mean[m, l] - mean[comp, l]
                d, lo, hi, p = paired_bootstrap(w, np.zeros(n))
                se = w.std(ddof=1) / np.sqrt(n)
                from math import erfc
                row = {"delta": float(d), "ci": [float(lo), float(hi)], "p": float(erfc(abs(w.mean()) / se / np.sqrt(2))) if se > 0 else 1.0,
                       "by_dataset": {str(g): float(w[groups == g].mean()) for g in np.unique(groups)}}
                out[str(l)].setdefault(m, {})[comp[1:]] = row
                rows.append(row)
        ok = True
        for i, row in enumerate(sorted(rows, key=lambda x: x["p"])):     # Holm, one family per comparator
            ok = ok and row["p"] <= 0.05 / (len(rows) - i)
            row["significant_gain"] = bool(ok and row["delta"] > 0)
    return out


def threshold_analysis(items, fixed, retriever, llm, basic_k, cost_cfg, lams):
    sig, Q, C = {"draft": [], "basic": [], "gap": []}, [], []
    for it in items:
        eps = [p.run(it.question, it.gold) for p in fixed]
        hits = retriever.search(it.question, basic_k)
        sig["draft"].append(llm.generate(P.answer_prompt(it.question, []), 32).logprob or 0.0)
        sig["basic"].append(llm.generate(P.answer_prompt(it.question, hits), 32).logprob or 0.0)
        sig["gap"].append(hits[0].score - hits[1].score if len(hits) > 1 else 0.0)
        Q.append([e.quality for e in eps])
        C.append([e.cost for e in eps])
    sig = {k: np.array(v, float) for k, v in sig.items()}
    return evaluate(sig, np.array(Q, float), np.array(C, float), [i.source for i in items], lams,
                    ret_cost=CostMeter(retrieval_calls=1).normalized(cost_cfg))


def format_thresholds(res):
    lines = ["SIMPLE THRESHOLD RULES (cross-validated; signals charged; Holm per comparator)"]
    for l, d in res.items():
        lines.append(f"--- lambda={l}")
        for m, r in d.items():
            lines.append(f"   {m:16s} " + " | ".join(f"vs {c}: {x['delta']:+.3f} [{x['ci'][0]:+.3f},{x['ci'][1]:+.3f}]{' SIGNIFICANT' if x['significant_gain'] else ''}"
                                                   for c, x in r.items()))
    return "\n".join(lines)
