"""Predictability ceiling: how much of the oracle headroom can ANY router capture from cheap per-query features?

An oracle router that knows every tier's outcome beats the best fixed tier by a lot (+0.14..0.18 reward on 3B), but no learned router
captured it. Part of that headroom may be per-query luck that no feature can predict. This module measures it directly:

  * out-of-fold (k-fold, repeated) reward of routers that predict each tier's quality from features and pick argmax(Q_hat - lambda*C_hat)
  * the best FIXED tier is re-chosen inside every training fold (no peeking)
  * oracle = per-query best tier (an upper bound, not a method)
  * 'captured' = (router - best fixed) / (oracle - best fixed), with a paired bootstrap CI over queries

Feature sets: complexity | complexity+emb | complexity+probes | all.  Predictors: ridge regression, k-nearest-neighbour regression.
If even the richest feature set captures ~0 of the gap, the headroom is (mostly) unpredictable from these signals - itself a finding.
"""
from __future__ import annotations
from math import erfc

import numpy as np


def ridge_fit(X, Y, alpha=3.0):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    b = Y.mean(0)
    W = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (Y - b))
    return {"kind": "ridge", "mu": mu, "sd": sd, "W": W, "b": b}


def knn_fit(X, Y, k=25):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    return {"kind": "knn", "mu": mu, "sd": sd, "Z": (X - mu) / sd, "Y": Y, "k": min(k, len(X))}


def predict(model, X):
    Z = (X - model["mu"]) / model["sd"]
    if model["kind"] == "ridge":
        return Z @ model["W"] + model["b"]
    d = ((Z[:, None, :] - model["Z"][None, :, :]) ** 2).sum(-1)
    idx = np.argsort(d, axis=1)[:, :model["k"]]
    return model["Y"][idx].mean(1)


FITTERS = {"ridge": ridge_fit, "knn": knn_fit}
GRID = [("ridge", {"alpha": a}) for a in (0.3, 3.0, 30.0, 300.0)] + [("knn", {"k": k}) for k in (10, 25, 60)]


def tuned_fit(X, Q, C, lams, rng, inner=3):
    """Hyper-parameter search INSIDE the training fold (nested CV): choose (predictor, alpha/k) maximising the mean routed reward over `lams`
    on held-out inner folds, then refit on the whole training fold. No test information is used."""
    n = len(X)
    folds = np.array_split(rng.permutation(n), inner)
    Chat_all = C.mean(0)
    best, best_score = None, -np.inf
    for pname, kw in GRID:
        score = 0.0
        for fi, te in enumerate(folds):
            tr = np.concatenate([f for j, f in enumerate(folds) if j != fi])
            Qhat = predict(FITTERS[pname](X[tr], Q[tr], **kw), X[te])
            for lam in lams:
                t = np.argmax(Qhat - lam * Chat_all, axis=1)
                score += float((Q[te, t] - lam * C[te, t]).mean())
        if score > best_score:
            best, best_score = (pname, kw), score
    return FITTERS[best[0]](X, Q, **best[1]), best


def run_ceiling(Q, C, feature_sets, lams, k=5, repeats=3, seed=0, predictors=("ridge", "knn", "tuned"), n_boot=2000, groups=None, extra=None):
    """Q, C: (n, n_tiers) quality / normalised cost of every tier for every query. feature_sets: {name: (n, d) array}."""
    n, T = Q.shape
    extra = extra or {}       # {feature set: (n, T)} cost of obtaining those features, charged to routers only
    groups = None if groups is None else np.asarray(groups)
    rng = np.random.default_rng(seed)
    oof = {}        # (method, lam) -> (repeats, n) out-of-fold reward
    for rep in range(repeats):
        folds = np.array_split(rng.permutation(n), k)
        for fi, te in enumerate(folds):
            tr = np.concatenate([f for j, f in enumerate(folds) if j != fi])
            Chat = C[tr].mean(0)
            for lam in lams:
                bt = int(np.argmax((Q[tr] - lam * C[tr]).mean(0)))
                oof.setdefault(("best_fixed", lam), np.zeros((repeats, n)))[rep, te] = Q[te, bt] - lam * C[te, bt]
                oof.setdefault(("oracle", lam), np.zeros((repeats, n)))[rep, te] = (Q[te] - lam * C[te]).max(1)
                if groups is not None:      # baseline with no learning: the best fixed tier of each dataset, chosen on the training folds
                    r = np.zeros(len(te))
                    for g in np.unique(groups[te]):
                        sel = tr[groups[tr] == g]
                        sel = sel if len(sel) else tr
                        r[groups[te] == g] = Q[te[groups[te] == g], int(np.argmax((Q[sel] - lam * C[sel]).mean(0)))] - lam * C[te[groups[te] == g], int(np.argmax((Q[sel] - lam * C[sel]).mean(0)))]
                    oof.setdefault(("dataset_fixed", lam), np.zeros((repeats, n)))[rep, te] = r
            for fs, X in feature_sets.items():
                Cf = C + extra.get(fs, 0.0)
                Chat = Cf[tr].mean(0)
                for pname in predictors:
                    if pname == "tuned":
                        model, _chosen = tuned_fit(X[tr], Q[tr], Cf[tr], lams, rng)
                    else:
                        model = FITTERS[pname](X[tr], Q[tr])
                    Qhat = predict(model, X[te])
                    for lam in lams:
                        t = np.argmax(Qhat - lam * Chat, axis=1)
                        r = Q[te, t] - lam * Cf[te, t]
                        oof.setdefault((f"{pname}:{fs}", lam), np.zeros((repeats, n)))[rep, te] = r
    out = {}
    for lam in lams:
        bf = oof[("best_fixed", lam)].mean(0)
        orc = oof[("oracle", lam)].mean(0)
        gap = float(orc.mean() - bf.mean())
        rows = {}
        for (m, l), v in oof.items():
            if l != lam or m in ("best_fixed", "oracle", "dataset_fixed"):
                continue
            r = v.mean(0)
            d = r - bf
            bi = rng.integers(0, n, (n_boot, n))
            boots = d[bi].mean(1)
            rows[m] = {"reward": float(r.mean()), "delta_vs_best_fixed": float(d.mean()),
                       "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                       "captured": float(d.mean() / gap) if gap > 1e-9 else float("nan")}
            if groups is not None:
                w = r - oof[("dataset_fixed", lam)].mean(0)
                wb = w[bi].mean(1)
                se = w.std(ddof=1) / np.sqrt(n)
                rows[m].update(delta_vs_dataset_fixed=float(w.mean()), ci_dataset=[float(np.percentile(wb, 2.5)), float(np.percentile(wb, 97.5))],
                               p_dataset=float(erfc(abs(w.mean()) / se / np.sqrt(2))) if se > 0 else 1.0)
        out[str(lam)] = {"best_fixed": float(bf.mean()), "oracle": float(orc.mean()), "headroom": gap, "routers": rows}
        if groups is not None:
            out[str(lam)]["dataset_fixed"] = float(oof[("dataset_fixed", lam)].mean())
            g_rng = np.random.default_rng(1)          # own generator: the pooled results stay exactly as before
            rule = oof[("dataset_fixed", lam)].mean(0)
            for m, row in rows.items():
                w = oof[(m, lam)].mean(0) - rule
                row["by_dataset"] = {}
                for g in np.unique(groups):
                    x = w[groups == g]
                    b = x[g_rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
                    row["by_dataset"][str(g)] = {"n": int(len(x)), "delta": float(x.mean()), "ci": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}
    if groups is not None:          # Holm over every router x lambda comparison with the per-dataset rule
        every = sorted((r for d in out.values() for r in d["routers"].values()), key=lambda r: r["p_dataset"])
        ok = True
        for i, r in enumerate(every):
            ok = ok and r["p_dataset"] <= 0.05 / (len(every) - i)
            r["beats_dataset_fixed"] = bool(ok and r["delta_vs_dataset_fixed"] > 0)
    return out


def ceiling_analysis(items, fixed, analyzer, embed_fn, probe_pipe, lams, null=True, hidden_fn=None, cost_cfg=None, **kw):
    """End-to-end predictability ceiling for a list of QAItems. `fixed`: list of fixed-tier pipelines (cached runs are free),
    `probe_pipe.probe_features(q)` -> (nqc, conf), `embed_fn(list[str])` -> query embeddings (PCA is unsupervised: no labels used)."""
    from .embedding import QueryEmbedder
    n, T = len(items), len(fixed)
    Q, C = np.zeros((n, T)), np.zeros((n, T))
    for t in range(T):
        for i, it in enumerate(items):
            e = fixed[t].run(it.question, it.gold)
            Q[i, t], C[i, t] = e.quality, e.cost
    comp = np.array([[analyzer(it.question).score, *analyzer(it.question).features] for it in items])
    emb = QueryEmbedder(embed_fn).fit([it.question for it in items])
    E = np.stack([emb.transform(it.question) for it in items])
    P = np.array([probe_pipe.probe_features(it.question) for it in items])
    sets = {"complexity": comp, "complexity+emb": np.hstack([comp, E]), "complexity+probes": np.hstack([comp, P]), "all": np.hstack([comp, E, P])}
    if hidden_fn is not None:     # prompt-only LLM hidden-state probe (no generation, no retrieval): PCA of the last-token state
        Hraw = np.stack([np.asarray(hidden_fn(it.question), dtype=float) for it in items])
        for k_ in (8, 16):
            Hk = QueryEmbedder(None, k=k_).fit_vectors(Hraw)
            Z = np.stack([Hk.project(h) for h in Hraw])
            sets[f"complexity+hidden{k_}"] = np.hstack([comp, Z])
        sets["all+hidden16"] = np.hstack([sets["all"], Z])
    if cost_cfg is not None:      # within-dataset check: group by dataset and charge what the features cost to obtain
        from .cost import CostMeter
        probe = np.repeat(C[:, :1], T, axis=1)                              # paid no-retrieval draft (reused if Direct wins)
        probe[:, 0] = CostMeter(retrieval_calls=1).normalized(cost_cfg)     # Direct instead pays the wasted retrieval
        hid = np.zeros((n, T))
        if hidden_fn is not None:
            for i, it in enumerate(items):
                h = hidden_fn.full(it.question)
                hid[i] = CostMeter(prompt_tokens=h.prompt_tokens, latency_s=getattr(h, "latency_s", 0.0)).normalized(cost_cfg)
        kw["groups"] = [it.source for it in items]
        kw["extra"] = {k: (probe if ("probes" in k or k.startswith("all")) else 0) + (hid if "hidden" in k else 0) for k in sets}
    res = run_ceiling(Q, C, sets, lams, **kw)
    secondary = {}
    if cost_cfg is not None and hidden_fn is not None:     # two secondary controls, each with its own Holm family
        src = np.array(kw["groups"])
        key = "complexity+hidden8"
        opts = {k: v for k, v in kw.items() if k not in ("extra", "predictors")}
        onehot = (src[:, None] == np.unique(src)[None, :]).astype(float)      # the router is told the dataset, like the rule
        perm, rng = np.arange(n), np.random.default_rng(123)
        for g in np.unique(src):                             # shuffle features only among questions of the same dataset
            i = np.where(src == g)[0]
            perm[i] = rng.permutation(i)
        for name, X in (("label_aware", np.hstack([onehot, sets[key]])), ("shuffled_within_dataset", sets[key][perm])):
            secondary[name] = run_ceiling(Q, C, {key: X}, lams, predictors=("tuned",), extra={key: kw["extra"][key]}, **opts)
    if null:   # calibration: same procedure with the features shuffled relative to the outcomes -> what does 'captured' look like by chance?
        perm = np.random.default_rng(123).permutation(n)
        nr = run_ceiling(Q, C, {k: v[perm] for k, v in sets.items()}, lams, repeats=2, n_boot=200, **{k: v for k, v in kw.items() if k not in ("repeats", "n_boot")})
        res["_null"] = {lam: {"max_captured": max(r["captured"] for r in d["routers"].values()),
                              "max_delta": max(r["delta_vs_best_fixed"] for r in d["routers"].values())} for lam, d in nr.items()}
    res["_meta"] = {"n_queries": n, "tier_mean_F1": Q.mean(0).tolist(), "tier_mean_cost": C.mean(0).tolist(),
                    "direct_conf_coverage": float((P[:, 1] != 0).mean())}
    if secondary:
        res["_secondary"] = secondary
    return res


def format_ceiling(res):
    meta = res.get("_meta")
    lines = []
    if meta:
        lines.append(f"queries={meta['n_queries']}  tier mean F1 (D/B/M/X)={[round(x, 3) for x in meta['tier_mean_F1']]}  mean cost={[round(x, 3) for x in meta['tier_mean_cost']]}  conf coverage={meta['direct_conf_coverage']:.0%}")
    for lam, d in res.items():
        if lam.startswith("_"):
            continue
        nl = res.get("_null", {}).get(lam)
        lines.append(f"--- lambda={lam}: best fixed {d['best_fixed']:.3f} | oracle {d['oracle']:.3f} | headroom {d['headroom']:+.3f}"
                     + (f" | NULL (shuffled features): best 'captured' by chance = {nl['max_captured']*100:.1f}% ---" if nl else " ---"))
        for m, r in sorted(d["routers"].items(), key=lambda kv: -kv[1]["delta_vs_best_fixed"]):
            sig = "  *" if r["ci"][0] > 0 else ""
            lines.append(f"   {m:30s} reward {r['reward']:.3f}  vs best fixed {r['delta_vs_best_fixed']:+.3f} [{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}]  captured {r['captured']*100:5.1f}% of headroom{sig}")
    lines.append("\n* = CI above 0 (out-of-fold, best fixed tier re-chosen inside every fold). 'captured' = share of the oracle-minus-best-fixed gap.")
    return "\n".join(lines)


def format_within(res):
    lines = ["WITHIN-DATASET CHECK (router minus best fixed tier PER DATASET; feature costs charged; Holm over all comparisons)"]
    for lam, d in res.items():
        if lam.startswith("_"):
            continue
        lines.append(f"--- lambda={lam}: global best fixed {d['best_fixed']:.3f} | per-dataset rule {d['dataset_fixed']:.3f} | oracle {d['oracle']:.3f}")
        for m, r in sorted(d["routers"].items(), key=lambda kv: -kv[1]["delta_vs_dataset_fixed"]):
            lines.append(f"   {m:30s} {r['delta_vs_dataset_fixed']:+.3f} [{r['ci_dataset'][0]:+.3f},{r['ci_dataset'][1]:+.3f}]"
                         f"{'  SIGNIFICANT' if r['beats_dataset_fixed'] else ''}")
    n = sum(r["beats_dataset_fixed"] for l, d in res.items() if not l.startswith("_") for r in d["routers"].values())
    lines.append(f"SUMMARY: {n} comparisons beat the per-dataset rule after Holm.")

    def one(title, table):
        lines.extend(["", title])
        for lam, d in table.items():
            if not lam.startswith("_"):
                r = d["routers"]["tuned:complexity+hidden8"]
                lines.append(f"  lambda={lam}: {r['delta_vs_dataset_fixed']:+.3f} [{r['ci_dataset'][0]:+.3f},{r['ci_dataset'][1]:+.3f}]"
                             f"{'  SIGNIFICANT' if r['beats_dataset_fixed'] else ''} | " +
                             "  ".join(f"{g} {v['delta']:+.3f} [{v['ci'][0]:+.3f},{v['ci'][1]:+.3f}]" for g, v in r["by_dataset"].items()))
    one("PRIMARY ROUTER, by dataset (by-dataset intervals are pointwise, not multiplicity-adjusted)", res)
    for name, table in res.get("_secondary", {}).items():
        one(f"SECONDARY: {name}", table)
    return "\n".join(lines)
