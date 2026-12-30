"""Route AFTER seeing the Basic-RAG answer: keep it, use the no-retrieval draft, or escalate to Moderate / Multi.
Fixed in advance (do not tune after seeing results): the features below, one nested-CV tuned predictor (ridge / kNN),
comparison with the best fixed tier chosen on the training folds, Holm over the lambdas, one shuffled-feature control.
No feature uses the gold answer. Every routed query is charged for BOTH the Direct draft and Basic RAG."""
import numpy as np
from . import prompts as P
from .ceiling import tuned_fit, predict
from .evaluate import paired_bootstrap
from .metrics import normalize
from .pipeline import nqc_of


def features(question, hits, direct, basic, analyzer):
    """direct / basic are LLM results (.text, .logprob)."""
    a, d = normalize(basic.text), normalize(direct.text)
    at, dt = set(a.split()), set(d.split())
    ev = " " + normalize(" ".join(h.text for h in hits)) + " "
    sc = [h.score for h in hits] or [0.0]
    c = analyzer(question)
    return [basic.logprob or 0.0, direct.logprob or 0.0,
            len(at & dt) / max(len(at | dt), 1),                 # do draft and Basic answer agree?
            float(bool(a) and f" {a} " in ev),                   # is the answer literally in the evidence?
            float(not a or bool(at & {"none", "unknown", "not", "cannot"})),
            len(a.split()), nqc_of(hits), sc[0] - sc[1] if len(sc) > 1 else 0.0, float(np.mean(sc)),
            c.score, *c.features]


def evaluate(X, Q, C, lams, k=5, repeats=3, seed=0):
    """Q, C: (n, 4) quality / cost of Direct, Basic, Moderate, Multi."""
    n = len(X)
    charged = np.repeat((C[:, 0] + C[:, 1])[:, None], 4, axis=1)
    charged[:, 2:] += C[:, 2:]
    rng = np.random.default_rng(seed)
    diff = {l: np.zeros((repeats, n)) for l in lams}
    for r in range(repeats):
        folds = np.array_split(rng.permutation(n), k)
        for i, te in enumerate(folds):
            tr = np.concatenate([f for j, f in enumerate(folds) if j != i])
            model, _ = tuned_fit(X[tr], Q[tr], charged[tr], lams, rng)
            Qhat, Chat = predict(model, X[te]), charged[tr].mean(0)
            for l in lams:
                best = int(np.argmax((Q[tr] - l * C[tr]).mean(0)))
                t = np.argmax(Qhat - l * Chat, axis=1)
                diff[l][r, te] = (Q[te, t] - l * charged[te, t]) - (Q[te, best] - l * C[te, best])
    out = {}
    for l in lams:
        per_q = diff[l].mean(0)
        d, lo, hi, p = paired_bootstrap(per_q, np.zeros(n))
        out[str(l)] = {"delta": float(d), "ci": [float(lo), float(hi)], "p": float(p)}
    order = sorted(out, key=lambda x: out[x]["p"])              # Holm step-down
    ok = True
    for i, l in enumerate(order):
        ok = ok and out[l]["p"] <= 0.05 / (len(order) - i)
        out[l]["significant_gain"] = bool(ok and out[l]["delta"] > 0)
    return out


def after_basic_analysis(items, fixed, retriever, llm, basic_k, analyzer, lams):
    X, Q, C = [], [], []
    for it in items:
        eps = [p.run(it.question, it.gold) for p in fixed]
        hits = retriever.search(it.question, basic_k)
        direct = llm.generate(P.answer_prompt(it.question, []), 32)
        basic = llm.generate(P.answer_prompt(it.question, hits), 32)
        X.append(features(it.question, hits, direct, basic, analyzer))
        Q.append([e.quality for e in eps])
        C.append([e.cost for e in eps])
    X, Q, C = np.array(X, float), np.array(Q, float), np.array(C, float)
    shuffled = X[np.random.default_rng(123).permutation(len(X))]
    return {"n_questions": len(items), "router": evaluate(X, Q, C, lams), "shuffled_control": evaluate(shuffled, Q, C, lams)}


def format_after_basic(res):
    lines = [f"ROUTE-AFTER-BASIC (cross-validated, {res['n_questions']} questions; reward minus best fixed tier)"]
    for l, r in res["router"].items():
        s = res["shuffled_control"][l]
        lines.append(f"  lambda={l}: {r['delta']:+.3f} [{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}] p={r['p']:.3f}"
                     f"{'  SIGNIFICANT after Holm' if r['significant_gain'] else ''}   | shuffled control {s['delta']:+.3f}")
    return "\n".join(lines)
