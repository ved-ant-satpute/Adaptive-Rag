"""Plumbing demo for the Nov-2026 extensions (SYNTHETIC world; NOT a research result):
  (1) one lambda-conditioned controller vs per-lambda controllers
  (2) stopping rules: heuristic vs RAG-on-a-Diet-style cap gate vs learned value-of-computation
  (3) sensitivity of method rankings to the cost model
    python scripts/run_extensions_demo.py --out results_extensions
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
from adaptive_rag.mock_env import build_world, MockRetriever, MockLLM
from adaptive_rag.pipeline import PipelineConfig
from adaptive_rag.cost import CostConfig
from adaptive_rag.methods import (train_conditioned, train_proposed, fit_voc, with_stop_rule,
                                  build_baselines)
from adaptive_rag.evaluate import summarize, run_method, ranking_under_cost_models
from adaptive_rag.voc import collect_voc_data, calibration_table

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="results_extensions")
ap.add_argument("--noise", type=float, default=0.25, help="mock judge flip probability")
ap.add_argument("--epochs", type=int, default=20)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

passages, qas = build_world(900, 1500, seed=0)
ret, llm = MockRetriever(passages), MockLLM(judge_noise=args.noise)
train, val, test = qas[:500], qas[500:650], qas[650:]
base = PipelineConfig()
grid = [0.0, 0.25, 0.5, 1.0, 2.0]
report = {}

print("== (1) one conditioned policy vs dedicated policies (reward = F1 - lam*cost) ==")
cond, _ = train_conditioned(ret, llm, base, grid, train, val, epochs=args.epochs)
report["conditioned_vs_dedicated"] = {}
for lam in [0.0, 0.25, 0.75, 1.5, 2.0]:                       # 0.75, 1.5 held out of the grid
    rc = summarize([cond.run(q.question, q.gold, lam=lam) for q in test], lam=lam)["reward"]
    ded, _ = train_proposed(ret, llm, base, lam, train, val, epochs=args.epochs)
    rd = summarize(run_method(ded, test), lam=lam)["reward"]
    held = "held-out" if lam in (0.75, 1.5) else "in-grid"
    print(f"lam={lam:<5} conditioned R={rc:.3f}  dedicated R={rd:.3f}  ({held})")
    report["conditioned_vs_dedicated"][lam] = {"conditioned": rc, "dedicated": rd}

print("\n== (2) stopping rules, same controller ==")
voc, _ = fit_voc(ret, llm, base, train[:300])
Xv, dqv, _ = collect_voc_data(ret, llm, val, base, seed=1)
print("VoC calibration (pred dQ, realised dQ, n):",
      [(round(a, 2), round(b, 2), n) for a, b, n in calibration_table(voc, Xv, dqv)])
report["stopping"] = {}
for lam in (0.0, 0.5, 2.0):
    for rule in ("heuristic", "cap_gate", "learned"):
        p = with_stop_rule(cond, rule, voc if rule == "learned" else None)
        s = summarize([p.run(q.question, q.gold, lam=lam) for q in test], lam=lam)
        print(f"lam={lam:<4} {rule:10s} F1={s['F1']:.3f} cost={s['cost']:.3f} R={s['reward']:.3f} rounds={s['rounds']:.2f}")
        report["stopping"][f"{lam}/{rule}"] = {k: s[k] for k in ("F1", "cost", "reward", "rounds")}

print("\n== (3) judge overhead check: stop-loop methods vs one-shot methods at lam=1 ==")
methods = build_baselines(ret, llm, base, train_items=train)
methods["conditioned+learned_stop"] = with_stop_rule(cond, "learned", voc)
eps = {}
for n, p in methods.items():
    eps[n] = [p.run(q.question, q.gold, lam=1.0) for q in test]
    s = summarize(eps[n], lam=1.0)
    print(f"{n:26s} F1={s['F1']:.3f} cost={s['cost']:.3f} agent_calls={s['agent_calls']:.2f} R={s['reward']:.3f}")

print("\n== (4) ranking stability across cost models (lam=1) ==")
cost_models = {
    "default_blend": base.cost,
    "tokens_only": CostConfig(weights={"agent": 0, "retrieval": 0, "tokens": 1, "latency": 0}),
    "calls_only": CostConfig(weights={"agent": .5, "retrieval": .5, "tokens": 0, "latency": 0}),
    "latency_only": CostConfig(weights={"agent": 0, "retrieval": 0, "tokens": 0, "latency": 1}),
}
table, taus = ranking_under_cost_models(eps, cost_models, lam=1.0)
for c, t in taus.items():
    best = max(table[c], key=table[c].get)
    print(f"{c:14s} Kendall tau vs default = {t:+.2f}   best method: {best}")
report["ranking_tau"], report["ranking_best"] = taus, {c: max(table[c], key=table[c].get) for c in table}
json.dump(report, open(os.path.join(args.out, "extensions_summary.json"), "w"), indent=2, default=float)
