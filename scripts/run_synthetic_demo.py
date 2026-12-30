"""End-to-end sanity run on the SYNTHETIC world (plumbing check, not a research result).

    python scripts/run_synthetic_demo.py --out results_synthetic
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
from adaptive_rag.mock_env import build_world, MockRetriever, MockLLM
from adaptive_rag.pipeline import PipelineConfig
from adaptive_rag.methods import build_baselines, train_proposed
from adaptive_rag.evaluate import run_method, summarize, plot_pareto, pareto_front

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="results_synthetic")
ap.add_argument("--lams", type=float, nargs="+", default=[0.0, 0.25, 0.5, 1.0, 2.0])
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--seeds", type=int, default=3)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

passages, qas = build_world(n_questions=900, n_filler=1500, seed=0)
ret, llm = MockRetriever(passages), MockLLM()
train, val, test = qas[:500], qas[500:650], qas[650:]
base = PipelineConfig()

rows = {}
for name, pipe in build_baselines(ret, llm, base, train_items=train).items():
    rows[name] = summarize(run_method(pipe, test))
for lam in args.lams:
    per_seed = []
    for s in range(args.seeds):
        pipe, _ = train_proposed(ret, llm, base, lam, train, val, epochs=args.epochs, seed=s)
        per_seed.append(summarize(run_method(pipe, test)))
    rows[f"RL(lam={lam})"] = {k: (float(np.mean([r[k] for r in per_seed])) if k != "tier_mix" else per_seed[0][k])
                              for k in per_seed[0]}

print(f"{'method':26s}{'EM':>7s}{'F1':>7s}{'cost':>8s}{'agent':>7s}{'retr':>6s}{'rounds':>8s}")
for n, r in rows.items():
    print(f"{n:26s}{r['EM']:7.3f}{r['F1']:7.3f}{r['cost']:8.3f}{r['agent_calls']:7.2f}{r['retrieval_calls']:6.2f}{r['rounds']:8.2f}")
json.dump(rows, open(os.path.join(args.out, "summary.json"), "w"), indent=2)
pts = [(n, r["cost"], r["F1"]) for n, r in rows.items()]
plot_pareto(pts, os.path.join(args.out, "pareto.png"), "Synthetic sanity run (NOT a research result)")
print("Pareto-optimal:", pareto_front(pts))
