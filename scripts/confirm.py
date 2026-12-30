#!/usr/bin/env python
"""Confirmation of the hybrid-retrieval gain on NEW questions. Everything below is fixed before the run:
router = the plain gain router (rule-based question features only), fitted on the ORIGINAL 600 questions;
lambda = 1.5 only; comparators = best fixed tier overall and per dataset, both chosen on the ORIGINAL questions;
CONFIRMED only if the 95% paired-bootstrap interval is above zero against BOTH. Cost scales = those of the original run."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from adaptive_rag import prompts as Pr
from adaptive_rag.cache import make_cache, CachedLLM, CachedRetriever
from adaptive_rag.data import load_hotpot_records, load_squad_records, parse_hotpot, parse_squad, build_corpus
from adaptive_rag.evaluate import paired_bootstrap
from adaptive_rag.methods import fixed_pipelines, build_gain_router
from adaptive_rag.pipeline import PipelineConfig
from adaptive_rag.tiers import TierConfig
from adaptive_rag.cost import CostConfig
from adaptive_rag.types import Tier

LAM = 1.5
SCALES = {"agent": 2.85, "retrieval": 2.05, "tokens": 2771.0, "latency": 3.32735}

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--backend", default="hf", choices=["hf", "mock"])
ap.add_argument("--llm", default="Qwen/Qwen2.5-3B-Instruct")
ap.add_argument("--n_hotpot", type=int, default=1000)
ap.add_argument("--n_squad", type=int, default=500)
ap.add_argument("--cache_path", default=None)
args = ap.parse_args()
os.environ["RAG_CLOSED_PROMPT"] = "evidence_only"
os.makedirs(args.out, exist_ok=True)
protocol = {"lambda": LAM, "router": "gain_router (complexity cues)", "development": "original 400 HotpotQA + 200 SQuAD",
            "new_questions": [args.n_hotpot, args.n_squad], "rule": "CI lower bound > 0 against global AND per-dataset fixed", "cost_scales": SCALES}
json.dump(protocol, open(os.path.join(args.out, "protocol.json"), "w"), indent=1)
print(json.dumps(protocol))


def parsed(records, fn):
    out = [fn(r) for r in records]
    return [i for i, _ in out], build_corpus([p for _, ps in out for p in ps])


def real_data():
    """Development = exactly the original sample; new = another draw from the same splits without any development question."""
    dh, ds = load_hotpot_records(400, 0), load_squad_records(200, 0)
    used = {r.get("id", r.get("_id")) for r in dh} | {r["id"] for r in ds}
    used_q = {r["question"].strip().lower() for r in dh + ds}
    fresh = lambda recs, n: [r for r in recs if r.get("id", r.get("_id")) not in used and r["question"].strip().lower() not in used_q][:n]
    nh = fresh(load_hotpot_records(args.n_hotpot + 800, 1), args.n_hotpot)
    ns = fresh(load_squad_records(args.n_squad + 500, 1), args.n_squad)
    def build(h, s):
        a = [parse_hotpot(r) for r in h] + [parse_squad(r) for r in s]
        return [i for i, _ in a], build_corpus([p for _, ps in a for p in ps])
    return build(dh, ds), build(nh, ns)


if args.backend == "mock":
    from adaptive_rag.mock_env import build_world, MockRetriever, MockLLM
    from adaptive_rag.data import QAItem
    passages, qas = build_world(500, 800, seed=0)
    items = [QAItem(q.question, q.gold, q.hops, [], str(i), "mock") for i, q in enumerate(qas)]
    dev, new = items[:120], items[120:240]
    llm_name, raw_llm = "mock", MockLLM(judge_noise=0.25)
    rets = [MockRetriever(passages)] * 2
else:
    from adaptive_rag.hf_backends import HFLLM, make_retriever
    (dev, c_dev), (new, c_new) = real_data()
    llm_name, raw_llm = args.llm, HFLLM(args.llm, load_in_4bit=False)
    rets = [make_retriever("hybrid", c, os.path.join(args.out, f"emb_{tag}_{len(c)}.npy")) for tag, c in (("dev", c_dev), ("new", c_new))]
assert args.backend == "mock" or len(new) == args.n_hotpot + args.n_squad, "could not draw enough new questions"
assert not {i.qid for i in dev} & {i.qid for i in new}, "development and new questions overlap"
print(f"development {len(dev)} questions, new {len(new)} questions")

cache = make_cache(os.path.join(args.out, "cache.jsonl"), args.cache_path)
llm = CachedLLM(raw_llm, cache, llm_name)
ret_dev, ret_new = (CachedRetriever(r, cache, tag) for r, tag in zip(rets, ("ret-hybrid", "ret-hybrid-confirm")))
base = PipelineConfig(budget=1.6, max_rounds=3, tiers=TierConfig(max_evidence=6, multi_min_steps=2))
if args.backend != "mock":
    base.cost = CostConfig(scales=dict(SCALES))


def run_fixed(items, ret, name):
    pipes = fixed_pipelines(ret, llm, base)
    Q, C, t0 = np.zeros((len(items), 4)), np.zeros((len(items), 4)), time.time()
    for i, it in enumerate(items):
        for t in range(len(Tier)):
            e = pipes[t].run(it.question, it.gold)
            Q[i, t], C[i, t] = e.quality, e.cost
        if i % 100 == 0:
            print(f"  {name} {i}/{len(items)}  {time.time() - t0:.0f}s", flush=True)
    return Q - LAM * C


# 1) everything is chosen on the development questions and written down BEFORE any new question is answered
R_dev = run_fixed(dev, ret_dev, "development")
router = build_gain_router(ret_dev, llm, base, dev)
src_dev = np.array([i.source for i in dev])
chosen = {"global": int(R_dev.mean(0).argmax()), **{str(g): int(R_dev[src_dev == g].mean(0).argmax()) for g in np.unique(src_dev)}}
json.dump({k: Tier(v).name for k, v in chosen.items()}, open(os.path.join(args.out, "chosen_on_development.json"), "w"), indent=1)
print("chosen on development:", {k: Tier(v).name for k, v in chosen.items()})

# 2) one evaluation on the new questions
router.retriever = ret_new
R_new = run_fixed(new, ret_new, "new")
rr, tiers = [], []
for it in new:
    e = router.run(it.question, it.gold, lam=LAM)
    rr.append(e.quality - LAM * e.cost)
    tiers.append(e.trace[0]["tier"])
rr, src = np.array(rr), np.array([i.source for i in new])
i = np.arange(len(new))
comparators = {"global_fixed": R_new[:, chosen["global"]], "per_dataset_fixed": R_new[i, np.array([chosen[g] for g in src])]}
result = {"n": len(new), "router_reward": float(rr.mean()), "tiers_used": {t: tiers.count(t) for t in sorted(set(tiers))}}
for name, base_r in comparators.items():
    d, lo, hi, p = paired_bootstrap(rr, base_r, n_boot=10000)
    result[name] = {"reward": float(base_r.mean()), "difference": float(d), "ci": [float(lo), float(hi)], "p": float(p),
                    "by_dataset": {str(g): float((rr - base_r)[src == g].mean()) for g in np.unique(src)}}
result["CONFIRMED"] = bool(all(result[k]["ci"][0] > 0 for k in comparators))
json.dump(result, open(os.path.join(args.out, "confirm.json"), "w"), indent=1)
json.dump([{"qid": it.qid, "source": it.source, "tier": t, "router": float(a), "fixed": [float(v) for v in f]}
           for it, t, a, f in zip(new, tiers, rr, R_new)], open(os.path.join(args.out, "per_question.json"), "w"))
text = "\n".join([f"CONFIRMATION on {len(new)} new questions, lambda={LAM}: router reward {rr.mean():.3f}; tiers {result['tiers_used']}"] +
                 [f"  vs {k}: {result[k]['difference']:+.3f} [{result[k]['ci'][0]:+.3f},{result[k]['ci'][1]:+.3f}]  by dataset " +
                  " ".join(f"{g}:{v:+.3f}" for g, v in result[k]["by_dataset"].items()) for k in comparators] +
                 ["RESULT: " + ("CONFIRMED" if result["CONFIRMED"] else "NOT CONFIRMED")])
open(os.path.join(args.out, "confirm.txt"), "w").write(text + "\n")
print(text)
