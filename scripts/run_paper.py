"""Paper-grade experiment driver: several seeds, every lambda, paired significance tests, ablations, LaTeX tables.

  python scripts/run_paper.py --out /content/drive/MyDrive/rag_paper --seeds 0 1 2 --ablate

Per seed it (1) re-splits the benchmark, (2) runs the fixed-tier / heuristic / Adaptive-RAG-style baselines,
(3) trains the lambda-conditioned controller (reward-optimal warm start + REINFORCE) and, with --ablate, its
ablations, (4) evaluates every method at every lambda on the HELD-OUT test split. Per-seed results are written to
<out>/seed_<s>.json so a Colab disconnect loses at most one seed (delete the files after changing the code).

Outputs in <out>: paper_results.json, tables.tex (booktabs), pareto.png, summary.txt.

Claims are only made against a baseline chosen on the VALIDATION split ("best fixed tier at that lambda"),
never on test, and every comparison is a paired bootstrap over unique test
questions (a question tested in several seeds is averaged first).
"""
from math import erfc
import argparse, json, os, shutil, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from adaptive_rag.cache import DiskCache, CachedLLM, CachedRetriever, make_cache
from adaptive_rag.data import QAItem, build_mixed_benchmark, split_items
from adaptive_rag.pipeline import PipelineConfig
from adaptive_rag.tiers import TierConfig
from adaptive_rag.cost import CostConfig
from adaptive_rag.methods import (build_baselines, fixed_pipelines, calibrate_cost_config, train_conditioned, build_ladder, build_mlp_router, build_gain_router, _cfg)
from adaptive_rag.embedding import QueryEmbedder
from adaptive_rag import prompts as Pr
from adaptive_rag.types import Tier
from adaptive_rag.evaluate import run_method, paired_bootstrap, average_by_question, plot_pareto, pareto_front, bootstrap_ci

ap = argparse.ArgumentParser()
ap.add_argument("--backend", choices=["hf", "mock"], default="hf")
ap.add_argument("--out", default="results_paper")
ap.add_argument("--llm", default="Qwen/Qwen2.5-3B-Instruct")
ap.add_argument("--load_4bit", action="store_true")
ap.add_argument("--n_hotpot", type=int, default=400)
ap.add_argument("--n_squad", type=int, default=200)
ap.add_argument("--n_musique", type=int, default=0)
ap.add_argument("--n_wiki2", type=int, default=0, help="2WikiMultihopQA questions (HF kamelliao/2wikimultihopqa or --wiki2_path)")
ap.add_argument("--wiki2_path", default=None, help="official 2WikiMultihopQA dev.json")
ap.add_argument("--hotpot_path", default=None, help="official HotpotQA-format JSON (also works for the original 2WikiMultihopQA dev.json)")
ap.add_argument("--musique_path", default=None, help="official musique_ans_v1.0_dev.jsonl")
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--train_lams", type=float, nargs="+", default=[0.0, 0.25, 0.5, 1.0, 2.0])
ap.add_argument("--eval_lams", type=float, nargs="+", default=[0.0, 0.25, 0.75, 1.5, 2.0])
ap.add_argument("--stop_rule", choices=["stability", "heuristic", "cap_gate"], default="stability")
ap.add_argument("--multi_min_steps", type=int, default=2)
ap.add_argument("--no_warm_start", action="store_true", help="ablation: zero-initialised REINFORCE only")
ap.add_argument("--ablate", action="store_true", help="also train/evaluate the ablated controllers (3x more training)")
ap.add_argument("--cache_path", default=None, help="shared LLM/retriever cache file (e.g. on Drive); default <out>/cache.jsonl")
ap.add_argument("--time_budget_min", type=float, default=0, help="stop cleanly after this many minutes (exit code 3); re-run to continue")
ap.add_argument("--retriever", choices=["contriever", "bge", "e5", "hybrid"], default="contriever", help="dense retriever preset (bge/e5/hybrid untested on real data)")
ap.add_argument("--tau", type=float, default=0.25, help="Boltzmann temperature of the soft warm-start targets")
ap.add_argument("--ceiling", action="store_true", help="also run the cross-validated predictability-ceiling analysis on ALL questions of this setting")
ap.add_argument("--thresholds", action="store_true", help="simple stop/escalate threshold rules (needs --ceiling)")
ap.add_argument("--within", action="store_true", help="ceiling vs best fixed tier per dataset, feature costs charged (needs --ceiling)")
ap.add_argument("--after_basic", action="store_true", help="route after seeing the Basic-RAG answer (needs --ceiling)")
ap.add_argument("--core", action="store_true", help="time saver: skip the variants that lost in every earlier run (probe-based routers, ladder3, xrouter_style, judge stop loop, *_emb variants); re-run without --core later to add them")
ap.add_argument("--quick", action="store_true")
ap.add_argument("--closed_prompt", choices=list(Pr.CLOSED_PROMPTS), default=None, help="wording of the no-evidence answer prompt (default: env RAG_CLOSED_PROMPT, else evidence_only)")
ap.add_argument("--force", action="store_true")
args = ap.parse_args()
if args.closed_prompt:
    os.environ["RAG_CLOSED_PROMPT"] = args.closed_prompt
args.closed_prompt = Pr.closed_prompt_name()
if args.after_basic and not args.ceiling:
    sys.exit("--after_basic needs --ceiling")


def check_saved(d, path):
    """Never mix results from another prompt, or from before question IDs were saved."""
    if d.get("closed_prompt") != args.closed_prompt or "qid_test" not in d:
        sys.exit(f"{path} was made with a different prompt or older code. Use a new --out folder.")
os.makedirs(args.out, exist_ok=True)
t0 = time.time()

# ------------------------------------------------------------------ setup (data/backends built once, split per seed)
if args.backend == "mock":
    from adaptive_rag.mock_env import build_world, MockRetriever, MockLLM
    passages, qas = build_world(500, 800, seed=0)
    items = [QAItem(q.question, q.gold, q.hops, [], str(i), "mock") for i, q in enumerate(qas)]
    raw_ret, raw_llm, llm_name = MockRetriever(passages), MockLLM(judge_noise=0.25), "mock"
else:
    from adaptive_rag.hf_backends import HFLLM, make_retriever
    n_h, n_s, n_m = (60, 30, min(args.n_musique, 30)) if args.quick else (args.n_hotpot, args.n_squad, args.n_musique)
    items, corpus = build_mixed_benchmark(n_h, n_s, 0, args.hotpot_path, n_m, args.musique_path, 0 if args.quick else args.n_wiki2, args.wiki2_path)
    print(f"benchmark: {len(items)} questions, corpus of {len(corpus)} passages; sources:",
          {s: sum(i.source == s for i in items) for s in sorted({i.source for i in items})})
    raw_ret = make_retriever(args.retriever, corpus, os.path.join(args.out, f"emb_{len(corpus)}.npy" if args.retriever in ("contriever", "hybrid") else f"emb_{args.retriever}_{len(corpus)}.npy"))
    raw_llm, llm_name = HFLLM(args.llm, load_in_4bit=args.load_4bit), args.llm
cache = make_cache(os.path.join(args.out, "cache.jsonl"), args.cache_path)
ret, llm = CachedRetriever(raw_ret, cache, "ret" if getattr(args, "retriever", "contriever") == "contriever" else f"ret-{args.retriever}"), CachedLLM(raw_llm, cache, llm_name)
base = PipelineConfig(budget=1.6, max_rounds=3, stop_rule=args.stop_rule,
                      tiers=TierConfig(max_evidence=6, multi_min_steps=args.multi_min_steps))

# one cost calibration for ALL seeds (calibrated on seed-0 train only) so costs are comparable across seeds
cc_path = os.path.join(args.out, "cost_config.json")
tr0, _, _ = split_items(items, seed=args.seeds[0])
if args.quick:
    tr0 = tr0[:40]
if os.path.exists(cc_path) and not args.force:
    base.cost = CostConfig(**json.load(open(cc_path)))
else:
    base.cost = calibrate_cost_config(ret, llm, base, tr0, n=min(20, len(tr0)), health_check=(args.backend != "mock"))
    json.dump({"weights": base.cost.weights, "scales": base.cost.scales}, open(cc_path, "w"))
print("cost scales:", {k: round(v, 3) for k, v in base.cost.scales.items()})

LAMS = list(args.eval_lams)
TIERS = ["fixed_direct", "fixed_basic", "fixed_moderate", "fixed_multi"]


def qc(eps):
    return {"q": [float(e.quality) for e in eps], "c": [float(e.cost) for e in eps],
            "rounds": [int(e.rounds) for e in eps],
            "raw": [[float(e.cost_raw.get("agent_calls", 0)), float(e.cost_raw.get("retrieval_calls", 0)),
                     float(e.cost_raw.get("tokens", 0)), float(e.cost_raw.get("latency_s", e.cost_raw.get("latency", 0.0)))] for e in eps],
            "recall": [e.evidence_recall for e in eps],
            "mix": [[r["tier"] for r in e.trace] for e in eps]}


def check_budget():
    if args.time_budget_min and (time.time() - t0) / 60 > args.time_budget_min:
        print(f"\n[time budget of {args.time_budget_min:.0f} min reached - progress is saved; re-run the same command to continue]")
        sys.exit(3)


def deployed_within():
    """Every deployed router against the best fixed tier PER DATASET, that tier being chosen on validation (per seed and lambda)."""
    rows, ids, src = {}, [], []
    methods = [m for m in seed_res[0]["test"] if not m.startswith("fixed_")]
    fixed = [f"fixed_{t}" for t in ("direct", "basic", "moderate", "multi")]
    for s, r in zip(args.seeds, seed_res):
        va = split_items(items, seed=s)[1]
        if args.quick:
            va = va[:20]
        vs, ts = np.array([i.source for i in va]), np.array(r["source_test"])
        ids += r["qid_test"]
        src += r["source_test"]
        for lam in LAMS:
            V = np.stack([arr(r, "val", m, lam, "q") - lam * arr(r, "val", m, lam, "c") for m in fixed], 1)
            T = np.stack([arr(r, "test", m, lam, "q") - lam * arr(r, "test", m, lam, "c") for m in fixed], 1)
            rule = np.zeros(len(ts))
            for g in np.unique(ts):
                rule[ts == g] = T[ts == g, int(V[vs == g].mean(0).argmax() if (vs == g).any() else V.mean(0).argmax())]
            for m in methods:
                rows.setdefault((lam, m), []).extend(arr(r, "test", m, lam, "q") - lam * arr(r, "test", m, lam, "c") - rule)
    _, first = np.unique(ids, return_index=True)
    usrc = np.array(src)[first]
    out = {}
    for (lam, m), d in rows.items():
        w = average_by_question(ids, d)
        d_, lo, hi, p = paired_bootstrap(w, np.zeros_like(w))
        se = w.std(ddof=1) / np.sqrt(len(w))
        out.setdefault(str(lam), {})[m] = {"delta": float(d_), "ci": [float(lo), float(hi)], "p": float(erfc(abs(w.mean()) / se / np.sqrt(2))) if se > 0 else 1.0,
                                           "by_dataset": {str(g): float(w[usrc == g].mean()) for g in np.unique(usrc)}}
    every = sorted((r for d in out.values() for r in d.values()), key=lambda r: r["p"])
    ok = True
    for i, r in enumerate(every):
        ok = ok and r["p"] <= 0.05 / (len(every) - i)
        r["significant_gain"] = bool(ok and r["delta"] > 0)
    json.dump(out, open(os.path.join(args.out, "deployed_within.json"), "w"), indent=1)
    lines = [f"DEPLOYED ROUTERS vs PER-DATASET RULE ({len(set(ids))} unique test questions; Holm over {len(every)} comparisons)"]
    for lam, d in out.items():
        lines.append(f"--- lambda={lam}")
        for m, r in sorted(d.items(), key=lambda kv: -kv[1]["delta"]):
            lines.append(f"   {m:28s} {r['delta']:+.3f} [{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}]{'  SIGNIFICANT' if r['significant_gain'] else ''}  "
                         + " ".join(f"{g}:{v:+.3f}" for g, v in r["by_dataset"].items()))
    return "\n".join(lines)


def run_seed(seed):
    path = os.path.join(args.out, f"seed_{seed}.json")
    ppath = os.path.join(args.out, f"seed_{seed}.partial.json")
    if os.path.exists(path) and not args.force:
        old = json.load(open(path))
        check_saved(old, path)
        if (old.get("core") and not args.core) or (args.ablate and not old.get("ablate")):
            shutil.copy(path, ppath)                 # a finished --core / no-ablation seed: continue it with the skipped variants
            os.remove(path)
            print(f"seed {seed}: reopening {path} to add the variants skipped earlier (--core / --ablate)")
        else:
            print(f"seed {seed}: loaded {path}")
            return old
    t1 = time.time()
    tr, va, te = split_items(items, seed=seed)
    if args.quick:
        tr, va, te = tr[:40], va[:20], te[:40]
    print(f"\n=== seed {seed}: train={len(tr)} val={len(va)} test={len(te)} ===")
    if os.path.exists(ppath) and not args.force:         # resume: every baseline / variant is checkpointed separately
        res = json.load(open(ppath))
        check_saved(res, ppath)
        print(f"  resuming seed {seed}: already done = {res.get('done', [])}")
    else:
        res = {"seed": seed, "n_test": len(te), "test": {}, "val": {}, "hops_test": [int(i.hops) for i in te],
               "source_test": [i.source for i in te], "done": [],
               "closed_prompt": args.closed_prompt, "qid_test": [f"{i.source}:{i.qid or i.question}" for i in te]}
    done = res.setdefault("done", [])

    def checkpoint(tag):
        done.append(tag)
        json.dump(res, open(ppath + ".tmp", "w")); os.replace(ppath + ".tmp", ppath)
        cache.sync() if hasattr(cache, "sync") else None
        check_budget()

    baselines = build_baselines(ret, llm, base, train_items=tr)
    for name, p in baselines.items():
        if f"base:{name}" in done or (args.core and name == "heuristic_with_stop_loop"):
            continue
        lam_dep = name == "heuristic_with_stop_loop"
        for split_name, split in (("test", te), ("val", va)):
            if split_name == "val" and name not in TIERS:
                continue
            res[split_name].setdefault(name, {})
            for lam in (LAMS if lam_dep else [None]):
                res[split_name][name]["any" if lam is None else str(lam)] = qc(run_method(p, split, lam=1.0 if lam is None else lam))
        print(f"  baseline {name} done ({time.time()-t1:.0f}s)")
        checkpoint(f"base:{name}")
    for lname, rungs in (("ladder", (Tier.DIRECT, Tier.BASIC)), ("ladder3", (Tier.DIRECT, Tier.BASIC, Tier.MULTI))):
        if f"var:{lname}" in done or (args.core and lname == "ladder3"):
            continue
        lp = build_ladder(ret, llm, base, tr, va, LAMS, rungs=rungs)
        res["test"][lname] = {str(l): qc(run_method(lp, te, lam=l)) for l in LAMS}
        print(f"  {lname} done ({time.time()-t1:.0f}s)")
        checkpoint(f"var:{lname}")
    for vname, kw_g in (("gain_router", {}), ("gain_router_emb", {"emb": True}), ("gain_router_probe", {"probe": True}), ("gain_router_all", {"emb": True, "probe": True}), ("gain_router_hidden", {"hidden": True})):
        if f"var:{vname}" in done or (args.core and vname in ("gain_router_probe", "gain_router_all")):
            continue
        emb_g = QueryEmbedder(raw_ret.embed_queries).fit([it.question for it in tr]) if kw_g.get("emb") else None
        gp = build_gain_router(ret, llm, base, tr, embedder=emb_g, probe_first=bool(kw_g.get("probe")), stop_rule=args.stop_rule, hidden=bool(kw_g.get("hidden")))
        res["test"][vname] = {str(l): qc(run_method(gp, te, lam=l)) for l in LAMS}
        print(f"  {vname} done ({time.time()-t1:.0f}s)")
        checkpoint(f"var:{vname}")
    for vname, kind in (("proposed_emb", "emb"), ("proposed_mlp", "mlp"), ("proposed_emb_mlp", "emb_mlp")):
        if f"var:{vname}" in done or (args.core and vname in ("proposed_emb", "proposed_emb_mlp")):
            continue
        emb = QueryEmbedder(raw_ret.embed_queries).fit([it.question for it in tr]) if "emb" in kind else None
        if "mlp" in kind:
            pipe = build_mlp_router(ret, llm, base, args.train_lams, tr, stop_rule=args.stop_rule, tau=args.tau, embedder=emb, seed=seed)
        else:
            pipe, _h = train_conditioned(ret, llm, base, args.train_lams, tr, va, epochs=args.epochs, seed=seed, stop_rule=args.stop_rule,
                                         embedder=emb, tau=args.tau, warm_start=not args.no_warm_start)
        res["test"][vname] = {str(l): qc(run_method(pipe, te, lam=l)) for l in LAMS}
        print(f"  {vname} done ({time.time()-t1:.0f}s)")
        checkpoint(f"var:{vname}")
    variants = {"proposed": dict()} if args.core else {"proposed": dict(), "xrouter_style": dict(probe_first=True, single_shot=True)}
    if args.ablate:
        variants.update({"abl_no_complexity": dict(mask_complexity=True),
                         "abl_no_stop_loop": dict(base=_cfg(base, use_stop_loop=False)),
                         "abl_no_filter": dict(base=_cfg(base, use_llm_filter=False)),
                         "abl_no_warm_start": dict(warm_start=False),
                         "abl_hard_labels": dict(tau=0.01)})
    for vname, kw in variants.items():
        if f"var:{vname}" in done:
            continue
        kw = dict(kw)
        b = kw.pop("base", base)
        kw.setdefault("warm_start", not args.no_warm_start)
        kw.setdefault("tau", args.tau)
        pipe, hist = train_conditioned(ret, llm, b, args.train_lams, tr, va, epochs=args.epochs, seed=seed,
                                       verbose=(vname == "proposed"), stop_rule=args.stop_rule, **kw)
        res["test"][vname] = {str(l): qc(run_method(pipe, te, lam=l)) for l in LAMS}
        res.setdefault("train_history", {})[vname] = [{k: float(v) for k, v in h.items()} for h in hist]
        print(f"  {vname} done ({time.time()-t1:.0f}s)")
        checkpoint(f"var:{vname}")
    res["core"] = bool(args.core and res.get("core", True))
    res["ablate"] = bool(args.ablate or res.get("ablate"))
    json.dump(res, open(path, "w"))
    if os.path.exists(ppath):
        os.remove(ppath)
    return res


seed_res = [run_seed(s) for s in args.seeds]

# ------------------------------------------------------------------ aggregation
def arr(res, split, method, lam, key):
    d = res[split][method]
    return np.array(d["any"][key] if "any" in d else d[str(lam)][key])


methods = list(seed_res[0]["test"].keys())
agg, paired = {}, {}
for lam in LAMS:
    for m in methods:
        per_seed = []
        for r in seed_res:
            q, c = arr(r, "test", m, lam, "q"), arr(r, "test", m, lam, "c")
            per_seed.append((q.mean(), c.mean(), (q - lam * c).mean()))
        ps = np.array(per_seed)
        agg.setdefault(str(lam), {})[m] = {"F1": ps[:, 0].mean(), "F1_sd": ps[:, 0].std(), "cost": ps[:, 1].mean(),
                                           "cost_sd": ps[:, 1].std(), "reward": ps[:, 2].mean(), "reward_sd": ps[:, 2].std()}
        rec = [x for r in seed_res for x in arr(r, "test", m, lam, "recall") if x is not None]
        agg[str(lam)][m]["evidence_recall"] = float(np.mean(rec)) if rec else None
    # best fixed tier chosen on VALIDATION per seed; oracle = per-query best fixed tier (upper bound, not a method)
    diffs = {m: [] for m in methods if m not in TIERS}
    orc, bf = [], []
    for r in seed_res:
        v = [(arr(r, "val", t, lam, "q") - lam * arr(r, "val", t, lam, "c")).mean() for t in TIERS]
        bt = TIERS[int(np.argmax(v))]
        ref = arr(r, "test", bt, lam, "q") - lam * arr(r, "test", bt, lam, "c")
        bf.append(ref)
        orc.append(np.max([arr(r, "test", t, lam, "q") - lam * arr(r, "test", t, lam, "c") for t in TIERS], axis=0))
        for m in diffs:
            diffs[m].append(arr(r, "test", m, lam, "q") - lam * arr(r, "test", m, lam, "c"))
    bf_all = np.concatenate(bf)
    ids = [i for r in seed_res for i in r["qid_test"]]
    paired[str(lam)] = {"oracle_headroom": float(np.concatenate(orc).mean() - bf_all.mean()),
                        "best_fixed_reward": float(bf_all.mean()),
                    "n_rows": len(ids), "n_questions": len(set(ids))}
    for m in diffs:
        per_q = average_by_question(ids, np.concatenate(diffs[m]) - bf_all)     # one value per unique question
        d, lo, hi, p = paired_bootstrap(per_q, np.zeros_like(per_q))
        paired[str(lam)][m] = {"delta": d, "ci_lo": lo, "ci_hi": hi, "p": p}

# hop-level breakdown of the proposed method vs best fixed
hop_rows = {}
if "proposed" in methods:
    lam = LAMS[len(LAMS) // 2]
    for h in sorted({h for r in seed_res for h in r["hops_test"]}):
        qs, cs, qf, cf = [], [], [], []
        for r in seed_res:
            idx = np.array([x == h for x in r["hops_test"]])
            qs.append(arr(r, "test", "proposed", lam, "q")[idx]); cs.append(arr(r, "test", "proposed", lam, "c")[idx])
            qf.append(arr(r, "test", "fixed_multi", lam, "q")[idx]); cf.append(arr(r, "test", "fixed_multi", lam, "c")[idx])
        hop_rows[str(h)] = {"lam": lam, "n": int(sum(len(x) for x in qs)),
                            "proposed_F1": float(np.concatenate(qs).mean()), "proposed_cost": float(np.concatenate(cs).mean()),
                            "multi_F1": float(np.concatenate(qf).mean()), "multi_cost": float(np.concatenate(cf).mean())}

def kendall(a, b):
    n, s = len(a), 0
    for i in range(n):
        for j in range(i + 1, n):
            s += np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
    return float(s / (n * (n - 1) / 2)) if n > 1 else float("nan")


rq4 = {}
try:
    W0 = base.cost.weights
    models = {"default": W0, "calls_only": {"agent": 1, "retrieval": 1, "tokens": 0, "latency": 0},
              "tokens_only": {"agent": 0, "retrieval": 0, "tokens": 1, "latency": 0},
              "latency_only": {"agent": 0, "retrieval": 0, "tokens": 0, "latency": 1}}
    keys = ["agent", "retrieval", "tokens", "latency"]
    sc = np.array([base.cost.scales[k] for k in keys])

    def raw_all(m, lam):
        return np.concatenate([arr(r, "test", m, lam, "raw") for r in seed_res]), np.concatenate([arr(r, "test", m, lam, "q") for r in seed_res])

    mid_l = LAMS[len(LAMS) // 2]
    for lam in (LAMS[1], mid_l, LAMS[-2]):
        rew = {}
        for mn, w in models.items():
            wv = np.array([w.get(k, 0.0) for k in keys], dtype=float)
            ref = (raw_all("fixed_multi", lam)[0] / sc * wv).sum(1).mean()          # 1 cost unit = mean cost of a fixed Multi run, per model
            rew[mn] = {}
            for m in methods:
                raw, q = raw_all(m, lam)
                rew[mn][m] = float((q - lam * (raw / sc * wv).sum(1) / max(ref, 1e-9)).mean())
        rank = {mn: [rew[mn][m] for m in methods] for mn in models}
        rq4[str(lam)] = {"rewards": rew, "kendall_vs_default": {mn: kendall(rank["default"], rank[mn]) for mn in models if mn != "default"},
                         "best_method": {mn: max(rew[mn], key=rew[mn].get) for mn in models}}
except Exception as ex:   # old seed files without raw costs, or a different cost-config layout
    rq4 = {"skipped": repr(ex)}

by_source = {}
try:
    lam_s = LAMS[len(LAMS) // 2]
    srcs = sorted({s for r in seed_res for s in r["source_test"]})
    show = [m for m in ("fixed_direct", "fixed_basic", "fixed_moderate", "fixed_multi", "proposed", "gain_router", "gain_router_emb", "adaptive_rag_style") if m in methods]
    for s_ in srcs:
        rows = {}
        for m in show:
            rr = []
            for r in seed_res:
                idx = np.array([x == s_ for x in r["source_test"]])
                rr.append((arr(r, "test", m, lam_s, "q")[idx] - lam_s * arr(r, "test", m, lam_s, "c")[idx]))
            rows[m] = float(np.concatenate(rr).mean())
        orc = np.concatenate([np.max([(arr(r, "test", t, lam_s, "q") - lam_s * arr(r, "test", t, lam_s, "c"))[np.array([x == s_ for x in r["source_test"]])] for t in TIERS], axis=0) for r in seed_res]).mean()
        by_source[s_] = {"lam": lam_s, "n": int(sum(sum(x == s_ for x in r["source_test"]) for r in seed_res)), "reward": rows, "oracle": float(orc),
                         "best_fixed": max(rows[m] for m in show if m.startswith("fixed"))}
except Exception as ex:
    by_source = {"skipped": repr(ex)}
json.dump({"args": vars(args), "aggregate": agg, "paired_vs_best_fixed": paired, "by_hops": hop_rows, "by_source": by_source, "rq4_cost_model_sensitivity": rq4},
          open(os.path.join(args.out, "paper_results.json"), "w"), indent=2, default=float)

# ------------------------------------------------------------------ tables / figure / summary
def esc(s):
    return s.replace("_", r"\_")


def pm(m, sd, nd=3):
    return f"{m:.{nd}f}" + (f"$\\pm${sd:.{nd}f}" if len(seed_res) > 1 else "")


tex = []
tex.append(f"% Table 1: reward (F1 - lambda*cost) at each lambda, mean +- sd over {len(seed_res)} seeds; bold = best per column\n")
tex.append("\\begin{table}[t]\\centering\\small\\begin{tabular}{l" + "c" * len(LAMS) + "}\\toprule")
tex.append("Method & " + " & ".join(f"$\\lambda$={l}" for l in LAMS) + " \\\\ \\midrule")
best = {l: max(agg[str(l)][m]["reward"] for m in methods) for l in LAMS}
for m in methods:
    cells = []
    for l in LAMS:
        a = agg[str(l)][m]
        c = pm(a["reward"], a["reward_sd"])
        cells.append(f"\\textbf{{{c}}}" if abs(a["reward"] - best[l]) < 1e-12 else c)
    tex.append(esc(m) + " & " + " & ".join(cells) + " \\\\")
tex.append("\\bottomrule\\end{tabular}\\caption{Test reward $F_1-\\lambda\\cdot$Cost (higher is better), mean$\\pm$sd over seeds.}\\label{tab:reward}\\end{table}\n")
mid = str(LAMS[len(LAMS) // 2])
tex.append(f"% Table 2: quality and cost at lambda={mid}")
tex.append("\\begin{table}[t]\\centering\\small\\begin{tabular}{lccc}\\toprule Method & F1 & Cost & Reward \\\\ \\midrule")
for m in methods:
    a = agg[mid][m]
    tex.append(f"{esc(m)} & {pm(a['F1'], a['F1_sd'])} & {pm(a['cost'], a['cost_sd'])} & {pm(a['reward'], a['reward_sd'])} \\\\")
tex.append(f"\\bottomrule\\end{{tabular}}\\caption{{Quality--cost at $\\lambda={mid}$.}}\\label{{tab:main}}\\end{{table}}\n")
tex.append("% Table 3: paired difference to the best FIXED tier (chosen on validation); CI = 95% paired bootstrap over test queries")
tex.append("\\begin{table}[t]\\centering\\small\\begin{tabular}{l" + "c" * len(LAMS) + "}\\toprule")
tex.append("Method & " + " & ".join(f"$\\lambda$={l}" for l in LAMS) + " \\\\ \\midrule")
for m in [x for x in methods if x not in TIERS]:
    cells = []
    for l in LAMS:
        p = paired[str(l)][m]
        star = "$^{*}$" if p["ci_lo"] > 0 else ("$^{\\dagger}$" if p["ci_hi"] < 0 else "")
        cells.append(f"{p['delta']:+.3f}{star}")
    tex.append(esc(m) + " & " + " & ".join(cells) + " \\\\")
tex.append("\\midrule Oracle headroom & " + " & ".join(f"{paired[str(l)]['oracle_headroom']:+.3f}" for l in LAMS) + " \\\\")
tex.append("\\bottomrule\\end{tabular}\\caption{Reward difference to the best fixed tier. $^*$ CI above 0, $^\\dagger$ CI below 0. Oracle headroom is the gain of a perfect per-query router (upper bound).}\\label{tab:paired}\\end{table}")
open(os.path.join(args.out, "tables.tex"), "w").write("\n".join(tex))

pts = []
for m in methods:
    for l in LAMS:
        a = agg[str(l)][m]
        if m in TIERS or m in ("heuristic_routing", "adaptive_rag_style"):
            if l == LAMS[0]:
                pts.append((m, a["cost"], a["F1"]))
        else:
            pts.append((f"{m}(l={l})", a["cost"], a["F1"]))
plot_pareto(pts, os.path.join(args.out, "pareto.png"), "Quality-cost trade-off (test, mean over seeds)")

lines = [f"closed_prompt={args.closed_prompt}  unique test questions={paired[str(LAMS[0])]['n_questions']} of {paired[str(LAMS[0])]['n_rows']} rows",
         f"seeds={args.seeds}  n_test/seed={[r['n_test'] for r in seed_res]}  llm={llm_name}  finished in {time.time()-t0:.0f}s",
         "Pareto-optimal: " + ", ".join(pareto_front(pts)), ""]
for l in LAMS:
    lines.append(f"--- lambda={l}: oracle headroom over best fixed = {paired[str(l)]['oracle_headroom']:+.3f} ---")
    for m in methods:
        a = agg[str(l)][m]
        p = paired[str(l)].get(m)
        sig = f"  vs best fixed: {p['delta']:+.3f} [{p['ci_lo']:+.3f},{p['ci_hi']:+.3f}] p={p['p']:.3f}" if p else ""
        lines.append(f"  {m:22s} F1={a['F1']:.3f} cost={a['cost']:.3f} reward={a['reward']:.3f}{sig}")
if hop_rows:
    lines.append("\nby hops (proposed vs fixed_multi):")
    for h, r in hop_rows.items():
        lines.append(f"  hops={h} n={r['n']}: proposed F1={r['proposed_F1']:.3f} cost={r['proposed_cost']:.3f} | multi F1={r['multi_F1']:.3f} cost={r['multi_cost']:.3f}")
if by_source and "skipped" not in by_source:
    lines.append("\nBY DATASET (mean reward at lambda=%g; oracle = per-query best fixed tier, an upper bound):" % list(by_source.values())[0]["lam"])
    for s_, d in by_source.items():
        lines.append(f"  {s_:10s} n={d['n']:5d} best fixed {d['best_fixed']:.3f} | oracle {d['oracle']:.3f} | " + " ".join(f"{m}={v:.3f}" for m, v in d["reward"].items() if not m.startswith("fixed")))
if rq4 and "skipped" not in rq4:
    lines.append("\nRQ4 - does the ranking of methods depend on how cost is measured? (Kendall tau of the method ranking vs the default cost model; 1 = same ranking)")
    for lam, d in rq4.items():
        lines.append(f"  lambda={lam}: tau vs default: " + ", ".join(f"{k}={v:+.2f}" for k, v in d["kendall_vs_default"].items())
                     + " | best method: " + ", ".join(f"{k}={v}" for k, v in d["best_method"].items()))
if args.ceiling:
    from adaptive_rag.ceiling import ceiling_analysis, format_ceiling
    from adaptive_rag.complexity import QueryComplexityAnalyzer
    from adaptive_rag.controllers import FixedController
    from adaptive_rag.pipeline import AdaptivePipeline
    cfx = fixed_pipelines(ret, llm, base)
    def hidden_fn(q):
        return llm.hidden(Pr.answer_prompt(q, [])).vec
    hidden_fn.full = lambda q: llm.hidden(Pr.answer_prompt(q, []))
    cres = ceiling_analysis(items, [cfx[t] for t in range(len(Tier))], QueryComplexityAnalyzer(), raw_ret.embed_queries,
                            AdaptivePipeline(ret, llm, FixedController(Tier.BASIC), base), LAMS, n_boot=1000,
                            hidden_fn=hidden_fn, cost_cfg=base.cost if args.within else None)
    json.dump(cres, open(os.path.join(args.out, "ceiling_within.json" if args.within else "ceiling.json"), "w"), indent=1)
    if args.within:
        from adaptive_rag.ceiling import format_within
        text = format_within(cres) + "\n\n" + deployed_within()
        open(os.path.join(args.out, "within.txt"), "w").write(text + "\n")
        lines += ["", text]
    lines += ["", "PREDICTABILITY CEILING (cross-validated, all questions of this setting):", format_ceiling(cres)]
    if args.thresholds:
        from adaptive_rag.thresholds import threshold_analysis, format_thresholds
        th = threshold_analysis(items, [cfx[t] for t in range(len(Tier))], ret, llm, base.tiers.basic_k, base.cost, LAMS)
        json.dump(th, open(os.path.join(args.out, "thresholds.json"), "w"), indent=1)
        text = format_thresholds(th)
        open(os.path.join(args.out, "thresholds.txt"), "w").write(text + "\n")
        lines += ["", text]
    if args.after_basic:
        from adaptive_rag.after_basic import after_basic_analysis, format_after_basic
        ab = after_basic_analysis(items, [cfx[t] for t in range(len(Tier))], ret, llm, base.tiers.basic_k, QueryComplexityAnalyzer(), LAMS)
        json.dump(ab, open(os.path.join(args.out, "after_basic.json"), "w"), indent=1)
        lines += ["", format_after_basic(ab)]
open(os.path.join(args.out, "summary.txt"), "w").write("\n".join(lines))
print("\n".join(lines))
print(f"\nwrote {args.out}/paper_results.json, tables.tex, pareto.png, summary.txt")
