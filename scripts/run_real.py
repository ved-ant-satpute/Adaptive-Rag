"""Real experiment driver (Colab-friendly). Stages are resumable: results go to <out>/results.json
and every LLM/retriever call is cached in <out>/cache.jsonl (put --out on Google Drive).

  python scripts/run_real.py --stage smoke      # 3 questions x 3 tiers, prints everything. RUN THIS FIRST.
  python scripts/run_real.py --stage trace      # prints the planner's raw outputs and the judge's replies
  python scripts/run_real.py --stage diagnose   # per-tier recall / F1 / call counts: finds broken tiers fast
  python scripts/run_real.py --stage baselines  # calibrate cost, fixed tiers, heuristic, Adaptive-RAG-style
  python scripts/run_real.py --stage oracle     # headroom: how much could PERFECT per-query routing gain? (cheap: uses the cache)
  python scripts/run_real.py --stage train      # VoC model + lambda-conditioned controller + stopping-rule comparison
  python scripts/run_real.py --stage all        # baselines + train
  add --quick for a tiny run; --backend mock to test the driver without a GPU.
"""
import argparse, glob, hashlib, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
from adaptive_rag.components import NullRetriever
from adaptive_rag.controllers import FixedController
from adaptive_rag.pipeline import AdaptivePipeline
from adaptive_rag.cache import DiskCache, CachedLLM, CachedRetriever, make_cache
from adaptive_rag.data import QAItem, build_mixed_benchmark, split_items
from adaptive_rag.pipeline import PipelineConfig
from adaptive_rag.tiers import TierConfig
from adaptive_rag.types import Tier
from adaptive_rag.methods import (build_baselines, fixed_pipelines, calibrate_cost_config,
                                  fit_voc, train_conditioned, with_stop_rule)
from adaptive_rag.evaluate import run_method, summarize, plot_pareto, pareto_front

ap = argparse.ArgumentParser()
ap.add_argument("--backend", choices=["hf", "mock"], default="hf")
ap.add_argument("--stage", choices=["smoke", "diagnose", "trace", "baselines", "oracle", "confidence", "ceiling", "train", "all"], default="smoke")
ap.add_argument("--out", default="results_real")
ap.add_argument("--llm", default="Qwen/Qwen2.5-3B-Instruct")
ap.add_argument("--load_4bit", action="store_true")
ap.add_argument("--n_hotpot", type=int, default=400)
ap.add_argument("--n_squad", type=int, default=200)
ap.add_argument("--n_wiki2", type=int, default=0)
ap.add_argument("--n_musique", type=int, default=0)
ap.add_argument("--wiki2_path", default=None)
ap.add_argument("--musique_path", default=None)
ap.add_argument("--hotpot_path", default=None, help="official hotpot_dev_distractor_v1.json (fallback)")
ap.add_argument("--quick", action="store_true")
ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--train_lams", type=float, nargs="+", default=[0.0, 0.25, 0.5, 1.0, 2.0])
ap.add_argument("--eval_lams", type=float, nargs="+", default=[0.0, 0.25, 0.75, 1.5, 2.0])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--retriever", choices=["contriever", "bge", "e5", "hybrid"], default="contriever", help="dense retriever preset (bge/e5/hybrid untested on real data)")
ap.add_argument("--cache_path", default=None, help="shared LLM/retriever cache file (e.g. on Drive); default <out>/cache.jsonl")
ap.add_argument("--stop_rule", choices=["stability", "heuristic", "cap_gate"], default="stability", help="stopping rule for the main pipeline; heuristic = LLM YES/NO judge (unreliable on 3B)")
ap.add_argument("--multi_min_steps", type=int, default=2, help="planner-written searches required before the Multi tier may answer DONE")
ap.add_argument("--force", action="store_true", help="recompute sections already in results.json")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
RES = os.path.join(args.out, "results.json")
results = json.load(open(RES)) if os.path.exists(RES) else {}


def code_fingerprint():
    h = hashlib.sha1()
    for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "adaptive_rag", "*.py"))):
        h.update(open(f, "rb").read())
    return h.hexdigest()[:12]


FP = code_fingerprint()
if results and results.get("_fingerprint") != FP:
    print("NOTE: the code changed since these results were produced -> recomputing them "
          "(the LLM/retriever cache is kept, so this is fast).")
    results = {}
results["_fingerprint"] = FP


def save(section, data):
    results[section] = data
    json.dump(results, open(RES, "w"), indent=2, default=float)


def have(section):
    return section in results and not args.force


# ---------------------------------------------------------------- setup
t0 = time.time()
if args.backend == "mock":
    from adaptive_rag.mock_env import build_world, MockRetriever, MockLLM
    passages, qas = build_world(500, 800, seed=args.seed)
    items = [QAItem(q.question, q.gold, q.hops, [], str(i), "mock") for i, q in enumerate(qas)]
    raw_ret, raw_llm, llm_name = MockRetriever(passages), MockLLM(judge_noise=0.25), "mock"
else:
    from adaptive_rag.hf_backends import HFLLM, make_retriever
    n_h, n_s = (60, 30) if args.quick else (args.n_hotpot, args.n_squad)
    items, corpus = build_mixed_benchmark(n_h, n_s, args.seed, args.hotpot_path, 0 if args.quick else args.n_musique, args.musique_path, 0 if args.quick else args.n_wiki2, args.wiki2_path)
    print(f"benchmark: {len(items)} questions, corpus of {len(corpus)} passages")
    raw_ret = make_retriever(args.retriever, corpus, os.path.join(args.out, f"emb_{len(corpus)}.npy" if args.retriever in ("contriever", "hybrid") else f"emb_{args.retriever}_{len(corpus)}.npy"))
    raw_llm = HFLLM(args.llm, load_in_4bit=args.load_4bit)
    llm_name = args.llm
cache = make_cache(os.path.join(args.out, "cache.jsonl"), args.cache_path)
ret, llm = CachedRetriever(raw_ret, cache, "ret" if getattr(args, "retriever", "contriever") == "contriever" else f"ret-{args.retriever}"), CachedLLM(raw_llm, cache, llm_name)
tr, va, te = split_items(items, seed=args.seed)
if args.quick:
    tr, va, te = tr[:40], va[:20], te[:40]
print(f"split: train={len(tr)} val={len(va)} test={len(te)}   (setup {time.time()-t0:.0f}s)")
base = PipelineConfig(budget=1.6, max_rounds=3, stop_rule=args.stop_rule, tiers=TierConfig(max_evidence=6, multi_min_steps=args.multi_min_steps))


def table(rows, lam=None):
    print(f"{'method':34s}{'EM':>6s}{'F1':>6s}{'cost':>7s}{'agent':>7s}{'recall':>8s}{'rounds':>8s}" + ("   reward" if lam is not None else "") + "   tier mix (D/B/M/X)")
    for n, r in rows.items():
        mix = r.get("tier_mix", {})
        mixs = "/".join(f"{mix.get(k, 0):.2f}" for k in ("DIRECT", "BASIC", "MODERATE", "MULTI"))
        print(f"{n:34s}{r['EM']:6.3f}{r['F1']:6.3f}{r['cost']:7.3f}{r['agent_calls']:7.2f}{r.get('evidence_recall', float('nan')):8.3f}{r['rounds']:8.2f}"
              + (f"   {r['reward']:.3f}" if lam is not None else "") + f"   {mixs}")


# ---------------------------------------------------------------- smoke
if args.stage == "smoke":
    fx = fixed_pipelines(ret, llm, base)
    out = []
    for it in te[:3]:
        print("\n" + "=" * 90 + f"\nQ: {it.question}\nGOLD: {it.gold}   (hops={it.hops})")
        for t in Tier:
            e = fx[int(t)].run(it.question, it.gold)
            print(f"  {t.name:9s} answer={e.answer!r:40.40s} F1={e.quality:.2f} cost_raw={e.cost_raw}")
            out.append({"q": it.question, "tier": t.name, "answer": e.answer, "gold": it.gold, "F1": e.quality, **e.cost_raw})
    n = max(len(cache.mem), 1)
    print(f"\ncache entries: {n}.  Check: answers should be SHORT; 'agent' calls>0 for MODERATE/MULTI; latency_s plausible.")
    save("smoke", out)
    sys.exit(0)

# ---------------------------------------------------------------- trace
if args.stage == "trace":
    from adaptive_rag.tiers import TierExecutor
    from adaptive_rag.cost import CostMeter
    from adaptive_rag.components import MeteredLLM, MeteredRetriever
    from adaptive_rag import prompts as P
    m = CostMeter()
    mllm, mret = MeteredLLM(llm, m), MeteredRetriever(ret, m)
    ex = TierExecutor(mret, mllm, base.tiers)
    ex.log = []
    pick = [x for x in te if x.hops == 2][:6] + [x for x in te if x.hops == 1][:2]
    sup_text = {p.pid: p.text for p in (corpus if args.backend == "hf" else [])}
    for it in pick:
        print("\n" + "=" * 100 + f"\nQ: {it.question}\nGOLD: {it.gold}   (hops={it.hops})")
        ex.log.clear()
        ev = ex.run(Tier.MULTI, it.question, [])
        for i, st in enumerate(ex.log, 1):
            print(f"  planner step {i}: raw={st['raw']!r}")
            print(f"      parsed={st['parsed']!r}  evidence_known={st['n_known']}")
            if "hits" in st:
                print(f"      searched {st['query']!r}: {st['n_fresh']} new of {len(st['hits'])} hits")
                for h in st["hits"]:
                    print(f"         - {h}")
        ans = llm.generate(P.answer_prompt(it.question, ev), 32).text
        judge = llm.generate(P.sufficient_prompt(it.question, ev), 4).text
        rec = len(set(it.support) & {p.pid for p in ev}) / len(it.support) if it.support else float("nan")
        print(f"  => evidence passages={len(ev)} gold-recall={rec:.2f}  ANSWER={ans!r}  JUDGE says {judge!r}")
    sys.exit(0)

# ---------------------------------------------------------------- diagnose
if args.stage == "diagnose":
    base.cost = calibrate_cost_config(ret, llm, base, tr, n=min(20, len(tr)), health_check=False)
    fx, n = fixed_pipelines(ret, llm, base), min(40, len(te))
    print(f"\nPer-tier diagnostics on {n} test questions (cost scales: { {k: round(v, 2) for k, v in base.cost.scales.items()} })")
    print(f"{'tier':10s}{'F1':>6s}{'recall':>8s}{'empty%':>8s}{'agent':>7s}{'retr':>6s}{'tokens':>8s}{'lat_s':>7s}   F1 by hops")
    diag = {}
    for t in Tier:
        eps = run_method(fx[int(t)], te[:n])
        s_ = summarize(eps)
        empty = float(np.mean([len(e.evidence_pids) == 0 for e in eps]))
        byh = {h: float(np.mean([e.quality for e, it in zip(eps, te[:n]) if it.hops == h])) for h in sorted({it.hops for it in te[:n]})}
        print(f"{t.name:10s}{s_['F1']:6.3f}{s_.get('evidence_recall', float('nan')):8.3f}{100*empty:7.0f}%{s_['agent_calls']:7.2f}{s_['retrieval_calls']:6.2f}{s_['tokens']:8.0f}{s_['latency_s']:7.2f}   "
              + "  ".join(f"hops{h}={v:.2f}" for h, v in byh.items()))
        diag[t.name] = {**{k: s_[k] for k in ('F1', 'agent_calls', 'retrieval_calls', 'tokens', 'latency_s')}, "empty_evidence": empty, "F1_by_hops": byh}
    import copy
    cfg1 = copy.deepcopy(base); cfg1.use_stop_loop = False
    eps = run_method(AdaptivePipeline(NullRetriever(), llm, FixedController(Tier.BASIC), cfg1), te[:n])
    s_ = summarize(eps)
    byh = {h: float(np.mean([e.quality for e, it in zip(eps, te[:n]) if it.hops == h])) for h in sorted({it.hops for it in te[:n]})}
    print(f"{'NO-RETRIEVAL':10s}{s_['F1']:6.3f}{'-':>8s}{'100%':>8s}{s_['agent_calls']:7.2f}{s_['retrieval_calls']:6.2f}{s_['tokens']:8.0f}{s_['latency_s']:7.2f}   "
          + "  ".join(f"hops{h}={v:.2f}" for h, v in byh.items()))
    print("  ^ CONTROL: answers from the LLM's own memory with no evidence. Any tier's F1 must be compared with this;")
    print("    a tier that is not clearly above it is not benefiting from retrieval.")
    diag["NO_RETRIEVAL"] = {"F1": s_["F1"], "F1_by_hops": byh}
    pipe = build_baselines(ret, llm, base)["heuristic_with_stop_loop"]
    eps = run_method(pipe, te[:n])
    print("\nStop/continue loop (heuristic controller): how did episodes end, and how good were they?")
    groups = {}
    for e in eps:
        groups.setdefault(e.trace[-1].get("why", "?"), []).append(e.quality)
    for why, qs in sorted(groups.items()):
        print(f"  ended by {why:14s} n={len(qs):3d}  mean F1={np.mean(qs):.3f}")
    print("  (if 'sufficient' episodes have a LOW F1, the YES/NO judge is unreliable for this model)")
    diag["stop_reasons"] = {k: {"n": len(v), "F1": float(np.mean(v))} for k, v in groups.items()}
    save("diagnose", diag)
    sys.exit(0)

# ---------------------------------------------------------------- baselines
if args.stage in ("baselines", "all"):
    if not have("cost_config"):
        base.cost = calibrate_cost_config(ret, llm, base, tr, n=min(20, len(tr)))
        save("cost_config", {"weights": base.cost.weights, "scales": base.cost.scales})
    else:
        from adaptive_rag.cost import CostConfig
        base.cost = CostConfig(**results["cost_config"])
    print("cost scales (1 unit ~ mean cost of a Multi-Agent run):", {k: round(v, 3) for k, v in base.cost.scales.items()})
    if not have("baselines"):
        rows = {}
        for n, p in build_baselines(ret, llm, base, train_items=tr).items():
            rows[n] = summarize(run_method(p, te, lam=1.0), lam=1.0)
            print("done", n, f"F1={rows[n]['F1']:.3f} cost={rows[n]['cost']:.3f}")
        save("baselines", rows)
    table(results["baselines"], lam=1.0)


# ---------------------------------------------------------------- oracle headroom
if args.stage == "oracle":
    from adaptive_rag.cost import CostConfig
    from adaptive_rag.evaluate import paired_bootstrap
    from adaptive_rag.methods import fixed_pipelines
    assert "cost_config" in results, "run --stage baselines first (it calibrates the cost scales)"
    base.cost = CostConfig(**results["cost_config"])
    fx = fixed_pipelines(ret, llm, base)
    Q, C = np.zeros((len(te), len(Tier))), np.zeros((len(te), len(Tier)))
    for t in range(len(Tier)):
        for i, e in enumerate(run_method(fx[t], te, lam=1.0)):
            Q[i, t], C[i, t] = e.quality, e.cost
    print(f"test queries: {len(te)}   mean F1 per tier (D/B/M/X): {Q.mean(0).round(3)}   mean cost: {C.mean(0).round(3)}")
    for a, b, nm in ((1, 0, "Basic - Direct"), (2, 1, "Moderate - Basic"), (3, 1, "Multi - Basic"), (3, 2, "Multi - Moderate")):
        d, lo, hi, p = paired_bootstrap(Q[:, a], Q[:, b])
        print(f"  paired F1 diff {nm:18s}: {d:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  p={p:.3f}")
    print(f"queries where tiers give DIFFERENT F1: {(Q.max(1) - Q.min(1) > 1e-9).mean():.0%}")
    print("\nHeadroom = mean reward of an ORACLE that picks the best tier per query (knowing outcomes) minus the best single fixed tier.")
    print(f"{'lambda':>7s} {'best fixed':>12s} {'reward':>8s} {'oracle':>8s} {'headroom':>9s}   oracle tier mix (D/B/M/X)")
    for lam in sorted(set(args.eval_lams + [1.0])):
        R = Q - lam * C
        best_t = int(R.mean(0).argmax())
        pick = R.argmax(1)
        mix = "/".join(f"{(pick == t).mean():.2f}" for t in range(len(Tier)))
        print(f"{lam:7.2f} {['DIRECT','BASIC','MODERATE','MULTI'][best_t]:>12s} {R.mean(0)[best_t]:8.3f} {R.max(1).mean():8.3f} {R.max(1).mean() - R.mean(0)[best_t]:9.3f}   {mix}")
    print("\nIf headroom is small, no router can help on this model/data (a finding in itself); if it is large, the controller is the bottleneck.")


# ---------------------------------------------------------------- confidence / cascade diagnostic
if args.stage == "confidence":
    from adaptive_rag.cost import CostConfig
    from adaptive_rag.methods import fixed_pipelines
    from adaptive_rag import prompts as Pr
    assert "cost_config" in results, "run --stage baselines first (it calibrates the cost scales)"
    base.cost = CostConfig(**results["cost_config"])
    fx = fixed_pipelines(ret, llm, base)
    def collect(split):
        d = run_method(fx[int(Tier.DIRECT)], split, lam=1.0); b = run_method(fx[int(Tier.BASIC)], split, lam=1.0)
        conf = np.array([llm.generate(Pr.answer_prompt(it.question, []), 32).logprob for it in split], dtype=object)
        ok = np.array([c is not None for c in conf])
        return (np.array([e.quality for e in d]), np.array([e.cost for e in d]), np.array([e.quality for e in b]),
                np.array([e.cost for e in b]), np.array([c if c is not None else np.nan for c in conf], dtype=float), ok)
    qd, cd, qb, cb, conf, ok = collect(te)
    print(f"test queries: {len(te)}   DIRECT answers with a confidence value: {ok.mean():.0%}")
    if ok.mean() < 0.9:
        print("!! confidence is missing for many answers: those cache entries were created before logprob was stored. Re-run with a fresh --out (cache) or delete cache.jsonl entries for DIRECT.")
    else:
        correct = qd >= 0.5
        pos, neg = conf[correct], conf[~correct]
        if len(pos) and len(neg):
            auroc = np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])
            print(f"DIRECT confidence -> correctness AUROC = {auroc:.3f}   (0.5 = useless, >0.7 = a usable routing/stopping signal)")
        print(f"mean conf: correct={np.mean(pos) if len(pos) else float('nan'):.2f}  wrong={np.mean(neg) if len(neg) else float('nan'):.2f}   (n correct={len(pos)}, n wrong={len(neg)})")
        print(f"\nCASCADE: answer with DIRECT; if confidence < tau escalate to BASIC (pays both).   fixed BASIC: F1={qb.mean():.3f} cost={cb.mean():.3f}")
        print(f"{'tau(q)':>8s} {'escalated':>10s} {'F1':>7s} {'cost':>7s} {'F1 vs Basic':>12s} {'cost vs Basic':>14s}")
        for qq in (0.0, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0):
            tau = np.nanquantile(conf, qq)
            esc = conf < tau if qq < 1.0 else np.ones(len(conf), bool)
            F = np.where(esc, qb, qd); Cc = np.where(esc, cd + cb, cd)
            print(f"{qq:8.2f} {esc.mean():10.0%} {F.mean():7.3f} {Cc.mean():7.3f} {F.mean() - qb.mean():+12.3f} {Cc.mean() - cb.mean():+14.3f}")
        print("\nA cascade is promising if some row keeps F1 close to BASIC at a clearly lower cost.")


# ---------------------------------------------------------------- predictability ceiling
if args.stage == "ceiling":
    from adaptive_rag.cost import CostConfig
    from adaptive_rag.methods import fixed_pipelines
    from adaptive_rag.ceiling import ceiling_analysis, format_ceiling
    from adaptive_rag.complexity import QueryComplexityAnalyzer
    from adaptive_rag.embedding import QueryEmbedder
    from adaptive_rag.pipeline import AdaptivePipeline
    from adaptive_rag.controllers import FixedController
    assert "cost_config" in results, "run --stage baselines first (it calibrates the cost scales)"
    base.cost = CostConfig(**results["cost_config"])
    fx = fixed_pipelines(ret, llm, base)
    allq = list(tr) + list(va) + list(te)
    probe_pipe = AdaptivePipeline(ret, llm, FixedController(Tier.BASIC), base)
    from adaptive_rag import prompts as Pr
    res = ceiling_analysis(allq, [fx[t] for t in range(len(Tier))], QueryComplexityAnalyzer(), raw_ret.embed_queries, probe_pipe,
                           sorted(set(args.eval_lams + [1.0])), hidden_fn=lambda q: llm.hidden(Pr.answer_prompt(q, [])).vec)
    print(format_ceiling(res))
    json.dump(res, open(os.path.join(args.out, "ceiling.json"), "w"), indent=1)

# ---------------------------------------------------------------- train + compare
if args.stage in ("train", "all"):
    from adaptive_rag.cost import CostConfig
    assert "cost_config" in results, "run --stage baselines first (it calibrates the cost scales)"
    base.cost = CostConfig(**results["cost_config"])
    t1 = time.time()
    voc, _ = fit_voc(ret, llm, base, tr[: min(len(tr), 150)], seed=args.seed)
    print(f"VoC fitted ({time.time()-t1:.0f}s)")
    cond, hist = train_conditioned(ret, llm, base, args.train_lams, tr, va, epochs=args.epochs, seed=args.seed, verbose=True)
    save("train_history", hist)
    print(f"controller trained ({time.time()-t1:.0f}s total); cache hits={cache.hits} misses={cache.misses}")
    comp = {}
    for lam in args.eval_lams:
        rows = {}
        for rule in ("stability", "heuristic", "cap_gate", "learned"):
            p = with_stop_rule(cond, rule, voc if rule == "learned" else None)
            eps = run_method(p, te, lam=lam)
            rows[f"cond+{rule}"] = summarize(eps, lam=lam)
            if rule == "learned":
                rows["cond+learned"]["by_hops"] = {
                    str(h): {"F1": float(np.mean([e.quality for e, it in zip(eps, te) if it.hops == h])),
                             "cost": float(np.mean([e.cost for e, it in zip(eps, te) if it.hops == h])),
                             "rounds": float(np.mean([e.rounds for e, it in zip(eps, te) if it.hops == h]))}
                    for h in sorted({it.hops for it in te})}
        comp[str(lam)] = rows
        print(f"\n--- lambda={lam} ---")
        table({k: {kk: vv for kk, vv in v.items() if kk != 'by_hops'} for k, v in rows.items()}, lam=lam)
    save("stopping_comparison", comp)
    pts = [(n, r["cost"], r["F1"]) for n, r in results.get("baselines", {}).items()]
    pts += [(f"cond+learned(l={l})", comp[str(l)]["cond+learned"]["cost"], comp[str(l)]["cond+learned"]["F1"]) for l in args.eval_lams]
    plot_pareto(pts, os.path.join(args.out, "pareto.png"), "Quality-cost trade-off (real run)")
    print("\nPareto-optimal:", pareto_front(pts), f"\nsaved to {args.out}")
print(f"\nfinished in {time.time()-t0:.0f}s; LLM/retriever cache entries: {len(cache.mem)}")
