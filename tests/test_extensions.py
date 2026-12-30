import numpy as np, pytest
from adaptive_rag.mock_env import MockLLM
from adaptive_rag.data import QAItem
from adaptive_rag.types import State, Tier
from adaptive_rag.pipeline import AdaptivePipeline, PipelineConfig
from adaptive_rag.controllers import LambdaConditionedController, FixedController, PHI_DIM, N_TIERS
from adaptive_rag.methods import train_conditioned, train_proposed, fit_voc, with_stop_rule, fixed_pipelines
from adaptive_rag.voc import calibration_table, collect_voc_data
from adaptive_rag.decision import CapGateDecisionMaker
from adaptive_rag.components import MeteredLLM
from adaptive_rag.cost import CostMeter, CostConfig
from adaptive_rag.complexity import QueryComplexityAnalyzer
from adaptive_rag.evaluate import summarize, recost, kendall_tau, ranking_under_cost_models, run_method


def test_lambda_is_threaded_through_pipeline(world, base_cfg):
    ret, llm, qas = world
    pipe = AdaptivePipeline(ret, llm, FixedController(Tier.BASIC), base_cfg)
    e = pipe.run(qas[0].question, qas[0].gold, lam=1.7)
    assert e.lam == 1.7 and e.reward == pytest.approx(e.quality - 1.7 * e.cost)


def test_conditioned_controller_feature_dim_and_lambda_sensitivity(world, base_cfg):
    ret, llm, qas = world
    c = LambdaConditionedController(3, 1.0, lam_max=2.0)
    assert c.W.shape == (N_TIERS, 3 * PHI_DIM)
    an = QueryComplexityAnalyzer()
    mk = lambda lam: State(qas[0].question, an(qas[0].question), [], 0.0, 0, None, 0, lam)
    assert not np.allclose(c.phi(mk(0.0)), c.phi(mk(2.0)))
    assert np.allclose(c.phi(mk(0.0))[PHI_DIM:], 0)          # lambda=0 switches off the interaction block


def test_one_conditioned_policy_matches_dedicated_policies(world, base_cfg):
    """Median-over-seeds property (training is seed-sensitive: one of three seeds gets stuck in a worse
    local optimum at lambda=2 on this mock; see README 'Known limitations'. Report variance over seeds)."""
    ret, llm, qas = world
    tr, va, te = qas[:160], qas[160:200], qas[200:]
    grid = [0.0, 0.5, 1.0, 2.0]
    gaps = []
    for seed in (0, 1, 2):
        cond, _ = train_conditioned(ret, llm, base_cfg, grid, tr, va, epochs=45, seed=seed, batch=32)
        for lam in (0.75, 2.0):                               # 0.75 is held out of the training grid
            r_c = summarize([cond.run(q.question, q.gold, lam=lam) for q in te], lam=lam)["reward"]
            ded, _ = train_proposed(ret, llm, base_cfg, lam, tr, va, epochs=20, seed=seed)
            gaps.append(summarize(run_method(ded, te), lam=lam)["reward"] - r_c)
    assert float(np.median(gaps)) <= 0.03
    assert max(gaps) <= 0.08


def test_voc_learns_sign_and_is_calibrated(world, base_cfg):
    ret, llm, qas = world
    voc, (X, dq, dc) = fit_voc(ret, llm, base_cfg, qas[:120])
    assert (dc > 0).all()
    yes = X[:, -1] == 1.0
    pred = np.array([voc.predict(x)[0] for x in X])
    assert pred[~yes].mean() > pred[yes].mean() + 0.1       # insufficient evidence -> larger predicted gain
    Xv, dqv, _ = collect_voc_data(ret, llm, qas[120:200], base_cfg, seed=1)
    rows = calibration_table(voc, Xv, dqv, bins=4)
    assert rows[-1][1] > rows[0][1]                         # realised gain rises with predicted gain


def test_learned_stop_needs_voc_and_runs(world, base_cfg):
    ret, llm, qas = world
    cfg = PipelineConfig(stop_rule="learned")
    with pytest.raises(AssertionError):
        AdaptivePipeline(ret, llm, FixedController(Tier.BASIC), cfg).run(qas[0].question, qas[0].gold)
    voc, _ = fit_voc(ret, llm, cfg, qas[:60])
    e = AdaptivePipeline(ret, llm, FixedController(Tier.BASIC), cfg, voc=voc).run(qas[0].question, qas[0].gold)
    assert e.rounds >= 1 and "why" in e.trace[-1]


def test_cap_gate_rules(world, base_cfg):
    ret, llm, qas = world
    meter = CostMeter()
    ml = MeteredLLM(llm, meter)
    an = QueryComplexityAnalyzer()
    q = next(x for x in qas if x.hops == 3)
    dm = CapGateDecisionMaker(0.5, 1.0, 3)
    st = lambda **kw: State(q.question, an(q.question), kw.pop("ev", []), 0.0, kw.pop("r", 1), Tier.BASIC, kw.pop("new", 1))
    assert dm.decide(st(r=3), ml, lambda: 0.0)[1]["why"] == "cap"
    assert dm.decide(st(new=0), ml, lambda: 0.0) == (True, {"why": "stall"})
    assert dm.decide(st(new=2), ml, lambda: 0.0) == (False, {"why": "continue"})
    assert dm.decide(st(new=2), ml, lambda: 5.0)[1]["why"] == "budget"


def test_stop_rule_swap_keeps_controller(world, base_cfg):
    ret, llm, qas = world
    pipe = AdaptivePipeline(ret, llm, FixedController(Tier.BASIC), base_cfg)
    p2 = with_stop_rule(pipe, "cap_gate")
    assert p2.controller is pipe.controller and p2.cfg.stop_rule == "cap_gate" and pipe.cfg.stop_rule == "heuristic"


def test_recost_and_ranking_stability(world, base_cfg):
    ret, llm, qas = world
    fx = fixed_pipelines(ret, llm, base_cfg)
    eps = {t.name: run_method(fx[int(t)], qas[:40]) for t in Tier}
    same = recost(eps["MULTI"], base_cfg.cost)
    assert np.allclose(same, [e.cost for e in eps["MULTI"]])
    only_calls = CostConfig(weights={"agent": 1, "retrieval": 1, "tokens": 0, "latency": 0})
    assert (recost(eps["MULTI"], only_calls) > recost(eps["BASIC"], only_calls)).all()
    table, taus = ranking_under_cost_models(eps, {"default": base_cfg.cost, "calls": only_calls}, lam=1.0)
    assert taus["default"] == 1.0 and -1.0 <= taus["calls"] <= 1.0 and set(table) == {"default", "calls"}
    assert kendall_tau([1, 2, 3], [1, 2, 3]) == 1.0 and kendall_tau([1, 2, 3], [3, 2, 1]) == -1.0


def test_planner_done_is_a_free_sufficiency_signal(world):
    ret, llm, qas = world
    q = next(x for x in qas if x.hops == 3)
    out = {}
    for flag in (True, False):
        cfg = PipelineConfig(reuse_planner_signal=flag)
        e = AdaptivePipeline(ret, llm, FixedController(Tier.MULTI), cfg).run(q.question, q.gold)
        out[flag] = e
    assert out[True].answer == out[False].answer == q.gold
    assert out[True].cost_raw["agent_calls"] == out[False].cost_raw["agent_calls"] - 1   # judge call skipped
    assert out[True].cost < out[False].cost


def test_training_with_tiny_train_set_does_not_crash(world, base_cfg):
    ret, llm, qas = world
    pipe, hist = train_conditioned(ret, llm, base_cfg, [0.0, 1.0], qas[:10], qas[10:14], epochs=2, batch=48)
    assert len(hist) == 2


# ---- judge-free stability stopping ---------------------------------------------------------------------
def test_stability_rule_stops_on_repeated_answer_and_reuses_it(world, base_cfg):
    ret, llm, qas = world
    cfg = PipelineConfig(stop_rule="stability", lam=0.1)
    q = next(x for x in qas if x.hops == 1)
    e = AdaptivePipeline(ret, llm, FixedController(Tier.BASIC), cfg).run(q.question, q.gold)
    whys = [r["why"] for r in e.trace]
    assert whys[-1] in ("stable", "stall", "max_rounds", "budget", "repeat_tier") and e.quality == 1.0
    # no judge call: agent_calls stay 0 for a Basic-only episode (answer calls are role='answer')
    assert e.cost_raw["agent_calls"] == 0


def test_stability_rule_unit_rules(world, base_cfg):
    from adaptive_rag.decision import StabilityDecisionMaker, DecisionConfig
    ret, llm, qas = world
    ml = MeteredLLM(llm, CostMeter()); an = QueryComplexityAnalyzer()
    q = next(x for x in qas if x.hops == 1)
    ev = ret.search(q.question, 4)
    st = lambda r=1, new=2: State(q.question, an(q.question), ev, 0.0, r, Tier.BASIC, new)
    dm = StabilityDecisionMaker(DecisionConfig(), 0.1, 1.0, 3)
    assert dm.decide(st(), ml, lambda: 0.0)[1]["why"] == "continue"        # first answer: nothing to compare yet
    assert dm.decide(st(r=2), ml, lambda: 0.0)[1]["why"] == "stable"        # same evidence -> same answer
    assert dm.last_key == tuple(p.pid for p in ev)
    assert StabilityDecisionMaker(DecisionConfig(), 5.0, 1.0, 3).decide(st(), ml, lambda: 0.0)[0] is True  # high lambda: stop at once


def test_repeating_a_shallow_tier_is_an_implicit_stop_not_a_wasted_round(world, base_cfg):
    ret, llm, qas = world
    q = next(x for x in qas if x.hops == 1)
    on = AdaptivePipeline(ret, llm, FixedController(Tier.BASIC), PipelineConfig(stop_rule="stability", lam=0.1, stop_on_repeat=True)).run(q.question, q.gold)
    off = AdaptivePipeline(ret, llm, FixedController(Tier.BASIC), PipelineConfig(stop_rule="stability", lam=0.1, stop_on_repeat=False)).run(q.question, q.gold)
    assert on.cost < off.cost and on.rounds == 1 and on.quality == off.quality
    assert on.trace[-1]["why"] in ("repeat_tier", "stable", "sufficient")


# ---- paper-readiness additions: MuSiQue loader, reward-optimal warm start ------------------------------------
def test_parse_musique_official_record():
    from adaptive_rag.data import parse_musique
    rec = {"id": "2hop__1", "question": "Who founded the company that makes X?", "answer": "Ann", "answer_aliases": ["Ann Lee"],
           "question_decomposition": [{}, {}, {}],
           "paragraphs": [{"idx": 0, "title": "X", "paragraph_text": "X is made by Acme.", "is_supporting": True},
                          {"idx": 1, "title": "Acme", "paragraph_text": "Acme was founded by Ann.", "is_supporting": True},
                          {"idx": 2, "title": "Noise", "paragraph_text": "Unrelated.", "is_supporting": False}]}
    it, paras = parse_musique(rec)
    assert it.hops == 3 and it.gold == ["Ann", "Ann Lee"] and len(it.support) == 2 and len(paras) == 3 and it.source == "musique"


def test_warm_start_gives_a_non_degenerate_lambda_aware_policy(world, base_cfg):
    from adaptive_rag.methods import train_conditioned
    ret, llm, qas = world
    items = [QAItem(q.question, q.gold, q.hops, [], str(i), "mock") for i, q in enumerate(qas[:60])]
    pipe, hist = train_conditioned(ret, llm, base_cfg, [0.0, 0.5, 2.0], items[:40], items[40:], epochs=1, warm_start=True)
    from adaptive_rag.types import State
    c = pipe.analyzer(items[0].question)
    tiers = {lam: int(pipe.controller.select(State(items[0].question, c, [], 0.0, 0, None, 0, lam))[0]) for lam in (0.0, 2.0)}
    assert tiers[2.0] <= tiers[0.0]          # expensive cost -> never a deeper tier than when cost is free
    assert abs(pipe.controller.W).sum() > 0   # not the all-zero policy that tie-breaks to Basic


# ---- v2 (literature-driven) additions: DIRECT tier, probe-then-route, confidence, soft targets ---------------
def test_direct_tier_does_no_retrieval_and_is_the_cheapest(world, base_cfg):
    ret, llm, qas = world
    q = next(x for x in qas if x.hops == 1)
    d = AdaptivePipeline(ret, llm, FixedController(Tier.DIRECT), PipelineConfig(use_stop_loop=False)).run(q.question, q.gold)
    b = AdaptivePipeline(ret, llm, FixedController(Tier.BASIC), PipelineConfig(use_stop_loop=False)).run(q.question, q.gold)
    assert d.cost_raw["retrieval_calls"] == 0 and d.cost < b.cost and d.evidence_pids == []


def test_probe_first_charges_the_probe_and_reuses_it(world, base_cfg):
    ret, llm, qas = world
    q = next(x for x in qas if x.hops == 1)
    cfg = PipelineConfig(use_stop_loop=False, probe_first=True)
    basic = AdaptivePipeline(ret, llm, FixedController(Tier.BASIC), cfg).run(q.question, q.gold)
    plain = AdaptivePipeline(ret, llm, FixedController(Tier.BASIC), PipelineConfig(use_stop_loop=False)).run(q.question, q.gold)
    assert basic.cost_raw["retrieval_calls"] == 1                       # probe retrieval reused, not paid twice
    assert basic.cost_raw["tokens"] > plain.cost_raw["tokens"]          # but the draft answer is an extra, charged LLM call
    direct = AdaptivePipeline(ret, llm, FixedController(Tier.DIRECT), cfg).run(q.question, q.gold)
    assert direct.cost_raw["retrieval_calls"] == 1                      # the probe still retrieved once


def test_confidence_logprob_survives_the_cache(tmp_path):
    from adaptive_rag.cache import DiskCache, CachedLLM
    from adaptive_rag.mock_env import MockLLM
    llm = CachedLLM(MockLLM(), DiskCache(str(tmp_path / "c.jsonl")), "m")
    prompt = "[ANSWER]\nQuestion: What is the capital of Narnar26?\nEvidence:\n- (none)\n"
    a = llm.generate(prompt); b = llm.generate(prompt)                  # second call is a replay
    assert a.logprob == b.logprob


def test_soft_boltzmann_targets_are_distributions_and_prefer_higher_utility():
    import numpy as np
    U = np.array([0.1, 0.5, 0.3, 0.0]) / 0.25
    p = np.exp(U - U.max()); p /= p.sum()
    assert abs(p.sum() - 1) < 1e-9 and p.argmax() == 1


def test_fit_supervised_accepts_soft_targets(world, base_cfg):
    import numpy as np
    from adaptive_rag.controllers import SoftmaxController
    c = SoftmaxController(3, 1.0)
    X = np.random.default_rng(0).normal(size=(40, c.feature_dim()))
    Y = np.tile([0.1, 0.6, 0.2, 0.1], (40, 1))
    c.fit_supervised(X, Y, epochs=50)
    assert np.isfinite(c.W).all() and abs(c.W).sum() > 0


# ---- free-tier robustness: cache mirror, resumable orchestrator ---------------------------------------------
def test_cache_mirror_restores_after_local_disk_loss(tmp_path):
    import os, time
    from adaptive_rag.cache import DiskCache
    loc, mir = str(tmp_path / "loc.jsonl"), str(tmp_path / "drive" / "m.jsonl")
    c = DiskCache(loc, mirror=mir, mirror_every=3600); c.put("k", {"x": 1}); c.sync()
    os.remove(loc)                                    # a new Colab VM: local disk is empty, Drive still has the file
    assert DiskCache(loc, mirror=mir).get("k") == {"x": 1}


def test_orchestrator_dry_run_lists_all_stages_and_status_works(tmp_path):
    import subprocess, sys
    out = str(tmp_path / "res")
    r = subprocess.run([sys.executable, "scripts/run_everything.py", "--out", out, "--backend", "mock", "--dry_run"], capture_output=True, text=True)
    assert r.returncode == 0
    for stage in ("real_baselines", "real_train", "oracle", "confidence", "paper3b", "paper7b"):
        assert f"[run] {stage}" in r.stdout
    s = subprocess.run([sys.executable, "scripts/run_everything.py", "--out", out, "--status"], capture_output=True, text=True)
    assert "pending" in s.stdout


# ---- exploration additions: ladder controller, dataset loaders, cross-setting aggregation -------------------------
def test_ladder_controller_escalates_when_unsure_and_stops_when_confident():
    from adaptive_rag.controllers import LadderController
    from adaptive_rag.types import State
    lc = LadderController((Tier.DIRECT, Tier.BASIC), taus={0.5: -0.5})
    q = lambda prev, conf: State("q", None, [], 0.0, 1 if prev is not None else 0, prev, 0, 0.5, 0.0, conf)
    assert lc.select(q(None, 0.0))[0] == Tier.DIRECT                       # always start cheap
    assert lc.select(q(Tier.DIRECT, -1.5))[0] == Tier.BASIC                # unsure (below tau) -> retrieve
    assert lc.select(q(Tier.DIRECT, -0.1))[0] == Tier.DIRECT               # confident -> repeat shallow tier = stop
    assert lc.select(q(Tier.BASIC, -1.5))[0] == Tier.DIRECT                # nothing deeper left -> stop


def test_ladder_pipeline_runs_and_validation_picks_a_threshold(world, base_cfg):
    from adaptive_rag.methods import build_ladder
    ret, llm, qas = world
    items = [QAItem(q.question, q.gold, q.hops, [], str(i), "mock") for i, q in enumerate(qas[:50])]
    pipe = build_ladder(ret, llm, base_cfg, items[:30], items[30:], [0.0, 1.0])
    assert set(pipe.controller.taus) == {0.0, 1.0}
    e = pipe.run(items[0].question, items[0].gold, lam=1.0)
    assert e.rounds in (1, 2) and e.cost > 0


def test_parse_hotpot_like_2wiki_record_uses_source_and_hops():
    from adaptive_rag.data import parse_hotpot
    rec = {"id": "x", "question": "Who is older, A or B?", "answer": "A", "evidences": [["A", "born", "1"], ["B", "born", "2"], ["C", "x", "y"]],
           "context": {"title": ["A", "B"], "sentences": [["A was born in 1900."], ["B was born in 1950."]]},
           "supporting_facts": {"title": ["A", "B"], "sent_id": [0, 0]}}
    it, paras = parse_hotpot(rec, source="2wiki")
    assert it.source == "2wiki" and it.hops == 3 and len(it.support) == 2 and len(paras) == 2


def test_aggregate_configs_applies_holm_over_all_cells(tmp_path):
    import json, subprocess, sys, os
    for name, p in (("a", 0.0), ("b", 0.03), ("c", 0.04)):                # three comparisons, one clear win, two 'p<0.05' near-misses
        os.makedirs(tmp_path / name)
        json.dump({"args": {"llm": name}, "paired_vs_best_fixed": {"1.0": {"oracle_headroom": 0.2, "best_fixed_reward": 0.3,
                   "proposed": {"delta": 0.05, "ci_lo": 0.01, "ci_hi": 0.09, "p": p}}}}, open(tmp_path / name / "paper_results.json", "w"))
    r = subprocess.run([sys.executable, "scripts/aggregate_configs.py", "--root", str(tmp_path)], capture_output=True, text=True)
    assert r.returncode == 0
    assert r.stdout.count("significant after Holm") == 1                   # p=0.03 and p=0.04 do not survive correcting for 3 tests


# ---- remaining-possibilities additions: query embeddings, MLP router, retriever presets, RQ4 ----------------------
def test_query_embedder_is_fit_on_train_and_unit_scaled(world):
    from adaptive_rag.embedding import QueryEmbedder, EMB_DIM
    ret, llm, qas = world
    from adaptive_rag.mock_env import MockRetriever
    raw = MockRetriever([])        # only the hashed query encoder is needed
    E = QueryEmbedder(raw.embed_queries).fit([q.question for q in qas[:60]])
    v = E.transform(qas[70].question)
    assert v.shape == (EMB_DIM,) and abs(v).max() <= 1.0 and (abs(v) > 0).any()
    assert (E.transform(qas[70].question) == v).all()                     # cached / deterministic


def test_mlp_router_learns_soft_targets_and_runs_in_the_pipeline(world, base_cfg):
    import numpy as np
    from adaptive_rag.controllers import MLPController
    from adaptive_rag.methods import build_mlp_router
    ret, llm, qas = world
    items = [QAItem(q.question, q.gold, q.hops, [], str(i), "mock") for i, q in enumerate(qas[:50])]
    pipe = build_mlp_router(ret, llm, base_cfg, [0.0, 1.0], items[:40])
    assert isinstance(pipe.controller, MLPController) and abs(pipe.controller.W2).sum() > 0
    e = pipe.run(items[41].question, items[41].gold, lam=1.0)
    assert e.cost > 0
    # the MLP can fit an XOR-like utility pattern that a linear policy cannot
    c = MLPController(3, 1.0, lam_max=1.0, hidden=16, seed=0)
    X = np.random.default_rng(1).normal(size=(200, c.W.shape[1]))
    y = ((X[:, 1] > 0) ^ (X[:, 2] > 0)).astype(int)
    c.fit_supervised(X, y, epochs=800, lr=0.5)
    acc = np.mean([np.argmax(c.probs(x)) == t for x, t in zip(X, y)])
    assert acc > 0.8


def test_embedder_changes_router_input_but_not_dimension(world, base_cfg):
    from adaptive_rag.controllers import state_features, PHI_DIM
    from adaptive_rag.types import State
    import numpy as np
    ret, llm, qas = world
    an = QueryComplexityAnalyzer(); c = an(qas[0].question)
    a = state_features(State(qas[0].question, c, [], 0.0, 0, None, 0), 3, 1.6)
    b = state_features(State(qas[0].question, c, [], 0.0, 0, None, 0, emb=np.full(8, 0.5)), 3, 1.6)
    assert len(a) == len(b) == PHI_DIM and not np.allclose(a, b)


def test_retriever_presets_are_well_formed():
    from adaptive_rag.hf_backends import RETRIEVER_PRESETS
    assert set(RETRIEVER_PRESETS) == {"contriever", "bge", "e5", "hybrid"}
    assert RETRIEVER_PRESETS["bge"]["pooling"] == "cls" and RETRIEVER_PRESETS["e5"]["q_prefix"] == "query: "


# ---- v6: predictability ceiling, gain-regression router, hybrid retrieval, Kaggle resume ------------------------------
def test_ceiling_finds_learnable_signal_and_zero_when_outcomes_are_noise():
    import numpy as np
    from adaptive_rag.ceiling import run_ceiling
    rng = np.random.default_rng(0)
    n = 300
    x = rng.normal(size=(n, 3))
    Q = np.zeros((n, 2)); C = np.tile([0.0, 0.5], (n, 1))
    Q[:, 0] = (x[:, 0] > 0) * 0.6                       # tier 0 (cheap) is good on half the queries ...
    Q[:, 1] = 0.55                                       # ... tier 1 (expensive) is a constant 0.55
    res = run_ceiling(Q, C, {"f": x}, [0.2], k=5, repeats=2, predictors=("ridge", "knn"), n_boot=300)
    best = max(r["captured"] for r in res["0.2"]["routers"].values())
    assert res["0.2"]["headroom"] > 0.05 and best > 0.5     # predictable from the feature -> captured
    Qn = rng.uniform(size=(n, 2)) * 0.6                  # pure noise: no feature predicts it
    res2 = run_ceiling(Qn, C, {"f": x}, [0.2], k=5, repeats=2, n_boot=300)
    assert max(r["delta_vs_best_fixed"] for r in res2["0.2"]["routers"].values()) < 0.03


def test_gain_router_runs_for_any_lambda_with_one_model(world, base_cfg):
    from adaptive_rag.methods import build_gain_router
    ret, llm, qas = world
    items = [QAItem(q.question, q.gold, q.hops, [], str(i), "mock") for i, q in enumerate(qas[:50])]
    pipe = build_gain_router(ret, llm, base_cfg, items[:40])
    lo = [pipe.run(it.question, it.gold, lam=0.0).cost for it in items[40:]]
    hi = [pipe.run(it.question, it.gold, lam=3.0).cost for it in items[40:]]
    assert sum(hi) <= sum(lo)                             # a higher price of cost never makes the router spend more


def test_bm25_and_hybrid_rrf_fusion():
    from adaptive_rag.hf_backends import BM25Index, HybridRetriever
    from adaptive_rag.types import Passage
    ps = [Passage("a", "Paris is the capital of France"), Passage("b", "Berlin is the capital of Germany"), Passage("c", "Bananas are yellow fruit")]
    bm = BM25Index([p.text for p in ps])
    assert ps[bm.search("capital of France", 3)[0][0]].pid == "a"

    class FakeDense:
        def search(self, q, k):
            return [ps[2], ps[0]][:k]                    # dense wrongly prefers the banana passage
        def embed_queries(self, t):
            return None
    out = HybridRetriever(FakeDense(), ps, n_each=3).search("capital of France", 2)
    assert out[0].pid == "a" and out[0].score == 1.0       # BM25 + dense agree on 'a' -> rank 1 after RRF


def test_kaggle_restore_copies_previous_output(tmp_path):
    import subprocess, sys, os
    prev = tmp_path / "input" / "my-notebook-output" / "rag_results" / "status"
    prev.mkdir(parents=True)
    (prev / "oracle.done").write_text("{}")
    out = tmp_path / "working" / "rag_results"
    r = subprocess.run([sys.executable, "scripts/kaggle_restore.py", "--out", str(out), "--inputs", str(tmp_path / "input")], capture_output=True, text=True)
    assert r.returncode == 0 and (out / "status" / "oracle.done").exists()


def test_ceiling_null_calibration_is_near_zero_when_features_are_shuffled():
    import numpy as np
    from adaptive_rag.ceiling import run_ceiling
    rng = np.random.default_rng(1)
    n = 300
    x = rng.normal(size=(n, 3))
    Q = np.zeros((n, 2)); C = np.tile([0.0, 0.5], (n, 1))
    Q[:, 0] = (x[:, 0] > 0) * 0.6; Q[:, 1] = 0.55
    real = run_ceiling(Q, C, {"f": x}, [0.2], repeats=2, n_boot=100)["0.2"]
    null = run_ceiling(Q, C, {"f": x[rng.permutation(n)]}, [0.2], repeats=2, n_boot=100)["0.2"]
    assert max(r["captured"] for r in real["routers"].values()) > 0.5
    assert max(r["captured"] for r in null["routers"].values()) < 0.25


# ---- v7: prompt-only hidden-state probe (cheap probe: one forward pass of the question, no generation) -----------------
def test_hidden_probe_is_cached_charged_as_prefill_only_and_feeds_the_router(world, base_cfg, tmp_path):
    import numpy as np
    from adaptive_rag.cache import DiskCache, CachedLLM
    from adaptive_rag.components import MeteredLLM, CostMeter
    from adaptive_rag.embedding import QueryEmbedder
    from adaptive_rag import prompts as Pr
    ret, llm, qas = world
    cl = CachedLLM(llm._llm if hasattr(llm, "_llm") else llm, DiskCache(str(tmp_path / "c.jsonl")), "m")
    p = Pr.answer_prompt(qas[0].question, [])
    a, b = cl.hidden(p), cl.hidden(p)
    assert np.allclose(a.vec, b.vec) and a.prompt_tokens == b.prompt_tokens
    m = CostMeter(); ml = MeteredLLM(cl, m); ml.hidden(p)
    assert m.prompt_tokens > 0 and m.completion_tokens == 0 and m.agent_calls == 0   # prefill only: no generation, not an agent call
    H = np.stack([cl.hidden(Pr.answer_prompt(q.question, [])).vec for q in qas[:40]])
    E = QueryEmbedder(None).fit_vectors(H)
    assert E.project(H[0]).shape == (8,)


def test_hidden_gain_router_charges_the_probe_and_runs(world, base_cfg):
    from adaptive_rag.methods import build_gain_router
    ret, llm, qas = world
    items = [QAItem(q.question, q.gold, q.hops, [], str(i), "mock") for i, q in enumerate(qas[:50])]
    pipe = build_gain_router(ret, llm, base_cfg, items[:40], hidden=True)
    plain = build_gain_router(ret, llm, base_cfg, items[:40], hidden=False)
    e1, e0 = pipe.run(items[41].question, items[41].gold, lam=3.0), plain.run(items[41].question, items[41].gold, lam=3.0)
    assert e1.cost_raw["tokens"] >= e0.cost_raw["tokens"] and e1.cost_raw["agent_calls"] == e0.cost_raw["agent_calls"]


# ---- v8: nested-CV tuned router, experiment grid, per-dataset breakdown ----------------------------------------------
def test_tuned_router_is_nested_and_not_worse_than_a_bad_default():
    import numpy as np
    from adaptive_rag.ceiling import run_ceiling
    rng = np.random.default_rng(2)
    n = 240
    x = rng.normal(size=(n, 4))
    Q = np.zeros((n, 2)); C = np.tile([0.0, 0.5], (n, 1))
    Q[:, 0] = (x[:, 0] > 0) * 0.6; Q[:, 1] = 0.55
    res = run_ceiling(Q, C, {"f": x}, [0.2], repeats=1, n_boot=100, predictors=("ridge", "tuned"))["0.2"]["routers"]
    assert "tuned:f" in res and res["tuned:f"]["captured"] > 0.4


def test_grid_file_creates_resumable_experiments(tmp_path):
    import json, subprocess, sys
    g = tmp_path / "g.json"
    g.write_text(json.dumps({"experiments": [{"name": "a", "llm": "x/y", "retriever": "hybrid", "n_hotpot": 10, "tau": 0.5, "load_4bit": True, "seeds": [0]}]}))
    r = subprocess.run([sys.executable, "scripts/run_everything.py", "--out", str(tmp_path / "o"), "--backend", "mock", "--dry_run", "--grid", str(g), "--only", "grid_a"], capture_output=True, text=True)
    assert r.returncode == 0 and "[run] grid_a" in r.stdout and "--retriever hybrid" in r.stdout and "--tau 0.5" in r.stdout and "--load_4bit" in r.stdout


def test_sync_hf_never_raises_without_token_or_network(tmp_path):
    import sys
    sys.path.insert(0, "scripts")
    import importlib, sync_hf
    importlib.reload(sync_hf)
    (tmp_path / "x.txt").write_text("hi")
    assert sync_hf.push(str(tmp_path), "nobody/does-not-exist-xyz") in (True, False)      # returns, does not raise
    assert sync_hf.pull(str(tmp_path / "o"), "nobody/does-not-exist-xyz") in (True, False)


def test_orchestrator_accepts_hf_repo_flag_in_dry_run(tmp_path):
    import subprocess, sys
    r = subprocess.run([sys.executable, "scripts/run_everything.py", "--out", str(tmp_path / "o"), "--backend", "mock", "--dry_run", "--hf_repo", "u/r", "--only", "oracle"], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and "[run] oracle" in r.stdout
