import numpy as np
from adaptive_rag.types import Tier
from adaptive_rag.methods import build_baselines, fixed_pipelines, train_proposed
from adaptive_rag.evaluate import run_method, summarize
from adaptive_rag.controllers import SoftmaxController
from adaptive_rag.pipeline import AdaptivePipeline


def by_hops(qas, h):
    return [q for q in qas if q.hops == h]


def test_multi_solves_deep_questions_basic_does_not(world, base_cfg):
    ret, llm, qas = world
    fx = fixed_pipelines(ret, llm, base_cfg)
    deep = by_hops(qas, 3)[:30]
    q_basic = summarize(run_method(fx[Tier.BASIC], deep))["F1"]
    q_multi = summarize(run_method(fx[Tier.MULTI], deep))["F1"]
    assert q_multi > 0.9 and q_basic < 0.3


def test_basic_solves_one_hop_cheaply(world, base_cfg):
    ret, llm, qas = world
    fx = fixed_pipelines(ret, llm, base_cfg)
    easy = by_hops(qas, 1)[:30]
    sb, sm = (summarize(run_method(fx[t], easy)) for t in (Tier.BASIC, Tier.MULTI))
    assert sb["F1"] > 0.9
    assert sb["cost"] < sm["cost"]


def test_cost_accounting_consistent(world, base_cfg):
    ret, llm, qas = world
    fx = fixed_pipelines(ret, llm, base_cfg)
    e = fx[Tier.BASIC].run(qas[0].question, qas[0].gold)
    assert e.cost_raw["retrieval_calls"] == 1 and e.cost_raw["agent_calls"] == 0
    e = fx[Tier.MODERATE].run(qas[0].question, qas[0].gold)
    assert e.cost_raw["agent_calls"] == 1
    assert e.cost > 0 and e.reward == e.quality - base_cfg.lam * e.cost


def test_stop_loop_terminates_and_respects_max_rounds(world, base_cfg):
    ret, llm, qas = world
    base_cfg.max_rounds = 2
    pipe = build_baselines(ret, llm, base_cfg)["heuristic_with_stop_loop"]
    for q in qas[:40]:
        assert pipe.run(q.question, q.gold).rounds <= 2


def test_budget_forces_stop(world, base_cfg):
    ret, llm, qas = world
    base_cfg.budget = 1e-6
    pipe = build_baselines(ret, llm, base_cfg)["heuristic_with_stop_loop"]
    e = pipe.run(by_hops(qas, 4)[0].question, "x")
    assert e.rounds == 1 and e.trace[-1]["why"] == "budget"


def test_high_lambda_stops_earlier_than_low_lambda(world, base_cfg):
    ret, llm, qas = world
    deep = by_hops(qas, 4)[:20]
    rounds = {}
    for lam in (0.0, 50.0):
        base_cfg.lam = lam
        pipe = build_baselines(ret, llm, base_cfg)["heuristic_with_stop_loop"]
        # force weak first tier so the stop/continue decision matters
        from adaptive_rag.controllers import FixedController
        pipe.controller = type("C", (), {"select": lambda s, st, rng=None, explore=False:
                                         (Tier.BASIC if st.round_idx == 0 else Tier.MULTI, __import__("adaptive_rag.types", fromlist=["Step"]).Step(None, 0))})()
        rounds[lam] = np.mean([pipe.run(q.question, q.gold).rounds for q in deep])
    assert rounds[50.0] < rounds[0.0]


def test_training_improves_over_untrained(world, base_cfg):
    ret, llm, qas = world
    tr, va = qas[:120], qas[120:180]
    cfg = base_cfg
    cfg.lam = 0.5
    untrained = AdaptivePipeline(ret, llm, SoftmaxController(cfg.max_rounds, cfg.budget), cfg)
    r0 = summarize(run_method(untrained, va), lam=cfg.lam)["reward"]
    pipe, hist = train_proposed(ret, llm, cfg, 0.5, tr, va, epochs=8, seed=0)
    r1 = summarize(run_method(pipe, va), lam=cfg.lam)["reward"]
    assert r1 > r0
    assert max(h["val_reward"] for h in hist) >= hist[0]["val_reward"]


def test_determinism(world, base_cfg):
    ret, llm, qas = world
    p = build_baselines(ret, llm, base_cfg)["heuristic_with_stop_loop"]
    a = [p.run(q.question, q.gold).answer for q in qas[:20]]
    b = [p.run(q.question, q.gold).answer for q in qas[:20]]
    assert a == b


def test_learned_policy_matches_hand_designed_reference(world, base_cfg):
    """On the synthetic world a simple 'Basic if easy else Multi' rule is near-optimal; RL should match it."""
    from adaptive_rag.controllers import Controller
    from adaptive_rag.types import Step
    ret, llm, qas = world

    class Ref(Controller):
        def select(self, s, rng=None, explore=False):
            t = Tier.BASIC if (s.round_idx == 0 and s.complexity.score < 0.4) else Tier.MULTI
            return t, Step(None, int(t))

    cfg = base_cfg
    cfg.lam = 0.5
    tr, va, te = qas[:120], qas[120:160], qas[160:]
    ref = summarize(run_method(AdaptivePipeline(ret, llm, Ref(), cfg), te), lam=0.5)["reward"]
    pipe, _ = train_proposed(ret, llm, cfg, 0.5, tr, va, epochs=15, seed=0)
    got = summarize(run_method(pipe, te), lam=0.5)["reward"]
    assert got >= 0.97 * ref
