import json, os, pytest
from adaptive_rag.cache import DiskCache, CachedLLM, CachedRetriever
from adaptive_rag.components import MeteredLLM, MeteredRetriever
from adaptive_rag.cost import CostMeter
from adaptive_rag.data import parse_hotpot, parse_squad, build_corpus, split_items, QAItem
from adaptive_rag.evaluate import run_method, summarize
from adaptive_rag.pipeline import AdaptivePipeline, PipelineConfig
from adaptive_rag.controllers import FixedController
from adaptive_rag.types import Tier
from adaptive_rag.methods import calibrate_cost_config

HF_REC = {"id": "h1", "question": "Which is older, A or B?", "answer": "A",
          "context": {"title": ["A", "B", "C"], "sentences": [["A is old.", "Very."], ["B is new."], ["C is odd."]]},
          "supporting_facts": {"title": ["A", "B"], "sent_id": [0, 0]}}
OFF_REC = {"_id": "h2", "question": "Q?", "answer": "X",
           "context": [["A", ["A is old.", "Very."]], ["B", ["B is new."]]], "supporting_facts": [["A", 0]]}


def test_parse_hotpot_both_formats():
    it, paras = parse_hotpot(HF_REC)
    assert it.hops == 2 and len(paras) == 3 and len(it.support) == 2 and it.source == "hotpotqa"
    assert paras[0][1] == "A. A is old. Very."
    it2, p2 = parse_hotpot(OFF_REC)
    assert it2.qid == "h2" and len(it2.support) == 1
    assert it2.support[0] == p2[0][0]


def test_parse_squad_and_corpus_dedup():
    rec = {"id": "s1", "title": "T", "context": "Ctx text.", "question": "Q?", "answers": {"text": ["x", "x", "y"], "answer_start": [0, 0, 1]}}
    it, ps = parse_squad(rec)
    assert it.hops == 1 and it.gold == ["x", "y"] and it.support == [ps[0][0]]
    assert len(build_corpus(ps + ps)) == 1


def test_split_is_stratified_and_disjoint():
    items = [QAItem(f"q{i}", "a", 2, [], str(i), "hotpotqa") for i in range(40)] + \
            [QAItem(f"s{i}", "a", 1, [], str(i), "squad") for i in range(20)]
    tr, va, te = split_items(items)
    assert len(tr) + len(va) + len(te) == 60
    assert not ({i.question for i in tr} & {i.question for i in te})
    assert {i.source for i in te} == {"hotpotqa", "squad"}


def test_disk_cache_persists_and_replays_charges(world, tmp_path):
    ret, llm, qas = world
    path = str(tmp_path / "c.jsonl")
    cache = DiskCache(path)
    cl, cr = CachedLLM(llm, cache, "m"), CachedRetriever(ret, cache, "r")
    m1 = CostMeter()
    a = MeteredLLM(cl, m1).generate("[ANSWER]\nQuestion: What is the founder of zz1?\nEvidence:\n- (none)\nx")
    h = MeteredRetriever(cr, m1).search(qas[0].question, 3)
    assert cache.misses == 2 and cache.hits == 0
    cache2 = DiskCache(path)                                   # fresh process: loads from disk
    m2 = CostMeter()
    b = MeteredLLM(CachedLLM(llm, cache2, "m"), m2).generate("[ANSWER]\nQuestion: What is the founder of zz1?\nEvidence:\n- (none)\nx")
    h2 = MeteredRetriever(CachedRetriever(ret, cache2, "r"), m2).search(qas[0].question, 3)
    assert cache2.hits == 2 and cache2.misses == 0
    assert (a.text, h[0].pid) == (b.text, h2[0].pid)
    assert m1.tokens == m2.tokens and m1.latency_s == pytest.approx(m2.latency_s) and m1.retrieval_calls == m2.retrieval_calls == 1


def test_disk_cache_survives_truncated_last_line(tmp_path):
    p = tmp_path / "c.jsonl"
    p.write_text(json.dumps({"k": "a", "v": 1}) + "\n" + '{"k": "b", "v"')
    assert DiskCache(str(p)).mem == {"a": 1}


def test_cached_pipeline_gives_identical_episode(world, base_cfg, tmp_path):
    ret, llm, qas = world
    cache = DiskCache(str(tmp_path / "c.jsonl"))
    pipe = AdaptivePipeline(CachedRetriever(ret, cache), CachedLLM(llm, cache), FixedController(Tier.MULTI), base_cfg)
    q = next(x for x in qas if x.hops == 2)
    e1, e2 = pipe.run(q.question, q.gold), pipe.run(q.question, q.gold)
    assert e1.answer == e2.answer and e1.cost_raw["tokens"] == e2.cost_raw["tokens"]
    assert cache.hits > 0


def test_evidence_recall_attached(world, base_cfg):
    ret, llm, qas = world
    q = qas[0]
    item = QAItem(q.question, q.gold, q.hops, support=["p-not-there"])
    pipe = AdaptivePipeline(ret, llm, FixedController(Tier.BASIC), base_cfg)
    s = summarize(run_method(pipe, [item]))
    assert s["evidence_recall"] == 0.0


def test_calibrate_cost_config_makes_multi_cost_about_one(world, base_cfg):
    ret, llm, qas = world
    cfg = calibrate_cost_config(ret, llm, base_cfg, qas, n=20)
    base_cfg.cost = cfg
    from adaptive_rag.methods import fixed_pipelines
    e = [fixed_pipelines(ret, llm, base_cfg)[int(Tier.MULTI)].run(q.question, q.gold) for q in qas[:20]]
    assert sum(x.cost for x in e) / 20 == pytest.approx(sum(cfg.weights.values()), rel=1e-3)


# ---- regression tests for the failures found on the first real run (small LLM misbehaviour) -----------
class ScriptedLLM:
    """Wraps the mock LLM but overrides the answer to chosen prompt types, to simulate a misbehaving small model."""
    def __init__(self, inner, overrides):
        self.inner, self.overrides = inner, overrides

    def generate(self, prompt, max_tokens=128):
        tag = prompt.split("]", 1)[0][1:]
        if tag in self.overrides:
            from adaptive_rag.components import LLMResult
            return LLMResult(self.overrides[tag], len(prompt.split()), 1)
        return self.inner.generate(prompt, max_tokens)


def test_multi_tier_still_retrieves_when_planner_says_done_on_empty_evidence(world, base_cfg):
    ret, llm, qas = world
    bad = ScriptedLLM(llm, {"PLAN": "DONE"})
    q = next(x for x in qas if x.hops == 1)
    e = AdaptivePipeline(ret, bad, FixedController(Tier.MULTI), base_cfg).run(q.question, q.gold)
    assert e.cost_raw["retrieval_calls"] >= 1 and len(e.evidence_pids) > 0


def test_moderate_filter_cannot_empty_the_evidence(world, base_cfg):
    ret, llm, qas = world
    for out in ("NONE", "None of the passages are relevant.", "garbage", "99"):
        bad = ScriptedLLM(llm, {"FILTER": out})
        e = AdaptivePipeline(ret, bad, FixedController(Tier.MODERATE), base_cfg).run(qas[0].question, qas[0].gold)
        assert len(e.evidence_pids) >= 2


def test_calibration_refuses_a_broken_multi_tier(world, base_cfg):
    ret, llm, qas = world
    # planner that never makes progress AND returns nothing retrievable: simulate with a retriever returning no hits
    class NoHits:
        def search(self, q, k): return []
    with pytest.raises(RuntimeError, match="looks broken"):
        calibrate_cost_config(NoHits(), llm, base_cfg, qas, n=10)


def test_no_retrieval_control_runs_with_empty_evidence(world, base_cfg):
    from adaptive_rag.components import NullRetriever
    ret, llm, qas = world
    base_cfg.use_stop_loop = False          # one round, like the diagnose control
    e = AdaptivePipeline(NullRetriever(), llm, FixedController(Tier.BASIC), base_cfg).run(qas[0].question, qas[0].gold)
    assert e.evidence_pids == [] and e.cost_raw["retrieval_calls"] == 1 and e.answer == "unknown"


# ---- regression tests for the 2nd real run: planner answered DONE at once, so MULTI == BASIC + wasted calls ----
def test_plan_prompt_without_done_option_does_not_offer_done():
    from adaptive_rag import prompts as P
    assert "Reply DONE only" not in P.plan_prompt("q?", [], allow_done=False)
    assert "Reply DONE only" in P.plan_prompt("q?", [], allow_done=True)


def test_multi_min_steps_withholds_done_option_until_enough_searches(world):
    from adaptive_rag.tiers import TierConfig, TierExecutor
    ret, llm, qas = world
    q = next(x for x in qas if x.hops >= 2)
    ex = TierExecutor(ret, llm, TierConfig(multi_min_steps=2)); ex.log = []
    ex.run(Tier.MULTI, q.question, [])
    assert [r["allow_done"] for r in ex.log][:2] == [False, False]
    assert not ex.last_planner_done or len(ex.log) > 2      # a DONE is only trusted after >= 2 planner-driven searches
