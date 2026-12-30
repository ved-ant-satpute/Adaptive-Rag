#!/usr/bin/env python
"""Released C-3PO proxy checkpoint TRANSFERRED to this project's setting (not a reproduction).
Uses the authors' own search/agent code and official test settings (greedy proxy, one sample per step, max_depth 13,
10 passages per search, few-shot answer prompt, planning temperature 0.3). Swapped in: our corpus + retriever, our frozen LLM,
our F1 and cost formula. The long C-3PO answer is reduced to a short answer by the same frozen LLM for scoring (not charged)."""
import argparse, json, logging, os, random, re, sys, time
from argparse import Namespace
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from adaptive_rag.cost import CostConfig, CostMeter
from adaptive_rag.metrics import f1_score, normalize

SCALES = {"agent": 3.1, "retrieval": 2.7, "tokens": 2983.25, "latency": 5.751505}     # from the 7B dense run
EXTRACT = ("Question: {q}\n\nResponse: {a}\n\nReply with ONLY the short final answer that the response gives "
           "(a few words, no explanation).")


# Their parser reads only the first "Action: [...]" of a filter reply. The released proxy often does not emit an end
# token there and repeats that line until the token limit, so generation stops once the first list is closed.
FILTER_END = r"Action:\s*\[[^\]]*\]"


class Chat:
    """One Hugging Face model; returns (text, prompt_tokens, completion_tokens, seconds)."""

    def __init__(self, name, four_bit=False, device="cuda:0"):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
        kw = {"device_map": {"": device}, "trust_remote_code": True}
        if four_bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        else:
            kw["torch_dtype"] = torch.float16
        self.model = AutoModelForCausalLM.from_pretrained(name, **kw).eval()

    def run(self, text, temperature=0.0, max_tokens=1024, stop=None):
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList
        ids = self.tok(text, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        kw = dict(max_new_tokens=max_tokens, pad_token_id=self.tok.eos_token_id, do_sample=temperature > 0)
        if temperature > 0:
            kw.update(temperature=temperature, top_p=1.0, top_k=0)
        ends = self.model.generation_config.eos_token_id
        ends = set(ends if isinstance(ends, list) else [ends]) | {self.tok.eos_token_id, self.tok.convert_tokens_to_ids("<|im_end|>")}
        kw["eos_token_id"] = sorted(e for e in ends if isinstance(e, int) and e != self.tok.unk_token_id)
        if stop:
            start, tok = ids["input_ids"].shape[1], self.tok

            class Closed(StoppingCriteria):
                def __call__(self, input_ids, scores, **_):
                    return bool(re.search(stop, tok.decode(input_ids[0, start:], skip_special_tokens=True)))

            kw["stopping_criteria"] = StoppingCriteriaList([Closed()])
        t = time.time()
        with torch.no_grad():
            out = self.model.generate(**ids, **kw)
        new = out[0, ids["input_ids"].shape[1]:]
        return self.tok.decode(new, skip_special_tokens=True), int(ids["input_ids"].shape[1]), int(len(new)), time.time() - t

    def chat(self, messages, **kw):
        return self.run(self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True), **kw)


def official_args(dataname, config_path):
    return Namespace(dataname=dataname, model_type="proxy", backend="vllm", test=True, few_shot=False, few_num=2, dict_few_num=1,
                     force_decision=False, force_action="", n_decision_sample=1, n_generate_sample=1, n_plan_sample=1,
                     n_answer_sample=1, max_iter=20, max_depth=13, max_documents=10, max_query_length=100, decide_prompt="identity",
                     answer_eval="none", answer_temperature=0.0, answer_top_p=1.0, plan_temperature=0.3, plan_top_p=1.0,
                     temperature=0.0, top_p=1.0, top_k=-1, max_tokens=2048, llm_query_few_shot=True, search_config=config_path,
                     use_planning_cache=False, seed=42)


def load_search(repo):
    """Import the authors' Search class. Their release imports search/extract_answer_role.py but does not ship it;
    it is only used for answer extraction, which these settings switch off, so an empty class stands in."""
    import importlib, importlib.machinery, types
    sys.path.insert(0, repo)

    def stand_in(name, folder=None):      # needs a real __spec__: torch looks modules up with importlib.util.find_spec
        module = types.ModuleType(name)
        module.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=folder is not None)
        if folder:
            module.__path__ = module.__spec__.submodule_search_locations = [folder]
        sys.modules[name] = module
        return module
    # Their folders have no __init__.py, so an installed library with the same name (Kaggle has one called "tree")
    # would be imported instead. Point these names at the repository explicitly.
    for name in ("tree", "search", "prompt", "metrics", "utils"):
        for loaded in [m for m in sys.modules if m == name or m.startswith(name + ".")]:
            del sys.modules[loaded]
        folder = os.path.join(repo, name)
        if os.path.isdir(folder):
            stand_in(name, folder)
    importlib.invalidate_caches()
    if not os.path.exists(os.path.join(repo, "search", "extract_answer_role.py")):
        stub = stand_in("search.extract_answer_role")
        stub.EXTRACT_ANSWER_ROLE = type("EXTRACT_ANSWER_ROLE", (), {})
    from search.search import Search
    return Search


def answer_one(Search, args, item, proxy, llm, search_fn, cfg):
    """Run the authors' agent loop for one question. Returns answer text, cost meter and a trace."""
    meter, trace = CostMeter(), []
    data = {"id": item.qid, "question": item.question, "qa_pairs": [], "answers": [""]}      # gold is never given to the agents
    s = Search(args=args, data_item=data, tree_tag="0", tokenizer=proxy.tok)
    node2docs, proxy_tokens = {}, 0
    for _ in range(args.max_iter):
        proxy_in, llm_in = s.prepare_input(node2docs)
        for x in proxy_in:
            if x["need_generate"]:
                text, p, c, sec = proxy.run(x["template_text"], temperature=0.0, max_tokens=args.max_tokens,
                                            stop=FILTER_END if x["role"] == "RETRIEVE_AND_FILTER" else None)
                x["outputs"] = [text]
                meter.agent_calls += 1
                meter.prompt_tokens += p
                meter.completion_tokens += c
                meter.latency_s += sec
                proxy_tokens += p + c
                trace.append({"role": x["role"], "output": text[-400:], "new_tokens": c})
        for x in llm_in:
            if x["need_generate"]:
                cfg_gen = x["generate_config"]
                text, p, c, sec = llm.chat(x["message"], temperature=cfg_gen.get("temperature", 0.0), max_tokens=1024)
                x["outputs"] = [text]
                meter.agent_calls += int(x["role"] == "LLM_PLANNING")     # as in our tiers, the answering call is not an agent call
                meter.prompt_tokens += p
                meter.completion_tokens += c
                meter.latency_s += sec
                trace.append({"role": x["role"], "output": text[-400:]})
        s.postprocess_output({x["id"]: x for x in proxy_in}, {x["id"]: x for x in llm_in})
        if s.search_finish():
            break
        node_ids, queries, times = s.do_retrieve_prepare_input()
        node2docs = {}
        for nid, q, r in zip(node_ids, queries, times):
            t = time.time()
            docs = search_fn(q, 10 * (r + 1))[10 * r:]
            meter.retrieval_calls += 1
            meter.latency_s += time.time() - t
            node2docs[nid] = {"query": q, "documents": docs}
            trace.append({"role": "SEARCH", "output": q[:200], "titles": [d["title"] for d in docs]})
    answers, stack = [], [s.tree.root]
    while stack:
        node = stack.pop()
        if node.role == "QUERY_LLM":
            answers.append(node.state.output_text)
        stack.extend(node.children)
    return (answers[0] if answers else ""), meter, proxy_tokens, trace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="path to a clone of github.com/Chen-GX/C-3PO")
    ap.add_argument("--checkpoint", required=True, help="folder with the released C-3PO proxy")
    ap.add_argument("--llm", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions of each dataset (smoke test)")
    ap.add_argument("--keys", default=None, help="JSON list of question keys to run (the 7B test questions)")
    ap.add_argument("--time_budget_min", type=float, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    random.seed(42)

    repo = os.path.abspath(os.path.join(args.repo, "C-3PO"))
    import yaml
    conf = yaml.safe_load(open(os.path.join(repo, "config", "search_config.yaml")))
    for key in ("few_shot_file_name", "test_few_shot_file_name"):       # the repo lists examples it does not ship
        conf[key] = [n for n in conf[key] if n != "extract_answer"]
    config_path = os.path.abspath(os.path.join(args.out, "search_config.yaml"))
    yaml.safe_dump(conf, open(config_path, "w"))
    logging.disable(logging.INFO)
    Search = load_search(repo)

    from adaptive_rag.data import build_mixed_benchmark, load_hotpot_records, load_squad_records
    from adaptive_rag.hf_backends import make_retriever
    items, corpus = build_mixed_benchmark(500, 200, 0, None, 0, None, 0, None)          # the same 700 questions as the 7B run
    titles = {}
    for r in load_hotpot_records(500, 0):
        ctx = r["context"]
        for t, sents in zip(ctx["title"], ctx["sentences"]):
            titles[f"{t}. {' '.join(x.strip() for x in sents)}"] = t
    for r in load_squad_records(200, 0):
        titles[f"{r.get('title', '')}. {r['context']}"] = r.get("title", "")
    missing = sum(p.text not in titles for p in corpus)
    assert missing == 0, f"{missing} passages without a title"
    ret = make_retriever("contriever", corpus, os.path.join(args.out, f"emb_{len(corpus)}.npy"))

    def search_fn(q, k):
        return [{"title": titles[h.text], "text": h.text[len(titles[h.text]) + 2:]} for h in ret.search(q, k)]

    import torch
    second = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
    llm = Chat(args.llm, four_bit=True, device="cuda:0")
    proxy = Chat(args.checkpoint, device=second)
    cfg = CostConfig(scales=dict(SCALES))
    if args.limit:
        keep, seen = [], {}
        for it in items:
            seen[it.source] = seen.get(it.source, 0) + 1
            if seen[it.source] <= args.limit:
                keep.append(it)
        items = keep
    if args.keys:
        wanted = set(json.load(open(args.keys)))
        items = [it for it in items if f"{it.source}:{it.qid or it.question}" in wanted]
        assert len(items) == len(wanted), f"only {len(items)} of {len(wanted)} listed questions were found"
        print(f"running the {len(items)} listed test questions")
    path = os.path.join(args.out, "c3po.jsonl")
    done = {json.loads(l)["key"] for l in open(path)} if os.path.exists(path) else set()
    start = time.time()
    for n, it in enumerate(items):
        key = f"{it.source}:{it.qid or it.question}"
        if key in done:
            continue
        if args.time_budget_min and (time.time() - start) / 60 > args.time_budget_min:
            print("time budget reached; run again to continue")
            sys.exit(3)
        dataname = "NaturalQuestions" if it.source == "squad" else "hotpotqa"       # their single-hop / multi-hop examples
        long_answer, meter, proxy_tokens, trace = answer_one(Search, official_args(dataname, config_path), it, proxy, llm, search_fn, cfg)
        short = llm.chat([{"role": "user", "content": EXTRACT.format(q=it.question, a=long_answer)}], max_tokens=32)[0].strip() if long_answer else ""
        golds = [it.gold] if isinstance(it.gold, str) else it.gold
        rec = {"key": key, "source": it.source, "question": it.question, "gold": golds, "long_answer": long_answer, "answer": short,
               "f1": f1_score(short, it.gold) if short else 0.0,
               "contains_gold": float(any(f" {normalize(g)} " in f" {normalize(long_answer)} " for g in golds)),
               "cost": meter.normalized(cfg), "agent_calls": meter.agent_calls, "retrievals": meter.retrieval_calls,
               "tokens": meter.tokens, "proxy_tokens": proxy_tokens, "latency_s": meter.latency_s,
               "cost_without_proxy_tokens": meter.normalized(cfg) - cfg.weights["tokens"] * proxy_tokens / cfg.scales["tokens"], "trace": trace}
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if n % 20 == 0:
            print(f"{n}/{len(items)}  F1 {rec['f1']:.2f}  calls {meter.agent_calls}  searches {meter.retrieval_calls}  {(time.time() - start) / 60:.1f} min", flush=True)

    rows = [json.loads(l) for l in open(path)]
    lines = [f"C-3PO (released checkpoint, transferred): {len(rows)} questions, LLM {args.llm}"]
    for g in sorted({r['source'] for r in rows}) + [None]:
        x = [r for r in rows if g is None or r["source"] == g]
        mean = lambda k: sum(r[k] for r in x) / len(x)
        lines.append(f"  {g or 'all':9s} n={len(x)} F1={mean('f1'):.3f} gold_in_long_answer={mean('contains_gold'):.3f} cost={mean('cost'):.3f} "
                     f"calls={mean('agent_calls'):.2f} searches={mean('retrievals'):.2f} tokens={mean('tokens'):.0f} latency={mean('latency_s'):.1f}s "
                     f"no_answer={sum(not r['long_answer'] for r in x)}")
    open(os.path.join(args.out, "c3po_summary.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
