"""Datasets -> (QAItem list, passage corpus).

Practical Colab setting: the corpus is the POOL of paragraphs that ship with the sampled
questions (HotpotQA 'distractor' contexts; SQuAD contexts). This is far smaller than the
full-Wikipedia setting used in some papers, so absolute numbers are NOT comparable with them;
state this in the paper's limitations.

Mixing single-hop (SQuAD) with multi-hop (HotpotQA) gives the query-difficulty
heterogeneity that adaptive allocation needs; HotpotQA alone is all 2-hop.
"""
from __future__ import annotations
import hashlib, json, random
from dataclasses import dataclass, field
from .types import Passage


@dataclass
class QAItem:
    question: str
    gold: object                 # str or list of acceptable answers
    hops: int
    support: list = field(default_factory=list)   # pids of gold paragraphs (for evidence recall)
    qid: str = ""
    source: str = ""


def _pid(title: str, text: str) -> str:
    return hashlib.sha1(f"{title}\x1f{text}".encode("utf-8")).hexdigest()[:12]


def parse_hotpot(rec: dict, source: str = "hotpotqa", hops=None):
    """Accepts the HF format (context={'title':[..],'sentences':[[..]]}, supporting_facts={'title':[..],..})
    and the official JSON format (context=[[title,[sents]],..], supporting_facts=[[title,sid],..])."""
    ctx = rec["context"]
    if isinstance(ctx, dict):
        paras = list(zip(ctx["title"], ctx["sentences"]))
    else:
        paras = [(t, s) for t, s in ctx]
    sf = rec["supporting_facts"]
    sup_titles = set(sf["title"]) if isinstance(sf, dict) else {t for t, _ in sf}
    out, support = [], []
    for title, sents in paras:
        text = " ".join(s.strip() for s in sents)
        pid = _pid(title, text)
        out.append((pid, f"{title}. {text}"))
        if title in sup_titles:
            support.append(pid)
    ev = rec.get("evidences")
    n_hops = hops or (max(2, min(4, len(ev))) if isinstance(ev, list) and ev else 2)
    item = QAItem(rec["question"], rec["answer"], n_hops, support, str(rec.get("id", rec.get("_id", ""))), source)
    return item, out


def parse_squad(rec: dict):
    title, ctx = rec.get("title", ""), rec["context"]
    pid = _pid(title, ctx)
    gold = list(dict.fromkeys(rec["answers"]["text"]))
    return QAItem(rec["question"], gold, 1, [pid], str(rec.get("id", "")), "squad"), [(pid, f"{title}. {ctx}")]


def parse_musique(rec: dict):
    """Official MuSiQue-Ans jsonl record: paragraphs=[{idx,title,paragraph_text,is_supporting}], question,
    answer, answer_aliases, question_decomposition (its length = number of hops, 2-4)."""
    out, support = [], []
    for p in rec["paragraphs"]:
        title, text = p.get("title", ""), p["paragraph_text"]
        pid = _pid(title, text)
        out.append((pid, f"{title}. {text}"))
        if p.get("is_supporting"):
            support.append(pid)
    gold = list(dict.fromkeys([rec["answer"]] + list(rec.get("answer_aliases") or [])))
    hops = max(2, len(rec.get("question_decomposition") or [1, 2]))
    return QAItem(rec["question"], gold, hops, support, str(rec.get("id", "")), "musique"), out


def load_wiki2_records(n, seed=0, path=None, split="validation"):
    """2WikiMultihopQA: official dev.json via `path`, else Hugging Face `kamelliao/2wikimultihopqa` (same schema as HF HotpotQA).
    NOT executed in the authoring sandbox - if it fails on Colab, download dev.json from github.com/Alab-NII/2wikimultihop."""
    if path:
        recs = json.load(open(path, encoding="utf-8"))
        random.Random(seed).shuffle(recs)
        return recs[:n]
    try:
        from datasets import load_dataset
        ds = load_dataset("kamelliao/2wikimultihopqa", split=split, trust_remote_code=True)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError("Could not load 2WikiMultihopQA from Hugging Face. Download dev.json from "
                           "github.com/Alab-NII/2wikimultihop and pass --wiki2_path. Original error: " + repr(e))
    return [ds[int(i)] for i in random.Random(seed).sample(range(len(ds)), min(n, len(ds)))]


def load_musique_records(n, seed=0, path=None):
    """`path`: official musique_ans_v1.0_dev.jsonl; else Hugging Face `dgslibisey/MuSiQue` (validation split).
    NOT executed in the authoring sandbox - check the first run."""
    if not path:
        try:
            from datasets import load_dataset
            ds = load_dataset("dgslibisey/MuSiQue", split="validation")
            recs = [ds[int(i)] for i in range(len(ds))]
            recs = [r for r in recs if r.get("answerable", True)]
            random.Random(seed).shuffle(recs)
            return recs[:n]
        except Exception as e:  # noqa: BLE001
            raise RuntimeError("Could not load MuSiQue from Hugging Face. Download musique_ans_v1.0_dev.jsonl "
                               "(github.com/StonyBrookNLP/musique) and pass --musique_path. Original error: " + repr(e))
    recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    recs = [r for r in recs if r.get("answerable", True)]
    random.Random(seed).shuffle(recs)
    return recs[:n]


def build_corpus(paragraphs) -> list:
    seen, corpus = set(), []
    for pid, text in paragraphs:
        if pid not in seen:
            seen.add(pid)
            corpus.append(Passage(pid, text))
    return corpus


def load_hotpot_records(n, seed=0, path=None, split="validation"):
    if path:                                     # official JSON (e.g. hotpot_dev_distractor_v1.json)
        recs = json.load(open(path, encoding="utf-8"))
        random.Random(seed).shuffle(recs)
        return recs[:n]
    try:
        from datasets import load_dataset
        ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split=split)
    except Exception as e:                       # noqa: BLE001
        raise RuntimeError(
            "Could not load HotpotQA from Hugging Face (newer `datasets` versions dropped script-based "
            "datasets). Fix: `pip install 'datasets<4'`, or download the official hotpot_dev_distractor_v1.json "
            "and pass hotpot_path=...  Original error: " + repr(e))
    return [ds[int(i)] for i in random.Random(seed).sample(range(len(ds)), n)]


def load_squad_records(n, seed=0, split="validation"):
    from datasets import load_dataset
    ds = load_dataset("rajpurkar/squad", split=split)
    return [ds[int(i)] for i in random.Random(seed).sample(range(len(ds)), n)]


def build_mixed_benchmark(n_hotpot=400, n_squad=200, seed=0, hotpot_path=None, n_musique=0, musique_path=None, n_wiki2=0, wiki2_path=None):
    items, paras = [], []
    for r in load_hotpot_records(n_hotpot, seed, hotpot_path):
        it, ps = parse_hotpot(r)
        items.append(it); paras += ps
    for r in (load_wiki2_records(n_wiki2, seed, wiki2_path) if n_wiki2 else []):
        it, ps = parse_hotpot(r, source="2wiki")
        items.append(it); paras += ps
    for r in (load_musique_records(n_musique, seed, musique_path) if n_musique else []):
        it, ps = parse_musique(r)
        items.append(it); paras += ps
    for r in (load_squad_records(n_squad, seed) if n_squad else []):
        it, ps = parse_squad(r)
        items.append(it); paras += ps
    return items, build_corpus(paras)


def split_items(items, fracs=(0.6, 0.15, 0.25), seed=0):
    """Stratified (by source) train / val / test split."""
    rng = random.Random(seed)
    tr, va, te = [], [], []
    for src in sorted({i.source for i in items}):
        grp = [i for i in items if i.source == src]
        rng.shuffle(grp)
        a, b = int(len(grp) * fracs[0]), int(len(grp) * (fracs[0] + fracs[1]))
        tr += grp[:a]; va += grp[a:b]; te += grp[b:]
    for g in (tr, va, te):
        rng.shuffle(g)
    return tr, va, te
