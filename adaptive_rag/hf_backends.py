"""Real backends: HuggingFace chat LLM + Contriever/FAISS dense retriever.

NOTE: these classes follow the same interfaces as the mocks but were NOT executed in the
authoring sandbox (no GPU, no model downloads). Run `scripts/run_real.py --stage smoke` first.
Colab T4 notes: T4 has no bfloat16 -> use float16; a 7B model does not fit in fp16 -> use
Qwen2.5-3B-Instruct (fp16) or load_in_4bit=True for 7B.
Requires: torch, transformers, accelerate, faiss-cpu (+ bitsandbytes for 4-bit).
"""
from __future__ import annotations
import os
import numpy as np
from .components import LLMResult
from .types import Passage


class HFLLM:
    def __init__(self, model_name="Qwen/Qwen2.5-3B-Instruct", dtype="float16", load_in_4bit=False, device_map="auto"):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.tok = AutoTokenizer.from_pretrained(model_name)
        kw = dict(device_map=device_map)
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        else:
            kw["torch_dtype"] = getattr(torch, dtype)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **kw).eval()

    hidden_layer_frac = 0.66          # which layer's last-token state is used as the prompt-only probe

    def hidden(self, prompt: str):
        """Hidden state of the last prompt token (middle-upper layer) from ONE forward pass over the prompt: no generation."""
        import torch
        from .components import HiddenResult
        enc = self.tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                           tokenize=True, return_tensors="pt", return_dict=True, enable_thinking=False)
        ids = enc["input_ids"].to(self.model.device)
        mask = enc.get("attention_mask")
        mask = mask.to(self.model.device) if mask is not None else None
        with torch.no_grad():
            out = self.model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        hs = out.hidden_states
        idx = max(1, int(round((len(hs) - 1) * self.hidden_layer_frac)))
        return HiddenResult(hs[idx][0, -1].float().cpu().numpy(), int(ids.shape[1]))

    def generate(self, prompt: str, max_tokens: int = 128) -> LLMResult:
        import torch
        # Newer transformers versions return a BatchEncoding (dict-like) from apply_chat_template, older ones a
        # tensor; return_dict=True gives the dict form on both. (Fix found by the author on Colab.)
        enc = self.tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                           tokenize=True, return_tensors="pt", return_dict=True,
                                           enable_thinking=False)     # Qwen3-style "thinking" off; other templates ignore the flag
        input_ids = enc["input_ids"].to(self.model.device)
        mask = enc.get("attention_mask")
        mask = mask.to(self.model.device) if mask is not None else None
        with torch.no_grad():
            gen = self.model.generate(input_ids=input_ids, attention_mask=mask, max_new_tokens=max_tokens,
                                      do_sample=False, pad_token_id=self.tok.eos_token_id,
                                      output_scores=True, return_dict_in_generate=True)
        out = gen.sequences
        new = out[0, input_ids.shape[1]:]
        lp = None
        try:                      # confidence = mean log-prob of the greedily generated tokens (X-Router-style draft NLL, negated)
            ts = self.model.compute_transition_scores(gen.sequences, gen.scores, normalize_logits=True)[0]
            ts = ts[: len(new)]
            lp = float(ts.float().mean().cpu()) if len(ts) else None
        except Exception:         # never let a confidence signal break generation
            lp = None
        text = self.tok.decode(new, skip_special_tokens=True).strip()
        if "</think>" in text:                    # drop any reasoning block a thinking-style model still emits
            text = text.split("</think>")[-1].strip()
        return LLMResult(text, int(input_ids.shape[1]), int(len(new)), logprob=lp)


class BM25Index:
    """Small pure-python BM25 (k1=1.5, b=0.75) with an inverted index; fine for corpora of a few ten thousand passages."""

    def __init__(self, texts, k1=1.5, b=0.75):
        import re, math
        from collections import Counter
        self._re, self.k1, self.b = re.compile(r"[a-z0-9]+"), k1, b
        self.docs = [Counter(self._re.findall(t.lower())) for t in texts]
        self.len = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.avg = float(self.len.mean()) if len(self.len) else 1.0
        self.inv = {}
        for i, d in enumerate(self.docs):
            for w, tf in d.items():
                self.inv.setdefault(w, []).append((i, tf))
        n = len(texts)
        self.idf = {w: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for w, p in self.inv.items()}

    def search(self, query, k):
        sc = {}
        for w in set(self._re.findall(query.lower())):
            for i, tf in self.inv.get(w, ()):
                sc[i] = sc.get(i, 0.0) + self.idf[w] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return sorted(sc.items(), key=lambda kv: -kv[1])[:k]


class HybridRetriever:
    """Dense retriever + BM25, fused with reciprocal-rank fusion (RRF). Scores are RRF scores normalised to max 1."""

    def __init__(self, dense, passages, n_each=30, rrf_k=60):
        self.dense, self.passages, self.n_each, self.rrf_k = dense, list(passages), n_each, rrf_k
        self.bm25 = BM25Index([p.text for p in self.passages])
        self.by_pid = {p.pid: p for p in self.passages}

    def search(self, query, k):
        from dataclasses import replace
        fused, seen = {}, {}
        for r, p in enumerate(self.dense.search(query, self.n_each)):
            fused[p.pid] = fused.get(p.pid, 0.0) + 1.0 / (self.rrf_k + r + 1)
            seen[p.pid] = p
        for r, (i, _s) in enumerate(self.bm25.search(query, self.n_each)):
            p = self.passages[i]
            fused[p.pid] = fused.get(p.pid, 0.0) + 1.0 / (self.rrf_k + r + 1)
            seen.setdefault(p.pid, p)
        top = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
        mx = top[0][1] if top else 1.0
        return [replace(seen[pid], score=float(s / mx)) for pid, s in top]

    def embed_queries(self, texts):
        return self.dense.embed_queries(texts)


RETRIEVER_PRESETS = {      # pooling / normalisation / prefixes as documented by each model (UNTESTED here except contriever)
    "contriever": dict(model_name="facebook/contriever-msmarco", pooling="mean", normalize=False),
    "bge": dict(model_name="BAAI/bge-base-en-v1.5", pooling="cls", normalize=True,
                q_prefix="Represent this sentence for searching relevant passages: "),
    "e5": dict(model_name="intfloat/e5-base-v2", pooling="mean", normalize=True, q_prefix="query: ", p_prefix="passage: "),
    "hybrid": dict(model_name="facebook/contriever-msmarco", pooling="mean", normalize=False),   # dense part; BM25 + RRF added by make_retriever()
}


def make_retriever(name, corpus, emb_cache_path=None):
    """Build the dense retriever for preset `name`; 'hybrid' wraps Contriever with BM25 via reciprocal-rank fusion."""
    dense = ContrieverFaissRetriever(corpus, emb_cache_path=emb_cache_path, **RETRIEVER_PRESETS[name])
    return HybridRetriever(dense, corpus) if name == "hybrid" else dense


class ContrieverFaissRetriever:
    """Dense retriever + FAISS inner-product index. Defaults reproduce Contriever-MSMARCO; see RETRIEVER_PRESETS for BGE / E5."""

    def __init__(self, passages, model_name="facebook/contriever-msmarco", device=None, batch_size=64,
                 max_len=256, emb_cache_path=None, pooling="mean", normalize=False, q_prefix="", p_prefix=""):
        import torch, faiss
        from transformers import AutoTokenizer, AutoModel
        self.passages = passages
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.enc = AutoModel.from_pretrained(model_name).to(self.device).eval()
        if self.device == "cuda":
            self.enc.half()
        self.bs, self.max_len = batch_size, max_len
        self.pooling, self.normalize, self.q_prefix, self.p_prefix = pooling, normalize, q_prefix, p_prefix
        if emb_cache_path and os.path.exists(emb_cache_path):
            emb = np.load(emb_cache_path)
            assert len(emb) == len(passages), "embedding cache does not match the corpus; delete it"
        else:
            emb = np.concatenate([self._embed([p.text for p in passages[i:i + batch_size]], query=False)
                                  for i in range(0, len(passages), batch_size)])
            if emb_cache_path:
                os.makedirs(os.path.dirname(os.path.abspath(emb_cache_path)), exist_ok=True)
                np.save(emb_cache_path, emb)
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(np.ascontiguousarray(emb, dtype=np.float32))

    def _embed(self, texts, query=True):
        import torch
        pre = self.q_prefix if query else self.p_prefix
        b = self.tok([pre + t for t in texts], padding=True, truncation=True, max_length=self.max_len, return_tensors="pt").to(self.device)
        with torch.no_grad():
            h = self.enc(**b).last_hidden_state
        if self.pooling == "cls":
            v = h[:, 0]
        else:
            m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
            v = (h * m).sum(1) / m.sum(1)                              # Contriever: mean pooling
        v = v.float().cpu().numpy()
        if self.normalize:
            v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
        return v

    def embed_queries(self, texts):
        return np.concatenate([self._embed(list(texts[i:i + 64]), query=True) for i in range(0, len(texts), 64)])

    def search(self, query: str, k: int):
        s, idx = self.index.search(np.ascontiguousarray(self._embed([query]), dtype=np.float32), k)
        return [Passage(self.passages[i].pid, self.passages[i].text, float(sc)) for sc, i in zip(s[0], idx[0]) if i >= 0]
