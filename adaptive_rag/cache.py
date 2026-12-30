"""Disk-backed memoisation for LLM and retriever calls.

Why: real LLM calls are slow and Colab sessions disconnect. RL training re-visits the same
(query, evidence) states thousands of times; with greedy decoding the output is deterministic,
so each distinct call is computed once and replayed afterwards. Replayed calls are still
CHARGED their originally measured tokens and latency, so cost accounting is unchanged.
The cache is an append-only .jsonl file (put it on Google Drive to survive disconnects).
"""
from __future__ import annotations
import atexit, hashlib, json, os, shutil, threading, time
from .components import LLMResult
from .types import Passage


class DiskCache:
    """`mirror`: optional second path (e.g. on Google Drive). The cache then lives on fast local disk and is copied to the
    mirror every `mirror_every` seconds and at exit; on start the larger of the two files wins. Writing straight to a
    Drive-mounted file can lose recent entries when the runtime is killed; the mirror copy is atomic (tmp + replace)."""

    def __init__(self, path=None, mirror=None, mirror_every=120):
        self.path, self.mem, self._fh, self.mirror = path, {}, None, mirror
        self._last_synced = -1
        if path and mirror:
            os.makedirs(os.path.dirname(os.path.abspath(mirror)), exist_ok=True)
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            if os.path.exists(mirror) and (not os.path.exists(path) or os.path.getsize(mirror) > os.path.getsize(path)):
                shutil.copyfile(mirror, path)
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    for line in f:
                        try:
                            r = json.loads(line)
                            self.mem[r["k"]] = r["v"]
                        except (json.JSONDecodeError, KeyError):
                            pass          # half-written last line after a crash
            self._fh = open(path, "a", encoding="utf-8")
        self.hits = self.misses = 0
        if path and mirror:
            atexit.register(self.sync)
            t = threading.Thread(target=self._loop, args=(mirror_every,), daemon=True)
            t.start()

    @staticmethod
    def key(*parts) -> str:
        return hashlib.sha1("\x1f".join(map(str, parts)).encode("utf-8")).hexdigest()

    def get(self, k):
        v = self.mem.get(k)
        self.hits += v is not None
        self.misses += v is None
        return v

    def put(self, k, v):
        self.mem[k] = v
        if self._fh:
            self._fh.write(json.dumps({"k": k, "v": v}) + "\n")
            self._fh.flush()

    def _loop(self, every):
        while True:
            time.sleep(every)
            self.sync()

    def sync(self):
        """Copy the local cache to the mirror if it changed (safe to call any time)."""
        try:
            if not self.mirror or not self.path or not os.path.exists(self.path):
                return
            size = os.path.getsize(self.path)
            if size == self._last_synced:
                return
            tmp = self.mirror + ".tmp"
            shutil.copyfile(self.path, tmp)
            os.replace(tmp, self.mirror)
            self._last_synced = size
        except Exception:
            pass                      # a failed sync must never crash an experiment


def make_cache(default_path, shared_path=None):
    """Cache factory used by the scripts. If env RAG_LOCAL_CACHE_DIR is set (Colab), keep the working copy on local disk
    and mirror it to `shared_path or default_path` (a Drive path)."""
    target = shared_path or default_path
    local_dir = os.environ.get("RAG_LOCAL_CACHE_DIR")
    if local_dir:
        os.makedirs(local_dir, exist_ok=True)
        return DiskCache(os.path.join(local_dir, "cache_" + hashlib.sha1(target.encode()).hexdigest()[:8] + ".jsonl"), mirror=target)
    return DiskCache(target)


class CachedLLM:
    def __init__(self, llm, cache: DiskCache, name: str = ""):
        self._llm, self._c, self._name = llm, cache, name

    def generate(self, prompt: str, max_tokens: int = 128) -> LLMResult:
        k = DiskCache.key("llm", self._name, max_tokens, prompt)
        v = self._c.get(k)
        if v is None:
            t0 = time.perf_counter()
            r = self._llm.generate(prompt, max_tokens)
            lat = time.perf_counter() - t0 + getattr(self._llm, "sim_latency", 0.0)
            v = {"t": r.text, "p": r.prompt_tokens, "c": r.completion_tokens, "l": lat, "g": getattr(r, "logprob", None)}
            self._c.put(k, v)
        return LLMResult(v["t"], v["p"], v["c"], latency_s=v["l"], logprob=v.get("g"))


    def hidden(self, prompt: str):
        import numpy as np
        from .components import HiddenResult
        k = DiskCache.key("hid", self._name, prompt)
        v = self._c.get(k)
        if v is None:
            t0 = time.perf_counter()
            r = self._llm.hidden(prompt)
            lat = time.perf_counter() - t0 + getattr(self._llm, "sim_latency", 0.0)
            v = {"v": np.round(np.asarray(r.vec, dtype=float), 4).tolist(), "p": r.prompt_tokens, "l": lat}
            self._c.put(k, v)
        return HiddenResult(np.asarray(v["v"], dtype=float), v["p"], latency_s=v["l"])


class CachedRetriever:
    def __init__(self, retriever, cache: DiskCache, name: str = ""):
        self._r, self._c, self._name = retriever, cache, name
        self.last_latency = None

    def search(self, query: str, k: int):
        key = DiskCache.key("ret", self._name, k, query)
        v = self._c.get(key)
        if v is None:
            t0 = time.perf_counter()
            hits = self._r.search(query, k)
            lat = time.perf_counter() - t0 + getattr(self._r, "sim_latency", 0.0)
            v = {"h": [[p.pid, p.text, p.score] for p in hits], "l": lat}
            self._c.put(key, v)
        self.last_latency = v["l"]
        return [Passage(pid, text, score) for pid, text, score in v["h"]]
