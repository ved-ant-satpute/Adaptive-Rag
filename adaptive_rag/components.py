"""Interfaces for the frozen retriever / LLM and metering wrappers."""
from __future__ import annotations
import time
from dataclasses import dataclass
from typing import Optional
from typing import Protocol
from .types import Passage
from .cost import CostMeter


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: Optional[float] = None   # set by CachedLLM so replayed calls are charged their original latency
    logprob: Optional[float] = None     # mean log-prob per generated token (confidence signal; None if unavailable)


class LLM(Protocol):
    def generate(self, prompt: str, max_tokens: int = 128) -> LLMResult: ...


class Retriever(Protocol):
    def search(self, query: str, k: int) -> list: ...


@dataclass
class HiddenResult:
    """Prompt-only forward pass (NO generation): hidden state of the last prompt token at a middle layer."""
    vec: object
    prompt_tokens: int = 0
    latency_s: Optional[float] = None


class MeteredLLM:
    """role='agent' counts as an agent call; role='answer' (final answer) only adds tokens/latency."""

    def __init__(self, llm: LLM, meter: CostMeter):
        self._llm, self.meter = llm, meter

    def generate(self, prompt: str, max_tokens: int = 128, role: str = "agent") -> LLMResult:
        t0 = time.perf_counter()
        r = self._llm.generate(prompt, max_tokens)
        lat = r.latency_s if getattr(r, "latency_s", None) is not None else \
            time.perf_counter() - t0 + getattr(self._llm, "sim_latency", 0.0)
        self.meter.latency_s += lat
        self.meter.prompt_tokens += r.prompt_tokens
        self.meter.completion_tokens += r.completion_tokens
        if role == "agent":
            self.meter.agent_calls += 1
        return r


    def hidden(self, prompt: str) -> "HiddenResult":
        """Charged as prefill tokens + latency only (one forward pass, no generated tokens, not an agent call)."""
        t0 = time.perf_counter()
        r = self._llm.hidden(prompt)
        lat = r.latency_s if getattr(r, "latency_s", None) is not None else time.perf_counter() - t0 + getattr(self._llm, "sim_latency", 0.0)
        self.meter.latency_s += lat
        self.meter.prompt_tokens += r.prompt_tokens
        return r


class MeteredRetriever:
    def __init__(self, retriever: Retriever, meter: CostMeter):
        self._r, self.meter = retriever, meter

    def search(self, query: str, k: int) -> list:
        t0 = time.perf_counter()
        out = self._r.search(query, k)
        lat = getattr(self._r, "last_latency", None)       # CachedRetriever replays recorded latency
        self.meter.latency_s += lat if lat is not None else time.perf_counter() - t0 + getattr(self._r, "sim_latency", 0.0)
        self.meter.retrieval_calls += 1
        return out


class NullRetriever:
    """Returns nothing. Used for the no-retrieval control: how much does the frozen LLM answer from memory alone?"""
    def search(self, query: str, k: int) -> list:
        return []
