"""Per-ticket telemetry. Latency is measured; tokens/cost come from the provider's usage field when an LLM is used.
Without an LLM call, tokens and cost are exactly 0 (nothing was spent), and the model name says so."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from solution.config import Settings

FALLBACK_MODEL = "local-extractive-no-llm"


@dataclass
class Telemetry:
    start: float = field(default_factory=time.perf_counter)
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = FALLBACK_MODEL
    llm_calls: int = 0

    def add_llm(self, usage: dict | None, model: str):
        self.llm_calls += 1
        self.model = model
        if usage:
            self.input_tokens += int(usage.get("prompt_tokens", 0))
            self.output_tokens += int(usage.get("completion_tokens", 0))

    def finish(self, s: Settings) -> dict:
        cost = (self.input_tokens * s.price_in_per_1m + self.output_tokens * s.price_out_per_1m) / 1_000_000
        return {
            "latency_ms": round((time.perf_counter() - self.start) * 1000, 1),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": round(cost, 6),
            "model": self.model,
        }
