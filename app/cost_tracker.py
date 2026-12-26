"""Provider usage and configurable cost estimation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class UsageRecord:
    """Provider-reported usage for one enrichment request and its retry, if any."""

    model: str | None
    input_tokens: int | None
    output_tokens: int | None
    estimated_cost_usd: float | None
    duration_seconds: float = 0.0

    @property
    def available(self) -> bool:
        return self.input_tokens is not None and self.output_tokens is not None

    @property
    def total_tokens(self) -> int | None:
        if not self.available:
            return None
        return (self.input_tokens or 0) + (self.output_tokens or 0)


def estimate_cost(
    input_tokens: int | None,
    output_tokens: int | None,
    input_cost_per_million: float | None,
    output_cost_per_million: float | None,
) -> float | None:
    """Estimate cost only when provider usage and both configured prices exist."""

    if input_tokens is None or output_tokens is None:
        return None
    if input_cost_per_million is None or output_cost_per_million is None:
        return None
    amount = (input_tokens / 1_000_000) * input_cost_per_million
    amount += (output_tokens / 1_000_000) * output_cost_per_million
    return round(amount, 8)


class CostTracker:
    """Accumulate only measured usage; unavailable values remain unavailable."""

    def __init__(self, input_cost_per_million: float | None, output_cost_per_million: float | None) -> None:
        self.input_cost_per_million = input_cost_per_million
        self.output_cost_per_million = output_cost_per_million
        self.records: list[UsageRecord] = []

    def add(self, record: UsageRecord) -> None:
        self.records.append(record)

    @property
    def usage_available(self) -> bool:
        return bool(self.records) and all(record.available for record in self.records)

    def totals(self) -> tuple[int | None, int | None, int | None, float | None]:
        if not self.records or not self.usage_available:
            return None, None, None, None
        input_tokens = sum(record.input_tokens or 0 for record in self.records)
        output_tokens = sum(record.output_tokens or 0 for record in self.records)
        total = input_tokens + output_tokens
        if all(record.estimated_cost_usd is not None for record in self.records):
            cost = round(sum(record.estimated_cost_usd or 0 for record in self.records), 8)
        else:
            cost = estimate_cost(
                input_tokens,
                output_tokens,
                self.input_cost_per_million,
                self.output_cost_per_million,
            )
        return input_tokens, output_tokens, total, cost
