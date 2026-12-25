from app.cost_tracker import CostTracker, UsageRecord, estimate_cost


def test_cost_tracker_leaves_unavailable_usage_unreported() -> None:
    tracker = CostTracker(1.0, 2.0)
    tracker.add(UsageRecord("model", None, None, None))
    assert tracker.usage_available is False
    assert tracker.totals() == (None, None, None, None)


def test_cost_estimate_uses_configured_prices_only() -> None:
    assert estimate_cost(1_000_000, 500_000, 1.0, 2.0) == 2.0
    assert estimate_cost(100, 100, None, 2.0) is None
