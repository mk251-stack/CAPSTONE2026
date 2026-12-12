"""P2 in the four-configuration study must be the original zero-inventory netting."""
import math

import pytest

from experiments.alternative_configs import models
from src.strategies.p1_baseline import generate_schedule
from src.strategies.p2_netting import run_p2


@pytest.fixture(scope="module")
def scenario():
    return generate_schedule(7, 0.5)[1]


def test_p2_wrapper_reproduces_source_p2(scenario):
    source, _ = run_p2(scenario)
    wrapped, _ = models.run_p2_netting(scenario)
    assert len(source) == len(wrapped)
    for a, b in zip(source, wrapped):
        for key in ("external_buy_shares", "external_sell_shares", "new_impact", "old_impact",
                    "fee_dollars", "current_impact_cost_dollars", "old_impact_cost_dollars",
                    "total_cost_dollars"):
            assert math.isclose(b[key], a[key], rel_tol=1e-12, abs_tol=1e-12)


def test_p2_never_holds_inventory(scenario):
    for row in models.run_p2_netting(scenario)[0]:
        assert row["desk_inventory_start"] == 0.0
        assert row["desk_inventory_end"] == 0.0
        x = row["external_buy_shares"] - row["external_sell_shares"]
        assert math.isclose(x, row["scheduled_buy_shares"] - row["scheduled_sell_shares"], abs_tol=1e-9)
        # P2 trades exactly its known need, so it can never trade against it.
        assert x * row["known_net_need"] >= 0


def test_c4_changes_only_p2_reported_cost(scenario):
    signed, _ = models.run_p2_netting(scenario)
    absolute, _ = models.run_p2_netting(scenario, absolute_impact=True)
    for s, a in zip(signed, absolute):
        assert a["external_buy_shares"] == s["external_buy_shares"]
        assert a["external_sell_shares"] == s["external_sell_shares"]
        x = a["external_buy_shares"] - a["external_sell_shares"]
        expected = abs(x * (a["new_impact"] + a["old_impact"])) / 100
        assert math.isclose(a["total_cost_dollars"], a["fee_dollars"] + expected, rel_tol=1e-12, abs_tol=1e-12)
    assert sum(r["total_cost_dollars"] for r in absolute) >= sum(r["total_cost_dollars"] for r in signed)
