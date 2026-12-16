import pytest

from tests.simulate import run_simulations


@pytest.mark.asyncio
async def test_all_32_caller_scenarios_pass():
    summary = await run_simulations(live=False)
    assert summary["total_scenarios"] >= 30
    assert summary["failed"] == 0, f"Simulation failures: {summary['failures']}"
    assert summary["order_accuracy"] == 1.0
    assert summary["completion_rate"] == 1.0
