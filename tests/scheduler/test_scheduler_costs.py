import itertools
import math

import pytest

from smart_maintenance.scheduler.costs import (
    CostModel,
    RulDistribution,
    cost_rate,
    expected_cost,
    expected_cycle_length,
    failure_probability,
    normal_cdf,
    normal_ppf,
    optimal_maintenance_time,
    savings_vs_run_to_failure,
)

RUL = RulDistribution(mean=100.0, lower=80.0, upper=120.0, confidence=0.9)
EXPENSIVE_FAILURE = CostModel(
    preventive_cost=1_000.0,
    corrective_cost=10_000.0,
    downtime_cost_per_hour=500.0,
    preventive_downtime_hours=4.0,
    corrective_downtime_hours=48.0,
)


def test_normal_cdf_reference_values():
    assert normal_cdf(0.0) == pytest.approx(0.5)
    assert normal_cdf(1.959964) == pytest.approx(0.975, abs=1e-6)
    assert normal_cdf(110.0, 100.0, 10.0) == pytest.approx(0.841345, abs=1e-6)


@pytest.mark.parametrize("p", [0.01, 0.05, 0.5, 0.9, 0.975, 0.999])
def test_normal_ppf_inverts_cdf(p):
    assert normal_cdf(normal_ppf(p)) == pytest.approx(p, abs=1e-10)


def test_normal_ppf_rejects_bounds():
    with pytest.raises(ValueError):
        normal_ppf(0.0)
    with pytest.raises(ValueError):
        normal_ppf(1.0)


def test_sigma_derived_from_interval():
    # 90% two-sided interval half-width is 1.6449 sigma.
    assert RUL.sigma == pytest.approx(20.0 / 1.644854, rel=1e-5)
    rebuilt = RulDistribution.from_sigma(100.0, RUL.sigma, 0.9)
    assert rebuilt.lower == pytest.approx(80.0)
    assert rebuilt.upper == pytest.approx(120.0)


def test_rul_validation():
    with pytest.raises(ValueError):
        RulDistribution(mean=10.0, lower=12.0, upper=20.0)
    with pytest.raises(ValueError):
        RulDistribution(mean=10.0, lower=5.0, upper=15.0, confidence=1.0)


def test_cost_model_totals_and_validation():
    assert EXPENSIVE_FAILURE.total_preventive == 3_000.0
    assert EXPENSIVE_FAILURE.total_corrective == 34_000.0
    with pytest.raises(ValueError):
        CostModel(preventive_cost=-1.0, corrective_cost=1.0)


def test_failure_probability_is_monotonic_and_bounded():
    times = [0, 10, 50, 80, 100, 120, 150, 300]
    probs = [failure_probability(RUL, t) for t in times]
    assert probs[0] == 0.0
    assert all(a <= b for a, b in itertools.pairwise(probs))
    assert probs[-1] == pytest.approx(1.0)
    assert failure_probability(RUL, 100.0) == pytest.approx(0.5, abs=1e-6)
    # Interval bounds carry the stated tail mass.
    assert failure_probability(RUL, 80.0) == pytest.approx(0.05, abs=1e-6)
    assert failure_probability(RUL, 120.0) == pytest.approx(0.95, abs=1e-6)


def test_failure_probability_truncated_at_zero():
    near_failure = RulDistribution(mean=2.0, lower=0.0, upper=10.0)
    assert failure_probability(near_failure, 0.0) == 0.0
    assert 0.0 < failure_probability(near_failure, 2.0) < 1.0


def test_expected_cost_interpolates_between_preventive_and_corrective():
    early = expected_cost(RUL, EXPENSIVE_FAILURE, 1.0)
    late = expected_cost(RUL, EXPENSIVE_FAILURE, 500.0)
    assert early == pytest.approx(EXPENSIVE_FAILURE.total_preventive)
    assert late == pytest.approx(EXPENSIVE_FAILURE.total_corrective)
    mid = expected_cost(RUL, EXPENSIVE_FAILURE, 100.0)
    assert mid == pytest.approx(0.5 * (3_000.0 + 34_000.0), rel=1e-4)


def test_expected_cycle_length_limits():
    assert expected_cycle_length(RUL, 0.0) == 0.0
    assert expected_cycle_length(RUL, 50.0) == pytest.approx(50.0, rel=1e-4)
    assert expected_cycle_length(RUL, 400.0) == pytest.approx(100.0, rel=1e-3)
    assert expected_cycle_length(RUL, 50.0, elapsed=200.0) == pytest.approx(250.0, rel=1e-4)


def test_optimal_time_before_mean_when_failure_is_expensive():
    plan = optimal_maintenance_time(RUL, EXPENSIVE_FAILURE)
    assert 0.0 < plan.time < RUL.mean
    assert plan.time < RUL.lower + 5.0
    assert plan.failure_probability < 0.1
    # The optimum beats neighbouring candidates and running long.
    for t in (plan.time - 5.0, plan.time + 5.0, RUL.mean, RUL.upper):
        assert plan.cost_rate <= cost_rate(RUL, EXPENSIVE_FAILURE, t) + 1e-9


def test_optimal_time_moves_later_as_uncertainty_shrinks():
    narrow = RulDistribution(mean=100.0, lower=95.0, upper=105.0)
    wide = RulDistribution(mean=100.0, lower=60.0, upper=140.0)
    assert (
        optimal_maintenance_time(narrow, EXPENSIVE_FAILURE).time
        > optimal_maintenance_time(wide, EXPENSIVE_FAILURE).time
    )


def test_no_incentive_to_maintain_early_when_costs_equal():
    equal = CostModel(preventive_cost=1_000.0, corrective_cost=1_000.0)
    plan = optimal_maintenance_time(RUL, equal)
    assert plan.time > RUL.upper


def test_optimal_time_respects_horizon_and_step_validation():
    plan = optimal_maintenance_time(RUL, EXPENSIVE_FAILURE, horizon=40.0)
    assert plan.time <= 40.0
    with pytest.raises(ValueError):
        optimal_maintenance_time(RUL, EXPENSIVE_FAILURE, step=0.0)


def test_savings_vs_run_to_failure():
    report = savings_vs_run_to_failure(RUL, EXPENSIVE_FAILURE, elapsed=150.0)
    assert report.run_to_failure_cost_rate == pytest.approx(34_000.0 / 250.0, rel=1e-6)
    assert report.predictive_cost_rate < report.run_to_failure_cost_rate
    assert 0.0 < report.savings_fraction < 1.0
    assert report.savings_per_unit_time == pytest.approx(
        report.run_to_failure_cost_rate - report.predictive_cost_rate
    )
    assert math.isfinite(report.savings_per_cycle) and report.savings_per_cycle > 0
