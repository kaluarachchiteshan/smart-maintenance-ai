"""Maintenance economics for RUL-driven decisions.

A remaining-useful-life (RUL) model gives a point estimate plus a prediction
interval. Treating the time-to-failure ``T`` as a normal distribution truncated
at zero, this module answers:

* How likely is the asset to fail before cycle ``t``?
* What is the expected cost of planning maintenance at ``t``?
* Which ``t`` minimises the long-run cost per cycle of useful life (the classic
  age-replacement trade-off between wasting remaining life and risking failure)?
* How much does a predictive policy save compared with running to failure?

Time is measured in the same unit as the RUL prediction (cycles or days).
All functions are pure and depend only on :mod:`math`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "CostModel",
    "MaintenancePlan",
    "RulDistribution",
    "SavingsReport",
    "cost_rate",
    "expected_cost",
    "expected_cycle_length",
    "failure_probability",
    "normal_cdf",
    "normal_ppf",
    "optimal_maintenance_time",
    "savings_vs_run_to_failure",
]

_SQRT2 = math.sqrt(2.0)
_INTEGRATION_STEPS = 400


def normal_cdf(x: float, mean: float = 0.0, sigma: float = 1.0) -> float:
    """Cumulative distribution function of ``N(mean, sigma**2)`` evaluated at ``x``."""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    return 0.5 * (1.0 + math.erf((x - mean) / (sigma * _SQRT2)))


def normal_ppf(p: float) -> float:
    """Inverse CDF (quantile) of the standard normal distribution.

    Solved by bisection on :func:`normal_cdf`; accurate to ~1e-12, which is far
    tighter than any RUL interval warrants.
    """
    if not 0.0 < p < 1.0:
        raise ValueError("p must lie strictly between 0 and 1")
    lo, hi = -40.0, 40.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if normal_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-13:
            break
    return 0.5 * (lo + hi)


@dataclass(frozen=True, slots=True)
class CostModel:
    """Cost parameters of one asset class.

    Attributes:
        preventive_cost: Parts and labour of a planned intervention.
        corrective_cost: Parts and labour of repairing after an unplanned failure.
        downtime_cost_per_hour: Lost production per hour the asset is down.
        preventive_downtime_hours: Downtime caused by a planned intervention.
        corrective_downtime_hours: Downtime caused by an unplanned failure.
    """

    preventive_cost: float
    corrective_cost: float
    downtime_cost_per_hour: float = 0.0
    preventive_downtime_hours: float = 0.0
    corrective_downtime_hours: float = 0.0

    def __post_init__(self) -> None:
        for name in (
            "preventive_cost",
            "corrective_cost",
            "downtime_cost_per_hour",
            "preventive_downtime_hours",
            "corrective_downtime_hours",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")

    @property
    def total_preventive(self) -> float:
        """Full cost of one planned intervention, downtime included."""
        return self.preventive_cost + self.downtime_cost_per_hour * self.preventive_downtime_hours

    @property
    def total_corrective(self) -> float:
        """Full cost of one unplanned failure, downtime included."""
        return self.corrective_cost + self.downtime_cost_per_hour * self.corrective_downtime_hours


@dataclass(frozen=True, slots=True)
class RulDistribution:
    """Remaining-useful-life prediction expressed as a normal distribution.

    The standard deviation is derived from the prediction interval
    ``[lower, upper]`` at two-sided ``confidence``: ``sigma = (upper - lower) / (2 z)``
    with ``z = ppf((1 + confidence) / 2)``. Asymmetric intervals are therefore
    summarised by their average half-width. The distribution is truncated at
    zero, because an asset cannot fail in the past.

    Attributes:
        mean: Point estimate of the remaining life.
        lower: Lower bound of the prediction interval.
        upper: Upper bound of the prediction interval.
        confidence: Two-sided coverage of the interval, e.g. ``0.9``.
    """

    mean: float
    lower: float
    upper: float
    confidence: float = 0.9

    def __post_init__(self) -> None:
        if not 0.0 < self.confidence < 1.0:
            raise ValueError("confidence must lie strictly between 0 and 1")
        if not self.lower <= self.mean <= self.upper:
            raise ValueError("expected lower <= mean <= upper")
        if self.upper <= self.lower:
            raise ValueError("prediction interval must have positive width")

    @classmethod
    def from_sigma(cls, mean: float, sigma: float, confidence: float = 0.9) -> RulDistribution:
        """Build a distribution from a mean and standard deviation."""
        if sigma <= 0:
            raise ValueError("sigma must be positive")
        half = normal_ppf(0.5 + confidence / 2.0) * sigma
        return cls(mean=mean, lower=mean - half, upper=mean + half, confidence=confidence)

    @property
    def sigma(self) -> float:
        """Standard deviation implied by the prediction interval."""
        z = normal_ppf(0.5 + self.confidence / 2.0)
        return (self.upper - self.lower) / (2.0 * z)

    @property
    def survival_at_zero(self) -> float:
        """Untruncated probability mass above zero, used for truncation."""
        return 1.0 - normal_cdf(0.0, self.mean, self.sigma)


def failure_probability(rul: RulDistribution, t: float) -> float:
    """Probability that the asset fails before time ``t`` (``P(T < t)``).

    Uses the zero-truncated normal, so the result is 0 at ``t <= 0`` and tends
    to 1 as ``t`` grows. Monotonically non-decreasing in ``t``.
    """
    if t <= 0:
        return 0.0
    sigma = rul.sigma
    base = normal_cdf(0.0, rul.mean, sigma)
    mass = 1.0 - base
    if mass <= 0.0:
        return 1.0
    return min(1.0, max(0.0, (normal_cdf(t, rul.mean, sigma) - base) / mass))


def expected_cost(rul: RulDistribution, costs: CostModel, t: float) -> float:
    """Expected cost of one renewal cycle when maintenance is planned at ``t``.

    With probability ``F(t)`` the asset fails first and incurs the corrective
    cost; otherwise the planned intervention is performed:
    ``E[C] = Cp * (1 - F(t)) + Cf * F(t)`` with downtime included in both terms.
    """
    p_fail = failure_probability(rul, t)
    return costs.total_preventive * (1.0 - p_fail) + costs.total_corrective * p_fail


def expected_cycle_length(rul: RulDistribution, t: float, elapsed: float = 0.0) -> float:
    """Expected useful life obtained when maintenance is planned at ``t``.

    Equals ``elapsed + E[min(T, t)] = elapsed + integral_0^t (1 - F(u)) du``,
    evaluated with the trapezoidal rule. ``elapsed`` is the life already
    consumed before the prediction was made (cycles since last renewal).
    """
    if elapsed < 0:
        raise ValueError("elapsed must be non-negative")
    if t <= 0:
        return elapsed
    h = t / _INTEGRATION_STEPS
    total = 0.5 * (1.0 + (1.0 - failure_probability(rul, t)))
    for i in range(1, _INTEGRATION_STEPS):
        total += 1.0 - failure_probability(rul, i * h)
    return elapsed + total * h


def cost_rate(rul: RulDistribution, costs: CostModel, t: float, elapsed: float = 0.0) -> float:
    """Expected cost per unit of useful life when maintaining at ``t``.

    This is the renewal-reward objective of the age-replacement policy:
    ``expected_cost / expected_cycle_length``. It is ``inf`` when the cycle has
    zero expected length.
    """
    length = expected_cycle_length(rul, t, elapsed)
    if length <= 0:
        return math.inf
    return expected_cost(rul, costs, t) / length


@dataclass(frozen=True, slots=True)
class MaintenancePlan:
    """Optimal planned-maintenance time and its economics.

    Attributes:
        time: Recommended time (from now) to perform maintenance.
        failure_probability: ``P(T < time)``.
        expected_cost: Expected cost of the cycle.
        expected_cycle_length: Expected useful life of the cycle.
        cost_rate: Expected cost per unit of useful life.
    """

    time: float
    failure_probability: float
    expected_cost: float
    expected_cycle_length: float
    cost_rate: float


def _plan_at(rul: RulDistribution, costs: CostModel, t: float, elapsed: float) -> MaintenancePlan:
    length = expected_cycle_length(rul, t, elapsed)
    cost = expected_cost(rul, costs, t)
    return MaintenancePlan(
        time=t,
        failure_probability=failure_probability(rul, t),
        expected_cost=cost,
        expected_cycle_length=length,
        cost_rate=cost / length if length > 0 else math.inf,
    )


def optimal_maintenance_time(
    rul: RulDistribution,
    costs: CostModel,
    *,
    elapsed: float = 0.0,
    step: float = 1.0,
    horizon: float | None = None,
) -> MaintenancePlan:
    """Find the maintenance time minimising the expected cost per cycle of life.

    Performs a grid search over ``step, 2*step, ..., horizon`` followed by a
    golden-section refinement around the best grid point. When failures are
    much more expensive than planned work the optimum lies well before the
    mean RUL; when they cost the same it tends towards the end of the horizon.

    Args:
        rul: RUL distribution of the asset.
        costs: Cost parameters.
        elapsed: Life already consumed since the last renewal.
        step: Grid resolution in time units.
        horizon: Latest time considered; defaults to ``mean + 4 sigma``.

    Returns:
        The best :class:`MaintenancePlan` found.
    """
    if step <= 0:
        raise ValueError("step must be positive")
    end = horizon if horizon is not None else rul.mean + 4.0 * rul.sigma
    if end <= 0:
        raise ValueError("horizon must be positive")
    step = min(step, end)

    n = max(1, math.floor(end / step))
    grid = [step * k for k in range(1, n + 1)]
    if grid[-1] < end:
        grid.append(end)
    rates = [cost_rate(rul, costs, t, elapsed) for t in grid]
    best = min(range(len(grid)), key=rates.__getitem__)

    lo = grid[best - 1] if best > 0 else grid[best] * 1e-3
    hi = grid[best + 1] if best + 1 < len(grid) else grid[best]
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c, d = b - inv_phi * (b - a), a + inv_phi * (b - a)
    fc, fd = cost_rate(rul, costs, c, elapsed), cost_rate(rul, costs, d, elapsed)
    for _ in range(60):
        if b - a < 1e-6 * max(1.0, end):
            break
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - inv_phi * (b - a)
            fc = cost_rate(rul, costs, c, elapsed)
        else:
            a, c, fc = c, d, fd
            d = a + inv_phi * (b - a)
            fd = cost_rate(rul, costs, d, elapsed)
    refined = 0.5 * (a + b)
    candidates = [grid[best], refined]
    t_best = min(candidates, key=lambda t: cost_rate(rul, costs, t, elapsed))
    return _plan_at(rul, costs, t_best, elapsed)


@dataclass(frozen=True, slots=True)
class SavingsReport:
    """Comparison of predictive maintenance against run-to-failure.

    Attributes:
        plan: The optimal predictive plan.
        run_to_failure_cost_rate: Expected cost per unit of life when running to failure.
        predictive_cost_rate: Expected cost per unit of life under the plan.
        savings_per_unit_time: Difference of the two rates (positive means savings).
        savings_fraction: Savings relative to the run-to-failure rate, in ``[0, 1]``
            when predictive is cheaper.
        savings_per_cycle: Savings over one expected run-to-failure life.
    """

    plan: MaintenancePlan
    run_to_failure_cost_rate: float
    predictive_cost_rate: float
    savings_per_unit_time: float
    savings_fraction: float
    savings_per_cycle: float


def _truncated_mean(rul: RulDistribution) -> float:
    """Mean of the zero-truncated normal time-to-failure."""
    sigma = rul.sigma
    alpha = -rul.mean / sigma
    mass = 1.0 - normal_cdf(alpha)
    if mass <= 0.0:
        return 0.0
    pdf = math.exp(-0.5 * alpha * alpha) / math.sqrt(2.0 * math.pi)
    return rul.mean + sigma * pdf / mass


def savings_vs_run_to_failure(
    rul: RulDistribution,
    costs: CostModel,
    *,
    elapsed: float = 0.0,
    step: float = 1.0,
    horizon: float | None = None,
) -> SavingsReport:
    """Quantify the benefit of maintaining at the optimal time instead of on failure.

    Run-to-failure always pays the corrective cost and obtains the full life
    ``elapsed + E[T]``; the predictive policy uses :func:`optimal_maintenance_time`.
    """
    plan = optimal_maintenance_time(rul, costs, elapsed=elapsed, step=step, horizon=horizon)
    rtf_life = elapsed + _truncated_mean(rul)
    rtf_rate = costs.total_corrective / rtf_life if rtf_life > 0 else math.inf
    saving = rtf_rate - plan.cost_rate
    fraction = saving / rtf_rate if rtf_rate > 0 and math.isfinite(rtf_rate) else 0.0
    return SavingsReport(
        plan=plan,
        run_to_failure_cost_rate=rtf_rate,
        predictive_cost_rate=plan.cost_rate,
        savings_per_unit_time=saving,
        savings_fraction=fraction,
        savings_per_cycle=saving * rtf_life,
    )
