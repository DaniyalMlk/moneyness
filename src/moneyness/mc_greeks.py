"""Greeks from a simulation, estimated on the paths that price the option.

The obvious way to get a hedge ratio out of a simulation is to run it twice,
once with the spot bumped, and difference the prices. With independent random
numbers the noise of both runs lands in the difference and is divided by the
bump, so a small bump is all noise and a large one is all bias. With common
random numbers the noise mostly cancels, but the bias and the choice of bump
remain, and gamma, a second difference, is worse on both counts.

This module instead differentiates the estimator. Three decisions shape it.

**Delta and vega are pathwise.** Every path of geometric Brownian motion is a
smooth function of the spot and the volatility, ``S_t = S exp((b - v^2/2) t +
v W_t)``, so the payoff's derivative along the path can be averaged directly:

    d S_t / d S = S_t / S
    d S_t / d v = S_t (W_t - v t)

The derivative of ``max(x - K, 0)`` is the indicator ``x > K``, which exists
everywhere except at a single point of probability zero, and the payoff is
Lipschitz, so exchanging the derivative and the expectation is justified and
the estimator is unbiased. It is also the lowest-variance estimator of the
three standard families for these payoffs.

**Gamma is pathwise delta differentiated through a likelihood ratio.** The
pathwise trick cannot be applied twice: delta's payoff is the indicator, whose
derivative is a point mass at the strike that no path ever lands on, so a
pathwise gamma is zero on every path and wrong in expectation. Instead, the
pathwise delta ``Y / S`` is differentiated through the density of the first
increment. Given the first monitored price ``S_1`` the rest of the path does
not depend on ``S``, and the score of ``S_1``'s lognormal density in ``S`` is
``z_1 / (S v sqrt(dt))``, which gives

    gamma = E[ Y / S^2 (z_1 / (v sqrt(dt)) - 1) ]

with ``Y`` the discounted indicator times the payoff's underlying, ``dt`` the
first monitoring interval and ``z_1`` the normal that drove it. The weight is
large when ``dt`` is small, so an Asian gamma gets noisier as its fixings get
denser; the suite measures how much.

**No control variate.** The price's controls have known means; the Greeks of
those controls would need their own closed forms, and the one control whose
Greeks are easy, the terminal price, has a delta of exactly ``e^{(b-r)T}`` and
a gamma and vega of zero, which makes it a weak control for gamma and none at
all for vega. Every :class:`~moneyness.monte_carlo.Estimate` here reports
``control`` as ``None``, and ``settings.control`` is not read.

Antithetic pairing is applied to every estimator as the price applies it, so
the standard errors are computed on pairs, the independent unit.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from .bsm import Inputs, OptionType
from .monte_carlo import Estimate, Settings, _check, _normal, _path, _summarise

__all__ = [
    "SimulatedGreeks",
    "asian_greeks",
    "european_greeks",
]


@dataclass(frozen=True, slots=True)
class SimulatedGreeks:
    """A simulated price and its hedge ratios, all from one set of paths.

    Attributes:
        value: The price, without a control variate. On the same settings it is
            identical to :func:`moneyness.monte_carlo.european` or
            :func:`moneyness.monte_carlo.asian` with ``control=False``, because
            it is the same estimator on the same draws.
        delta: ``dV/dS``.
        gamma: ``d^2V/dS^2``.
        vega: ``dV/dv``, per unit of volatility, as
            :func:`moneyness.greeks.vega` defines it.
        steps: Monitoring dates, one for a European.
    """

    value: Estimate
    delta: Estimate
    gamma: Estimate
    vega: Estimate
    steps: int


def _estimate(samples: list[float], paths: int) -> Estimate:
    return _summarise(samples, None, 0.0, None, paths)


def _simulate(
    inputs: Inputs,
    option: OptionType,
    steps: int,
    settings: Settings,
    geometric: bool,
) -> SimulatedGreeks:
    """Price, delta, gamma and vega of an average-price option over ``steps`` fixings.

    One fixing at expiry is a European, so both public functions come here and
    the European is not a second implementation that could drift from this one.
    Both averages scale with the spot, so delta's weight is the same for both;
    vega's differs, because the arithmetic average weights each fixing's
    sensitivity by its level and the geometric one weights them equally.
    """
    _check(inputs)
    if steps < 1:
        raise ValueError(f"steps must be at least 1, got {steps}")
    discount = inputs.discount
    sign = option.sign
    strike = inputs.strike
    spot = inputs.spot
    vol = inputs.vol
    dt = inputs.time / steps
    root_dt = math.sqrt(dt)
    first_weight = 1.0 / (vol * root_dt)

    def sample(draw: Sequence[float]) -> tuple[float, float, float, float]:
        levels = _path(inputs, draw)
        if geometric:
            average = math.exp(math.fsum(math.log(x) for x in levels) / steps)
        else:
            average = math.fsum(levels) / steps
        payoff = discount * max(sign * (average - strike), 0.0)
        if sign * (average - strike) <= 0.0:
            return payoff, 0.0, 0.0, 0.0
        # Brownian motion at each fixing, rebuilt from the same normals that
        # drew the path, so the vega weight and the path cannot disagree.
        brownian = 0.0
        sensitivity = 0.0
        for index, (level, z) in enumerate(zip(levels, draw, strict=True), start=1):
            brownian += root_dt * z
            exposure = brownian - vol * index * dt
            sensitivity += exposure if geometric else level * exposure
        underlying = discount * sign * average
        delta = underlying / spot
        gamma = underlying / (spot * spot) * (draw[0] * first_weight - 1.0)
        scale = discount * sign * (average if geometric else 1.0)
        vega = scale * sensitivity / steps
        return payoff, delta, gamma, vega

    rng = random.Random(settings.seed)
    columns: tuple[list[float], list[float], list[float], list[float]] = ([], [], [], [])
    for _ in range(settings.samples):
        draw = [_normal(rng) for _ in range(steps)]
        values = sample(draw)
        if settings.antithetic:
            mirrored = sample([-z for z in draw])
            values = (
                (values[0] + mirrored[0]) / 2.0,
                (values[1] + mirrored[1]) / 2.0,
                (values[2] + mirrored[2]) / 2.0,
                (values[3] + mirrored[3]) / 2.0,
            )
        for column, entry in zip(columns, values, strict=True):
            column.append(entry)

    paths = settings.samples * (2 if settings.antithetic else 1)
    value, delta, gamma, vega = (_estimate(column, paths) for column in columns)
    return SimulatedGreeks(value, delta, gamma, vega, steps)


def european_greeks(
    inputs: Inputs, option: OptionType, settings: Settings | None = None
) -> SimulatedGreeks:
    """Delta, gamma and vega of a European option, by simulation.

    The closed forms are in :mod:`moneyness.greeks`, so this is not how a
    vanilla's Greeks would be computed. It is the check on the estimators: the
    answer is known, so the estimates and their standard errors can be held to
    it before the same code is trusted on the Asian, where nothing is known.

    Args:
        inputs: The option and its market.
        option: Call or put.
        settings: Simulation settings. ``control`` is not read; see the module
            docstring.

    Returns:
        A :class:`SimulatedGreeks` with ``steps`` equal to one.

    Raises:
        ValueError: If time, volatility or spot is not positive.
    """
    return _simulate(inputs, option, 1, settings or Settings(), False)


def asian_greeks(
    inputs: Inputs,
    option: OptionType,
    steps: int,
    settings: Settings | None = None,
    *,
    geometric: bool = False,
) -> SimulatedGreeks:
    """Delta, gamma and vega of an arithmetic-average option, by simulation.

    Args:
        inputs: The option and its market.
        option: Call or put.
        steps: Monitoring dates, equally spaced, the last at expiry. One is a
            European.
        settings: Simulation settings. ``control`` is not read; see the module
            docstring.
        geometric: Average geometrically instead. Only useful as a check: the
            geometric Asian has a closed form,
            :func:`moneyness.monte_carlo.geometric_asian`, so its Greeks are
            known, and the same estimators can be held to them on a path with
            more than one fixing.

    Returns:
        A :class:`SimulatedGreeks`.

    Raises:
        ValueError: If ``steps`` is below one, or time, volatility or spot is
            not positive.
    """
    return _simulate(inputs, option, steps, settings or Settings(), geometric)
