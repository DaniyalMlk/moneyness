"""Lattice pricing, and the right to exercise early.

A European option is a formula. An American option is an optimal stopping
problem: at every instant the holder compares what the contract is worth if held
and what it is worth if exercised, and takes the larger. There is no closed form
for that comparison under lognormal dynamics, so the standard route is to
discretise time into layers, solve the comparison exactly on the discrete tree,
and let the layer count grow.

Three constructions are provided. All three place the same lognormal law on the
terminal node set as the layer count grows; they differ in how they split the
first two moments between the node spacing and the probabilities.

``CRR``
    Cox-Ross-Rubinstein. The spacing is symmetric in log-price, ``u = e^{v sqrt(dt)}``
    and ``d = 1/u``, and the whole of the drift is carried by the probability.
    Because ``u d = 1`` the node set recombines onto a fixed log-grid that does
    not move with the drift, which is what makes the boundary read-out below
    clean.

``JARROW_RUDD``
    The probability is pinned at one half and the drift is carried by the
    spacing instead. Equal weights make the layer a symmetric binomial, so the
    convergence to the normal limit is smoother — at the cost of a log-grid that
    shifts with the carry.

``TRINOMIAL``
    Boyle's three-branch layer, with an unchanged middle node. One extra degree
    of freedom buys a node set twice as fine in log-price for the same number of
    layers, and the middle branch means a node sits on the strike-crossing
    region at every layer rather than straddling it.

Every construction has a layer count below which it is not usable at all. The
drift over one layer is ``b dt`` and the spread is of order ``v sqrt(dt)``; when
the first outgrows the second, the risk-neutral probability leaves ``[0, 1]``
and the recursion is no longer an expectation. See :func:`min_steps`, which is
enforced rather than documented.

The error in a lattice price is ``O(1/n)`` in the layer count, but it is not a
smooth ``c/n``: it carries a large oscillating component, because what the
lattice gets wrong depends on where the strike falls relative to the terminal
node grid, and that position jumps around as ``n`` changes. Measured on a
European call at ``S=100, K=95, T=0.5, r=0.04, v=0.22``, ``n`` times the error
wanders over roughly ``[-0.5, +1.2]`` rather than settling on a constant.

That oscillation is what makes the obvious accuracy trick fail. Richardson
extrapolation assumes the error is smooth in ``1/n``; applied to a raw lattice it
amplifies the oscillation instead of cancelling it, and on the grid above it
makes the answer about twice *worse* rather than four times better.

The cure is to remove the cause. The oscillation comes from the kink in the
terminal payoff sitting between nodes, so :func:`price_lattice` can replace the
final layer with the closed-form European price one layer before expiry — the
Broadie-Detemple smoothing — which integrates the kink exactly instead of
sampling it. The error that remains is smooth, and :func:`richardson` then does
what it is supposed to do. The two are separable and both are exposed, but the
default is smoothing on, because a lattice without it is worse in every measured
case and cheaper in none.

Cash dividends
--------------

A continuous yield is the right model for an index and the wrong one for a
share that pays a known amount on a known date. The difference is not a
rounding matter for an American call, whose only reason to be exercised early
is the dividend: under a yield the incentive is spread evenly over the life,
and under a cash amount it is concentrated at one instant just before the
share goes ex.

:class:`CashDividend` records one payment, and the pricers take a schedule of
them. The model is the escrowed one: the share is the present value of the
dividends still to come plus a risky part, and the risky part is what is
lognormal and what the lattice is built on. The lattice therefore still
recombines, because the dividends are added back to each node rather than
subtracted from it, and an option that expires before a dividend is unaffected
by it. A share subtracted by a fixed amount at a node grows a tree whose
branches no longer meet, which is the reason for the escrow.

The escrow reads the volatility as that of the risky part, not of the share.
The share's own volatility is lower by the ratio of the risky part to the
share, so the two readings are close when the dividends are small next to the
price and drift apart as they grow. :func:`escrowed` returns the inputs with
the spot reduced to the risky part, :func:`~moneyness.bsm.price` of those is
the European price under the same model, and the lattice converges to it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import Enum

from .bsm import Inputs, OptionType, intrinsic, price
from .implied import Quote

__all__ = [
    "GREEK_MIN_STEPS",
    "IMPLIED_VOL_CEILING",
    "SAME_INSTANT",
    "CashDividend",
    "Exercise",
    "Lattice",
    "LatticeGreeks",
    "LatticeImplied",
    "LatticePrice",
    "boundary",
    "escrowed",
    "lattice_greeks",
    "lattice_implied_vol",
    "min_steps",
    "price_lattice",
    "richardson",
]


class Lattice(str, Enum):
    """Which discretisation of the underlying to build."""

    CRR = "crr"
    """Cox-Ross-Rubinstein: symmetric log-spacing, drift in the probability."""

    JARROW_RUDD = "jarrow-rudd"
    """Jarrow-Rudd: equal probabilities, drift in the spacing."""

    TRINOMIAL = "trinomial"
    """Boyle's trinomial: three branches, with the middle node unchanged."""

    @property
    def branches(self) -> int:
        """How many children a node has."""
        return 3 if self is Lattice.TRINOMIAL else 2


class Exercise(str, Enum):
    """When the holder may exercise."""

    EUROPEAN = "european"
    """At expiry only."""

    AMERICAN = "american"
    """At any layer of the lattice, expiry included."""


@dataclass(frozen=True, slots=True)
class CashDividend:
    """A known amount paid on a known date.

    Attributes:
        time: Year fraction from now to the ex-dividend date. Positive: a
            dividend at or before now is already out of the spot.
        amount: Cash paid per share. Non-negative.

    At a lattice node that falls exactly on ``time`` the share is taken to be
    ex, so the holder of a call who wants the dividend must exercise at the
    node before it. A layer that straddles the date is read the same way.
    """

    time: float
    amount: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.time) and math.isfinite(self.amount)):
            raise ValueError(
                f"a cash dividend has a finite time and amount, got "
                f"time={self.time!r}, amount={self.amount!r}"
            )
        if self.time <= 0.0:
            raise ValueError(
                f"a cash dividend is paid after now, got time={self.time!r}; one at or "
                "before now is already out of the spot"
            )
        if self.amount < 0.0:
            raise ValueError(f"a cash dividend is non-negative, got amount={self.amount!r}")


#: Two dates closer than this, in years, are the same instant. A layer's date is
#: ``k * dt``, and ``600 * (T / 800)`` need not equal ``0.75 * T`` to the bit,
#: so without it whether a node that falls on an ex-date is cum or ex would be
#: decided by rounding. It is about 30 microseconds.
SAME_INSTANT = 1e-12


def _still_to_come(dividends: Sequence[CashDividend], rate: float, now: float, end: float) -> float:
    """Present value at ``now`` of the dividends paid in ``(now, end]``.

    A dividend on ``now`` itself has been paid, and one on ``end`` has not.
    """
    return math.fsum(
        dividend.amount * math.exp(-rate * (dividend.time - now))
        for dividend in dividends
        if dividend.time - now > SAME_INSTANT and dividend.time - end <= SAME_INSTANT
    )


def escrowed(inputs: Inputs, dividends: Sequence[CashDividend]) -> Inputs:
    """The inputs with the spot reduced to its risky part.

    ``spot`` less the present value of every dividend paid before expiry. The
    closed-form European price of these inputs is the European price of the
    option on the dividend-paying share, under the escrowed model the lattice
    uses. Dividends after expiry do not enter: the option is gone before they
    are paid.

    Raises:
        ValueError: if the dividends are worth the whole spot or more, which
            leaves no risky part to carry the volatility.
    """
    owed = _still_to_come(dividends, inputs.rate, 0.0, inputs.time)
    if owed == 0.0:
        return inputs
    risky = inputs.spot - owed
    if risky <= 0.0:
        raise ValueError(
            f"the dividends before expiry are worth {owed:.6g} today against a spot of "
            f"{inputs.spot:.6g}; nothing is left to carry the volatility"
        )
    return replace(inputs, spot=risky)


@dataclass(frozen=True, slots=True)
class LatticePrice:
    """A lattice valuation, with the grid it was produced on.

    Attributes:
        value: The option price.
        steps: Number of layers used.
        lattice: Which construction produced it.
        exercise: Which exercise right was priced.
        early_exercise_premium: ``value`` less the European value on the *same*
            lattice. Differencing on one grid rather than against the closed form
            cancels the discretisation error to leading order, so this is a far
            cleaner read on the value of the early-exercise right than
            subtracting :func:`~moneyness.bsm.price` would be. Zero for a
            European valuation.
    """

    value: float
    steps: int
    lattice: Lattice
    exercise: Exercise
    early_exercise_premium: float


def min_steps(inputs: Inputs, lattice: Lattice) -> int:
    """Fewest layers for which the branch probabilities stay in ``[0, 1]``.

    The condition is the same in spirit for all three constructions: over one
    layer the deterministic drift must not outrun the stochastic spread. For
    Cox-Ross-Rubinstein the up-move must strictly exceed the forward growth,
    ``e^{v sqrt(dt)} > e^{b dt}``, which rearranges to ``dt < (v / b)^2`` and so
    to a lower bound ``n > T b^2 / v^2`` on the layer count.

    The trinomial layer spans ``v sqrt(2 dt)`` rather than ``v sqrt(dt)``, which
    relaxes the bound by a factor of two, but it is also the construction whose
    probabilities are squares of differences and therefore vanish fastest near
    the limit. The same bound is used for it, which is conservative in the right
    direction.

    Jarrow-Rudd puts the drift into the spacing and fixes both probabilities at
    one half, so it has no such constraint and the bound is 1.

    Returns:
        The smallest usable layer count, always at least 1.
    """
    if lattice is Lattice.JARROW_RUDD:
        return 1
    if inputs.vol == 0.0 or inputs.b == 0.0 or inputs.time == 0.0:
        return 1
    bound = inputs.time * inputs.b**2 / inputs.vol**2
    return max(1, math.floor(bound) + 1)


@dataclass(frozen=True, slots=True)
class _Layer:
    """The one-layer transition: node spacing and branch probabilities."""

    up: float
    down: float
    p_up: float
    p_mid: float
    p_down: float
    discount: float
    spacing: float
    """Ratio between neighbouring nodes *within* a layer.

    Not the same as the up-move. A binomial node at index ``j`` of layer ``n``
    is ``S u^j d^{n-j}``, so neighbours differ by ``u / d``. A trinomial layer
    sits on the grid ``S u^k`` for ``-n <= k <= n``, so neighbours differ by
    ``u`` alone. Conflating the two puts the trinomial nodes on a grid twice as
    coarse as the one its probabilities were derived for.
    """


def _layer(inputs: Inputs, lattice: Lattice, steps: int) -> _Layer:
    """Build the one-layer transition, or refuse if it is not a distribution."""
    dt = inputs.time / steps
    discount = math.exp(-inputs.rate * dt)
    growth = math.exp(inputs.b * dt)

    if lattice is Lattice.CRR:
        up = math.exp(inputs.vol * math.sqrt(dt))
        down = 1.0 / up
        p_up = (growth - down) / (up - down)
        p_mid = 0.0
        p_down = 1.0 - p_up
    elif lattice is Lattice.JARROW_RUDD:
        drift = (inputs.b - 0.5 * inputs.vol**2) * dt
        spread = inputs.vol * math.sqrt(dt)
        up = math.exp(drift + spread)
        down = math.exp(drift - spread)
        p_up = 0.5
        p_mid = 0.0
        p_down = 0.5
    else:
        half = math.exp(inputs.vol * math.sqrt(0.5 * dt))
        up = half * half
        down = 1.0 / up
        mid_growth = math.exp(0.5 * inputs.b * dt)
        spread = half - 1.0 / half
        p_up = ((mid_growth - 1.0 / half) / spread) ** 2
        p_down = ((half - mid_growth) / spread) ** 2
        p_mid = 1.0 - p_up - p_down

    spacing = up if lattice is Lattice.TRINOMIAL else up / down

    for name, p in (("up", p_up), ("middle", p_mid), ("down", p_down)):
        if not -1e-12 <= p <= 1.0 + 1e-12:
            raise ValueError(
                f"{lattice.value} lattice with {steps} layers gives a {name} probability "
                f"of {p:.6g}, which is not a probability; the drift outruns the spread "
                f"over one layer. Use at least {min_steps(inputs, lattice)} layers."
            )
    return _Layer(up, down, p_up, p_mid, p_down, discount, spacing)


def _terminal_prices(inputs: Inputs, layer: _Layer, steps: int, branches: int) -> list[float]:
    """Underlying prices on the final layer, lowest node first.

    Built by repeated multiplication from the lowest node rather than by raising
    the spacing to a power at each node: on a recombining lattice the whole layer
    is one geometric progression, so the sequential form costs a single multiply
    per node, where per-node exponentiation would let each node round away from
    that progression independently.
    """
    span = steps if branches == 2 else 2 * steps
    prices = [0.0] * (span + 1)
    node = inputs.spot * layer.down**steps
    for i in range(span + 1):
        prices[i] = node
        node *= layer.spacing
    return prices


def _smoothed_layer(
    inputs: Inputs, option: OptionType, prices: list[float], dt: float
) -> list[float]:
    """European values one layer before expiry, in closed form.

    This is the Broadie-Detemple smoothing. The terminal payoff has a kink at the
    strike, and a lattice can only sample it at nodes; whether a node lands near
    the kink or far from it changes the answer by ``O(1/n)`` and changes
    erratically with ``n``. Evaluating the layer before expiry in closed form
    integrates across the kink exactly, so the kink stops contributing error at
    all and what remains is smooth enough to extrapolate.
    """
    return [
        price(
            Inputs(node, inputs.strike, dt, inputs.rate, inputs.vol, carry=inputs.carry),
            option,
        )
        for node in prices
    ]


def price_lattice(
    inputs: Inputs,
    option: OptionType,
    *,
    steps: int = 512,
    lattice: Lattice = Lattice.CRR,
    exercise: Exercise = Exercise.AMERICAN,
    smooth: bool = True,
    dividends: Sequence[CashDividend] = (),
) -> LatticePrice:
    """Price on a lattice, with or without the right to exercise early.

    The backward induction carries two values per node at once: the price under
    the requested exercise right, and the European price on the same grid. The
    second costs one extra multiply-add per node and is what makes
    :attr:`LatticePrice.early_exercise_premium` meaningful, because both sides of
    the difference then carry the same discretisation error.

    Args:
        inputs: The option and its market.
        option: Call or put.
        steps: Number of layers. Must be positive and at least
            :func:`min_steps` for the chosen construction.
        lattice: Which construction to build.
        exercise: European or American.
        smooth: Apply Broadie-Detemple smoothing, valuing the layer before
            expiry in closed form rather than rolling back from the kinked
            terminal payoff. On by default: it costs one closed-form evaluation
            per node of a single layer, and it is what makes the remaining error
            smooth enough for :func:`richardson` to help rather than hurt. Turn
            it off to see the raw lattice.
        dividends: Cash dividends, in any order. The lattice is built on the
            spot less their present value, and each is added back, discounted
            to the node's date, wherever exercise is weighed. Empty by default,
            which prices exactly as before.

    Raises:
        ValueError: if ``steps`` is not positive, or if the resulting layer has a
            branch probability outside ``[0, 1]``.
    """
    if steps < 1:
        raise ValueError(f"steps must be positive, got {steps}")
    unwound = _unwind(inputs, option, steps, lattice, exercise, smooth, dividends, keep=-1)
    return LatticePrice(unwound.value, steps, lattice, exercise, unwound.premium)


@dataclass(frozen=True, slots=True)
class _Unwound:
    """What one backward induction leaves behind.

    ``layers`` maps a layer index to the exercise-right values on it and the
    share prices of its nodes, lowest first, for every layer at or below the
    ``keep`` the induction was asked for. The share price is the risky node
    plus what is still owed at that layer's date, so it is the price a quote
    would show.
    """

    value: float
    premium: float
    layers: dict[int, tuple[list[float], list[float]]]
    owed: list[float]
    dt: float


def _unwind(
    inputs: Inputs,
    option: OptionType,
    steps: int,
    lattice: Lattice,
    exercise: Exercise,
    smooth: bool,
    dividends: Sequence[CashDividend],
    *,
    keep: int,
) -> _Unwound:
    """The backward induction behind :func:`price_lattice` and :func:`lattice_greeks`.

    The arithmetic is the pricer's, in the pricer's order; ``keep`` only
    decides which layers are copied out on the way past, so asking for them
    cannot move the price.
    """
    full = inputs
    inputs = escrowed(full, dividends)
    dt = inputs.time / steps
    # What exercise at layer ``k`` collects over the risky node: the dividends
    # still to come, valued at that layer's date.
    owed = [
        _still_to_come(dividends, inputs.rate, k * dt, inputs.time) for k in range(steps + 1)
    ]

    if inputs.is_degenerate:
        value = intrinsic(inputs, option)
        if exercise is Exercise.AMERICAN:
            value = max(value, option.sign * (full.spot - inputs.strike), 0.0)
        return _Unwound(value, 0.0, {}, owed, dt)

    layer = _layer(inputs, lattice, steps)
    branches = lattice.branches
    sign = option.sign
    strike = inputs.strike
    american = exercise is Exercise.AMERICAN
    kept: dict[int, tuple[list[float], list[float]]] = {}

    def snapshot(step: int, values: list[float]) -> None:
        width = (step if branches == 2 else 2 * step) + 1
        nodes = _terminal_prices(inputs, layer, step, branches)
        kept[step] = (values[:width], [node + owed[step] for node in nodes])

    if smooth:
        # Start one layer early, with that layer valued in closed form. On the
        # risky part the closed form is the European on the share, dividends
        # or none, because what is still owed is not part of what is lognormal.
        start = steps - 1
        prices = _terminal_prices(inputs, layer, start, branches)
        european = _smoothed_layer(inputs, option, prices, dt)
        if american:
            due = owed[start]
            values = [
                max(v, sign * (s + due - strike)) for v, s in zip(european, prices, strict=True)
            ]
        else:
            values = list(european)
    else:
        start = steps
        prices = _terminal_prices(inputs, layer, steps, branches)
        values = [max(sign * (s - strike), 0.0) for s in prices]
        european = list(values)
    if start <= keep:
        snapshot(start, values)

    pu, pm, pd, df = layer.p_up, layer.p_mid, layer.p_down, layer.discount
    shrink = 1 if branches == 2 else 2
    ratio = layer.spacing

    for step in range(start - 1, -1, -1):
        width = (step if branches == 2 else 2 * step) + 1
        node = inputs.spot * layer.down**step
        due = owed[step]
        for i in range(width):
            if branches == 2:
                held = df * (pu * values[i + 1] + pd * values[i])
                held_eu = df * (pu * european[i + 1] + pd * european[i])
            else:
                held = df * (pu * values[i + 2] + pm * values[i + 1] + pd * values[i])
                held_eu = df * (
                    pu * european[i + 2] + pm * european[i + 1] + pd * european[i]
                )
            european[i] = held_eu
            if american:
                exercise_now = sign * (node + due - strike)
                values[i] = held if held > exercise_now else exercise_now
            else:
                values[i] = held
            node *= ratio
        del values[width : width + shrink]
        del european[width : width + shrink]
        if step <= keep:
            snapshot(step, values)

    premium = values[0] - european[0] if american else 0.0
    return _Unwound(values[0], premium, kept, owed, dt)


def richardson(
    inputs: Inputs,
    option: OptionType,
    *,
    steps: int = 512,
    lattice: Lattice = Lattice.CRR,
    exercise: Exercise = Exercise.AMERICAN,
    smooth: bool = True,
    dividends: Sequence[CashDividend] = (),
) -> float:
    """Two-point Richardson extrapolation in the layer count.

    If the error were a smooth ``c / n``, two prices at ``n`` and ``2n`` layers
    would satisfy ``P(n) = P + c/n`` and ``P(2n) = P + c/2n``, and the
    combination ``2 P(2n) - P(n)`` would cancel ``c`` exactly.

    On a raw lattice the premise is false and so is the conclusion. The error
    carries a large component that oscillates with ``n`` rather than decaying
    smoothly, and this combination — which subtracts one price from twice
    another — amplifies it. Measured on a European call over a range of layer
    counts, extrapolating the raw lattice roughly *doubles* the error instead of
    quartering it.

    With ``smooth=True`` the premise holds, because the smoothing removes the
    non-smooth term at its source, and the extrapolation delivers. That is why
    smoothing defaults on here and why turning it off is a documented way to
    make this function worse.

    Args:
        steps: The *coarse* layer count. The fine lattice uses twice as many.
        smooth: Passed through to :func:`price_lattice`. Leave it on unless the
            point is to observe the failure described above.
        dividends: Passed through to :func:`price_lattice`. The error with a
            dividend is less smooth in the layer count than without one, so
            extrapolation buys less: on Haug's one-dividend call it leaves
            1.1e-3 from 400 and 800 layers, where 800 alone leaves 2.3e-3.
    """
    coarse = price_lattice(
        inputs,
        option,
        steps=steps,
        lattice=lattice,
        exercise=exercise,
        smooth=smooth,
        dividends=dividends,
    ).value
    fine = price_lattice(
        inputs,
        option,
        steps=2 * steps,
        lattice=lattice,
        exercise=exercise,
        smooth=smooth,
        dividends=dividends,
    ).value
    return 2.0 * fine - coarse


@dataclass(frozen=True, slots=True)
class LatticeGreeks:
    """A lattice valuation with the hedge ratios read off its first layers.

    Attributes:
        value: The option price, identical to :attr:`LatticePrice.value` on the
            same arguments.
        delta: Sensitivity to the share price.
        gamma: Sensitivity of delta to the share price.
        theta: Value lost per year of calendar time at an unchanged share
            price, as :func:`~moneyness.greeks.theta` defines it: ``-dV/dT``,
            negative for most long options.
        steps: Number of layers used.
        lattice: Which construction produced them.
        exercise: Which exercise right was priced.
    """

    value: float
    delta: float
    gamma: float
    theta: float
    steps: int
    lattice: Lattice
    exercise: Exercise


#: Fewest layers :func:`lattice_greeks` accepts. A binomial lattice reads gamma
#: and theta off its second layer, and with smoothing on the last layer is
#: replaced by the closed form, so the second layer has to be one the induction
#: actually rolls back to.
GREEK_MIN_STEPS = 3


def _gamma(values: list[float], shares: list[float]) -> float:
    """Second difference across three neighbouring nodes, unevenly spaced."""
    low, mid, high = values
    s_low, s_mid, s_high = shares
    upper = (high - mid) / (s_high - s_mid)
    lower = (mid - low) / (s_mid - s_low)
    return (upper - lower) / (0.5 * (s_high - s_low))


def lattice_greeks(
    inputs: Inputs,
    option: OptionType,
    *,
    steps: int = 512,
    lattice: Lattice = Lattice.CRR,
    exercise: Exercise = Exercise.AMERICAN,
    smooth: bool = True,
    dividends: Sequence[CashDividend] = (),
) -> LatticeGreeks:
    """Delta, gamma and theta from the lattice that prices the option.

    Bumping the spot and pricing again moves every node, and on a lattice that
    moves the strike's position on the terminal grid, so a difference of two
    prices carries the grid's oscillation as well as the sensitivity. The nodes
    near the root of one lattice need no bump: they are already the option
    valued at nearby prices a moment later, so the hedge ratios come out of the
    one induction that produces the price, at no extra cost.

    A binomial lattice reads delta across its first layer and gamma across the
    three nodes of its second. A trinomial lattice reads both across the three
    nodes of its first. Theta compares the root with the middle node of that
    same layer, which sits at the starting price only when the spacing carries
    no drift: on Jarrow-Rudd it does not, and with cash dividends the share at
    that node is the risky part plus a present value that has grown or been
    paid. Either way the middle node is carried back to the starting price
    along the delta and gamma just measured before it is compared, so theta is
    the decay at an unchanged share price as the closed form defines it. With
    a dividend that carry is not small: on a half-year call with 4.00 paid at
    the quarter, reading theta without it is 0.10 a year adrift of the closed
    form and reading it with it is 2.1e-3 adrift on 1,600 layers. An ex-date
    inside the first two layers makes theta a difference taken across the
    payment rather than a rate, and it means nothing there.

    The reason not to bump is sharpest with a dividend. The ex-date puts a
    second kink in the value, one that smoothing does not reach, and a bumped
    gamma lands wherever the bump puts that kink against the nodes: on the
    call above, 1,000 layers give 0.0153, 0.0272 or 0.0222 for bumps of 0.1,
    0.5 and 2.0, where this reading gives 0.02190 and moves by less than
    2e-5 out to 8,000 layers.

    The figures are first order in the layer spacing, like the price. They are
    read about one layer after now rather than at now, which is what keeps
    them free of bumping; the difference is part of that first-order error.

    Args:
        inputs: The option and its market.
        option: Call or put.
        steps: Number of layers, at least :data:`GREEK_MIN_STEPS` and at least
            :func:`min_steps` for the chosen construction.
        lattice: Which construction to build.
        exercise: European or American.
        smooth: Broadie-Detemple smoothing, as in :func:`price_lattice`.
        dividends: Cash dividends, as in :func:`price_lattice`. Delta and gamma
            are with respect to the share, which the escrowed model moves one
            for one with its risky part.

    Raises:
        ValueError: if ``steps`` is below :data:`GREEK_MIN_STEPS`, if a branch
            probability leaves ``[0, 1]``, or if the option is at expiry or has
            no volatility, where the value is its payoff and the Greeks are
            the payoff's kinks rather than numbers.
    """
    if steps < GREEK_MIN_STEPS:
        raise ValueError(
            f"lattice Greeks need at least {GREEK_MIN_STEPS} layers, got {steps}: gamma and "
            "theta are read off the second layer"
        )
    if inputs.is_degenerate:
        raise ValueError(
            "an option at expiry or with zero volatility is worth its payoff, whose "
            "Greeks are not defined at the strike; there is nothing for a lattice to read"
        )

    reference = 1 if lattice is Lattice.TRINOMIAL else 2
    unwound = _unwind(inputs, option, steps, lattice, exercise, smooth, dividends, keep=reference)
    first_values, first_shares = unwound.layers[1]
    if lattice is Lattice.TRINOMIAL:
        delta = (first_values[2] - first_values[0]) / (first_shares[2] - first_shares[0])
    else:
        delta = (first_values[1] - first_values[0]) / (first_shares[1] - first_shares[0])

    values, shares = unwound.layers[reference]
    gamma = _gamma(values, shares)
    shift = shares[1] - inputs.spot
    carried = values[1] - delta * shift + 0.5 * gamma * shift * shift
    theta = (carried - unwound.value) / (reference * unwound.dt)
    return LatticeGreeks(unwound.value, delta, gamma, theta, steps, lattice, exercise)


@dataclass(frozen=True, slots=True)
class LatticeImplied:
    """The volatility at which a lattice reproduces a quoted price.

    Attributes:
        vol: Annualised volatility.
        residual: Lattice price at :attr:`vol` less the quoted price.
        iterations: Lattice valuations the search took, the bracket's included.
        steps: Number of layers each valuation used.
        lattice: Which construction was inverted.
        exercise: Which exercise right was inverted.
    """

    vol: float
    residual: float
    iterations: int
    steps: int
    lattice: Lattice
    exercise: Exercise


#: The highest annualised volatility the search tries. Far above any quote, and
#: the reason a price above the lattice's value here is refused rather than
#: chased: such a price is near the spot, where the volatility is not
#: determined by it to any useful precision.
IMPLIED_VOL_CEILING = 5.0

_VOL_TOLERANCE = 1e-12
#: A quote within this fraction of the larger of spot and strike above the
#: value of exercising now is taken to be that value.
_EXERCISE_SLACK = 1e-14
_IMPLIED_ITERATIONS = 200


def _lowest_vol(inputs: Inputs, lattice: Lattice, steps: int) -> float:
    """The smallest volatility at which ``steps`` layers still form a distribution.

    :func:`min_steps` read the other way: the layer count is fixed and the
    volatility is free, and the drift outruns the spread below
    ``|b| sqrt(T / steps)``. A small margin above that keeps the probability
    clear of its limit, where it is a rounding away from being refused.
    """
    if lattice is Lattice.JARROW_RUDD or inputs.b == 0.0:
        return 1e-4
    return max(1e-4, 1.01 * abs(inputs.b) * math.sqrt(inputs.time / steps))


def lattice_implied_vol(
    quote: Quote,
    option: OptionType,
    *,
    steps: int = 512,
    lattice: Lattice = Lattice.CRR,
    exercise: Exercise = Exercise.AMERICAN,
    smooth: bool = True,
    dividends: Sequence[CashDividend] = (),
) -> LatticeImplied:
    """The volatility at which :func:`price_lattice` reproduces ``quote.price``.

    :func:`~moneyness.implied.implied_vol` inverts the European formula, so an
    American price handed to it comes back with the early-exercise premium
    read as volatility: a one-year at-the-money put at an 8% rate, priced at
    20% on 2,000 layers, reads back as 22.4%. This inverts the lattice that
    priced it instead, with the same exercise right and dividends, and reads
    back 20%.

    The search is the Illinois variant of regula falsi in volatility: a secant
    step that always keeps the root bracketed, with the stale end's value
    halved whenever the same end is kept twice so the bracket cannot stall on
    one side. A lattice price is continuous in volatility but only piecewise
    smooth, since the nodes move with it, so a method that needs a derivative
    is the wrong tool; this one needs only the sign change, and converges
    faster than bisection wherever the price is smooth, which is almost
    everywhere. It stops when the bracket is narrower than 1e-12 in
    volatility.

    The bracket's lower end is the smallest volatility the lattice can carry
    at ``steps`` layers, since a Cox-Ross-Rubinstein or trinomial layer stops
    being a distribution once the drift outruns the spread, and its upper end
    is :data:`IMPLIED_VOL_CEILING`. A quote outside the prices those two
    produce is refused with both prices in the message rather than inverted.

    Args:
        quote: The option and its quoted price. ``quote.carry`` is the yield
            side of the model; cash dividends go in ``dividends``.
        option: Call or put.
        steps: Number of layers in every valuation.
        lattice: Which construction to invert.
        exercise: American by default; European inverts the lattice's own
            European, which differs from the closed form by its
            discretisation error.
        smooth: Broadie-Detemple smoothing, as in :func:`price_lattice`.
        dividends: Cash dividends, as in :func:`price_lattice`.

    Raises:
        ValueError: if ``steps`` is not positive; if an American quote is no
            more than exercising now collects, which a whole range of low
            volatilities reproduces; or if the quote lies below the lattice's
            price at the lowest volatility it can carry or above its price at
            the ceiling.
    """
    if steps < 1:
        raise ValueError(f"steps must be positive, got {steps}")
    base = quote.with_vol(0.2)
    if exercise is Exercise.AMERICAN:
        now = max(option.sign * (quote.spot - quote.strike), 0.0)
        slack = _EXERCISE_SLACK * max(quote.spot, quote.strike)
        if quote.price < now - slack:
            raise ValueError(
                f"price {quote.price!r} is below {now!r}, what exercising now collects, and "
                "an American option is never worth less than that"
            )
        if quote.price <= now + slack:
            raise ValueError(
                f"price {quote.price!r} is what exercising now collects, {now!r}, and every "
                "volatility low enough to leave exercise optimal reproduces it, so it implies "
                "none"
            )

    def value(vol: float) -> float:
        inputs = replace(base, vol=vol)
        priced = price_lattice(
            inputs,
            option,
            steps=steps,
            lattice=lattice,
            exercise=exercise,
            smooth=smooth,
            dividends=dividends,
        )
        return priced.value - quote.price

    low = _lowest_vol(escrowed(base, dividends), lattice, steps)
    high = IMPLIED_VOL_CEILING
    f_low, f_high = value(low), value(high)
    iterations = 2
    if f_low > 0.0:
        raise ValueError(
            f"price {quote.price!r} is below {f_low + quote.price:.10g}, the lattice's price "
            f"at {low:.6g}, the lowest volatility {steps} layers of {lattice.value} can carry"
        )
    if f_high < 0.0:
        raise ValueError(
            f"price {quote.price!r} is above {f_high + quote.price:.10g}, the lattice's price "
            f"at a volatility of {high:g}, and is not inverted"
        )
    if f_low == 0.0:
        return LatticeImplied(low, 0.0, iterations, steps, lattice, exercise)

    kept = 0
    while high - low > _VOL_TOLERANCE and iterations < _IMPLIED_ITERATIONS:
        trial = (low * f_high - high * f_low) / (f_high - f_low)
        if not low < trial < high:
            trial = 0.5 * (low + high)
        f_trial = value(trial)
        iterations += 1
        if f_trial == 0.0:
            low = high = trial
            break
        if f_trial < 0.0:
            low, f_low = trial, f_trial
            if kept == 1:
                f_high *= 0.5
            kept = 1
        else:
            high, f_high = trial, f_trial
            if kept == -1:
                f_low *= 0.5
            kept = -1

    if high - low > _VOL_TOLERANCE:
        raise ValueError(
            f"the search did not narrow to {_VOL_TOLERANCE:g} in {_IMPLIED_ITERATIONS} "
            f"valuations; it stopped at [{low!r}, {high!r}]"
        )
    vol = 0.5 * (low + high)
    return LatticeImplied(vol, value(vol), iterations, steps, lattice, exercise)


def boundary(
    inputs: Inputs,
    option: OptionType,
    *,
    steps: int = 512,
    lattice: Lattice = Lattice.CRR,
    smooth: bool = True,
    dividends: Sequence[CashDividend] = (),
) -> list[tuple[float, float]]:
    """The early-exercise boundary, read off the lattice as it unwinds.

    At each layer the holder of an American put exercises at low underlying
    prices and holds at high ones, and the critical price separating the two is
    the boundary. The value function crosses its own intrinsic value exactly
    once per layer, so the boundary is found by taking the extreme node at which
    exercise is still optimal: the highest such node for a put, the lowest for a
    call.

    The boundary is reported on the node grid, so its resolution is the node
    spacing and it does not converge faster than that. It is a picture of where
    the exercise region lies, not a high-precision curve; for the latter the
    boundary would be interpolated between the straddling nodes, which is a
    refinement this does not attempt.

    One consequence is worth stating plainly, because it looks like a bug and is
    not. The true boundary is monotone in time, but the *binomial* read-out is
    not: it alternates between two values one node apart. A Cox-Ross-Rubinstein
    layer ``n`` holds the nodes ``S u^{2j-n}``, so the parity of the exponent
    flips with every layer and consecutive layers are sampling two interleaved
    grids. Each parity subsequence is monotone; their interleaving is not. The
    trinomial layer holds every integer exponent ``S u^k`` at every layer, has no
    such parity, and does come out monotone — which is the construction to use if
    the boundary itself is the object of interest rather than the price.

    Returns:
        ``(time, spot)`` pairs, ordered from now to expiry, holding one entry per
        layer at which any node exercises. Layers where exercise is nowhere
        optimal are omitted, so an American call under ``b >= r`` — which is
        never exercised early — returns only the expiry point.

        With ``dividends`` the critical price is the *share's*, the risky node
        plus what is still owed at that layer, so it can be compared with a
        quoted price. A call with a dividend shows the region opening in the
        layers just before the ex-date and nowhere else.
    """
    if steps < 1:
        raise ValueError(f"steps must be positive, got {steps}")
    inputs = escrowed(inputs, dividends)
    if inputs.is_degenerate:
        return []

    layer = _layer(inputs, lattice, steps)
    branches = lattice.branches
    sign = option.sign
    strike = inputs.strike
    dt = inputs.time / steps
    owed = [
        _still_to_come(dividends, inputs.rate, k * dt, inputs.time) for k in range(steps + 1)
    ]

    found: list[tuple[float, float]] = []
    if smooth:
        start = steps - 1
        prices = _terminal_prices(inputs, layer, start, branches)
        held_layer = _smoothed_layer(inputs, option, prices, dt)
        values = []
        first: float | None = None
        due = owed[start]
        for value, node in zip(held_layer, prices, strict=True):
            exercise_now = sign * (node + due - strike)
            if exercise_now > value:
                values.append(exercise_now)
                if first is None or option is OptionType.PUT:
                    first = node + due
            else:
                values.append(value)
        if first is not None:
            found.append((start * dt, first))
    else:
        start = steps
        prices = _terminal_prices(inputs, layer, steps, branches)
        values = [max(sign * (s - strike), 0.0) for s in prices]

    pu, pm, pd, df = layer.p_up, layer.p_mid, layer.p_down, layer.discount
    shrink = 1 if branches == 2 else 2
    ratio = layer.spacing

    for step in range(start - 1, -1, -1):
        width = (step if branches == 2 else 2 * step) + 1
        node = inputs.spot * layer.down**step
        critical: float | None = None
        due = owed[step]
        for i in range(width):
            if branches == 2:
                held = df * (pu * values[i + 1] + pd * values[i])
            else:
                held = df * (pu * values[i + 2] + pm * values[i + 1] + pd * values[i])
            exercise_now = sign * (node + due - strike)
            if exercise_now > held:
                values[i] = exercise_now
                # A put exercises below the boundary, so the last node to satisfy
                # this on an ascending sweep is the boundary; a call exercises
                # above it, so the first one is.
                if critical is None or option is OptionType.PUT:
                    critical = node + due
            else:
                values[i] = held
            node *= ratio
        del values[width : width + shrink]
        if critical is not None:
            found.append((step * dt, critical))

    found.reverse()
    # At expiry the exercise region is exactly the in-the-money region, so the
    # boundary is the strike regardless of the grid. Appending it rather than
    # inferring it from the terminal layer keeps the endpoint free of node-grid
    # error.
    found.append((inputs.time, strike))
    return found
