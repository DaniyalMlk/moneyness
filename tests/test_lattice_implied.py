"""The volatility at which a lattice reproduces a quoted price.

The specification is the round trip: price on a lattice at a volatility,
invert the same lattice, and get the volatility back. The European inversion
of the same quote sits beside it as the control, so what changes is visibly
the early-exercise premium no longer being read as volatility.
"""

from __future__ import annotations

import itertools

import pytest

import moneyness
from moneyness import implied, lattice
from moneyness.bsm import Inputs, OptionType
from moneyness.implied import Quote
from moneyness.lattice import (
    IMPLIED_VOL_CEILING,
    CashDividend,
    Exercise,
    Lattice,
    lattice_implied_vol,
    price_lattice,
)

ONE_DIVIDEND = (CashDividend(0.25, 4.0),)


def _quote(inputs: Inputs, value: float) -> Quote:
    return Quote(inputs.spot, inputs.strike, inputs.time, inputs.rate, value, carry=inputs.carry)


ROUND_TRIPS = list(
    itertools.product(
        [0.1, 0.2, 0.8],
        list(OptionType),
        list(Lattice),
        list(Exercise),
        [(), ONE_DIVIDEND],
    )
)


@pytest.mark.parametrize(
    ("vol", "option", "construction", "exercise", "dividends"),
    ROUND_TRIPS,
    ids=[
        f"{vol}-{option.value}-{construction.value}-{exercise.value}-{len(dividends)}div"
        for vol, option, construction, exercise, dividends in ROUND_TRIPS
    ],
)
def test_the_lattice_gives_back_the_volatility_it_priced_at(
    vol: float,
    option: OptionType,
    construction: Lattice,
    exercise: Exercise,
    dividends: tuple[CashDividend, ...],
) -> None:
    inputs = Inputs(100.0, 105.0, 0.5, 0.05, vol, carry=0.01)
    priced = price_lattice(
        inputs, option, steps=200, lattice=construction, exercise=exercise, dividends=dividends
    ).value
    found = lattice_implied_vol(
        _quote(inputs, priced),
        option,
        steps=200,
        lattice=construction,
        exercise=exercise,
        dividends=dividends,
    )
    assert found.vol == pytest.approx(vol, rel=0.0, abs=1e-9)
    assert abs(found.residual) < 1e-9
    assert found.iterations <= 30
    assert (found.steps, found.lattice, found.exercise) == (200, construction, exercise)


def test_the_premium_is_no_longer_read_as_volatility() -> None:
    """The example the known-gaps list used to carry, now inverted both ways."""
    inputs = Inputs(100.0, 100.0, 1.0, 0.08, 0.20)
    american = price_lattice(inputs, OptionType.PUT, steps=2000).value
    quote = _quote(inputs, american)
    assert implied.implied_vol(quote, OptionType.PUT) == pytest.approx(0.2241, abs=5e-5)
    found = lattice_implied_vol(quote, OptionType.PUT, steps=2000)
    assert found.vol == pytest.approx(0.20, rel=0.0, abs=1e-12)


def test_a_cash_dividend_is_seen_where_the_formula_cannot_see_it() -> None:
    """A call that pays 4.00 at the quarter, priced at 30%, and read back.

    The formula has no dividend date, so it prices the call as though the
    dividend stayed in the share and reads a lower volatility to match.
    """
    inputs = Inputs(100.0, 100.0, 0.5, 0.05, 0.30)
    priced = price_lattice(inputs, OptionType.CALL, steps=1000, dividends=ONE_DIVIDEND).value
    quote = _quote(inputs, priced)
    found = lattice_implied_vol(quote, OptionType.CALL, steps=1000, dividends=ONE_DIVIDEND)
    assert found.vol == pytest.approx(0.30, rel=0.0, abs=1e-12)
    assert implied.implied_vol(quote, OptionType.CALL) < 0.24


def test_the_lattices_european_reads_close_to_the_formula() -> None:
    """Inverting the lattice's own European differs from the closed form by its error."""
    inputs = Inputs(100.0, 95.0, 0.5, 0.04, 0.22)
    quote = _quote(inputs, moneyness.price(inputs, OptionType.CALL))
    found = lattice_implied_vol(quote, OptionType.CALL, steps=800, exercise=Exercise.EUROPEAN)
    assert found.vol == pytest.approx(0.22, rel=0.0, abs=1e-4)
    assert found.vol != pytest.approx(0.22, rel=0.0, abs=1e-12)


def test_a_price_below_immediate_exercise_is_refused() -> None:
    quote = Quote(80.0, 100.0, 1.0, 0.08, 15.0)
    with pytest.raises(ValueError, match="never worth less than that"):
        lattice_implied_vol(quote, OptionType.PUT)
    european = lattice_implied_vol(quote, OptionType.PUT, exercise=Exercise.EUROPEAN)
    assert european.vol > 0.0


def test_the_value_of_exercising_now_implies_no_volatility() -> None:
    """Below about 6% this put is exercised at once, so its price is flat at 5.00.

    Every volatility in that range reproduces the quote, and returning any one
    of them would be returning the bracket's end and calling it an answer.
    """
    flat = [
        price_lattice(Inputs(100.0, 105.0, 0.5, 0.05, vol, carry=0.01), OptionType.PUT, steps=200)
        for vol in (0.01, 0.03, 0.05)
    ]
    assert {priced.value for priced in flat} == {5.0}
    quote = Quote(100.0, 105.0, 0.5, 0.05, 5.0, carry=0.01)
    with pytest.raises(ValueError, match="implies none"):
        lattice_implied_vol(quote, OptionType.PUT, steps=200)
    european = lattice_implied_vol(quote, OptionType.PUT, steps=200, exercise=Exercise.EUROPEAN)
    assert 0.07 < european.vol < 0.08


def test_a_price_above_the_ceiling_is_refused() -> None:
    quote = Quote(100.0, 100.0, 1.0, 0.05, 99.0)
    with pytest.raises(ValueError, match="volatility of 5"):
        lattice_implied_vol(quote, OptionType.CALL, steps=100)
    assert IMPLIED_VOL_CEILING == 5.0


def test_the_lower_end_moves_with_the_stability_floor() -> None:
    """At a fixed layer count a steep carry sets the lowest volatility a lattice can hold.

    With ``b = 0.5`` over a year on 100 layers Cox-Ross-Rubinstein needs more
    than 5% volatility, and just above that floor it prices this forward-struck
    call at 0.404. A quote of 0.20 is below anything it can produce and is
    refused, naming the floor; Jarrow-Rudd has no floor and inverts it.
    """
    quote = Quote(100.0, 165.0, 1.0, 0.5, 0.20)
    with pytest.raises(ValueError, match="lowest volatility 100 layers of crr can carry"):
        lattice_implied_vol(quote, OptionType.CALL, steps=100)
    found = lattice_implied_vol(quote, OptionType.CALL, steps=100, lattice=Lattice.JARROW_RUDD)
    assert 0.0 < found.vol < 0.05
    assert abs(found.residual) < 1e-9
    above = Inputs(100.0, 165.0, 1.0, 0.5, 0.08)
    crr_priced = price_lattice(above, OptionType.CALL, steps=100).value
    assert lattice_implied_vol(_quote(above, crr_priced), OptionType.CALL, steps=100).vol == (
        pytest.approx(0.08, rel=0.0, abs=1e-9)
    )


def test_steps_must_be_positive() -> None:
    with pytest.raises(ValueError, match="steps must be positive"):
        lattice_implied_vol(Quote(100.0, 100.0, 1.0, 0.05, 10.0), OptionType.CALL, steps=0)


def test_the_root_hands_out_the_inversion() -> None:
    assert moneyness.lattice_implied_vol is lattice_implied_vol
    assert moneyness.LatticeImplied is lattice.LatticeImplied
    assert moneyness.IMPLIED_VOL_CEILING == IMPLIED_VOL_CEILING


@pytest.mark.parametrize("construction", list(Lattice))
def test_the_raw_lattice_inverts_too(construction: Lattice) -> None:
    """Without smoothing the price is rougher in volatility, and still continuous."""
    inputs = Inputs(100.0, 100.0, 1.0, 0.08, 0.25)
    priced = price_lattice(
        inputs, OptionType.PUT, steps=300, lattice=construction, smooth=False
    ).value
    found = lattice_implied_vol(
        _quote(inputs, priced), OptionType.PUT, steps=300, lattice=construction, smooth=False
    )
    assert found.vol == pytest.approx(0.25, rel=0.0, abs=1e-9)


def test_the_front_page_quotes_these_readings() -> None:
    """The section's two figures, recomputed to the digits they are quoted to."""
    from pathlib import Path

    readme = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
    start = readme.index("### Implied volatility from an American price")
    section = " ".join(readme[start : readme.index("\n## ", start)].split())

    inputs = Inputs(100.0, 100.0, 1.0, 0.08, 0.20)
    american = price_lattice(inputs, OptionType.PUT, steps=2000).value
    european_reading = implied.implied_vol(_quote(inputs, american), OptionType.PUT)
    assert f"layers, reads back as {european_reading * 100:.1f}%." in section

    quote = Quote(100.0, 100.0, 0.5, 0.05, 7.7841760915)
    found = lattice_implied_vol(quote, OptionType.CALL, steps=1000, dividends=ONE_DIVIDEND)
    formula = implied.implied_vol(quote, OptionType.CALL)
    assert f"The command prints {found.vol:.10f}" in section
    assert f"the same quote, {formula:.4f}," in section
