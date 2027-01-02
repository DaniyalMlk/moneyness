"""Cash dividends on the lattice, against two references that share no code with it.

The first is Hull's escrowed-dividend tree, a five-layer American put whose
value is printed in the textbook. The second is the Roll-Geske-Whaley formula
for an American call with one cash dividend, which is exact under the same
escrowed model. It is written out here from the formula, on this package's
bivariate normal, and checked against the value Haug publishes for it before
the lattice is checked against it.
"""

from __future__ import annotations

import math
import subprocess
import sys

import pytest

from moneyness import (
    SAME_INSTANT,
    CashDividend,
    Exercise,
    Inputs,
    Lattice,
    OptionType,
    boundary,
    escrowed,
    norm_cdf2,
    price,
    price_lattice,
    richardson,
)
from moneyness.normal import norm_cdf


def roll_geske_whaley(
    spot: float, strike: float, ex: float, time: float, rate: float, amount: float, vol: float
) -> float:
    """An American call with one cash dividend, in closed form.

    Haug (2007), section 1.6.1. With the dividend too small to justify giving
    up the remaining time value, the call is never exercised early and the
    formula is the European on the escrowed spot.
    """
    risky = spot - amount * math.exp(-rate * ex)
    if amount <= strike * (1.0 - math.exp(-rate * (time - ex))):
        return price(Inputs(risky, strike, time, rate, vol), OptionType.CALL)

    def gap(level: float) -> float:
        held = price(Inputs(level, strike, time - ex, rate, vol), OptionType.CALL)
        return held - (level + amount - strike)

    low, high = 1e-9, 100.0 * spot
    for _ in range(200):
        middle = 0.5 * (low + high)
        if gap(middle) > 0.0:
            low = middle
        else:
            high = middle
    critical = 0.5 * (low + high)

    root_t, root_ex = math.sqrt(time), math.sqrt(ex)
    a1 = (math.log(risky / strike) + (rate + 0.5 * vol * vol) * time) / (vol * root_t)
    a2 = a1 - vol * root_t
    b1 = (math.log(risky / critical) + (rate + 0.5 * vol * vol) * ex) / (vol * root_ex)
    b2 = b1 - vol * root_ex
    rho = -math.sqrt(ex / time)
    return (
        risky * norm_cdf(b1)
        + risky * norm_cdf2(a1, -b1, rho)
        - strike * math.exp(-rate * time) * norm_cdf2(a2, -b2, rho)
        - (strike - amount) * math.exp(-rate * ex) * norm_cdf(b2)
    )


#: Haug's worked example: S=80, K=82, a dividend of 4 in three months, expiry
#: in four, r=6%, v=30%. He prints 4.3860.
HAUG = Inputs(80.0, 82.0, 1.0 / 3.0, 0.06, 0.30)
HAUG_DIVIDEND = (CashDividend(0.25, 4.0),)


# --- the type ---------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("time", "amount", "message"),
    [
        (0.0, 1.0, "paid after now"),
        (-0.1, 1.0, "paid after now"),
        (0.5, -1.0, "non-negative"),
        (math.nan, 1.0, "finite"),
        (0.5, math.inf, "finite"),
    ],
)
def test_a_dividend_that_cannot_be_paid_is_refused(
    time: float, amount: float, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        CashDividend(time, amount)


def test_dividends_worth_the_whole_spot_are_refused() -> None:
    with pytest.raises(ValueError, match="nothing is left to carry the volatility"):
        escrowed(Inputs(10.0, 10.0, 1.0, 0.05, 0.2), [CashDividend(0.5, 10.5)])


def test_the_escrow_takes_only_what_is_paid_before_expiry() -> None:
    inputs = Inputs(100.0, 100.0, 1.0, 0.05, 0.2)
    schedule = [CashDividend(0.5, 2.0), CashDividend(1.0, 3.0), CashDividend(1.5, 50.0)]
    expected = 100.0 - 2.0 * math.exp(-0.05 * 0.5) - 3.0 * math.exp(-0.05)
    assert escrowed(inputs, schedule).spot == pytest.approx(expected, rel=1e-15, abs=0.0)
    assert escrowed(inputs, ()) is inputs


# --- the references ------------------------------------------------------------ #


def test_hulls_five_layer_escrowed_tree() -> None:
    """S=52, K=50, r=10%, v=40%, five months, 2.06 paid at three and a half.

    Hull prints 4.44 for the American put on five layers; the tree here gives
    4.4404. The figure is the raw tree's, so smoothing is off to match it.
    """
    inputs = Inputs(52.0, 50.0, 5.0 / 12.0, 0.10, 0.40)
    value = price_lattice(
        inputs, OptionType.PUT, steps=5, smooth=False, dividends=[CashDividend(3.5 / 12.0, 2.06)]
    ).value
    assert value == pytest.approx(4.44, abs=0.005)


def test_the_reference_formula_reproduces_haugs_figure() -> None:
    value = roll_geske_whaley(80.0, 82.0, 0.25, 1.0 / 3.0, 0.06, 4.0, 0.30)
    assert value == pytest.approx(4.3860, abs=5e-5)


def test_the_lattice_converges_to_roll_geske_whaley() -> None:
    """Measured errors at 100, 400 and 1,600 layers: -1.38e-2, -3.5e-3, -8.7e-4.

    First order in the layer count: each fourfold refinement divides the error
    by 3.97 and then 3.99. Each bound below is twice the measured error. The
    ex-date falls on a layer for every count used here; one that does not
    moves the last chance to exercise ahead of it, which is the next test.
    """
    reference = roll_geske_whaley(80.0, 82.0, 0.25, 1.0 / 3.0, 0.06, 4.0, 0.30)
    errors = {
        steps: price_lattice(HAUG, OptionType.CALL, steps=steps, dividends=HAUG_DIVIDEND).value
        - reference
        for steps in (100, 400, 1600)
    }
    assert abs(errors[100]) < 2.8e-2
    assert abs(errors[400]) < 7e-3
    assert abs(errors[1600]) < 1.75e-3
    assert 3.5 < errors[100] / errors[400] < 4.5
    assert 3.5 < errors[400] / errors[1600] < 4.5


@pytest.mark.parametrize("lattice", [Lattice.JARROW_RUDD, Lattice.TRINOMIAL])
def test_every_construction_reaches_the_same_value(lattice: Lattice) -> None:
    """Measured at 800 layers: -1.7e-3 for Jarrow-Rudd, -3.3e-3 trinomial."""
    reference = roll_geske_whaley(80.0, 82.0, 0.25, 1.0 / 3.0, 0.06, 4.0, 0.30)
    value = price_lattice(
        HAUG, OptionType.CALL, steps=800, lattice=lattice, dividends=HAUG_DIVIDEND
    ).value
    assert value == pytest.approx(reference, abs=7e-3)


def test_an_ex_date_between_layers_is_read_as_the_layer_after() -> None:
    """At 401 layers no layer falls on the ex-date, so the last chance to
    exercise ahead of it is the layer before the date rather than one exactly
    on it. Measured: -5.9e-3, against -3.5e-3 at 400."""
    reference = roll_geske_whaley(80.0, 82.0, 0.25, 1.0 / 3.0, 0.06, 4.0, 0.30)
    value = price_lattice(HAUG, OptionType.CALL, steps=401, dividends=HAUG_DIVIDEND).value
    assert value == pytest.approx(reference, abs=1e-2)


def test_the_european_on_the_lattice_is_the_closed_form_on_the_escrowed_spot() -> None:
    """Measured gap at 1,600 layers: 1.7e-4."""
    for option in OptionType:
        lattice_value = price_lattice(
            HAUG, option, steps=1600, exercise=Exercise.EUROPEAN, dividends=HAUG_DIVIDEND
        ).value
        closed = price(escrowed(HAUG, HAUG_DIVIDEND), option)
        assert lattice_value == pytest.approx(closed, abs=5e-4)


def test_two_dividends_in_either_order() -> None:
    schedule = [CashDividend(0.6, 1.5), CashDividend(0.2, 1.0)]
    inputs = Inputs(100.0, 95.0, 0.9, 0.04, 0.25)
    forward = price_lattice(inputs, OptionType.CALL, steps=300, dividends=schedule)
    backward = price_lattice(inputs, OptionType.CALL, steps=300, dividends=schedule[::-1])
    assert forward == backward
    european = price_lattice(
        inputs, OptionType.CALL, steps=1200, exercise=Exercise.EUROPEAN, dividends=schedule
    ).value
    assert european == pytest.approx(price(escrowed(inputs, schedule), OptionType.CALL), abs=1e-3)


# --- what the dividend does to exercise ----------------------------------------- #


def test_a_call_on_a_share_with_no_yield_is_exercised_early_only_because_of_the_dividend() -> None:
    inputs = Inputs(100.0, 95.0, 0.5, 0.05, 0.25)
    without = price_lattice(inputs, OptionType.CALL, steps=400)
    with_dividend = price_lattice(
        inputs, OptionType.CALL, steps=400, dividends=[CashDividend(0.3, 3.0)]
    )
    assert without.early_exercise_premium == 0.0
    assert with_dividend.early_exercise_premium > 0.05


def test_a_dividend_after_expiry_changes_nothing() -> None:
    for option in OptionType:
        plain = price_lattice(HAUG, option, steps=200)
        late = price_lattice(HAUG, option, steps=200, dividends=[CashDividend(0.5, 4.0)])
        assert late == plain


def test_a_larger_dividend_is_worth_more_to_a_put_and_less_to_a_european_call() -> None:
    inputs = Inputs(100.0, 100.0, 1.0, 0.05, 0.2)
    puts, calls = [], []
    for amount in (0.0, 1.0, 2.0, 4.0):
        schedule = [CashDividend(0.5, amount)]
        puts.append(price_lattice(inputs, OptionType.PUT, steps=300, dividends=schedule).value)
        calls.append(
            price_lattice(
                inputs, OptionType.CALL, steps=300, exercise=Exercise.EUROPEAN, dividends=schedule
            ).value
        )
    assert puts == sorted(puts) and len(set(puts)) == 4
    assert calls == sorted(calls, reverse=True) and len(set(calls)) == 4


def test_the_call_boundary_opens_only_just_before_the_ex_date() -> None:
    """At 800 layers the call exercises at one layer, the one before the date."""
    curve = boundary(HAUG, OptionType.CALL, steps=800, dividends=HAUG_DIVIDEND)
    early = [(when, level) for when, level in curve if when < HAUG.time]
    assert early, "a call on a share paying 4 into an 82 strike is exercised ahead of it"
    dt = HAUG.time / 800
    assert all(0.25 - 2 * dt - SAME_INSTANT < when < 0.25 for when, _ in early)
    # The critical price is the share's, cum dividend, above the strike.
    assert all(level > HAUG.strike for _, level in early)
    assert curve[-1] == (HAUG.time, HAUG.strike)


def test_extrapolation_passes_the_dividends_through() -> None:
    """Measured: 1.1e-3 from 400 and 800 layers, where 800 alone leaves 2.3e-3."""
    reference = roll_geske_whaley(80.0, 82.0, 0.25, 1.0 / 3.0, 0.06, 4.0, 0.30)
    extrapolated = richardson(HAUG, OptionType.CALL, steps=400, dividends=HAUG_DIVIDEND)
    assert extrapolated == pytest.approx(reference, abs=2.5e-3)


# --- the command ------------------------------------------------------------------ #


def run(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "moneyness.cli", *arguments],
        capture_output=True,
        text=True,
        check=False,
    )


def test_the_american_command_takes_cash_dividends() -> None:
    market = ["american", "--spot", "80", "--strike", "82", "--time", repr(1.0 / 3.0)]
    market += ["--rate", "0.06", "--vol", "0.3", "--steps", "400"]
    done = run(*market, "--cash-dividend", "0.25:4")
    assert done.returncode == 0, done.stderr
    american = next(
        line for line in done.stdout.splitlines() if line.strip().startswith("american ")
    )
    assert float(american.split()[-1]) == pytest.approx(4.3860, abs=4e-3)
    assert "4 at 0.25" in done.stdout
    assert "bjerksund" not in done.stdout

    malformed = run(*market, "--cash-dividend", "0.25")
    assert malformed.returncode == 2
    assert "TIME:AMOUNT" in malformed.stderr

    too_much = run(*market, "--cash-dividend", "0.25:90")
    assert too_much.returncode == 1
    assert "nothing is left" in too_much.stderr


def test_the_front_page_quotes_where_the_call_is_exercised() -> None:
    """The boundary sentence: how many layers exercise, which one, and at what price."""
    from pathlib import Path

    readme = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
    start = readme.index("\n### Cash dividends\n")
    section = " ".join(readme[start : readme.index("\n### ", start + 1)].split())
    curve = boundary(HAUG, OptionType.CALL, steps=800, dividends=HAUG_DIVIDEND)
    early = [(when, level) for when, level in curve if when < HAUG.time]
    assert len(early) == 1
    when, level = early[0]
    dt = HAUG.time / 800
    assert 0.25 - dt - SAME_INSTANT < when < 0.25
    assert (
        "At 800 layers the call is exercised at one layer only, the one before the "
        f"ex-date, at a share price of {level:.2f}."
    ) in section

