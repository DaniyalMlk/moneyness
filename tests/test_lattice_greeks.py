"""Delta, gamma and theta read off the lattice that prices the option.

The specification is the closed form where one exists and a repriced lattice
where it does not. Where a repriced lattice is itself unreliable, which is the
case with a cash dividend, the test says so and shows it, because that is the
reason the Greeks are read off the tree rather than bumped.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import pytest

import moneyness
from moneyness import greeks, lattice
from moneyness.bsm import Inputs, OptionType
from moneyness.lattice import CashDividend, Exercise, Lattice, lattice_greeks

EUROPEAN_CASES = (
    Inputs(100.0, 95.0, 0.5, 0.04, 0.22),
    Inputs(100.0, 110.0, 1.0, 0.08, 0.30, carry=0.02),
    Inputs(50.0, 50.0, 0.25, 0.01, 0.40, carry=-0.03),
)

# Largest |error| * layers seen over EUROPEAN_CASES, both options and all three
# constructions at 100, 400 and 1,600 layers was 0.077 for delta, 0.020 for
# gamma and 3.43 for theta. The bounds sit a little above those.
DELTA_CONSTANT = 0.1
GAMMA_CONSTANT = 0.025
THETA_CONSTANT = 4.0

DIVIDEND_CALL = Inputs(100.0, 100.0, 0.5, 0.05, 0.30)
ONE_DIVIDEND = (CashDividend(0.25, 4.0),)


def _cases() -> list[tuple[Inputs, OptionType, Lattice]]:
    return [
        (inputs, option, construction)
        for inputs in EUROPEAN_CASES
        for option in OptionType
        for construction in Lattice
    ]


def _ids() -> list[str]:
    return [
        f"case{index // 6}-{option.value}-{construction.value}"
        for index, (_, option, construction) in enumerate(_cases())
    ]


@pytest.mark.parametrize(("inputs", "option", "construction"), _cases(), ids=_ids())
@pytest.mark.parametrize("steps", [100, 1600])
def test_a_european_matches_the_closed_form_at_first_order(
    inputs: Inputs, option: OptionType, construction: Lattice, steps: int
) -> None:
    result = lattice_greeks(
        inputs, option, steps=steps, lattice=construction, exercise=Exercise.EUROPEAN
    )
    assert abs(result.delta - greeks.delta(inputs, option)) * steps < DELTA_CONSTANT
    assert abs(result.gamma - greeks.gamma(inputs)) * steps < GAMMA_CONSTANT
    assert abs(result.theta - greeks.theta(inputs, option)) * steps < THETA_CONSTANT


@pytest.mark.parametrize("construction", list(Lattice))
def test_theta_converges_at_first_order(construction: Lattice) -> None:
    """Quadrupling the layers quarters the theta error, on every construction.

    Theta's error keeps one sign, so the ratio is a clean read on the order;
    delta's and gamma's are bounded above instead because some of them sit
    close enough to zero for a ratio to mean nothing.
    """
    inputs, option = EUROPEAN_CASES[0], OptionType.CALL
    exact = greeks.theta(inputs, option)
    coarse, fine = (
        lattice_greeks(
            inputs, option, steps=steps, lattice=construction, exercise=Exercise.EUROPEAN
        ).theta
        - exact
        for steps in (400, 1600)
    )
    assert 0.22 < fine / coarse < 0.28


@pytest.mark.parametrize("construction", list(Lattice))
@pytest.mark.parametrize("exercise", list(Exercise))
@pytest.mark.parametrize("smooth", [True, False])
def test_the_value_is_the_pricers_to_the_bit(
    construction: Lattice, exercise: Exercise, smooth: bool
) -> None:
    for dividends in ((), ONE_DIVIDEND):
        for option in OptionType:
            kwargs = {
                "steps": 120,
                "lattice": construction,
                "exercise": exercise,
                "smooth": smooth,
                "dividends": dividends,
            }
            read = lattice_greeks(DIVIDEND_CALL, option, **kwargs)  # type: ignore[arg-type]
            priced = lattice.price_lattice(DIVIDEND_CALL, option, **kwargs)  # type: ignore[arg-type]
            assert read.value == priced.value
            assert (read.steps, read.lattice, read.exercise) == (120, construction, exercise)


AMERICAN_CASES = (
    (Inputs(100.0, 100.0, 1.0, 0.08, 0.20), OptionType.PUT),
    (Inputs(90.0, 100.0, 0.5, 0.05, 0.30), OptionType.PUT),
    (Inputs(100.0, 95.0, 0.75, 0.06, 0.25, carry=0.01), OptionType.CALL),
)


def _repriced(
    inputs: Inputs, option: OptionType, construction: Lattice, steps: int
) -> tuple[float, float, float]:
    """Delta, gamma and theta by repricing the lattice with the input moved."""
    bump, moment = 0.25, 1e-3

    def value(moved: Inputs) -> float:
        return lattice.price_lattice(moved, option, steps=steps, lattice=construction).value

    up = value(replace(inputs, spot=inputs.spot + bump))
    down = value(replace(inputs, spot=inputs.spot - bump))
    here = value(inputs)
    later = value(replace(inputs, time=inputs.time - moment))
    return (
        (up - down) / (2.0 * bump),
        (up - 2.0 * here + down) / bump**2,
        (later - here) / moment,
    )


@pytest.mark.parametrize(("inputs", "option"), AMERICAN_CASES)
@pytest.mark.parametrize("construction", list(Lattice))
def test_an_american_agrees_with_a_repriced_lattice(
    inputs: Inputs, option: OptionType, construction: Lattice
) -> None:
    """With no dividend, smoothing leaves the price smooth enough in spot to bump.

    Jarrow-Rudd's gamma is left out of the comparison: its grid moves with
    the carry, and a bumped second difference on it was 8.6e-3 off on the
    first case while its first differences were not. Its gamma is held to the
    other two constructions' instead, below.
    """
    steps = 800
    read = lattice_greeks(inputs, option, steps=steps, lattice=construction)
    delta, gamma, theta = _repriced(inputs, option, construction, steps)
    assert read.delta == pytest.approx(delta, abs=3e-4)
    assert read.theta == pytest.approx(theta, abs=2.5e-3)
    if construction is not Lattice.JARROW_RUDD:
        assert read.gamma == pytest.approx(gamma, abs=1e-3)


@pytest.mark.parametrize(("inputs", "option"), AMERICAN_CASES)
def test_the_three_constructions_agree_on_gamma(inputs: Inputs, option: OptionType) -> None:
    gammas = [
        lattice_greeks(inputs, option, steps=800, lattice=construction).gamma
        for construction in Lattice
    ]
    assert max(gammas) - min(gammas) < 5e-4


def test_an_american_put_is_exercised_where_delta_is_minus_one() -> None:
    """Deep in the exercise region the value is the payoff, so delta is -1, gamma 0."""
    deep = Inputs(60.0, 100.0, 1.0, 0.08, 0.20)
    read = lattice_greeks(deep, OptionType.PUT, steps=400)
    assert read.value == pytest.approx(40.0, abs=1e-12)
    assert read.delta == pytest.approx(-1.0, abs=1e-12)
    assert read.gamma == pytest.approx(0.0, abs=1e-12)


def test_a_european_with_a_dividend_has_the_escrowed_delta_and_gamma() -> None:
    """The escrow moves the risky part one for one with the share."""
    risky = lattice.escrowed(DIVIDEND_CALL, ONE_DIVIDEND)
    read = lattice_greeks(
        DIVIDEND_CALL,
        OptionType.CALL,
        steps=1600,
        dividends=ONE_DIVIDEND,
        exercise=Exercise.EUROPEAN,
    )
    assert read.delta == pytest.approx(greeks.delta(risky, OptionType.CALL), abs=2e-5)
    assert read.gamma == pytest.approx(greeks.gamma(risky), abs=1e-5)


@pytest.mark.parametrize("construction", list(Lattice))
def test_theta_with_a_dividend_holds_the_share_and_not_the_risky_part(
    construction: Lattice,
) -> None:
    """At a fixed share price the risky part shrinks as the dividend draws nearer.

    The value is ``V(S - D e^{-r(t_D - t)}, t)``, so its calendar derivative is
    the closed-form theta of the escrowed inputs less ``delta r D e^{-r(t_D - t)}``.
    Leaving out that second term is the mistake this guards against: it is
    worth about 0.10 a year here, against an error of 2.1e-3 with it.
    """
    risky = lattice.escrowed(DIVIDEND_CALL, ONE_DIVIDEND)
    owed = 4.0 * math.exp(-DIVIDEND_CALL.rate * 0.25)
    carry = greeks.delta(risky, OptionType.CALL) * DIVIDEND_CALL.rate * owed
    wanted = greeks.theta(risky, OptionType.CALL) - carry
    read = lattice_greeks(
        DIVIDEND_CALL,
        OptionType.CALL,
        steps=1600,
        lattice=construction,
        dividends=ONE_DIVIDEND,
        exercise=Exercise.EUROPEAN,
    )
    assert abs(read.theta - wanted) < 2.5e-3
    assert abs(read.theta - greeks.theta(risky, OptionType.CALL)) > 0.09


def test_a_bumped_gamma_is_not_reliable_with_a_dividend_and_this_one_is() -> None:
    """The naive method, written down, and what it does on an American call with a dividend.

    The ex-date adds a kink in the value that smoothing does not reach, so a
    bumped second difference depends on where the bump lands against the
    nodes. Three bump sizes on one lattice disagree by more than a third of
    the gamma; the tree's own reading moves by less than 2e-5 from 1,000
    layers to 8,000, which is as far as the README says it measured.
    """

    def priced(spot: float) -> float:
        return lattice.price_lattice(
            replace(DIVIDEND_CALL, spot=spot), OptionType.CALL, steps=1000, dividends=ONE_DIVIDEND
        ).value

    here = priced(100.0)
    bumped = [
        (priced(100.0 + bump) - 2.0 * here + priced(100.0 - bump)) / bump**2
        for bump in (0.1, 0.5, 2.0)
    ]
    read = [
        lattice_greeks(DIVIDEND_CALL, OptionType.CALL, steps=steps, dividends=ONE_DIVIDEND).gamma
        for steps in (1000, 2000, 4000, 8000)
    ]
    assert max(bumped) - min(bumped) > 0.33 * read[-1]
    assert max(read) - min(read) < 2e-5


def test_greeks_are_refused_below_three_layers() -> None:
    with pytest.raises(ValueError, match="at least 3 layers"):
        lattice_greeks(EUROPEAN_CASES[0], OptionType.CALL, steps=2)
    assert lattice.GREEK_MIN_STEPS == 3
    lattice_greeks(EUROPEAN_CASES[0], OptionType.CALL, steps=3)


@pytest.mark.parametrize(
    "inputs",
    [Inputs(100.0, 95.0, 0.0, 0.04, 0.22), Inputs(100.0, 95.0, 0.5, 0.04, 0.0)],
    ids=["at-expiry", "no-volatility"],
)
def test_greeks_of_a_payoff_are_refused(inputs: Inputs) -> None:
    with pytest.raises(ValueError, match="worth its payoff"):
        lattice_greeks(inputs, OptionType.CALL)


def test_too_few_layers_for_the_drift_is_refused_as_the_pricer_refuses_it() -> None:
    steep = Inputs(100.0, 100.0, 1.0, 0.5, 0.05)
    floor = lattice.min_steps(steep, Lattice.CRR)
    with pytest.raises(ValueError, match="not a probability"):
        lattice_greeks(steep, OptionType.PUT, steps=floor // 2)
    lattice_greeks(steep, OptionType.PUT, steps=floor)


def test_the_root_hands_out_the_lattice_greeks() -> None:
    assert moneyness.lattice_greeks is lattice_greeks
    assert moneyness.LatticeGreeks is lattice.LatticeGreeks
    assert moneyness.GREEK_MIN_STEPS == lattice.GREEK_MIN_STEPS


def lattice_greeks_section() -> str:
    """The README's lattice-Greeks section, on single lines and cut at the next heading."""
    readme = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
    start = readme.index("\n### Greeks from the lattice\n")
    end = readme.index("\n### ", start + 1)
    return " ".join(readme[start:end].split())


def test_the_front_page_quotes_the_bumped_and_the_read_gamma() -> None:
    """The section's gamma figures, recomputed to the digits they are quoted to."""

    def priced(spot: float) -> float:
        return lattice.price_lattice(
            replace(DIVIDEND_CALL, spot=spot), OptionType.CALL, steps=1000, dividends=ONE_DIVIDEND
        ).value

    here = priced(100.0)
    small, middle, large = (
        (priced(100.0 + bump) - 2.0 * here + priced(100.0 - bump)) / bump**2
        for bump in (0.1, 0.5, 2.0)
    )
    read = lattice_greeks(DIVIDEND_CALL, OptionType.CALL, steps=1000, dividends=ONE_DIVIDEND)
    section = lattice_greeks_section()
    assert (
        f"1,000 layers give a bumped gamma of {small:.4f}, {middle:.4f} or {large:.4f} for "
        "bumps of 0.1, 0.5 and 2.0."
    ) in section
    assert f"Read off the tree it is {read.gamma:.5f}," in section
    assert "and it moves by less than 2e-5 out to 8,000 layers." in section


def written(value: float) -> str:
    """Two significant figures with the exponent as the README writes it: ``-3.3e-5``."""
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def test_the_front_page_quotes_the_european_errors_at_first_order() -> None:
    """Each error against the closed form, at 400 and 1,600 layers, to two figures."""
    inputs = Inputs(100.0, 95.0, 0.5, 0.04, 0.22)
    errors: dict[str, list[str]] = {"delta": [], "gamma": [], "theta": []}
    for steps in (400, 1600):
        read = lattice_greeks(inputs, OptionType.CALL, steps=steps, exercise=Exercise.EUROPEAN)
        errors["delta"].append(written(read.delta - greeks.delta(inputs, OptionType.CALL)))
        errors["gamma"].append(written(read.gamma - greeks.gamma(inputs)))
        errors["theta"].append(written(read.theta - greeks.theta(inputs, OptionType.CALL)))
    section = lattice_greeks_section()
    assert "European call at `S=100, K=95, T=0.5, r=0.04, v=0.22`" in section
    for name, (coarse, fine) in errors.items():
        assert f"{name} {coarse} and {fine}" in section, name
    assert "at 400 and 1,600 layers." in section


def test_the_front_page_quotes_what_theta_owes_the_dividend() -> None:
    """The carry term theta has to subtract, on the European version of the call."""
    risky = lattice.escrowed(DIVIDEND_CALL, ONE_DIVIDEND)
    owed = 4.0 * math.exp(-DIVIDEND_CALL.rate * 0.25)
    carry = greeks.delta(risky, OptionType.CALL) * DIVIDEND_CALL.rate * owed
    section = lattice_greeks_section()
    assert f"worth {carry:.2f} a year on the European version of that call" in section

