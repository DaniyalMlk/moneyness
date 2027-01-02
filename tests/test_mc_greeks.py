"""Delta, gamma and vega estimated on the paths that price the option.

Three references, each for what it can see. The European has closed-form
Greeks, so the estimators are held to them and their standard errors are held
to a coverage rate. The geometric-average Asian also has a closed form, and it
is the only exact check on a path with more than one fixing, which is where
gamma's likelihood weight and vega's running Brownian motion do something a
single step cannot show. The arithmetic Asian has no closed form at all, so
there the check is that each pathwise estimate is the derivative of the
simulated price itself: a bump of the price on the same random numbers has to
land on it.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from moneyness import greeks
from moneyness.bsm import Inputs, OptionType
from moneyness.mc_greeks import SimulatedGreeks, asian_greeks, european_greeks
from moneyness.monte_carlo import Estimate, Settings, asian, european, geometric_asian

CASES = (
    Inputs(100.0, 95.0, 0.5, 0.04, 0.22),
    Inputs(100.0, 110.0, 1.0, 0.08, 0.30, carry=0.02),
    Inputs(50.0, 50.0, 0.25, 0.01, 0.40, carry=-0.03),
)

#: Largest |estimate - exact| / standard error is checked against this. Over the
#: 18 European and 12 geometric-Asian estimates below, the largest seen was 2.0.
#: Four standard errors is a one-in-sixteen-thousand event per estimate, so a
#: failure here is a bias and not bad luck.
DEVIATIONS = 4.0

SETTINGS = Settings(paths=40_000, seed=3)


def deviation(estimate: Estimate, exact: float) -> float:
    return abs(estimate.value - exact) / estimate.standard_error


def exact_european(inputs: Inputs, option: OptionType) -> dict[str, float]:
    return {
        "delta": greeks.delta(inputs, option),
        "gamma": greeks.gamma(inputs),
        "vega": greeks.vega(inputs),
    }


def central(function: Callable[[float], float], x: float, h: float) -> tuple[float, float]:
    """First and second central differences of a deterministic function."""
    up, mid, down = function(x + h), function(x), function(x - h)
    return (up - down) / (2.0 * h), (up - 2.0 * mid + down) / (h * h)


@pytest.mark.parametrize("option", list(OptionType))
@pytest.mark.parametrize("inputs", CASES)
def test_european_greeks_land_on_the_closed_forms(inputs: Inputs, option: OptionType) -> None:
    result = european_greeks(inputs, option, SETTINGS)
    for name, exact in exact_european(inputs, option).items():
        estimate: Estimate = getattr(result, name)
        assert deviation(estimate, exact) < DEVIATIONS, (name, estimate, exact)


@pytest.mark.parametrize("option", list(OptionType))
@pytest.mark.parametrize("steps", [4, 12, 52])
@pytest.mark.parametrize("inputs", CASES[:2])
def test_geometric_asian_greeks_land_on_the_closed_form(
    inputs: Inputs, option: OptionType, steps: int
) -> None:
    """The one exact check with more than one fixing.

    The closed form is differenced, which is safe here because it is smooth and
    deterministic: a spot step of 0.01 leaves a truncation error of order 1e-9
    in gamma, far below the 1e-4 standard errors it is compared with.
    """
    result = asian_greeks(inputs, option, steps, SETTINGS, geometric=True)

    def at_spot(spot: float) -> float:
        return geometric_asian(replace(inputs, spot=spot), option, steps)

    def at_vol(vol: float) -> float:
        return geometric_asian(replace(inputs, vol=vol), option, steps)

    delta, gamma = central(at_spot, inputs.spot, 1e-2)
    vega, _ = central(at_vol, inputs.vol, 1e-5)
    assert deviation(result.delta, delta) < DEVIATIONS
    assert deviation(result.gamma, gamma) < DEVIATIONS
    assert deviation(result.vega, vega) < DEVIATIONS


def test_one_fixing_is_a_european() -> None:
    """Identical, not close: the European is the one-fixing Asian, on one code path."""
    for inputs in CASES:
        for option in OptionType:
            assert european_greeks(inputs, option, SETTINGS) == asian_greeks(
                inputs, option, 1, SETTINGS
            )


@pytest.mark.parametrize("steps", [1, 12])
def test_the_price_is_the_uncontrolled_simulation_on_the_same_draws(steps: int) -> None:
    settings = Settings(paths=4_000, seed=11, control=False)
    inputs = CASES[1]
    for option in OptionType:
        result = asian_greeks(inputs, option, steps, settings)
        if steps == 1:
            assert result.value == european(inputs, option, settings)
        assert result.value == asian(inputs, option, steps, settings)


@pytest.mark.parametrize("option", list(OptionType))
def test_pathwise_estimates_are_the_derivatives_of_the_simulated_price(
    option: OptionType,
) -> None:
    """The arithmetic Asian has no closed form; its simulated price does have derivatives.

    On one set of random numbers the simulated price is a function of the spot
    and the volatility that is smooth except where some path's average crosses
    the strike. A bump small enough that no path crosses it sees only the smooth
    part, so the central difference equals the pathwise estimate to the bump's
    own rounding. The largest gaps seen were 1.7e-10 for delta and 1.8e-9 for
    vega. A wrong pathwise weight, such as vega's level dropped or its drift term
    mis-signed, misses by whole units.
    """
    inputs = Inputs(100.0, 100.0, 1.0, 0.05, 0.25)
    settings = Settings(paths=20_000, seed=1, control=False)
    result = asian_greeks(inputs, option, 12, settings)
    h = 1e-5

    def price_at(changed: Inputs) -> float:
        return asian(changed, option, 12, settings).value

    delta = (
        price_at(replace(inputs, spot=inputs.spot + h))
        - price_at(replace(inputs, spot=inputs.spot - h))
    ) / (2.0 * h)
    vega = (
        price_at(replace(inputs, vol=inputs.vol + h))
        - price_at(replace(inputs, vol=inputs.vol - h))
    ) / (2.0 * h)
    assert result.delta.value == pytest.approx(delta, rel=0.0, abs=1e-8)
    assert result.vega.value == pytest.approx(vega, rel=0.0, abs=1e-6)


def test_a_european_vega_is_its_gamma_times_s_squared_v_t_on_every_path() -> None:
    """For one fixing the two weights are one random variable, scaled.

    ``W_T = sqrt(T) z``, so vega's pathwise weight ``S_T (W_T - v T)`` is exactly
    ``S^2 v T`` times gamma's ``S_T / S^2 (z / (v sqrt(T)) - 1)``. The
    closed-form Greeks obey the same identity. The two weights are built by
    different lines of code, one from the running Brownian motion and one from
    the first normal, so this catches either drifting from the other.
    """
    for inputs in CASES:
        for option in OptionType:
            result = european_greeks(inputs, option, SETTINGS)
            scale = inputs.spot**2 * inputs.vol * inputs.time
            assert result.vega.value == pytest.approx(scale * result.gamma.value, rel=1e-12)
            assert result.vega.standard_error == pytest.approx(
                scale * result.gamma.standard_error, rel=1e-9
            )


def test_the_standard_errors_are_honest() -> None:
    """Ninety-five per cent intervals cover the closed form about 95% of the time.

    200 independent runs of 2,000 paths each, over delta and gamma of an
    at-the-money call: 400 intervals, expected to cover 380. Vega is left out
    because for a European its interval covers exactly when gamma's does (see
    the identity test above), so counting it would count gamma twice. An error
    understated by the square root of two, as counting paths instead of pairs
    would understate it, drops the rate to about 83%, or 333 of 400, far
    outside the bound.
    """
    inputs = Inputs(100.0, 100.0, 0.5, 0.03, 0.25)
    exact = exact_european(inputs, OptionType.CALL)
    covered = 0
    for seed in range(200):
        result = european_greeks(inputs, OptionType.CALL, Settings(paths=2_000, seed=seed))
        for name in ("delta", "gamma"):
            low, high = getattr(result, name).interval(0.95)
            covered += low <= exact[name] <= high
    assert 360 <= covered <= 400


def test_the_result_names_the_fixings_and_reports_no_control() -> None:
    result = asian_greeks(CASES[0], OptionType.PUT, 6, Settings(paths=2_000))
    assert isinstance(result, SimulatedGreeks)
    assert result.steps == 6
    for estimate in (result.value, result.delta, result.gamma, result.vega):
        assert estimate.control is None
        assert estimate.paths == 2_000
        assert estimate.samples == 1_000


def test_without_pairing_every_path_is_a_sample() -> None:
    settings = Settings(paths=20_000, seed=2, antithetic=False)
    result = european_greeks(CASES[0], OptionType.CALL, settings)
    assert result.delta.samples == result.delta.paths == 20_000
    exact = exact_european(CASES[0], OptionType.CALL)
    assert deviation(result.delta, exact["delta"]) < DEVIATIONS
    assert deviation(result.gamma, exact["gamma"]) < DEVIATIONS


def test_gamma_gets_noisier_as_the_fixings_get_denser() -> None:
    """The likelihood weight is ``1 / (v sqrt(dt))``, so it grows as the first interval shrinks.

    Measured on the geometric Asian, whose gamma is known: the standard error
    roughly triples from 4 fixings to 52, close to the square root of thirteen,
    while delta's barely moves. The bounds are wide on purpose, because the
    claim is the direction and rough size, not a rate.
    """
    inputs = CASES[0]
    coarse = asian_greeks(inputs, OptionType.CALL, 4, SETTINGS, geometric=True)
    dense = asian_greeks(inputs, OptionType.CALL, 52, SETTINGS, geometric=True)
    gamma_ratio = dense.gamma.standard_error / coarse.gamma.standard_error
    delta_ratio = dense.delta.standard_error / coarse.delta.standard_error
    assert 2.0 < gamma_ratio < 5.0
    assert 0.8 < delta_ratio < 1.25


def test_a_worthless_path_contributes_nothing_but_its_zero() -> None:
    """Far out of the money almost every path pays nothing, and the Greeks are tiny, not NaN."""
    inputs = Inputs(100.0, 400.0, 0.25, 0.02, 0.20)
    result = european_greeks(inputs, OptionType.CALL, Settings(paths=2_000))
    for estimate in (result.value, result.delta, result.gamma, result.vega):
        assert math.isfinite(estimate.value)
        assert math.isfinite(estimate.standard_error)
        assert estimate.value == 0.0


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"time": 0.0}, "time must be positive"),
        ({"vol": 0.0}, "vol must be positive"),
        ({"spot": 0.0}, "spot must be positive"),
    ],
)
def test_a_market_a_simulation_cannot_run_is_refused(
    changes: dict[str, float], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        european_greeks(replace(CASES[0], **changes), OptionType.CALL, SETTINGS)


def test_fewer_than_one_fixing_is_refused() -> None:
    with pytest.raises(ValueError, match="steps must be at least 1, got 0"):
        asian_greeks(CASES[0], OptionType.CALL, 0, SETTINGS)


README = Path(__file__).resolve().parent.parent / "README.md"


def readme_section() -> str:
    """The README's simulated-Greeks section, joined onto single lines.

    The section is cut at the next heading so a figure elsewhere on the page
    cannot satisfy a check meant for this one, and its line breaks are folded
    so a phrase pinned here does not depend on where the paragraph wraps.
    """
    text = README.read_text(encoding="utf-8")
    start = text.index("\n### Greeks from a simulation\n")
    end = text.index("\n## ", start + 1)
    return " ".join(text[start:end].split())


def test_the_readme_quotes_the_noise_gamma_gains_with_the_fixings() -> None:
    inputs = Inputs(100.0, 100.0, 1.0, 0.05, 0.25)
    settings = Settings(paths=20_000)
    coarse = asian_greeks(inputs, OptionType.CALL, 4, settings)
    dense = asian_greeks(inputs, OptionType.CALL, 252, settings)
    gamma = dense.gamma.standard_error / coarse.gamma.standard_error
    delta = dense.delta.standard_error / coarse.delta.standard_error
    phrase = (
        f"gamma's standard error grows {gamma:.1f} times and delta's barely moves "
        f"({delta:.2f} times)"
    )
    assert phrase in readme_section()


def test_the_readme_quotes_what_bumping_costs() -> None:
    """The bumped figures use the controlled price, as a caller bumping would."""
    inputs = Inputs(100.0, 95.0, 0.5, 0.04, 0.22)
    pathwise = european_greeks(inputs, OptionType.CALL, Settings(paths=100_000))
    up = european(replace(inputs, spot=101.0), OptionType.CALL, Settings(paths=100_000, seed=1))
    middle = european(inputs, OptionType.CALL, Settings(paths=100_000, seed=3))
    down = european(replace(inputs, spot=99.0), OptionType.CALL, Settings(paths=100_000, seed=2))
    delta_error = math.hypot(up.standard_error, down.standard_error) / 2.0
    gamma_error = math.sqrt(
        up.standard_error**2 + 4.0 * middle.standard_error**2 + down.standard_error**2
    )
    delta_ratio = delta_error / pathwise.delta.standard_error
    gamma_ratio = gamma_error / pathwise.gamma.standard_error
    section = readme_section()
    assert (
        f"carries {delta_ratio:.1f} times the pathwise standard error, which is "
        f"{round(delta_ratio**2)} times the paths for the same precision"
    ) in section
    assert f"A bumped gamma carries {round(gamma_ratio)} times the standard error" in section
