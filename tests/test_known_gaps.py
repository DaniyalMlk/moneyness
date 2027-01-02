"""The README's known-gaps list defends itself.

A list of shortcomings goes stale first, because closing a gap is satisfying and
deleting the line that described it is not. So each line carries a predicate
that holds only while the gap is real: build the feature and its line fails,
forcing the line off the page.

Two rules decide what is allowed on the list.

**Absences, not refusals.** Much of what this package declines it declines on
purpose — a quote below intrinsic has no implied volatility, an SVI fit with a
butterfly arbitrage is reported rather than repaired — and those are documented
as behaviour where they belong. Relabelling them as gaps would read as candour
and be worth less than no list.

**Call something.** A predicate that searches for a name cannot see the feature
arriving under another one. Each predicate below calls an entry point and
observes the result, or asserts the *exact* shape of a public signature or
result type, so that a new parameter or field under any name breaks it.
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import pkgutil
import re
import typing
from collections.abc import Callable
from pathlib import Path

import pytest

import moneyness
from moneyness import (
    CashDividend,
    Inputs,
    OptionType,
    bjerksund_stensland_2002,
    heston,
    heston_mc,
    lattice,
    mc_greeks,
    monte_carlo,
    pde,
    sabr,
    svi,
)

README = Path(__file__).resolve().parent.parent / "README.md"

#: The heading the list lives under, and the heading that ends it.
SECTION = "## Known gaps"
NEXT_SECTION = "## Running the tests"


def parameters(function: Callable[..., object]) -> tuple[str, ...]:
    return tuple(inspect.signature(function).parameters)


def fields(cls: type) -> tuple[str, ...]:
    return tuple(field.name for field in dataclasses.fields(cls))


def functions_producing(target: type) -> list[str]:
    """Public functions whose result is ``target`` or a dataclass holding one.

    Every module's ``__all__`` is walked, not only the root's: the root is one
    flat namespace and ``calibrate`` there is SVI's, so SABR's — and a Heston
    calibration that collided the same way — would be invisible from it.

    A calibration returns its fitted model directly or inside a result record —
    SABR's returns a ``Calibration`` whose ``parameters`` field is the fitted
    ``SabrParameters`` — so both shapes are looked for, by type, not by name.
    Names come back as ``module.function``.
    """
    found: list[str] = []
    for info in pkgutil.iter_modules(moneyness.__path__):
        module = importlib.import_module(f"moneyness.{info.name}")
        for name in getattr(module, "__all__", ()):
            obj = getattr(module, name)
            if not inspect.isfunction(obj) or obj.__module__ != module.__name__:
                continue
            result = typing.get_type_hints(obj).get("return")
            if result is target or (
                isinstance(result, type)
                and dataclasses.is_dataclass(result)
                and target in typing.get_type_hints(result).values()
            ):
                found.append(f"{info.name}.{name}")
    return found


# --- one predicate per line of the list ----------------------------------- #


def a_cash_dividend_reaches_the_lattice_only() -> None:
    """The lattice takes a schedule; the inputs record and the solver do not.

    The inputs record, the dividend constructor, the finite-difference solver
    and the closed-form approximation have exactly these parameters, so a
    schedule under any name breaks one of them, and handing the constructor a
    schedule where the yield goes fails in the arithmetic rather than being
    read. The lattice half is called, so the line goes if it stops working.
    """
    assert fields(Inputs) == ("spot", "strike", "time", "rate", "vol", "carry")
    assert parameters(Inputs.with_dividend) == (
        "spot",
        "strike",
        "time",
        "rate",
        "vol",
        "dividend",
    )
    assert parameters(pde.price_pde) == (
        "spot",
        "strike",
        "time",
        "rate",
        "vol",
        "option",
        "carry",
        "exercise",
        "mesh",
        "breakpoints",
        "barrier_level",
        "barrier_style",
    )
    assert parameters(bjerksund_stensland_2002) == ("inputs", "option")
    schedule: typing.Any = [(0.5, 2.0)]
    with pytest.raises(TypeError):
        Inputs.with_dividend(100.0, 100.0, 1.0, 0.05, 0.2, schedule)
    # The yield form the line says does exist works on the same numbers.
    Inputs.with_dividend(100.0, 100.0, 1.0, 0.05, 0.2, 0.02)
    # And the lattice does take one: a dividend raises an American put's value.
    inputs = Inputs(100.0, 100.0, 1.0, 0.05, 0.2)
    plain = lattice.price_lattice(inputs, OptionType.PUT, steps=100).value
    paid = lattice.price_lattice(
        inputs, OptionType.PUT, steps=100, dividends=[CashDividend(0.5, 2.0)]
    ).value
    assert paid > plain


def rates_and_carry_are_constants() -> None:
    """A rate as a function of time is refused by both families of pricer.

    The PDE solver already takes a volatility that varies with spot and time,
    which is exactly where a curve would be accepted if one were; it is called
    with such a volatility here so the refusal is about the rate.
    """
    curve: typing.Any = lambda t: 0.05  # noqa: E731
    with pytest.raises(TypeError):
        Inputs(100.0, 100.0, 1.0, curve, 0.2)
    with pytest.raises(TypeError):
        Inputs(100.0, 100.0, 1.0, 0.05, 0.2, carry=curve)
    with pytest.raises(TypeError):
        pde.price_pde(
            spot=100.0,
            strike=100.0,
            time=1.0,
            rate=curve,
            vol=lambda s, t: 0.2,
            option=OptionType.PUT,
        )
    pde.price_pde(
        spot=100.0,
        strike=100.0,
        time=1.0,
        rate=0.05,
        vol=lambda s, t: 0.2,
        option=OptionType.PUT,
    )
    assert fields(heston.Contract) == ("spot", "strike", "time", "rate", "carry")


def heston_is_priced_and_not_calibrated() -> None:
    """Nothing in the package produces a ``Heston`` from quotes.

    The scan is checked against SABR, which does calibrate, so a scan that has
    stopped seeing anything cannot pass this on its own.
    """
    assert functions_producing(heston.Heston) == []
    assert "sabr.calibrate" in functions_producing(sabr.SabrParameters)
    assert set(heston.__all__) == {
        "Branch",
        "Contract",
        "Heston",
        "SmilePoint",
        "branch_discrepancy",
        "char_func",
        "gil_pelaez_price",
        "lewis_price",
        "price",
        "smile",
    }


def heston_has_no_early_exercise() -> None:
    """Every Heston pricer prices a European, and the PDE solver cannot take one.

    The solver is the package's only route to early exercise off a lattice, and
    its volatility is a function of spot and time; a stochastic-volatility
    model is not one.
    """
    contract_pricer = ("model", "contract", "option", "tol")
    for pricer in (heston.price, heston.lewis_price, heston.gil_pelaez_price):
        assert parameters(pricer) == contract_pricer, pricer.__name__
    simulated = ("model", "contract", "option", "steps", "settings", "martingale")
    assert parameters(heston_mc.european) == simulated
    assert parameters(heston_mc.asian) == simulated
    model = heston.Heston(0.04, 1.5, 0.04, 0.5, -0.7)
    as_volatility: typing.Any = model
    with pytest.raises(TypeError, match="not callable"):
        pde.price_pde(
            spot=100.0,
            strike=100.0,
            time=1.0,
            rate=0.05,
            vol=as_volatility,
            option=OptionType.PUT,
            exercise=lattice.Exercise.AMERICAN,
        )


#: The at-the-money American put the README quotes: spot and strike 100, one
#: year, an 8% rate and 20% volatility, priced on 2,000 CRR steps.
def only_european_and_asian_simulations_return_greeks() -> None:
    """Greeks come off a simulation for two payoffs under one model, and no others.

    Every public function that returns simulated Greeks is found by type, so
    one added under any name breaks this. The two that exist take no barrier
    level and no extreme, and the barrier, lookback and Heston simulators are
    called and return a bare ``Estimate``, which has no field to carry a Greek.
    """
    assert functions_producing(mc_greeks.SimulatedGreeks) == [
        "mc_greeks.asian_greeks",
        "mc_greeks.european_greeks",
    ]
    assert parameters(mc_greeks.european_greeks) == ("inputs", "option", "settings")
    assert parameters(mc_greeks.asian_greeks) == (
        "inputs",
        "option",
        "steps",
        "settings",
        "geometric",
    )
    assert fields(monte_carlo.Estimate) == (
        "value",
        "standard_error",
        "samples",
        "paths",
        "control",
    )
    inputs = Inputs(100.0, 100.0, 0.5, 0.03, 0.25)
    settings = monte_carlo.Settings(paths=200)
    simulated = (
        monte_carlo.barrier(
            inputs, OptionType.CALL, 80.0, monte_carlo.Barrier.DOWN_AND_OUT, 4, settings
        ),
        monte_carlo.lookback(
            inputs, OptionType.CALL, monte_carlo.Lookback.FLOATING_STRIKE, 4, settings
        ),
        heston_mc.european(
            heston.Heston(0.04, 1.5, 0.04, 0.5, -0.7),
            heston.Contract(100.0, 100.0, 0.5, 0.03),
            OptionType.CALL,
            4,
            settings,
        ),
    )
    for result in simulated:
        assert type(result) is monte_carlo.Estimate


GAPS: tuple[tuple[str, Callable[[], None]], ...] = (
    (
        "A cash dividend reaches the lattice and nothing else.",
        a_cash_dividend_reaches_the_lattice_only,
    ),
    (
        "Rates and carry are constants.",
        rates_and_carry_are_constants,
    ),
    (
        "Heston can be priced and not calibrated.",
        heston_is_priced_and_not_calibrated,
    ),
    (
        "There is no early exercise under Heston.",
        heston_has_no_early_exercise,
    ),
    (
        "Only a European or an Asian simulation returns Greeks.",
        only_european_and_asian_simulations_return_greeks,
    ),
)


def gaps_section() -> str:
    text = README.read_text(encoding="utf-8")
    start = text.index(f"\n{SECTION}\n")
    end = text.index(f"\n{NEXT_SECTION}\n", start + len(SECTION))
    return text[start:end]


def rendered_bullets() -> list[str]:
    """The bold lead of each bullet under the heading, in page order."""
    return re.findall(r"^- \*\*(.+?)\*\*", gaps_section(), re.MULTILINE)


@pytest.mark.parametrize(("line", "predicate"), GAPS, ids=[line for line, _ in GAPS])
def test_the_gap_is_still_real(line: str, predicate: Callable[[], None]) -> None:
    predicate()


def test_the_page_lists_exactly_the_gaps_with_predicates() -> None:
    """Same lines, same order: a bullet added to the page needs a predicate too."""
    assert rendered_bullets() == [line for line, _ in GAPS]


def test_every_predicate_is_distinct() -> None:
    predicates = [predicate for _, predicate in GAPS]
    assert len(set(predicates)) == len(predicates)


def test_the_section_is_bounded_by_the_heading_that_follows_it() -> None:
    """A section inserted between the two would have its bullets read as gaps."""
    headings = re.findall(r"^## .+$", README.read_text(encoding="utf-8"), re.MULTILINE)
    assert headings.count(SECTION) == 1
    assert headings[headings.index(SECTION) + 1] == NEXT_SECTION


def test_the_producer_scan_reads_both_shapes() -> None:
    """A direct return and a return through a result record are both seen.

    SABR's ``calibrate`` returns a ``Calibration`` directly and a
    ``SabrParameters`` only inside it, so it must turn up under both. SVI's,
    which is the one the root binds, returns its slice inside a ``Fit``.
    """
    assert "sabr.calibrate" in functions_producing(sabr.Calibration)
    assert "sabr.calibrate" in functions_producing(sabr.SabrParameters)
    assert "svi.calibrate" in functions_producing(svi.SVI)
