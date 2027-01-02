# Roadmap

Phases are ordered by dependency. Each one is expected to land with tests that
check the numerics against closed-form results, published reference values, or
an independent method that should agree to a stated tolerance.

## Phase 1 — Pricing core

- [x] Normal density, distribution and quantile functions accurate into the tails
- [x] Generalised Black-Scholes-Merton price under a cost-of-carry parameter
- [x] Spot, forward, futures and currency conventions expressed through that parameter
- [x] Degenerate inputs: zero volatility, zero time, zero spot, zero strike
- [x] Put-call parity asserted as an identity, not an example
- [x] Log-moneyness evaluated so that it survives the approach to the strike
- [x] Validation against an independent evaluation at fifty decimal digits

## Phase 2 — Greeks

- [x] First order: delta, vega, theta
- [x] The discount-rate and cost-of-carry sensitivities, taken separately
- [x] Second order: gamma, vanna, volga
- [x] Third order and the remaining cross-sensitivities: charm, veta, speed, colour, zomma
- [x] Every analytic form checked against a numerical derivative of the price
- [x] Dual delta and dual gamma, the strike sensitivities
- [x] Forward delta, for the currency quoting convention
- [x] Degenerate inputs rejected, where the payoff is kinked and no derivative exists

## Phase 3 — Implied volatility

- [x] No-arbitrage price bounds, and rejection of quotes outside them
- [x] The inversion posed in total volatility on the forward, free of carry and discounting
- [x] Initial guess from the normalised price
- [x] Newton iteration on vega, safeguarded by a maintained bracket
- [x] Brent's method on the bracket, as an independent derivative-free check
- [x] Convergence judged on the step in volatility rather than the price residual
- [x] Round-trip recovery across strike, maturity and volatility, to the bound the quote supports
- [x] Behaviour at the bound: intrinsic-value quotes, and quotes no volatility attains

## Phase 4 — American exercise

- [x] Cox-Ross-Rubinstein and Jarrow-Rudd binomial lattices
- [x] Trinomial lattice, and the stability condition on the layer count
- [x] Early-exercise boundary extracted from the lattice
- [x] Richardson extrapolation over the layer count
- [x] Broadie-Detemple smoothing, without which the extrapolation makes the answer worse
- [x] Convergence to the closed form for the European case
- [x] Bjerksund-Stensland closed-form approximation as an independent check
- [x] The 2002 two-step boundary, on a bivariate normal distribution function built for it

## Phase 5 — Volatility surface

- [x] Total implied variance in log-moneyness coordinates
- [x] Raw SVI slice, and its calibration to a set of quotes
- [x] Butterfly arbitrage: the Durrleman condition on a slice
- [x] Calendar arbitrage: monotone total variance across maturities
- [x] Interpolation in maturity that preserves the calendar condition by
      construction, and is checked against the butterfly condition rather than
      assumed to preserve it — a randomised search for a counterexample came up
      empty, which is evidence and not a proof
- [x] Local volatility from the surface, by the Dupire identity

## Phase 6 — Monte Carlo

- [x] Geometric Brownian motion, exact on the terminal law and on a path
- [x] Antithetic variates and a control variate from the closed form
- [x] Standard error reported with every estimate, and the confidence interval
- [x] Asian and barrier payoffs, including the Brownian-bridge barrier correction
- [x] Convergence to the closed form at the stated rate

## Phase 7 — Interface

- [x] Command-line pricing, Greeks and implied-volatility entry points
- [x] Table output for a strike ladder
- [x] Command-line American valuation, with the exercise boundary
- [x] Table output across maturities
- [x] Surface fitting and arbitrage reporting from the command line
- [x] Continuous integration for the test suite and the type checker, across every
      supported interpreter, with the built wheel's entry point exercised

## Phase 8 — Distribution

- [x] MIT licence text in the tree, and inside both the wheel and the sdist
- [x] Distribution metadata an index can present: authors, keywords, classifiers,
      project URLs, and the licence as an SPDX expression
- [x] `moneyness.__version__`, asserted against both the installed metadata and
      the version declared in `pyproject.toml`
- [x] A release driven by a version tag, publishing with the index's trusted
      publishing flow, so no upload credential exists in the repository — and
      refusing to publish when the tag and the declared version disagree
- [x] The sdist and the wheel each installed into a clean environment, with the
      entry point run out of both, on pull requests as well as on a tag
- [x] A first release on the index: 0.1.0, wheel and sdist, published by the
      tag-driven workflow with provenance attached to both

## Phase 9 — Stochastic volatility

- [x] The Heston variance process as a validated parameter object, reporting the
      Feller condition rather than assuming it
- [x] The characteristic function of the log forward, in the branch-stable
      grouping, with the textbook grouping kept alongside so its failure can be
      measured rather than asserted
- [x] Gauss-Legendre quadrature in the standard library, adaptive on a finite
      range and doubling on the half line, shared with the bivariate normal
- [x] European pricing by Lewis's single integral, and by Heston's pair of
      probabilities as an independent route to the same number
- [x] The zero-volatility-of-variance limit equal to the lognormal price on the
      model's own expected integrated variance, to double precision
- [x] A strike ladder from the command line, reported as implied volatilities so
      the generated smile is readable

## Phase 10 — Simulating the variance process

- [x] Andersen's quadratic-exponential scheme, fitting a non-negative law to the
      exact conditional moments of the square-root process, so the Feller
      condition never enters
- [x] The log price carrying both endpoint variances with weights, and the
      martingale correction that makes the simulated forward exact per step
- [x] European, Asian and barrier payoffs with a standard error, antithetic
      sampling and a control variate, on the interface the lognormal simulation
      already uses
- [x] A Brownian-bridge continuity correction for the barrier, using the step's
      own variance, and the discretely monitored contract available as itself
- [x] Agreement with the transform within the reported error at four steps a
      year, including where the Feller condition fails
- [x] The naive alternative implemented and measured rather than dismissed
- [x] Simulated payoffs from the command line, reporting the gap to the
      transform in standard errors where a transform price exists

## Phase 11 — SABR, and where its formula stops being a price

- [x] The four parameters, each with the constraint it actually has, and a
      correlation of one refused because `x(z)` divides by `1 - rho`
- [x] Hagan's lognormal volatility, with the `z / x(z)` factor taken from its
      series where the ratio has lost its digits
- [x] Hagan's normal volatility as its own expansion rather than a conversion
      of the first
- [x] The displaced variant, for the markets whose forwards are negative
- [x] A Bachelier price, its vega and its inversion, which this package had
      none of
- [x] Calibration of `rho` and `nu` with `alpha` solved from the quote nearest
      the money, so every candidate fits that quote by construction
- [x] The risk-neutral density the smile carries, and a search for where it
      turns negative
- [x] A command-line entry point reporting both conventions, the price each
      implies, and the density

The limits are the whole test strategy, because an asymptotic expansion has
nothing exact to be compared against. Three of them are closed forms sharing no
code with the formula. At `nu = 0` and `beta = 1` the implied volatility is
`alpha` — exactly, measured gap 0.0, because every correction term carries a
factor of `nu` or `(1 - beta)`. At `nu = 0` and `beta = 0` the normal volatility
is `alpha` with the same exactness, which depends on its two moneyness brackets
coinciding at a zero exponent. At `nu = 0` with a general exponent the model is
CEV and the formula is *approximate* — and wrong by the amount its own next term
predicts: at a 2% forward and a 3% strike the gap is 1.704e-03 of the volatility
against the `(1-beta)^2 log^2(F/K) / 24` the expansion carries, which is
1.713e-03.

The two conventions have to price the same option, and how closely depends on
the maturity. They are separate second-order expansions in one small parameter,
not two writings of one expression, so measured two standard deviations out the
gap is 0.0009% of the option's value at a quarter of a year, 0.0081% at one year
and 0.1154% at five. Convertible at the short end, not at the long one.

`beta` is not identifiable from one smile, so it is an argument. Fitting the
same five quotes at four exponents moves `alpha` by a factor of 15.5 — 0.001828
at 0.3 against 0.028328 at 1.0 — and `rho` from -0.263 to -0.389, while the
fitted smile moves by at most 6.1 basis points of volatility.

Two defects in the code, and the second one invalidated a finished measurement.

The `z / x(z)` series had the sign of its linear term wrong. The expansion is
`1 - rho z / 2 + ...` and a plus leaves it wrong by `rho z`, which is 3e-03 at a
`z` of 1e-02 — so the series never beat the ratio at any threshold, and that
reads as a badly chosen threshold rather than as a sign error. With the sign
right the two cross at `|z|` of about 2e-04 where each is wrong by around 5e-13,
and below that the ratio's cancellation takes over entirely: 8.3e-08 wrong at
1e-10 and 8.9e-05 at 1e-12, however small `z` gets.

And the density was being differenced from *call* prices. Below the forward a
call is intrinsic plus a whisper: at a 1% strike against a 2% forward it is
0.0094, four of its last bits divided by a squared step of 1e-06 is 6e-06, and
the density there is smaller than that. That produced a confident "negative
density below 1.0649%, sixteen standard deviations out, nine orders of magnitude
down the tail" — written up, measured across four parameter sets, and rounding
in its entirety. Pricing the out-of-the-money option instead, put-call parity
being linear in the strike so the two second differences agree in exact
arithmetic and only one of them in double precision, the finding inverts:

* No one-year smile tested has a negative density at all down to 1e-04 of the
  forward, at any vol-of-vol up to 1.2 and any correlation.
* The defect needs maturity or vol-of-vol. Over five `nu`, four `rho` and four
  maturities, 61 of 80 combinations have one and all 19 that do not are
  short-dated.
* Where it appears it is not a tail curiosity. At `nu` 0.8, `rho` -0.3 and ten
  years it is negative below 1.7935%, which is 0.795 standard deviations below
  the forward, and ten per cent further down it is -7.118 against a peak of
  749.7 — nearly a per cent of the peak, stable to four digits across three
  decades of differencing step.
* It is on both wings at ten years, not only the low one: -1.61 at a 2.67%
  strike. `density_floor` searches downwards only, which its name says.

So a short-dated SABR smile is a distribution and a long-dated one is not, which
is a more useful statement than either "the formula is fine" or "the formula
admits arbitrage".

Three defects in the tests. The `z / x(z)` series error was bounded linearly
where it is cubic. The at-the-money continuity test was written at offsets where
the smile's own skew moves the volatility by more than the tolerance, which is
the skew working rather than a discontinuity. And the one-year high wing was read
off a column printed to six decimals as `0.000000` and asserted to be exactly
zero; it is 4.2e-10 and perfectly well resolved, which is the same lesson as the
density defect in a smaller form.

## Phase 12 — Variance and volatility swaps

- [x] Fair variance by static replication of the log contract, integrated in
      log-moneyness so both wings are one integrand
- [x] The two exact targets: `sigma^2` under a flat smile and
      `E[int V]/T` under Heston, both reproduced from prices alone
- [x] The cost of a finite strike range in closed form, so a quote ladder can
      be judged before it is trusted
- [x] The discrete sum a desk runs, with the centring term the split at a
      listed strike introduces, exactly rather than to leading order
- [x] The variance of integrated variance for the square-root process, and the
      volatility swap strike it implies
- [x] A command-line entry point over a flat volatility, a Heston model and a
      file of quotes

The replication is model-free, which means for once there are answers known in
advance rather than only answers to compare against each other. A flat
Black-Scholes smile must give back `sigma^2`, and it does, to two or three
units in the last place across twelve volatility and maturity pairs. A Heston
smile must give back `E[int V]/T`, which the model already supplies in closed
form, and it does to 1e-8 relative once the strikes reach far enough.

**That qualification is the finding.** The natural rule for how far is a few
standard deviations of log-moneyness, and under a flat smile it is right: five
leaves 4.4e-08 relative and six leaves 1.2e-10. Under Heston at the same
equivalent volatility it is not close. At a vol-of-vol of 0.3, ten standard
deviations leaves 5.7e-07; at 0.5, 5.3e-05; at 0.8, **1.3e-03** — and reaching
1e-09 there takes thirty, which is log-moneyness of six, or strikes from a
quarter of a per cent of the forward to four hundred times it. The log-contract
weight is `1/K^2`, which is exactly the weight that keeps a fat tail relevant,
and stochastic volatility supplies one. So the width is an argument and the
truncation is reported.

It is reported in closed form, and the closed form is the useful kind. Beyond
the last strike the replicating portfolio stops paying
`g(S) = -log(S/F) + S/F - 1` and pays the *tangent* to it, because there is
nothing further out to buy, so the error is the expected excess of `g` over
that tangent — an elementary lognormal expectation. Against the measurement it
is right to 1e-14 relative at one standard deviation and 2e-11 at four. At
equal log-distance the put wing is the dearer one to lose: 1.32 times at one
standard deviation and 2.32 at four, so a desk one strike short should buy the
low one.

**The market's centring correction is the leading term of an exact
expression.** Splitting puts from calls at `K0`, the largest listed strike at
or below the forward, replicates the log contract centred on `K0` rather than
on the forward, and the identity says precisely what that costs:
`2 (F/K0 - 1 - log(F/K0)) / T`. The convention subtracts `(F/K0 - 1)^2 / T`,
which is its first term and overstates it by 0.67% at a one per cent gap, 6.6%
at ten per cent and 32% at a half. Either one restores second-order convergence
in the strike spacing — halving ratios of 4.00 from a spacing of 2.0 down —
against an uncorrected sum whose ratios are 6.64, 10.71, 2.65, 1.71, 7.23 and
1.46, because its error is set by where the forward happens to fall relative to
the lattice rather than by the spacing. At a coarse lattice the discretisation
error is larger than the difference between the two corrections and can cancel
against it, so the exact form being exact does not make it the better estimate
until the spacing is fine.

**A volatility swap is not the square root of a variance swap, and the usual
correction overshoots.** The second-order expansion needs the variance of
integrated variance, which follows from `Cov(V_s, V_t) = e^{-kappa(t-s)}
Var(V_s)` integrated twice over the triangle; it agrees with an independent
double quadrature of that same covariance to 1e-14 relative, and collapses to
the stationary form at `v0 = theta`. Against 60,000 simulated paths at one
year the predicted discount is 0.0195 in volatility against 0.0153 realised at
a vol-of-vol of 0.5, 0.0343 against 0.0245 at 0.8 and 0.0142 against 0.0114 at
0.3 — ratios of 1.27, 1.40 and 1.25, and 13, 22 and 12 standard errors of the
simulation. Right sign, a quarter to a half too large.

Three defects, and all three were in what was asserted rather than in what was
computed.

The unbounded version came first and does not work, for a reason that belongs
to the price function rather than to the quadrature. A transform price has an
*absolute* accuracy floor: asking for 1e-13 returns 1.48e-12 at log-moneyness 2
and 3.02e-12 at 5, which is not even monotone, and 1.381e-03 at 40 where the
true price is zero to hundreds of digits, while the cost per evaluation rises
from 2.3ms to 34ms. Dividing by the strike makes all of that harmless to the
integral — 1.4e-03 over 2.4e+17 is 6e-21 — but a walk looking for a panel that
contributes nothing is looking for a property the integrand does not have, and
it did not terminate in minutes.

The flat-smile test was written at a fixed width in log-moneyness, which is the
wrong unit: a flat 20% at a quarter of a year and a flat 80% at five years
differ by a factor of eighteen in how far the strikes must reach, so five of
twelve cases were failing on truncation and reading as a broken replication.
The quadrature tolerance has the same problem in reverse, being absolute
against an integral of `sigma^2 T / 2` that spans four orders of magnitude over
the same grid.

And truncation was asserted to be monotone in the width everywhere, which is
true only while truncation is resolved. At a quarter of a year, four units of
log-moneyness is already ample, both numbers sit at the rounding floor, and
neither the ordering nor the sign means anything there — so the test now names
the floor and asserts the monotonicity above it. The same lesson in the other
direction: the truncation prediction cannot be checked past six standard
deviations, where the thing predicted is 4.6e-12 against a fair variance of
0.04.

One more worth recording, because it wasted a measurement. A simulation study
that reuses one seed across every row makes that draw's sampling error look
like a systematic bias: the first attempt at the integrated-variance variance
showed the mean 0.5% high and the variance 1% high in all nine rows, uniformly
enough to read as a scheme defect. With independent seeds the same code agrees
to within 1.5 standard errors.

## Phase 13 — Pricing with the local volatility, not just computing it

- [x] Backward finite differences in log-spot for a general local volatility,
      with a tridiagonal solve and no dependencies
- [x] The payoff kink on a grid node, and the spot read off three nodes rather
      than pinned to one
- [x] Crank-Nicolson started by fully implicit steps, judged on gamma rather
      than on the price
- [x] The time-dependent coefficient read at the step midpoint, and the
      calendar times where it jumps forced onto the time grid
- [x] A bridge from the surface that does the forward-log-moneyness mapping in
      one place
- [x] The front stub: total variance ramped from zero, because the surface read
      literally has a calendar arbitrage at the origin
- [x] The surface recovered from prices solved under its own local volatility
- [x] American exercise, the early-exercise premium differenced on one mesh, and
      the exercise boundary
- [x] Repricing a fitted surface against its own quotes from the command line

The identity was already here. What was missing was any way to check it against
a price, and that matters because the identity is stated in coordinates. Local
variance is `(dw/dT) / g` at log-moneyness measured from the *forward*, and the
local volatility it returns belongs to the spot level whose forward
log-moneyness is `k`. Reading `k` as spot log-moneyness differentiates the same
function and so satisfies every test that differentiates anything. At a carry
of 8% it tilts the recovered smile: `-1.8e-02` in volatility on the left wing
and `+1.0e-02` on the right, against `1.1e-04` done correctly. A level error
would hide in a recalibration. A tilt will not.

**The front of the surface cannot be taken literally.** Total variance is held
flat outside the quoted maturities, so `dw/dT` is zero below the first quote
and the local variance with it, while the implied variance at the first quote
is not zero. That is not an artefact of the extrapolation rule, it is a
calendar arbitrage at the origin: total variance has to vanish as maturity
does, and a surface holding it at its first quoted level all the way down does
not. Nothing reproduces such a surface, and the solver handed it returns
exactly zero for a front-slice at-the-money call. The damage does not stay at
the front either — the two-year point still comes back 0.037 low in volatility,
because variance missed before the first quote is never made up afterwards.
Ramping total variance linearly from zero is the default for that reason, and
it brings the whole ladder back to within 1.5e-03.

**Two measurements that went against the first guess.** Widening the spatial
domain was supposed to be a free safety margin. It is not: at a fixed node
count a wider domain is a coarser one, and the `h^2` term it adds dominates the
truncation it removes by four orders of magnitude, so the error rises
monotonically with the width — `2.4e-04`, `4.2e-04`, `6.4e-04`, `9.2e-04`,
`1.6e-03`, `3.7e-03` from three standard deviations to twelve. Truncation
itself, measured properly with the spacing held fixed, is spent by five: a
one-unit widening moves the price by `2.8e-04` at width two, `5.9e-09` at
three, `6.1e-12` at four, and nothing resolvable after that.

And the implicit start is not about the price. Pure Crank-Nicolson prices a
year-long at-the-money call to `-3.4e-03` on a 400-by-40 mesh, which is
respectable, and returns a gamma of 0.0449 against a true 0.0193 — wrong by
132%. One implicit step gives the *best* price of any setting, `-1.3e-03`, and
still leaves gamma out by `-5.6e-04`. Two cost the price `7.3e-04` and bring
gamma to `+2.2e-05`. Each step after that is a first-order step and costs
about `1.3e-03` for nothing. So the default is two, chosen on a quantity the
price never would have selected.

**The bug the round trip caught.** A theta-scheme that evaluates the spatial
operator at both ends of a step and averages them is second order for a
coefficient smooth in time and first order for one that is not. A local
volatility built from an interpolated surface is piecewise constant in time, so
the step beginning at a quoted maturity was receiving the mean of the two sides
of the jump — wrong by `O(1)` in the coefficient, by `O(dtau)` in the price,
once, and never refining away. Through a single slice, where nothing jumps, the
round trip was already converging at ratios of 3.98 to 4.02. Through four
slices it was going 1.63, 1.83, 1.92. Reading one operator per step at the step
*midpoint* fixed it: 4.00, 3.99, 3.96, and the residual at 3200 nodes fell from
`2.48e-05` to `1.02e-06` in implied volatility. Constant volatility is
unaffected to the last digit, which is the check that this changed how the
coefficient is sampled rather than the scheme.

Aligning the time grid to those jumps is a separate matter, and what it buys is
not a smaller error. On a 1.37-year round trip the aligned error falls at
ratios of 3.77, 4.11, 3.94 and 3.98 under doubling, and the unaligned one goes
1.93, 18.08, 6.54 and then changes sign — happening to be smaller at the two
finest meshes and larger at the two coarsest. Which side of a jump each step
reads depends on where the steps fall, so the sequence scatters. An error that
is not monotone in the mesh cannot be extrapolated, and should not be trusted
at any single mesh either.

One correction the suite forced. The ramped stub makes `dw/dT` constant across
the stub, which was described here as making the local variance constant too.
It does not: Durrleman's denominator depends on the *level* of total variance,
and that level is ramping, so the local variance falls by about a quarter from
the origin to the first quote. At the money the denominator does tend to one,
so the local variance there tends to the front slice's own at-the-money implied
variance — an exact limit, now asserted as one.

## Phase 14 — Where the path went, not just where it ended

- [x] The eight standard single-barrier Europeans in closed form, with the
      ``in`` and the ``out`` forms each written out rather than subtracted
- [x] The package's existing barrier vocabulary reused rather than a second one
      invented
- [x] The structural cases answered exactly: the spot on the barrier, and a
      knock-out that cannot pay without breaching
- [x] A knock-out in the finite-difference solver, with the barrier on a node
      and the domain ending there
- [x] The closed forms checked against the solver as a convergence order, and
      against the existing simulation as a z-score
- [x] Discrete monitoring, with the continuity correction's own accuracy
      measured against the discrete contract rather than assumed
- [x] A command-line entry point that shows the price turning over in
      volatility

This is the first contract here that depends on the running extreme rather than
on the terminal distribution alone. The closed form's own parity identity is
worth having and is weaker than it looks: the table is algebraically consistent
with ``in + out = vanilla``, so asserting it to **7.1e-15** catches a term
copied with the wrong sign and cannot catch the table being the wrong table.

**So the price has three derivations.** The solver marches a grid backwards with
a Dirichlet condition at the barrier and converges on the closed forms at
**ratios of 4.00** under doubling of both mesh dimensions — the order the scheme
supports, so the two agree at the mesh's own accuracy rather than to a chosen
tolerance. `monte_carlo.barrier` reaches them from paths through a Brownian
bridge, within **0.8 standard errors** on all four styles. Nothing is shared
between the three.

**The barrier outranks the strike on the grid, and by how much is measured.**
The domain ends at the barrier, so a barrier between nodes is a barrier moved by
up to half a spacing — first order, against the kink's second order. Displacing
it by half a spacing moves the price by **35, 69, 137 and 273 times** the
on-node error as the mesh refines, the ratio growing because the lower-order
term is taking over. Both levels keep their nodes where they are more than a
step apart, by choosing the number of steps between them rather than the
spacing; closer, the node count is capped at twice the request and the strike is
given up. That cap was eight times the request first and let a barrier five
basis points from the strike build 2442 nodes for a request of 400, which is the
same collapse the strike anchoring was written to avoid, under a guard meant to
prevent it.

**The bug was in the domain, not the spacing**, and it produced the worst kind of
wrong answer. The reach was sized from the barrier rather than from the spot, so
a barrier at ten times the spot put the whole grid above the spot and the
quadratic read extrapolated off the nearest three nodes to **-1183.8 for a call
worth 8.65**. Only one test would have caught it — the one comparing a distant
barrier against the unbarriered solve, which exists to isolate the plumbing from
the formula. Every comparison against the closed form uses a barrier within 20%
of the spot, where the mis-sized domain still contained it. The containment is
now swept directly over both sides, barriers from 1% away to ten times the spot,
four widths and four node counts, rather than guarded and hoped for.

**A knock-out is the one price in this package that falls as volatility rises.**
An up-and-out call peaks at **7.51%** and loses 94% of its value between there
and 40%, because the volatility paying for the optionality also pays for the
knock-out. Vega is +31.0 at 5% and -11.9 at 20%, so it changes sign inside the
quoted range and an implied-volatility solve has two roots or none at almost
every price. None is offered, and the command line says why where someone would
look for one.

**And the continuity correction's accuracy is simulated.** A daily close is
worth +13.3% over continuous monitoring, weekly +28.3% and monthly +54.7%, from
barrier shifts of 0.737%, 1.63% and 3.42% — the price is levered about eighteen
times to the level. Against the discrete contract priced directly with the
bridge turned off, the Broadie-Glasserman-Kou shift is **-0.33%** off daily,
**+0.92%** weekly and **+6.82%** monthly. Excellent daily, fine weekly, seven
per cent high monthly. The docstring said "good for daily, rough for monthly"
before any of this was measured; it now says by how much, and says to simulate
the monthly case instead of quoting the correction.

One name collision, caught before it shipped. The module arrived with its own
``Barrier`` dataclass beside ``Side`` and ``Knock``, which collided with
``monte_carlo.Barrier`` in the package namespace and would have left two ways to
say "up-and-out" in one library. That is the mistake `tenor.g2` made with a
call/put flag, and the fix is the same: one vocabulary per package. Reusing the
enum also gave the simulation the same argument order as the formula, which is
what made it usable as a check at all.

## Phase 15 — A price that can only be bracketed

- [x] The exact first two moments of the discretely monitored arithmetic average
- [x] Put-call parity for the average, which needs only the first moment
- [x] A moment-matched lognormal price, with the regime where it fails measured
      rather than asserted
- [x] Curran's conditioning lower bound, by one root solve and a sum
- [x] Rigorous bounds from AM-GM and from convexity, which hold as inequalities
- [x] The side AM-GM falls on determined by the payoff rather than assumed
- [x] A command-line entry point that leads with the interval and flags a price
      that leaves it

Every price before this one is a formula, a grid or a simulation of something
with a known distribution. The arithmetic average of lognormals has no tractable
distribution at all, which is why `monte_carlo.asian` existed and nothing
analytic did. The gap that leaves is not speed. **A simulation cannot bound
anything:** it returns an estimate and a standard error, so it can say a price is
probably near a number and never that it is certainly above or below one.

Two bounds here are inequalities rather than approximations, and each rests on a
statement about the payoff that holds path by path. AM-GM gives `G <= A`, so
`max(G - K, 0) <= max(A - K, 0)`. Convexity gives
`max(A - K, 0) <= (1/m) sum_i max(S_i - K, 0)`, so an Asian is worth at most the
average of ordinary options on its monitoring dates.

**Which side AM-GM falls on depends on the payoff, and that is the trap.** The
same inequality that makes the geometric *call* cheaper makes the geometric *put*
dearer, because `max(K - G, 0) >= max(K - A, 0)`. Measured at the money with 20%
volatility and twelve fixings: a geometric call of 5.9402 under a true 6.1571,
and a geometric put of 3.6517 *over* a true 3.5355. Treating it as a lower bound
for both would have looked right on every call that was tried. For a put it is
therefore an upper bound, and a far better one than convexity — which allows the
fixings to be independent, where averaging destroys much more variance than that.
The put's interval is **0.118** wide against the call's **0.681**.

**Conditioning on the geometric average rather than discarding it is worth a
factor of six hundred.** Curran's bound exercises when `E[A | G] > K`, which is a
strategy a holder could follow, so its value is below the option's. Because the
two averages move together it is nearly exact: against two million paths it is
low by 6.0e-05 relative at 20% volatility, 3.2e-04 at 40% and 1.5e-03 at 80%,
roughly quadrupling per doubling. At 10% volatility the shortfall came out at 0.3
standard errors of that run, so it is reported as unresolved rather than as a
number — an earlier version of the test asserted 5.1e-06 from exactly that draw.

**The moments do three jobs.** `E[S_i S_j] = S^2 exp(b(t_i + t_j) + v^2 min(t_i,
t_j))` makes both moments finite sums with nothing approximate in them. They give
parity exactly, which is the one check that applies to the simulation, the bound
and the approximation alike. They give the moment-matched price. And they give an
oracle the simulation has to reproduce, which is the only check on that
simulation that does not pass through another approximation.

They also say why an Asian is cheap: twelve monthly fixings leave a matched
log-variance of **0.01526** against the terminal price's 0.04 at 20% volatility,
so an effective volatility of **12.35%**. The dense-fixing limit is the textbook
`v^2 T / 3`, approached as `1/3 + 1/(2m)` — at three thousand fixings that
predicts 0.333500 against a measured **0.333503**. That third is a *zero-carry*
statement: at a 5% cost of carry the limit sits at 0.3377 instead, because
`exp(b t)` weights the later and more variable part of the path more heavily. The
test asserted a third with a carry in force and failed by eight times its own
tolerance.

**Moment matching's error changes sign twice, so no tolerance describes it.** At
the money it reads high — 6.1e-04, 1.4e-03, 3.0e-03, 8.5e-03 and 3.0e-02 relative
at 5%, 10%, 20%, 40% and 80% volatility over a year, two to three times worse per
doubling rather than the order of magnitude the shape of the problem suggests. Out
of the money it reads **low enough to break the lower bound**: a call struck at
120 against a spot of 100 is 9.2% below Curran's bound at 10% volatility, 3.4%
below at 20%, 1.8% at 30% and 0.79% at 40%.

Then it crosses. At 60% the same option is 0.9% *above* the bound and at 80% it is
2.7% above, so the shrinking violations at moderate volatility point the wrong way
about what happens next. The 40% figure was first recorded as 7.9% from misreading
`-7.86e-03` as a percentage, which made the trend look monotone and hid the
crossing entirely.

That is what the bounds are for. Nothing else in the module could tell that the
moment-matched price at 120 is wrong, because there is no closed form to compare
it against and the simulation's standard error is wider than the error being
looked for at low volatility. A rigorous inequality can.

## Phase 16 — Two assets, and a bound that reads the correlation

- [x] A pair of lognormal assets carrying two forwards, two volatilities and a
      correlation, with each asset's carry applied on the way in
- [x] Margrabe's exchange option, exact, as the zero-strike reference
- [x] The exact price by conditioning on the second asset, as one integral of a
      Black-76 call against a normal density
- [x] The conditional option's passage through the money located and placed on
      a panel edge, which is where the integrand is kinked rather than merely
      awkward
- [x] A closed-form truncation bound, and the ceiling solved from the tolerance
      rather than chosen
- [x] The accuracy floor measured and reported, since round-off scales with the
      payoff and not with the answer
- [x] Kirk's approximation, with its error measured across strike and
      correlation instead of asserted to be small
- [x] A sub-replicating half-space as a rigorous lower bound, valid for every
      direction and offset so that the search cannot break it
- [x] Super-replication by two vanilla options, shown to equal the price at a
      correlation of minus one rather than merely to bound it
- [x] A command-line entry point that leads with the interval and flags an
      approximation that leaves it

Three routes to one price, and the reason for three is the same as in Phase 15:
the difference of two lognormals has no closed form, so an approximation on its
own cannot be checked. Conditioning on the second asset is exact — given the
variate that drives it, the first asset is still lognormal with a shifted
forward and a reduced variance, so the conditional payoff is a Black-76 call
struck at `S2(z) + K`. Margrabe's formula is the independent reference at a zero
strike, and two more reductions check the rest: with no volatility on the second
asset the spread option is a Black call struck at `F2 + K`, and with none on the
first it is a Black put on the second struck at `F1 - K`. All three agree to
better than 1e-12 relative.

**The kink has to be on a panel edge, and missing it does not look like an
error.** With no volatility on the first asset the integrand is genuinely
kinked at one point. Uniform panels at 24, 48, 96 and 192 panels give relative
errors of 9.6e-06, **1.8e-05**, 3.3e-06 and 1.2e-06 — the first refinement makes
it worse, so a two-point convergence check would have reported the method
diverging rather than crawling. With the root of `F1(z) - S2(z) - K` inserted as
an edge the same quadrature is exact to 4.5e-14. That is the fifth module in
which a discontinuity on a panel edge or a grid node was worth four to eight
orders of magnitude.

**The upper bound is not an accuracy, it is a correlation reading.** For any
level `a`, `max(S1 - S2 - K, 0) <= max(S1 - a, 0) + max(a - S2 - K, 0)` path by
path, so two vanilla options bound the spread with no correlation in them at
all. That is also exactly what they can do: a bound holding for every coupling
of the two marginals is the price under the worst one, and for lognormals that
coupling is attainable. So the optimised portfolio does not approximate the
upper extreme — it **equals** the spread price at a correlation of minus one, to
between 4.2e-14 and 6.7e-14 relative across five strikes. Two routes with
nothing in common, one being two Black formulas and the other a conditional
quadrature, agreeing to machine precision.

Which is also why the bracket is 1.1% of the price wide near a correlation of
minus one and 484% wide at plus 0.9. The width measures distance from the worst
case, not the quality of the method.

### Kirk is not arbitrage-free, and that is measurable

Kirk's approximation reads low at positive correlation and short strikes and
high everywhere else, so no tolerance describes it. At 18 of 84 points swept it
is outside the rigorous interval: fifteen below the sub-replicating lower bound,
by up to 1.1e-03 relative at a correlation of 0.99 and a strike of 2, and three
above the super-replicating upper bound at correlations near minus one and far
strikes, by **1.9e-02** at a correlation of -0.99 and a strike of 40. The second
is the worse kind of wrong: a price above the vanilla super-replication cost is
above what *any* coupling of the two marginals can produce, so it is not a
mispricing of this model but a number no model can return.

The size of the error is monotone in the strike only where its sign is fixed. At
all six non-positive correlations swept it reads high at every strike and grows
with it; at correlations of 0.5 and 0.95 the crossing lands inside the strike
range and the ordering fails. Neither of those is a correlation a sweep of the
negative side would have reached, which is how the first version of that test
passed on a false claim.

### The lower bound's gap is not monotone in the correlation

The half-space bound is exact at both ends — one driving variate at either, so
the exercise region genuinely is a half-space — and loosest in between. At a
strike of 5 its relative gap runs 3.1e-10, 1.0e-06, 5.9e-06, 2.4e-05, 6.9e-05,
1.2e-04 and back down to 1.0e-06 as the correlation goes -0.99, -0.9, 0, 0.5,
0.8, 0.95, 0.999. Asserting that it tightens with the correlation would have
passed on any sweep stopping at 0.9.

It is usually the better number. Over the whole grid its gap is a median sixty
times smaller than Kirk's error and up to ten million times smaller at a
correlation of -0.99. But it loses at eight of eighty-four points, by up to a
factor of three at high correlation and far strikes, so the case for it is not
that it is always closer. It is that its error has a sign.

## Phase 17 — Where the path got to

- [x] The distribution of the running maximum and minimum under the
      cost-of-carry model, public rather than buried in a pricer, with the two
      values that are exact returned exactly
- [x] The undiscounted expectations of the extreme's excess and shortfall, in
      closed form, as the one integral the four contracts are rearrangements of
- [x] The two groupings of that integral written out, because the one with the
      carry in the denominator divides by zero on an option on a future
- [x] The crossover between them placed by a sweep, with the worst relative
      error of the pair reported against each one alone
- [x] The four lookbacks, each taking the extreme recorded so far, since the
      contract is almost always seasoned by the time a price is wanted
- [x] The exact relations between them asserted as identities: the translation
      in the strike, and the forward between the two contracts on the maximum
- [x] Rigorous inequalities against the European, which hold on the payoff and
      so cannot be satisfied by a self-consistent wrong formula
- [x] A simulation that draws each step's extreme from the Brownian bridge, so
      that it is unbiased for the continuous contract rather than converging to
      it, checked over independent seeds for the sign of its deviation
- [x] The discretely monitored contract priced as itself, since a lookback has
      no level to shift the way a barrier does
- [x] A command-line entry point whose monitoring table is simulated, and says
      so

The two modules on path-dependent payoffs divide the reflection principle
between them. Phase 14 needed the probability that the running extreme crossed
a level; this one needs the whole law, and once that law is written down the
four textbook formulas collapse into one integral of its tail plus four
rearrangements. That is worth doing for a reason beyond tidiness: four
transcribed formulas have four opportunities for a term to go in with the wrong
sign and no way to tell, while one integral checked against fifty-digit
quadrature has one.

### Zero carry is a case, not a corner

The analytic integral produces `sigma^2 / (2b)` multiplying a difference of two
terms that converge as the carry goes to zero, so the form everybody writes
down raises on a contract this package explicitly supports. Regrouping it
around an `expm1` and a symmetric band of the normal law reaches the limit
instead of approaching it — and then fails when the carry is large, where the
first form is exact. Neither is right everywhere and the pair is, which is why
both are in the module rather than one.

### A barrier's monitoring correction has no lookback analogue

Shifting the barrier away from the spot by `exp(0.5826 sigma sqrt(dt))` turns a
discretely monitored contract into a continuously monitored one at a different
level, and that is why phase 14 could tabulate monitoring in closed form. There
is no level in a lookback to shift; the correction is to the extreme, and the
extreme is the payoff. So the discrete contract is simulated, and the gap is
worth knowing: 17.8% at a monthly fix on a one-year contract, which is in the
other direction from the barrier's +13.3% daily and of the same order.

## Phase 18 — A decision taken before the payoff is known

Every payoff priced so far is fixed when the trade is struck. Two families are
not: at a date before maturity the holder decides something and what they hold
afterwards depends on it. A chooser defers the direction; a compound option
defers the purchase. Both need a critical spot at the decision date and the
joint law of the spot at two dates, and both have identities that pin them with
none of this module's own arithmetic in them.

- [x] The simple chooser in closed form, with the vanilla pair put-call parity
      decomposes it into exposed rather than hidden
- [x] All four compound options, with the critical spot bisected and returned
      so the exercise probability reads as a probability
- [x] The degenerate cases that are trades rather than errors: a zero premium,
      a premium no inner option can reach, a decision now, a decision at
      maturity
- [x] A command-line route that prints the residual of every identity beside
      the price it checks

### The decomposition is the contract, not a check bolted on afterwards

At the decision date the holder has `max(C, P)`, which is `C + max(P - C, 0)`,
and put-call parity makes `P - C` a known linear function of the spot. So the
choice is a call struck at `K` to maturity plus `exp((b - r)(T - t))` puts
struck at `K exp(-b (T - t))` expiring at the *decision* date. Rubinstein's
closed form is that written as four normal integrals, and the two agree to
1.8e-14 at worst over six parameter sets spanning strikes from 80 to 120,
carries from -0.03 to 0.08 and volatilities from 15% to 60%. Both are kept,
because a closed form with an independent derivation to check it against is
worth more than either alone.

The decomposition also supplies the two limits for free. With the decision at
maturity the put leg expires with the option and the chooser is a straddle. With
the decision now the holder chooses knowing both prices and the chooser is the
larger of the two vanillas — reached exactly, because the closed form's `y`
divides by the square root of zero and the branch has to be right rather than
nearly right.

### One parity validates both halves of a compound pair at once

At the decision date a call-on-call pays `max(C - K1, 0)` and a put-on-call pays
`max(K1 - C, 0)`, so their difference is `C - K1` pathwise and the discounted
difference is the inner option less the discounted premium. Nothing from this
module appears on the right. The residual is at worst 7.1e-15 across four
parameter sets per pair, and it constrains four bivariate arguments and two
correlation signs for each pair simultaneously — which is what makes the
put-side formulas trustworthy, since an error in either member breaks it.

An antithetic simulation agrees independently: only the spot at the decision
date is drawn and the inner option is priced in closed form there, so the
estimator has no discretisation error at all. Over five seeds for each of the
four pairs the twenty deviations run from -1.52 to +0.93 standard errors and
take both signs within every pair.

### The payoff algebra does not reduce to one option in every case

With the decision date at the maturity the inner option is worth its intrinsic,
and three of the four compounds become a single vanilla on a shifted strike. The
fourth does not. Capping `max(K1 - (S - K)^+, 0)` truncates the payoff at both
ends — flat at the premium below the inner strike, zero above `K + K1` — so it
is a put struck at `K + K1` less a put struck at `K`. Writing it as the single
shifted put overpays by the whole flat region: 9.881 against a correct 2.422,
four times the price, with the overpayment concentrated where the contract is
most likely to pay.

### What the deferral is worth, stated as a trade

A compound option is not a cheap option. At a 100 strike, one year, 25%
volatility and a six-month decision, the inner call is worth 12.336 and the
call-on-call on a 5.00 premium is worth 8.381, against 12.336 less
5.00 exp(-0.025) = 7.459 for buying it forward. The right to decline is worth
0.922, which parity makes exactly the put-on-call — so a compound option is a
forward purchase plus an option on the premium, and that is the sentence the
command line prints rather than a price on its own.

## Phase 19 — Two assets, two currencies, and one correlation

- [x] All four cross-currency contracts: foreign struck, quanto, composite and
      an exchange rate option with a share as its notional
- [x] The quanto as a drift correction rather than as its own formula
- [x] The equity-linked contract as an exchange option, because its payoff is a
      difference of two domestic tradeables
- [x] Each price against a two-asset simulation under the domestic risk-neutral
      measure, for calls and puts and for both signs of the correlation
- [x] The foreign-struck price's invariance to the exchange rate's volatility and
      correlation, asserted to the last bit
- [x] The three struck contracts collapsed onto one number, which pins the three
      strike conventions against each other
- [x] The correlation's effect on each contract measured, not described
- [x] The cost of the other quotation's correlation, measured
- [x] `(sigma_X, rho)` recovered from two quotes in closed form, with
      inconsistent pairs refused
- [x] A `quanto` subcommand that prints the four together

### One number, four behaviours

The correlation between the share and the exchange rate is absent from the
foreign-struck price, lowers a quanto call, and raises both a composite call and
an equity-linked one. It enters the quanto drift with a minus and the product's
variance with a plus, so a single estimate moves two of these prices in opposite
directions. Across correlations from -0.8 to +0.8 on a one-year option, the
quanto loses 28.1% of its value, the composite gains 162.5% and the
equity-linked one gains 56.1%, while the foreign-struck price does not move by a
single bit.

The invariance is the one worth asserting rather than assuming. Converting a
foreign-currency payoff at whatever rate prevails is holding the foreign claim,
so the domestic value is today's rate times the foreign-currency price and
neither the exchange rate's volatility nor the correlation can appear. It is the
only contract here where a correlation estimate cannot be wrong.

### The sign of the correlation depends on which way the rate is quoted

Quoting the exchange rate the other way up negates the correlation and leaves
its magnitude alone, so a figure taken from a screen in the other convention is
exactly as plausible and exactly wrong. The quanto drift then moves by
`2 rho sigma_S sigma_X` rather than vanishing, and a quanto call comes out 8.6%
too high at a correlation of 0.2, 15.5% at 0.35 and 41.9% at 0.85. There is
nothing in the price to say so. `CrossCurrency.inverted` performs the change of
quotation properly, and applying it twice is the identity.

### Three strike conventions, pinned by a degenerate case

The three struck contracts strike in three places: twice in foreign currency and
once in domestic. At zero exchange rate volatility, with the foreign strike
converted at the forward rate and the quanto's fixed rate set to that forward,
all three equal today's rate times the foreign-currency option to within six
parts in 1e15. That is the check that would catch any one of them being written
in the wrong currency, and no amount of agreement with a simulation would,
because the simulation would be wrong in the same way.

### Neither quote identifies the pair and both of them do

A quanto price depends on the exchange rate volatility and the correlation only
through the product `rho sigma_X`. Five pairs along that curve — `sigma_X` from
0.05 to 0.50 with the correlation scaled to match — give quanto prices equal in
every bit, while their composite prices differ by 42%. A composite price depends
only on `sigma_X^2 + 2 rho sigma_S sigma_X`; three pairs along *that* curve give
composite prices equal to 1e-13 while their quanto prices differ by 19%.

So the two quotes are two different functions of the pair, and together they are
linear in `(rho sigma_X, sigma_X^2)`. `implied_fx_pair` inverts them with no
search at all. The closed form is also what makes the failure legible: an
inconsistent pair of quotes produces a negative variance, which is reported as
such, where a two-dimensional search would have returned a plausible-looking
corner with a poor residual and left the caller to notice.

One rounding detail had to be handled rather than argued away. A perfectly
correlated pair inverts to a correlation of one and a few bits, because the
answer is a ratio of two quantities each of which has been through a square
root. Refusing that as out of range would be a worse failure than reporting
`1 + 4e-16`, so the boundary is snapped within a billionth and anything beyond
it is still refused.

## Phase 20 — The command line explains itself

- [x] Help text on every option, so the same flag is not documented on one
      subcommand and bare on the next — the shared market helper described
      spot, time, volatility, rate and carry, and the commands that declared
      them individually described nothing
- [x] One wording per setting, taken from that helper, so the market arguments
      read the same way wherever they appear
- [x] The settings that are not shared described on their own terms: which
      currency each quanto rate belongs to, which leg of a spread a volatility
      is, and that the barrier type is ignored unless the payoff is one
- [x] A parametrised sweep that renders `--help` for the root parser and every
      subcommand, since a help string is expanded only when it is displayed
- [x] Commands enumerated by walking the parser, recursively, rather than
      listed by hand
- [x] A completeness check that every argument carries help at all
- [x] The sweep verified against the regression it exists for
- [x] The same sweep in CI against the built wheel

## Phase 21 — The evidence goes above the install line

- [x] One script recomputing every figure the front page quotes, against the
      fifty-digit reference that shares no code, rearrangement or branch
      structure with the implementation
- [x] A grid chosen for the wings and the limits rather than the textbook
      middle: a spot at two fifths of the strike and nearly four times it,
      three days and ten years, a negative carry, 5% to 80% volatility
- [x] The Greeks against numerical derivatives of that price, since a second
      closed form is another chance to make the same algebra mistake twice
- [x] Put-call parity as the one check independent of the reference, because a
      call and a put wrong the same way pass the comparison and fail the identity
- [x] The price reported twice — relatively above 1e-8 of spot, absolutely
      everywhere — since one figure would be a lie in one direction or the other
- [x] The implied volatility graded by vega rather than reported as one error:
      206 of 648 quotes on this grid are not questions a solver can answer, and
      a single figure would describe the worst question
- [x] The width of the repricing set published for one of those quotes, since
      a monotone function is not a steep one and a solver always returns a number
- [x] Both directions of the pin confirmed to fail before being relied on
- [x] A third direction added after a careless edit loosened an enforced bound
      while the rendered text went on claiming the old one, with nothing
      catching it: the rendered claim is now read against the bound the check
      enforces, not against a second transcription of it

## Phase 22 — Options nobody had chosen

A documented parameter with a default is a claim: that the caller may choose,
and that choosing works. Three parameters here had never been supplied by any
call site, so each only ever ran with the value its author picked. Two of them
were not keeping their promise.

- [x] `spread_price(panels_per_unit=)` refused when it is not positive and
      finite, the way the tolerance beside it already was — unguarded, a density
      of zero fell through to the eight-panel floor and returned a price
- [x] Why that went unnoticed written down: on a smooth pair eight panels of an
      order-24 rule already integrate to machine precision, so the parameter
      looks inert. Where the conditional option is nearly intrinsic it is not,
      and the floor sits 1.2e-06 relative away from a dense run
- [x] The convergence measured and pinned strictly falling — 2.2e-07 at one
      panel per unit to 1.1e-15 at eight — over the range where the floor and
      double precision both leave room, since a non-strict comparison over a
      wider range passes against a density capped part way
- [x] `calibrate(restarts=)` refusing a count below one instead of silently
      searching from a single vertex, and the cap of four stated in the
      docstring
- [x] The cap measured before being documented rather than lifted: over twelve
      noisy smiles with vertices across `m` in plus or minus two and `s` over
      two decades, twelve further starting vertices matched the best of these
      four to five significant figures every time
- [x] The count pinned three ways — never fits worse, the same past four, not
      the same at one — because any two of those three pass against a parameter
      that is ignored
- [x] `adaptive_quad(budget=)` exercised as what it is for: two integrals
      spending from one count, and the refusal when the count runs out
- [x] The probe made a gate, with no exemption mechanism, counting positional
      arguments as choices — four options here, the Heston branch among them,
      are only ever supplied that way
- [x] Thirteen ways of breaking it confirmed to fail first, the gate among them

What the sweep turned up on the way. `critical_states` had a test for finding
the roots of the conditional moneyness and nothing that checked they are placed
on panel edges, so removing the insertion left the suite green. At one panel per
unit on a nearly-intrinsic pair that insertion is the difference between 2.2e-07
and 5.7e-05 relative, and it is pinned now, with a smooth pair asserted
insensitive so that the claim is about the kink rather than about panels.

## Phase 23 — Eight names, three models, one flat namespace

Black-Scholes-Merton, Heston and the quanto contract all have a `price`. Heston
and SABR both have a `smile`. SVI and SABR both have a `calibrate` and a
`density`. Both simulators have a `european`, an `asian` and a `barrier`. The
package root is one flat namespace, so eight names arrive from more than one
module and nine declarations lose.

That is the right shape — `heston.price` is the price, and a caller holding a
`Heston` wants it under that name — but nothing said so. The README imported
`price` from `moneyness.heston` in the middle of a page whose other examples
import from the root, where a workaround reads as a style choice.

- [x] The eight collisions tabulated, with the module the root carries each name
      from, the modules it shadows, and what distinguishes them
- [x] The table asserted to be exactly the set of multiply-declared names, in
      both directions, so a new collision is a decision rather than an import
- [x] Every module the table names asserted to declare the name, so a rename
      cannot leave a stale row
- [x] The root asserted to bind the winner, since reordering the imports in
      `__init__.py` is all it would take to hand callers another model's price
      and nothing else looked at that
- [x] `optimise` recorded alongside `cli` as deliberately absent from the root,
      with the reasoning, because an undocumented absence and an oversight look
      identical
- [x] A README example asserted to reach into a module only for a name the root
      cannot supply — one imported `Quote` and `solve` from `moneyness.implied`
      while both sit at the root, which is what made the `heston` one hard to
      read as deliberate
- [x] The probe reading `__all__` from the syntax tree rather than from the
      imported module's attributes, since three of `deferred`'s exports are bare
      numbers and carry no `__module__`
- [x] Eleven ways of breaking it confirmed to fail first, each by the rule aimed
      at it

`ruff` was never going to find this. `F811` fires on a redefinition, and a
redefinition needs both sides in one namespace; the root imports one side of
each pair.

## Phase 24 — Public in its module, absent from the root

With the collisions tabled, what was left was nine names a module declares
public that the package root did not carry, and one name the root carried that
its own module did not declare. None of the nine collided with anything; the
absences were inconsistency rather than decision.

- [x] `implied.black` and `implied.black_vega` at the root — the undiscounted
      Black price in total-volatility coordinates, which `tests/reference.py`
      and three test modules already use, so a caller wanting Black-76 had to
      know to look inside the module for it
- [x] `heston_mc.paths` at the root
- [x] `spread.FLOOR_EPSILONS`, `spread.half_space_value` and
      `spread.vanilla_split` at the root
- [x] `deferred.CRITICAL_ITERATIONS`, `CRITICAL_LOWER` and `CRITICAL_UPPER` at
      the root. `BARRIER_DIGITS` and `CARRY_CROSSOVER` are the same kind of
      module-level tuning constant and were already there, which is what made
      these three an oversight rather than a different choice
- [x] `heston` declaring `SmilePoint`, which it defines and which `heston.smile`
      returns, so `from moneyness.heston import *` no longer hands back a
      function without the type of its own return value
- [x] The root asserted to be *exactly* the union of every public module's
      `__all__` plus `__version__` — an equality, since a containment would have
      passed throughout
- [x] The two reasons a declared name may be absent held to the two existing
      tables, module-only and collision loser, so neither can grow silently
- [x] Nothing allowed to reach the root without being named in its `__all__`
- [x] Four more ways of breaking it confirmed to fail first, both directions of
      the equality among them

## Phase 25 — The documents say what happened

The status section narrated phases 1 to 17 for seven phases after the roadmap
passed them, and closed by saying the first release was still waiting on the
index after 0.1.0 had been published. The roadmap carried that release as an
open item twice, the second copy filed under phase 18. The release example
tagged a version that can never be published again. The suite was green
throughout because nothing in it read either document.

- [x] The release recorded under phase 8 and the stray copy removed
- [x] A status section that names every phase and closes on a count
- [x] The count recomputed from the roadmap's headings, and every phase
      required to be named in the status narrative rather than only counted
- [x] A document claiming every phase done held to having no unchecked box
- [x] The roadmap's numbering held to no duplicate, no gap and no descent, with
      every cross-reference naming an earlier phase that exists
- [x] The README's numbered decisions held to running in order with none
      skipped
- [x] The release example reading the version off the package instead of
      naming one
- [x] Every rule tested against text built for it, since several are not
      exercised by the documents as they stand — the first version of the
      reference probe skipped whole heading lines and could not see a phase a
      title names
- [x] Nine ways of breaking the documents confirmed to fail first, the
      documents on `main` before this change among them

## Phase 26 — A carry that was never checked

`Inputs`, `heston.Contract` and `implied.Quote` each validated finiteness with
a loop over a hand-written tuple of field names. The loop had been copied three
times and every copy left out `carry`, the one optional field, so a NaN or
infinite carry was accepted and priced. A carry of minus infinity priced a put
at 95.12 with nothing to say it was wrong, and the command line printed
`call  nan` and exited 0 on `--dividend nan`.

- [x] All three records refusing a non-finite carry with the message every
      other field already gave, and the dividend route reaching the same check
- [x] The command line exiting 1 with that message, for `--carry` and
      `--dividend`, instead of printing `nan`
- [x] Every float field of every public record that validates set to NaN and to
      both infinities and required to be refused; twelve records, three of
      which failed before this change
- [x] A refusal counted only when the error names the field, since arithmetic
      failing downstream raises a `ValueError` too and names nothing
- [x] The table of records asserted to cover every public dataclass with a
      validator, so a new one joins the sweep or fails it
- [x] Six ways of breaking it confirmed to fail first: each of the three fixes
      reverted, a record dropped from the table, the field filter narrowed to
      plain `float`, and any `ValueError` counted as a refusal

## Phase 27 — What the package does not do

The front page documented a great deal of deliberate behaviour and nothing
that was simply absent. Six absences came out of the public signatures, none
of them a choice anything in the code defends.

- [x] A known-gaps section above the test instructions, kept apart from the
      deliberate refusals, which stay documented where they happen
- [x] One predicate per line, each calling an entry point or pinning an exact
      signature or result type, so the feature arriving under any name fails it
- [x] The calibration scan walking every module rather than the root, because
      the root's `calibrate` is SVI's and a root-only scan could not see
      SABR's, nor a Heston fit shadowed the same way; checked against both
- [x] The scan reading through a result record as well as a direct return,
      since a fitted model usually comes back inside one
- [x] The implied-volatility bias measured rather than described, with the
      European price at the same volatility inverted beside it as the control,
      and the figure on the page recomputed to the digit it is quoted to
- [x] The page and the predicates held to the same lines in the same order, and
      the section bounded by the heading that follows it
- [x] Ten ways of breaking it confirmed to fail first: each gap closed under a
      name its predicate never mentions, a bullet removed, a bullet added with
      no predicate, the quoted figure moved, and a section inserted below

## Phase 28 — A parameter only a private import could fill

`adaptive_quad` is at the root, and its last parameter was
`budget: _Budget | None`. The only argument it could take was a private class,
so every test of it imported `moneyness.quadrature._Budget`, and no caller
outside the package could reasonably pass one. The surface checks of phase 24
ask whether each declared name reaches the root, and a private name is declared
by nobody, so none of them could see it.

- [x] The panel allowance behind `_adaptive_quad`, where the half-line rule
      passes one count down its whole walk; `adaptive_quad` always starts a
      fresh one, as it did whenever the argument was omitted
- [x] A gate on every root function, every public method and property of every
      root class including those inherited from a package class, and every
      field of a root class: each package class its annotations mention is the
      very object the root binds, compared by identity because eight names are
      declared by more than one module
- [x] Aliases read from source, because `typing.get_type_hints` expands one
      before anything can look at it, so a resolved-hint check passes every
      alias whatever the root does
- [x] The probe's own rules tested against source written for each, which found
      its blind spot: `typing.get_args(Callable[[A], B])` hands back the
      parameters as a plain list, so a class appearing only as a callback's
      parameter was invisible
- [x] Four ways of breaking it confirmed to fail first, each caught by the rule
      aimed at it: the budget restored to the public signature, a same-named
      class that is not the root's, a public alias absent from the root, and a
      private class inside a callback's parameter list

## Phase 29 — Cash dividends on the lattice

Narrows the first line of phase 27's list. A dividend could only be a
continuous yield, which is the wrong model for a share paying a known amount
on a known date, and most wrong for the American call, whose only reason to be
exercised early is that payment.

- [x] `CashDividend(time, amount)`, refusing a date at or before now, a
      negative amount and anything not finite
- [x] `price_lattice`, `richardson` and `boundary` take a schedule, on the
      escrowed model: the lattice is built on the spot less the present value
      of the dividends still to come, and each is added back, discounted to the
      layer's date, wherever exercise is weighed
- [x] `escrowed`, the inputs with the spot reduced to its risky part, refusing
      dividends worth the whole spot
- [x] A node exactly on an ex-date is ex, with `SAME_INSTANT` deciding what
      exactly means, so layer dates that differ from the ex-date in the last
      bit do not change the answer
- [x] `american --cash-dividend TIME:AMOUNT`, repeatable, which leaves out the
      yield-only approximations rather than apply them to the wrong model
- [x] Hull's five-layer escrowed put reproduced, 4.4404 against the 4.44 he
      prints
- [x] Roll-Geske-Whaley written out in the tests from the formula, checked
      against Haug's 4.3860, and the lattice shown to converge to it at first
      order on all three constructions
- [x] Every price without dividends confirmed bit-identical to the lattice
      before the change, across constructions, exercise rights, smoothing,
      extrapolation and the boundary
- [x] The known-gaps line narrowed to "a cash dividend reaches the lattice and
      nothing else" and its predicate rewritten to call the lattice

### A rounding decision that moved a figure

The first measurement against Roll-Geske-Whaley gave -1.9e-3 at 400 layers.
The ex-date at 0.25 is layer 300 of 400, and `300 * (T / 400)` came out a hair
below 0.25, so that node was read as cum and the call could take the dividend
at the instant it was paid. At other counts the same node rounded the other
way. Deciding it by a tolerance rather than by rounding moved the 400-layer
error to -3.5e-3 and made the sequence cleanly first order. The earlier
figures were first order too until 3,200 layers, where the error changed sign.

## Phase 30 — Greeks from the lattice

Narrows the last line of phase 27's list. A lattice returned a price and
nothing to hedge with, and the obvious remedy, bumping the spot and pricing
again, is the wrong one on a lattice: the price is not smooth in the spot.

- [x] `lattice_greeks` with the arguments of `price_lattice`, returning the
      price with delta, gamma and theta, read off the nodes nearest the root of
      the same backward induction
- [x] The induction shared between the two, with the price unchanged to the
      bit across 576 combinations of construction, exercise right, smoothing,
      dividends and layer count before the change was made
- [x] Theta as the decay at an unchanged share price: the middle node of the
      reference layer carried back to the starting price along the delta and
      gamma just read, which corrects both Jarrow-Rudd's drifting grid and the
      escrowed share's growing present value
- [x] Europeans held to the closed form at first order on all three
      constructions, and Americans to a repriced lattice where repricing is
      reliable
- [x] A one-dividend call shown to give a bumped gamma that depends on the
      bump, and a lattice reading that does not
- [x] `GREEK_MIN_STEPS`, and refusals for an option at expiry or with no
      volatility
- [x] `american --greeks`
- [x] The known-gaps line narrowed to "a simulation returns no Greeks"

### Why theta needed a correction with a dividend

Holding the risky part fixed while time passes is not holding the share
fixed: the present value of the dividend still to come grows towards its
amount. Read without the correction, theta on a half-year European call with
4.00 paid at the quarter was 0.10 a year away from the closed form at 1,600
layers, and the error did not shrink with more layers. With it the error is
2.1e-3 and first order.

## Phase 31 — Implied volatility from the lattice

Retires a line of phase 27's list. Implied volatility inverted the European
formula only, so an American price came back with its early-exercise premium
read as volatility.

- [x] `lattice_implied_vol` with the arguments of `price_lattice` and a
      `Quote`, returning `LatticeImplied`: the volatility, the price residual,
      the valuations taken and the lattice inverted
- [x] A bracketing secant search in volatility, the Illinois variant of
      regula falsi, because the lattice price is continuous in volatility but
      only piecewise smooth; it stops at a bracket of 1e-12
- [x] The bracket's lower end at the lowest volatility the construction can
      carry at the layer count asked for, and its upper end at
      `IMPLIED_VOL_CEILING`
- [x] Refused: an American quote below what exercising now collects, one
      equal to it, which a whole range of volatilities reproduces, and one
      outside the prices the bracket's two ends produce
- [x] Round trips over three volatilities, both options, all three
      constructions, both exercise rights and a cash dividend, each back to
      1e-9
- [x] `iv --american`, with `--steps`, `--lattice` and `--cash-dividend`,
      printing the European reading of the same quote beside the lattice's
- [x] The known-gaps line and its predicate retired, and the 22.4% it quoted
      moved to the section that explains it, still recomputed

### Two quotes that looked invertible

The first round trips included an American put at 5% volatility, and the
search returned the bottom of its bracket. Below about 6% that put is
exercised at once, so its price is flat at the strike less the spot, and
every volatility in that range reproduces it. Returning one of them would
have been returning the bracket's end and calling it an answer, so such a
quote is now refused.

The stability-floor test was first written with a strike of 100 on a carry of
0.5. That call is so far in the money on the forward that its price barely
depends on the volatility, and the lattice's discretisation error was larger
than the price change the test meant to detect. Struck at the forward, the
price does depend on the volatility, and the floor shows up.

## Phase 32 — Greeks from a simulation

Narrows the last line of phase 27's list. A simulation returned a price and its
standard error, and a hedge ratio off it meant pricing twice and differencing,
with the noise of both runs in the difference.

- [x] `european_greeks` and `asian_greeks`, returning `SimulatedGreeks`: the
      price and delta, gamma and vega, each an `Estimate` with its own standard
      error, from one set of paths
- [x] Delta and vega pathwise; gamma as the pathwise delta differentiated
      through the likelihood ratio of the first increment, because delta's
      payoff jumps at the strike and a pathwise gamma is zero on every path
- [x] Antithetic pairs as the independent sample, as the price has them
- [x] The European as the one-fixing Asian, on one code path, and the price
      identical to the uncontrolled simulation on the same draws
- [x] Held to the closed form for the European and, through a geometric mode,
      for the geometric Asian, the one exact check with more than one fixing;
      for the arithmetic Asian, held to a bump of its own simulated price on
      the same random numbers
- [x] A coverage test that the standard errors are honest
- [x] `simulated-greeks`, printing a European's estimates beside the closed
      forms with the gap in standard errors
- [x] The known-gaps line narrowed to the simulations still without Greeks,
      and its predicate finding Greeks by type rather than by name

### What the likelihood weight costs

Gamma's weight is `1 / (v sqrt(dt))` with `dt` the first monitoring interval,
so an Asian's gamma gets noisier as its fixings get denser while its delta does
not. From 4 fixings to 252 its standard error grows about as the square root of
the fixing count. The README quotes the measured factor, recomputed by a test.

### A vega and a gamma that are one number

For one fixing the Brownian motion at expiry is `sqrt(T) z`, so vega's pathwise
weight is exactly `S^2 v T` times gamma's on every path, and their gaps to the
closed forms agree in standard errors to the last digit. The two weights are
built by different lines, one from the running Brownian motion and one from the
first normal, so the identity is asserted as a check that they agree, and the
coverage test counts gamma's interval and not vega's, which would count the
same event twice.

