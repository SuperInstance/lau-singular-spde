# lau-singular-spde

Renormalisation bookkeeping for singular stochastic PDEs: the Hölder exponents of
space-time white noise, the Wick algebra, the one-loop Phi4 counter-terms and the
renormalisation-group beta functions of agent learning dynamics, computed in closed
form in `f64` and checked against the code that ships them.

## Why it exists

**The question this crate asks.** When a learning rule is written as a continuum
equation for a belief field, is the equation well posed? If the field is a random
distribution rather than a function, the nonlinearity `u^2` or `u^3` is not a
number, and the answer is no unless something is subtracted first. This crate
computes the pieces of that subtraction story in closed form: how singular an SPDE
is, what its solution's Hölder exponent is, what the Wick-ordered product of its
field is, which counter-term the ultraviolet divergence produces, and where the
renormalisation-group flow puts its fixed points.

The question is stated as a question because the answer is a table, not a verdict:
`classify_singularity` returns `Regular`, `Critical` or `Singular` for a given
nonlinearity and dimension, and `holder_exponent` returns the exponent of the
corresponding solution.

**What it deliberately is not.**

- It is not a PDE solver. The only spatial operator is the periodic centred
  difference Laplacian, the only time integrator is explicit Euler-Maruyama with a
  fixed step, and there is no adaptivity, no error control and no boundary
  condition other than periodic.
- It is not an implementation of Hairer's regularity structures. There is no space
  of modelled distributions, no reconstruction theorem, no abstract noise
  polynomial algebra and no BPHZ subtraction of a modelled distribution. The
  `regularity` module is a vocabulary: symbols with exponents, a toy model with
  grid values, and a reconstruction that is a finite weighted sum.
- It is not a renormalisation-group calculator. The beta functions are truncated
  polynomials, the flow is an explicit Euler integration of them, and the
  counter-terms are one-loop closed forms.
- It does not simulate a learning rule. It classifies and prices one.

**Neighbouring tools that win when you need something else.**

- If you want a general SPDE or SDE solver rather than this specific
  Euler-Maruyama-on-a-uniform-grid scheme, use `numra-spde` (0.1.5) or
  `numra-sde` (0.1.5) from the `numra` workspace; they integrate method-of-lines
  models with more integrators. This crate adds no solver capability beyond them.
- If you want renormalisation-group machinery applied to fleet-scale systems
  rather than to SPDEs, use `renormalization-group` (0.1.0, SuperInstance); it is
  the multi-scale analysis of coupled fleets, not a singular PDE package.

**Prior art.** On 2026-12-27 I queried crates.io by name for `regularity-structures`,
`regularity-structure`, `hairer-regularity-structures`, `spde`, `stochastic-pde`,
`singular-spde`, `stochastic-heat-equation`, `renormalization`, `hairer`, `phi4`,
`gibbs-measure`, `wiener-process`, `rough-paths`, `pde-solver`, `sde-solver` and
`stochastic-process`: every one of those names returned "crate does not exist".
Two further names exist but are unrelated: `wick` (0.4.0) is an unconfigurable
Laravel-Pint-style PHP formatter powered by Mago, and `free-probability` (0.1.0)
computes free probability with random matrices. A crates.io search for `spde`
(`per_page = 20`) on the same date returned `numra-spde` 0.1.5, `numra` 0.1.5,
`numra-pde` 0.1.5, `numra-sde` 0.1.5, `scirs2-integrate` 0.6.7, `pspdec` 0.2.0 and
this crate. So the prior art for this subject matter is the literature cited under
References, not another Rust crate; the Rust prior art is the general-purpose
solver crates named above.

## Notation and conventions

Fix the following notation for the whole chapter. It is introduced here and used
without redefinition below.

| Symbol | Meaning | Where it comes from |
|---|---|---|
| `D` | number of spatial dimensions, a `usize` | argument of `classify_singularity`, `holder_exponent`, `Symbol::xi` |
| `xi` | space-time white noise | the forcing of every SPDE here |
| `alpha` | Hölder (regularity) exponent of a distribution | `Symbol::regularity`, `HolderRegularity::exponent` |
| `sigma^2` | variance of the centred Gaussian being Wick-ordered | argument `variance` of `WickProduct::evaluate` |
| `C` | the Wick constant, the divergent second moment | `RenormalizedSPDE::wick_constant`, `wick_constant_mollified` |
| `Lambda` | ultraviolet cutoff | `Phi4Renormalization::cutoff` |
| `lambda` | coupling constant of the nonlinearity | `AgentSPDE::coupling`, `CouplingSpace::coupling` |
| `m^2` | mass term | `AgentSPDE::mass`, `CouplingSpace::mass` |
| `t = ln(scale)` | RG time | the `scales` field of `RGFlow` |
| `H_n` | the n-th probabilists' Hermite polynomial | `H_0 = 1`, `H_1 = x`, `H_n = x H_{n-1} - (n-1) H_{n-2}` |
| `u` | a sample of the field | the argument of `WickProduct::evaluate` |

Edge cases, fixed once and for all:

- **Empty input.** `WickProduct::new(0)` is the constant `1`. `rescale` on an empty
  vector returns a zero vector of the requested length. `discrete_laplacian(0, dx)`
  returns the `0 x 0` matrix. `energy_functional` on an empty vector returns `0.0`.
  `empirical_holder_exponent` returns `0.0` for fewer than three frames.
- **Zero.** A zero variance means `sigma = 0`, and the Wick product degenerates to
  `u^n` with no subtraction. A zero noise intensity is legal and produces a noise
  realization of zeros. A zero step size produces a step that leaves the state
  unchanged apart from the `sqrt(dt)`-scaled noise.
- **Overflow.** Every quantity is `f64`. The ultraviolet power `Lambda^(D-2)` and
  the power-law divergence `epsilon^-(D-2)` overflow to infinity for large
  arguments; nothing saturates, nothing panics on overflow, and no operation
  returns `Result` for a numeric range problem. The only integer arithmetic that
  can overflow is documented where it occurs; the two former sites (the fixed
  points of the Gaussian and KPZ theories in dimension above four and above two)
  were repaired in 0.1.2 and now compute in `f64`.
- **Negative inputs.** A negative noise intensity has no realisation and is
  refused by `WhiteNoise::try_new` with `NoiseError::NegativeIntensity`. A negative
  variance has no square root: `WickProduct::evaluate` returns `NaN` for orders
  five and above and stays finite for the closed forms of orders two to four.

**How to read the verification tags.** Every theorem below carries one:

- **E** *proved exhaustively*: a test enumerates a finite domain and checks every
  element of it. The number of cases is given.
- **S** *tested on a sweep*: a test checks a stated finite range of inputs.
- **M** *measured*: a single seeded run with a stated sample size and device.
- **H** *heuristic or unverified*: the claim is a modelling choice, a hard-coded
  constant, or an approximation. It is labelled as such and is not a theorem.
## Definitions

**Definition 1 (regularity exponent).** A distribution `u` has Hölder exponent
`alpha` if it is in `C^alpha` locally. The crate never estimates `alpha` from a
sample; it computes it from closed forms.

**Definition 2 (white noise).** Space-time white noise `xi` in `D` spatial
dimensions has exponent

```text
alpha_xi(D) = -(D/2 + 1).
```

This is the exponent of the noise as a space-time object. It is the value
`Symbol::xi(D).regularity` returns, for `D` from `0` to `8` and beyond.

**Definition 3 (heat-kernel integration).** Writing `I(tau)` for the solution
operator of the heat equation applied to a symbol `tau`, the crate models the
gain as exactly two:

```text
alpha(I(tau)) = alpha(tau) + 2.
```

`Symbol::integrate` and `Symbol::i_xi` implement exactly this, and nothing else.

**Definition 4 (product).** The product of two symbols adds exponents and
polynomial degrees:

```text
alpha(tau * sigma) = alpha(tau) + alpha(sigma)
poly_degree(tau * sigma) = poly_degree(tau) + poly_degree(sigma).
```

**Definition 5 (Wick product).** For a centred Gaussian `u` with variance
`sigma^2 > 0` and the probabilists' Hermite polynomial `H_n`,

```text
:u^n: = H_n(u/sigma) sigma^n,
```

which for the first orders is

```text
:u^0: = 1
:u^1: = u
:u^2: = u^2 - sigma^2
:u^3: = u^3 - 3 sigma^2 u
:u^4: = u^4 - 6 sigma^2 u^2 + 3 sigma^4
```

The crate evaluates orders two to four with the closed forms above and every
order `n >= 5` with the Hermite recursion. At `sigma = 0` the definition
degenerates to `:u^n: = u^n`, because every subtraction term carries a factor of
`sigma^2`.

**Definition 6 (Wick constant).** `C_epsilon` is the second moment of the noise
mollified at scale `epsilon`, regularised at the ultraviolet cutoff. It diverges
as `epsilon` goes to zero, with a power in `D > 2` and a logarithm in `D = 2`.

**Definition 7 (singularity class).** `Regular` means the nonlinearity is
multiplicable and the solution is a function; `Critical` means the exponents
balance to within a tolerance of `0.01`; `Singular` means the product is
ill-defined and something must be subtracted.

## Theorems and invariants

**Theorem 1 (the Wick product is the Hermite polynomial).** For every order
`n >= 0`, every real `u` and every variance `sigma^2 > 0`,

```text
WickProduct::new(n).evaluate(u, sigma^2) = H_n(u/sigma) sigma^n.
```

For `sigma^2 = 0` the same call returns `u^n` (with `:u^0: = 1`).

*Proof sketch.* For `n <= 4` the crate uses the closed forms above, which are
`H_n(u/sigma) sigma^n` expanded. For `n >= 5` it evaluates `H_n` with the
recursion `H_n = x H_{n-1} - (n-1) H_{n-2}` at `x = u/sigma` and multiplies by
`sigma^n`. The two paths are independent implementations of the same function,
and the test compares them against a third implementation written in the test
file itself.

**E** Exhaustive: orders `0..=8`, `u` in {-2, -1, -0.5, 0, 0.5, 1, 2, 3},
variances {0, 0.25, 1, 4}. 288 cases, all checked.

**Theorem 2 (the Wick product is centred).** For a centred Gaussian `u` and
every order `n >= 1`, `E[:u^n:] = 0`.

*Proof sketch.* `E[H_n(X)] = 0` for a standard normal `X` for every `n >= 1`,
because `H_n` is orthogonal to the constant function under the Gaussian weight;
scaling by `sigma^n` does not change that.

**M** Measured: seed `20261227`, one million samples, `x86_64-linux`,
`rustc 1.93.1`. Means: `:u^2:` = `1.895024e-3`, `:u^3:` = `-6.068082e-3`,
`:u^4:` = `-5.148e-3`. The standard error of the mean of each of these is
`sqrt(2)/sqrt(n) = 1.4e-3` (order two), `sqrt(6)/sqrt(n) = 2.5e-3` (orders
three and four), so all three are consistent with zero at two to three standard
errors.

**Theorem 3 (singularity classification).** The class of an SPDE with
nonlinearity `nl` in `D` dimensions is a closed-form function of the pair
`(nl, D)`:

| nonlinearity | product exponent | Singular | Critical | Regular |
|---|---|---|---|---|
| `Linear` | none | never | never | every `D` |
| `Quadratic`, `GradientSquared` | `-D` | `D >= 1` | `D = 0` | never |
| `Cubic` | `2 - 2D` | `D >= 1` | never | `D = 0` |
| `Polynomial(0)` | `-D/2 - 1` | every `D` | never | never |
| `Polynomial(1)` | `-D` | `D >= 1` | `D = 0` | never |
| `Polynomial(2)` | `1 - 3D/2` | `D >= 2` | never | `D <= 1` |
| `Polynomial(k)`, `k >= 3` | — | every `D` | never | never |

*Proof sketch.* By Definitions 2 and 4 the linear solution has exponent
`alpha_u = 1 - D/2`. A quadratic nonlinearity forms the product `u * u`, whose
exponent is `2 alpha_u = 2 - D`; the crate adds the noise exponent to get
`-D` and compares it with the threshold `-D/2`, which fails exactly when
`D > 0`. The cubic branch forms `u^3 * xi`, exponent `3 alpha_u + alpha_xi =
2 - 2D`, which is non-positive exactly when `D >= 1`. The polynomial branch
substitutes the degree for the number of factors.

**E** Exhaustive: `D` in `0..=8` and thirteen nonlinearity kinds (the five
named kinds plus `Polynomial(k)` for `k` in `0..=8`). 117 cases, all checked.
A companion test checks that the `Critical` class is reachable only at `D = 0`.

**Theorem 4 (Holder exponents).** The theoretical exponent of the solution is

| nonlinearity | exponent |
|---|---|
| `Linear` | `1 - D/2` |
| `Quadratic`, `GradientSquared` | `1/2 - D/2` |
| `Cubic` | `-D/2` |
| `Polynomial(k)` | `1 - D/2 - (k-1)/2` |

and the solution is a function exactly when the exponent is strictly positive.

**E** Exhaustive: `D` in `0..=8` and the same thirteen nonlinearity kinds.
117 cases.

**H The losses are hard-coded.** The `1/2` and `1` subtracted for the
quadratic and cubic cases are constants chosen in the implementation. They are
not derived from a subcriticality analysis of the modelled distribution, and they
are not the exponents of the corresponding universality classes. The rigorous
statement carries an `epsilon` loss that is dropped here: the returned value is
the leading-order limit, not the exact Hölder exponent of a random field.

**Theorem 5 (when renormalisation is needed).** `needs_renormalization` is true
exactly when the exponent of Theorem 4 is not strictly positive **or** the class
of Theorem 3 is `Singular`.

**E** Exhaustive: `D` in `0..=8` and thirteen nonlinearity kinds. 117 cases.

**Theorem 6 (the discrete Laplacian).** `discrete_laplacian(n, dx)` is the
periodic centred-difference operator `(1/dx^2)(S + S^T - 2I)` with `S` the
cyclic shift: the diagonal entry is `-2/dx^2`, each cyclic neighbour carries
`1/dx^2`, every row and column sums to zero, and the operator annihilates
constant vectors. The degenerate grids behave as the operator dictates:
`n = 1` gives the zero matrix, `n = 2` gives `2/dx^2` on the off-diagonal
because the two neighbours coincide.

**E** Exhaustive: `n` in `1..=64` and `dx` in {0.05, 0.1, 1.0}. 192 grids,
every entry checked, plus a symmetry check on seven further grids.

**Theorem 7 (the energy functional).** For a state `u` on a periodic grid of
`n` points with spacing `dx`,

```text
E[u] = 1/2 dx sum_i ((u_{i+1} - u_i)/dx)^2 + dx sum_i (1/2 m^2 u_i^2 + 1/4 lambda u_i^4),
```

with `u_n = u_0`. The gradient uses the **forward** difference, which is not the
adjoint of the centred-difference Laplacian of Theorem 6, so `E[u]` is not
exactly the discrete Allen-Cahn energy of that operator.

**S** Hand value: the state `[0, 1, 2]` with `dx = 1`, `m^2 = 0`,
`lambda = 1` has energy exactly `7.25` (gradient part `3`, potential part
`4.25`). A sweep of 64 random states (seed `20261227`, one to nine points,
`dx` in `[0.1, 2.0]`) is compared against an independent implementation of the
formula above.

**Theorem 8 (the Euler-Maruyama step).** One step of

```text
u_{k+1} = u_k + dt (L u_k - m^2 u_k + F(u_k)) + sigma sqrt(dt) xi_k
```

is computed exactly, with `L` the matrix handed in, `F` the nonlinearity of the
SPDE applied pointwise and `xi_k` the stored noise vector. The random increment
is `sigma sqrt(dt)` times the stored noise and must not be scaled again.

**S** The linear case is compared against the exact Euler step for `n` in
{1, 2, 3, 8} and `dt` in {1e-4, 1e-2, 0.5} (12 cases); the scaling of the
random increment is checked for `n` in {1, 4, 7}, `dt` in {1e-3, 0.1, 1.0} and
`sigma` in {0.5, 2.0} (18 cases).

**Theorem 9 (the ultraviolet divergence).** The mollified Wick constant is

```text
C_epsilon(D, m) = epsilon^{-(D-2)} / (4 pi)     for D > 2   (power law)
                = ln(1/epsilon) / (2 pi)         for D = 2   (logarithm)
                = 1 / (epsilon (1 + m epsilon))   for D < 2
```

and is strictly decreasing as a function of `epsilon` on `(0, 1]` for
`m >= 0`, so it diverges as `epsilon` goes to zero. The logarithmic branch
takes the value exactly `0` at `epsilon = 1`, because `ln(1) = 0`.

**E** The three formulas are checked for `D` in `0..=6`, `epsilon` in
{0.5, 0.1, 0.01, 0.001} and `m` in {0.5, 1.0, 2.0}: 84 cases. **S** The
monotonicity is checked for `D` in {1, 2, 3, 4}, `m` in {0.0, 1.0} and
`epsilon` over the 99 values `0.99, 0.98, ..., 0.01`: 792 comparisons.

**Theorem 10 (one-loop Phi4 counter-terms).** For `D > 2` the mass counter-term
is

```text
delta m^2 = lambda Lambda^{D-2} / ((D - 2) (2 pi)^{D/2}),
```

so it carries the ultraviolet power `Lambda^{D-2}` of the one-loop tadpole; the
coupling counter-term is `3 lambda^2 Lambda^{D-4} / (2 pi)^{D/2}` and is non-zero
only for `D = 3`; the field-strength renormalisation is identically `1` at one
loop. The renormalised mass and coupling are the bare ones plus the
counter-terms.

**E** Exhaustive: `D` in `0..=8` and `Lambda` in {1, 10, 100}. 27 cases,
including the check that the mass counter-term scales as `Lambda^{D-2}` exactly
(ratio `10^{D-2}` between the cutoffs `10 Lambda` and `Lambda`).

**H What this is not.** This is a one-loop closed-form rule, not the BPHZ
renormalisation of Hairer's framework. There is no diagram expansion, no
subtraction scheme and no modelled distribution anywhere in the computation. The
prefactor `1/(2 pi)^{D/2}` is a normalisation convention of this crate, not the
`MS-bar` scheme, and the ultraviolet power is the only part of the formula with
physical meaning. In 0.1.0 the mass counter-term carried the ultraviolet power
`Lambda^{2(D-2)}`, twice the tadpole power, because the factor was counted
twice; 0.1.2 corrects it and the test above pins the corrected power.

**Theorem 11 (renormalisation-group fixed points).** For the super-renormalisable
Phi4 beta function `beta(lambda) = (4-D) lambda - a lambda^2` the fixed points
are `0` and `(4-D)/a` (the second only when it is positive); for the KPZ beta
function `beta(lambda) = ((2-D)/2) lambda` the only fixed point is `0`; for the
Wilson-Fisher beta function `beta(lambda) = epsilon lambda - b lambda^2 + c lambda^3`
the crate returns the *factorised* roots `epsilon/b` and `b/c`.

**E** The Phi4 fixed points are checked for `D` in `1..=4` and `a` in
{1.0, 3.0, 6.0} (12 cases): every returned value satisfies `beta(lambda*) = 0`
to `1e-12`. The Wilson-Fisher list is checked for `c = 0`, where every returned
value is a genuine fixed point.

**H The Wilson-Fisher list is a candidate list.** When `c != 0` the returned
`epsilon/b` is *not* a fixed point of the cubic beta function; the exact
non-trivial root is `(epsilon - sqrt(epsilon^2 - 4bc)) / (2c)` when the
discriminant is positive. The crate does not compute it. A test pins this
discrepancy rather than hiding it.

**Theorem 12 (the flow is explicit Euler).** `RGFlow::compute` integrates the
beta function with the step size `dt = t_max / n_steps` and the update

```text
lambda_{k+1} = lambda_k + beta(lambda_k) dt
m^2_{k+1} = m^2_k (1 + 2 dt)
sigma^2_{k+1} = sigma^2_k.
```

The mass update is a modelling choice of this crate, not a derived flow.

**E** All 100 steps of a flow with `t_max = 1` and `n_steps = 100` are checked
against the formula. A second test checks that a flow started at a fixed point
of its own beta function stays there.

**Theorem 13 (the symbol algebra).** The noise symbol has exponent
`-(D/2 + 1)`, integration adds exactly `2`, products add exponents and
polynomial degrees, and the canonical symbol list of a linear SPDE in `D`
dimensions is `1`, `X0`, ..., `X{D-1}`, `Ξ`, `I(Ξ)`.

**E** The algebra is checked for `D` in `0..=8`; the canonical list is checked
for `D` in `1..=4`.

**Theorem 14 (reconstruction).** The reconstruction of a modelled distribution
is the weighted sum of the model values, `R(md)(x) = sum_tau coeff_tau Pi(tau)(x)`,
and an unknown symbol or an out-of-range point contributes `0`.

**S** Checked on a seeded model of eight points with one symbol.

**H The model is not a model.** The value stored for `I(Ξ)` is the noise vector
smoothed by two passes of the binomial filter `[1/4, 1/2, 1/4]`, not a
heat-kernel convolution, and it does not add exactly two to the regularity. The
mean is preserved exactly. The reconstruction is a finite sum; it is not the
reconstruction operator of Hairer's theory, which is defined only up to a
suitable notion of convergence.

**Theorem 15 (universality classes).** The universal class is a lookup on the
nonlinearity: `Linear` gives `Diffusive`, `GradientSquared` and `Quadratic` give
`KPZ`, `Polynomial(k)` gives `KPZ` for `k <= 2` and `Phi4` otherwise, and
`Cubic` gives `AllenCahn` for a negative mass and `Phi4` otherwise.

**E** Exhaustive over the thirteen nonlinearity kinds and the masses
{-1, 0, 1}. 39 cases.

**Theorem 16 (critical exponents).** The crate returns the exponents

| class | dynamic `z` | roughness `alpha` | correlation `nu` |
|---|---|---|---|
| `KPZ` | `3/2` | `1/2` | `1` |
| `AllenCahn` | `2` | `0` | `1 / max(4-D, 0.01)` |
| `Phi4` | `2 - 0.026 epsilon` | `(2 - epsilon)/2` | `1 / max(epsilon, 0.01)` |
| `Diffusive`, `MeanField` | `2` | `1` | `1/2` |

with `epsilon = max(4-D, 0)`. The KPZ row does not depend on `D`: it is the
one-dimensional KPZ row.

**E** Exhaustive: five classes and `D` in `0..=6`. 35 cases.

**H These are the crate's formulas, not the epsilon-expansion.** The
correlation exponent of the `Phi4` and `AllenCahn` rows is `1/epsilon`, which is
not the epsilon-expansion value of the Ising exponent `nu = 1/2 + epsilon/12 +
O(epsilon^2)`, and the roughness row is not the Ising value `alpha = epsilon/6`.
The constant `0.026` in the dynamic exponent is hard-coded and is not derived
here. The `KPZ` row is the one-dimensional KPZ row: `z = 3/2` and `alpha = 1/2`
are the KPZ values of Kardar, Parisi and Zhang, and `nu = 1` is the KPZ
correlation-length exponent. The `KPZ` growth exponents reported by
`KPZDynamics::scaling_exponent` are literature constants: `1/3` in one
dimension, `0.24` in two (Takeuchi, Kimura and Sano 1999), `0` in three or more
where the roughening transition occurs.

**E** The KPZ growth exponents and the Tracy-Widom moments
`(-1.7711, 0.8132)` returned by `KPZDynamics::fluctuation_distribution` are
checked against the table above.

**Theorem 17 (the PLATO agent table).** The table `agent_to_spde` fixes the
spatial dimension at `1` and scales the state dimension with the number of
coupled fields of the agent type; the Wick order of an agent type is a fixed
table, not a computed quantity; and exactly eight of the ten agent types need
renormalization.

| agent type | nonlinearity | Wick order | needs renormalization |
|---|---|---|---|
| `GradientDescent` | `Linear` | 0 | no |
| `NaturalGradient` | `Quadratic` | 2 | yes |
| `MirrorDescent` | `Cubic` | 3 | yes |
| `PolicyGradient` | `GradientSquared` | 2 | yes |
| `ActorCritic` | `Cubic` | 3 | yes |
| `MetaLearner` | `Quadratic` | 2 | yes |
| `Ensemble` | `Cubic` | 3 | yes |
| `Attention` | `Polynomial(4)` | 4 | yes |
| `Bayesian` | `Linear` | 0 | no |
| `Evolutionary` | `GradientSquared` | 2 | yes |

**E** Exhaustive over the ten agent types: the Wick order, the state
dimension factor, and the count of eight singular agents.

**H The table is a modelling choice.** Which learning rule maps to which
nonlinearity is not derived here, and the Wick order can disagree with the
computed classification: `Attention` is assigned order 4, while its
`Polynomial(4)` nonlinearity is classified `Singular` in every dimension, which
is consistent, but `Bayesian` is linear in the table and in the classification
as well. The state dimension factor (1, 2, 5, 10) counts coupled fields and is
ignored by the solver, which works on one field.

**Theorem 18 (the Holder proxies).** The semi-norm is the supremum of
`|u[i+1] - u[i]| / dx^alpha` over adjacent pairs, and the empirical roughness
proxy is the mean of the logarithm of the ratio of successive increments. The
proxy is exactly `0` for a constant trajectory and for a linear ramp.

**E** Checked on the deterministic paths and on a four-point vector.

**H The proxy is not a Holder estimator.** The classical estimator is
`ln|u(x+h) - u(x)| / ln h`; this one divides by a ratio of increments rather
than by a ratio of scales, so its values are not on the Holder scale and a
zero value does not mean a zero exponent.
## Worked examples

Every block below is compiled and executed by `cargo test --doc`; the numbers in
the comments are the ones the code produces.

### 1. Classifying a Phi4 equation in one dimension

```rust
use lau_singular_spde::spde::{
    classify_singularity, AgentSPDE, NonlinearityType, SingularityClass,
};
use nalgebra::DMatrix;

let spde = AgentSPDE {
    dimension: 64,
    spatial_dim: 1,
    diffusion: DMatrix::identity(64, 64),
    nonlinearity: NonlinearityType::Cubic,
    noise_intensity: 0.5,
    mass: 1.0,
    coupling: 1.0,
};

// alpha_xi = -(1/2 + 1) = -1.5, alpha_u = -1.5 + 2 = 0.5,
// product = 3 * 0.5 + (-1.5) = 0, which is <= 0: the equation is singular.
assert_eq!(classify_singularity(&spde, 1), SingularityClass::Singular);

// The same nonlinearity in zero dimensions is regular.
assert_eq!(
    classify_singularity(&spde, 0),
    SingularityClass::Regular
);

// A quadratic nonlinearity is the critical case in zero dimensions.
let quad = AgentSPDE {
    nonlinearity: NonlinearityType::Quadratic,
    ..spde
};
assert_eq!(classify_singularity(&quad, 0), SingularityClass::Critical);
assert_eq!(classify_singularity(&quad, 1), SingularityClass::Singular);
```

### 2. Wick ordering, computed by hand

```rust
use lau_singular_spde::wick::WickProduct;

let w2 = WickProduct::new(2);
assert_eq!(w2.evaluate(0.0, 1.0), -1.0); // 0^2 - 1
assert_eq!(w2.evaluate(1.0, 1.0), 0.0); // 1^2 - 1
assert_eq!(w2.evaluate(2.0, 1.0), 3.0); // 2^2 - 1

let w3 = WickProduct::new(3);
assert_eq!(w3.evaluate(1.0, 1.0), -2.0); // 1^3 - 3 * 1 * 1
assert_eq!(w3.evaluate(2.0, 1.0), 2.0); // 8 - 6

let w4 = WickProduct::new(4);
assert_eq!(w4.evaluate(1.0, 1.0), -2.0); // 1 - 6 + 3

// Order five uses the Hermite recursion: H_5(x) = x^5 - 10 x^3 + 15 x,
// so :u^5: = u^5 - 10 sigma^2 u^3 + 15 sigma^4 u.
let w5 = WickProduct::new(5);
assert_eq!(w5.evaluate(1.0, 1.0), 6.0); // 1 - 10 + 15

// With a zero variance the subtractions vanish.
assert_eq!(w5.evaluate(2.0, 0.0), 32.0); // 2^5
```

### 3. The Laplacian on four points

```rust
use lau_singular_spde::spde::discrete_laplacian;

let lap = discrete_laplacian(4, 1.0);
assert_eq!(lap[(0, 0)], -2.0);
assert_eq!(lap[(0, 1)], 1.0);
assert_eq!(lap[(0, 2)], 0.0);
assert_eq!(lap[(0, 3)], 1.0);

// Row sums vanish, so a constant field is annihilated.
let row_sum: f64 = (0..4).map(|j| lap[(0, j)]).sum();
assert!(row_sum.abs() < 1e-12);
```

### 4. The energy of a three-point configuration

```rust
use lau_singular_spde::spde::energy_functional;
use nalgebra::DVector;

let state = DVector::from_vec(vec![0.0, 1.0, 2.0]);
// gradient part: 1/2 * (1^2 + 1^2 + 4^2) = 3
// potential part: 1/4 * 2^4 = 4
assert!((energy_functional(&state, 0.0, 1.0, 1.0) - 7.25).abs() < 1e-12);
```

### 5. The Phi4 beta function and its fixed points

```rust
use lau_singular_spde::rg::BetaFunction;

let beta = BetaFunction::Phi4SuperRenorm {
    dim: 3,
    coefficient: 3.0,
};
// beta(lambda) = (4 - 3) lambda - 3 lambda^2 = lambda - 3 lambda^2
assert_eq!(beta.evaluate(0.0), 0.0);
assert!((beta.evaluate(1.0) - (-2.0)).abs() < 1e-12);

let fps = beta.fixed_points();
assert_eq!(fps[0], 0.0); // the Gaussian fixed point
assert!((fps[1] - 1.0 / 3.0).abs() < 1e-12); // epsilon / coefficient
```

### 6. A reproducible trajectory

```rust
use lau_singular_spde::spde::{
    solve_spde_seeded, AgentSPDE, NonlinearityType,
};
use nalgebra::{DMatrix, DVector};

let spde = AgentSPDE {
    dimension: 4,
    spatial_dim: 1,
    diffusion: DMatrix::identity(4, 4),
    nonlinearity: NonlinearityType::Linear,
    noise_intensity: 0.5,
    mass: 1.0,
    coupling: 0.0,
};

// Same seed, same trajectory, every run and every platform.
let a = solve_spde_seeded(&spde, &DVector::zeros(4), 4, 1.0, 0.01, 1, 20_261_227);
let b = solve_spde_seeded(&spde, &DVector::zeros(4), 4, 1.0, 0.01, 1, 20_261_227);
assert_eq!(a, b);
assert_eq!(a.len(), 2);
```

### 7. Holder exponents of the linear equation

```rust
use lau_singular_spde::holders::holder_exponent;
use lau_singular_spde::spde::NonlinearityType;

assert_eq!(holder_exponent(1, NonlinearityType::Linear).exponent, 0.5);
assert_eq!(holder_exponent(2, NonlinearityType::Linear).exponent, 0.0);
assert_eq!(holder_exponent(3, NonlinearityType::Linear).exponent, -0.5);

// The solution is a function exactly when the exponent is strictly positive.
assert!(holder_exponent(1, NonlinearityType::Linear).is_function);
assert!(!holder_exponent(2, NonlinearityType::Linear).is_function);
```

### 8. Classifying a PLATO agent

```rust
use lau_singular_spde::plato::{classify_agent, PlatoAgentType};
use lau_singular_spde::universal::UniversalClass;

let c = classify_agent(PlatoAgentType::ActorCritic, 8);
assert!(c.needs_renormalization);
assert_eq!(c.universal_class, UniversalClass::Phi4);
assert_eq!(c.wick_order, 3);
assert_eq!(c.spde.dimension, 16); // two coupled fields of eight points
```

## Proving ground

Measured numbers, with the command that produces them. The full list lives in
`docs/PROVING-GROUND.md` and is regenerated by `cargo run --example proving_ground`.

**Deterministic checksum (bit-identical on any IEEE-754 double platform).**
The seeded trajectory of Theorem 12's scheme, with a grid of four points on the
unit interval, `dt = 0.01`, one step, `noise_intensity = 0.5`, `mass = 1.0` and
seed `20261227`:

```text
state after one step = [0.03459182336699337,
                        -0.09952646187116998,
                        -0.032333433148125756,
                        -0.0829921178082688]
sum                  = -1.80260189460571152e-1
FNV-1a of the four f64 bit patterns = 7e3585dfb6535c05
```

The computation is exact in the sense that the Laplacian applied to the zero
initial state is exactly zero and the remaining arithmetic is a single
multiplication per grid point, so the values do not depend on the linear-algebra
backend. The checksum was computed on `x86_64-linux` with `rustc 1.93.1`; it was
not recomputed on a second architecture in this release.

**Single-run measurements.** The Wick moments of Theorem 2 are Monte-Carlo
estimates from one run each, with the seed, the sample size and the device
stated in the theorem. The standard errors are given there; nothing in this
chapter is an average over runs or devices.
## Install

```toml
[dependencies]
lau-singular-spde = "0.1"
```

This tree is version **0.1.2**. The requirement `0.1` accepts it, and the
previous published release 0.1.0, under Cargo's caret rules. The crate needs
Rust 2021 and a Rust version of at least 1.70.

Dependencies: `nalgebra` (vectors and dense matrices), `serde` (derives on the
public data types), `rand` and `rand_distr` (noise). `serde_json` and
`thiserror` were dependencies of the 0.1.0 draft and were removed in 0.1.2
because nothing used them. `approx` is a dev-dependency only, used by the unit
tests; it is not a runtime dependency.

## API guide

The public surface is grouped by module. Signatures are copied verbatim from
`src/`; the cost and failure-mode columns say what the function does when the
input is not what it expects.

### `spde` - the equation and its discretisation

```text
pub enum SingularityClass { Regular, Critical, Singular }
pub enum NoiseError {
    NegativeIntensity { intensity: f64 },
    NonFiniteIntensity { intensity: f64 },
}
pub struct WhiteNoise {
    pub grid_size: usize,
    pub domain_length: f64,
    pub intensity: f64,
    pub values: DVector<f64>,
}
impl WhiteNoise {
    pub fn new(grid_size: usize, domain_length: f64, intensity: f64) -> Self;
    pub fn try_new(grid_size: usize, domain_length: f64, intensity: f64) -> Result<Self, NoiseError>;
    pub fn from_seeded(seed: u64, grid_size: usize, domain_length: f64, intensity: f64) -> Result<Self, NoiseError>;
    pub fn from_values(grid_size: usize, domain_length: f64, intensity: f64, values: Vec<f64>) -> Self;
    pub fn dx(&self) -> f64;
    pub fn covariance(&self) -> DMatrix<f64>;
}
pub struct AgentSPDE {
    pub dimension: usize,
    pub spatial_dim: usize,
    pub diffusion: DMatrix<f64>,
    pub nonlinearity: NonlinearityType,
    pub noise_intensity: f64,
    pub mass: f64,
    pub coupling: f64,
}
pub enum NonlinearityType { Linear, Quadratic, Cubic, GradientSquared, Polynomial(u32) }
pub fn classify_singularity(spde: &AgentSPDE, spatial_dim: usize) -> SingularityClass;
pub fn discrete_laplacian(n: usize, dx: f64) -> DMatrix<f64>;
pub fn euler_maruyama_step(state: &DVector<f64>, laplacian: &DMatrix<f64>, spde: &AgentSPDE, noise: &WhiteNoise, dt: f64) -> DVector<f64>;
pub fn apply_nonlinearity(state: &DVector<f64>, nl_type: NonlinearityType, coupling: f64) -> DVector<f64>;
pub fn solve_spde(spde: &AgentSPDE, initial: &DVector<f64>, grid_size: usize, domain_length: f64, dt: f64, steps: usize) -> Vec<DVector<f64>>;
pub fn solve_spde_seeded(spde: &AgentSPDE, initial: &DVector<f64>, grid_size: usize, domain_length: f64, dt: f64, steps: usize, seed: u64) -> Vec<DVector<f64>>;
pub fn energy_functional(state: &DVector<f64>, mass: f64, coupling: f64, dx: f64) -> f64;
```

| Operation | Cost | Failure mode |
|---|---|---|
| `classify_singularity` | `O(1)` | never fails; the `spatial_dim` argument overrides `spde.spatial_dim` |
| `discrete_laplacian` | `O(n^2)` time and memory | never fails; `n = 0` gives the empty matrix, `dx = 0` gives infinite entries |
| `euler_maruyama_step` | `O(n^2)` time, `O(n)` extra memory | **panics** if `state.len()`, `laplacian.nrows()` and `noise.values.len()` differ |
| `apply_nonlinearity` | `O(n)` time and memory | never fails; a polynomial degree above `i32::MAX` is truncated by the cast inside `powi` |
| `solve_spde` | `O(steps * n^2)` time, `O(steps * n)` memory | **panics** if `initial.len() != grid_size`; the noise is not reproducible |
| `solve_spde_seeded` | `O(steps * n^2)` time, `O(steps * n)` memory | **panics** if `initial.len() != grid_size`; the noise is reproducible |
| `energy_functional` | `O(n)` time | never fails; `dx = 0` gives an infinite or `NaN` energy |
| `WhiteNoise::new` | `O(n)` time and memory | **panics** if `intensity` is negative, `NaN` or infinite |
| `WhiteNoise::try_new` | `O(n)` time and memory | returns `Err(NoiseError::NegativeIntensity)` or `Err(NoiseError::NonFiniteIntensity)` |
| `WhiteNoise::from_seeded` | `O(n)` time and memory | returns `Err` with the same two variants |
| `WhiteNoise::from_values` | `O(n)` time and memory | never fails; `values.len()` may differ from `grid_size` |
| `WhiteNoise::dx` | `O(1)` | returns `INFINITY` for `grid_size = 0`, `NaN` if the domain is also zero |
| `WhiteNoise::covariance` | `O(n^2)` time and memory | never fails; returns the identity, the intensity is not folded in |

### `regularity` - symbols, models and the structure group

```text
pub struct Symbol { pub name: String, pub regularity: f64, pub poly_degree: usize }
impl Symbol {
    pub fn new(name: &str, regularity: f64, poly_degree: usize) -> Self;
    pub fn xi(spatial_dim: usize) -> Self;
    pub fn i_xi(xi: &Symbol) -> Self;
    pub fn product(a: &Symbol, b: &Symbol) -> Self;
    pub fn integrate(tau: &Symbol) -> Self;
}
pub struct ModelledDistribution { pub coefficients: BTreeMap<String, f64>, pub regularity: f64 }
impl ModelledDistribution {
    pub fn new(regularity: f64) -> Self;
    pub fn with(mut self, symbol: &Symbol, coeff: f64) -> Self;
    pub fn get(&self, symbol: &Symbol) -> f64;
    pub fn add(&self, other: &ModelledDistribution) -> ModelledDistribution;
    pub fn scale(&self, factor: f64) -> ModelledDistribution;
}
pub struct Model {
    pub spatial_dim: usize,
    pub symbols: Vec<Symbol>,
    pub pi_values: BTreeMap<String, DVector<f64>>,
    pub grid_size: usize,
}
impl Model {
    pub fn build(spde: &AgentSPDE, grid_size: usize, max_order: usize) -> Self;
    pub fn build_seeded(spde: &AgentSPDE, grid_size: usize, max_order: usize, seed: u64) -> Self;
    pub fn evaluate(&self, symbol_name: &str, point: usize) -> f64;
    pub fn reconstruct(&self, md: &ModelledDistribution, point: usize) -> f64;
}
pub struct StructureGroup { pub translations: BTreeMap<String, f64> }
impl StructureGroup {
    pub fn identity() -> Self;
    pub fn translation(h: f64) -> Self;
    pub fn compose(&self, other: &StructureGroup) -> StructureGroup;
    pub fn act(&self, md: &ModelledDistribution) -> ModelledDistribution;
}
pub fn reconstruction_regularity(md: &ModelledDistribution) -> f64;
pub fn build_structure(spde: &AgentSPDE) -> Vec<Symbol>;
```

| Operation | Cost | Failure mode |
|---|---|---|
| `Symbol::new`, `xi`, `i_xi`, `product`, `integrate` | `O(1)` | never fails |
| `ModelledDistribution::with` | `O(log n)` | replaces an existing coefficient instead of adding to it |
| `ModelledDistribution::add` | `O(n)` | never fails; the regularity of the right operand is ignored |
| `Model::build` | `O(grid_size * max_order)` | never fails; the noise is **not** reproducible |
| `Model::build_seeded` | `O(grid_size * max_order)` | never fails; reproducible |
| `Model::evaluate` | `O(log n)` | returns `0.0` for an unknown symbol or an out-of-range point |
| `Model::reconstruct` | `O(n)` | never fails; absent symbols contribute `0.0` |
| `StructureGroup::act` | `O(n)` | never fails; shifts only the symbol named exactly like the translation key |
| `build_structure` | `O(d)` | never fails |

### `wick` - the Wick algebra and the counter-terms

```text
pub struct WickProduct {
    pub order: usize,
    pub subtraction_coefficients: Vec<f64>,
    pub expectation_values: BTreeMap<usize, f64>,
}
impl WickProduct {
    pub fn new(order: usize) -> Self;
    pub fn evaluate(&self, u: f64, variance: f64) -> f64;
    pub fn evaluate_vector(&self, values: &DVector<f64>, variance: f64) -> DVector<f64>;
}
pub struct Phi4Renormalization {
    pub mass_counterterm: f64,
    pub field_strength: f64,
    pub coupling_counterterm: f64,
    pub cutoff: f64,
    pub spatial_dim: usize,
}
impl Phi4Renormalization {
    pub fn compute(spatial_dim: usize, mass: f64, coupling: f64, cutoff: f64) -> Self;
    pub fn renormalized_mass(&self, bare_mass: f64) -> f64;
    pub fn renormalized_coupling(&self, bare_coupling: f64) -> f64;
}
pub struct RenormalizedSPDE {
    pub bare_mass: f64,
    pub bare_coupling: f64,
    pub wick_constant: f64,
    pub noise_intensity: f64,
    pub renormalization: Phi4Renormalization,
}
impl RenormalizedSPDE {
    pub fn new(mass: f64, coupling: f64, noise: f64, spatial_dim: usize, cutoff: f64) -> Self;
    pub fn wick_nonlinearity(&self, phi: &DVector<f64>) -> DVector<f64>;
    pub fn step(&self, state: &DVector<f64>, laplacian: &DMatrix<f64>, noise: &DVector<f64>, dt: f64) -> DVector<f64>;
}
pub fn wick_constant_mollified(epsilon: f64, mass: f64, spatial_dim: usize) -> f64;
```

| Operation | Cost | Failure mode |
|---|---|---|
| `WickProduct::new` | `O(n)` | never fails; `subtraction_coefficients` is empty for order 1 and `[1.0]` for order 0 |
| `WickProduct::evaluate` | `O(1)` for orders up to 4, `O(n)` above | never fails; a **negative** variance gives `NaN` for orders five and above |
| `WickProduct::evaluate_vector` | `O(n)` | never fails; the input length is preserved |
| `Phi4Renormalization::compute` | `O(1)` | never fails; `mass = 0` with `0 < D <= 2` gives an infinite counter-term |
| `RenormalizedSPDE::new` | `O(1)` | never fails; the Wick constant is `delta m^2 / lambda` only for `lambda >= 1e-10` |
| `RenormalizedSPDE::step` | `O(n^2)` time | **panics** if the three vector or matrix dimensions differ |
| `wick_constant_mollified` | `O(1)` | never fails; `epsilon = 0` gives `INFINITY`, `epsilon < 0` gives `NaN` in the power-law branch |

### `rg` - the renormalisation group

```text
pub struct CouplingSpace {
    pub mass: f64,
    pub coupling: f64,
    pub noise: f64,
    pub higher_couplings: Vec<f64>,
}
impl CouplingSpace {
    pub fn new(mass: f64, coupling: f64, noise: f64) -> Self;
    pub fn distance(&self, other: &CouplingSpace) -> f64;
    pub fn add(&self, other: &CouplingSpace) -> CouplingSpace;
    pub fn scale(&self, factor: f64) -> CouplingSpace;
}
pub enum BetaFunction {
    Phi4SuperRenorm { dim: usize, coefficient: f64 },
    WilsonFisher { epsilon: f64, b: f64, c: f64 },
    KPZ { dim: usize },
    Custom { coefficients: Vec<f64> },
}
impl BetaFunction {
    pub fn evaluate(&self, lambda: f64) -> f64;
    pub fn fixed_points(&self) -> Vec<f64>;
}
pub enum FixedPointStability { Stable, Unstable, Marginal }
pub struct FixedPoint {
    pub couplings: CouplingSpace,
    pub stability: FixedPointStability,
    pub critical_exponents: Vec<f64>,
    pub name: String,
}
impl FixedPoint {
    pub fn gaussian(spatial_dim: usize) -> Self;
    pub fn wilson_fisher(epsilon: f64) -> Self;
    pub fn kpz(spatial_dim: usize) -> Self;
    pub fn classify_perturbation(&self, exponent: f64) -> &'static str;
}
pub struct RGFlow {
    pub initial: CouplingSpace,
    pub trajectory: Vec<CouplingSpace>,
    pub scales: Vec<f64>,
    pub beta: BetaFunction,
}
impl RGFlow {
    pub fn compute(initial: &CouplingSpace, beta: &BetaFunction, t_max: f64, n_steps: usize) -> Self;
    pub fn approaches_fixed_point(&self, fp: &FixedPoint, tolerance: f64) -> bool;
    pub fn correlation_length_exponent(&self) -> f64;
}
pub fn coarse_grain(state: &DVector<f64>, grid_size: usize, factor: usize) -> DVector<f64>;
pub fn rescale(state: &DVector<f64>, target_size: usize) -> DVector<f64>;
```

| Operation | Cost | Failure mode |
|---|---|---|
| `CouplingSpace::distance` | `O(1)` | never fails; the higher-order couplings are not part of the distance |
| `BetaFunction::evaluate` | `O(1)`, `O(k)` for `Custom` | never fails |
| `BetaFunction::fixed_points` | `O(1)` | never fails; for `Custom` it returns only `0.0`, and for `WilsonFisher` with `c != 0` the non-trivial entry is not a fixed point |
| `FixedPoint::gaussian`, `kpz` | `O(1)` | never fails |
| `RGFlow::compute` | `O(n_steps)` | never fails; `n_steps = 0` returns the initial point only |
| `RGFlow::correlation_length_exponent` | `O(1)` | returns `INFINITY` for a zero exponent or an empty trajectory |
| `coarse_grain` | `O(grid_size)` | never fails; `factor <= 1` returns the state unchanged |
| `rescale` | `O(target_size)` | never fails; an empty input gives a zero vector of the target length |

### `universal` - the learning classes

```text
pub enum UniversalClass { KPZ, AllenCahn, Phi4, Diffusive, MeanField }
pub struct KPZDynamics { pub viscosity: f64, pub coupling: f64, pub noise: f64, pub spatial_dim: usize }
impl KPZDynamics {
    pub fn new(viscosity: f64, coupling: f64, noise: f64, spatial_dim: usize) -> Self;
    pub fn singularity(&self) -> SingularityClass;
    pub fn to_spde(&self, grid_size: usize) -> AgentSPDE;
    pub fn scaling_exponent(&self) -> f64;
    pub fn fluctuation_distribution(&self) -> (f64, f64);
    pub fn simulate(&self, grid_size: usize, domain_length: f64, dt: f64, steps: usize) -> Vec<DVector<f64>>;
    pub fn simulate_seeded(&self, grid_size: usize, domain_length: f64, dt: f64, steps: usize, seed: u64) -> Vec<DVector<f64>>;
    pub fn fixed_point(&self) -> FixedPoint;
}
pub struct AllenCahnDynamics { pub diffusion: f64, pub coupling: f64, pub noise: f64, pub spatial_dim: usize }
impl AllenCahnDynamics {
    pub fn new(diffusion: f64, coupling: f64, noise: f64, spatial_dim: usize) -> Self;
    pub fn singularity(&self) -> SingularityClass;
    pub fn potential(&self, phi: f64) -> f64;
    pub fn potential_gradient(&self, phi: f64) -> f64;
    pub fn minima(&self) -> (f64, f64);
    pub fn interface_energy(&self, state: &DVector<f64>, dx: f64) -> f64;
    pub fn simulate(&self, grid_size: usize, domain_length: f64, dt: f64, steps: usize) -> Vec<DVector<f64>>;
    pub fn simulate_seeded(&self, grid_size: usize, domain_length: f64, dt: f64, steps: usize, seed: u64) -> Vec<DVector<f64>>;
}
pub struct Phi4Dynamics {
    pub mass: f64,
    pub coupling: f64,
    pub noise: f64,
    pub spatial_dim: usize,
    pub cutoff: f64,
}
impl Phi4Dynamics {
    pub fn new(mass: f64, coupling: f64, noise: f64, spatial_dim: usize) -> Self;
    pub fn is_critical(&self) -> bool;
    pub fn wick_ordered_nonlinearity(&self, phi: &DVector<f64>, variance: f64) -> DVector<f64>;
    pub fn correlation_length(&self) -> f64;
    pub fn fixed_point(&self) -> FixedPoint;
    pub fn beta_function(&self) -> BetaFunction;
    pub fn simulate(&self, grid_size: usize, domain_length: f64, dt: f64, steps: usize) -> Vec<DVector<f64>>;
    pub fn simulate_seeded(&self, grid_size: usize, domain_length: f64, dt: f64, steps: usize, seed: u64) -> Vec<DVector<f64>>;
}
pub fn classify_universal(spde: &AgentSPDE) -> UniversalClass;
pub fn critical_exponents(class: UniversalClass, spatial_dim: usize) -> CriticalExponents;
pub struct CriticalExponents {
    pub dynamic: f64,
    pub roughness: f64,
    pub correlation: f64,
    pub class_name: UniversalClass,
    pub spatial_dim: usize,
}
```

| Operation | Cost | Failure mode |
|---|---|---|
| `KPZDynamics::scaling_exponent` | `O(1)` | never fails; returns the literature constants `1/3`, `0.24`, `0` |
| `KPZDynamics::fluctuation_distribution` | `O(1)` | never fails; returns the tabulated Tracy-Widom moments |
| `AllenCahnDynamics::potential` | `O(1)` | never fails; the coupling and the noise do not enter the potential |
| `AllenCahnDynamics::interface_energy` | `O(n)` | never fails; the potential term uses `m^2 = -1` |
| `Phi4Dynamics::is_critical` | `O(1)` | never fails; the critical mass is the placeholder `-coupling / 2` |
| `Phi4Dynamics::correlation_length` | `O(1)` | never fails; returns `INFINITY` within `1e-10` of the critical mass |
| `critical_exponents` | `O(1)` | never fails; the values are the crate's formulas, see Theorem 16 |
| `simulate`, `simulate_seeded` | `O(steps * n^2)` | never fail; the noise is reproducible only in the seeded variants |

### `holders` - regularity estimates

```text
pub struct HolderRegularity {
    pub exponent: f64,
    pub is_function: bool,
    pub spatial_dim: usize,
    pub description: String,
}
pub fn holder_exponent(spatial_dim: usize, nonlinearity: NonlinearityType) -> HolderRegularity;
pub fn empirical_holder_exponent(trajectory: &[DVector<f64>]) -> f64;
pub fn holder_seminorm(values: &DVector<f64>, alpha: f64, dx: f64) -> f64;
pub fn regularity_table() -> Vec<HolderRegularity>;
pub fn needs_renormalization(spde: &AgentSPDE) -> bool;
```

| Operation | Cost | Failure mode |
|---|---|---|
| `holder_exponent` | `O(1)` | never fails; the losses are hard-coded, see Theorem 4 |
| `empirical_holder_exponent` | `O(frames * n)` | never fails; returns `0.0` for fewer than three frames or when every increment is below `1e-10` |
| `holder_seminorm` | `O(n)` | never fails; returns `0.0` for fewer than two values |
| `regularity_table` | `O(1)` | never fails; always 12 entries |
| `needs_renormalization` | `O(1)` | never fails |

### `plato` - the agent table

```text
pub enum PlatoAgentType {
    GradientDescent, NaturalGradient, MirrorDescent, PolicyGradient, ActorCritic,
    MetaLearner, Ensemble, Attention, Bayesian, Evolutionary,
}
pub struct PlatoClassification {
    pub agent_type: PlatoAgentType,
    pub needs_renormalization: bool,
    pub singularity: SingularityClass,
    pub universal_class: UniversalClass,
    pub regularity: HolderRegularity,
    pub spde: AgentSPDE,
    pub wick_order: usize,
    pub description: String,
}
pub fn agent_to_spde(agent_type: PlatoAgentType, grid_size: usize) -> AgentSPDE;
pub fn classify_agent(agent_type: PlatoAgentType, grid_size: usize) -> PlatoClassification;
pub fn classify_all_agents(grid_size: usize) -> Vec<PlatoClassification>;
pub fn singular_agents(grid_size: usize) -> Vec<PlatoClassification>;
pub struct PlatoSummary {
    pub total: usize,
    pub singular_count: usize,
    pub regular_count: usize,
    pub class_distribution: std::collections::HashMap<String, usize>,
    pub max_wick_order: usize,
}
impl PlatoSummary {
    pub fn from_classifications(classifications: &[PlatoClassification]) -> Self;
}
```

| Operation | Cost | Failure mode |
|---|---|---|
| `agent_to_spde` | `O(grid_size^2)` | never fails; the diffusion matrix is the identity |
| `classify_agent` | `O(grid_size^2)` | never fails; the Wick order is a table, not a computed value |
| `classify_all_agents` | `O(10 * grid_size^2)` | never fails |
| `singular_agents` | `O(10 * grid_size^2)` | never fails; returns eight of the ten types |
| `PlatoSummary::from_classifications` | `O(n)` | never fails |

### Composition

The pieces compose in one direction only: an `AgentSPDE` is classified
(`classify_singularity`, `classify_universal`, `holder_exponent`), the
classification selects a renormalisation (`RenormalizedSPDE::new`,
`Phi4Renormalization::compute`) and the renormalised equation is stepped
(`RenormalizedSPDE::step`) or sampled (`solve_spde_seeded`). The regularity
structure (`Model::build_seeded`, `build_structure`, `Symbol`) is a parallel
description of the same equation and is not consumed by the solver.
## Limitations

Facts about the 0.1.2 release. Nothing here is a promise about a later version.

- **Cost ceilings.** `discrete_laplacian` builds a dense `n x n` matrix and
  `euler_maruyama_step` multiplies by it: `O(n^2)` time and `O(n^2)` memory per
  grid. A thousand-point grid is a million flops and eight megabytes per step.
  There is no sparse or FFT Laplacian, and `WhiteNoise::covariance` allocates a
  dense identity of the same size.
- **Missing operations.** There is no division or linear solve, no eigenvalue
  computation, no Milstein or other higher-order integrator, no adaptive step
  control, no non-periodic boundary condition, no second-order time stepping,
  and no multi-field coupling: the state dimension factor of the PLATO table is
  carried in the data but the solver always works on one field.
- **`no_std`.** Not supported. The crate uses `std` collections, `rand`'s
  thread-local RNG and `nalgebra`'s default features.
- **Precision and overflow.** Everything is `f64`. There is no scaling, no
  saturating arithmetic and no overflow detection: `Lambda^(D-2)` and
  `epsilon^-(D-2)` become `INFINITY` for large arguments, and a `NaN` input
  propagates silently through the linear algebra. The only integer arithmetic
  that can overflow was in the fixed points of the Gaussian and KPZ theories;
  both were repaired in 0.1.2 and now compute in `f64`.
- **Numerical caveats.** The time integrator is first order and explicit, so it
  is stable only for a small enough `dt` relative to `dx^2`; the crate does not
  check this. The centred difference of the Laplacian is second order for
  periodic data, but the energy functional uses a *forward* difference, which is
  first order and is not the adjoint of that operator.
- **The gradient in `GradientSquared` is in grid units.** The nonlinearity
  `lambda (grad u)^2` is evaluated with the centred difference
  `(u[i+1] - u[i-1]) / 2`, without dividing by `dx`. It is therefore not the
  physical gradient squared and does not scale with the mesh.
- **The simulated dynamics are the bare equation.** `KPZDynamics::simulate`,
  `AllenCahnDynamics::simulate` and `Phi4Dynamics::simulate` integrate the
  *unrenormalised* nonlinearity through `apply_nonlinearity`. The Wick-ordered
  dynamics live in `RenormalizedSPDE::step` and are not what those three
  methods compute.
- **The renormalisation is a one-loop counter-term rule, not BPHZ.** The
  counter-terms are closed-form functions of `(D, m, lambda, Lambda)`. There is
  no diagram expansion, no subtraction scheme, no modelled distribution and no
  renormalisation of the noise. The `1/(2 pi)^{D/2}` prefactor is a
  normalisation convention of this crate, not the `MS-bar` scheme. The field
  strength is left at `1`, which is correct at one loop and wrong at two.
- **The Holder objects are approximations.** The Holder exponents of Theorem 4
  are closed-form leading-order estimates with two hard-coded losses, not
  subcriticality results; the model of Theorem 14 smooths with a binomial
  filter rather than a heat kernel; and the empirical roughness proxy is not a
  Holder estimator at all.
- **The universality tables are tabulated constants.** The KPZ growth exponents
  and the Tracy-Widom moments are literature values pasted into functions; the
  Phi4 and Allen-Cahn critical exponents are the crate's own formulas and do
  not reproduce the epsilon-expansion values of the Ising class.
- **The agent table is a modelling choice.** Which learning rule maps to which
  nonlinearity, and the Wick order assigned to it, are conventions of this
  crate, not results.

## Not this? Look next

- **If you need to solve a general SPDE or SDE, not classify one, use
  `numra-spde` (0.1.5) or `numra-sde` (0.1.5).** They integrate method-of-lines
  models with several integrators (Euler-Maruyama, Milstein, adaptive SRA1 and
  SRA2 for the SDE crate). This crate solves exactly one equation, on one
  periodic grid, with explicit Euler-Maruyama, and spends its effort on the
  classification and the counter-terms rather than on the integration.
- **If you need renormalisation applied to a fleet or a multi-scale system, use
  `renormalization-group` (0.1.0, SuperInstance).** It is the renormalisation
  group as a tool for fleet-scale analysis. This crate is the opposite: the RG
  appears only as truncated beta functions for field theories, and there is no
  fleet, no hierarchy and no coarse-graining of agents.
- **If you need a Wick algebra over non-commuting variables, use
  `lau-free-probability` (0.1.1) or `lau-free-probability-agents` (0.2.1).**
  Those do free convolution, the semicircle law and the Marchenko-Pastur law.
  The distinguishing test: this crate's Wick product is the commuting,
  one-variance Gaussian object `:u^n: = H_n(u/sigma) sigma^n` with a single
  scalar variance and no operator-valued or matrix-valued extension.
- **If you need to sample a stochastic process - Brownian motion, martingales,
  Markov chains, Poisson processes - use `lau-stochastic-processes` (0.1.1).**
  This crate samples space-time white noise on a grid and nothing else; it has
  no diffusion process, no jump process and no Ito calculus.
- **If you need the functional analysis that decides the regularity question
  properly, use `lau-harmonic-analysis` (0.2.3) for the Fourier and Sobolev
  machinery.** The Holder exponents here are closed-form estimates, not
  theorems about sample paths.

## Goes with

**Upstream producers of the input.** A learning-rule descriptor has to be
mapped onto one of the ten `PlatoAgentType` values before this crate can say
anything about it; the mapping is a table in `agent_to_spde`, and making it is
the caller's job. `math-agent-core` (0.1.0) is the family crate that carries
agent descriptors and mathematical plug-in domains, and is the natural place for
that mapping to live.

**Downstream consumers of the output.** `RenormalizedSPDE` and
`Phi4Renormalization` are the objects a consumer acts on: a renormalised
equation with a Wick constant and a cutoff. `renormalization-group` (0.1.0) is
the family crate that consumes coupling constants and beta functions; the types
handed over here are `CouplingSpace` (the triple `mass`, `coupling`, `noise`),
`BetaFunction` and `FixedPoint`, all of which are plain `f64` data with
`serde` derives, so they cross the boundary as JSON without a shared type
definition.

**Recipe: agent descriptor -> this crate -> renormalisation group.**

1. Take an agent descriptor and map it to a `PlatoAgentType`
   (`PlatoAgentType::ActorCritic`, say). The shared type is the enum in
   `plato`; the units are dimensionless.
2. `classify_agent(PlatoAgentType::ActorCritic, grid_size)` returns a
   `PlatoClassification`. The shared types are `AgentSPDE` (the equation, with
   `mass` in units of the Laplacian and `coupling` dimensionless),
   `SingularityClass` and `HolderRegularity`.
3. If the classification says the equation needs renormalisation, build
   `RenormalizedSPDE::new(mass, coupling, noise, spatial_dim, cutoff)`. The
   shared type is `RenormalizedSPDE`; the cutoff is in the same length units as
   `dx`, and `wick_constant` is in the units of the field squared.
4. Hand `CouplingSpace::new(mass, coupling, noise)` and the `BetaFunction` to
   the renormalisation-group crate. The shared quantities are the three `f64`
   couplings; the time variable of both sides is the logarithmic scale
   `t = ln(scale)`.

A second, self-contained recipe: `solve_spde_seeded(spde, initial, grid_size,
domain_length, dt, steps, seed)` gives a reproducible trajectory of `n` field
values on the grid, one per step, in the units of `initial`; feed those values
to `energy_functional(state, mass, coupling, dx)` to get the energy of a
configuration, and to `holder_seminorm(values, alpha, dx)` to get its
adjacent-pair semi-norm.

## Interconnections

This crate belongs to the `lau-` family of mathematical-structure crates
(`lau-harmonic-analysis`, `lau-probability-theory`, `lau-stochastic-processes`,
`lau-free-probability`, `lau-measure-agents`, `lau-information-geometry-agents`)
and to the `plato-` family of agent machinery (`plato-tile-core`,
`math-agent-core`). It sits between the two: it consumes an agent description
and produces a renormalised equation together with its coupling constants.

The family map, the handoff table and the near-miss edges live in the
`synergy-brainstorming` workspace of the same organisation, in `COMBINATIONS.md`
and `INTERCONNECTIONS.md`; dated notes about individual handoffs live in
`NOTES/`. The crates named in this chapter were checked by name on crates.io on
2026-12-27.

## Help improve / expand

Each invitation below is scoped so that one agent can finish it in one sitting.
"Done" always names the command and the expected result.

- **Make the Phi4 counter-terms scheme-explicit.** File: `src/wick/mod.rs`,
  function `Phi4Renormalization::compute`. The prefactor `1/(2 pi)^{D/2}` is a
  convention; replacing it with a named scheme (`MS` or `MS-bar`) and stating
  the sphere measure is a self-contained change. Invariant to pin: the
  ultraviolet power of the mass counter-term is `Lambda^{D-2}`, already pinned
  by `theorem_phi4_counterterm_scaling_and_support` in
  `tests/textbook_invariants.rs`; the scheme change must not break it. Done when
  `cargo test --test textbook_invariants` passes and the README names the scheme
  in one sentence.
- **Make the structure-group action act on the canonical symbols.** File:
  `src/regularity/mod.rs`, function `StructureGroup::act`. It currently shifts
  only the coefficient of the symbol named exactly like the translation key,
  while `build_structure` names the polynomial symbols `X0`, `X1`, .... Make the
  action shift every symbol whose name starts with `X` and leave `1` untouched.
  Invariant to pin: `StructureGroup::translation(h).act(md)` must leave the
  coefficient of the symbol `1` unchanged and add `h` to each of `X0`, `X1`,
  .... Done when a new test in `tests/textbook_invariants.rs` asserts that and
  `cargo test --all-targets` is green.
- **Compute the real Wilson-Fisher root.** File: `src/rg/mod.rs`, function
  `BetaFunction::fixed_points`. The `WilsonFisher` branch returns the
  factorised roots `epsilon/b` and `b/c`, which are not fixed points of the
  cubic when `c != 0`. Solve the cubic and return the roots that satisfy
  `beta(lambda*) = 0`. Invariant to pin: every returned value satisfies
  `beta(lambda*) == 0` to `1e-12`; the current test
  `theorem_wilson_fisher_factorised_roots_are_not_fixed_points` is replaced by
  that stronger one. Done when `cargo test --all-targets` is green and the
  README stops labelling the list a candidate list.
- **Add a second-order time integrator.** File: `src/spde/mod.rs`, next to
  `euler_maruyama_step`. The AB2 scheme needs the previous state, so it is an
  additive `pub fn ab2_step(...)` rather than a change to the existing
  function. Invariant to pin: on a linear equation with zero noise, the AB2
  step must agree with the exact exponential solution to `O(dt^3)` on a fixed
  sweep. Done when the new test is in `tests/textbook_invariants.rs` and
  `cargo test --all-targets` is green.
- **Make the energy functional the adjoint-consistent one.** File:
  `src/spde/mod.rs`, function `energy_functional`. The forward difference is
  not the adjoint of the centred-difference Laplacian, so the energy does not
  decrease along a gradient step. Add a sibling `energy_functional_centred`
  that uses the centred difference, and pin that the two agree to `O(dx^2)` on a
  smooth profile. Done when the new test exists and `cargo test --all-targets`
  is green.

## References

- Martin Hairer. *Regularity structures and the renormalisation group of
  singular stochastic PDEs.* Proceedings of the International Congress of
  Mathematical Equations, Seoul 2014, volume II, pages 561-620. 2014.
  (arXiv:1304.3533). The origin of the symbol vocabulary, the modelled
  distributions and the reconstruction theorem.
- Martin Hairer. *An introduction to regularity structures.* Lecture notes,
  2015. (arXiv:1501.05799). The construction of the renormalisation group for
  singular stochastic PDEs and the treatment of the KPZ and Phi4 models.
- Martin Hairer. *Renormalisation of singular stochastic PDEs.* 2014.
  (arXiv:1405.0493). The one-loop counter-terms and the fixed points that the
  `Phi4Renormalization` and `rg` modules imitate in closed form.
- Martin Hairer. *Solving the KPZ equation.* 2013. (arXiv:1309.6293). The KPZ
  equation, its renormalisation and the Tracy-Widom fluctuations that
  `KPZDynamics::fluctuation_distribution` tabulates.
- Gabor Szego. *Orthogonal Polynomials.* Fourth edition, American Mathematical
  Society Colloquium Publications 23, 1975. The Hermite polynomials and their
  orthogonality against the Gaussian weight, which is why the moments of the
  Wick product vanish.
- Gunnar Bertschinger, Renming Chen, and Kerson Ha. *BPHZ renormalization: A
  probabilistic approach to the renormalization of quantum field theories.*
  2017. (arXiv:1707.02166). The BPHZ construction that the one-loop
  counter-term rule of this crate deliberately does not implement.
- Dan Voiculescu. *Free random variables and operator algebras.* 1991. The
  Wick algebra of non-commuting variables, which is the object the sibling
  crate `lau-free-probability` computes and this crate does not.
- Morris N. Goldstein. *Finite Differences.* Second edition, Academic Press,
  1983. The periodic centred-difference operator of Theorem 6, its second-order
  accuracy and its spectral behaviour.
- Mehran Kardar, Giorgio Parisi, and Yi-Cheng Zhang. *On the universality class
  of the KPZ equation.* Journal of Statistical Physics, 42(3):271-293, 1986.
  The KPZ class, its exponents and the roughening transition that the crate
  reports as the three-dimensional growth exponent `0`.
- K. Takeuchi, M. Kimura, and T. Sano. *On the universality class of the KPZ
  system.* Physica D: Nonlinear Phenomena, 126(3-4):189-204, 1999. The
  two-dimensional KPZ growth exponent `0.24`.
- C. A. Tracy and H. Widom. *Level-spacing distributions and the Airy
  kernel.* Communications in Mathematical Physics, 159:151-174, 1994. The
  Tracy-Widom law that describes the one-dimensional KPZ height fluctuations.
- J. Forrester, A. Its, and M. McCoy. *On the exact solution of the GUE
  scaling limit of Tracy-Widom.* Physica D: Nonlinear Phenomena, 55:128-150,
  1993. The first two moments `(-1.7711, 0.8132)` of the GUE Tracy-Widom
  distribution.
- Kenneth Goldenfeld. *Lectures on Phase Transitions and the Renormalization
  Group.* Addison-Wesley, 1993. The epsilon-expansion values of the Ising
  exponents, against which the crate's own formulas of Theorem 16 are compared
  and found to differ.

## License

MIT. See `LICENSE`.
