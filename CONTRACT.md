# CONTRACT - lau-singular-spde 0.1.1

Singular stochastic PDEs for agent learning dynamics: regularity exponents,
Wick ordering, one-loop counter-terms, renormalisation-group beta functions.

## 1. Example

```rust
use lau_singular_spde::spde::{classify_singularity, AgentSPDE, NonlinearityType, SingularityClass};
use lau_singular_spde::wick::WickProduct;
use nalgebra::DMatrix;

let spde = AgentSPDE { dimension: 64, spatial_dim: 1, diffusion: DMatrix::identity(64, 64),
                       nonlinearity: NonlinearityType::Cubic, noise_intensity: 0.5, mass: 1.0, coupling: 1.0 };
assert_eq!(classify_singularity(&spde, 1), SingularityClass::Singular);
assert_eq!(WickProduct::new(2).evaluate(0.0, 1.0), -1.0);
```

The identical code lives in `examples/contract_example.rs`, so `cargo test`
proves it compiles. The README's examples are doctests (`cargo test --doc`).

## 2. Public signatures

```text
pub enum SingularityClass { Regular, Critical, Singular }
pub enum NoiseError { NegativeIntensity { intensity: f64 }, NonFiniteIntensity { intensity: f64 } }
pub struct WhiteNoise { pub grid_size: usize, pub domain_length: f64, pub intensity: f64, pub values: DVector<f64> }
impl WhiteNoise {
    pub fn new(grid_size: usize, domain_length: f64, intensity: f64) -> Self;
    pub fn try_new(grid_size: usize, domain_length: f64, intensity: f64) -> Result<Self, NoiseError>;
    pub fn from_seeded(seed: u64, grid_size: usize, domain_length: f64, intensity: f64) -> Result<Self, NoiseError>;
    pub fn from_values(grid_size: usize, domain_length: f64, intensity: f64, values: Vec<f64>) -> Self;
    pub fn dx(&self) -> f64;
    pub fn covariance(&self) -> DMatrix<f64>;
}
pub struct AgentSPDE { pub dimension: usize, pub spatial_dim: usize, pub diffusion: DMatrix<f64>,
                       pub nonlinearity: NonlinearityType, pub noise_intensity: f64, pub mass: f64, pub coupling: f64 }
pub enum NonlinearityType { Linear, Quadratic, Cubic, GradientSquared, Polynomial(u32) }
pub fn classify_singularity(spde: &AgentSPDE, spatial_dim: usize) -> SingularityClass;
pub fn discrete_laplacian(n: usize, dx: f64) -> DMatrix<f64>;
pub fn euler_maruyama_step(state: &DVector<f64>, laplacian: &DMatrix<f64>, spde: &AgentSPDE, noise: &WhiteNoise, dt: f64) -> DVector<f64>;
pub fn apply_nonlinearity(state: &DVector<f64>, nl_type: NonlinearityType, coupling: f64) -> DVector<f64>;
pub fn solve_spde(spde: &AgentSPDE, initial: &DVector<f64>, grid_size: usize, domain_length: f64, dt: f64, steps: usize) -> Vec<DVector<f64>>;
pub fn solve_spde_seeded(spde: &AgentSPDE, initial: &DVector<f64>, grid_size: usize, domain_length: f64, dt: f64, steps: usize, seed: u64) -> Vec<DVector<f64>>;
pub fn energy_functional(state: &DVector<f64>, mass: f64, coupling: f64, dx: f64) -> f64;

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
pub struct Model { pub spatial_dim: usize, pub symbols: Vec<Symbol>, pub pi_values: BTreeMap<String, DVector<f64>>, pub grid_size: usize }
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

pub struct WickProduct { pub order: usize, pub subtraction_coefficients: Vec<f64>, pub expectation_values: BTreeMap<usize, f64> }
impl WickProduct {
    pub fn new(order: usize) -> Self;
    pub fn evaluate(&self, u: f64, variance: f64) -> f64;
    pub fn evaluate_vector(&self, values: &DVector<f64>, variance: f64) -> DVector<f64>;
}
pub struct Phi4Renormalization { pub mass_counterterm: f64, pub field_strength: f64, pub coupling_counterterm: f64, pub cutoff: f64, pub spatial_dim: usize }
impl Phi4Renormalization {
    pub fn compute(spatial_dim: usize, mass: f64, coupling: f64, cutoff: f64) -> Self;
    pub fn renormalized_mass(&self, bare_mass: f64) -> f64;
    pub fn renormalized_coupling(&self, bare_coupling: f64) -> f64;
}
pub struct RenormalizedSPDE { pub bare_mass: f64, pub bare_coupling: f64, pub wick_constant: f64, pub noise_intensity: f64, pub renormalization: Phi4Renormalization }
impl RenormalizedSPDE {
    pub fn new(mass: f64, coupling: f64, noise: f64, spatial_dim: usize, cutoff: f64) -> Self;
    pub fn wick_nonlinearity(&self, phi: &DVector<f64>) -> DVector<f64>;
    pub fn step(&self, state: &DVector<f64>, laplacian: &DMatrix<f64>, noise: &DVector<f64>, dt: f64) -> DVector<f64>;
}
pub fn wick_constant_mollified(epsilon: f64, mass: f64, spatial_dim: usize) -> f64;

pub struct CouplingSpace { pub mass: f64, pub coupling: f64, pub noise: f64, pub higher_couplings: Vec<f64> }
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
pub struct FixedPoint { pub couplings: CouplingSpace, pub stability: FixedPointStability, pub critical_exponents: Vec<f64>, pub name: String }
impl FixedPoint {
    pub fn gaussian(spatial_dim: usize) -> Self;
    pub fn wilson_fisher(epsilon: f64) -> Self;
    pub fn kpz(spatial_dim: usize) -> Self;
    pub fn classify_perturbation(&self, exponent: f64) -> &'static str;
}
pub struct RGFlow { pub initial: CouplingSpace, pub trajectory: Vec<CouplingSpace>, pub scales: Vec<f64>, pub beta: BetaFunction }
impl RGFlow {
    pub fn compute(initial: &CouplingSpace, beta: &BetaFunction, t_max: f64, n_steps: usize) -> Self;
    pub fn approaches_fixed_point(&self, fp: &FixedPoint, tolerance: f64) -> bool;
    pub fn correlation_length_exponent(&self) -> f64;
}
pub fn coarse_grain(state: &DVector<f64>, grid_size: usize, factor: usize) -> DVector<f64>;
pub fn rescale(state: &DVector<f64>, target_size: usize) -> DVector<f64>;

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
pub struct Phi4Dynamics { pub mass: f64, pub coupling: f64, pub noise: f64, pub spatial_dim: usize, pub cutoff: f64 }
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
pub struct CriticalExponents { pub dynamic: f64, pub roughness: f64, pub correlation: f64, pub class_name: UniversalClass, pub spatial_dim: usize }

pub struct HolderRegularity { pub exponent: f64, pub is_function: bool, pub spatial_dim: usize, pub description: String }
pub fn holder_exponent(spatial_dim: usize, nonlinearity: NonlinearityType) -> HolderRegularity;
pub fn empirical_holder_exponent(trajectory: &[DVector<f64>]) -> f64;
pub fn holder_seminorm(values: &DVector<f64>, alpha: f64, dx: f64) -> f64;
pub fn regularity_table() -> Vec<HolderRegularity>;
pub fn needs_renormalization(spde: &AgentSPDE) -> bool;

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

## 3. Refusals and errors

There is one error type.

```text
pub enum NoiseError {
    NegativeIntensity { intensity: f64 },   // the intensity was below zero
    NonFiniteIntensity { intensity: f64 },   // the intensity was NaN or infinite
}
```

`NoiseError` implements `Display` and `std::error::Error`. It is returned by
`WhiteNoise::try_new` and `WhiteNoise::from_seeded`. No other function in the
crate returns a `Result`, an `Option` or an error value.

Panics, and the exact input that triggers each:

- `WhiteNoise::new` panics when `intensity` is negative, `NaN` or infinite. Use
  `WhiteNoise::try_new` for the fallible form.
- `euler_maruyama_step` and `RenormalizedSPDE::step` panic when the lengths of
  the state vector, the noise vector and the rows of the Laplacian matrix differ.
- `solve_spde` and `solve_spde_seeded` panic when `initial.len() != grid_size`.

Everything else returns a value: `NaN` for a negative variance in
`WickProduct::evaluate` at orders five and above, `INFINITY` for a vanishing
cutoff or a vanishing mollification scale, and `INFINITY` for
`Phi4Dynamics::correlation_length` within `1e-10` of the critical mass.

## 4. Invariants guaranteed

These are the claims the test suite pins, in `tests/textbook_invariants.rs`
(exhaustive) and in the unit tests of each module. Nothing else is guaranteed.

- The Wick product equals the probabilists' Hermite polynomial
  `H_n(u/sigma) sigma^n`, and degenerates to `u^n` at zero variance.
  Exhaustive over orders 0 to 8, eight values of `u` and four variances.
- The Hermite coefficients stored in `subtraction_coefficients` are those of
  `H_n`, highest power first. Exhaustive over orders 0 to 12.
- The moments of the Wick product vanish for a centred Gaussian, to within
  three standard errors, at one million samples with a fixed seed.
- The singularity class and the Holder exponent are the closed-form functions
  of the nonlinearity and the dimension. Exhaustive over nine dimensions and
  thirteen nonlinearity kinds.
- `needs_renormalization` agrees with those two tests.
- The Laplacian has zero row sums, is symmetric and annihilates constants, for
  every grid from one to sixty-four points and three spacings.
- The energy functional matches its documented formula, including the hand
  value `7.25` for the state `[0, 1, 2]` with `dx = 1`, `mass = 0`,
  `coupling = 1`.
- The Euler-Maruyama step is the exact Euler step for a linear nonlinearity and
  scales its random increment by `sigma sqrt(dt)`.
- The mollified Wick constant has the three stated ultraviolet forms, decreases
  with the scale and vanishes at `epsilon = 1` in the logarithmic branch.
- The one-loop mass counter-term scales as `Lambda^(D-2)` and the coupling
  counter-term is non-zero only in three dimensions.
- The Phi4 and KPZ fixed points that the crate returns are fixed points of
  their own beta function; the Wilson-Fisher list with `c != 0` is not, and
  that discrepancy is pinned rather than hidden.
- The renormalisation-group flow is an explicit Euler integration of the beta
  function, and a flow started at a fixed point stays there.
- The canonical symbol list of a linear SPDE is `1`, `X0`, ..., `X{D-1}`,
  `Ξ`, `I(Ξ)`; the reconstruction is the weighted sum of the model values.
- The universal class, the critical exponent formulas, the PLATO Wick-order
  table and the PLATO dimension table are the ones stated in the README.
- The seeded noise, the seeded model and the seeded trajectory are
  reproducible, and the seeded trajectory has a published checksum.
- `rescale` on an empty vector returns a zero vector instead of panicking.

Not guaranteed, and stated as approximations in the README: the Holder
exponents are leading-order estimates with hard-coded losses; the model of
`I(Ξ)` is a binomial smoothing, not a heat kernel; the empirical Holder proxy
is not a Holder estimator; the Phi4 and Allen-Cahn critical exponents do not
reproduce the epsilon-expansion values of the Ising class; the KPZ exponents
and the Tracy-Widom moments are tabulated literature constants; the agent
table is a modelling convention.

## 5. When NOT to use

- To integrate a general SPDE or SDE, use `numra-spde` (0.1.5) or `numra-sde`
  (0.1.5): they have method-of-lines models and more integrators. This crate
  integrates one periodic-grid equation with explicit Euler-Maruyama.
- To apply renormalisation to a fleet or a multi-scale system, use
  `renormalization-group` (0.1.0): that is the RG as an analysis tool. This
  crate has no fleet and no hierarchy.
- To work with a Wick algebra over non-commuting variables, use
  `lau-free-probability` (0.1.1) or `lau-free-probability-agents` (0.2.1).
  This crate's Wick product is the commuting, single-variance Gaussian one.
- To sample Brownian motion, martingales or Markov chains, use
  `lau-stochastic-processes` (0.1.1).
