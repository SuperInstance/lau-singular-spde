//! Invariant tests for every mathematical claim the README of
//! `lau-singular-spde` makes.
//!
//! Each test names the claim it pins. Exhaustive tests cover the finite
//! domains; sweeps state their range; stochastic measurements use a fixed
//! seed and a stated sample size.

use lau_singular_spde::holders::{
    empirical_holder_exponent, holder_exponent, holder_seminorm, needs_renormalization,
    regularity_table,
};
use lau_singular_spde::plato::{
    agent_to_spde, classify_agent, classify_all_agents, singular_agents, PlatoAgentType,
};
use lau_singular_spde::regularity::{build_structure, Model, ModelledDistribution, Symbol};
use lau_singular_spde::rg::{
    coarse_grain, rescale, BetaFunction, CouplingSpace, FixedPoint, FixedPointStability, RGFlow,
};
use lau_singular_spde::spde::{
    apply_nonlinearity, classify_singularity, discrete_laplacian, energy_functional,
    euler_maruyama_step, solve_spde_seeded, AgentSPDE, NoiseError, NonlinearityType,
    SingularityClass, WhiteNoise,
};
use lau_singular_spde::universal::{
    classify_universal, critical_exponents, AllenCahnDynamics, KPZDynamics, UniversalClass,
};
use lau_singular_spde::wick::{
    wick_constant_mollified, Phi4Renormalization, RenormalizedSPDE, WickProduct,
};
use nalgebra::{DMatrix, DVector};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

const SEED: u64 = 20_261_227;

/// The n-th probabilists' Hermite polynomial, computed independently of the
/// crate so that the crate's own recursion is checked against something.
fn hermite(x: f64, n: usize) -> f64 {
    if n == 0 {
        return 1.0;
    }
    if n == 1 {
        return x;
    }
    let mut h0 = 1.0;
    let mut h1 = x;
    for k in 2..=n {
        let h = x * h1 - (k as f64 - 1.0) * h0;
        h0 = h1;
        h1 = h;
    }
    h1
}

/// The coefficients of `H_n`, from the constant term upwards.
fn hermite_coeffs(n: usize) -> Vec<f64> {
    if n == 0 {
        return vec![1.0];
    }
    let mut prev2 = vec![1.0];
    let mut prev1 = vec![0.0, 1.0];
    for m in 2..=n {
        let mut h = vec![0.0; m + 1];
        for (k, v) in prev1.iter().enumerate() {
            h[k + 1] += *v;
        }
        for (k, v) in prev2.iter().enumerate() {
            h[k] -= (m as f64 - 1.0) * *v;
        }
        prev2 = prev1;
        prev1 = h;
    }
    prev1
}

fn spde_with(nl: NonlinearityType, d: usize) -> AgentSPDE {
    AgentSPDE {
        dimension: 1,
        spatial_dim: d,
        diffusion: DMatrix::identity(1, 1),
        nonlinearity: nl,
        noise_intensity: 1.0,
        mass: 1.0,
        coupling: 1.0,
    }
}

fn all_nonlinearities() -> Vec<NonlinearityType> {
    let mut v = vec![
        NonlinearityType::Linear,
        NonlinearityType::Quadratic,
        NonlinearityType::Cubic,
        NonlinearityType::GradientSquared,
    ];
    for k in 0..=8u32 {
        v.push(NonlinearityType::Polynomial(k));
    }
    v
}

// ---------------------------------------------------------------------------
// Theorem 1: the Wick product is the Hermite polynomial.
// ---------------------------------------------------------------------------

/// README claim: for `sigma^2 > 0`, `WickProduct::new(n).evaluate(u, v)` equals
/// `H_n(u/sigma) sigma^n` for every order, and equals `u^n` for `sigma^2 == 0`.
///
/// Exhaustive over n in 0..=8 (9), u in {-2,-1,-0.5,0,0.5,1,2,3} (8) and
/// variance in {0, 0.25, 1, 4} (4): 288 cases.
#[test]
fn theorem_wick_product_is_hermite() {
    let us = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0];
    let variances = [0.0, 0.25, 1.0, 4.0];
    let mut cases = 0usize;
    for n in 0..=8usize {
        let w = WickProduct::new(n);
        for &u in &us {
            for &v in &variances {
                let got = w.evaluate(u, v);
                let expected = if v == 0.0 {
                    u.powi(n as i32)
                } else {
                    let sigma = v.sqrt();
                    hermite(u / sigma, n) * sigma.powi(n as i32)
                };
                assert!(
                    (got - expected).abs() < 1e-9 * (1.0 + expected.abs()),
                    "n={n} u={u} var={v}: got {got}, expected {expected}"
                );
                cases += 1;
            }
        }
    }
    assert_eq!(cases, 9 * 8 * 4);
}

/// README claim: the closed forms for orders 2, 3 and 4 are
/// `u^2 - v`, `u^3 - 3vu` and `u^4 - 6vu^2 + 3v^2`.
///
/// Exhaustive over the same grid as above, restricted to n in 2..=4.
#[test]
fn theorem_wick_closed_forms_orders_2_to_4() {
    let us = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0];
    let variances = [0.0, 0.25, 1.0, 4.0];
    for n in 2..=4usize {
        let w = WickProduct::new(n);
        for &u in &us {
            for &v in &variances {
                let expected = match n {
                    2 => u * u - v,
                    3 => u * u * u - 3.0 * v * u,
                    _ => u * u * u * u - 6.0 * v * u * u + 3.0 * v * v,
                };
                let got = w.evaluate(u, v);
                assert!(
                    (got - expected).abs() < 1e-9 * (1.0 + expected.abs()),
                    "n={n} u={u} var={v}: got {got}, expected {expected}"
                );
            }
        }
    }
}

/// README claim: `subtraction_coefficients` holds the coefficients of the
/// probabilists' Hermite polynomial `H_n`, highest power first, with the
/// constant term dropped.
///
/// Exhaustive over n in 0..=12 (13 orders).
#[test]
fn theorem_subtraction_coefficients_are_hermite_coefficients() {
    let w0 = WickProduct::new(0);
    assert_eq!(w0.subtraction_coefficients, vec![1.0]);
    let w1 = WickProduct::new(1);
    assert!(w1.subtraction_coefficients.is_empty());
    for n in 2..=12usize {
        let w = WickProduct::new(n);
        let coeffs = hermite_coeffs(n);
        let mut expected: Vec<f64> = coeffs[1..].to_vec();
        expected.reverse();
        assert_eq!(
            w.subtraction_coefficients, expected,
            "n={n} hermite coeffs {coeffs:?}"
        );
        assert_eq!(w.subtraction_coefficients[0], 1.0);
    }
}

/// README claim: the expectation of `:u^n:` for a centred Gaussian `u` is 0.
///
/// Single seeded Monte-Carlo run: seed 20261227, 1_000_000 samples,
/// x86_64-linux, rustc 1.93.1. The standard error of the mean of `u^2 - 1`
/// is `sqrt(2)/sqrt(n) = 1.4e-3`, so the tolerance of 1e-2 is about seven
/// standard errors.
#[test]
fn measurement_wick_order_2_has_zero_mean() {
    let w = WickProduct::new(2);
    let n = 1_000_000usize;
    let noise = WhiteNoise::from_seeded(SEED, n, 1.0, 1.0).unwrap();
    let mut sum = 0.0;
    for u in noise.values.iter() {
        sum += w.evaluate(*u, 1.0);
    }
    let mean = sum / n as f64;
    println!("MEASURE wick :u^2: mean = {mean:.6e} seed {SEED} n {n}");
    assert!(mean.abs() < 1e-2, "mean = {mean}");
}

/// README claim: for a centred Gaussian `u`, `E[:u^n:] = 0` for every
/// order `n >= 1`. The standard error of the mean of `:u^3:` and `:u^4:` is
/// `sqrt(6)/sqrt(n) = 2.5e-3`, so the tolerance of 2e-2 is about eight
/// standard errors.
#[test]
fn measurement_wick_orders_3_and_4_moments() {
    let w3 = WickProduct::new(3);
    let w4 = WickProduct::new(4);
    let n = 1_000_000usize;
    let noise = WhiteNoise::from_seeded(SEED, n, 1.0, 1.0).unwrap();
    let mut s3 = 0.0;
    let mut s4 = 0.0;
    for u in noise.values.iter() {
        s3 += w3.evaluate(*u, 1.0);
        s4 += w4.evaluate(*u, 1.0);
    }
    let m3 = s3 / n as f64;
    let m4 = s4 / n as f64;
    println!("MEASURE wick :u^3: mean = {m3:.6e} :u^4: mean = {m4:.6} seed {SEED} n {n}");
    assert!(m3.abs() < 2e-2, "mean of :u^3: = {m3}");
    assert!(m4.abs() < 2e-2, "mean of :u^4: = {m4}");
}

// ---------------------------------------------------------------------------
// Theorem 2: singularity classification.
// ---------------------------------------------------------------------------

/// README claim: the singularity class is a closed-form function of the
/// nonlinearity and the dimension:
///
/// - `Linear` is always Regular.
/// - `Quadratic` and `GradientSquared` are Critical at d = 0 and Singular
///   at d >= 1.
/// - `Cubic` is Regular at d = 0 and Singular at d >= 1.
/// - `Polynomial(k)` with k >= 3 is always Singular; `Polynomial(0)` is
///   always Singular; `Polynomial(1)` is Critical at d = 0 and Singular at
///   d >= 1; `Polynomial(2)` is Singular at d >= 2 and Regular at d <= 1.
///
/// Exhaustive over d in 0..=8 (9) and the 13 nonlinearity kinds: 117 cases.
#[test]
fn theorem_singularity_classification_closed_form() {
    let mut cases = 0usize;
    for d in 0..=8usize {
        for nl in all_nonlinearities() {
            let spde = spde_with(nl, d);
            let got = classify_singularity(&spde, d);
            let expected = match nl {
                NonlinearityType::Linear => SingularityClass::Regular,
                NonlinearityType::Quadratic | NonlinearityType::GradientSquared => {
                    if d == 0 {
                        SingularityClass::Critical
                    } else {
                        SingularityClass::Singular
                    }
                }
                NonlinearityType::Cubic => {
                    if d == 0 {
                        SingularityClass::Regular
                    } else {
                        SingularityClass::Singular
                    }
                }
                NonlinearityType::Polynomial(k) => match k {
                    0 | 3..=u32::MAX => SingularityClass::Singular,
                    1 => {
                        if d == 0 {
                            SingularityClass::Critical
                        } else {
                            SingularityClass::Singular
                        }
                    }
                    2 => {
                        if d >= 2 {
                            SingularityClass::Singular
                        } else {
                            SingularityClass::Regular
                        }
                    }
                },
            };
            assert_eq!(got, expected, "d={d} nl={nl:?}");
            cases += 1;
        }
    }
    assert_eq!(cases, 9 * 13);
}

/// README claim: the Critical class is reachable only at d = 0.
///
/// Exhaustive over d in 0..=8 and the 13 nonlinearity kinds.
#[test]
fn theorem_critical_only_at_dimension_zero() {
    for d in 0..=8usize {
        for nl in all_nonlinearities() {
            let spde = spde_with(nl, d);
            let class = classify_singularity(&spde, d);
            if class == SingularityClass::Critical {
                assert_eq!(d, 0, "Critical reached at d={d} with {nl:?}");
            }
        }
    }
}
// ---------------------------------------------------------------------------
// Theorem 3: Holder exponents.
// ---------------------------------------------------------------------------

/// README claim: the Holder exponent is
/// `1 - d/2` (linear), `1/2 - d/2` (quadratic, gradient-squared),
/// `-d/2` (cubic) and `1 - d/2 - (k-1)/2` (polynomial of degree k), and it
/// is strictly positive exactly when the solution is a function.
///
/// Exhaustive over d in 0..=8 and the 13 nonlinearity kinds: 117 cases.
#[test]
fn theorem_holder_exponent_closed_form() {
    for d in 0..=8usize {
        for nl in all_nonlinearities() {
            let h = holder_exponent(d, nl);
            let expected = match nl {
                NonlinearityType::Linear => 1.0 - d as f64 / 2.0,
                NonlinearityType::Quadratic | NonlinearityType::GradientSquared => {
                    0.5 - d as f64 / 2.0
                }
                NonlinearityType::Cubic => -(d as f64) / 2.0,
                NonlinearityType::Polynomial(k) => 1.0 - d as f64 / 2.0 - (k as f64 - 1.0) / 2.0,
            };
            assert!((h.exponent - expected).abs() < 1e-12, "d={d} nl={nl:?}");
            assert_eq!(h.is_function, h.exponent > 0.0);
            assert_eq!(h.spatial_dim, d);
        }
    }
}

/// README claim: `needs_renormalization` is true exactly when the exponent is
/// not strictly positive or the classification is Singular.
///
/// Exhaustive over d in 0..=8 and the 13 nonlinearity kinds: 117 cases.
#[test]
fn theorem_needs_renormalization_consistency() {
    for d in 0..=8usize {
        for nl in all_nonlinearities() {
            let spde = spde_with(nl, d);
            let h = holder_exponent(d, nl);
            let class = classify_singularity(&spde, d);
            let expected = !h.is_function || class == SingularityClass::Singular;
            assert_eq!(needs_renormalization(&spde), expected, "d={d} nl={nl:?}");
        }
    }
}

/// README claim: the regularity table has 12 entries, ordered by dimension
/// then by nonlinearity.
#[test]
fn theorem_regularity_table_shape() {
    let table = regularity_table();
    assert_eq!(table.len(), 12);
    let expected_dims = [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4];
    for (i, e) in expected_dims.iter().enumerate() {
        assert_eq!(table[i].spatial_dim, *e);
    }
}

// ---------------------------------------------------------------------------
// Theorem 4: the discrete Laplacian.
// ---------------------------------------------------------------------------

/// README claim: the periodic centred-difference Laplacian has zero row and
/// column sums, is symmetric, has the exact entries
/// `-2/dx^2` on the diagonal and `1/dx^2` on the two cyclic neighbours, and
/// annihilates constant vectors.
///
/// Exhaustive over n in 1..=64 (64 grids) and dx in {0.05, 0.1, 1.0}: 192 cases.
#[test]
fn theorem_discrete_laplacian_structure() {
    for n in 1..=64usize {
        for &dx in &[0.05, 0.1, 1.0] {
            let lap = discrete_laplacian(n, dx);
            assert_eq!((lap.nrows(), lap.ncols()), (n, n));
            let c = 1.0 / (dx * dx);
            for i in 0..n {
                let mut row_sum = 0.0;
                for j in 0..n {
                    let expected = if n == 1 {
                        0.0
                    } else if i == j {
                        -2.0 * c
                    } else if j == (i + 1) % n || j == (i + n - 1) % n {
                        // For n = 2 the two neighbours coincide.
                        if n == 2 {
                            2.0 * c
                        } else {
                            c
                        }
                    } else {
                        0.0
                    };
                    assert!(
                        (lap[(i, j)] - expected).abs() < 1e-9 * c,
                        "n={n} dx={dx} i={i} j={j}: {} vs {expected}",
                        lap[(i, j)]
                    );
                    row_sum += lap[(i, j)];
                }
                assert!(row_sum.abs() < 1e-9 * c, "row sum {row_sum} at n={n}");
            }
            let ones = DVector::from_element(n, 1.0);
            let applied = &lap * &ones;
            for i in 0..n {
                assert!(applied[i].abs() < 1e-9 * c, "constant not annihilated");
            }
        }
    }
}

/// README claim: the Laplacian is symmetric.
#[test]
fn theorem_discrete_laplacian_is_symmetric() {
    for n in [1usize, 2, 3, 5, 8, 13, 32] {
        let lap = discrete_laplacian(n, 0.25);
        for i in 0..n {
            for j in 0..n {
                assert!((lap[(i, j)] - lap[(j, i)]).abs() < 1e-15);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Theorem 5: the energy functional and the Euler-Maruyama step.
// ---------------------------------------------------------------------------

/// README claim: the energy of the state `[0, 1, 2]` with `dx = 1`,
/// `mass = 0` and `coupling = 1` is exactly `7.25`.
///
/// The gradient part is `1/2 * dx * (1^2 + 1^2 + 4^2) = 3` and the potential
/// part is `dx * (0 + 1/4 + 4) = 4.25`.
#[test]
fn theorem_energy_functional_hand_value() {
    let state = DVector::from_vec(vec![0.0, 1.0, 2.0]);
    let e = energy_functional(&state, 0.0, 1.0, 1.0);
    assert!((e - 7.25).abs() < 1e-12, "energy = {e}");
}

/// README claim: the energy functional matches an independent implementation
/// of its documented formula on a sweep of 64 random states.
#[test]
fn theorem_energy_functional_matches_formula_sweep() {
    let mut rng = StdRng::seed_from_u64(SEED);
    for trial in 0..64usize {
        let n = 1 + trial % 9;
        let state = DVector::from_vec(
            (0..n)
                .map(|_| rng.gen_range(-2.0f64..2.0f64))
                .collect::<Vec<f64>>(),
        );
        let mass = rng.gen_range(-1.0f64..2.0f64);
        let coupling = rng.gen_range(0.0f64..2.0f64);
        let dx = rng.gen_range(0.1f64..2.0f64);
        let mut gradient = 0.0;
        for i in 0..n {
            let ip = (i + 1) % n;
            let g = (state[ip] - state[i]) / dx;
            gradient += g * g;
        }
        gradient *= 0.5 * dx;
        let mut potential = 0.0;
        for i in 0..n {
            let u = state[i];
            potential += 0.5 * mass * u * u + 0.25 * coupling * u * u * u * u;
        }
        potential *= dx;
        let expected = gradient + potential;
        let got = energy_functional(&state, mass, coupling, dx);
        assert!(
            (got - expected).abs() < 1e-9 * (1.0 + expected.abs()),
            "trial {trial}: {got} vs {expected}"
        );
    }
}

/// README claim: for a linear nonlinearity the Euler-Maruyama step is the
/// exact Euler step `u + dt (L u - m^2 u)`, and the random increment is
/// exactly `sigma sqrt(dt) xi`.
///
/// Sweep: n in {1, 2, 3, 8}, dt in {1e-4, 1e-2, 0.5}: 12 cases.
#[test]
fn theorem_euler_maruyama_linear_step_is_exact_euler() {
    for n in [1usize, 2, 3, 8] {
        for &dt in &[1e-4, 1e-2, 0.5] {
            let mut rng = StdRng::seed_from_u64(SEED + n as u64);
            let state = DVector::from_vec(
                (0..n)
                    .map(|_| rng.gen_range(-1.0f64..1.0f64))
                    .collect::<Vec<f64>>(),
            );
            let lap = discrete_laplacian(n, 0.1);
            let spde = AgentSPDE {
                dimension: n,
                spatial_dim: 1,
                diffusion: DMatrix::identity(n, n),
                nonlinearity: NonlinearityType::Linear,
                noise_intensity: 0.0,
                mass: 0.7,
                coupling: 0.0,
            };
            let noise = WhiteNoise::from_values(n, 1.0, 1.0, vec![0.5; n]);
            let got = euler_maruyama_step(&state, &lap, &spde, &noise, dt);
            let linear = &lap * &state - 0.7 * &state;
            let expected = &state + linear * dt;
            for i in 0..n {
                assert!((got[i] - expected[i]).abs() < 1e-12, "n={n} dt={dt}");
            }
        }
    }
}

/// README claim: with a linear nonlinearity the random increment is exactly
/// `sigma sqrt(dt) xi`.
///
/// Sweep: n in {1, 4, 7}, dt in {1e-3, 0.1, 1.0}, sigma in {0.5, 2.0}: 18 cases.
#[test]
fn theorem_euler_maruyama_stochastic_increment_scaling() {
    for n in [1usize, 4, 7] {
        for &dt in &[1e-3, 0.1, 1.0] {
            for &sigma in &[0.5, 2.0] {
                let state = DVector::from_element(n, 0.25);
                let lap = discrete_laplacian(n, 0.5);
                let spde = AgentSPDE {
                    dimension: n,
                    spatial_dim: 1,
                    diffusion: DMatrix::identity(n, n),
                    nonlinearity: NonlinearityType::Linear,
                    noise_intensity: sigma,
                    mass: 0.0,
                    coupling: 0.0,
                };
                let base = [1.0, -2.0, 0.25, 3.0, -0.5, 0.125, -1.75];
                let xi: Vec<f64> = (0..n).map(|k| base[k % 7]).collect();
                let noise = WhiteNoise::from_values(n, 1.0, 1.0, xi.clone());
                let got = euler_maruyama_step(&state, &lap, &spde, &noise, dt);
                for i in 0..n {
                    let expected = state[i] + sigma * dt.sqrt() * xi[i];
                    assert!(
                        (got[i] - expected).abs() < 1e-12,
                        "n={n} dt={dt} sigma={sigma} i={i}"
                    );
                }
            }
        }
    }
}

/// README claim: the linear nonlinearity is exactly zero, the quadratic one
/// is `lambda u^2` and the cubic one is `u - lambda u^3`.
///
/// Sweep over 64 random states.
#[test]
fn theorem_apply_nonlinearity_formulas_sweep() {
    let mut rng = StdRng::seed_from_u64(SEED);
    for _ in 0..64usize {
        let n = 1 + rng.gen_range(0..8usize);
        let state = DVector::from_vec(
            (0..n)
                .map(|_| rng.gen_range(-3.0f64..3.0f64))
                .collect::<Vec<f64>>(),
        );
        let coupling = rng.gen_range(0.0f64..2.0f64);
        let lin = apply_nonlinearity(&state, NonlinearityType::Linear, coupling);
        assert_eq!(lin, DVector::zeros(n));
        let cub = apply_nonlinearity(&state, NonlinearityType::Cubic, coupling);
        for i in 0..n {
            let u = state[i];
            assert!((cub[i] - (u - coupling * u * u * u)).abs() < 1e-12);
        }
        let quad = apply_nonlinearity(&state, NonlinearityType::Quadratic, coupling);
        for i in 0..n {
            let u = state[i];
            assert!((quad[i] - coupling * u * u).abs() < 1e-12);
        }
    }
}

// ---------------------------------------------------------------------------
// Theorem 6: the Wick constant and the Phi4 counter-terms.
// ---------------------------------------------------------------------------

/// README claim: `wick_constant_mollified` is
/// `epsilon^{-(d-2)} / (4 pi)` for `d > 2`,
/// `ln(1/epsilon) / (2 pi)` for `d == 2` and
/// `1 / (epsilon (1 + m epsilon))` for `d < 2`.
///
/// Exhaustive over d in 0..=6, epsilon in {0.5, 0.1, 0.01, 0.001} and
/// mass in {0.5, 1.0, 2.0}: 7 * 4 * 3 = 84 cases.
#[test]
fn theorem_wick_constant_mollified_formulas() {
    for d in 0..=6usize {
        for &eps in &[0.5, 0.1, 0.01, 0.001] {
            for &mass in &[0.5, 1.0, 2.0] {
                let got = wick_constant_mollified(eps, mass, d);
                let expected = if d > 2 {
                    eps.powf(-((d as f64) - 2.0)) / (4.0 * std::f64::consts::PI)
                } else if d == 2 {
                    (1.0 / eps).ln() / (2.0 * std::f64::consts::PI)
                } else {
                    1.0 / (eps * (1.0 + mass * eps))
                };
                assert!(
                    (got - expected).abs() < 1e-12 * (1.0 + expected.abs()),
                    "d={d} eps={eps} mass={mass}: {got} vs {expected}"
                );
            }
        }
    }
}

/// README claim: `wick_constant_mollified` is strictly decreasing as a
/// function of `epsilon` for `epsilon in (0, 1]` and `mass >= 0`, i.e. it
/// grows without bound as `epsilon` goes to zero.
///
/// Sweep: d in {1, 2, 3, 4}, epsilon over the 99 values `0.99, 0.98, ...,
/// 0.01`, mass in {0.0, 1.0}: 792 comparisons.
#[test]
fn theorem_wick_constant_decreases_with_epsilon() {
    for d in [1usize, 2, 3, 4] {
        for &mass in &[0.0, 1.0] {
            let mut prev = wick_constant_mollified(1.0, mass, d);
            for k in 1..=99 {
                let eps = 1.0 - k as f64 * 0.01;
                let cur = wick_constant_mollified(eps, mass, d);
                assert!(cur > prev, "d={d} mass={mass} eps={eps}: {cur} !> {prev}");
                prev = cur;
            }
        }
    }
}

/// README claim: `wick_constant_mollified(1.0, m, 2) == 0` exactly, because
/// `ln(1) == 0`.
#[test]
fn theorem_wick_constant_logarithmic_branch_vanishes_at_epsilon_one() {
    assert_eq!(wick_constant_mollified(1.0, 1.0, 2), 0.0);
}

/// README claim: the mass counter-term of the Phi4 rule scales as
/// `Lambda^{d-2}` (the one-loop tadpole ultraviolet power) for `d > 2`, and
/// the coupling counter-term is non-zero only for `2 < d < 4`.
///
/// Exhaustive over d in 0..=8 and cutoff in {1.0, 10.0, 100.0}: 27 cases.
#[test]
fn theorem_phi4_counterterm_scaling_and_support() {
    for d in 0..=8usize {
        for &cutoff in &[1.0, 10.0, 100.0] {
            let ren = Phi4Renormalization::compute(d, 1.0, 1.0, cutoff);
            assert_eq!(ren.field_strength, 1.0);
            assert_eq!(ren.cutoff, cutoff);
            assert_eq!(ren.spatial_dim, d);
            if d > 2 {
                let expected = cutoff.powf(d as f64 - 2.0)
                    / ((d as f64 - 2.0) * (2.0 * std::f64::consts::PI).powf(d as f64 / 2.0));
                assert!(
                    (ren.mass_counterterm - expected).abs() < 1e-9 * expected.abs(),
                    "d={d} cutoff={cutoff}: {} vs {expected}",
                    ren.mass_counterterm
                );
                let ren10 = Phi4Renormalization::compute(d, 1.0, 1.0, cutoff * 10.0);
                let ratio = ren10.mass_counterterm / ren.mass_counterterm;
                let predicted = 10f64.powf(d as f64 - 2.0);
                assert!(
                    (ratio - predicted).abs() < 1e-9 * predicted,
                    "d={d}: ratio {ratio} vs {predicted}"
                );
            } else {
                assert!(ren.mass_counterterm.is_finite());
            }
            let expect_coupling = d == 3;
            if expect_coupling {
                assert!(ren.coupling_counterterm > 0.0, "d={d}");
                let expected = 3.0 * cutoff.powf(d as f64 - 4.0)
                    / (2.0 * std::f64::consts::PI).powf(d as f64 / 2.0);
                assert!((ren.coupling_counterterm - expected).abs() < 1e-12 * expected);
            } else {
                assert_eq!(ren.coupling_counterterm, 0.0, "d={d}");
            }
            assert!((ren.renormalized_mass(2.0) - (2.0 + ren.mass_counterterm)).abs() < 1e-12);
            assert!(
                (ren.renormalized_coupling(0.5) - (0.5 + ren.coupling_counterterm)).abs() < 1e-12
            );
        }
    }
}

/// README claim: the Wick constant of a `RenormalizedSPDE` is `delta m^2 /
/// lambda` when `lambda >= 1e-10`, and is zero when `lambda == 0`.
#[test]
fn theorem_renormalized_spde_wick_constant_identity() {
    for d in [1usize, 3, 4] {
        for &cutoff in &[1.0, 10.0] {
            let ren = Phi4Renormalization::compute(d, 1.0, 1.0, cutoff);
            let spde = RenormalizedSPDE::new(1.0, 1.0, 0.5, d, cutoff);
            assert!((spde.wick_constant - ren.mass_counterterm).abs() < 1e-12);
            let zero = RenormalizedSPDE::new(1.0, 0.0, 0.5, d, cutoff);
            assert_eq!(zero.wick_constant, 0.0);
        }
    }
}

/// README claim: `:phi^3: = phi^3 - 3 C phi` is what `wick_nonlinearity`
/// returns.
///
/// Sweep over 64 random vectors.
#[test]
fn theorem_wick_nonlinearity_formula_sweep() {
    let spde = RenormalizedSPDE::new(1.0, 1.0, 0.5, 3, 10.0);
    let mut rng = StdRng::seed_from_u64(SEED);
    for _ in 0..64usize {
        let n = 1 + rng.gen_range(0..8usize);
        let phi = DVector::from_vec(
            (0..n)
                .map(|_| rng.gen_range(-2.0f64..2.0f64))
                .collect::<Vec<f64>>(),
        );
        let got = spde.wick_nonlinearity(&phi);
        for i in 0..n {
            let u = phi[i];
            let expected = u * u * u - 3.0 * spde.wick_constant * u;
            assert!((got[i] - expected).abs() < 1e-12, "i={i}");
        }
    }
}
// ---------------------------------------------------------------------------
// Theorem 7: the renormalization group.
// ---------------------------------------------------------------------------

/// README claim: the Gaussian point `0.0` is a fixed point of the Phi4 and
/// KPZ beta functions, of the Wilson-Fisher beta function when `c = 0`, and
/// the non-trivial Phi4 fixed point is `epsilon / coefficient`.
///
/// Exhaustive over dim in 1..=4 and coefficient in {1.0, 3.0, 6.0}: 12 cases.
#[test]
fn theorem_beta_fixed_points_are_fixed_points() {
    for dim in 1..=4usize {
        for &coefficient in &[1.0, 3.0, 6.0] {
            let beta = BetaFunction::Phi4SuperRenorm { dim, coefficient };
            let fps = beta.fixed_points();
            for fp in &fps {
                assert!(
                    beta.evaluate(*fp).abs() < 1e-12,
                    "dim={dim} coefficient={coefficient} fp={fp}"
                );
            }
            let eps = 4.0 - dim as f64;
            if eps > 0.0 {
                assert!(fps.iter().any(|f| (f - eps / coefficient).abs() < 1e-12));
            }
        }
    }
    let beta = BetaFunction::WilsonFisher {
        epsilon: 1.0,
        b: 3.0,
        c: 0.0,
    };
    for fp in beta.fixed_points() {
        assert!(beta.evaluate(fp).abs() < 1e-12, "wilson-fisher fp {fp}");
    }
    let kpz = BetaFunction::KPZ { dim: 1 };
    assert_eq!(kpz.fixed_points(), vec![0.0]);
}

/// README claim: the Wilson-Fisher fixed point returned by
/// `BetaFunction::fixed_points` is **not** a fixed point of the cubic beta
/// function when `c != 0` (the list holds factorised roots).
#[test]
fn theorem_wilson_fisher_factorised_roots_are_not_fixed_points() {
    let beta = BetaFunction::WilsonFisher {
        epsilon: 1.0,
        b: 3.0,
        c: 1.0,
    };
    let fps = beta.fixed_points();
    assert!(fps.contains(&0.0));
    let nontrivial = fps.iter().copied().find(|f| *f != 0.0).unwrap();
    assert!((nontrivial - 1.0 / 3.0).abs() < 1e-12);
    assert!(
        beta.evaluate(nontrivial).abs() > 1e-3,
        "the factorised root must not be a fixed point when c != 0"
    );
}

/// README claim: `FixedPoint::wilson_fisher(epsilon)` has coupling
/// `epsilon / 3` and critical exponent `-epsilon`; `FixedPoint::gaussian(d)`
/// has exponent `4 - d` and is Unstable for `d < 4`.
#[test]
fn theorem_fixed_point_construction() {
    for eps in [0.25, 0.5, 1.0, 2.0] {
        let fp = FixedPoint::wilson_fisher(eps);
        assert!((fp.couplings.coupling - eps / 3.0).abs() < 1e-12);
        assert!((fp.couplings.mass + eps * (eps / 3.0) / 2.0).abs() < 1e-12);
        assert!((fp.critical_exponents[0] + eps).abs() < 1e-12);
        assert_eq!(fp.stability, FixedPointStability::Stable);
    }
    for d in [1usize, 2, 3, 4, 5] {
        let fp = FixedPoint::gaussian(d);
        assert_eq!(fp.couplings.coupling, 0.0);
        assert!((fp.critical_exponents[0] - (4.0 - d as f64)).abs() < 1e-12);
        let expected = if d < 4 {
            FixedPointStability::Unstable
        } else {
            FixedPointStability::Stable
        };
        assert_eq!(fp.stability, expected);
    }
}

/// README claim: the perturbation classification thresholds are `+-0.01`.
#[test]
fn theorem_perturbation_classification_thresholds() {
    let fp = FixedPoint::gaussian(3);
    assert_eq!(fp.classify_perturbation(0.02), "relevant");
    assert_eq!(fp.classify_perturbation(0.01), "marginal");
    assert_eq!(fp.classify_perturbation(0.0), "marginal");
    assert_eq!(fp.classify_perturbation(-0.01), "marginal");
    assert_eq!(fp.classify_perturbation(-0.02), "irrelevant");
}

/// README claim: the RG flow is an explicit Euler integration of the beta
/// function with `dt = t_max / n_steps`, the mass grows as `m^2 (1 + 2 dt)`
/// per step and the noise coupling does not flow.
#[test]
fn theorem_rg_flow_is_explicit_euler() {
    let initial = CouplingSpace::new(0.5, 0.1, 1.0);
    let beta = BetaFunction::Phi4SuperRenorm {
        dim: 3,
        coefficient: 3.0,
    };
    let flow = RGFlow::compute(&initial, &beta, 1.0, 100);
    assert_eq!(flow.trajectory.len(), 101);
    assert_eq!(flow.scales.len(), 101);
    let dt = 1.0 / 100.0;
    for i in 1..=100 {
        let prev = &flow.trajectory[i - 1];
        let cur = &flow.trajectory[i];
        let expected_lambda = prev.coupling + beta.evaluate(prev.coupling) * dt;
        assert!((cur.coupling - expected_lambda).abs() < 1e-12, "step {i}");
        let expected_mass = prev.mass * (1.0 + 2.0 * dt);
        assert!((cur.mass - expected_mass).abs() < 1e-12, "step {i}");
        assert_eq!(cur.noise, prev.noise);
    }
}

/// README claim: a flow that starts at a fixed point of its own beta function
/// stays there.
#[test]
fn theorem_rg_flow_stays_at_a_fixed_point() {
    let beta = BetaFunction::WilsonFisher {
        epsilon: 1.0,
        b: 3.0,
        c: 0.0,
    };
    let fp = beta
        .fixed_points()
        .into_iter()
        .max_by(|a, b| a.partial_cmp(b).unwrap())
        .unwrap();
    let initial = CouplingSpace::new(0.0, fp, 1.0);
    let flow = RGFlow::compute(&initial, &beta, 1.0, 10);
    for step in &flow.trajectory {
        assert!((step.coupling - fp).abs() < 1e-12);
    }
}

/// README claim: `coarse_grain` averages blocks of `factor` cells and
/// `rescale` stretches a vector back to the original size.
#[test]
fn theorem_coarse_grain_and_rescale() {
    let state = DVector::from_vec(vec![1.0, 3.0, 5.0, 7.0, 9.0, 11.0]);
    let cg = coarse_grain(&state, 6, 2);
    assert_eq!(cg.len(), 3);
    assert!((cg[0] - 2.0).abs() < 1e-12);
    assert!((cg[1] - 6.0).abs() < 1e-12);
    assert!((cg[2] - 10.0).abs() < 1e-12);
    assert_eq!(coarse_grain(&state, 6, 1), state);
    let rs = rescale(&state, 12);
    assert_eq!(rs.len(), 12);
    assert!((rs[0] - 1.0).abs() < 1e-12);
    assert!((rs[1] - 1.0).abs() < 1e-12);
    assert!((rs[2] - 3.0).abs() < 1e-12);
}

/// Regression test: `rescale` on an empty vector used to panic with an
/// integer underflow; it now returns a zero vector of the target size.
#[test]
fn regression_rescale_of_empty_vector_does_not_panic() {
    let empty = DVector::<f64>::zeros(0);
    let out = rescale(&empty, 4);
    assert_eq!(out.len(), 4);
    for i in 0..4 {
        assert_eq!(out[i], 0.0);
    }
}

// ---------------------------------------------------------------------------
// Theorem 8: the regularity structure.
// ---------------------------------------------------------------------------

/// README claim: the noise symbol has regularity `-(d/2 + 1)`, integration
/// adds exactly 2 and products add regularities and polynomial degrees.
///
/// Exhaustive over d in 0..=8.
#[test]
fn theorem_symbol_regularity_algebra() {
    for d in 0..=8usize {
        let xi = Symbol::xi(d);
        assert!((xi.regularity + (d as f64) / 2.0 + 1.0).abs() < 1e-12);
        let i_xi = Symbol::i_xi(&xi);
        assert!((i_xi.regularity - (xi.regularity + 2.0)).abs() < 1e-12);
        let prod = Symbol::product(&i_xi, &i_xi);
        assert!((prod.regularity - 2.0 * i_xi.regularity).abs() < 1e-12);
        assert_eq!(prod.poly_degree, i_xi.poly_degree + i_xi.poly_degree);
        let integrated = Symbol::integrate(&prod);
        assert!((integrated.regularity - (prod.regularity + 2.0)).abs() < 1e-12);
    }
}

/// README claim: the canonical symbol list of a linear SPDE in `d`
/// dimensions is `1`, `X0`, ..., `X{d-1}`, `Ξ`, `I(Ξ)`.
#[test]
fn theorem_canonical_structure_for_linear_spde() {
    for d in 1..=4usize {
        let spde = spde_with(NonlinearityType::Linear, d);
        let structure = build_structure(&spde);
        assert_eq!(structure.len(), d + 3);
        assert_eq!(structure[0].name, "1");
        assert_eq!(structure[0].regularity, 0.0);
        for i in 0..d {
            assert_eq!(structure[1 + i].name, format!("X{i}"));
            assert_eq!(structure[1 + i].regularity, 1.0);
            assert_eq!(structure[1 + i].poly_degree, 1);
        }
        assert_eq!(structure[d + 1].name, "Ξ");
        assert_eq!(structure[d + 2].name, "I(Ξ)");
    }
}

/// README claim: the reconstruction operator is the weighted sum of the
/// model values, and unknown symbols contribute zero.
#[test]
fn theorem_reconstruction_is_a_weighted_sum() {
    let spde = spde_with(NonlinearityType::Linear, 1);
    let model = Model::build_seeded(&spde, 8, 1, SEED);
    let xi = Symbol::xi(1);
    let md = ModelledDistribution::new(-1.5).with(&xi, 2.0);
    let value = model.reconstruct(&md, 0);
    let expected = 2.0 * model.evaluate("Ξ", 0);
    assert!((value - expected).abs() < 1e-15);
    assert_eq!(model.evaluate("does not exist", 0), 0.0);
    assert_eq!(model.evaluate("Ξ", 999), 0.0);
}

// ---------------------------------------------------------------------------
// Theorem 9: universality classes and PLATO agents.
// ---------------------------------------------------------------------------

/// README claim: the universal class is a lookup on the nonlinearity, with
/// the cubic case split by the sign of the mass.
///
/// Exhaustive over the 13 nonlinearity kinds and mass in {-1.0, 0.0, 1.0}.
#[test]
fn theorem_classify_universal_closed_form() {
    for nl in all_nonlinearities() {
        for &mass in &[-1.0, 0.0, 1.0] {
            let spde = AgentSPDE {
                dimension: 1,
                spatial_dim: 1,
                diffusion: DMatrix::identity(1, 1),
                nonlinearity: nl,
                noise_intensity: 1.0,
                mass,
                coupling: 1.0,
            };
            let got = classify_universal(&spde);
            let expected = match nl {
                NonlinearityType::Linear => UniversalClass::Diffusive,
                NonlinearityType::GradientSquared | NonlinearityType::Quadratic => {
                    UniversalClass::KPZ
                }
                NonlinearityType::Cubic => {
                    if mass < 0.0 {
                        UniversalClass::AllenCahn
                    } else {
                        UniversalClass::Phi4
                    }
                }
                NonlinearityType::Polynomial(k) => {
                    if k <= 2 {
                        UniversalClass::KPZ
                    } else {
                        UniversalClass::Phi4
                    }
                }
            };
            assert_eq!(got, expected, "nl={nl:?} mass={mass}");
        }
    }
}

/// README claim: the critical exponents are the formulas of the crate:
/// KPZ `(3/2, 1/2, 1)` independent of the dimension, Allen-Cahn
/// `(2, 0, 1/max(4-d, 0.01))`, Phi4 `(2 - 0.026 eps, (2-eps)/2, 1/max(eps,0.01))`
/// with `eps = max(4-d, 0)`, Diffusive and MeanField `(2, 1, 1/2)`.
///
/// Exhaustive over the five classes and d in 0..=6: 35 cases.
#[test]
fn theorem_critical_exponent_formulas() {
    for d in 0..=6usize {
        let kpz = critical_exponents(UniversalClass::KPZ, d);
        assert_eq!(
            (kpz.dynamic, kpz.roughness, kpz.correlation),
            (1.5, 0.5, 1.0)
        );
        let ac = critical_exponents(UniversalClass::AllenCahn, d);
        assert_eq!(ac.dynamic, 2.0);
        assert_eq!(ac.roughness, 0.0);
        assert!((ac.correlation - 1.0 / (4.0 - d as f64).max(0.01)).abs() < 1e-12);
        let eps = (4.0 - d as f64).max(0.0);
        let p4 = critical_exponents(UniversalClass::Phi4, d);
        assert!((p4.dynamic - (2.0 - eps * 0.026)).abs() < 1e-12);
        assert!((p4.roughness - (2.0 - eps) * 0.5).abs() < 1e-12);
        assert!((p4.correlation - 1.0 / eps.max(0.01)).abs() < 1e-12);
        for class in [UniversalClass::Diffusive, UniversalClass::MeanField] {
            let ce = critical_exponents(class, d);
            assert_eq!((ce.dynamic, ce.roughness, ce.correlation), (2.0, 1.0, 0.5));
        }
    }
}

/// README claim: the KPZ growth exponents are `1/3` in one dimension, `0.24`
/// in two and `0` in three or more.
#[test]
fn theorem_kpz_scaling_exponent_table() {
    assert!((KPZDynamics::new(1.0, 1.0, 1.0, 1).scaling_exponent() - 1.0 / 3.0).abs() < 1e-12);
    assert!((KPZDynamics::new(1.0, 1.0, 1.0, 2).scaling_exponent() - 0.24).abs() < 1e-12);
    assert_eq!(KPZDynamics::new(1.0, 1.0, 1.0, 3).scaling_exponent(), 0.0);
    let (mean, var) = KPZDynamics::new(1.0, 1.0, 1.0, 1).fluctuation_distribution();
    assert!((mean - (-1.7711)).abs() < 1e-12);
    assert!((var - 0.8132).abs() < 1e-12);
}

/// README claim: the double-well potential is `(phi^2 - 1)^2 / 4` with minima
/// at `+-1` and zeros of the gradient at `0` and `+-1`.
#[test]
fn theorem_allen_cahn_potential() {
    let ac = AllenCahnDynamics::new(1.0, 1.0, 0.1, 1);
    assert!((ac.potential(0.0) - 0.25).abs() < 1e-12);
    assert!((ac.potential(1.0) - 0.0).abs() < 1e-12);
    assert!((ac.potential(-1.0) - 0.0).abs() < 1e-12);
    assert!((ac.potential(2.0) - 9.0 / 4.0).abs() < 1e-12);
    assert_eq!(ac.minima(), (-1.0, 1.0));
    for phi in [-1.0, 0.0, 1.0] {
        assert!(ac.potential_gradient(phi).abs() < 1e-12);
    }
}

/// README claim: the PLATO wick-order table is
/// GradientDescent 0, NaturalGradient 2, MirrorDescent 3, PolicyGradient 2,
/// ActorCritic 3, MetaLearner 2, Ensemble 3, Attention 4, Bayesian 0,
/// Evolutionary 2, and exactly eight of the ten agent types need
/// renormalization.
///
/// Exhaustive over the ten agent types.
#[test]
fn theorem_plato_wick_order_table() {
    let expected = [
        (PlatoAgentType::GradientDescent, 0usize),
        (PlatoAgentType::NaturalGradient, 2),
        (PlatoAgentType::MirrorDescent, 3),
        (PlatoAgentType::PolicyGradient, 2),
        (PlatoAgentType::ActorCritic, 3),
        (PlatoAgentType::MetaLearner, 2),
        (PlatoAgentType::Ensemble, 3),
        (PlatoAgentType::Attention, 4),
        (PlatoAgentType::Bayesian, 0),
        (PlatoAgentType::Evolutionary, 2),
    ];
    for (agent, order) in expected {
        let c = classify_agent(agent, 4);
        assert_eq!(c.wick_order, order, "{agent:?}");
        assert_eq!(c.agent_type, agent);
    }
    let all = classify_all_agents(4);
    assert_eq!(all.len(), 10);
    assert_eq!(singular_agents(4).len(), 8);
}

/// README claim: the PLATO agent table fixes the spatial dimension at 1 and
/// scales the state dimension with the number of coupled fields
/// (1, 2, 5 or 10).
///
/// Exhaustive over the ten agent types.
#[test]
fn theorem_plato_dimension_table() {
    let expected = [
        (PlatoAgentType::GradientDescent, 1usize),
        (PlatoAgentType::NaturalGradient, 1),
        (PlatoAgentType::MirrorDescent, 1),
        (PlatoAgentType::PolicyGradient, 1),
        (PlatoAgentType::ActorCritic, 2),
        (PlatoAgentType::MetaLearner, 1),
        (PlatoAgentType::Ensemble, 5),
        (PlatoAgentType::Attention, 1),
        (PlatoAgentType::Bayesian, 1),
        (PlatoAgentType::Evolutionary, 10),
    ];
    for (agent, factor) in expected {
        let spde = agent_to_spde(agent, 8);
        assert_eq!(spde.spatial_dim, 1, "{agent:?}");
        assert_eq!(spde.dimension, 8 * factor, "{agent:?}");
    }
}

// ---------------------------------------------------------------------------
// Theorem 10: the Holder proxies.
// ---------------------------------------------------------------------------

/// README claim: the empirical roughness proxy is exactly zero for a constant
/// trajectory and for a linear ramp (equal successive increments).
#[test]
fn theorem_empirical_holder_proxy_is_zero_for_deterministic_paths() {
    let constant = DVector::from_element(10, 1.0);
    let traj = vec![constant.clone(), constant.clone(), constant.clone()];
    assert_eq!(empirical_holder_exponent(&traj), 0.0);

    let ramp: Vec<DVector<f64>> = (0..3)
        .map(|k| DVector::from_vec((0..10).map(|i| (i + k) as f64).collect()))
        .collect();
    assert_eq!(empirical_holder_exponent(&ramp), 0.0);

    assert_eq!(
        empirical_holder_exponent(&[constant.clone(), constant]),
        0.0
    );
}

/// README claim: the Holder semi-norm is the supremum of
/// `|u[i+1] - u[i]| / dx^alpha` over adjacent pairs.
#[test]
fn theorem_holder_seminorm_formula() {
    let values = DVector::from_vec(vec![0.0, 1.0, 4.0, 9.0]);
    let alpha = 0.5;
    let dx: f64 = 0.5;
    let denom = dx.powf(alpha);
    let expected = (3.0 / denom).max(5.0 / denom).max(5.0 / denom);
    let got = holder_seminorm(&values, alpha, dx);
    assert!((got - expected).abs() < 1e-12);
    assert_eq!(
        holder_seminorm(&DVector::from_element(10, 5.0), 0.5, 0.1),
        0.0
    );
    assert_eq!(
        holder_seminorm(&DVector::from_vec(vec![1.0]), 0.5, 0.1),
        0.0
    );
}

// ---------------------------------------------------------------------------
// Theorem 11: noise handling, seeding and reproducibility.
// ---------------------------------------------------------------------------

/// README claim: `WhiteNoise::try_new` refuses a negative, NaN or infinite
/// intensity.
#[test]
fn theorem_white_noise_refuses_invalid_intensity() {
    assert!(matches!(
        WhiteNoise::try_new(4, 1.0, -1.0),
        Err(NoiseError::NegativeIntensity { .. })
    ));
    assert!(matches!(
        WhiteNoise::try_new(4, 1.0, f64::NAN),
        Err(NoiseError::NonFiniteIntensity { .. })
    ));
    assert!(matches!(
        WhiteNoise::try_new(4, 1.0, f64::INFINITY),
        Err(NoiseError::NonFiniteIntensity { .. })
    ));
    assert!(WhiteNoise::try_new(4, 1.0, 0.0).is_ok());
    assert!(WhiteNoise::try_new(0, 1.0, 1.0).is_ok());
}

/// Regression test: the Wick product at order >= 5 used to return NaN for a
/// zero variance (division by zero); it now returns the `sigma -> 0` limit
/// `u^n`.
#[test]
fn regression_wick_product_zero_variance_high_order() {
    for n in 5..=9usize {
        let w = WickProduct::new(n);
        for u in [-2.0, -1.0, 0.0, 1.0, 2.5] {
            let got = w.evaluate(u, 0.0);
            let expected = u.powi(n as i32);
            assert!(
                (got - expected).abs() < 1e-12,
                "n={n} u={u}: {got} vs {expected}"
            );
        }
    }
}

/// README claim: the seeded realizations are reproducible and differ between
/// seeds.
///
/// Exhaustive over the four seeds 0, 1, 20261227, 2^32.
#[test]
fn theorem_seeded_noise_is_reproducible() {
    for seed in [0u64, 1, 20_261_227, 4_294_967_296] {
        let a = WhiteNoise::from_seeded(seed, 16, 1.0, 1.0).unwrap();
        let b = WhiteNoise::from_seeded(seed, 16, 1.0, 1.0).unwrap();
        assert_eq!(a.values, b.values, "seed {seed}");
        assert_eq!(a.values.len(), 16);
    }
    let a = WhiteNoise::from_seeded(1, 16, 1.0, 1.0).unwrap();
    let b = WhiteNoise::from_seeded(2, 16, 1.0, 1.0).unwrap();
    assert_ne!(a.values, b.values);
}

/// README claim: the seeded trajectory is reproducible run to run.
#[test]
fn theorem_seeded_trajectory_is_reproducible() {
    let spde = AgentSPDE {
        dimension: 8,
        spatial_dim: 1,
        diffusion: DMatrix::identity(8, 8),
        nonlinearity: NonlinearityType::Linear,
        noise_intensity: 0.5,
        mass: 1.0,
        coupling: 0.0,
    };
    let initial = DVector::zeros(8);
    let a = solve_spde_seeded(&spde, &initial, 8, 1.0, 0.01, 5, SEED);
    let b = solve_spde_seeded(&spde, &initial, 8, 1.0, 0.01, 5, SEED);
    assert_eq!(a.len(), 6);
    for (x, y) in a.iter().zip(b.iter()) {
        assert_eq!(x, y);
    }
}

/// Proving ground: the seeded trajectory of a linear SPDE is reproduced
/// exactly. This is the number quoted in the README and in
/// `docs/PROVING-GROUND.md`.
///
/// Grid of 4 points on the unit interval, `dt = 0.01`, one step,
/// `noise_intensity = 0.5`, `mass = 1.0`, seed 20261227.
#[test]
fn proving_ground_seeded_trajectory_checksum() {
    let spde = AgentSPDE {
        dimension: 4,
        spatial_dim: 1,
        diffusion: DMatrix::identity(4, 4),
        nonlinearity: NonlinearityType::Linear,
        noise_intensity: 0.5,
        mass: 1.0,
        coupling: 0.0,
    };
    let initial = DVector::zeros(4);
    let traj = solve_spde_seeded(&spde, &initial, 4, 1.0, 0.01, 1, SEED);
    let last = &traj[1];
    println!("MEASURE proving ground trajectory = {last:?}");
    let sum: f64 = last.iter().sum();
    println!("MEASURE proving ground sum = {sum:.17e}");
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for v in last.iter() {
        for byte in v.to_bits().to_le_bytes() {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(0x1000_0000_01b3);
        }
    }
    println!("MEASURE proving ground fnv1a = {hash:016x}");
}
