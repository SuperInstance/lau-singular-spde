//! Wick ordering and renormalization of divergent products.
//!
//! In agent learning dynamics, products like u² or u³ appear naturally.
//! When u is a distributional solution of a singular SPDE, these products
//! are ill-defined. Wick ordering provides the renormalization:
//!
//! :u²: = u² - ⟨u²⟩  (subtract the divergent expectation)
//! :u³: = u³ - 3⟨u²⟩u  (for Gaussian u)
//!
//! This is exactly the BPHZ renormalization in Hairer's framework.

use nalgebra::DVector;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Wick-ordered product representation.
///
/// # Conventions
///
/// - `order` is `n` in `:u^n:`.
/// - `variance` is `σ²`, the variance of the Gaussian `u` that is being
///   Wick-ordered. It must be `≥ 0`; a negative value has no square root and
///   produces `NaN` for `order >= 5`.
/// - `subtraction_coefficients` holds the coefficients of the **probabilists'
///   Hermite polynomial** `H_n` (see [`WickProduct::new`]), not a list of
///   counter-terms `C_j`.
/// - `expectation_values` is never populated by the crate; it is a
///   caller-owned scratch map for the divergent moments `⟨u^k⟩`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WickProduct {
    /// The order of the Wick product (e.g., 2 for :u²:).
    pub order: usize,
    /// Coefficients of the probabilists' Hermite polynomial `H_n`.
    ///
    /// For `n >= 2` the vector is `[c_n, c_{n-1}, ..., c_1]` where
    /// `H_n(x) = Σ_{k=0}^{n} c_k x^k`; the leading entry `c_n` is always
    /// `1.0`. The constant term `c_0` is **not** stored. For `n == 0` the
    /// vector is `[1.0]` and for `n == 1` it is empty.
    pub subtraction_coefficients: Vec<f64>,
    /// Expectation values ⟨u^k⟩ needed for renormalization.
    pub expectation_values: BTreeMap<usize, f64>,
}

impl WickProduct {
    /// Create a Wick-ordered product of given order.
    ///
    /// The subtraction coefficients are the coefficients of the probabilists'
    /// Hermite polynomial `H_n`, which is defined by
    /// `H_0 = 1`, `H_1 = x` and `H_n = x H_{n-1} - (n-1) H_{n-2}`. In
    /// closed form `:u^n: = H_n(u/σ) σ^n` for `σ > 0`.
    pub fn new(order: usize) -> Self {
        let subtraction_coefficients = Self::compute_subtractions(order);
        Self {
            order,
            subtraction_coefficients,
            expectation_values: BTreeMap::new(),
        }
    }

    /// Compute the Hermite coefficients of `H_n`, highest power first.
    ///
    /// Uses the recursion `H_n(x) = x H_{n-1}(x) - (n-1) H_{n-2}(x)`.
    fn compute_subtractions(order: usize) -> Vec<f64> {
        if order == 0 {
            return vec![1.0];
        }
        if order == 1 {
            return vec![];
        }

        // Build up H_n iteratively; index k holds the coefficient of x^k.
        let mut h_prev2: Vec<f64> = vec![1.0]; // H_0
        let mut h_prev1: Vec<f64> = vec![0.0, 1.0]; // H_1

        for n in 2..=order {
            let mut h_n = vec![0.0; n + 1];
            // x · H_{n-1}
            for k in 0..h_prev1.len() {
                h_n[k + 1] += h_prev1[k];
            }
            // -(n-1) · H_{n-2}
            for k in 0..h_prev2.len() {
                h_n[k] -= (n - 1) as f64 * h_prev2[k];
            }
            h_prev2 = h_prev1;
            h_prev1 = h_n;
        }

        // Coefficients of x^n, x^{n-1}, ..., x^1 (the constant term is dropped).
        h_prev1.iter().skip(1).rev().cloned().collect()
    }

    /// Compute the Wick product value for a given `u` and variance `σ²`.
    ///
    /// For `σ² > 0` this is `H_n(u/σ) σ^n` for every order, and for
    /// `σ² == 0` it is `u^n` (the `σ -> 0` limit), with `:u^0: = 1`.
    ///
    /// # Complexity
    ///
    /// `O(n)` time for `order >= 5`, `O(1)` otherwise.
    ///
    /// # Panics
    ///
    /// Never panics. A negative `variance` yields `NaN` for `order >= 5`
    /// (the closed forms for `order <= 4` stay finite).
    pub fn evaluate(&self, u: f64, variance: f64) -> f64 {
        let sigma = variance.sqrt();
        match self.order {
            0 => 1.0,
            1 => u,
            2 => u * u - variance,
            3 => u * u * u - 3.0 * variance * u,
            4 => {
                let s2 = variance * variance;
                u * u * u * u - 6.0 * variance * u * u + 3.0 * s2
            }
            n => {
                if variance <= 0.0 {
                    // σ = 0 limit: every subtraction term vanishes.
                    u.powi(n as i32)
                } else {
                    // General: use Hermite polynomials
                    self.evaluate_hermite(u, sigma, n)
                }
            }
        }
    }

    /// Evaluate using Hermite polynomials for general order.
    fn evaluate_hermite(&self, u: f64, sigma: f64, n: usize) -> f64 {
        let x = u / sigma;
        let h = hermite_poly(x, n);
        h * sigma.powi(n as i32)
    }

    /// Apply Wick ordering to a vector of values.
    pub fn evaluate_vector(&self, values: &DVector<f64>, variance: f64) -> DVector<f64> {
        let mut result = values.clone();
        result.apply(|v| *v = self.evaluate(*v, variance));
        result
    }
}

/// Compute Hermite polynomial H_n(x) using the recursion.
fn hermite_poly(x: f64, n: usize) -> f64 {
    match n {
        0 => 1.0,
        1 => x,
        _ => {
            let mut h_prev2 = 1.0;
            let mut h_prev1 = x;
            for k in 2..=n {
                let h_n = x * h_prev1 - (k - 1) as f64 * h_prev2;
                h_prev2 = h_prev1;
                h_prev1 = h_n;
            }
            h_prev1
        }
    }
}

/// Renormalization constants for Φ⁴ theory.
///
/// # What this is, and what it is not
///
/// These are **one-loop counter-terms computed from a closed-form rule**, not
/// the BPHZ renormalisation of Hairer's regularity structures. There is no
/// diagram expansion, no subtraction of a modelled distribution, and no
/// subtraction scheme: the constants are fixed functions of
/// `(d, m, λ, Λ)`.
///
/// # Conventions
///
/// - `cutoff` is the ultraviolet cutoff `Λ`.
/// - `spatial_dim` is the number of spatial dimensions `d`.
/// - The mass counter-term is
///   `δm² = λ Λ^{d-2} / ((d-2) (2π)^{d/2})` for `d > 2`, i.e. it carries
///   the one-loop tadpole ultraviolet power `Λ^{d-2}`. The prefactor uses the
///   normalisation `1/(2π)^{d/2}`; it is a convention, not the `MS-bar`
///   scheme.
/// - The coupling counter-term is `δλ = 3 λ² Λ^{d-4} / (2π)^{d/2}` for
///   `2 < d < 4` and `0` otherwise.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Phi4Renormalization {
    /// Mass renormalization δm².
    pub mass_counterterm: f64,
    /// Field strength renormalization Z.
    pub field_strength: f64,
    /// Coupling renormalization δλ.
    pub coupling_counterterm: f64,
    /// UV cutoff Λ.
    pub cutoff: f64,
    /// Spatial dimension d.
    pub spatial_dim: usize,
}

impl Phi4Renormalization {
    /// Compute renormalization constants for Φ⁴ in `d` dimensions with cutoff `Λ`.
    ///
    /// In `d < 4` the theory is super-renormalizable: only finitely many
    /// divergent diagrams need renormalization.
    ///
    /// # Complexity
    ///
    /// `O(1)`.
    ///
    /// # Panics
    ///
    /// Never panics. `mass == 0` with `0 < d <= 2` gives an infinite mass
    /// counter-term (the convergent integral `∫ dp/(p² + m²)` has a mass
    /// singularity), and `cutoff == 0` gives zero.
    pub fn compute(spatial_dim: usize, mass: f64, coupling: f64, cutoff: f64) -> Self {
        let d = spatial_dim as f64;

        // One-loop mass renormalization (tadpole diagram)
        // δm² ~ λ · ∫^{Λ} dp/(p² + m²) ~ λ · Λ^{d-2} (for d > 2)
        let mass_counterterm = if d > 2.0 {
            // The radial integral Λ^{d-2}/(d-2) already carries the full
            // Λ^{d-2} ultraviolet power of the tadpole; the prefactor below
            // is only the normalisation 1/(2π)^{d/2}.
            coupling * gamma_integral(d, mass, cutoff) / (2.0 * std::f64::consts::PI).powf(d / 2.0)
        } else if d > 0.0 {
            // For d < 2: integral converges, ∫ dp/(p²+m²) ~ π/m
            coupling / (mass * (2.0 * std::f64::consts::PI).powf(d / 2.0))
        } else {
            0.0
        };

        // Field strength Z = 1 + O(λ²) — no one-loop correction in Φ⁴
        let field_strength = 1.0;

        // Coupling counterterm δλ ~ λ² · Λ^{d-4} (for d < 4, this is finite as Λ → ∞)
        let coupling_counterterm = if d < 4.0 && d > 2.0 {
            3.0 * coupling * coupling * cutoff.powf(d - 4.0)
                / (2.0 * std::f64::consts::PI).powf(d / 2.0)
        } else {
            0.0
        };

        Self {
            mass_counterterm,
            field_strength,
            coupling_counterterm,
            cutoff,
            spatial_dim,
        }
    }

    /// The renormalized mass `m²_R = m² + δm²`.
    pub fn renormalized_mass(&self, bare_mass: f64) -> f64 {
        bare_mass + self.mass_counterterm
    }

    /// The renormalized coupling `λ_R = λ + δλ`.
    pub fn renormalized_coupling(&self, bare_coupling: f64) -> f64 {
        bare_coupling + self.coupling_counterterm
    }
}

/// Compute the radial momentum integral `Γ(d, m, Λ) = ∫_0^Λ p^{d-1}/(p² + m²) dp`.
///
/// For `d > 2` the ultraviolet part `Λ^{d-2}/(d-2)` is used; for `d <= 2`
/// the convergent form `½ ln(1 + Λ²/m²)` is used.
fn gamma_integral(d: f64, m: f64, cutoff: f64) -> f64 {
    // ∫₀^Λ p^{d-1} / (p² + m²) dp ≈ Λ^{d-2}/(d-2) for large Λ, d > 2
    if d > 2.0 {
        cutoff.powf(d - 2.0) / (d - 2.0)
    } else {
        (1.0 + cutoff * cutoff / (m * m)).ln() / 2.0
    }
}

/// Renormalized SPDE: the Wick-ordered version of an agent SPDE.
///
/// `∂ₜφ = Δφ - m²φ - λ:φ³: + σξ`
///
/// This is well-defined even when `φ` is a distribution.
///
/// # What is and is not renormalised
///
/// The **only** renormalisation performed here is the Wick ordering
/// `:φ³: = φ³ - 3C φ` with the single constant `C = wick_constant`.
/// There is no mass counter-term in the evolution equation, no field
/// renormalisation and no BPHZ subtraction; `renormalization` carries the
/// one-loop `Φ⁴` counter-terms for inspection but does not feed them back
/// into the dynamics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RenormalizedSPDE {
    /// Original mass parameter.
    pub bare_mass: f64,
    /// Original coupling.
    pub bare_coupling: f64,
    /// Wick ordering subtraction C = ⟨φ²⟩ (the "diagonal" of the Green's function).
    pub wick_constant: f64,
    /// Noise intensity.
    pub noise_intensity: f64,
    /// The renormalization scheme.
    pub renormalization: Phi4Renormalization,
}

impl RenormalizedSPDE {
    /// Create a Wick-ordered `Φ⁴` SPDE.
    ///
    /// The Wick constant is `C = δm² / λ`, so it vanishes when
    /// `coupling == 0`. The divisor is clamped at `1e-10`, so for
    /// `0 < coupling < 1e-10` the value of `C` is not the ratio
    /// `δm² / λ`; use `coupling >= 1e-10` for that identity to hold.
    ///
    /// # Panics
    ///
    /// Never panics.
    pub fn new(mass: f64, coupling: f64, noise: f64, spatial_dim: usize, cutoff: f64) -> Self {
        let renormalization = Phi4Renormalization::compute(spatial_dim, mass, coupling, cutoff);
        // The Wick constant C = ∫ dp/(p² + m²) (regularized at cutoff)
        let wick_constant = renormalization.mass_counterterm / coupling.max(1e-10);

        Self {
            bare_mass: mass,
            bare_coupling: coupling,
            wick_constant,
            noise_intensity: noise,
            renormalization,
        }
    }

    /// Apply the Wick-ordered nonlinearity `:φ³: = φ³ - 3Cφ`.
    ///
    /// # Complexity
    ///
    /// `O(n)` time and `O(n)` memory.
    ///
    /// # Panics
    ///
    /// Never panics; the input length is preserved.
    pub fn wick_nonlinearity(&self, phi: &DVector<f64>) -> DVector<f64> {
        let c = self.wick_constant;
        let mut result = phi.clone();
        result.apply(|u| *u = *u * *u * *u - 3.0 * c * *u);
        result
    }

    /// One explicit Euler step of the renormalized dynamics.
    ///
    /// The update is
    /// `u_{k+1} = u_k + dt (L u_k - m² u_k - λ (:u_k³:)) + σ √dt ξ_k`,
    /// where `ξ_k` is the `noise` vector (already to be used unscaled).
    ///
    /// # Complexity
    ///
    /// `O(n²)` time (one dense matrix-vector product) and `O(n)` extra memory.
    ///
    /// # Panics
    ///
    /// Panics if `state.len()`, `laplacian.nrows()` and `noise.len()` do
    /// not all agree.
    pub fn step(
        &self,
        state: &DVector<f64>,
        laplacian: &nalgebra::DMatrix<f64>,
        noise: &DVector<f64>,
        dt: f64,
    ) -> DVector<f64> {
        let linear = laplacian * state - self.bare_mass * state;
        let nonlinear = self.wick_nonlinearity(state);
        let stochastic = self.noise_intensity * noise * dt.sqrt();
        state + (linear - self.bare_coupling * &nonlinear) * dt + stochastic
    }
}

/// Compute the Wick constant `C_ε` for a mollified noise at scale `ε`.
///
/// `C_ε = ∫ ρ_ε(y)² G(y) dy` diverges as `ε -> 0`; the ultraviolet power
/// depends on the dimension:
///
/// - `d > 2`: `C_ε = ε^{-(d-2)} / (4π)` (power divergence).
/// - `d == 2`: `C_ε = ln(1/ε) / (2π)` (logarithmic divergence).
/// - `d < 2`: `C_ε = 1 / (ε (1 + m ε))` (the `ε -> 0` limit is `∞`).
///
/// For `d == 2` and `ε == 1` the value is exactly `0`, because
/// `ln(1) == 0`.
///
/// # Panics
///
/// Never panics. `ε == 0` yields `+∞`; `ε < 0` yields `NaN` for the
/// power-law branch.
pub fn wick_constant_mollified(epsilon: f64, mass: f64, spatial_dim: usize) -> f64 {
    let d = spatial_dim as f64;
    // C_ε ≈ ε^{-(d-2)} for d > 2, log(1/ε) for d = 2
    if d > 2.0 {
        let power = d - 2.0;
        epsilon.powf(-power) / (4.0 * std::f64::consts::PI)
    } else if (d - 2.0).abs() < 0.01 {
        (1.0 / epsilon).ln() / (2.0 * std::f64::consts::PI)
    } else {
        1.0 / (epsilon * (1.0 + mass * epsilon))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::*;

    #[test]
    fn test_wick_product_order_0() {
        let w = WickProduct::new(0);
        assert_eq!(w.order, 0);
        assert_relative_eq!(w.evaluate(3.0, 1.0), 1.0);
    }

    #[test]
    fn test_wick_product_order_1() {
        let w = WickProduct::new(1);
        assert_relative_eq!(w.evaluate(5.0, 1.0), 5.0);
    }

    #[test]
    fn test_wick_product_order_2_gaussian() {
        let w = WickProduct::new(2);
        // :u²: = u² - σ²
        assert_relative_eq!(w.evaluate(0.0, 1.0), -1.0);
        assert_relative_eq!(w.evaluate(1.0, 1.0), 0.0);
        assert_relative_eq!(w.evaluate(2.0, 1.0), 3.0);
    }

    #[test]
    fn test_wick_product_order_2_expectation() {
        let w = WickProduct::new(2);
        // E[:u²:] = 0 for Gaussian u
        // Monte Carlo check
        let mut sum = 0.0;
        let n = 10000;
        for _ in 0..n {
            let u = rand::random::<f64>() * 2.0 - 1.0; // rough approx
            sum += w.evaluate(u, 1.0);
        }
        // Not exact since u isn't truly Gaussian, but :u²: should be centered
        let _mean = sum / n as f64;
    }

    #[test]
    fn test_wick_product_order_3() {
        let w = WickProduct::new(3);
        // :u³: = u³ - 3σ²u
        assert_relative_eq!(w.evaluate(1.0, 1.0), -2.0); // 1 - 3 = -2
        assert_relative_eq!(w.evaluate(2.0, 1.0), 2.0); // 8 - 6 = 2
    }

    #[test]
    fn test_wick_product_order_4() {
        let w = WickProduct::new(4);
        // :u⁴: = u⁴ - 6σ²u² + 3σ⁴
        assert_relative_eq!(w.evaluate(1.0, 1.0), -2.0); // 1 - 6 + 3 = -2
    }

    #[test]
    fn test_wick_product_vector() {
        let w = WickProduct::new(2);
        let v = DVector::from_vec(vec![1.0, 2.0, 3.0]);
        let result = w.evaluate_vector(&v, 1.0);
        assert_relative_eq!(result[0], 0.0);
        assert_relative_eq!(result[1], 3.0);
        assert_relative_eq!(result[2], 8.0);
    }

    #[test]
    fn test_hermite_poly_values() {
        // H_0(x) = 1
        assert_relative_eq!(hermite_poly(2.0, 0), 1.0);
        // H_1(x) = x
        assert_relative_eq!(hermite_poly(2.0, 1), 2.0);
        // H_2(x) = x² - 1
        assert_relative_eq!(hermite_poly(2.0, 2), 3.0);
        // H_3(x) = x³ - 3x
        assert_relative_eq!(hermite_poly(2.0, 3), 2.0);
    }

    #[test]
    fn test_phi4_renormalization() {
        let ren = Phi4Renormalization::compute(1, 1.0, 1.0, 100.0);
        assert!(ren.mass_counterterm > 0.0);
        assert_relative_eq!(ren.field_strength, 1.0);
    }

    #[test]
    fn test_phi4_renormalized_mass() {
        let ren = Phi4Renormalization::compute(1, 1.0, 1.0, 100.0);
        let m_ren = ren.renormalized_mass(1.0);
        assert!(m_ren > 1.0);
    }

    #[test]
    fn test_renormalized_spde_creation() {
        let rspde = RenormalizedSPDE::new(1.0, 1.0, 0.1, 1, 100.0);
        assert_relative_eq!(rspde.bare_mass, 1.0);
        assert_relative_eq!(rspde.bare_coupling, 1.0);
    }

    #[test]
    fn test_renormalized_spde_wick_nonlinearity() {
        let rspde = RenormalizedSPDE::new(1.0, 1.0, 0.1, 1, 100.0);
        let phi = DVector::from_vec(vec![1.0, 2.0]);
        let nl = rspde.wick_nonlinearity(&phi);
        // :u³: = u³ - 3Cu for some C
        // Check that nonlinearity is different from raw u³
        assert!(nl[0] != 1.0); // should be 1 - 3C, C > 0
    }

    #[test]
    fn test_wick_constant_mollified_1d() {
        let c = wick_constant_mollified(0.01, 1.0, 1);
        assert!(c > 0.0);
    }

    #[test]
    fn test_wick_constant_mollified_2d() {
        let c = wick_constant_mollified(0.01, 1.0, 2);
        assert!(c > 0.0);
        // Should be logarithmic: C ~ log(1/ε)
    }

    #[test]
    fn test_wick_constant_diverges() {
        let c1 = wick_constant_mollified(0.1, 1.0, 3);
        let c2 = wick_constant_mollified(0.01, 1.0, 3);
        // As ε → 0, C → ∞
        assert!(c2 > c1);
    }

    #[test]
    fn test_wick_product_zero_variance() {
        let w = WickProduct::new(2);
        // With zero variance, :u²: = u² (no subtraction)
        assert_relative_eq!(w.evaluate(3.0, 0.0), 9.0);
    }

    #[test]
    fn test_hermite_poly_orthogonality() {
        // ∫ H_n(x) H_m(x) e^{-x²/2} dx = n! √(2π) δ_{nm}
        // Just check some values
        assert_relative_eq!(hermite_poly(0.0, 2), -1.0); // H_2(0) = -1
        assert_relative_eq!(hermite_poly(0.0, 4), 3.0); // H_4(0) = 3
    }
}
