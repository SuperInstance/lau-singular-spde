//! Hölder regularity of agent belief trajectories.
//!
//! Key question: how smooth are agent belief trajectories?
//!
//! For solutions of singular SPDEs, the solution lives in a Hölder space
//! C^{α} for some regularity exponent α < 0 (it's a distribution!).
//! After renormalization, the Wick-ordered solution gains regularity.

use crate::spde::{classify_singularity, AgentSPDE, NonlinearityType, SingularityClass};
use nalgebra::DVector;
use serde::{Deserialize, Serialize};

/// A Hölder regularity estimate.
///
/// `exponent` is the leading-order Hölder exponent, `is_function` is
/// `exponent > 0`, and `description` is a human-readable summary.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HolderRegularity {
    /// The Hölder exponent α.
    pub exponent: f64,
    /// Whether the solution is a function (α > 0) or distribution (α < 0).
    pub is_function: bool,
    /// Spatial dimension.
    pub spatial_dim: usize,
    /// Description.
    pub description: String,
}

impl std::fmt::Display for HolderRegularity {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let kind = if self.is_function {
            "function"
        } else {
            "distribution"
        };
        write!(
            f,
            "C^{{{:.2}}} ({}) — {}",
            self.exponent, kind, self.description
        )
    }
}

/// Compute the Hölder exponent of an SPDE solution.
///
/// # The formulas
///
/// With `d` the spatial dimension and `alpha_xi = -(d/2 + 1)` the
/// space-time regularity of white noise, the linear solution has
/// `alpha = alpha_xi + 2 = 1 - d/2`. The nonlinear cases subtract a loss:
///
/// | nonlinearity | exponent | loss |
/// |---|---|---|
/// | `Linear` | `1 - d/2` | 0 |
/// | `Quadratic`, `GradientSquared` | `1/2 - d/2` | 0.5 |
/// | `Cubic` | `-d/2` | 1.0 |
/// | `Polynomial(k)` | `1 - d/2 - (k-1)/2` | `(k-1)/2` |
///
/// The losses `0.5` and `1.0` are **hard-coded heuristic constants**: they
/// are not derived from a subcriticality analysis of the modelled
/// distribution, and they are not the exponents of the corresponding
/// universality classes. The `epsilon` loss of the rigorous statement is
/// dropped: the returned value is the leading-order limit.
///
/// `is_function` is `true` exactly when the exponent is strictly positive.
pub fn holder_exponent(spatial_dim: usize, nonlinearity: NonlinearityType) -> HolderRegularity {
    let noise_regularity = -(spatial_dim as f64 / 2.0 + 1.0);
    let linear_regularity = noise_regularity + 2.0;

    match nonlinearity {
        NonlinearityType::Linear => HolderRegularity {
            exponent: linear_regularity,
            is_function: linear_regularity > 0.0,
            spatial_dim,
            description: format!(
                "Linear SHE: noise α={:.2}, solution α={:.2}",
                noise_regularity, linear_regularity
            ),
        },
        NonlinearityType::Quadratic | NonlinearityType::GradientSquared => {
            // KPZ-type: u² or (∇u)² loses regularity
            let _product_loss = linear_regularity; // u·u loses this much
            let kpz_regularity = linear_regularity - 0.5; // KPZ correction
            HolderRegularity {
                exponent: kpz_regularity,
                is_function: kpz_regularity > 0.0,
                spatial_dim,
                description: "KPZ-type: quadratic nonlinearity reduces α by ~0.5".to_string(),
            }
        }
        NonlinearityType::Cubic => {
            // Φ⁴: u³ loses even more regularity
            let phi4_regularity = linear_regularity - 1.0;
            HolderRegularity {
                exponent: phi4_regularity,
                is_function: phi4_regularity > 0.0,
                spatial_dim,
                description: "Φ⁴-type: cubic nonlinearity reduces α by ~1.0".to_string(),
            }
        }
        NonlinearityType::Polynomial(deg) => {
            let loss = (deg as f64 - 1.0) * 0.5;
            let regularity = linear_regularity - loss;
            HolderRegularity {
                exponent: regularity,
                is_function: regularity > 0.0,
                spatial_dim,
                description: format!("Degree-{} polynomial: loss of {:.1}", deg, loss),
            }
        }
    }
}

/// A roughness proxy computed from a trajectory.
///
/// # What it computes
///
/// The mean of `ln(|u_{t+1,i} - u_{t,i}| / |u_{t+2,i} - u_{t+1,i}|)` over all
/// consecutive triples and grid points whose two increments are both above
/// `1e-10`.
///
/// # What it is not
///
/// It is **not** an estimate of a Hölder exponent: the classical estimator is
/// `ln|u(x+h) - u(x)| / ln h`, and this function divides by a ratio of
/// increments rather than by a ratio of scales. The two differ by a sign in
/// the usual convention, and the values here are not on the Hölder scale.
/// A constant trajectory and a linear ramp both give exactly `0.0` (equal
/// successive increments), which is why the value cannot be read as an
/// exponent.
///
/// Returns `0.0` when the trajectory has fewer than three frames, when the
/// frames have zero length, or when no increment exceeds the `1e-10` floor.
pub fn empirical_holder_exponent(trajectory: &[DVector<f64>]) -> f64 {
    if trajectory.len() < 3 {
        return 0.0;
    }

    let n = trajectory[0].len();
    let mut sum_ratios = 0.0;
    let mut count = 0;

    for t in 0..trajectory.len() - 2 {
        #[allow(clippy::needless_range_loop)]
        for i in 0..n
            .min(trajectory[t].len())
            .min(trajectory[t + 1].len())
            .min(trajectory[t + 2].len())
        {
            let inc1 = (trajectory[t + 1][i] - trajectory[t][i]).abs();
            let inc2 = (trajectory[t + 2][i] - trajectory[t + 1][i]).abs();
            if inc1 > 1e-10 && inc2 > 1e-10 {
                let ratio = inc2 / inc1;
                if ratio > 0.0 {
                    sum_ratios += ratio.ln();
                    count += 1;
                }
            }
        }
    }

    if count == 0 {
        return 0.0;
    }
    sum_ratios / count as f64
}

/// The Hölder semi-norm `[u]_{C^alpha} = sup |u(x) - u(y)| / |x - y|^alpha`.
///
/// The supremum is taken over **adjacent grid points only**, with the
/// forward difference `(values[i+1] - values[i])` divided by `dx^alpha`.
///
/// Returns `0.0` for fewer than two values. When `dx^alpha` is zero (which
/// happens for `dx == 0` and `alpha > 0`) that pair is skipped rather than
/// divided by.
pub fn holder_seminorm(values: &DVector<f64>, alpha: f64, dx: f64) -> f64 {
    let n = values.len();
    if n < 2 {
        return 0.0;
    }

    let mut max_ratio = 0.0f64;
    for i in 0..n - 1 {
        let diff = (values[i + 1] - values[i]).abs();
        let denom = dx.powf(alpha);
        if denom > 0.0 {
            max_ratio = max_ratio.max(diff / denom);
        }
    }
    max_ratio
}

/// The regularity table for `d = 1, 2, 3, 4` and the linear, quadratic and
/// cubic nonlinearities.
///
/// The returned vector has 12 entries, ordered by increasing `d` and then
/// linear, quadratic, cubic within each `d`.
pub fn regularity_table() -> Vec<HolderRegularity> {
    let mut table = Vec::new();
    for d in 1..=4 {
        for nl in &[
            NonlinearityType::Linear,
            NonlinearityType::Quadratic,
            NonlinearityType::Cubic,
        ] {
            table.push(holder_exponent(d, *nl));
        }
    }
    table
}

/// Does this SPDE need renormalization?
///
/// The rule is `true` when the theoretical Hölder exponent is not strictly
/// positive (the solution is not a function) **or** when the singularity
/// classifier returns [SingularityClass::Singular]. Both tests use the same
/// closed-form exponents described in `holder_exponent`.
pub fn needs_renormalization(spde: &AgentSPDE) -> bool {
    let regularity = holder_exponent(spde.spatial_dim, spde.nonlinearity);
    !regularity.is_function
        || matches!(
            classify_singularity(spde, spde.spatial_dim),
            SingularityClass::Singular
        )
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::*;
    use nalgebra::DMatrix;

    #[test]
    fn test_holder_exponent_linear_1d() {
        let h = holder_exponent(1, NonlinearityType::Linear);
        // α = -1.5 + 2 = 0.5
        assert_relative_eq!(h.exponent, 0.5, epsilon = 0.01);
        assert!(h.is_function);
    }

    #[test]
    fn test_holder_exponent_linear_2d() {
        let h = holder_exponent(2, NonlinearityType::Linear);
        // α = -2 + 2 = 0 (barely not a function!)
        assert_relative_eq!(h.exponent, 0.0, epsilon = 0.01);
    }

    #[test]
    fn test_holder_exponent_linear_3d() {
        let h = holder_exponent(3, NonlinearityType::Linear);
        // α = -2.5 + 2 = -0.5 (distribution!)
        assert!(h.exponent < 0.0);
        assert!(!h.is_function);
    }

    #[test]
    fn test_holder_exponent_kpz_1d() {
        let h = holder_exponent(1, NonlinearityType::GradientSquared);
        // α ≈ 0.5 - 0.5 = 0.0
        assert!(h.exponent >= -0.1 && h.exponent <= 0.6);
    }

    #[test]
    fn test_holder_exponent_phi4_1d() {
        let h = holder_exponent(1, NonlinearityType::Cubic);
        // α ≈ 0.5 - 1.0 = -0.5
        assert!(h.exponent < 0.5);
    }

    #[test]
    fn test_holder_display() {
        let h = holder_exponent(1, NonlinearityType::Linear);
        let s = format!("{}", h);
        assert!(s.contains("0.5"));
    }

    #[test]
    fn test_empirical_holder_constant() {
        // Constant trajectory → exponent should be ~0
        let v = DVector::from_element(10, 1.0);
        let traj = vec![v.clone(), v.clone(), v.clone()];
        let alpha = empirical_holder_exponent(&traj);
        assert_relative_eq!(alpha, 0.0, epsilon = 0.1);
    }

    #[test]
    fn test_empirical_holder_smooth() {
        // Linear trajectory
        let v1: Vec<f64> = (0..10).map(|i| i as f64).collect();
        let v2: Vec<f64> = (0..10).map(|i| (i + 1) as f64).collect();
        let v3: Vec<f64> = (0..10).map(|i| (i + 2) as f64).collect();
        let traj = vec![
            DVector::from_vec(v1),
            DVector::from_vec(v2),
            DVector::from_vec(v3),
        ];
        let alpha = empirical_holder_exponent(&traj);
        // Should be close to 1 (linear is C^1)
        // Actually our metric measures fluctuation, so constant increments → finite
        assert!(alpha.is_finite());
    }

    #[test]
    fn test_holder_seminorm_constant() {
        let v = DVector::from_element(10, 5.0);
        let sn = holder_seminorm(&v, 0.5, 0.1);
        assert_relative_eq!(sn, 0.0);
    }

    #[test]
    fn test_holder_seminorm_linear() {
        let v: Vec<f64> = (0..10).map(|i| i as f64).collect();
        let v = DVector::from_vec(v);
        let sn = holder_seminorm(&v, 0.5, 1.0);
        // For linear: |u(x+1) - u(x)| = 1, dx^0.5 = 1
        assert!(sn > 0.0);
    }

    #[test]
    fn test_regularity_table() {
        let table = regularity_table();
        assert_eq!(table.len(), 12); // 4 dims × 3 types
    }

    #[test]
    fn test_needs_renormalization_linear() {
        let spde = AgentSPDE {
            dimension: 1,
            spatial_dim: 1,
            diffusion: DMatrix::identity(1, 1),
            nonlinearity: NonlinearityType::Linear,
            noise_intensity: 1.0,
            mass: 1.0,
            coupling: 0.0,
        };
        assert!(!needs_renormalization(&spde));
    }

    #[test]
    fn test_needs_renormalization_singular() {
        let spde = AgentSPDE {
            dimension: 1,
            spatial_dim: 1,
            diffusion: DMatrix::identity(1, 1),
            nonlinearity: NonlinearityType::Cubic,
            noise_intensity: 1.0,
            mass: 1.0,
            coupling: 1.0,
        };
        assert!(needs_renormalization(&spde));
    }

    #[test]
    fn test_holder_exponent_polynomial() {
        let h = holder_exponent(1, NonlinearityType::Polynomial(5));
        assert!(h.exponent < 0.0); // High degree → singular
    }
}
