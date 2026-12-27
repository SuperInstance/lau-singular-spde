//! Universal agent learning classes.
//!
//! Agent learning dynamics fall into universality classes analogous to
//! well-known SPDEs. The key insight: different agent architectures can
//! exhibit the SAME large-scale behavior (same fixed point of RG flow).
//!
//! | Class | SPDE | Agent Behavior | Singularity |
//! |-------|------|----------------|-------------|
//! | KPZ | ∂ₜh = ν∇²h + λ(∇h)² + ξ | Growth/competition | Singular in d≥1 |
//! | Allen-Cahn | ∂ₜφ = Δφ + φ - φ³ + ξ | Phase transition | Singular in d≥2 |
//! | Φ⁴ | ∂ₜφ = Δφ - m²φ - λ:φ³: + ξ | Critical learning | Singular in d≥1 |

use crate::rg::{BetaFunction, FixedPoint};
use crate::spde::{
    energy_functional, solve_spde, solve_spde_seeded, AgentSPDE, NonlinearityType, SingularityClass,
};
use crate::wick::WickProduct;
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

/// Universal learning class for agent dynamics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum UniversalClass {
    /// KPZ: height function growth with competition.
    /// ∂ₜh = ν∇²h + λ(∇h)² + ξ
    KPZ,
    /// Allen-Cahn: bistable phase transitions.
    /// ∂ₜφ = Δφ + φ - φ³ + ξ
    AllenCahn,
    /// Φ⁴: critical point with scaling behavior.
    /// ∂ₜφ = Δφ - m²φ - λ:φ³: + ξ
    Phi4,
    /// Linear diffusion: trivial (Gaussian) fixed point.
    /// ∂ₜu = Δu - m²u + ξ
    Diffusive,
    /// Mean-field: all agents see the same average.
    MeanField,
}

impl std::fmt::Display for UniversalClass {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            UniversalClass::KPZ => write!(f, "KPZ (Growth)"),
            UniversalClass::AllenCahn => write!(f, "Allen-Cahn (Phase Transition)"),
            UniversalClass::Phi4 => write!(f, "Φ⁴ (Critical)"),
            UniversalClass::Diffusive => write!(f, "Diffusive (Gaussian)"),
            UniversalClass::MeanField => write!(f, "Mean-Field"),
        }
    }
}

/// KPZ equation for agent learning.
///
/// Models competitive learning where agents compete for resources.
/// The "height" h(x,t) represents accumulated knowledge/advantage.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KPZDynamics {
    /// Diffusion coefficient ν.
    pub viscosity: f64,
    /// Nonlinearity strength λ.
    pub coupling: f64,
    /// Noise intensity.
    pub noise: f64,
    /// Spatial dimension.
    pub spatial_dim: usize,
}

impl KPZDynamics {
    /// KPZ dynamics with viscosity, coupling, noise intensity and dimension.
    pub fn new(viscosity: f64, coupling: f64, noise: f64, spatial_dim: usize) -> Self {
        Self {
            viscosity,
            coupling,
            noise,
            spatial_dim,
        }
    }

    /// The singularity class of the KPZ equation.
    ///
    /// Always [SingularityClass::Singular] for `spatial_dim >= 1`, because
    /// the term `(grad u)^2` is ill-defined for a distribution-valued `u`;
    /// [SingularityClass::Regular] only for `spatial_dim == 0`.
    pub fn singularity(&self) -> SingularityClass {
        // KPZ is singular in d ≥ 1 because (∇h)² is ill-defined
        if self.spatial_dim >= 1 {
            SingularityClass::Singular
        } else {
            SingularityClass::Regular
        }
    }

    /// The SPDE representation.
    ///
    /// The diffusion matrix is `viscosity * I`; it is carried by the
    /// returned structure but the solver always uses the unit Laplacian
    /// built by `discrete_laplacian`, so the viscosity does not scale the
    /// dynamics.
    pub fn to_spde(&self, grid_size: usize) -> AgentSPDE {
        AgentSPDE {
            dimension: grid_size,
            spatial_dim: self.spatial_dim,
            diffusion: self.viscosity * DMatrix::identity(grid_size, grid_size),
            nonlinearity: NonlinearityType::GradientSquared,
            noise_intensity: self.noise,
            mass: 0.0,
            coupling: self.coupling,
        }
    }

    /// The growth exponent of the KPZ height fluctuations.
    ///
    /// The values are the literature constants of the KPZ universality
    /// class, not anything computed here:
    ///
    /// - `1` dimension: `1/3` exactly.
    /// - `2` dimensions: `0.24`, the two-dimensional KPZ exponent
    ///   (Takeuchi, Kimura & Sano 1999).
    /// - `3` or more dimensions: `0.0`, the roughening transition, where
    ///   the height is no longer a random walk.
    pub fn scaling_exponent(&self) -> f64 {
        match self.spatial_dim {
            1 => 1.0 / 3.0,
            2 => 0.24, // approximate
            _ => 0.0,  // roughening transition at d=2
        }
    }

    /// The mean and variance of the Tracy-Widom GUE distribution.
    ///
    /// The returned pair is `(-1.7711, 0.8132)`, the tabulated first two
    /// moments of the GUE Tracy-Widom law that describes the one-dimensional
    /// KPZ height fluctuations (Tracy & Widom 1994; Forrester, Its & McCoy
    /// 1993). It does not depend on the parameters of this struct.
    pub fn fluctuation_distribution(&self) -> (f64, f64) {
        // (mean, variance) of Tracy-Widom GUE
        (-1.7711, 0.8132)
    }

    /// Simulate KPZ dynamics and return the height-field trajectory.
    ///
    /// The trajectory has `steps + 1` entries. The noise is drawn from the
    /// thread-local RNG, so the result is not reproducible; use
    /// `simulate_seeded` for that.
    ///
    /// # Panics
    ///
    /// Never panics: the initial state has exactly `grid_size` entries.
    pub fn simulate(
        &self,
        grid_size: usize,
        domain_length: f64,
        dt: f64,
        steps: usize,
    ) -> Vec<DVector<f64>> {
        let spde = self.to_spde(grid_size);
        let initial = DVector::zeros(grid_size);
        solve_spde(&spde, &initial, grid_size, domain_length, dt, steps)
    }

    /// Reproducible version of `simulate`.
    ///
    /// All noise comes from a single seeded `StdRng`, so the trajectory is
    /// identical across runs and platforms for the same `seed`.
    pub fn simulate_seeded(
        &self,
        grid_size: usize,
        domain_length: f64,
        dt: f64,
        steps: usize,
        seed: u64,
    ) -> Vec<DVector<f64>> {
        let spde = self.to_spde(grid_size);
        let initial = DVector::zeros(grid_size);
        solve_spde_seeded(&spde, &initial, grid_size, domain_length, dt, steps, seed)
    }

    /// Compute the associated fixed point.
    pub fn fixed_point(&self) -> FixedPoint {
        FixedPoint::kpz(self.spatial_dim)
    }
}

/// Allen-Cahn equation for agent learning.
///
/// Models bistable learning dynamics: agents can be in one of two
/// stable states (e.g., "learned" vs "not learned").
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AllenCahnDynamics {
    /// Diffusion coefficient.
    pub diffusion: f64,
    /// Double-well potential strength.
    pub coupling: f64,
    /// Noise intensity.
    pub noise: f64,
    /// Spatial dimension.
    pub spatial_dim: usize,
}

impl AllenCahnDynamics {
    /// Allen-Cahn dynamics with diffusion, coupling, noise intensity and
    /// dimension.
    pub fn new(diffusion: f64, coupling: f64, noise: f64, spatial_dim: usize) -> Self {
        Self {
            diffusion,
            coupling,
            noise,
            spatial_dim,
        }
    }

    /// The singularity class of the Allen-Cahn equation.
    ///
    /// Always [SingularityClass::Singular] for `spatial_dim >= 1` (the
    /// product `u^3 * xi` is ill-defined) and
    /// [SingularityClass::Regular] for `spatial_dim == 0`.
    pub fn singularity(&self) -> SingularityClass {
        // Allen-Cahn has φ³ nonlinearity
        if self.spatial_dim >= 1 {
            SingularityClass::Singular // φ³·ξ singular in all dims ≥ 1
        } else {
            SingularityClass::Regular
        }
    }

    /// The double-well potential `V(phi) = (phi^2 - 1)^2 / 4`.
    ///
    /// The coupling and the noise do not enter the potential.
    pub fn potential(&self, phi: f64) -> f64 {
        (phi * phi - 1.0).powi(2) / 4.0
    }

    /// The gradient of the potential, `V'(phi) = phi^3 - phi`.
    pub fn potential_gradient(&self, phi: f64) -> f64 {
        phi * phi * phi - phi
    }

    /// The two minima of the double-well potential, `(-1, 1)`.
    pub fn minima(&self) -> (f64, f64) {
        (-1.0, 1.0)
    }

    /// The energy of a phase configuration.
    ///
    /// This is `energy_functional(state, -1.0, coupling, dx)`: the potential
    /// term uses `m^2 = -1`, which gives the double well `1/2 u^2 - 1/4 u^4`,
    /// not the `V(u) = (u^2 - 1)^2 / 4` returned by `potential`. The two are
    /// shifted by the constant `1/4` per unit length.
    pub fn interface_energy(&self, state: &DVector<f64>, dx: f64) -> f64 {
        energy_functional(state, -1.0, self.coupling, dx)
    }

    /// Simulate Allen-Cahn dynamics.
    ///
    /// The mass is fixed at `-1.0` (the double well) and the diffusion
    /// matrix is `diffusion * I`; the solver itself always uses the unit
    /// Laplacian, so the diffusion coefficient does not scale the dynamics.
    ///
    /// The trajectory has `steps + 1` entries. The noise is not reproducible;
    /// use `simulate_seeded` for that.
    pub fn simulate(
        &self,
        grid_size: usize,
        domain_length: f64,
        dt: f64,
        steps: usize,
    ) -> Vec<DVector<f64>> {
        let spde = AgentSPDE {
            dimension: grid_size,
            spatial_dim: self.spatial_dim,
            diffusion: self.diffusion * DMatrix::identity(grid_size, grid_size),
            nonlinearity: NonlinearityType::Cubic,
            noise_intensity: self.noise,
            mass: -1.0, // Negative mass for double-well
            coupling: self.coupling,
        };
        let initial = DVector::zeros(grid_size);
        solve_spde(&spde, &initial, grid_size, domain_length, dt, steps)
    }

    /// Reproducible version of `simulate`.
    ///
    /// All noise comes from a single seeded `StdRng`, so the trajectory is
    /// identical across runs and platforms for the same `seed`.
    pub fn simulate_seeded(
        &self,
        grid_size: usize,
        domain_length: f64,
        dt: f64,
        steps: usize,
        seed: u64,
    ) -> Vec<DVector<f64>> {
        let spde = AgentSPDE {
            dimension: grid_size,
            spatial_dim: self.spatial_dim,
            diffusion: DMatrix::identity(grid_size, grid_size),
            nonlinearity: NonlinearityType::Cubic,
            noise_intensity: self.noise,
            mass: -1.0,
            coupling: self.coupling,
        };
        let initial = DVector::zeros(grid_size);
        solve_spde_seeded(&spde, &initial, grid_size, domain_length, dt, steps, seed)
    }
}

/// Φ⁴ critical dynamics for agent learning.
///
/// At criticality (m² = m²_c), the system exhibits scale-invariant
/// correlations. Agent beliefs fluctuate at all scales simultaneously.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Phi4Dynamics {
    /// Mass parameter m² (tune to criticality).
    pub mass: f64,
    /// Coupling constant λ.
    pub coupling: f64,
    /// Noise intensity.
    pub noise: f64,
    /// Spatial dimension.
    pub spatial_dim: usize,
    /// UV cutoff for renormalization.
    pub cutoff: f64,
}

impl Phi4Dynamics {
    /// Phi4 dynamics with mass, coupling, noise intensity and dimension.
    ///
    /// The ultraviolet cutoff is fixed at `100.0`.
    pub fn new(mass: f64, coupling: f64, noise: f64, spatial_dim: usize) -> Self {
        Self {
            mass,
            coupling,
            noise,
            spatial_dim,
            cutoff: 100.0,
        }
    }

    /// Is the mass within `0.1` of the critical mass?
    ///
    /// The critical mass is taken to be `-coupling / 2`. That number is a
    /// placeholder: the true critical mass is set by the renormalised
    /// coupling and the cutoff and is not computed here.
    pub fn is_critical(&self) -> bool {
        // Critical mass m²_c ≈ -λC where C is the Wick constant
        // Simplified: critical when m² ≈ some negative value
        let critical_mass = -self.coupling * 0.5; // approximate
        (self.mass - critical_mass).abs() < 0.1
    }

    /// The Wick-ordered cubic nonlinearity `:phi^3: = phi^3 - 3 variance phi`.
    ///
    /// The variance is supplied by the caller; it is not the Wick constant
    /// computed by `RenormalizedSPDE`.
    pub fn wick_ordered_nonlinearity(&self, phi: &DVector<f64>, variance: f64) -> DVector<f64> {
        let wick = WickProduct::new(3);
        wick.evaluate_vector(phi, variance)
    }

    /// The correlation length `xi = 1 / |m^2 - m^2_c|^nu`.
    ///
    /// The critical mass is the placeholder `-coupling / 2` and the exponent
    /// is `nu = 1 / max(4 - d, 0.01)`. Neither is the epsilon-expansion
    /// value of the Ising exponents; treat the result as a scaling
    /// placeholder. At `|m^2 - m^2_c| < 1e-10` the result is
    /// `f64::INFINITY`.
    pub fn correlation_length(&self) -> f64 {
        let m_c = -self.coupling * 0.5;
        let delta_m = (self.mass - m_c).abs();
        if delta_m < 1e-10 {
            f64::INFINITY
        } else {
            let nu = 1.0 / (4.0 - self.spatial_dim as f64).max(0.01);
            1.0 / delta_m.powf(nu)
        }
    }

    /// The associated RG fixed point.
    ///
    /// The Wilson-Fisher fixed point for `d < 4` (with `epsilon = 4 - d`) and
    /// the Gaussian fixed point for `d >= 4`.
    pub fn fixed_point(&self) -> FixedPoint {
        if self.spatial_dim < 4 {
            let epsilon = 4.0 - self.spatial_dim as f64;
            FixedPoint::wilson_fisher(epsilon)
        } else {
            FixedPoint::gaussian(self.spatial_dim)
        }
    }

    /// The beta function of the super-renormalisable Phi4 flow.
    ///
    /// The one-loop coefficient is `3 / (16 pi^2)`.
    pub fn beta_function(&self) -> BetaFunction {
        BetaFunction::Phi4SuperRenorm {
            dim: self.spatial_dim,
            coefficient: 3.0 / (16.0 * std::f64::consts::PI.powi(2)),
        }
    }

    /// Simulate Phi4 dynamics.
    ///
    /// The trajectory has `steps + 1` entries. The noise is not reproducible;
    /// use `simulate_seeded` for that.
    pub fn simulate(
        &self,
        grid_size: usize,
        domain_length: f64,
        dt: f64,
        steps: usize,
    ) -> Vec<DVector<f64>> {
        let spde = AgentSPDE {
            dimension: grid_size,
            spatial_dim: self.spatial_dim,
            diffusion: DMatrix::identity(grid_size, grid_size),
            nonlinearity: NonlinearityType::Cubic,
            noise_intensity: self.noise,
            mass: self.mass,
            coupling: self.coupling,
        };
        let initial = DVector::zeros(grid_size);
        solve_spde(&spde, &initial, grid_size, domain_length, dt, steps)
    }

    /// Reproducible version of `simulate`.
    ///
    /// All noise comes from a single seeded `StdRng`, so the trajectory is
    /// identical across runs and platforms for the same `seed`.
    pub fn simulate_seeded(
        &self,
        grid_size: usize,
        domain_length: f64,
        dt: f64,
        steps: usize,
        seed: u64,
    ) -> Vec<DVector<f64>> {
        let spde = AgentSPDE {
            dimension: grid_size,
            spatial_dim: self.spatial_dim,
            diffusion: DMatrix::identity(grid_size, grid_size),
            nonlinearity: NonlinearityType::Cubic,
            noise_intensity: self.noise,
            mass: self.mass,
            coupling: self.coupling,
        };
        let initial = DVector::zeros(grid_size);
        solve_spde_seeded(&spde, &initial, grid_size, domain_length, dt, steps, seed)
    }
}

/// Classify an agent SPDE into its universal class.
///
/// The rule is a lookup on the nonlinearity type, with one extra test for
/// the cubic case (negative mass means the double well, i.e. Allen-Cahn).
///
/// # Complexity
///
/// O(1).
pub fn classify_universal(spde: &AgentSPDE) -> UniversalClass {
    match spde.nonlinearity {
        NonlinearityType::Linear => UniversalClass::Diffusive,
        NonlinearityType::GradientSquared => UniversalClass::KPZ,
        NonlinearityType::Quadratic => {
            // Quadratic with gradient structure → KPZ
            // Quadratic without gradient → could be Φ⁴-like
            UniversalClass::KPZ
        }
        NonlinearityType::Cubic => {
            if spde.mass < 0.0 {
                // Negative mass → double-well → Allen-Cahn
                UniversalClass::AllenCahn
            } else {
                // Positive mass → Φ⁴ critical
                UniversalClass::Phi4
            }
        }
        NonlinearityType::Polynomial(deg) => {
            if deg <= 2 {
                UniversalClass::KPZ
            } else {
                UniversalClass::Phi4
            }
        }
    }
}

/// Get the characteristic exponents for a universal class.
///
/// # What these numbers are
///
/// They are the *formulas implemented in this crate*, not exponents computed
/// from a renormalisation group. Read them as follows:
///
/// - `KPZ`: the one-dimensional values `z = 3/2`, `alpha = 1/2`, `nu = 1`.
///   They do **not** depend on `spatial_dim`.
/// - `AllenCahn`: `z = 2`, `alpha = 0`, `nu = 1 / max(4 - d, 0.01)`.
/// - `Phi4`: `z = 2 - 0.026 epsilon`, `alpha = (2 - epsilon) / 2`,
///   `nu = 1 / max(epsilon, 0.01)` with `epsilon = max(4 - d, 0)`.
///   The constant `0.026` is hard-coded and is not derived here; the
///   epsilon-expansion value of the correlation-length exponent of the
///   Ising class is `nu = 1/2 + epsilon/12 + O(epsilon^2)`, which this
///   formula does not reproduce.
/// - `Diffusive` and `MeanField`: `z = 2`, `alpha = 1`, `nu = 1/2`.
///
/// # Complexity
///
/// O(1).
pub fn critical_exponents(class: UniversalClass, spatial_dim: usize) -> CriticalExponents {
    match class {
        UniversalClass::KPZ => CriticalExponents {
            dynamic: 1.5,     // z = 3/2 in 1d KPZ
            roughness: 0.5,   // α = 1/2 in 1d KPZ
            correlation: 1.0, // ν = 1
            class_name: class,
            spatial_dim,
        },
        UniversalClass::AllenCahn => CriticalExponents {
            dynamic: 2.0,   // z = 2 (diffusive)
            roughness: 0.0, // Sharp interfaces
            correlation: 1.0 / (4.0 - spatial_dim as f64).max(0.01),
            class_name: class,
            spatial_dim,
        },
        UniversalClass::Phi4 => {
            let epsilon = (4.0 - spatial_dim as f64).max(0.0);
            CriticalExponents {
                dynamic: 2.0 - epsilon * 0.026, // η correction
                roughness: (2.0 - epsilon) * 0.5,
                correlation: 1.0 / epsilon.max(0.01),
                class_name: class,
                spatial_dim,
            }
        }
        UniversalClass::Diffusive => CriticalExponents {
            dynamic: 2.0,
            roughness: 1.0,
            correlation: 0.5,
            class_name: class,
            spatial_dim,
        },
        UniversalClass::MeanField => CriticalExponents {
            dynamic: 2.0,
            roughness: 1.0,
            correlation: 0.5,
            class_name: class,
            spatial_dim,
        },
    }
}

/// Critical exponents for a universal class.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CriticalExponents {
    /// Dynamic exponent z: time scales as length^z.
    pub dynamic: f64,
    /// Roughness exponent α: fluctuations scale as length^α.
    pub roughness: f64,
    /// Correlation length exponent ν.
    pub correlation: f64,
    /// The universal class.
    pub class_name: UniversalClass,
    /// Spatial dimension.
    pub spatial_dim: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::*;

    #[test]
    fn test_universal_class_display() {
        assert!(format!("{}", UniversalClass::KPZ).contains("KPZ"));
        assert!(format!("{}", UniversalClass::AllenCahn).contains("Phase"));
        assert!(format!("{}", UniversalClass::Phi4).contains("Critical"));
    }

    #[test]
    fn test_kpz_singularity() {
        let kpz = KPZDynamics::new(1.0, 1.0, 1.0, 1);
        assert_eq!(kpz.singularity(), SingularityClass::Singular);
    }

    #[test]
    fn test_kpz_scaling_exponent_1d() {
        let kpz = KPZDynamics::new(1.0, 1.0, 1.0, 1);
        assert_relative_eq!(kpz.scaling_exponent(), 1.0 / 3.0);
    }

    #[test]
    fn test_kpz_to_spde() {
        let kpz = KPZDynamics::new(1.0, 0.5, 0.1, 1);
        let spde = kpz.to_spde(10);
        assert_eq!(spde.nonlinearity, NonlinearityType::GradientSquared);
        assert_relative_eq!(spde.noise_intensity, 0.1);
    }

    #[test]
    fn test_kpz_fluctuation_distribution() {
        let kpz = KPZDynamics::new(1.0, 1.0, 1.0, 1);
        let (mean, var) = kpz.fluctuation_distribution();
        assert!(mean < 0.0);
        assert!(var > 0.0);
    }

    #[test]
    fn test_kpz_simulate() {
        let kpz = KPZDynamics::new(1.0, 0.1, 0.1, 1);
        let traj = kpz.simulate(20, 1.0, 0.001, 10);
        assert_eq!(traj.len(), 11);
        assert_eq!(traj[0].len(), 20);
    }

    #[test]
    fn test_allen_cahn_singularity() {
        let ac = AllenCahnDynamics::new(1.0, 1.0, 0.1, 2);
        assert_eq!(ac.singularity(), SingularityClass::Singular);
    }

    #[test]
    fn test_allen_cahn_potential() {
        let ac = AllenCahnDynamics::new(1.0, 1.0, 0.1, 1);
        assert_relative_eq!(ac.potential(0.0), 0.25);
        assert_relative_eq!(ac.potential(1.0), 0.0);
        assert_relative_eq!(ac.potential(-1.0), 0.0);
    }

    #[test]
    fn test_allen_cahn_minima() {
        let ac = AllenCahnDynamics::new(1.0, 1.0, 0.1, 1);
        let (m1, m2) = ac.minima();
        assert_relative_eq!(m1, -1.0);
        assert_relative_eq!(m2, 1.0);
    }

    #[test]
    fn test_allen_cahn_gradient() {
        let ac = AllenCahnDynamics::new(1.0, 1.0, 0.1, 1);
        // V'(φ) = φ³ - φ = 0 at φ = 0, ±1
        assert_relative_eq!(ac.potential_gradient(0.0), 0.0);
        assert_relative_eq!(ac.potential_gradient(1.0), 0.0);
        assert_relative_eq!(ac.potential_gradient(-1.0), 0.0);
    }

    #[test]
    fn test_phi4_criticality() {
        let phi4 = Phi4Dynamics::new(-0.5, 1.0, 0.1, 1);
        // m_c ≈ -λ * 0.5 = -0.5, so this should be near critical
        assert!(phi4.is_critical());
    }

    #[test]
    fn test_phi4_not_critical() {
        let phi4 = Phi4Dynamics::new(5.0, 1.0, 0.1, 1);
        assert!(!phi4.is_critical());
    }

    #[test]
    fn test_phi4_correlation_length() {
        let phi4 = Phi4Dynamics::new(5.0, 1.0, 0.1, 1);
        let xi = phi4.correlation_length();
        assert!(xi.is_finite());
        assert!(xi > 0.0);
    }

    #[test]
    fn test_phi4_correlation_length_critical() {
        let phi4 = Phi4Dynamics::new(-0.5, 1.0, 0.1, 1);
        let xi = phi4.correlation_length();
        // At criticality, correlation length diverges
        assert!(xi > 10.0 || xi.is_infinite());
    }

    #[test]
    fn test_phi4_fixed_point() {
        let phi4 = Phi4Dynamics::new(1.0, 1.0, 0.1, 3);
        let fp = phi4.fixed_point();
        assert!(fp.couplings.coupling > 0.0); // Wilson-Fisher
    }

    #[test]
    fn test_classify_universal_linear() {
        let spde = AgentSPDE {
            dimension: 1,
            spatial_dim: 1,
            diffusion: DMatrix::identity(1, 1),
            nonlinearity: NonlinearityType::Linear,
            noise_intensity: 1.0,
            mass: 1.0,
            coupling: 0.0,
        };
        assert_eq!(classify_universal(&spde), UniversalClass::Diffusive);
    }

    #[test]
    fn test_classify_universal_kpz() {
        let spde = AgentSPDE {
            dimension: 1,
            spatial_dim: 1,
            diffusion: DMatrix::identity(1, 1),
            nonlinearity: NonlinearityType::GradientSquared,
            noise_intensity: 1.0,
            mass: 1.0,
            coupling: 1.0,
        };
        assert_eq!(classify_universal(&spde), UniversalClass::KPZ);
    }

    #[test]
    fn test_classify_universal_allen_cahn() {
        let spde = AgentSPDE {
            dimension: 1,
            spatial_dim: 1,
            diffusion: DMatrix::identity(1, 1),
            nonlinearity: NonlinearityType::Cubic,
            noise_intensity: 1.0,
            mass: -1.0,
            coupling: 1.0,
        };
        assert_eq!(classify_universal(&spde), UniversalClass::AllenCahn);
    }

    #[test]
    fn test_classify_universal_phi4() {
        let spde = AgentSPDE {
            dimension: 1,
            spatial_dim: 1,
            diffusion: DMatrix::identity(1, 1),
            nonlinearity: NonlinearityType::Cubic,
            noise_intensity: 1.0,
            mass: 1.0,
            coupling: 1.0,
        };
        assert_eq!(classify_universal(&spde), UniversalClass::Phi4);
    }

    #[test]
    fn test_critical_exponents_kpz() {
        let ce = critical_exponents(UniversalClass::KPZ, 1);
        assert_relative_eq!(ce.dynamic, 1.5);
    }

    #[test]
    fn test_critical_exponents_phi4() {
        let ce = critical_exponents(UniversalClass::Phi4, 3);
        assert!(ce.correlation > 0.0);
    }

    #[test]
    fn test_kpz_fixed_point() {
        let kpz = KPZDynamics::new(1.0, 1.0, 1.0, 1);
        let fp = kpz.fixed_point();
        assert_eq!(fp.name, "KPZ");
    }
}
