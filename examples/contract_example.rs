// The five-line example from CONTRACT.md. `cargo test` compiles this file,
// which is what makes the contract's example a checked claim.
use lau_singular_spde::spde::{
    classify_singularity, AgentSPDE, NonlinearityType, SingularityClass,
};
use lau_singular_spde::wick::WickProduct;
use nalgebra::DMatrix;

fn main() {
    let spde = AgentSPDE {
        dimension: 64,
        spatial_dim: 1,
        diffusion: DMatrix::identity(64, 64),
        nonlinearity: NonlinearityType::Cubic,
        noise_intensity: 0.5,
        mass: 1.0,
        coupling: 1.0,
    };
    assert_eq!(classify_singularity(&spde, 1), SingularityClass::Singular);
    assert_eq!(WickProduct::new(2).evaluate(0.0, 1.0), -1.0);
    println!(
        "phi4 in 1d is singular; :0^2: = {}",
        WickProduct::new(2).evaluate(0.0, 1.0)
    );
}
