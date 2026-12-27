// The smallest useful thing this crate does: classify an equation, then
// integrate it reproducibly.
//
// Run with: cargo run --example basic
use lau_singular_spde::holders::holder_exponent;
use lau_singular_spde::spde::{
    classify_singularity, solve_spde_seeded, AgentSPDE, NonlinearityType, SingularityClass,
};
use nalgebra::{DMatrix, DVector};

fn main() {
    let spde = AgentSPDE {
        dimension: 8,
        spatial_dim: 1,
        diffusion: DMatrix::identity(8, 8),
        nonlinearity: NonlinearityType::Cubic,
        noise_intensity: 0.5,
        mass: 1.0,
        coupling: 1.0,
    };

    println!("singularity          : {}", classify_singularity(&spde, 1));
    println!(
        "holder exponent      : {}",
        holder_exponent(1, NonlinearityType::Cubic).exponent
    );

    let trajectory = solve_spde_seeded(&spde, &DVector::zeros(8), 8, 1.0, 0.01, 10, 20_261_227);
    let last = trajectory.last().expect("the trajectory is not empty");
    println!("state after 10 steps : {:.6}", last);
    assert_eq!(trajectory.len(), 11);
    assert_eq!(classify_singularity(&spde, 1), SingularityClass::Singular);
}
