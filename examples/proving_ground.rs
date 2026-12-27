// Regenerates the proving-ground numbers quoted in README.md and
// docs/PROVING-GROUND.md.
//
// Run with: cargo run --release --example proving_ground
use lau_singular_spde::spde::{solve_spde_seeded, AgentSPDE, NonlinearityType};
use lau_singular_spde::wick::WickProduct;
use nalgebra::{DMatrix, DVector};

const SEED: u64 = 20_261_227;

fn fnv1a(values: &[f64]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for v in values {
        for byte in v.to_bits().to_le_bytes() {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(0x1000_0000_01b3);
        }
    }
    hash
}

fn main() {
    // 1. The deterministic seeded trajectory.
    let spde = AgentSPDE {
        dimension: 4,
        spatial_dim: 1,
        diffusion: DMatrix::identity(4, 4),
        nonlinearity: NonlinearityType::Linear,
        noise_intensity: 0.5,
        mass: 1.0,
        coupling: 0.0,
    };
    let trajectory = solve_spde_seeded(&spde, &DVector::zeros(4), 4, 1.0, 0.01, 1, SEED);
    let last = &trajectory[1];
    let sum: f64 = last.iter().sum();
    println!("seeded trajectory : {last:?}");
    println!("sum               : {sum:.17e}");
    println!("fnv1a             : {:016x}", fnv1a(last.as_slice()));

    // 2. The seeded Wick moments, one million samples each.
    let n = 1_000_000usize;
    let noise = lau_singular_spde::spde::WhiteNoise::from_seeded(SEED, n, 1.0, 1.0)
        .expect("a positive intensity is valid");
    for order in 2..=4usize {
        let w = WickProduct::new(order);
        let mean: f64 = noise
            .values
            .iter()
            .map(|u| w.evaluate(*u, 1.0))
            .sum::<f64>()
            / n as f64;
        println!("E[:u^{order}:]      : {mean:.6e}");
    }
    println!("seed {SEED}, {n} samples per estimate");
}
