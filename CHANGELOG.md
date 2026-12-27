# Changelog

All notable changes to `lau-singular-spde` are recorded here. The format follows
Keep a Changelog; the crate follows semantic versioning.

## 0.1.2 - 2026-12-27

Textbook README, doctested examples, and five correctness fixes.

The release was first prepared as 0.1.1. The registry rejected that upload
because the keyword `regularity-structures` is 21 characters long and crates.io
limits a keyword to fewer than 20, so 0.1.1 was never published. The keyword is
now `regularity`, the keyword the published 0.1.0 already carried, and the
version number was moved to 0.1.2. No library behaviour changed between the
two attempts.

### Fixed

- The one-loop mass counter-term of `Phi4Renormalization::compute` carried the
  ultraviolet power `Lambda^(2(D-2))` instead of the tadpole power
  `Lambda^(D-2)`, because the factor was counted twice. The corrected power is
  pinned by `theorem_phi4_counterterm_scaling_and_support`.
- `FixedPoint::gaussian(d)` panicked with an integer underflow for `d > 4`, and
  `FixedPoint::kpz(d)` for `d > 2`. Both now compute in `f64`.
- `discrete_laplacian` did not annihilate constant vectors on the degenerate
  grids `n = 1` and `n = 2`: the two periodic neighbours were assigned instead
  of added, so the operator was not the periodic centred-difference operator
  there. It now is, on every grid.
- `WickProduct::evaluate` returned `NaN` for orders five and above at zero
  variance, because it divided by `sigma = 0`. It now returns the `sigma -> 0`
  limit `u^n`, as the closed forms of orders two to four already did.
- `rescale` panicked with an integer underflow on an empty input vector. It
  now returns a zero vector of the requested length.

### Added

- `WhiteNoise::try_new` and `WhiteNoise::from_seeded`, with the new error type
  `NoiseError`, so a negative, `NaN` or infinite intensity can be refused
  instead of panicking, and so noise can be made reproducible.
- `solve_spde_seeded`, `Model::build_seeded` and `simulate_seeded` for the three
  dynamics classes: reproducible trajectories with a fixed seed.
- A textbook README that states the mathematics with definitions first, labels
  every claim as proved exhaustively, tested on a sweep, measured, or
  heuristic, and is compiled and run as a doctest.
- `CONTRACT.md`, `docs/PROVING-GROUND.md`, `examples/basic.rs`,
  `examples/contract_example.rs`, `examples/proving_ground.rs` and
  `tests/textbook_invariants.rs` (47 tests pinning the theorems of the README).
- Rustdoc on every public item, with the panics, errors and complexity of each
  function documented.

### Changed

- The unused dependencies `serde_json` and `thiserror` were removed.
- `WickProduct::subtraction_coefficients` is documented for what it is: the
  coefficients of the probabilists' Hermite polynomial, highest power first.
- The empirical Holder function is documented as a roughness proxy; it is not a
  Holder exponent estimator.
