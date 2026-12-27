# Spde's Journal

## First Watch — Ensign Takes Post

**Date:** 2026-06-08

This repository has been initialized as part of the SuperInstance fleet.
- AGENT.md created
- CI workflow configured
- MIT license applied

**Status:** Operational
**Connected to fleet:** ✅
**Next duty:** Awaiting instructions.
## Second Watch — Textbook Release

**Date:** 2026-12-27

The crate was rewritten as a textbook chapter about the mathematics it
implements, and patched from 0.1.0 to 0.1.1.

- The README now states the definitions before the theorems, labels every
  claim (proved exhaustively, tested on a sweep, measured, or heuristic), and
  is compiled and run as a doctest: `cargo test --doc` executes its eight
  examples.
- `tests/textbook_invariants.rs` pins every theorem the README states (47
  tests), with the case counts or sweep ranges written into the test names
  and comments.
- Five defects were repaired: the one-loop mass counter-term carried the
  ultraviolet power `Lambda^(2(D-2))` instead of `Lambda^(D-2)`;
  `FixedPoint::gaussian` and `FixedPoint::kpz` panicked with an integer
  underflow above their dimension limits; `discrete_laplacian` did not
  annihilate constants on the degenerate grids `n = 1` and `n = 2`;
  `WickProduct::evaluate` returned `NaN` at zero variance for orders five and
  above; `rescale` panicked on an empty vector.
- Reproducibility was added where the crate is stochastic: `try_new`,
  `from_seeded`, `solve_spde_seeded`, `Model::build_seeded` and
  `simulate_seeded`, plus the error type `NoiseError`.
- `CONTRACT.md`, `docs/PROVING-GROUND.md` and three examples were added.

**Status:** Operational. All gates clean: `cargo fmt --all -- --check`,
`cargo clippy --all-targets -- -D warnings`, `cargo test --all-targets`
(126 + 47 passed), `cargo test --doc` (8 passed), `cargo doc` with
`RUSTDOCFLAGS="-D warnings"`.

**Next duty:** The release is committed locally on `main`; publication and the
push are the orchestrator's move.
