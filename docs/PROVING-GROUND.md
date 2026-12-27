# Proving ground

Measured numbers for `lau-singular-spde` 0.1.1. Regenerate everything with

```sh
cargo run --release --example proving_ground
```

Device: `x86_64-linux` (WSL2), toolchain `rustc 1.93.1` / `cargo 1.93.1`,
release profile. Every number below comes from a single run with a fixed seed;
nothing is an average over runs, and no number was re-measured on a second
architecture in this release.

## Deterministic checksums

The seeded trajectory of a linear SPDE on a grid of four points over the unit
interval, `dt = 0.01`, one step, `noise_intensity = 0.5`, `mass = 1.0`,
seed `20261227`:

```text
state after one step = [0.03459182336699337,
                        -0.09952646187116998,
                        -0.032333433148125756,
                        -0.0829921178082688]
sum                  = -1.80260189460571152e-1
FNV-1a of the four f64 bit patterns = 7e3585dfb6535c05
```

Why this is device independent: the Laplacian applied to the zero initial state
is exactly zero, and the remaining arithmetic is one multiplication per grid
point, so no linear-algebra backend or fused-multiply-add path can change the
result. The claim "bit-identical on any IEEE-754 double platform" follows from
the arithmetic; it was measured on `x86_64-linux` only.

Pinned by `proving_ground_seeded_trajectory_checksum` in
`tests/textbook_invariants.rs`.

## Single-run measurements

Monte-Carlo estimates of the Wick moments of a centred Gaussian, seed
`20261227`, `1_000_000` samples each:

```text
E[:u^2:] =  1.895024e-3
E[:u^3:] = -6.068082e-3
E[:u^4:] = -5.148e-3
```

Standard errors, for comparison: `sqrt(2)/sqrt(n) = 1.4e-3` for the second
moment, `sqrt(6)/sqrt(n) = 2.5e-3` for the third and fourth. All three
estimates are within three standard errors of the theoretical value `0`.

Pinned by `measurement_wick_order_2_has_zero_mean` and
`measurement_wick_orders_3_and_4_moments` in `tests/textbook_invariants.rs`.

## What is not measured here

- No wall-clock timing, throughput or benchmark of any kind. This crate has no
  performance claim.
- No cross-device comparison. The checksum above is device independent by
  construction of the arithmetic, not by measurement on two machines.
- No Monte-Carlo estimate of a critical exponent, a correlation length or a
  scaling exponent: the crate tabulates those from closed forms and from the
  literature, and says so in the README.
