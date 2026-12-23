# pascal_vectors_acr: fixture generator for the Pascal ACR port

Host-only tool. It regenerates the vectors of the ACR tests in `nv-win-core` (`acr_vectors.rs`,
`acr_image_vectors.rs`, `wpr_vectors.rs`, `vpr_scrub_vectors.rs` in `src/nvidia/src/gpu/pascal/`).

1. `extract.py` copies the Linux kernel-crate functions being ported from nvdriver commit `aaeb3499`
   into `src/verbatim.rs` (each slice with its line range and a SHA-256 prefix) and `git archive`s the
   Linux core crates into `linux-src/`. Both are generated and not checked in.
2. `cargo run --release` runs those functions and writes the results to `out/`.

Inputs come from `src/nvidia/src/gpu/pascal/acr_fixture.rs`, which this tool and the tests compile
from the same file: synthetic firmware files (pseudo-random content, no NVIDIA bytes), a modelled
device (PRAMIN and VRAM, WPR and VPR registers, three falcons, PCI bus mastering), and the cases.
The model is only as true as the driver's own expectations; it proves equality with Linux, not that
the sequence works on a card.

```sh
LINUX=/path/to/nvdriver python3 extract.py   # a checkout that has commit aaeb3499
cargo run --release
cp out/*_vectors.rs ../../src/nvidia/src/gpu/pascal/
```

`src/linux.rs` replaces the kernel services. Its `SCRATCH_BYTES` is smaller than the Linux value,
to keep the runs short; the PMU and graphics branches are stubs that must not be reached.

Not part of the workspace (excluded in the root `Cargo.toml`), not built by `validate_all.ps1`.
