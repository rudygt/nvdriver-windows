# pascal_vectors_gr: vectors for the Pascal GR bring-up

Host-only tool. It regenerates `src/nvidia/src/gpu/pascal/gr_vectors.rs`, the expected register traces, digests and
results of the GR bring-up tests (`gr_tests.rs`).

1. `extract.py` copies the Linux code from nvdriver commit `aaeb3499` into `src/verbatim/`: all of `gp107_gr.rs`, and
   fixed line ranges of `gp107_firmware.rs` with a SHA-256 prefix each. It also `git archive`s the Linux core crates
   into `linux-src/`. None of that is checked in.
2. `cargo run --release` runs that code against the model in `src/nvidia/src/gpu/pascal/gr_model.rs`, which the Windows
   tests use too, and writes `out/gr_vectors.rs`.

The boards, faults and netlist tables are synthetic and live in `gr_model.rs`. A change there needs new vectors. No
firmware is read or written.

```sh
LINUX=/path/to/nvdriver python3 extract.py
cargo run --release
cp out/gr_vectors.rs ../../src/nvidia/src/gpu/pascal/gr_vectors.rs
```

What the vectors cover:
- `INITIALIZE`, `RANDOM`: GR setup in and out of context on four boards and 160 random topologies.
- `FULL`: the whole `start_graphics` and teardown on a GTX 1080 topology (4 GPCs of 5 TPCs), a floorswept GP104 and a
  GTX 1080 Ti, with full traces for the first two.
- `EARLY`, `STAGING`, `SECOND_HALF`, `TEARDOWN`: one injected fault per case. Every register the code reads is tried
  dead, stuck at zero and stuck at ones; every FECS reply is tried lost and failed; every BAR1 operation is tried
  failing.
- `SINGLE_BIT`: every register whose bits the code tests, stuck at each single bit in turn.

Not part of the workspace (excluded in the root `Cargo.toml`), not built by `validate_all.ps1`.
