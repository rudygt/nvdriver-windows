# pascal_vectors: fixture generator for the Pascal core ports

Host-only tool. It regenerates the `*_vectors.rs` fixtures used by the Pascal core tests in `nv-win-core`
(`pramin_vectors.rs`, `vram_vectors.rs`, `instance_vectors.rs`, `pascal_v2_vectors.rs`, `falcon_vectors.rs`).

How it works:
1. `extract.py` copies the exact Linux nvdriver functions being ported (fixed line ranges, each slice recorded with a
   SHA-256 prefix) from commit `c47cf337` into `src/verbatim.rs`, and `git archive`s the Linux core crates it needs
   into `linux-src/`. Both are generated and not checked in.
2. `cargo run --release` runs those Linux functions against a recording fake BAR0 and writes register traces and
   return values (no firmware bytes) to `out/`.

The Linux source is our MIT nvdriver GP102 production base, published as tag `linux-gp102-prod-c47cf337` on
https://github.com/randomchaos7800-hub/nvdriver:

```sh
git clone https://github.com/randomchaos7800-hub/nvdriver /tmp/nvdriver-linux
git -C /tmp/nvdriver-linux fetch origin tag linux-gp102-prod-c47cf337
LINUX=/tmp/nvdriver-linux python3 extract.py
cargo run --release
```

Not part of the workspace (excluded in the root `Cargo.toml`), not built by `validate_all.ps1`.
