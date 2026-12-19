# open-h14-cc

Safe, zero-dependency Rust compiler, 3D SRAM tile scheduler, `QF_BV` SMT-LIB2 formal verifier, bit-accurate `32 MiB` SRAM simulator, and double-buffered PingPong runtime for Apple Silicon M2 (`T8112` / H14G) Neural Engine Linux (`drm/ane_accel`) workloads.

> **Wire-Format & Hardware Safety Boundary**
>
> - **Clean-room IR container vs. Apple proprietary HWX:** `ane_bridge::hwx_emit` emits `open-h14-cc`'s open, clean-room `"H14X"` container and `128 B` `"T41H"` Task Descriptor stream for offline compilation, formal Z3 `QF_BV` SRAM verification, and bit-accurate `32 MiB` SRAM simulation. It is **not** Apple's proprietary Mach-O (`MH_MAGIC_64`) HWX firmware binary format consumed by `ane_t6021.ko`. Live DRM backends (`LiveDrmBackend` / `LiveDrmAneExecutor`) explicitly classify payloads via `ProgramFormat` and reject synthetic `"H14X"` containers by default unless targeting a compatible simulator shim.
> - **Offline-safe by construction:** Neither crate ever loads, probes, or unblacklists `ane_t6021.ko`. All live DRM ioctl types operate strictly on caller-owned file descriptors.
> - **Zero AGX GPU VRAM (`0 B`):** Enforced across the IR, scheduler, simulator, SMT obligations, and PingPong memory ledger.

## Workspace Layout

| Crate / Path | Role |
|---|---|
| `crates/ane-abi` | `#![forbid(unsafe_code)]`, `#![no_std]`-clean `#[repr(C)]` Linux 7.3 `drm/ane_accel.h` (`V1`/`V2`/`V3`), `udmabuf`, and `dma-buf` UAPI structs, ioctl numbers, and strict validators |
| `crates/ane-abi/tests/ane_layout.c` | C11 `_Static_assert` ABI parity verifier against live `/lib/modules/$(uname -r)/build/include/uapi/drm/ane_accel.h` or the portable sanitized fixture (`crates/ane-abi/tests/fixture/drm/ane_accel.h`) |
| `crates/ane-bridge/src/h14_ir.rs` | Typed SSA IR (`MatMulConv1x1`, `LayerNorm`, `Activation`, `Softmax`, `ResidualAdd`, `DepthwiseConv1d`) with `FP16`/`FP32`/`INT8` reference evaluators (`i32` saturating INT8 MACs) |
| `crates/ane-bridge/src/tile_scheduler.rs` | Untiled lifetime reuse, Strategy 1 fused spatial tiling, Strategy 2 per-op 3D `(M, N, K)` tiling (pinned K-split accumulators, exact mixed-dtype parameter sizing, Bank 0 / Bank 1 PingPong bank offsets) |
| `crates/ane-bridge/src/hwx_emit.rs` | Clean-room `"H14X"` / `"T41H"` container encoder, strict CRC-32 + span verifier, disassembler, and verified `DRM_ANE_ABI_V2` UAPI request projection |
| `crates/ane-bridge/src/smt_export.rs` | `QF_BV` SMT-LIB2 refutation exporter proving `[0, 32 MiB)` bounds, `64 B` alignment, monotonic lifetimes, pairwise & cross-bank non-aliasing, and exact Task Descriptor span/non-overlap safety under Z3 |
| `crates/ane-bridge/src/sim.rs` | Bit-accurate `32 MiB` byte-addressable `H14SramModel` simulator (direct decoded-TD execution, per-allocation & per-bank bounds enforcement, uncapped power/energy roofline model) |
| `crates/ane-bridge/src/pingpong_runtime/` | E-core PingPong async runtime with `DMA_BUF_IOCTL_SYNC` coherency bracketing, `sync_file` / timeline handoff state machine, and `hung_stop=1` reload recovery |
| `crates/ane-bridge/src/bin/h14_cc.rs` | `#![forbid(unsafe_code)]` offline CLI (`status`, `compile-audio-dsp`, `kill-gate`, `emit-smt`) |

## Quick Start

```bash
# Lint (zero warnings across all targets)
cargo clippy --workspace --all-targets -- -D warnings

# Run all unit, integration, and Z3 SMT soundness tests
OPEN_H14_REQUIRE_Z3=1 cargo test --workspace --all-targets

# Verify C/Rust Linux UAPI struct layout & ioctl parity
gcc -Wall -Wextra -Werror crates/ane-abi/tests/ane_layout.c -o /tmp/ane_layout && /tmp/ane_layout

# Run the offline CLI
cargo run --bin h14-cc -- status
cargo run --bin h14-cc -- compile-audio-dsp
cargo run --bin h14-cc -- kill-gate
cargo run --bin h14-cc -- emit-smt /tmp/h14-smt
```

## Formal SMT Verification with Z3

`h14-cc emit-smt <dir>` writes standalone `QF_BV` SMT-LIB2 refutation obligations:

- Positive proofs (`unsat` = proven safe): `audio_dsp_sram_safety.smt2`, `stencil_5op_sram_safety.smt2`, `tiled_mnk_sram_safety.smt2`, `pingpong_double_buf_sram_safety.smt2`
- Negative soundness witnesses (`sat` = counterexample found): `negative_overlap_witness.smt2`, `negative_oob_32mib_witness.smt2`, `negative_inverted_lifetime_witness.smt2`, `negative_td_dst_oob_32mib_witness.smt2`

```bash
for f in /tmp/h14-smt/*.smt2; do
  printf "%-44s -> %s\n" "$(basename "$f")" "$(z3 "$f" | head -n1)"
done
```

## License

Dual-licensed under either of [MIT](LICENSE-MIT) or [Apache License, Version 2.0](LICENSE-APACHE), at your option.
