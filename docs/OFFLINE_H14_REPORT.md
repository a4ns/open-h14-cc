# Open-H14 Offline Compiler, Audio-DSP & Bit-Accurate Simulator Report

**Host verified:** Apple Silicon M2 MacBook Air (`J415` / `T8112` / H14G), `linux-aurora 7.3.0-11-1-ARCH`, `16 KiB` host pages, E-cores `[0, 1, 2, 3]` / P-cores `[4, 5, 6, 7]`  
**Safety posture:** `SAFE_OFFLINE_SIM` — `ane_t6021` strictly blacklisted (`/etc/modprobe.d/99-m2-unused-drivers.conf:3: blacklist ane_t6021`), `loaded=false`, `dev_accel=[]`, `0 B` wired ANE RAM, `0 B` Apple AGX / Honeykrisp GPU VRAM (`0.0% gpu_mem_limit_pct`).  
**Format boundary:** `hwx_emit` emits `open-h14-cc`'s open clean-room `"H14X"` / `"T41H"` IR & Task-Descriptor container paired with live-verified `ane_t6021` `DRM_ANE_ABI_V2` UAPI layouts; it is **not** Apple's proprietary Mach-O (`MH_MAGIC_64`) HWX firmware format (`h14_ane_fw_bia_j4xx.macho`), and live DRM backends reject synthetic `"H14X"` containers by default unless targeting a simulator shim.  
**Remote build & SMT verification host:** `oracle-nl` (`aarch64`, `rustc 1.100.1`, `Z3 5.5.0`, `CARGO_BUILD_JOBS=2`)  
**Installed CLI:** `~/.local/bin/h14-cc` (`831 KiB` stripped LTO ARM64 binary, zero external crate dependencies, `#![forbid(unsafe_code)]`)

---

## 1. Workspace Verification (`oracle-nl`)

| Check | Command | Result |
|---|---|---|
| Lint (zero warnings) | `CARGO_BUILD_JOBS=2 cargo clippy --workspace --all-targets -- -D warnings` | **PASS** (`0` warnings, `2.45 s`) |
| Unit & integration tests | `OPEN_H14_REQUIRE_Z3=1 CARGO_BUILD_JOBS=2 cargo test --workspace --all-targets` | **`92` tests** (`3` `ane-abi` + `83` `ane-bridge` lib + `1` `ane-probe` + `5` `stencil_ane_kill_gate`; includes live Z3 `QF_BV` soundness suite) |
| Release binary | `CARGO_BUILD_JOBS=2 cargo build --release --bin h14-cc` | **PASS** (`831 KiB`, `17.60 s`) |
| Local M2 `h14-cc status` | `~/.local/bin/h14-cc status` | **VERIFIED OFFLINE** (`apple,t8112-ane`, `dma_coherent=false`, `ane_t6021` unloaded) |

---

## 2. Bit-Accurate `32 MiB` H14G SRAM Tile Simulator & Roofline Gate (`crates/ane-bridge/src/sim.rs`)

Executes compiled `H14Graph` + `TileSchedule` programs byte-for-byte against an explicit `[0, 32 MiB)` `64 B`-aligned SRAM scratchpad (`H14SramModel`) storing native IEEE-754 binary16 (round-to-nearest-even) and signed INT8 wire layouts across untiled, Strategy 1 fused spatial, and Strategy 2 3D `(M, N, K)` / channel-tiled schedules.

Measured locally on Apple M2 via `h14-cc kill-gate` (**10/10 PASS**, `max_sram = 20,608 B <= 32 MiB`, `max_power = 0.277 W <= 3.5 W`, `0 B` AGX GPU VRAM, **`0` ULP** vs H14 FP16 reference on every single case):

| Sim Case | Status | Tiles | Peak SRAM (B) | Total DMA (B) | MAC Ops | Latency (us) | Active Power (W) | vs FP32 ULP (`>=0.05`) | vs FP32 Max Abs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `conv1x1_fp16` | PASS | 1 | 20,608 | 16,512 | 65,536 (FP16) | 45.52 | 0.258 | 7 | `3.60e-4` |
| `relu_fp16` | PASS | 1 | 8,192 | 8,192 | 0 | 45.26 | 0.254 | 0 | `9.74e-4` |
| `add_fp16` | PASS | 1 | 12,288 | 12,288 | 0 | 45.39 | 0.256 | 6 | `1.38e-3` |
| `matmul_untiled_fp16` | PASS | 1 | 20,608 | 14,464 | 98,304 (FP16) | 45.45 | 0.257 | 7 | `3.93e-4` |
| `matmul_3d_mnk_tiled_fp16` | PASS | 8 | 8,064 | 58,368 | 98,304 (FP16) | 46.84 | 0.277 | 7 | `3.93e-4` |
| `softmax_fp16` | PASS | 1 | 8,704 | 8,192 | 0 | 45.26 | 0.254 | 1 | `4.12e-5` |
| `dwconv1d_causal_fp16` | PASS | 1 | 16,512 | 12,416 | 5,120 (FP16) | 45.39 | 0.256 | 6 | `4.65e-4` |
| `dwconv1d_channel_tiled_fp16` | PASS | 4 | 4,160 | 12,544 | 5,120 (FP16) | 45.39 | 0.256 | 6 | `4.65e-4` |
| `sigmoid_lut256_fp16` | PASS | 1 | 8,192 | 8,192 | 0 | 45.26 | 0.254 | 3 | `3.38e-4` |
| `conv1x1_int8_mac` | PASS | 1 | 8,192 | 6,144 | 16,384 (INT8) | 45.19 | 0.253 | 0 | `0.00e0` |

*Note:* Both `matmul_3d_mnk_tiled_fp16` (8 tiles, 2.56x smaller peak SRAM) and `dwconv1d_channel_tiled_fp16` (4 tiles, 3.97x smaller peak SRAM) match their untiled counterparts bit-for-bit (`0` FP16 ULP delta).

Additionally, the Week-4 5-op StencilANE differential kill-gate passed **15/15** (`5/5` opcodes covered, max peak SRAM `41,728 B`, `0 B` AGX VRAM, `0` ULP HWX-vs-FP16-ref, worst `3.932e-3` max abs vs FP32, `min_cos = 1.000000`, E-core PingPong jobs=`15` across `slot0=8`, `slot1=7`, `0` leaked BOs).

---

## 3. Zero-LLM Practical Audio-DSP Workload (`Soz` 16 kHz / 20 ms Voice Enhancement & VAD)

Source: `crates/ane-bridge/src/audio_dsp.rs` — compiled end-to-end via `h14_ir -> tile_scheduler -> hwx_emit -> sim.rs` and measured locally via `h14-cc compile-audio-dsp [--json]`.

- **Graph:** `soz_vad_denoise_16000hz_20ms_m64_h128_t16` (`16 kHz`, `20 ms` hop = `320` PCM samples, `64` Mel/ERB bands x `16` causal frames = `320 ms` sliding window)
- **Pipeline (8 SSA ops):** `Conv1x1(64->128) -> ReLU -> DepthwiseConv1d(C=128, K=5, causal=true, pad=4) -> ReLU -> Conv1x1(128->128) -> ResidualAdd -> Conv1x1(128->64) -> Sigmoid(AneLut256)`
- **HWX Binary:** `71,600 B`, `7` sections, `8` chained `128 B` Task Descriptors, bit-exact round-trip = `true`, `header_crc32 = 0x67da582f`, `payload_crc32 = 0xa22aa595`
- **Memory & Reuse:** Peak SRAM `69,888 B` (`68.25 KiB` / `32.00 MiB` = `0.208%`), `2.18x` static lifetime reuse, `180,224 B` (`16 KiB`-aligned) Host BO, **`0 B` AGX GPU VRAM**
- **Compute & DMA:** `1` SRAM-resident tile, `82,816 B` total DMA (`78,720 B` in, `4,096 B` out), `534,528` FP16 MACs, `22,528` elementwise ops, `1,091,584` total FLOPs
- **M2 H14G Roofline & Power:**
  - Total latency: **`47.60 us`** (`0.14 us` compute, `1.66 us` DMA, `45.95 us` non-coherent DART flush -> `dart_latency_bound`)
  - Real-Time Factor (20 ms hop): **`0.00238`** (~420x faster than real-time)
  - Active power: **`0.293 W`** (`<= 3.5 W` M2 Air thermal envelope), **`13.96 uJ/run`**, **`0.698 mW`** continuous 50 Hz average power
- **Numerical Accuracy vs Scalar FP32 Reference:**
  - `sim_vs_fp16_ref`: **`0` ULP** (`exact_bit_match = true`)
  - `sim_vs_fp32_ref`: **`max_abs = 2.760e-4`**, **`RMSE = 1.236e-4`**, **`max_f16_ulp (|ref| >= 0.05) = 1`**, **`cosine = 1.000000`**
  - Speech mask range: `[0.4280, 0.5811]` (strictly within `[0.0, 1.0]`, all finite)
- **Constrained Multi-Tile Check (`24 KiB` SRAM cap unit test):** Automatically decomposes into multi-tile per-op execution (`peak_sram <= 24 KiB`) with identical per-frame VAD scores (`0` ULP vs untiled).

---

## 4. Formal `QF_BV` SRAM Safety Proofs (`crates/ane-bridge/src/smt_export.rs`)

Generated via `h14-cc emit-smt /tmp/h14-smt-proofs` (8 standalone `.smt2` files matching `README.md`) and verified with Z3 (`>= 4.8` / `5.5.0` on `oracle-nl` via `OPEN_H14_REQUIRE_Z3=1 cargo test --workspace --all-targets`):

Refutation encoding over 64-bit bit-vectors (`(_ BitVec 64)` address `addr`, `(_ BitVec 32)` topological `step`): `unsat` mathematically proves zero `[0, 32 MiB)` out-of-bounds accesses, zero 64-bit address wraparound, zero `64 B` alignment violations, `0 B` AGX GPU VRAM, exact `schedule.allocations` / HWX Section 7 `SramPlan` safety, K-split accumulator & PingPong cross-bank invariance, and zero illegal live-buffer or Task Descriptor operand overlaps (including self-operand `PerOp3d` ops such as `X @ X^T`).

| Obligation File | Tiles | Tile Allocs | TDs | Expected Z3 Verdict | Scope / Counterexample Witness |
|---|---:|---:|---:|---|---|
| `audio_dsp_sram_safety.smt2` | 1 | 21 | 8 | **`unsat`** | Soz 16 kHz / 20 ms 8-op pipeline + HWX TDs & Section 7 `SramPlan` (PROVEN SAFE) |
| `stencil_5op_sram_safety.smt2` | 1 | 17 | 6 | **`unsat`** | 5-op StencilANE block + HWX TDs & Section 7 `SramPlan` (PROVEN SAFE) |
| `tiled_mnk_sram_safety.smt2` | 2 | 8 | 2 | **`unsat`** | Multi-tile `32x64 @ 64x64` MatMul under `16 KiB` SRAM cap + HWX TDs (PROVEN SAFE) |
| `pingpong_double_buf_sram_safety.smt2` | 2 | 8 | 2 | **`unsat`** | Double-buffered Bank 0 / Bank 1 PingPong (`32 KiB` = `2x 16 KiB`) cross-bank disjointness + HWX TDs (PROVEN SAFE) |
| `negative_overlap_witness.smt2` | 1 | 21 | 0 | **`sat`** | Mutated live-buffer SRAM overlap witness (`(get-value (step addr))`) |
| `negative_oob_32mib_witness.smt2` | 1 | 21 | 0 | **`sat`** | Mutated `> 32 MiB` out-of-bounds SRAM span witness (`(get-value (step addr))`) |
| `negative_inverted_lifetime_witness.smt2` | 1 | 21 | 0 | **`sat`** | Mutated inverted lifetime (`start_step > end_step`) non-vacuity witness (`(get-value (step addr))`) |
| `negative_td_dst_oob_32mib_witness.smt2` | 1 | 21 | 8 | **`sat`** | Mutated TD `dst_sram_offset = 0x01ffffc0` (`32 MiB - 64 B`) span overflow witness (`(get-value (step addr))`) |

---

## 5. CLI Quick Reference (`~/.local/bin/h14-cc`)

```bash
h14-cc status [--json]            # Read-only check: ane_t6021 blacklisted/unloaded + H14G specs
h14-cc compile-audio-dsp [--json] # Compile & simulate Soz 16 kHz / 20 ms voice-enhancement + VAD block
h14-cc kill-gate [--json]         # Run 15-case 5-op StencilANE gate + 10-case H14 tile simulator + audio-DSP
h14-cc emit-smt <out-dir>         # Emit QF_BV SRAM safety & negative-overlap .smt2 proof obligations
```
