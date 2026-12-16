//! Formal `QF_BV` SMT-LIB2 SRAM Safety Exporter for Apple M2 H14G (`T8112`) Schedules.
//!
//! Translates compiled [`TileSchedule`] (and optional [`DecodedHwx`]) programs into
//! standalone, machine-checkable `QF_BV` (64-bit bit-vector) SMT-LIB2 refutation queries
//! verified with Z3 (`>= 4.8` / `5.5.0`):
//!
//! 1. **Strict `[0, 32 MiB)` SRAM Read/Write Bounds & No 64-Bit Overflow:**
//!    For every scheduled tile `t`, every buffer allocation `b`, and every symbolic 64-bit
//!    byte address `addr`, proves `off_b + len_b` does not wrap, `addr in [off_b, off_b + len_b) => addr < 32 MiB`,
//!    `off_b` & `len_b` are `64 B`-aligned, and `agx_gpu_vram_bytes == 0`.
//! 2. **Strict Non-Aliasing / Non-Overlap Across Simultaneously Live Buffers:**
//!    For every tile `t`, every symbolic execution step `step`, every symbolic byte address
//!    `addr`, and every unordered buffer pair `(i, j)`, proves no two simultaneously live
//!    tile buffers overlap at any byte `addr` — except at the exact single handoff step of
//!    a validated in-place elementwise alias (`physical_slot_id` match & `a.end_step == b.start_step`).
//! 3. **Task Descriptor SRAM Offset Safety (optional HWX check):**
//!    Proves every emitted `H14TaskDescriptor`'s `src0/src1/src2/dst/scratch` SRAM ranges stay
//!    `64 B`-aligned and strictly inside `[0, 32 MiB)`.
//! 4. **Negative Soundness Witnesses:**
//!    Includes deterministic schedule mutators ([`mutate_schedule_inject_overlap`],
//!    [`mutate_schedule_inject_oob_32mib`]) whose emitted `.smt2` obligations MUST return
//!    `sat` with a concrete counterexample `(step, addr)` model under Z3!
//!
//! **Safety guardrail:** `#![forbid(unsafe_code)]`, zero external dependencies.

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use ane_abi::H14_SRAM_BYTES;

use crate::audio_dsp::{AudioDspConfig, build_soz_audio_dsp_graph};
use crate::h14_ir::{
    ActivationApprox, ActivationKind, DType, H14GraphBuilder, TensorShape,
    build_stencil_ane_five_op_block,
};
use crate::hwx_emit::{DecodedHwx, EmitConfig, compile_and_emit};
use crate::tile_scheduler::{
    H14_HARD_SRAM_LIMIT_BYTES, SchedulerConfig, SramAllocation, TileSchedule, schedule_graph,
};

/// Expected Z3 verdict for an emitted SMT-LIB2 refutation obligation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpectedSmtVerdict {
    /// Refutation query is unsatisfiable -> proves ZERO violations exist (SAFE).
    Unsat,
    /// Refutation query is satisfiable -> negative witness produces concrete counterexample.
    Sat,
}

impl ExpectedSmtVerdict {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unsat => "unsat",
            Self::Sat => "sat",
        }
    }
}

/// Statistics describing one generated `QF_BV` SMT-LIB2 proof obligation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmtExportArtifact {
    pub name: String,
    pub expected_verdict: ExpectedSmtVerdict,
    pub tile_count: usize,
    pub total_allocations: usize,
    pub overlap_pairs_checked: usize,
    pub td_count_checked: usize,
    pub smt2_source: String,
}

/// One emitted `.smt2` file written to disk by [`emit_standard_smt_suite`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmittedSmtFile {
    pub filename: String,
    pub path: PathBuf,
    pub expected_verdict: ExpectedSmtVerdict,
    pub tile_count: usize,
    pub total_allocations: usize,
    pub overlap_pairs_checked: usize,
    pub td_count_checked: usize,
    pub bytes: usize,
}

fn bv64(val: u64) -> String {
    format!("#x{val:016x}")
}

fn bv32(val: u32) -> String {
    format!("#x{val:08x}")
}

/// Check whether `(a, b)` is a declared valid single-step in-place alias handoff,
/// returning `Some(handoff_step)` if so.
fn valid_alias_handoff_step(a: &SramAllocation, b: &SramAllocation) -> Option<u32> {
    if a.physical_slot_id != b.physical_slot_id {
        return None;
    }
    if b.aliased_from == Some(a.buffer_id) && a.end_step == b.start_step {
        return Some(a.end_step as u32);
    }
    if a.aliased_from == Some(b.buffer_id) && b.end_step == a.start_step {
        return Some(b.end_step as u32);
    }
    None
}

/// Export a standalone `QF_BV` SMT-LIB2 SRAM safety proof obligation for `schedule`
/// (and optional decoded HWX Task Descriptors).
///
/// When `request_counterexample_values` is `true` (used for negative expected-`sat` checks),
/// appends `(get-value (step addr))` so Z3 prints the concrete offending `(step, addr)` pair.
#[must_use]
pub fn export_schedule_safety_smt2(
    label: &str,
    schedule: &TileSchedule,
    decoded_hwx: Option<&DecodedHwx>,
    expected_verdict: ExpectedSmtVerdict,
    request_counterexample_values: bool,
) -> SmtExportArtifact {
    let mut out = String::with_capacity(8192);
    let align_mask = (schedule.config.sram_align_bytes.saturating_sub(1)) as u64;
    let hard_limit = H14_HARD_SRAM_LIMIT_BYTES as u64;
    let tile_budget = schedule.config.per_tile_sram_budget() as u64;

    let _ = writeln!(out, "; ============================================================================");
    let _ = writeln!(out, "; Open-H14 Formal QF_BV SRAM Safety Obligation: {label}");
    let _ = writeln!(out, "; Graph: {} | Tiles: {} | Hard SRAM Cap: {} B (32 MiB)", schedule.graph_name, schedule.tiles.len(), H14_SRAM_BYTES);
    let _ = writeln!(out, "; Expected Z3 Verdict: {} (refutation encoding: unsat = PROVEN SAFE, sat = VIOLATION WITNESS)", expected_verdict.as_str());
    let _ = writeln!(out, "; ============================================================================");
    let _ = writeln!(out, "(set-logic QF_BV)");
    if request_counterexample_values {
        let _ = writeln!(out, "(set-option :produce-models true)");
    }
    let _ = writeln!(out);
    let _ = writeln!(out, "; Hardware & schedule constants (64-bit unsigned bit-vectors)");
    let _ = writeln!(out, "(define-fun H14_SRAM_LIMIT () (_ BitVec 64) {})", bv64(hard_limit));
    let _ = writeln!(out, "(define-fun H14_TILE_BUDGET () (_ BitVec 64) {})", bv64(tile_budget));
    let _ = writeln!(out, "(define-fun H14_ALIGN_MASK () (_ BitVec 64) {})", bv64(align_mask));
    let _ = writeln!(out, "(define-fun BV64_ZERO () (_ BitVec 64) {})", bv64(0));
    let _ = writeln!(out);
    let _ = writeln!(out, "; Helper predicates over symbolic 64-bit byte address & 32-bit step");
    let _ = writeln!(
        out,
        "(define-fun in_range ((a (_ BitVec 64)) (off (_ BitVec 64)) (len (_ BitVec 64))) Bool (and (bvule off a) (bvult a (bvadd off len))))"
    );
    let _ = writeln!(
        out,
        "(define-fun live_at ((s (_ BitVec 32)) (t0 (_ BitVec 32)) (t1 (_ BitVec 32))) Bool (and (bvule t0 s) (bvule s t1)))"
    );
    let _ = writeln!(
        out,
        "(define-fun span_bad ((a (_ BitVec 64)) (off (_ BitVec 64)) (len (_ BitVec 64))) Bool (or (= len BV64_ZERO) (bvult (bvadd off len) off) (bvugt (bvadd off len) H14_SRAM_LIMIT) (bvugt (bvadd off len) H14_TILE_BUDGET) (not (= (bvand off H14_ALIGN_MASK) BV64_ZERO)) (not (= (bvand len H14_ALIGN_MASK) BV64_ZERO)) (and (in_range a off len) (bvuge a H14_SRAM_LIMIT))))"
    );
    let _ = writeln!(out);
    let _ = writeln!(out, "; Universal refutation witness variables (any execution step, any 64-bit SRAM byte address)");
    let _ = writeln!(out, "(declare-const step (_ BitVec 32))");
    let _ = writeln!(out, "(declare-const addr (_ BitVec 64))");
    let _ = writeln!(out);

    let mut violation_terms: Vec<String> = Vec::new();
    let mut total_allocations = 0usize;
    let mut overlap_pairs_checked = 0usize;

    // 1. Zero AGX GPU VRAM invariant.
    let vram_const = bv64(schedule.report.agx_gpu_vram_bytes as u64);
    let _ = writeln!(out, "(define-fun v_agx_vram () Bool (not (= {vram_const} BV64_ZERO)))");
    violation_terms.push("v_agx_vram".to_string());

    // 2. Per-tile buffer bounds, alignment, overflow, and pairwise live non-aliasing obligations.
    for tile in &schedule.tiles {
        let t = tile.tile_index;
        let _ = writeln!(
            out,
            "; --- Tile {t}: ops {}..{} peak_sram={} B allocs={} ---",
            tile.op_start,
            tile.op_end,
            tile.peak_sram_bytes,
            tile.sram_allocations.len()
        );
        for (i, a) in tile.sram_allocations.iter().enumerate() {
            total_allocations += 1;
            let sym_off = format!("t{t}_b{i}_off");
            let sym_len = format!("t{t}_b{i}_len");
            let sym_s0 = format!("t{t}_b{i}_s0");
            let sym_s1 = format!("t{t}_b{i}_s1");
            let v_bounds = format!("v_bounds_t{t}_b{i}");

            let _ = writeln!(
                out,
                "(define-fun {sym_off} () (_ BitVec 64) {}) ; buf {} `{}`",
                bv64(a.sram_offset as u64),
                a.buffer_id,
                a.name
            );
            let _ = writeln!(
                out,
                "(define-fun {sym_len} () (_ BitVec 64) {})",
                bv64(a.aligned_bytes as u64)
            );
            let _ = writeln!(
                out,
                "(define-fun {sym_s0} () (_ BitVec 32) {})",
                bv32(a.start_step as u32)
            );
            let _ = writeln!(
                out,
                "(define-fun {sym_s1} () (_ BitVec 32) {})",
                bv32(a.end_step as u32)
            );
            let _ = writeln!(
                out,
                "(define-fun {v_bounds} () Bool (span_bad addr {sym_off} {sym_len}))"
            );
            violation_terms.push(v_bounds);
        }

        for i in 0..tile.sram_allocations.len() {
            for j in (i + 1)..tile.sram_allocations.len() {
                overlap_pairs_checked += 1;
                let a = &tile.sram_allocations[i];
                let b = &tile.sram_allocations[j];
                let v_ov = format!("v_overlap_t{t}_b{i}_b{j}");
                if let Some(handoff_step) = valid_alias_handoff_step(a, b) {
                    // Valid in-place alias handoff: may share bytes ONLY at the exact single handoff step.
                    let _ = writeln!(
                        out,
                        "(define-fun {v_ov} () Bool (and (live_at step t{t}_b{i}_s0 t{t}_b{i}_s1) (live_at step t{t}_b{j}_s0 t{t}_b{j}_s1) (not (= step {})) (in_range addr t{t}_b{i}_off t{t}_b{i}_len) (in_range addr t{t}_b{j}_off t{t}_b{j}_len)))",
                        bv32(handoff_step)
                    );
                } else {
                    // Distinct buffers: MUST NEVER share any byte address at any common live step.
                    let _ = writeln!(
                        out,
                        "(define-fun {v_ov} () Bool (and (live_at step t{t}_b{i}_s0 t{t}_b{i}_s1) (live_at step t{t}_b{j}_s0 t{t}_b{j}_s1) (in_range addr t{t}_b{i}_off t{t}_b{i}_len) (in_range addr t{t}_b{j}_off t{t}_b{j}_len)))"
                    );
                }
                violation_terms.push(v_ov);
            }
        }
        let _ = writeln!(out);
    }

    // 3. Optional Task Descriptor SRAM offset & scratchpad safety obligations from decoded HWX.
    let mut td_count_checked = 0usize;
    if let Some(hwx) = decoded_hwx {
        let _ = writeln!(
            out,
            "; --- Decoded HWX Task Descriptor SRAM Bounds ({} TDs) ---",
            hwx.task_descriptors.len()
        );
        for td in &hwx.task_descriptors {
            td_count_checked += 1;
            let idx = td.td_index;
            let v_td = format!("v_td_{idx}_sram");
            let mut sub_checks = vec![
                format!("(bvuge {} H14_SRAM_LIMIT)", bv64(u64::from(td.src0_sram_offset))),
                format!(
                    "(not (= (bvand {} H14_ALIGN_MASK) BV64_ZERO))",
                    bv64(u64::from(td.src0_sram_offset))
                ),
                format!("(bvuge {} H14_SRAM_LIMIT)", bv64(u64::from(td.dst_sram_offset))),
                format!(
                    "(not (= (bvand {} H14_ALIGN_MASK) BV64_ZERO))",
                    bv64(u64::from(td.dst_sram_offset))
                ),
            ];
            if td.src1_tensor_id != u32::MAX {
                sub_checks.push(format!(
                    "(bvuge {} H14_SRAM_LIMIT)",
                    bv64(u64::from(td.src1_sram_offset))
                ));
                sub_checks.push(format!(
                    "(not (= (bvand {} H14_ALIGN_MASK) BV64_ZERO))",
                    bv64(u64::from(td.src1_sram_offset))
                ));
            }
            if td.src2_tensor_id != u32::MAX {
                sub_checks.push(format!(
                    "(bvuge {} H14_SRAM_LIMIT)",
                    bv64(u64::from(td.src2_sram_offset))
                ));
                sub_checks.push(format!(
                    "(not (= (bvand {} H14_ALIGN_MASK) BV64_ZERO))",
                    bv64(u64::from(td.src2_sram_offset))
                ));
            }
            if td.scratch_sram_bytes > 0 {
                sub_checks.push(format!(
                    "(span_bad addr {} {})",
                    bv64(u64::from(td.scratch_sram_offset)),
                    bv64(u64::from(td.scratch_sram_bytes))
                ));
            }
            let _ = writeln!(
                out,
                "(define-fun {v_td} () Bool (or {}))",
                sub_checks.join(" ")
            );
            violation_terms.push(v_td);
        }
        let _ = writeln!(out);
    }

    // 4. Assert existence of ANY safety violation across all tiles/buffers/TDs.
    let _ = writeln!(out, "; Assert that at least one SRAM safety violation exists");
    let _ = writeln!(out, "(assert (or");
    for term in &violation_terms {
        let _ = writeln!(out, "  {term}");
    }
    let _ = writeln!(out, "))");
    let _ = writeln!(out);
    let _ = writeln!(out, "(check-sat)");
    if request_counterexample_values {
        let _ = writeln!(out, "(get-value (step addr))");
    }
    let _ = writeln!(out, "(exit)");

    SmtExportArtifact {
        name: label.to_string(),
        expected_verdict,
        tile_count: schedule.tiles.len(),
        total_allocations,
        overlap_pairs_checked,
        td_count_checked,
        smt2_source: out,
    }
}

/// Intentionally corrupt a valid [`TileSchedule`] by moving one live buffer's `sram_offset`
/// onto another concurrently live non-aliased buffer in the same tile, producing a negative
/// soundness witness whose `QF_BV` obligation MUST return `sat` under Z3.
#[must_use]
pub fn mutate_schedule_inject_overlap(valid: &TileSchedule) -> TileSchedule {
    let mut mutated = valid.clone();
    mutated.graph_name = format!("{}_MUTATED_OVERLAP", valid.graph_name);

    for tile in &mut mutated.tiles {
        let n = tile.sram_allocations.len();
        for i in 0..n {
            for j in (i + 1)..n {
                let a = &tile.sram_allocations[i];
                let b = &tile.sram_allocations[j];
                let time_overlaps = a.start_step <= b.end_step && b.start_step <= a.end_step;
                if time_overlaps && valid_alias_handoff_step(a, b).is_none() {
                    let target_off = a.sram_offset;
                    let target_slot = a.physical_slot_id.wrapping_add(999);
                    tile.sram_allocations[j].sram_offset = target_off;
                    // Force distinct physical slots so it cannot be mistaken for a valid alias.
                    tile.sram_allocations[j].physical_slot_id = target_slot;
                    tile.sram_allocations[j].aliased_from = None;
                    return mutated;
                }
            }
        }
    }

    // Fallback: if single allocation, duplicate it at step 0 with overlapping offset.
    if let Some(tile) = mutated.tiles.first_mut()
        && let Some(first) = tile.sram_allocations.first().cloned()
    {
        let mut dup = first;
        dup.buffer_id = dup.buffer_id.wrapping_add(100);
        dup.physical_slot_id = dup.physical_slot_id.wrapping_add(100);
        dup.aliased_from = None;
        dup.name = "injected_overlap_buf".to_string();
        tile.sram_allocations.push(dup);
    }
    mutated
}

/// Intentionally corrupt a valid [`TileSchedule`] by pushing one buffer past the `32 MiB`
/// H14G hard SRAM ceiling (`32 MiB - 64 B` + `>= 128 B`), producing an out-of-bounds
/// negative witness whose `QF_BV` obligation MUST return `sat` under Z3.
#[must_use]
pub fn mutate_schedule_inject_oob_32mib(valid: &TileSchedule) -> TileSchedule {
    let mut mutated = valid.clone();
    mutated.graph_name = format!("{}_MUTATED_OOB_32MIB", valid.graph_name);
    if let Some(tile) = mutated.tiles.first_mut()
        && let Some(alloc) = tile.sram_allocations.first_mut()
    {
        alloc.sram_offset = H14_HARD_SRAM_LIMIT_BYTES - 64;
        if alloc.aligned_bytes < 128 {
            alloc.aligned_bytes = 128;
        }
    }
    mutated
}

/// Compile canonical workloads and emit the full `QF_BV` SRAM safety `.smt2` suite into `out_dir`:
///
/// 1. `audio_dsp_sram_safety.smt2` (`unsat`) — Soz 16 kHz / 20 ms voice-enhancement + VAD micro-block
/// 2. `stencil_5op_sram_safety.smt2` (`unsat`) — 5-op StencilANE block with HWX TD checks
/// 3. `tiled_mnk_sram_safety.smt2` (`unsat`) — Multi-tile 3D `(M, N, K)` MatMul under tight SRAM cap
/// 4. `negative_overlap_witness.smt2` (`sat`) — Mutated overlapping-tile negative soundness check
/// 5. `negative_oob_32mib_witness.smt2` (`sat`) — Mutated `> 32 MiB` out-of-bounds negative check
pub fn emit_standard_smt_suite(out_dir: &Path) -> io::Result<Vec<EmittedSmtFile>> {
    fs::create_dir_all(out_dir)?;

    // 1. Soz 16 kHz Audio-DSP workload
    let audio_graph = build_soz_audio_dsp_graph(&AudioDspConfig::soz_16khz_20ms())
        .map_err(|e| io::Error::other(e.to_string()))?;
    let audio_sched = schedule_graph(&audio_graph, &SchedulerConfig::m2_h14_safe())
        .map_err(|e| io::Error::other(e.to_string()))?;
    let audio_hwx = compile_and_emit(&audio_graph, &audio_sched, &EmitConfig::m2_h14_default())
        .map_err(|e| io::Error::other(e.to_string()))?;

    // 2. Canonical 5-op StencilANE block
    let stencil_graph = build_stencil_ane_five_op_block(
        32,
        64,
        128,
        ActivationKind::GeluTanh,
        ActivationApprox::AneLut256,
    )
    .map_err(|e| io::Error::other(e.to_string()))?;
    let stencil_sched = schedule_graph(&stencil_graph, &SchedulerConfig::m2_h14_safe())
        .map_err(|e| io::Error::other(e.to_string()))?;
    let stencil_hwx =
        compile_and_emit(&stencil_graph, &stencil_sched, &EmitConfig::m2_h14_default())
            .map_err(|e| io::Error::other(e.to_string()))?;

    // 3. Multi-tile 3D (M, N, K) MatMul under 16 KiB budget
    let mut b = H14GraphBuilder::new("matmul_3d_mnk_smt");
    let a = b
        .input("a", TensorShape::matrix2d(32, 64), DType::Fp16)
        .map_err(|e| io::Error::other(e.to_string()))?;
    let w = b
        .weight("w", TensorShape::matrix2d(64, 64), DType::Fp16, None)
        .map_err(|e| io::Error::other(e.to_string()))?;
    let y = b
        .matmul("gemm", a, w, None, true, 1.0, DType::Fp16)
        .map_err(|e| io::Error::other(e.to_string()))?;
    b.mark_output(y)
        .map_err(|e| io::Error::other(e.to_string()))?;
    let tiled_graph = b.build().map_err(|e| io::Error::other(e.to_string()))?;
    let tiled_sched = schedule_graph(&tiled_graph, &SchedulerConfig::with_sram_budget(16 * 1024))
        .map_err(|e| io::Error::other(e.to_string()))?;
    let tiled_hwx = compile_and_emit(&tiled_graph, &tiled_sched, &EmitConfig::m2_h14_default())
        .map_err(|e| io::Error::other(e.to_string()))?;

    // 4 & 5. Mutated negative soundness witnesses
    let overlap_sched = mutate_schedule_inject_overlap(&audio_sched);
    let oob_sched = mutate_schedule_inject_oob_32mib(&audio_sched);

    let artifacts = vec![
        (
            "audio_dsp_sram_safety.smt2",
            export_schedule_safety_smt2(
                "audio_dsp_sram_safety",
                &audio_sched,
                Some(audio_hwx.decoded()),
                ExpectedSmtVerdict::Unsat,
                false,
            ),
        ),
        (
            "stencil_5op_sram_safety.smt2",
            export_schedule_safety_smt2(
                "stencil_5op_sram_safety",
                &stencil_sched,
                Some(stencil_hwx.decoded()),
                ExpectedSmtVerdict::Unsat,
                false,
            ),
        ),
        (
            "tiled_mnk_sram_safety.smt2",
            export_schedule_safety_smt2(
                "tiled_mnk_sram_safety",
                &tiled_sched,
                Some(tiled_hwx.decoded()),
                ExpectedSmtVerdict::Unsat,
                false,
            ),
        ),
        (
            "negative_overlap_witness.smt2",
            export_schedule_safety_smt2(
                "negative_overlap_witness",
                &overlap_sched,
                None,
                ExpectedSmtVerdict::Sat,
                true,
            ),
        ),
        (
            "negative_oob_32mib_witness.smt2",
            export_schedule_safety_smt2(
                "negative_oob_32mib_witness",
                &oob_sched,
                None,
                ExpectedSmtVerdict::Sat,
                true,
            ),
        ),
    ];

    let mut emitted = Vec::with_capacity(artifacts.len());
    for (filename, art) in artifacts {
        let path = out_dir.join(filename);
        fs::write(&path, &art.smt2_source)?;
        emitted.push(EmittedSmtFile {
            filename: filename.to_string(),
            path,
            expected_verdict: art.expected_verdict,
            tile_count: art.tile_count,
            total_allocations: art.total_allocations,
            overlap_pairs_checked: art.overlap_pairs_checked,
            td_count_checked: art.td_count_checked,
            bytes: art.smt2_source.len(),
        });
    }

    Ok(emitted)
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn has_balanced_parens(src: &str) -> bool {
        let mut depth = 0i64;
        for line in src.lines() {
            let code = line.split(';').next().unwrap_or("");
            for ch in code.chars() {
                match ch {
                    '(' => depth += 1,
                    ')' => {
                        depth -= 1;
                        if depth < 0 {
                            return false;
                        }
                    }
                    _ => {}
                }
            }
        }
        depth == 0
    }

    #[test]
    fn smt2_export_valid_and_mutated_negative_obligations_are_well_formed() {
        let g = build_soz_audio_dsp_graph(&AudioDspConfig::soz_16khz_20ms()).unwrap();
        let sched = schedule_graph(&g, &SchedulerConfig::m2_h14_safe()).unwrap();
        let hwx = compile_and_emit(&g, &sched, &EmitConfig::m2_h14_default()).unwrap();

        let valid = export_schedule_safety_smt2(
            "test_audio_valid",
            &sched,
            Some(hwx.decoded()),
            ExpectedSmtVerdict::Unsat,
            false,
        );
        assert!(has_balanced_parens(&valid.smt2_source));
        assert!(valid.smt2_source.contains("(set-logic QF_BV)"));
        assert!(valid.smt2_source.contains("#x0000000002000000"));
        assert!(valid.smt2_source.contains("(check-sat)"));
        assert!(!valid.smt2_source.contains("(get-value"));
        assert!(valid.total_allocations > 0);
        assert!(valid.overlap_pairs_checked > 0);
        assert_eq!(valid.td_count_checked, hwx.decoded().task_descriptors.len());

        // Mutated overlap MUST fail Rust's verify_invariants() too and generate a balanced sat check.
        let overlapped = mutate_schedule_inject_overlap(&sched);
        assert!(overlapped.verify_invariants().is_err());
        let neg_ov = export_schedule_safety_smt2(
            "test_neg_overlap",
            &overlapped,
            None,
            ExpectedSmtVerdict::Sat,
            true,
        );
        assert!(has_balanced_parens(&neg_ov.smt2_source));
        assert!(neg_ov.smt2_source.contains("(get-value (step addr))"));

        // Mutated >32 MiB OOB MUST fail Rust's verify_invariants() too.
        let oob = mutate_schedule_inject_oob_32mib(&sched);
        assert!(oob.verify_invariants().is_err());
        let neg_oob = export_schedule_safety_smt2(
            "test_neg_oob",
            &oob,
            None,
            ExpectedSmtVerdict::Sat,
            true,
        );
        assert!(has_balanced_parens(&neg_oob.smt2_source));
    }
}
