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
//! 3. **Task Descriptor SRAM Bounds, Allocation Correspondence & Non-Overlap (optional HWX check):**
//!    Proves every emitted `H14TaskDescriptor`'s `src0/src1/src2/dst/scratch` exact padded byte
//!    spans match the tile's `SramPlan` allocations, stay `64 B`-aligned and strictly inside both
//!    the per-tile bank budget and `[0, 32 MiB)`, and never alias `dst`/`scratch` onto live `src*`
//!    operands except validated in-place elementwise handoffs.
//! 4. **Negative Soundness Witnesses:**
//!    Includes deterministic mutators ([`mutate_schedule_inject_overlap`],
//!    [`mutate_schedule_inject_oob_32mib`], [`mutate_schedule_inject_inverted_lifetime`],
//!    [`mutate_hwx_inject_td_dst_oob_32mib`]) whose emitted `.smt2` obligations MUST return
//!    `sat` with a concrete counterexample `(step, addr)` model under Z3!
//!
//! **Safety guardrail:** `#![forbid(unsafe_code)]`, zero external dependencies.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use ane_abi::H14_SRAM_BYTES;

use crate::audio_dsp::{AudioDspConfig, build_soz_audio_dsp_graph};
use crate::h14_ir::{
    ActivationApprox, ActivationKind, AttentionMaskKind, DType, H14_SRAM_ALIGN_BYTES,
    H14GraphBuilder, NodeId, OpOpcode, QuantGroupSize, TensorId, TensorShape,
    build_stencil_ane_five_op_block, flash_attention_scratch_layout,
    quantize_weight_int4_grouped,
};
use crate::hwx_emit::{
    DecodedHwx, EmitConfig, HWX_NO_ID, HwxSramAllocRecord, HwxTensorRecord, compile_and_emit,
    td_operand_sram_spans_with_map,
};
use crate::tile_scheduler::{
    BufferKind, H14_HARD_SRAM_LIMIT_BYTES, OperandSlot, SchedulerConfig, SramAllocation,
    TileSchedule, TileStrategy, schedule_graph,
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
/// returning `Some(handoff_step)` if so. Requires exact slot, offset, and aligned-size
/// equality and rejects inverted lifetimes or `> u32::MAX` steps.
fn valid_alias_handoff_step(a: &SramAllocation, b: &SramAllocation) -> Option<u32> {
    if a.physical_slot_id != b.physical_slot_id
        || a.sram_offset != b.sram_offset
        || a.aligned_bytes != b.aligned_bytes
    {
        return None;
    }
    if a.start_step > a.end_step || b.start_step > b.end_step {
        return None;
    }
    if b.aliased_from == Some(a.buffer_id) && a.end_step == b.start_step {
        return u32::try_from(a.end_step).ok();
    }
    if a.aliased_from == Some(b.buffer_id) && b.end_step == a.start_step {
        return u32::try_from(b.end_step).ok();
    }
    None
}

/// Same exact single-step alias handoff check for decoded HWX Section 7 records.
fn valid_hwx_alias_handoff_step(a: &HwxSramAllocRecord, b: &HwxSramAllocRecord) -> Option<u32> {
    if a.physical_slot_id != b.physical_slot_id
        || a.sram_offset != b.sram_offset
        || a.aligned_bytes != b.aligned_bytes
    {
        return None;
    }
    if a.start_step > a.end_step || b.start_step > b.end_step {
        return None;
    }
    if b.aliased_from == Some(a.buffer_id) && a.end_step == b.start_step {
        return Some(a.end_step);
    }
    if a.aliased_from == Some(b.buffer_id) && b.end_step == a.start_step {
        return Some(b.end_step);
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
    let mut out = String::with_capacity(12 * 1024);
    let align_bytes = schedule.config.sram_align_bytes;
    let align_valid = align_bytes >= H14_SRAM_ALIGN_BYTES && align_bytes.is_power_of_two();
    let eff_align = if align_valid {
        align_bytes
    } else {
        H14_SRAM_ALIGN_BYTES
    };
    let align_mask = (eff_align - 1) as u64;
    let hard_limit = H14_HARD_SRAM_LIMIT_BYTES as u64;
    let sram_budget = schedule.config.sram_budget_bytes as u64;
    let tile_budget = schedule.config.per_tile_sram_budget() as u64;
    let budget_valid = (1..=hard_limit).contains(&sram_budget);
    let tile_budget_valid = tile_budget >= (eff_align as u64) && tile_budget <= sram_budget;
    let peak_valid = (schedule.report.peak_sram_bytes as u64) <= sram_budget
        && (schedule.report.peak_sram_bytes as u64) <= hard_limit;

    let _ = writeln!(out, "; ============================================================================");
    let _ = writeln!(out, "; Open-H14 Formal QF_BV SRAM Safety Obligation: {label}");
    let _ = writeln!(
        out,
        "; Graph: {} | Tiles: {} | Budget: {} B | Tile Bank Budget: {} B | Hard SRAM Cap: {} B (32 MiB)",
        schedule.graph_name,
        schedule.tiles.len(),
        sram_budget,
        tile_budget,
        H14_SRAM_BYTES
    );
    let _ = writeln!(out, "; Expected Z3 Verdict: {} (refutation encoding: unsat = PROVEN SAFE, sat = VIOLATION WITNESS)", expected_verdict.as_str());
    let _ = writeln!(out, "; ============================================================================");
    let _ = writeln!(out, "(set-logic QF_BV)");
    if request_counterexample_values {
        let _ = writeln!(out, "(set-option :produce-models true)");
    }
    let _ = writeln!(out);
    let _ = writeln!(out, "; Hardware & schedule constants (64-bit unsigned bit-vectors)");
    let _ = writeln!(out, "(define-fun H14_SRAM_LIMIT () (_ BitVec 64) {})", bv64(hard_limit));
    let _ = writeln!(out, "(define-fun H14_SRAM_BUDGET () (_ BitVec 64) {})", bv64(sram_budget));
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
        "(define-fun lifetime_bad ((t0 (_ BitVec 32)) (t1 (_ BitVec 32))) Bool (bvugt t0 t1))"
    );
    let _ = writeln!(
        out,
        "(define-fun spans_overlap ((a (_ BitVec 64)) (o1 (_ BitVec 64)) (l1 (_ BitVec 64)) (o2 (_ BitVec 64)) (l2 (_ BitVec 64))) Bool (and (in_range a o1 l1) (in_range a o2 l2)))"
    );
    let _ = writeln!(
        out,
        "(define-fun span_bad_cap ((a (_ BitVec 64)) (off (_ BitVec 64)) (len (_ BitVec 64)) (cap (_ BitVec 64))) Bool (or (= len BV64_ZERO) (bvult (bvadd off len) off) (bvugt (bvadd off len) H14_SRAM_LIMIT) (bvugt (bvadd off len) cap) (not (= (bvand off H14_ALIGN_MASK) BV64_ZERO)) (not (= (bvand len H14_ALIGN_MASK) BV64_ZERO)) (and (in_range a off len) (bvuge a H14_SRAM_LIMIT))))"
    );
    let _ = writeln!(
        out,
        "(define-fun span_bad ((a (_ BitVec 64)) (off (_ BitVec 64)) (len (_ BitVec 64))) Bool (span_bad_cap a off len H14_TILE_BUDGET))"
    );
    let _ = writeln!(out);
    let _ = writeln!(out, "; Universal refutation witness variables (any execution step, any 64-bit SRAM byte address)");
    let _ = writeln!(out, "(declare-const step (_ BitVec 32))");
    let _ = writeln!(out, "(declare-const addr (_ BitVec 64))");
    let _ = writeln!(out);

    let mut violation_terms: Vec<String> = Vec::new();
    let mut total_allocations = 0usize;
    let mut overlap_pairs_checked = 0usize;

    // 1. Zero AGX GPU VRAM, valid alignment/budget invariants & non-empty tile schedule check.
    let vram_const = bv64(schedule.report.agx_gpu_vram_bytes as u64);
    if schedule.report.gpu_mem_limit_pct != 0 {
        let _ = writeln!(out, "(define-fun v_agx_vram () Bool true)");
    } else {
        let _ = writeln!(out, "(define-fun v_agx_vram () Bool (not (= {vram_const} BV64_ZERO)))");
    }
    violation_terms.push("v_agx_vram".to_string());
    if !align_valid || !budget_valid || !tile_budget_valid || !peak_valid {
        let _ = writeln!(out, "(define-fun v_config_invalid () Bool true)");
        violation_terms.push("v_config_invalid".to_string());
    }
    if schedule.tiles.is_empty() {
        let _ = writeln!(out, "(define-fun v_empty_tiles () Bool true)");
        violation_terms.push("v_empty_tiles".to_string());
    }

    // 2. Per-tile buffer bounds, alignment, lifetime monotonicity, overflow, and pairwise live non-aliasing.
    for (t_idx, tile) in schedule.tiles.iter().enumerate() {
        let _ = writeln!(
            out,
            "; --- Tile {} (slot {t_idx}): ops {}..{} bank_base={} B peak_sram={} B allocs={} ---",
            tile.tile_index,
            tile.op_start,
            tile.op_end,
            tile.sram_bank_base_offset,
            tile.peak_sram_bytes,
            tile.sram_allocations.len()
        );

        let bank_base_u64 = tile.sram_bank_base_offset as u64;
        let sym_bank = format!("t{t_idx}_bank_base");
        let _ = writeln!(
            out,
            "(define-fun {sym_bank} () (_ BitVec 64) {})",
            bv64(bank_base_u64)
        );
        let mut tile_meta_checks = vec![
            format!("(not (= (bvand {sym_bank} H14_ALIGN_MASK) BV64_ZERO))"),
            format!("(bvugt {} H14_TILE_BUDGET)", bv64(tile.peak_sram_bytes as u64)),
        ];
        match tile.sram_bank_base_offset.checked_add(tile.peak_sram_bytes) {
            Some(phys_peak) => {
                tile_meta_checks.push(format!(
                    "(bvugt {} H14_SRAM_BUDGET)",
                    bv64(phys_peak as u64)
                ));
                tile_meta_checks.push(format!(
                    "(bvugt {} H14_SRAM_LIMIT)",
                    bv64(phys_peak as u64)
                ));
            }
            None => tile_meta_checks.push("true".to_string()),
        }
        if tile.tile_index != t_idx
            || tile.sram_allocations.is_empty()
            || tile.op_start >= tile.op_end
            || (t_idx == 0 && tile.accumulate_partial)
        {
            tile_meta_checks.push("true".to_string());
        }
        if !schedule.config.double_buffer_pingpong || schedule.tiles.len() < 2 {
            tile_meta_checks.push(format!("(not (= {sym_bank} BV64_ZERO))"));
        } else {
            tile_meta_checks.push(format!(
                "(not (or (= {sym_bank} BV64_ZERO) (= {sym_bank} H14_TILE_BUDGET)))"
            ));
        }
        let v_tile_meta = format!("v_tile_{t_idx}_meta");
        let _ = writeln!(
            out,
            "(define-fun {v_tile_meta} () Bool (or {}))",
            tile_meta_checks.join(" ")
        );
        violation_terms.push(v_tile_meta);

        for (i, a) in tile.sram_allocations.iter().enumerate() {
            total_allocations += 1;
            let sym_off = format!("t{t_idx}_b{i}_off");
            let sym_phys = format!("t{t_idx}_b{i}_phys");
            let sym_len = format!("t{t_idx}_b{i}_len");
            let sym_raw = format!("t{t_idx}_b{i}_raw");
            let sym_s0 = format!("t{t_idx}_b{i}_s0");
            let sym_s1 = format!("t{t_idx}_b{i}_s1");
            let v_bounds = format!("v_bounds_t{t_idx}_b{i}");

            let phys_opt = tile.physical_sram_offset(a.sram_offset);
            let phys_u64 = phys_opt.unwrap_or(usize::MAX) as u64;
            let s0_res = u32::try_from(a.start_step);
            let s1_res = u32::try_from(a.end_step);
            let s0_u32 = s0_res.unwrap_or(u32::MAX);
            let s1_u32 = s1_res.unwrap_or(0);

            let _ = writeln!(
                out,
                "(define-fun {sym_off} () (_ BitVec 64) {}) ; buf {} `{}`",
                bv64(a.sram_offset as u64),
                a.buffer_id,
                a.name
            );
            let _ = writeln!(
                out,
                "(define-fun {sym_phys} () (_ BitVec 64) {})",
                bv64(phys_u64)
            );
            let _ = writeln!(
                out,
                "(define-fun {sym_len} () (_ BitVec 64) {})",
                bv64(a.aligned_bytes as u64)
            );
            let _ = writeln!(
                out,
                "(define-fun {sym_raw} () (_ BitVec 64) {})",
                bv64(a.raw_bytes as u64)
            );
            let _ = writeln!(out, "(define-fun {sym_s0} () (_ BitVec 32) {})", bv32(s0_u32));
            let _ = writeln!(out, "(define-fun {sym_s1} () (_ BitVec 32) {})", bv32(s1_u32));

            let mut bound_checks = vec![
                format!("(span_bad addr {sym_off} {sym_len})"),
                format!("(span_bad_cap addr {sym_phys} {sym_len} H14_SRAM_BUDGET)"),
                format!("(bvult {sym_len} {sym_raw})"),
                format!("(lifetime_bad {sym_s0} {sym_s1})"),
            ];
            if phys_opt.is_none() || s0_res.is_err() || s1_res.is_err() {
                bound_checks.push("true".to_string());
            }
            let _ = writeln!(
                out,
                "(define-fun {v_bounds} () Bool (or {}))",
                bound_checks.join(" ")
            );
            violation_terms.push(v_bounds);
        }

        for i in 0..tile.sram_allocations.len() {
            for j in (i + 1)..tile.sram_allocations.len() {
                overlap_pairs_checked += 1;
                let a = &tile.sram_allocations[i];
                let b = &tile.sram_allocations[j];
                let v_ov = format!("v_overlap_t{t_idx}_b{i}_b{j}");
                if let Some(handoff_step) = valid_alias_handoff_step(a, b) {
                    // Valid in-place alias handoff: assert exact offset/size equality in SMT and
                    // verify no overlap occurs outside the single handoff step.
                    let _ = writeln!(
                        out,
                        "(define-fun {v_ov} () Bool (or (not (= t{t_idx}_b{i}_off t{t_idx}_b{j}_off)) (not (= t{t_idx}_b{i}_len t{t_idx}_b{j}_len)) (and (live_at step t{t_idx}_b{i}_s0 t{t_idx}_b{i}_s1) (live_at step t{t_idx}_b{j}_s0 t{t_idx}_b{j}_s1) (not (= step {})) (in_range addr t{t_idx}_b{i}_off t{t_idx}_b{i}_len) (in_range addr t{t_idx}_b{j}_off t{t_idx}_b{j}_len))))",
                        bv32(handoff_step)
                    );
                } else {
                    // Distinct buffers (or invalid/shifted alias): MUST NEVER share any byte at any live step.
                    let _ = writeln!(
                        out,
                        "(define-fun {v_ov} () Bool (and (live_at step t{t_idx}_b{i}_s0 t{t_idx}_b{i}_s1) (live_at step t{t_idx}_b{j}_s0 t{t_idx}_b{j}_s1) (in_range addr t{t_idx}_b{i}_off t{t_idx}_b{i}_len) (in_range addr t{t_idx}_b{j}_off t{t_idx}_b{j}_len)))"
                    );
                }
                violation_terms.push(v_ov);
            }
        }
        let _ = writeln!(out);
    }

    // 2a. Top-level static SRAM plan (`schedule.allocations`, serialized to HWX Section 7).
    let _ = writeln!(
        out,
        "; --- Top-Level Static SRAM Plan ({} allocs) ---",
        schedule.allocations.len()
    );
    if schedule.allocations.is_empty() {
        let _ = writeln!(out, "(define-fun v_sched_allocs_empty () Bool true)");
        violation_terms.push("v_sched_allocs_empty".to_string());
    } else {
        for (i, a) in schedule.allocations.iter().enumerate() {
            let sym_off = format!("sp_b{i}_off");
            let sym_len = format!("sp_b{i}_len");
            let sym_raw = format!("sp_b{i}_raw");
            let sym_s0 = format!("sp_b{i}_s0");
            let sym_s1 = format!("sp_b{i}_s1");
            let v_bounds = format!("v_sp_bounds_b{i}");

            let s0_res = u32::try_from(a.start_step);
            let s1_res = u32::try_from(a.end_step);
            let s0_u32 = s0_res.unwrap_or(u32::MAX);
            let s1_u32 = s1_res.unwrap_or(0);

            let _ = writeln!(
                out,
                "(define-fun {sym_off} () (_ BitVec 64) {}) ; plan buf {} `{}`",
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
                "(define-fun {sym_raw} () (_ BitVec 64) {})",
                bv64(a.raw_bytes as u64)
            );
            let _ = writeln!(out, "(define-fun {sym_s0} () (_ BitVec 32) {})", bv32(s0_u32));
            let _ = writeln!(out, "(define-fun {sym_s1} () (_ BitVec 32) {})", bv32(s1_u32));

            let mut bound_checks = vec![
                format!("(span_bad addr {sym_off} {sym_len})"),
                format!("(bvult {sym_len} {sym_raw})"),
                format!("(lifetime_bad {sym_s0} {sym_s1})"),
            ];
            if s0_res.is_err() || s1_res.is_err() {
                bound_checks.push("true".to_string());
            }
            let _ = writeln!(
                out,
                "(define-fun {v_bounds} () Bool (or {}))",
                bound_checks.join(" ")
            );
            violation_terms.push(v_bounds);
        }
        for i in 0..schedule.allocations.len() {
            for j in (i + 1)..schedule.allocations.len() {
                let a = &schedule.allocations[i];
                let b = &schedule.allocations[j];
                let v_ov = format!("v_sp_overlap_b{i}_b{j}");
                if let Some(handoff_step) = valid_alias_handoff_step(a, b) {
                    let _ = writeln!(
                        out,
                        "(define-fun {v_ov} () Bool (or (not (= sp_b{i}_off sp_b{j}_off)) (not (= sp_b{i}_len sp_b{j}_len)) (and (live_at step sp_b{i}_s0 sp_b{i}_s1) (live_at step sp_b{j}_s0 sp_b{j}_s1) (not (= step {})) (in_range addr sp_b{i}_off sp_b{i}_len) (in_range addr sp_b{j}_off sp_b{j}_len))))",
                        bv32(handoff_step)
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "(define-fun {v_ov} () Bool (and (live_at step sp_b{i}_s0 sp_b{i}_s1) (live_at step sp_b{j}_s0 sp_b{j}_s1) (in_range addr sp_b{i}_off sp_b{i}_len) (in_range addr sp_b{j}_off sp_b{j}_len)))"
                    );
                }
                violation_terms.push(v_ov);
            }
        }
    }
    let _ = writeln!(out);

    // 2b. Cross-tile PingPong bank separation & K-split accumulator invariance obligations.
    if schedule.tiles.len() >= 2 {
        let _ = writeln!(
            out,
            "; --- Cross-Tile Bank Disjointness & K-Split Accumulator Invariance ---"
        );
        for (t_idx, pair) in schedule.tiles.windows(2).enumerate() {
            let cur = &pair[0];
            let nxt = &pair[1];
            let v_cross = format!("v_cross_t{t_idx}_t{}", t_idx + 1);
            let mut checks = Vec::new();
            if nxt.accumulate_partial {
                // Consecutive K-split tiles share an SRAM-resident accumulator and MUST stay on the same bank
                // with matching op/m/n coordinates, contiguous K-ranges, and invariant OpScratch offset/size.
                checks.push(format!("(not (= t{t_idx}_bank_base t{}_bank_base))", t_idx + 1));
                let k_contiguous = cur
                    .k_range
                    .start
                    .checked_add(cur.k_range.len)
                    .is_some_and(|cur_k_end| cur_k_end == nxt.k_range.start);
                if schedule.strategy != TileStrategy::PerOp3d
                    || cur.op_start != nxt.op_start
                    || cur.op_end != nxt.op_end
                    || cur.m_range != nxt.m_range
                    || cur.n_range != nxt.n_range
                    || cur.k_range.len == 0
                    || nxt.k_range.len == 0
                    || !k_contiguous
                {
                    checks.push("true".to_string());
                }
                let cur_acc = cur
                    .sram_allocations
                    .iter()
                    .enumerate()
                    .find(|(_, a)| a.kind == BufferKind::OpScratch);
                let nxt_acc = nxt
                    .sram_allocations
                    .iter()
                    .enumerate()
                    .find(|(_, a)| a.kind == BufferKind::OpScratch);
                match (cur_acc, nxt_acc) {
                    (Some((ci, ca)), Some((ni, na))) => {
                        checks.push(format!(
                            "(not (= t{t_idx}_b{ci}_phys t{}_b{ni}_phys))",
                            t_idx + 1
                        ));
                        checks.push(format!(
                            "(not (= t{t_idx}_b{ci}_len t{}_b{ni}_len))",
                            t_idx + 1
                        ));
                        if ca.raw_bytes != na.raw_bytes {
                            checks.push("true".to_string());
                        }
                        if ca.name.ends_with("_flash_scratch") {
                            let cur_q = cur
                                .sram_allocations
                                .iter()
                                .enumerate()
                                .find(|(_, a)| a.buffer_id == 0);
                            let nxt_q = nxt
                                .sram_allocations
                                .iter()
                                .enumerate()
                                .find(|(_, a)| a.buffer_id == 0);
                            match (cur_q, nxt_q) {
                                (Some((qi, qa)), Some((qj, qb))) => {
                                    checks.push(format!(
                                        "(not (= t{t_idx}_b{qi}_phys t{}_b{qj}_phys))",
                                        t_idx + 1
                                    ));
                                    checks.push(format!(
                                        "(not (= t{t_idx}_b{qi}_len t{}_b{qj}_len))",
                                        t_idx + 1
                                    ));
                                    if qa.raw_bytes != qb.raw_bytes {
                                        checks.push("true".to_string());
                                    }
                                }
                                _ => checks.push("true".to_string()),
                            }
                        }
                    }
                    _ => checks.push("true".to_string()),
                }
            } else if schedule.config.double_buffer_pingpong {
                // Independent adjacent tiles in double-buffered PingPong mode MUST occupy disjoint banks.
                overlap_pairs_checked += 1;
                checks.push(format!("(= t{t_idx}_bank_base t{}_bank_base)", t_idx + 1));
                checks.push(format!(
                    "(spans_overlap addr t{t_idx}_bank_base H14_TILE_BUDGET t{}_bank_base H14_TILE_BUDGET)",
                    t_idx + 1
                ));
                for i in 0..cur.sram_allocations.len() {
                    checks.push(format!(
                        "(spans_overlap addr t{t_idx}_b{i}_phys t{t_idx}_b{i}_len t{}_bank_base H14_TILE_BUDGET)",
                        t_idx + 1
                    ));
                }
                for j in 0..nxt.sram_allocations.len() {
                    checks.push(format!(
                        "(spans_overlap addr t{}_b{j}_phys t{}_b{j}_len t{t_idx}_bank_base H14_TILE_BUDGET)",
                        t_idx + 1,
                        t_idx + 1
                    ));
                }
            }
            if !checks.is_empty() {
                let _ = writeln!(
                    out,
                    "(define-fun {v_cross} () Bool (or {}))",
                    checks.join(" ")
                );
                violation_terms.push(v_cross);
            }
        }
        let _ = writeln!(out);
    }

    // 3. Optional Task Descriptor exact SRAM span bounds, allocation correspondence, and
    //    dst/scratch vs. live src* non-overlap obligations from decoded HWX.
    let mut td_count_checked = 0usize;
    if let Some(hwx) = decoded_hwx {
        let strategy = hwx.tile_strategy();

        let mut tensor_map: BTreeMap<TensorId, &HwxTensorRecord> = BTreeMap::new();
        let mut dup_hwx_tensor_id = false;
        for t in &hwx.generic.tensors {
            if tensor_map.insert(t.tensor_id, t).is_some() {
                dup_hwx_tensor_id = true;
            }
        }

        let mut hwx_meta_bad = hwx.task_descriptors.is_empty()
            || hwx.tiles.len() != schedule.tiles.len()
            || strategy != schedule.strategy
            || hwx.header.agx_gpu_vram_bytes != 0
            || hwx.header.td_count as usize != hwx.task_descriptors.len()
            || hwx.sram_plan.allocations.is_empty()
            || hwx.sram_plan.peak_sram_bytes > hwx.sram_plan.sram_budget_bytes
            || u64::from(hwx.sram_plan.sram_budget_bytes) != sram_budget
            || u64::from(hwx.text_properties.sram_budget_bytes) != sram_budget
            || u64::from(hwx.generic.sram_budget_bytes) != sram_budget
            || dup_hwx_tensor_id;

        if !hwx_meta_bad {
            let mut expected_td_cursor = 0usize;
            for (idx, (sched_tile, hwx_tile)) in
                schedule.tiles.iter().zip(hwx.tiles.iter()).enumerate()
            {
                let expected_td_count = sched_tile.op_end.saturating_sub(sched_tile.op_start);
                if hwx_tile.tile_index as usize != idx
                    || sched_tile.tile_index != idx
                    || hwx_tile.op_start as usize != sched_tile.op_start
                    || hwx_tile.op_end as usize != sched_tile.op_end
                    || hwx_tile.sram_bank_base_offset as usize != sched_tile.sram_bank_base_offset
                    || hwx_tile.accumulate_partial != sched_tile.accumulate_partial
                    || hwx_tile.td_count == 0
                    || hwx_tile.td_count as usize != expected_td_count
                    || hwx_tile.first_td_index as usize != expected_td_cursor
                {
                    hwx_meta_bad = true;
                    break;
                }
                match expected_td_cursor.checked_add(hwx_tile.td_count as usize) {
                    Some(next) => expected_td_cursor = next,
                    None => {
                        hwx_meta_bad = true;
                        break;
                    }
                }
            }
            if expected_td_cursor != hwx.task_descriptors.len() {
                hwx_meta_bad = true;
            }
        }
        if hwx_meta_bad {
            let _ = writeln!(out, "(define-fun v_hwx_meta () Bool true)");
            violation_terms.push("v_hwx_meta".to_string());
        }

        let _ = writeln!(
            out,
            "; --- Decoded HWX Section 7 SramPlan ({} allocs) ---",
            hwx.sram_plan.allocations.len()
        );
        for (i, a) in hwx.sram_plan.allocations.iter().enumerate() {
            let sym_off = format!("hp_b{i}_off");
            let sym_len = format!("hp_b{i}_len");
            let sym_raw = format!("hp_b{i}_raw");
            let sym_s0 = format!("hp_b{i}_s0");
            let sym_s1 = format!("hp_b{i}_s1");
            let v_bounds = format!("v_hp_bounds_b{i}");

            let _ = writeln!(
                out,
                "(define-fun {sym_off} () (_ BitVec 64) {}) ; hwx plan buf {}",
                bv64(u64::from(a.sram_offset)),
                a.buffer_id
            );
            let _ = writeln!(
                out,
                "(define-fun {sym_len} () (_ BitVec 64) {})",
                bv64(u64::from(a.aligned_bytes))
            );
            let _ = writeln!(
                out,
                "(define-fun {sym_raw} () (_ BitVec 64) {})",
                bv64(u64::from(a.raw_bytes))
            );
            let _ = writeln!(
                out,
                "(define-fun {sym_s0} () (_ BitVec 32) {})",
                bv32(a.start_step)
            );
            let _ = writeln!(
                out,
                "(define-fun {sym_s1} () (_ BitVec 32) {})",
                bv32(a.end_step)
            );
            let _ = writeln!(
                out,
                "(define-fun {v_bounds} () Bool (or (span_bad addr {sym_off} {sym_len}) (bvult {sym_len} {sym_raw}) (lifetime_bad {sym_s0} {sym_s1})))"
            );
            violation_terms.push(v_bounds);
        }
        for i in 0..hwx.sram_plan.allocations.len() {
            for j in (i + 1)..hwx.sram_plan.allocations.len() {
                let a = &hwx.sram_plan.allocations[i];
                let b = &hwx.sram_plan.allocations[j];
                let v_ov = format!("v_hp_overlap_b{i}_b{j}");
                if let Some(handoff_step) = valid_hwx_alias_handoff_step(a, b) {
                    let _ = writeln!(
                        out,
                        "(define-fun {v_ov} () Bool (or (not (= hp_b{i}_off hp_b{j}_off)) (not (= hp_b{i}_len hp_b{j}_len)) (and (live_at step hp_b{i}_s0 hp_b{i}_s1) (live_at step hp_b{j}_s0 hp_b{j}_s1) (not (= step {})) (in_range addr hp_b{i}_off hp_b{i}_len) (in_range addr hp_b{j}_off hp_b{j}_len))))",
                        bv32(handoff_step)
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "(define-fun {v_ov} () Bool (and (live_at step hp_b{i}_s0 hp_b{i}_s1) (live_at step hp_b{j}_s0 hp_b{j}_s1) (in_range addr hp_b{i}_off hp_b{i}_len) (in_range addr hp_b{j}_off hp_b{j}_len)))"
                    );
                }
                violation_terms.push(v_ov);
            }
        }
        let _ = writeln!(out);

        let _ = writeln!(
            out,
            "; --- Decoded HWX Task Descriptor Exact SRAM Span & Non-Overlap Checks ({} TDs) ---",
            hwx.task_descriptors.len()
        );
        let mut last_flash_first_kv_bc: Option<usize> = None;
        for (td_pos, td) in hwx.task_descriptors.iter().enumerate() {
            if td.opcode == OpOpcode::FlashAttention && (td.subop_flags & (1 << 3)) != 0 {
                last_flash_first_kv_bc = Some(td.tile_k_len as usize);
            }
            td_count_checked += 1;
            let v_td = format!("v_td_{td_pos}_sram");
            let mut sub_checks: Vec<String> = Vec::new();

            let tile_opt = schedule
                .tiles
                .iter()
                .find(|t| t.tile_index == td.tile_index as usize);
            let hwx_tile_opt = hwx.tiles.iter().find(|t| t.tile_index == td.tile_index);
            if tile_opt.is_none() || hwx_tile_opt.is_none() {
                sub_checks.push("true".to_string());
            }
            if let Some(hwx_tile) = hwx_tile_opt {
                let first = hwx_tile.first_td_index as usize;
                let end = first.saturating_add(hwx_tile.td_count as usize);
                if td_pos < first || td_pos >= end {
                    sub_checks.push("true".to_string());
                }
            }
            if let (Some(tile), Some(hwx_tile)) = (tile_opt, hwx_tile_opt)
                && tile.sram_bank_base_offset != hwx_tile.sram_bank_base_offset as usize
            {
                sub_checks.push("true".to_string());
            }

            let spans = match td_operand_sram_spans_with_map(td, &tensor_map, strategy, eff_align) {
                Ok(s) => s,
                Err(_) => {
                    sub_checks.push("true".to_string());
                    td.min_operand_sram_spans().unwrap_or((
                        eff_align as u64,
                        (td.src1_tensor_id != HWX_NO_ID).then_some(eff_align as u64),
                        (td.src2_tensor_id != HWX_NO_ID).then_some(eff_align as u64),
                        eff_align as u64,
                    ))
                }
            };
            let (src0_span, src1_span, src2_span, dst_span) = spans;

            let bank_base = tile_opt.map_or(0u64, |t| t.sram_bank_base_offset as u64);

            // Helper: verify one TD operand's exact span against both H14_TILE_BUDGET (bank-local)
            // and H14_SRAM_BUDGET/H14_SRAM_LIMIT (physical), plus exact SramPlan slot correspondence.
            let verify_operand =
                |sub_checks: &mut Vec<String>,
                 slot: OperandSlot,
                 tid: u32,
                 td_off: u32,
                 exact_span: u64|
                 -> (u32, u64, u64, Option<&SramAllocation>) {
                    let td_off_u64 = u64::from(td_off);
                    let mut eff_len = exact_span;
                    let mut matched_alloc: Option<&SramAllocation> = None;

                    if let Some(tile) = tile_opt {
                        if let Some(alloc) = tile.allocation_for_operand(
                            schedule.strategy,
                            td.opcode,
                            slot,
                            TensorId(tid),
                        ) {
                            matched_alloc = Some(alloc);
                            let alloc_len = alloc.aligned_bytes as u64;
                            eff_len = exact_span.max(alloc_len);
                            match tile.physical_sram_offset(alloc.sram_offset) {
                                Some(exp_phys) => {
                                    sub_checks.push(format!(
                                        "(not (= {} {}))",
                                        bv64(td_off_u64),
                                        bv64(exp_phys as u64)
                                    ));
                                }
                                None => sub_checks.push("true".to_string()),
                            }
                            sub_checks.push(format!(
                                "(bvult {} {})",
                                bv64(alloc_len),
                                bv64(exact_span)
                            ));
                        } else {
                            sub_checks.push("true".to_string());
                        }
                    }

                    if td_off_u64 < bank_base {
                        sub_checks.push("true".to_string());
                    } else {
                        sub_checks.push(format!(
                            "(span_bad addr {} {})",
                            bv64(td_off_u64 - bank_base),
                            bv64(eff_len)
                        ));
                    }
                    sub_checks.push(format!(
                        "(span_bad_cap addr {} {} H14_SRAM_BUDGET)",
                        bv64(td_off_u64),
                        bv64(eff_len)
                    ));
                    (tid, td_off_u64, eff_len, matched_alloc)
                };

            let src0_info = verify_operand(
                &mut sub_checks,
                OperandSlot::Src0,
                td.src0_tensor_id,
                td.src0_sram_offset,
                src0_span,
            );
            let src1_info = if td.src1_tensor_id != HWX_NO_ID {
                let len = src1_span.unwrap_or_else(|| {
                    sub_checks.push("true".to_string());
                    eff_align as u64
                });
                Some(verify_operand(
                    &mut sub_checks,
                    OperandSlot::Src1,
                    td.src1_tensor_id,
                    td.src1_sram_offset,
                    len,
                ))
            } else {
                None
            };
            let src2_info = if td.src2_tensor_id != HWX_NO_ID {
                let len = src2_span.unwrap_or_else(|| {
                    sub_checks.push("true".to_string());
                    eff_align as u64
                });
                Some(verify_operand(
                    &mut sub_checks,
                    OperandSlot::Src2,
                    td.src2_tensor_id,
                    td.src2_sram_offset,
                    len,
                ))
            } else {
                None
            };
            let dst_info = verify_operand(
                &mut sub_checks,
                OperandSlot::Dst,
                td.dst_tensor_id,
                td.dst_sram_offset,
                dst_span,
            );

            // Check valid same-dtype in-place handoff between src0 and dst.
            let opcode_inplace_flagged = match td.opcode {
                OpOpcode::Activation => (td.subop_flags & (1 << 4)) != 0,
                OpOpcode::ResidualAdd => (td.subop_flags & (1 << 1)) != 0,
                _ => false,
            };
            let dst_aliases_src0 = opcode_inplace_flagged
                && td.input_dtype == td.output_dtype
                && src0_info.1 == dst_info.1
                && src0_info.2 == dst_info.2
                && match (src0_info.3, dst_info.3) {
                    (Some(a), Some(b)) => valid_alias_handoff_step(a, b).is_some(),
                    _ => false,
                };

            let src0_shares_src1 = src1_info.is_some_and(|s1| {
                s1.0 == src0_info.0
                    && s1.1 == src0_info.1
                    && s1.2 == src0_info.2
                    && (schedule.strategy != TileStrategy::PerOp3d
                        || td.opcode == OpOpcode::ResidualAdd)
            });

            // Assert non-overlap between dst and live src* operands (except valid in-place handoff).
            if !dst_aliases_src0 {
                overlap_pairs_checked += 1;
                sub_checks.push(format!(
                    "(spans_overlap addr {} {} {} {})",
                    bv64(dst_info.1),
                    bv64(dst_info.2),
                    bv64(src0_info.1),
                    bv64(src0_info.2)
                ));
            }
            if let Some(s1) = src1_info
                && !(dst_aliases_src0 && src0_shares_src1)
            {
                overlap_pairs_checked += 1;
                sub_checks.push(format!(
                    "(spans_overlap addr {} {} {} {})",
                    bv64(dst_info.1),
                    bv64(dst_info.2),
                    bv64(s1.1),
                    bv64(s1.2)
                ));
            }
            if let Some(s2) = src2_info {
                overlap_pairs_checked += 1;
                sub_checks.push(format!(
                    "(spans_overlap addr {} {} {} {})",
                    bv64(dst_info.1),
                    bv64(dst_info.2),
                    bv64(s2.1),
                    bv64(s2.2)
                ));
            }

            // Assert distinct input operand allocations never silently alias in SRAM.
            // PerOp3d MatMulConv1x1/DepthwiseConv1d unconditionally enforce non-overlap between
            // src0, src1, and src2 even for self-operand graphs (e.g. X @ X^T).
            if let Some(s1) = src1_info
                && !src0_shares_src1
            {
                overlap_pairs_checked += 1;
                sub_checks.push(format!(
                    "(spans_overlap addr {} {} {} {})",
                    bv64(src0_info.1),
                    bv64(src0_info.2),
                    bv64(s1.1),
                    bv64(s1.2)
                ));
            }
            if let Some(s2) = src2_info {
                let src0_shares_src2 = s2.0 == src0_info.0
                    && s2.1 == src0_info.1
                    && s2.2 == src0_info.2
                    && schedule.strategy != TileStrategy::PerOp3d;
                if !src0_shares_src2 {
                    overlap_pairs_checked += 1;
                    sub_checks.push(format!(
                        "(spans_overlap addr {} {} {} {})",
                        bv64(src0_info.1),
                        bv64(src0_info.2),
                        bv64(s2.1),
                        bv64(s2.2)
                    ));
                }
                if let Some(s1) = src1_info {
                    let src1_shares_src2 = s2.0 == s1.0
                        && s2.1 == s1.1
                        && s2.2 == s1.2
                        && td.opcode != OpOpcode::QuantizedMatMul
                        && (schedule.strategy != TileStrategy::PerOp3d
                            || td.opcode == OpOpcode::LayerNorm);
                    if !src1_shares_src2 {
                        overlap_pairs_checked += 1;
                        sub_checks.push(format!(
                            "(spans_overlap addr {} {} {} {})",
                            bv64(s1.1),
                            bv64(s1.2),
                            bv64(s2.1),
                            bv64(s2.2)
                        ));
                    }
                }
            }

            // Verify scratchpad span bounds, allocation correspondence, and non-overlap with all operands.
            if td.scratch_sram_bytes > 0 {
                let sc_off = u64::from(td.scratch_sram_offset);
                let sc_len = u64::from(td.scratch_sram_bytes);
                if let Some(tile) = tile_opt {
                    let sc_alloc = tile
                        .sram_allocations
                        .iter()
                        .find(|a| {
                            a.kind == BufferKind::OpScratch
                                && a.owner_node == Some(NodeId(td.node_id))
                        })
                        .or_else(|| {
                            tile.sram_allocations
                                .iter()
                                .find(|a| a.kind == BufferKind::OpScratch && a.owner_node.is_none())
                        });
                    match sc_alloc.and_then(|a| {
                        tile.physical_sram_offset(a.sram_offset)
                            .map(|phys| (phys as u64, a.aligned_bytes as u64))
                    }) {
                        Some((exp_phys, exp_len)) => {
                            sub_checks.push(format!(
                                "(not (= {} {}))",
                                bv64(sc_off),
                                bv64(exp_phys)
                            ));
                            sub_checks.push(format!(
                                "(not (= {} {}))",
                                bv64(sc_len),
                                bv64(exp_len)
                            ));
                        }
                        None => sub_checks.push("true".to_string()),
                    }
                }
                if sc_off < bank_base {
                    sub_checks.push("true".to_string());
                } else {
                    sub_checks.push(format!(
                        "(span_bad addr {} {})",
                        bv64(sc_off - bank_base),
                        bv64(sc_len)
                    ));
                }
                sub_checks.push(format!(
                    "(span_bad_cap addr {} {} H14_SRAM_BUDGET)",
                    bv64(sc_off),
                    bv64(sc_len)
                ));
                for &(op_off, op_len) in &[
                    (src0_info.1, src0_info.2),
                    (dst_info.1, dst_info.2),
                ] {
                    overlap_pairs_checked += 1;
                    sub_checks.push(format!(
                        "(spans_overlap addr {} {} {} {})",
                        bv64(sc_off),
                        bv64(sc_len),
                        bv64(op_off),
                        bv64(op_len)
                    ));
                }
                if let Some(s1) = src1_info {
                    overlap_pairs_checked += 1;
                    sub_checks.push(format!(
                        "(spans_overlap addr {} {} {} {})",
                        bv64(sc_off),
                        bv64(sc_len),
                        bv64(s1.1),
                        bv64(s1.2)
                    ));
                }
                if let Some(s2) = src2_info {
                    overlap_pairs_checked += 1;
                    sub_checks.push(format!(
                        "(spans_overlap addr {} {} {} {})",
                        bv64(sc_off),
                        bv64(sc_len),
                        bv64(s2.1),
                        bv64(s2.2)
                    ));
                }

                // FlashAttention Obligation 6: verify internal (O_acc, m_i, l_i, S_tile)
                // scratch sub-arena bounds, 64 B alignment, containment, and 6-way non-overlap,
                // plus TD-level pinned Q_tile and scratch invariance across KV-split tiles.
                if td.opcode == OpOpcode::FlashAttention {
                    let (bh_g_opt, br, bc_for_layout, d_head) =
                        if schedule.strategy == TileStrategy::PerOp3d {
                            let is_first_kv = (td.subop_flags & (1 << 3)) != 0;
                            let bc = if is_first_kv {
                                td.tile_k_len as usize
                            } else {
                                last_flash_first_kv_bc.unwrap_or(td.tile_k_len as usize)
                            };
                            if !is_first_kv {
                                if td_pos == 0 {
                                    sub_checks.push("true".to_string());
                                } else {
                                    let prev_td = &hwx.task_descriptors[td_pos - 1];
                                    if prev_td.opcode != OpOpcode::FlashAttention {
                                        sub_checks.push("true".to_string());
                                    }
                                    sub_checks.push(format!(
                                        "(not (= {} {}))",
                                        bv64(u64::from(td.src0_sram_offset)),
                                        bv64(u64::from(prev_td.src0_sram_offset))
                                    ));
                                    sub_checks.push(format!(
                                        "(not (= {} {}))",
                                        bv64(u64::from(td.scratch_sram_offset)),
                                        bv64(u64::from(prev_td.scratch_sram_offset))
                                    ));
                                    sub_checks.push(format!(
                                        "(not (= {} {}))",
                                        bv64(u64::from(td.scratch_sram_bytes)),
                                        bv64(u64::from(prev_td.scratch_sram_bytes))
                                    ));
                                }
                            }
                            (
                                (td.dim_n as usize).checked_mul(td.tile_n_len as usize),
                                td.tile_m_len as usize,
                                bc,
                                td.dim_w as usize,
                            )
                        } else {
                            (
                                (td.dim_n as usize).checked_mul(td.dim_c as usize),
                                td.dim_h as usize,
                                td.aux_k_or_stride as usize,
                                td.dim_w as usize,
                            )
                        };
                    match bh_g_opt
                        .and_then(|bh_g| flash_attention_scratch_layout(bh_g, br, bc_for_layout, d_head))
                    {
                        Some(layout) => {
                            let layout_total = layout.total_bytes as u64;
                            sub_checks.push(format!(
                                "(bvult {} {})",
                                bv64(sc_len),
                                bv64(layout_total)
                            ));
                            let sub_arenas = [
                                (layout.off_o_acc as u64, layout.len_o_acc as u64),
                                (layout.off_m as u64, layout.len_m as u64),
                                (layout.off_l as u64, layout.len_l as u64),
                                (layout.off_s as u64, layout.len_s as u64),
                            ];
                            let mut phys_arenas = [(0u64, 0u64); 4];
                            for (idx, &(rel_off, sub_len)) in sub_arenas.iter().enumerate() {
                                match sc_off.checked_add(rel_off) {
                                    Some(phys_off) => {
                                        phys_arenas[idx] = (phys_off, sub_len);
                                        if phys_off < bank_base {
                                            sub_checks.push("true".to_string());
                                        } else {
                                            sub_checks.push(format!(
                                                "(span_bad addr {} {})",
                                                bv64(phys_off - bank_base),
                                                bv64(sub_len)
                                            ));
                                        }
                                        sub_checks.push(format!(
                                            "(span_bad_cap addr {} {} H14_SRAM_BUDGET)",
                                            bv64(phys_off),
                                            bv64(sub_len)
                                        ));
                                        match rel_off.checked_add(sub_len) {
                                            Some(rel_end) => {
                                                sub_checks.push(format!(
                                                    "(bvugt {} {})",
                                                    bv64(rel_end),
                                                    bv64(sc_len)
                                                ));
                                            }
                                            None => sub_checks.push("true".to_string()),
                                        }
                                    }
                                    None => sub_checks.push("true".to_string()),
                                }
                            }
                            for i in 0..4 {
                                for j in (i + 1)..4 {
                                    overlap_pairs_checked += 1;
                                    sub_checks.push(format!(
                                        "(spans_overlap addr {} {} {} {})",
                                        bv64(phys_arenas[i].0),
                                        bv64(phys_arenas[i].1),
                                        bv64(phys_arenas[j].0),
                                        bv64(phys_arenas[j].1)
                                    ));
                                }
                            }
                        }
                        None => sub_checks.push("true".to_string()),
                    }
                }
            } else {
                if td.opcode == OpOpcode::FlashAttention {
                    sub_checks.push("true".to_string());
                }
                sub_checks.push(format!(
                    "(not (= {} BV64_ZERO))",
                    bv64(u64::from(td.scratch_sram_offset))
                ));
                if let Some(tile) = tile_opt
                    && tile.sram_allocations.iter().any(|a| {
                        a.kind == BufferKind::OpScratch
                            && a.aligned_bytes > 0
                            && (a.owner_node == Some(NodeId(td.node_id)) || a.owner_node.is_none())
                    })
                {
                    sub_checks.push("true".to_string());
                }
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

/// Intentionally corrupt a valid [`TileSchedule`] by inverting one allocation's lifetime
/// (`start_step > end_step`), which previously vacuously disabled `live_at` pairwise checks
/// and produced a false `unsat`. Must return `sat` under Z3.
#[must_use]
pub fn mutate_schedule_inject_inverted_lifetime(valid: &TileSchedule) -> TileSchedule {
    let mut mutated = valid.clone();
    mutated.graph_name = format!("{}_MUTATED_INVERTED_LIFETIME", valid.graph_name);
    if let Some(tile) = mutated.tiles.first_mut()
        && let Some(alloc) = tile.sram_allocations.first_mut()
    {
        alloc.start_step = alloc.end_step.saturating_add(3);
    }
    mutated
}

/// Intentionally corrupt a decoded [`DecodedHwx`] by placing the first Task Descriptor's
/// `dst_sram_offset` at `32 MiB - 64 B` (`0x01ff_ffc0`), where the starting offset is
/// `64 B`-aligned and `< 32 MiB` yet `dst_sram_offset + dst_bytes > 32 MiB`. Must return `sat`.
#[must_use]
pub fn mutate_hwx_inject_td_dst_oob_32mib(valid: &DecodedHwx) -> DecodedHwx {
    let mut mutated = valid.clone();
    if let Some(td) = mutated.task_descriptors.first_mut() {
        td.dst_sram_offset = (H14_HARD_SRAM_LIMIT_BYTES - 64) as u32;
    }
    mutated
}

/// Intentionally corrupt a PingPong [`TileSchedule`] by collapsing every tile's
/// `sram_bank_base_offset` to `0`, injecting a Bank 0 / Bank 1 cross-tile collision. Must return `sat`.
#[must_use]
pub fn mutate_schedule_inject_pingpong_bank_collision(valid: &TileSchedule) -> TileSchedule {
    let mut mutated = valid.clone();
    mutated.graph_name = format!("{}_MUTATED_PINGPONG_COLLISION", valid.graph_name);
    for tile in &mut mutated.tiles {
        tile.sram_bank_base_offset = 0;
    }
    mutated
}

/// Intentionally corrupt a K-split / KV-split [`TileSchedule`] by shifting the first
/// `accumulate_partial` tile's allocations by `+64 B`, breaking persistent accumulator
/// (`OpScratch` / pinned `Q_tile`) invariance. Must return `sat`.
#[must_use]
pub fn mutate_schedule_inject_persist_accum_drift(valid: &TileSchedule) -> TileSchedule {
    let mut mutated = valid.clone();
    mutated.graph_name = format!("{}_MUTATED_PERSIST_ACCUM_DRIFT", valid.graph_name);
    if let Some(tile) = mutated.tiles.iter_mut().find(|t| t.accumulate_partial) {
        for alloc in &mut tile.sram_allocations {
            alloc.sram_offset = alloc.sram_offset.saturating_add(64);
        }
        tile.peak_sram_bytes = tile.peak_sram_bytes.saturating_add(64);
    }
    mutated
}

/// Intentionally corrupt a decoded [`DecodedHwx`] containing a `QuantizedMatMul` TD by aliasing
/// `src2_sram_offset` (`scale_zero`) onto `src1_sram_offset` (`weight_q4`). Must return `sat`.
#[must_use]
pub fn mutate_hwx_inject_quant_scale_alias(valid: &DecodedHwx) -> DecodedHwx {
    let mut mutated = valid.clone();
    if let Some(td) = mutated
        .task_descriptors
        .iter_mut()
        .find(|td| td.opcode == OpOpcode::QuantizedMatMul)
    {
        td.src2_sram_offset = td.src1_sram_offset;
    }
    mutated
}

/// Intentionally corrupt a decoded [`DecodedHwx`] containing a `FlashAttention` TD by shrinking
/// its `scratch_sram_bytes` by `-64 B` below the required `(O_acc, m_i, l_i, S_tile)` layout.
/// Must return `sat`.
#[must_use]
pub fn mutate_hwx_inject_flash_scratch_underflow(valid: &DecodedHwx) -> DecodedHwx {
    let mut mutated = valid.clone();
    if let Some(td) = mutated
        .task_descriptors
        .iter_mut()
        .find(|td| td.opcode == OpOpcode::FlashAttention)
    {
        td.scratch_sram_bytes = td.scratch_sram_bytes.saturating_sub(64);
    }
    mutated
}

/// Compile canonical workloads and emit the full `QF_BV` SRAM safety `.smt2` suite into `out_dir`:
///
/// 1. `audio_dsp_sram_safety.smt2` (`unsat`) — Soz 16 kHz / 20 ms voice-enhancement + VAD micro-block
/// 2. `stencil_5op_sram_safety.smt2` (`unsat`) — 5-op StencilANE block with HWX TD checks
/// 3. `tiled_mnk_sram_safety.smt2` (`unsat`) — Multi-tile 3D `(M, N, K)` MatMul under tight SRAM cap
/// 4. `pingpong_double_buf_sram_safety.smt2` (`unsat`) — Double-buffered Bank 0 / Bank 1 PingPong proof
/// 5. `negative_overlap_witness.smt2` (`sat`) — Mutated overlapping-tile negative soundness check
/// 6. `negative_oob_32mib_witness.smt2` (`sat`) — Mutated `> 32 MiB` out-of-bounds negative check
/// 7. `negative_inverted_lifetime_witness.smt2` (`sat`) — Mutated `start_step > end_step` witness
/// 8. `negative_td_dst_oob_32mib_witness.smt2` (`sat`) — Mutated TD `dst_sram_offset = 32 MiB - 64` OOB witness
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

    // 4. Double-buffered PingPong Bank 0 / Bank 1 multi-tile schedule (32 KiB total = 2x 16 KiB)
    let mut pp_cfg = SchedulerConfig::with_sram_budget(32 * 1024);
    pp_cfg.double_buffer_pingpong = true;
    let pp_sched =
        schedule_graph(&tiled_graph, &pp_cfg).map_err(|e| io::Error::other(e.to_string()))?;
    let pp_hwx = compile_and_emit(&tiled_graph, &pp_sched, &EmitConfig::m2_h14_default())
        .map_err(|e| io::Error::other(e.to_string()))?;

    // 4a. Tiled PingPong FlashAttention-2 (GQA + Causal + ALiBi, Bank 0 / Bank 1)
    let mut b_fa = H14GraphBuilder::new("flash_attn_pingpong_smt");
    let fa_q = b_fa
        .input("q", TensorShape::nchw(1, 4, 24, 32), DType::Fp16)
        .map_err(|e| io::Error::other(e.to_string()))?;
    let fa_k = b_fa
        .input("k", TensorShape::nchw(1, 2, 32, 32), DType::Fp16)
        .map_err(|e| io::Error::other(e.to_string()))?;
    let fa_v = b_fa
        .input("v", TensorShape::nchw(1, 2, 32, 32), DType::Fp16)
        .map_err(|e| io::Error::other(e.to_string()))?;
    let fa_o = b_fa
        .flash_attention(
            "fa",
            fa_q,
            fa_k,
            fa_v,
            1.0 / 32.0f32.sqrt(),
            AttentionMaskKind::Causal,
            0,
            true,
            DType::Fp16,
        )
        .map_err(|e| io::Error::other(e.to_string()))?;
    b_fa.mark_output(fa_o)
        .map_err(|e| io::Error::other(e.to_string()))?;
    let fa_graph = b_fa.build().map_err(|e| io::Error::other(e.to_string()))?;
    let mut fa_cfg = SchedulerConfig::with_sram_budget(32 * 1024);
    fa_cfg.double_buffer_pingpong = true;
    let fa_sched =
        schedule_graph(&fa_graph, &fa_cfg).map_err(|e| io::Error::other(e.to_string()))?;
    let fa_hwx = compile_and_emit(&fa_graph, &fa_sched, &EmitConfig::m2_h14_default())
        .map_err(|e| io::Error::other(e.to_string()))?;

    // 4b. K-split PingPong W4A16 QuantizedMatMul (Int4Sym, G=64)
    let (qm_m, qm_k, qm_n) = (16, 256, 64);
    let qm_g = QuantGroupSize::G64.resolve(qm_k);
    let k_groups = qm_k / qm_g;
    let raw_w: Vec<f32> = (0..(qm_n * qm_k))
        .map(|i| (((i * 17 + 5) % 29) as f32 - 14.0) * 0.03)
        .collect();
    let (q4, sz) = quantize_weight_int4_grouped(&raw_w, qm_n, qm_k, qm_g, false)
        .map_err(|e| io::Error::other(e.to_string()))?;
    let mut b_qm = H14GraphBuilder::new("quant_matmul_int4_smt");
    let qm_a = b_qm
        .input("a", TensorShape::matrix2d(qm_m, qm_k), DType::Fp16)
        .map_err(|e| io::Error::other(e.to_string()))?;
    let qm_w = b_qm
        .weight("w_q4", TensorShape::matrix2d(qm_n, qm_k), DType::Int4Sym, Some(q4))
        .map_err(|e| io::Error::other(e.to_string()))?;
    let qm_sz = b_qm
        .weight("sz", TensorShape::nchw(1, k_groups, 1, qm_n), DType::Fp16, Some(sz))
        .map_err(|e| io::Error::other(e.to_string()))?;
    let qm_y = b_qm
        .quantized_matmul(
            "qmm",
            qm_a,
            qm_w,
            qm_sz,
            None,
            QuantGroupSize::G64,
            true,
            1.0,
            1.0,
            DType::Fp16,
        )
        .map_err(|e| io::Error::other(e.to_string()))?;
    b_qm.mark_output(qm_y)
        .map_err(|e| io::Error::other(e.to_string()))?;
    let qm_graph = b_qm.build().map_err(|e| io::Error::other(e.to_string()))?;
    let mut qm_cfg = SchedulerConfig::with_sram_budget(16 * 1024);
    qm_cfg.double_buffer_pingpong = true;
    let qm_sched =
        schedule_graph(&qm_graph, &qm_cfg).map_err(|e| io::Error::other(e.to_string()))?;
    let qm_hwx = compile_and_emit(&qm_graph, &qm_sched, &EmitConfig::m2_h14_default())
        .map_err(|e| io::Error::other(e.to_string()))?;

    // 5..12. Mutated negative soundness witnesses
    let overlap_sched = mutate_schedule_inject_overlap(&audio_sched);
    let oob_sched = mutate_schedule_inject_oob_32mib(&audio_sched);
    let inv_life_sched = mutate_schedule_inject_inverted_lifetime(&audio_sched);
    let td_oob_hwx = mutate_hwx_inject_td_dst_oob_32mib(audio_hwx.decoded());
    let pp_collision_sched = mutate_schedule_inject_pingpong_bank_collision(&fa_sched);
    let accum_drift_sched = mutate_schedule_inject_persist_accum_drift(&fa_sched);
    let quant_alias_hwx = mutate_hwx_inject_quant_scale_alias(qm_hwx.decoded());
    let flash_underflow_hwx = mutate_hwx_inject_flash_scratch_underflow(fa_hwx.decoded());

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
            "pingpong_double_buf_sram_safety.smt2",
            export_schedule_safety_smt2(
                "pingpong_double_buf_sram_safety",
                &pp_sched,
                Some(pp_hwx.decoded()),
                ExpectedSmtVerdict::Unsat,
                false,
            ),
        ),
        (
            "flash_attn_pingpong_sram_safety.smt2",
            export_schedule_safety_smt2(
                "flash_attn_pingpong_sram_safety",
                &fa_sched,
                Some(fa_hwx.decoded()),
                ExpectedSmtVerdict::Unsat,
                false,
            ),
        ),
        (
            "quant_matmul_int4_sram_safety.smt2",
            export_schedule_safety_smt2(
                "quant_matmul_int4_sram_safety",
                &qm_sched,
                Some(qm_hwx.decoded()),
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
        (
            "negative_inverted_lifetime_witness.smt2",
            export_schedule_safety_smt2(
                "negative_inverted_lifetime_witness",
                &inv_life_sched,
                None,
                ExpectedSmtVerdict::Sat,
                true,
            ),
        ),
        (
            "negative_td_dst_oob_32mib_witness.smt2",
            export_schedule_safety_smt2(
                "negative_td_dst_oob_32mib_witness",
                &audio_sched,
                Some(&td_oob_hwx),
                ExpectedSmtVerdict::Sat,
                true,
            ),
        ),
        (
            "negative_pingpong_bank_collision_witness.smt2",
            export_schedule_safety_smt2(
                "negative_pingpong_bank_collision_witness",
                &pp_collision_sched,
                None,
                ExpectedSmtVerdict::Sat,
                true,
            ),
        ),
        (
            "negative_persist_accum_drift_witness.smt2",
            export_schedule_safety_smt2(
                "negative_persist_accum_drift_witness",
                &accum_drift_sched,
                None,
                ExpectedSmtVerdict::Sat,
                true,
            ),
        ),
        (
            "negative_quant_scale_alias_witness.smt2",
            export_schedule_safety_smt2(
                "negative_quant_scale_alias_witness",
                &qm_sched,
                Some(&quant_alias_hwx),
                ExpectedSmtVerdict::Sat,
                true,
            ),
        ),
        (
            "negative_flash_scratch_underflow_witness.smt2",
            export_schedule_safety_smt2(
                "negative_flash_scratch_underflow_witness",
                &fa_sched,
                Some(&flash_underflow_hwx),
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
        if let Some(verdict) = run_z3_verdict(&valid.smt2_source) {
            assert_eq!(verdict, "unsat", "valid audio schedule + TDs must prove unsat");
        }

        // Mutated overlap MUST fail Rust's verify_invariants() too and prove sat under Z3.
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
        if let Some(verdict) = run_z3_verdict(&neg_ov.smt2_source) {
            assert_eq!(verdict, "sat", "mutated overlap must return sat");
        }

        // Mutated >32 MiB OOB MUST fail Rust's verify_invariants() too and prove sat under Z3.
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
        if let Some(verdict) = run_z3_verdict(&neg_oob.smt2_source) {
            assert_eq!(verdict, "sat", "mutated >32 MiB OOB must return sat");
        }
    }

    fn run_z3_verdict(smt2: &str) -> Option<String> {
        use std::io::Write as _;
        use std::process::{Command, Stdio};

        let candidates = ["z3", "/home/ubuntu/work/tools/bin/z3"];
        for bin in candidates {
            let mut child = match Command::new(bin)
                .arg("-in")
                .arg("-T:25")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
            {
                Ok(child) => child,
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(e) => panic!("failed to spawn z3 candidate `{bin}`: {e}"),
            };

            let mut stdin = child
                .stdin
                .take()
                .expect("spawned z3 child must have piped stdin");
            stdin
                .write_all(smt2.as_bytes())
                .unwrap_or_else(|e| panic!("failed to write SMT-LIB2 to `{bin}` stdin: {e}"));
            drop(stdin);

            let output = child
                .wait_with_output()
                .unwrap_or_else(|e| panic!("failed waiting for `{bin}` output: {e}"));
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);

            assert!(
                output.status.success()
                    && stderr.trim().is_empty()
                    && !stdout.contains("(error"),
                "z3 (`{bin}`) failed (status={}):\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}",
                output.status
            );

            let non_empty: Vec<&str> = stdout
                .lines()
                .map(str::trim)
                .filter(|line| !line.is_empty())
                .collect();
            let verdicts: Vec<&str> = non_empty
                .iter()
                .copied()
                .filter(|line| matches!(*line, "sat" | "unsat" | "unknown"))
                .collect();
            assert!(
                verdicts.len() == 1 && non_empty.first() == Some(&verdicts[0]),
                "z3 (`{bin}`) emitted unexpected stdout (expected single leading verdict, status={}):\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}",
                output.status
            );
            return Some(verdicts[0].to_string());
        }
        assert!(
            std::env::var_os("OPEN_H14_REQUIRE_Z3").is_none(),
            "OPEN_H14_REQUIRE_Z3 is set but z3 binary was not found"
        );
        None
    }

    #[test]
    fn smt2_catches_td_dst_span_overflow_and_inverted_lifetime_and_proves_pingpong_safe() {
        let g = build_soz_audio_dsp_graph(&AudioDspConfig::soz_16khz_20ms()).unwrap();
        let sched = schedule_graph(&g, &SchedulerConfig::m2_h14_safe()).unwrap();
        let hwx = compile_and_emit(&g, &sched, &EmitConfig::m2_h14_default()).unwrap();

        // 1. Valid schedule + HWX TDs must be UNSAT.
        let valid = export_schedule_safety_smt2(
            "valid_audio_with_tds",
            &sched,
            Some(hwx.decoded()),
            ExpectedSmtVerdict::Unsat,
            false,
        );
        assert!(has_balanced_parens(&valid.smt2_source));
        assert!(valid.smt2_source.contains("(define-fun lifetime_bad"));
        assert!(valid.smt2_source.contains("(define-fun spans_overlap"));
        if let Some(verdict) = run_z3_verdict(&valid.smt2_source) {
            assert_eq!(verdict, "unsat", "valid schedule + TDs must prove unsat");
        }

        // 2. Negative witness: TD dst_sram_offset = 32 MiB - 64 B with dst_bytes > 64 B
        //    overflows 32 MiB SRAM and MUST return SAT (never false unsat!).
        let mut oob_hwx = mutate_hwx_inject_td_dst_oob_32mib(hwx.decoded());
        // Even if the tile's allocation were also relocated to 32 MiB - 64 so correspondence matched,
        // the span_bad_cap check against H14_SRAM_LIMIT catches dst_sram_offset + dst_bytes > 32 MiB.
        assert_eq!(
            oob_hwx.task_descriptors[0].dst_sram_offset,
            (H14_HARD_SRAM_LIMIT_BYTES - 64) as u32
        );
        let neg_td_oob = export_schedule_safety_smt2(
            "neg_td_dst_oob_32mib",
            &sched,
            Some(&oob_hwx),
            ExpectedSmtVerdict::Sat,
            true,
        );
        assert!(has_balanced_parens(&neg_td_oob.smt2_source));
        assert!(neg_td_oob.smt2_source.contains("#x0000000001ffffc0"));
        if let Some(verdict) = run_z3_verdict(&neg_td_oob.smt2_source) {
            assert_eq!(verdict, "sat", "OOB TD dst span must return sat");
        }

        // 2b. Negative witness: TD dst aliases live src0 without valid in-place handoff -> SAT.
        oob_hwx = hwx.decoded().clone();
        let td0 = &mut oob_hwx.task_descriptors[0];
        td0.dst_sram_offset = td0.src0_sram_offset;
        let neg_td_alias = export_schedule_safety_smt2(
            "neg_td_dst_src0_alias",
            &sched,
            Some(&oob_hwx),
            ExpectedSmtVerdict::Sat,
            true,
        );
        assert!(has_balanced_parens(&neg_td_alias.smt2_source));
        if let Some(verdict) = run_z3_verdict(&neg_td_alias.smt2_source) {
            assert_eq!(verdict, "sat", "TD dst aliasing src0 must return sat");
        }

        // 3. Negative witness: inverted lifetime (start_step > end_step) MUST fail Rust verifier
        //    and return SAT under Z3 (never vacuously unsat!).
        let inv_sched = mutate_schedule_inject_inverted_lifetime(&sched);
        assert!(inv_sched.verify_invariants().is_err());
        let neg_inv = export_schedule_safety_smt2(
            "neg_inverted_lifetime",
            &inv_sched,
            None,
            ExpectedSmtVerdict::Sat,
            true,
        );
        assert!(has_balanced_parens(&neg_inv.smt2_source));
        if let Some(verdict) = run_z3_verdict(&neg_inv.smt2_source) {
            assert_eq!(verdict, "sat", "inverted lifetime must return sat");
        }

        // 4. Positive + negative witness for double-buffered PingPong cross-bank proofs.
        let mut b = H14GraphBuilder::new("pp_smt_test");
        let a = b
            .input("a", TensorShape::matrix2d(32, 64), DType::Fp16)
            .unwrap();
        let w = b
            .weight("w", TensorShape::matrix2d(64, 64), DType::Fp16, None)
            .unwrap();
        let y = b.matmul("mm", a, w, None, true, 1.0, DType::Fp16).unwrap();
        b.mark_output(y).unwrap();
        let g_pp = b.build().unwrap();
        let mut pp_cfg = SchedulerConfig::with_sram_budget(32 * 1024);
        pp_cfg.double_buffer_pingpong = true;
        let pp_sched = schedule_graph(&g_pp, &pp_cfg).unwrap();
        let pp_hwx = compile_and_emit(&g_pp, &pp_sched, &EmitConfig::m2_h14_default()).unwrap();

        let pp_valid = export_schedule_safety_smt2(
            "pp_valid",
            &pp_sched,
            Some(pp_hwx.decoded()),
            ExpectedSmtVerdict::Unsat,
            false,
        );
        assert!(has_balanced_parens(&pp_valid.smt2_source));
        if let Some(verdict) = run_z3_verdict(&pp_valid.smt2_source) {
            assert_eq!(verdict, "unsat", "PingPong Bank 0/1 schedule + TDs must prove unsat");
        }

        // Force two independent adjacent PingPong tiles onto the same bank -> SAT.
        let mut pp_bad = pp_sched.clone();
        for tile in &mut pp_bad.tiles {
            tile.sram_bank_base_offset = 0;
        }
        let pp_neg = export_schedule_safety_smt2(
            "pp_bank_collision",
            &pp_bad,
            None,
            ExpectedSmtVerdict::Sat,
            true,
        );
        assert!(has_balanced_parens(&pp_neg.smt2_source));
        if let Some(verdict) = run_z3_verdict(&pp_neg.smt2_source) {
            assert_eq!(verdict, "sat", "colliding PingPong banks must return sat");
        }
    }

    #[test]
    fn smt2_k_split_accumulate_partial_proves_unsat_and_catches_drift_bank_gap_and_tile0() {
        // 32x64 @ 64x64 FP16 under 16 KiB PingPong (8 KiB/bank) forces PerOp3d K-splitting
        // with accumulate_partial == true across consecutive K-tiles.
        let mut b = H14GraphBuilder::new("ksplit_smt_test");
        let a = b
            .input("a", TensorShape::matrix2d(32, 64), DType::Fp16)
            .unwrap();
        let w = b
            .weight("w", TensorShape::matrix2d(64, 64), DType::Fp16, None)
            .unwrap();
        let y = b.matmul("mm", a, w, None, true, 1.0, DType::Fp16).unwrap();
        b.mark_output(y).unwrap();
        let g = b.build().unwrap();

        let mut cfg = SchedulerConfig::with_sram_budget(16 * 1024);
        cfg.double_buffer_pingpong = true;
        let sched = schedule_graph(&g, &cfg).unwrap();
        assert_eq!(sched.strategy, TileStrategy::PerOp3d);
        let p_idx = sched
            .tiles
            .iter()
            .position(|t| t.accumulate_partial)
            .expect("8 KiB/bank budget must emit K-split accumulate_partial tiles");
        assert!(p_idx > 0);

        let hwx = compile_and_emit(&g, &sched, &EmitConfig::m2_h14_default()).unwrap();

        // 1. Valid K-split schedule + HWX TDs must prove UNSAT.
        let valid = export_schedule_safety_smt2(
            "ksplit_valid",
            &sched,
            Some(hwx.decoded()),
            ExpectedSmtVerdict::Unsat,
            false,
        );
        assert!(has_balanced_parens(&valid.smt2_source));
        assert!(
            valid
                .smt2_source
                .contains(&format!("v_cross_t{}_t{p_idx}", p_idx - 1))
        );
        if let Some(verdict) = run_z3_verdict(&valid.smt2_source) {
            assert_eq!(verdict, "unsat", "valid K-split schedule + TDs must prove unsat");
        }

        // 2. Drifting OpScratch offset on a K-split continuation tile (while keeping the tile
        //    locally valid and inside bank budget) MUST return SAT.
        let mut drift = sched.clone();
        let tile_mut = &mut drift.tiles[p_idx];
        for alloc in &mut tile_mut.sram_allocations {
            alloc.sram_offset += 64;
        }
        tile_mut.peak_sram_bytes += 64;
        drift.report.peak_sram_bytes = drift.report.peak_sram_bytes.max(
            tile_mut
                .peak_sram_bytes
                .saturating_mul(2)
                .max(tile_mut.sram_bank_base_offset + tile_mut.peak_sram_bytes),
        );
        assert!(drift.verify_invariants().is_err());
        let neg_drift = export_schedule_safety_smt2(
            "ksplit_scratch_drift",
            &drift,
            None,
            ExpectedSmtVerdict::Sat,
            true,
        );
        assert!(has_balanced_parens(&neg_drift.smt2_source));
        if let Some(verdict) = run_z3_verdict(&neg_drift.smt2_source) {
            assert_eq!(verdict, "sat", "drifted K-split OpScratch offset must return sat");
        }

        // 3. Switching PingPong bank on a K-split continuation tile MUST return SAT.
        let mut bank_flip = sched.clone();
        let bank_cap = bank_flip.config.per_tile_sram_budget();
        let prev_bank = bank_flip.tiles[p_idx - 1].sram_bank_base_offset;
        bank_flip.tiles[p_idx].sram_bank_base_offset = if prev_bank == 0 { bank_cap } else { 0 };
        assert!(bank_flip.verify_invariants().is_err());
        let neg_bank = export_schedule_safety_smt2(
            "ksplit_bank_flip",
            &bank_flip,
            None,
            ExpectedSmtVerdict::Sat,
            true,
        );
        assert!(has_balanced_parens(&neg_bank.smt2_source));
        if let Some(verdict) = run_z3_verdict(&neg_bank.smt2_source) {
            assert_eq!(verdict, "sat", "bank-flipped K-split tile must return sat");
        }

        // 4. Introducing a K-range gap on a K-split continuation tile MUST return SAT.
        let mut k_gap = sched.clone();
        k_gap.tiles[p_idx].k_range.start += 8;
        assert!(k_gap.verify_invariants().is_err());
        let neg_gap = export_schedule_safety_smt2(
            "ksplit_k_gap",
            &k_gap,
            None,
            ExpectedSmtVerdict::Sat,
            true,
        );
        assert!(has_balanced_parens(&neg_gap.smt2_source));
        if let Some(verdict) = run_z3_verdict(&neg_gap.smt2_source) {
            assert_eq!(verdict, "sat", "gapped K-split range must return sat");
        }

        // 5. Setting tiles[0].accumulate_partial = true MUST return SAT.
        let mut bad_t0 = sched.clone();
        bad_t0.tiles[0].accumulate_partial = true;
        assert!(bad_t0.verify_invariants().is_err());
        let neg_t0 = export_schedule_safety_smt2(
            "ksplit_tile0_partial",
            &bad_t0,
            None,
            ExpectedSmtVerdict::Sat,
            true,
        );
        assert!(has_balanced_parens(&neg_t0.smt2_source));
        if let Some(verdict) = run_z3_verdict(&neg_t0.smt2_source) {
            assert_eq!(verdict, "sat", "tiles[0].accumulate_partial must return sat");
        }
    }

    #[test]
    fn smt2_self_operand_x_xt_and_non_vacuous_soundness_guards() {
        // 1. Self-operand PerOp3d X @ X^T: valid distinct src0/src1 -> unsat; aliased src1 -> sat.
        let mut b = H14GraphBuilder::new("self_matmul_smt");
        let x = b
            .input("x", TensorShape::matrix2d(64, 64), DType::Fp16)
            .unwrap();
        let y = b.matmul("x_xt", x, x, None, true, 1.0, DType::Fp16).unwrap();
        b.mark_output(y).unwrap();
        let g_xx = b.build().unwrap();
        let sched_xx = schedule_graph(&g_xx, &SchedulerConfig::with_sram_budget(8 * 1024)).unwrap();
        assert_eq!(sched_xx.strategy, TileStrategy::PerOp3d);
        let hwx_xx = compile_and_emit(&g_xx, &sched_xx, &EmitConfig::m2_h14_default()).unwrap();
        let td0 = &hwx_xx.decoded().task_descriptors[0];
        assert_eq!(td0.src0_tensor_id, td0.src1_tensor_id);
        assert_ne!(td0.src0_sram_offset, td0.src1_sram_offset);

        let xx_valid = export_schedule_safety_smt2(
            "self_matmul_valid",
            &sched_xx,
            Some(hwx_xx.decoded()),
            ExpectedSmtVerdict::Unsat,
            false,
        );
        assert!(has_balanced_parens(&xx_valid.smt2_source));
        if let Some(verdict) = run_z3_verdict(&xx_valid.smt2_source) {
            assert_eq!(verdict, "unsat", "valid PerOp3d X @ X^T must prove unsat");
        }

        let mut xx_aliased = hwx_xx.decoded().clone();
        xx_aliased.task_descriptors[0].src1_sram_offset =
            xx_aliased.task_descriptors[0].src0_sram_offset;
        let xx_neg = export_schedule_safety_smt2(
            "self_matmul_aliased",
            &sched_xx,
            Some(&xx_aliased),
            ExpectedSmtVerdict::Sat,
            true,
        );
        assert!(has_balanced_parens(&xx_neg.smt2_source));
        if let Some(verdict) = run_z3_verdict(&xx_neg.smt2_source) {
            assert_eq!(verdict, "sat", "aliased PerOp3d X @ X^T src1 must return sat");
        }

        // Canonical audio-DSP fixture for non-vacuous SMT soundness guards.
        let g = build_soz_audio_dsp_graph(&AudioDspConfig::soz_16khz_20ms()).unwrap();
        let sched = schedule_graph(&g, &SchedulerConfig::m2_h14_safe()).unwrap();
        let hwx = compile_and_emit(&g, &sched, &EmitConfig::m2_h14_default()).unwrap();

        // 2. Shifted partial alias overlap (b.sram_offset = a.sram_offset + 64 with matching
        //    physical_slot_id & aliased_from) MUST return SAT.
        let mut shifted_alias = sched.clone();
        let alias_idx = shifted_alias.tiles[0]
            .sram_allocations
            .iter()
            .position(|a| a.aliased_from.is_some() && a.aligned_bytes >= 128)
            .expect("audio_dsp schedule must have an in-place alias >= 128 B");
        shifted_alias.tiles[0].sram_allocations[alias_idx].sram_offset += 64;
        shifted_alias.tiles[0].peak_sram_bytes += 64;
        shifted_alias.report.peak_sram_bytes += 64;
        assert!(shifted_alias.verify_invariants().is_err());
        let neg_shifted = export_schedule_safety_smt2(
            "shifted_alias_overlap",
            &shifted_alias,
            None,
            ExpectedSmtVerdict::Sat,
            true,
        );
        assert!(has_balanced_parens(&neg_shifted.smt2_source));
        if let Some(verdict) = run_z3_verdict(&neg_shifted.smt2_source) {
            assert_eq!(verdict, "sat", "shifted partial alias overlap must return sat");
        }

        // 3. Empty tile.sram_allocations (peak_sram_bytes == 0) MUST NOT prove vacuous unsat.
        let mut empty_tile = sched.clone();
        empty_tile.tiles[0].sram_allocations.clear();
        empty_tile.tiles[0].peak_sram_bytes = 0;
        let neg_empty_tile = export_schedule_safety_smt2(
            "empty_tile_allocs",
            &empty_tile,
            None,
            ExpectedSmtVerdict::Sat,
            true,
        );
        assert!(has_balanced_parens(&neg_empty_tile.smt2_source));
        if let Some(verdict) = run_z3_verdict(&neg_empty_tile.smt2_source) {
            assert_eq!(verdict, "sat", "empty tile.sram_allocations must return sat");
        }

        // 4. Empty hwx.task_descriptors MUST NOT prove vacuous unsat.
        let mut empty_tds = hwx.decoded().clone();
        empty_tds.task_descriptors.clear();
        let neg_empty_tds = export_schedule_safety_smt2(
            "empty_hwx_tds",
            &sched,
            Some(&empty_tds),
            ExpectedSmtVerdict::Sat,
            true,
        );
        assert!(has_balanced_parens(&neg_empty_tds.smt2_source));
        if let Some(verdict) = run_z3_verdict(&neg_empty_tds.smt2_source) {
            assert_eq!(verdict, "sat", "empty hwx.task_descriptors must return sat");
        }

        // 5. Invalid sram_align_bytes <= 1 and sram_budget_bytes == 0 MUST return SAT.
        let mut bad_align = sched.clone();
        bad_align.config.sram_align_bytes = 1;
        let neg_align = export_schedule_safety_smt2(
            "invalid_align_1",
            &bad_align,
            None,
            ExpectedSmtVerdict::Sat,
            true,
        );
        assert!(has_balanced_parens(&neg_align.smt2_source));
        if let Some(verdict) = run_z3_verdict(&neg_align.smt2_source) {
            assert_eq!(verdict, "sat", "sram_align_bytes=1 must return sat");
        }

        let mut bad_budget = sched.clone();
        bad_budget.config.sram_budget_bytes = 0;
        let neg_budget = export_schedule_safety_smt2(
            "invalid_budget_0",
            &bad_budget,
            None,
            ExpectedSmtVerdict::Sat,
            true,
        );
        assert!(has_balanced_parens(&neg_budget.smt2_source));
        if let Some(verdict) = run_z3_verdict(&neg_budget.smt2_source) {
            assert_eq!(verdict, "sat", "sram_budget_bytes=0 must return sat");
        }

        // 6. Corrupted top-level schedule.allocations & hwx.sram_plan overlap MUST return SAT.
        let mut bad_top = sched.clone();
        let mut injected_top = false;
        let n_top = bad_top.allocations.len();
        'outer_top: for i in 0..n_top {
            for j in (i + 1)..n_top {
                let a = &bad_top.allocations[i];
                let b = &bad_top.allocations[j];
                if a.start_step <= b.end_step
                    && b.start_step <= a.end_step
                    && valid_alias_handoff_step(a, b).is_none()
                {
                    let off = a.sram_offset;
                    let slot = a.physical_slot_id.wrapping_add(777);
                    bad_top.allocations[j].sram_offset = off;
                    bad_top.allocations[j].physical_slot_id = slot;
                    bad_top.allocations[j].aliased_from = None;
                    injected_top = true;
                    break 'outer_top;
                }
            }
        }
        assert!(injected_top);
        let neg_top = export_schedule_safety_smt2(
            "corrupted_top_allocs",
            &bad_top,
            None,
            ExpectedSmtVerdict::Sat,
            true,
        );
        assert!(has_balanced_parens(&neg_top.smt2_source));
        if let Some(verdict) = run_z3_verdict(&neg_top.smt2_source) {
            assert_eq!(verdict, "sat", "corrupted schedule.allocations must return sat");
        }

        let mut bad_hwx_plan = hwx.decoded().clone();
        let mut injected_hwx_plan = false;
        let n_hp = bad_hwx_plan.sram_plan.allocations.len();
        'outer_hp: for i in 0..n_hp {
            for j in (i + 1)..n_hp {
                let a = &bad_hwx_plan.sram_plan.allocations[i];
                let b = &bad_hwx_plan.sram_plan.allocations[j];
                if a.start_step <= b.end_step
                    && b.start_step <= a.end_step
                    && valid_hwx_alias_handoff_step(a, b).is_none()
                {
                    let off = a.sram_offset;
                    let slot = a.physical_slot_id.wrapping_add(777);
                    bad_hwx_plan.sram_plan.allocations[j].sram_offset = off;
                    bad_hwx_plan.sram_plan.allocations[j].physical_slot_id = slot;
                    bad_hwx_plan.sram_plan.allocations[j].aliased_from = None;
                    injected_hwx_plan = true;
                    break 'outer_hp;
                }
            }
        }
        assert!(injected_hwx_plan);
        let neg_hp = export_schedule_safety_smt2(
            "corrupted_hwx_sram_plan",
            &sched,
            Some(&bad_hwx_plan),
            ExpectedSmtVerdict::Sat,
            true,
        );
        assert!(has_balanced_parens(&neg_hp.smt2_source));
        if let Some(verdict) = run_z3_verdict(&neg_hp.smt2_source) {
            assert_eq!(verdict, "sat", "corrupted hwx.sram_plan must return sat");
        }

        // 7. TD scratch_sram_bytes == 0 with non-zero scratch_sram_offset OR omitted OpScratch -> SAT.
        let mut nz_scratch_off = hwx.decoded().clone();
        let no_sc_td = nz_scratch_off
            .task_descriptors
            .iter_mut()
            .find(|td| td.scratch_sram_bytes == 0)
            .expect("audio_dsp must contain a zero-scratch TD (e.g. ReLU)");
        no_sc_td.scratch_sram_offset = 64;
        let neg_nz_sc = export_schedule_safety_smt2(
            "zero_scratch_bytes_nonzero_offset",
            &sched,
            Some(&nz_scratch_off),
            ExpectedSmtVerdict::Sat,
            true,
        );
        assert!(has_balanced_parens(&neg_nz_sc.smt2_source));
        if let Some(verdict) = run_z3_verdict(&neg_nz_sc.smt2_source) {
            assert_eq!(
                verdict, "sat",
                "scratch_sram_bytes==0 with non-zero offset must return sat"
            );
        }

        let mut stripped_scratch = hwx.decoded().clone();
        let sc_td = stripped_scratch
            .task_descriptors
            .iter_mut()
            .find(|td| td.scratch_sram_bytes > 0)
            .expect("audio_dsp must contain a live-scratch TD (e.g. Conv1x1)");
        sc_td.scratch_sram_bytes = 0;
        sc_td.scratch_sram_offset = 0;
        let neg_stripped_sc = export_schedule_safety_smt2(
            "stripped_live_op_scratch",
            &sched,
            Some(&stripped_scratch),
            ExpectedSmtVerdict::Sat,
            true,
        );
        assert!(has_balanced_parens(&neg_stripped_sc.smt2_source));
        if let Some(verdict) = run_z3_verdict(&neg_stripped_sc.smt2_source) {
            assert_eq!(
                verdict, "sat",
                "zeroing TD scratch when tile holds OpScratch must return sat"
            );
        }
    }

    #[test]
    fn smt2_flash_attention_whisper_turbo_and_pingpong_prove_unsat_and_catch_all_mutations() {
        // 1. Production Whisper-large-v3-turbo encoder attention: S=1500, H=20, d=64
        //    tiled across Bank 0 / Bank 1 PingPong well under 30 MiB (172 MiB naive -> <= 12 MiB!).
        let mut b_w = H14GraphBuilder::new("whisper_turbo_flash_attn_smt");
        let wq = b_w
            .input("q", TensorShape::nchw(1, 20, 1500, 64), DType::Fp16)
            .unwrap();
        let wk = b_w
            .input("k", TensorShape::nchw(1, 20, 1500, 64), DType::Fp16)
            .unwrap();
        let wv = b_w
            .input("v", TensorShape::nchw(1, 20, 1500, 64), DType::Fp16)
            .unwrap();
        let wo = b_w
            .flash_attention(
                "whisper_enc_fa",
                wq,
                wk,
                wv,
                1.0 / 64.0f32.sqrt(),
                AttentionMaskKind::None,
                0,
                false,
                DType::Fp16,
            )
            .unwrap();
        b_w.mark_output(wo).unwrap();
        let w_graph = b_w.build().unwrap();
        let mut w_cfg = SchedulerConfig::m2_h14_safe();
        w_cfg.double_buffer_pingpong = true;
        let w_sched = schedule_graph(&w_graph, &w_cfg).unwrap();
        assert_eq!(w_sched.strategy, TileStrategy::PerOp3d);
        let max_bank_peak = w_sched
            .tiles
            .iter()
            .map(|t| t.peak_sram_bytes)
            .max()
            .unwrap_or(0);
        assert!(max_bank_peak * 2 <= 12 * 1024 * 1024);
        assert!(w_sched.report.peak_sram_bytes <= w_cfg.sram_budget_bytes);
        let w_hwx = compile_and_emit(&w_graph, &w_sched, &EmitConfig::m2_h14_default()).unwrap();

        let w_art = export_schedule_safety_smt2(
            "whisper_turbo_flash_attn",
            &w_sched,
            Some(w_hwx.decoded()),
            ExpectedSmtVerdict::Unsat,
            false,
        );
        assert!(has_balanced_parens(&w_art.smt2_source));
        assert_eq!(w_art.td_count_checked, w_hwx.decoded().task_descriptors.len());
        if let Some(verdict) = run_z3_verdict(&w_art.smt2_source) {
            assert_eq!(
                verdict, "unsat",
                "Whisper-turbo 72-tile PingPong FlashAttention + HWX TDs must prove unsat"
            );
        }

        // 2. Compact GQA + Causal + ALiBi + tail-sequence FlashAttention PingPong + negative witnesses.
        let mut b = H14GraphBuilder::new("flash_attn_gqa_causal_smt");
        let q = b
            .input("q", TensorShape::nchw(1, 4, 20, 32), DType::Fp16)
            .unwrap();
        let k = b
            .input("k", TensorShape::nchw(1, 2, 28, 32), DType::Fp16)
            .unwrap();
        let v = b
            .input("v", TensorShape::nchw(1, 2, 28, 32), DType::Fp16)
            .unwrap();
        let o = b
            .flash_attention(
                "fa_gqa",
                q,
                k,
                v,
                1.0 / 32.0f32.sqrt(),
                AttentionMaskKind::Causal,
                0,
                true,
                DType::Fp16,
            )
            .unwrap();
        b.mark_output(o).unwrap();
        let g = b.build().unwrap();
        let mut cfg = SchedulerConfig::with_sram_budget(32 * 1024);
        cfg.double_buffer_pingpong = true;
        let sched = schedule_graph(&g, &cfg).unwrap();
        assert_eq!(sched.strategy, TileStrategy::PerOp3d);
        assert!(sched.tiles.iter().any(|t| t.accumulate_partial));
        assert!(sched.tiles.iter().any(|t| t.sram_bank_base_offset > 0));
        let hwx = compile_and_emit(&g, &sched, &EmitConfig::m2_h14_default()).unwrap();

        let valid = export_schedule_safety_smt2(
            "flash_attn_gqa_valid",
            &sched,
            Some(hwx.decoded()),
            ExpectedSmtVerdict::Unsat,
            false,
        );
        assert!(has_balanced_parens(&valid.smt2_source));
        if let Some(verdict) = run_z3_verdict(&valid.smt2_source) {
            assert_eq!(verdict, "unsat", "valid FlashAttention PingPong must prove unsat");
        }

        // 2a. PingPong Bank 0/1 collision -> SAT.
        let pp_bad = mutate_schedule_inject_pingpong_bank_collision(&sched);
        let neg_pp = export_schedule_safety_smt2(
            "flash_attn_pp_collision",
            &pp_bad,
            None,
            ExpectedSmtVerdict::Sat,
            true,
        );
        assert!(has_balanced_parens(&neg_pp.smt2_source));
        if let Some(verdict) = run_z3_verdict(&neg_pp.smt2_source) {
            assert_eq!(verdict, "sat", "FlashAttention PingPong bank collision must return sat");
        }

        // 2b. Persistent OpScratch / Q_tile drift across KV-split -> SAT.
        let drift_bad = mutate_schedule_inject_persist_accum_drift(&sched);
        let neg_drift = export_schedule_safety_smt2(
            "flash_attn_persist_drift",
            &drift_bad,
            None,
            ExpectedSmtVerdict::Sat,
            true,
        );
        assert!(has_balanced_parens(&neg_drift.smt2_source));
        if let Some(verdict) = run_z3_verdict(&neg_drift.smt2_source) {
            assert_eq!(verdict, "sat", "FlashAttention persistent scratch drift must return sat");
        }

        // 2c. FlashAttention TD scratch sub-arena underflow (-64 B) -> SAT.
        let underflow_hwx = mutate_hwx_inject_flash_scratch_underflow(hwx.decoded());
        let neg_uf = export_schedule_safety_smt2(
            "flash_attn_scratch_underflow",
            &sched,
            Some(&underflow_hwx),
            ExpectedSmtVerdict::Sat,
            true,
        );
        assert!(has_balanced_parens(&neg_uf.smt2_source));
        if let Some(verdict) = run_z3_verdict(&neg_uf.smt2_source) {
            assert_eq!(verdict, "sat", "FlashAttention scratch sub-arena underflow must return sat");
        }

        // 2d. TD-level Q_tile offset drift on a KV continuation TD -> SAT.
        let mut q_drift_hwx = hwx.decoded().clone();
        let cont_td = q_drift_hwx
            .task_descriptors
            .iter_mut()
            .find(|td| (td.subop_flags & (1 << 3)) == 0)
            .expect("must have KV continuation TD");
        cont_td.src0_sram_offset = cont_td.src0_sram_offset.saturating_add(64);
        let neg_qd = export_schedule_safety_smt2(
            "flash_attn_q_drift",
            &sched,
            Some(&q_drift_hwx),
            ExpectedSmtVerdict::Sat,
            true,
        );
        assert!(has_balanced_parens(&neg_qd.smt2_source));
        if let Some(verdict) = run_z3_verdict(&neg_qd.smt2_source) {
            assert_eq!(verdict, "sat", "FlashAttention TD Q_tile drift must return sat");
        }
    }

    #[test]
    fn smt2_quantized_matmul_int4_k_split_proves_unsat_and_catches_scale_alias_and_drift() {
        let (m, k, n) = (16, 256, 64);
        let group_elems = QuantGroupSize::G64.resolve(k);
        let k_groups = k / group_elems;
        let raw_w: Vec<f32> = (0..(n * k))
            .map(|i| (((i * 19 + 7) % 31) as f32 - 15.0) * 0.025)
            .collect();
        let (q4, sz) = quantize_weight_int4_grouped(&raw_w, n, k, group_elems, false).unwrap();

        let mut b = H14GraphBuilder::new("w4a16_ksplit_smt");
        let a = b.input("a", TensorShape::matrix2d(m, k), DType::Fp16).unwrap();
        let w_q4 = b
            .weight("w_q4", TensorShape::matrix2d(n, k), DType::Int4Sym, Some(q4))
            .unwrap();
        let sz_t = b
            .weight("sz", TensorShape::nchw(1, k_groups, 1, n), DType::Fp16, Some(sz))
            .unwrap();
        let y = b
            .quantized_matmul(
                "qmm",
                a,
                w_q4,
                sz_t,
                None,
                QuantGroupSize::G64,
                true,
                1.0,
                1.0,
                DType::Fp16,
            )
            .unwrap();
        b.mark_output(y).unwrap();
        let g = b.build().unwrap();

        let mut cfg = SchedulerConfig::with_sram_budget(16 * 1024);
        cfg.double_buffer_pingpong = true;
        let sched = schedule_graph(&g, &cfg).unwrap();
        assert_eq!(sched.strategy, TileStrategy::PerOp3d);
        assert!(sched.tiles.iter().any(|t| t.accumulate_partial));
        let hwx = compile_and_emit(&g, &sched, &EmitConfig::m2_h14_default()).unwrap();

        let valid = export_schedule_safety_smt2(
            "w4a16_ksplit_valid",
            &sched,
            Some(hwx.decoded()),
            ExpectedSmtVerdict::Unsat,
            false,
        );
        assert!(has_balanced_parens(&valid.smt2_source));
        if let Some(verdict) = run_z3_verdict(&valid.smt2_source) {
            assert_eq!(verdict, "unsat", "valid W4A16 K-split PingPong must prove unsat");
        }

        // Negative witness 1: scale_zero (src2) aliases weight_q4 (src1) -> SAT.
        let aliased_hwx = mutate_hwx_inject_quant_scale_alias(hwx.decoded());
        let neg_alias = export_schedule_safety_smt2(
            "w4a16_scale_alias",
            &sched,
            Some(&aliased_hwx),
            ExpectedSmtVerdict::Sat,
            true,
        );
        assert!(has_balanced_parens(&neg_alias.smt2_source));
        if let Some(verdict) = run_z3_verdict(&neg_alias.smt2_source) {
            assert_eq!(verdict, "sat", "QuantizedMatMul scale_zero alias must return sat");
        }

        // Negative witness 2: K-split accumulator drift -> SAT.
        let drift_sched = mutate_schedule_inject_persist_accum_drift(&sched);
        let neg_drift = export_schedule_safety_smt2(
            "w4a16_accum_drift",
            &drift_sched,
            None,
            ExpectedSmtVerdict::Sat,
            true,
        );
        assert!(has_balanced_parens(&neg_drift.smt2_source));
        if let Some(verdict) = run_z3_verdict(&neg_drift.smt2_source) {
            assert_eq!(verdict, "sat", "QuantizedMatMul K-split accum drift must return sat");
        }
    }

    #[test]
    fn emit_standard_smt_suite_verifies_all_14_obligations_under_z3() {
        let dir = std::env::temp_dir().join(format!(
            "open_h14_smt_suite_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let files = emit_standard_smt_suite(&dir).expect("emit_standard_smt_suite");
        assert_eq!(files.len(), 14);
        assert_eq!(
            files
                .iter()
                .filter(|f| f.expected_verdict == ExpectedSmtVerdict::Unsat)
                .count(),
            6
        );
        assert_eq!(
            files
                .iter()
                .filter(|f| f.expected_verdict == ExpectedSmtVerdict::Sat)
                .count(),
            8
        );
        for f in &files {
            let src = fs::read_to_string(&f.path).expect("read emitted smt2");
            assert!(
                has_balanced_parens(&src),
                "{} has unbalanced parens",
                f.filename
            );
            if let Some(verdict) = run_z3_verdict(&src) {
                assert_eq!(
                    verdict,
                    f.expected_verdict.as_str(),
                    "standard SMT suite file `{}` verdict mismatch",
                    f.filename
                );
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
