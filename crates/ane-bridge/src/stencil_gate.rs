//! Automated Week-4 5-Op StencilANE Numerical Parity & Differential Kill-Gate Suite
//! (`Open-H14-TriSilicon v0.2`).
//!
//! End-to-end differential verification harness exercising the complete Apple M2
//! (`T8112` / H14G) clean-room compilation and execution stack:
//!
//! 1. **SSA 5-op IR (`crate::h14_ir`)**: `MatMul/Conv1x1`, `LayerNorm`/`RMSNorm`,
//!    `GELU`/`SiLU`, `Softmax` (scaled & causal), and `ResidualAdd` (in-place & broadcast).
//! 2. **32 MiB Static SRAM Tile Scheduler (`crate::tile_scheduler`)**: static
//!    buffer-lifetime reuse, Strategy 1 fused spatial PingPong tiling, Strategy 2
//!    3D `(M, N, K)` tiling, `<= 32 MiB` peak SRAM, and `0 B` AGX GPU VRAM.
//! 3. **H14G TD / HWX Binary Emitter & Disassembler (`crate::hwx_emit`)**:
//!    `128 B` chained Task Descriptors, IEEE CRC-32 checksummed HWX container,
//!    live verified `ane_t6021` ABI V2 UAPI request plans, and bit-exact round-trip.
//! 4. **Double-Buffered E-Core PingPong Runtime (`crate::pingpong_runtime`)**:
//!    `DMA_BUF_IOCTL_SYNC` `START`/`END` staging, `LoopbackBackend` executing raw
//!    compiled HWX bytes inside the E-core worker thread, `ExplicitReadback`
//!    guards, `SoftwareSyncFence` handoff, `hung_stop=1` recovery, and strict
//!    `0.0% gpu_mem_limit_pct` memory accounting.
//!
//! Every output tensor produced by compiled HWX execution through the E-core
//! PingPong runtime is differentially verified against **three** independent references:
//! - **H14G FP16 Reference** (`EvalPrecision::H14Fp16AccumFp32`): asserted **bit-exact**
//!   (`0` FP16 ULP, `0.0` abs err), proving zero corruption across HWX emission,
//!   weight packing, TD decoding, DMA-BUF staging, and E-core readback.
//! - **IR FP32 Reference** (`EvalPrecision::Fp32Reference`): asserted within tight
//!   FP16 ULP, max-abs, RMSE, allclose, and cosine-similarity kill-gate bounds.
//! - **Independent `f64` Mathematical Oracle** ([`eval_graph_f64_oracle`]): double-precision
//!   clean-room re-implementation of all 5 operators (including independent continued-fraction
//!   `erf`), cross-checking both compiled HWX and `h14_ir::eval_graph` itself.
//!
//! **Safety guardrail:** `#![forbid(unsafe_code)]`, zero external crate dependencies,
//! and NEVER loads, probes, or unblacklists `ane_t6021.ko`.

#![forbid(unsafe_code)]

use core::fmt;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::Arc;
use std::time::Duration;

use ane_abi::{DrmAneExecIo, DrmAneGenericBind};

use crate::h14_ir::{
    ActivationApprox, ActivationKind, DType, EvalPrecision, H14Graph, H14GraphBuilder, H14Op,
    IrError, MatMulForm, NumericalParityMetrics, OpOpcode, STENCIL_ANE_KILL_GATE_OPCODES,
    TensorAxis, TensorId, TensorShape, build_stencil_ane_five_op_block, compare_tensors_f32,
    deterministic_weights_f32, eval_graph, f16_ulp_distance, f32_to_f16_bits, f32_ulp_distance,
    flash_attention_alibi_slope, flash_attention_is_masked, pack_f32_slice_to_f16_le,
    pack_f32_slice_to_int4_le, unpack_f16_le_to_f32, unpack_int4_le_to_f32,
};
use crate::hwx_emit::{
    EmitConfig, HwxBinary, HwxError, HwxSectionKind, compile_and_emit, decode_hwx, disassemble_hwx,
    encode_decoded_hwx, execute_decoded_hwx,
};
use crate::pingpong_runtime::{
    Backend, BufferHandle, BufferSpec, EIO, EINVAL, LoopbackBackend, LoopbackExecContext,
    LoopbackKernel, MemorySnapshot, PingPongRuntime, ProgramHandle, ProgramImage, ReadbackMode,
    RuntimeConfig, RuntimeError, RuntimeFuture, RuntimeStats, RuntimeSubmission,
    SoftwareSyncFence, SyncFence,
};
use crate::tile_scheduler::{
    ANE_BUF_TYPE_INPUT, ANE_BUF_TYPE_OUTPUT, H14_DEFAULT_SRAM_BUDGET_BYTES,
    H14_HARD_SRAM_LIMIT_BYTES, ScheduleError, SchedulerConfig, schedule_graph,
};
use crate::{SlotId, block_on};

// ============================================================================
// Week-4 StencilANE Kill-Gate Hardware Constants
// ============================================================================

/// Hard Apple M2 H14G on-chip SRAM ceiling enforced by the kill gate (`32 MiB`).
pub const WEEK4_MAX_SRAM_BYTES: usize = H14_HARD_SRAM_LIMIT_BYTES;

/// Conservative default M2 H14G SRAM budget (`30 MiB`).
pub const WEEK4_SAFE_SRAM_BYTES: usize = H14_DEFAULT_SRAM_BUDGET_BYTES;

/// Mandatory Apple AGX / Honeykrisp GPU VRAM consumption (`0 B`, `0.0% gpu_mem_limit_pct`).
pub const WEEK4_REQUIRED_AGX_VRAM_BYTES: u64 = 0;

/// All five Week-4 StencilANE kill-gate opcodes that must pass parity verification.
pub const WEEK4_REQUIRED_OPCODES: [OpOpcode; 5] = STENCIL_ANE_KILL_GATE_OPCODES;

// ============================================================================
// Errors, Parity Bounds & Structured Failure Reasons
// ============================================================================

/// Errors returned when constructing or executing a Week-4 StencilANE kill-gate run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StencilGateError {
    Ir(IrError),
    Schedule(ScheduleError),
    Hwx(HwxError),
    Runtime(RuntimeError),
    InvalidConfig(String),
    ShapeMismatch(String),
    Io(String),
}

impl fmt::Display for StencilGateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ir(err) => write!(f, "StencilANE IR error: {err}"),
            Self::Schedule(err) => write!(f, "StencilANE scheduler error: {err}"),
            Self::Hwx(err) => write!(f, "StencilANE HWX error: {err}"),
            Self::Runtime(err) => write!(f, "StencilANE PingPong runtime error: {err}"),
            Self::InvalidConfig(msg) => write!(f, "invalid StencilANE gate config: {msg}"),
            Self::ShapeMismatch(msg) => write!(f, "StencilANE tensor shape mismatch: {msg}"),
            Self::Io(msg) => write!(f, "StencilANE runtime I/O error: {msg}"),
        }
    }
}

impl std::error::Error for StencilGateError {}

impl From<IrError> for StencilGateError {
    fn from(err: IrError) -> Self {
        Self::Ir(err)
    }
}

impl From<ScheduleError> for StencilGateError {
    fn from(err: ScheduleError) -> Self {
        Self::Schedule(err)
    }
}

impl From<HwxError> for StencilGateError {
    fn from(err: HwxError) -> Self {
        Self::Hwx(err)
    }
}

impl From<RuntimeError> for StencilGateError {
    fn from(err: RuntimeError) -> Self {
        Self::Runtime(err)
    }
}

/// Quantitative numerical parity and hardware resource bounds enforced by the kill gate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParityBounds {
    /// Maximum allowed FP16 ULP distance vs FP32 reference across ALL elements (optional cap).
    pub max_f16_ulp_all: Option<u16>,
    /// Maximum allowed FP16 ULP distance vs FP32 reference on non-canceling elements
    /// where `|reference| >= ulp_magnitude_floor`.
    pub max_f16_ulp_above_floor: u16,
    /// Magnitude threshold separating normal-scale elements from near-zero cancellation.
    pub ulp_magnitude_floor: f32,
    /// Maximum allowed absolute error `|hwx - fp32_ref|`.
    pub max_abs_err: f32,
    /// Maximum allowed relative error `|hwx - fp32_ref| / |fp32_ref|` on `|fp32_ref| >= rel_err_floor`.
    pub max_rel_err: f32,
    /// Magnitude threshold for relative-error evaluation.
    pub rel_err_floor: f32,
    /// Maximum allowed root-mean-square error vs FP32 reference.
    pub max_rmse: f32,
    /// PyTorch/NumPy-style `allclose` absolute tolerance (`|a - r| <= atol + rtol * |r|`).
    pub allclose_atol: f32,
    /// PyTorch/NumPy-style `allclose` relative tolerance (`|a - r| <= atol + rtol * |r|`).
    pub allclose_rtol: f32,
    /// Minimum required cosine similarity between compiled HWX output and FP32 reference.
    pub min_cosine_similarity: f64,
    /// Maximum allowed FP16 ULP distance between compiled HWX output and H14G FP16 reference
    /// (`0` enforces bit-exact HWX compilation, weight packing, DMA-BUF staging & readback).
    pub max_hwx_vs_fp16_ref_ulp: u16,
    /// Maximum allowed absolute error between `h14_ir` FP32 reference and independent `f64` oracle.
    pub max_oracle_vs_fp32_abs_err: f32,
    /// Hard upper bound on peak H14G SRAM bytes (`<= 32 MiB`).
    pub max_sram_bytes: usize,
    /// Require `0 B` AGX GPU VRAM and `0.0% gpu_mem_limit_pct` across IR, schedule, HWX & runtime.
    pub require_zero_agx_vram: bool,
    /// Require bit-exact HWX `encode(decode(bytes)) == bytes` round-trip.
    pub require_bit_exact_hwx_roundtrip: bool,
    /// Require balanced `DMA_BUF_IOCTL_SYNC` `START`/`END` brackets and zero leaked BOs.
    pub require_balanced_dma_buf_sync: bool,
}

impl ParityBounds {
    /// Tight parity bounds for an isolated single StencilANE FP16 operator (exact math / FP32 accum).
    ///
    /// At `|ref| = 0.05` (`2^-5` binade, `1 f16 ULP = 3.05e-5`), input quantization of `O(1.0)`
    /// operands produces `<= 2.5e-4` residual (~8 ULP), while at `|x| = 8.0` (`1 f16 ULP = 7.81e-3`)
    /// a single half-ULP of FP16 rounding is `3.91e-3`. `max_f16_ulp_above_floor = 10` and
    /// `max_abs_err = 4.5e-3` enforce those exact IEEE-754 bounds alongside `allclose`, `cosine >= 0.9999`,
    /// and `0` ULP vs FP16 ref.
    #[must_use]
    pub const fn strict_single_op() -> Self {
        Self {
            max_f16_ulp_all: None,
            max_f16_ulp_above_floor: 10,
            ulp_magnitude_floor: 0.05,
            max_abs_err: 4.5e-3,
            max_rel_err: 1e-2,
            rel_err_floor: 0.05,
            max_rmse: 1.5e-3,
            allclose_atol: 2e-3,
            allclose_rtol: 5e-3,
            min_cosine_similarity: 0.9999,
            max_hwx_vs_fp16_ref_ulp: 0,
            max_oracle_vs_fp32_abs_err: 2e-5,
            max_sram_bytes: WEEK4_MAX_SRAM_BYTES,
            require_zero_agx_vram: true,
            require_bit_exact_hwx_roundtrip: true,
            require_balanced_dma_buf_sync: true,
        }
    }

    /// Tight parity bounds for an isolated activation using the 256-segment H14G LUT (`<5e-4` LUT error).
    ///
    /// At `|ref| = 0.05` (`1 f16 ULP = 3.05e-5`), a `5e-4` piecewise-linear LUT error corresponds
    /// to `~16.4 f16 ULP`; `max_f16_ulp_above_floor = 18` enforces that analytical bound strictly.
    #[must_use]
    pub const fn single_op_lut256() -> Self {
        Self {
            max_f16_ulp_all: None,
            max_f16_ulp_above_floor: 18,
            ulp_magnitude_floor: 0.05,
            max_abs_err: 5e-3,
            max_rel_err: 1.5e-2,
            rel_err_floor: 0.05,
            max_rmse: 2e-3,
            allclose_atol: 3e-3,
            allclose_rtol: 8e-3,
            min_cosine_similarity: 0.9999,
            max_hwx_vs_fp16_ref_ulp: 0,
            max_oracle_vs_fp32_abs_err: 2e-5,
            max_sram_bytes: WEEK4_MAX_SRAM_BYTES,
            require_zero_agx_vram: true,
            require_bit_exact_hwx_roundtrip: true,
            require_balanced_dma_buf_sync: true,
        }
    }

    /// Parity bounds for a full multi-op fused StencilANE 5-op transformer block in FP16.
    #[must_use]
    pub const fn fused_five_op_block() -> Self {
        Self {
            max_f16_ulp_all: None,
            max_f16_ulp_above_floor: 12,
            ulp_magnitude_floor: 0.05,
            max_abs_err: 5e-3,
            max_rel_err: 2e-2,
            rel_err_floor: 0.05,
            max_rmse: 2e-3,
            allclose_atol: 4e-3,
            allclose_rtol: 1e-2,
            min_cosine_similarity: 0.9999,
            max_hwx_vs_fp16_ref_ulp: 0,
            max_oracle_vs_fp32_abs_err: 5e-5,
            max_sram_bytes: WEEK4_MAX_SRAM_BYTES,
            require_zero_agx_vram: true,
            require_bit_exact_hwx_roundtrip: true,
            require_balanced_dma_buf_sync: true,
        }
    }

    /// Parity bounds for a deeper multi-block attention + FFN 5-op transformer graph using LUT256.
    #[must_use]
    pub const fn fused_five_op_lut256() -> Self {
        Self {
            max_f16_ulp_all: None,
            max_f16_ulp_above_floor: 20,
            ulp_magnitude_floor: 0.05,
            max_abs_err: 8e-3,
            max_rel_err: 2.5e-2,
            rel_err_floor: 0.05,
            max_rmse: 3e-3,
            allclose_atol: 6e-3,
            allclose_rtol: 1.5e-2,
            min_cosine_similarity: 0.9995,
            max_hwx_vs_fp16_ref_ulp: 0,
            max_oracle_vs_fp32_abs_err: 5e-5,
            max_sram_bytes: WEEK4_MAX_SRAM_BYTES,
            require_zero_agx_vram: true,
            require_bit_exact_hwx_roundtrip: true,
            require_balanced_dma_buf_sync: true,
        }
    }

    /// Ultra-tight bounds for FP32-typed graphs (`0` FP16 ULP, `< 1e-5` abs err).
    #[must_use]
    pub const fn fp32_exact() -> Self {
        Self {
            max_f16_ulp_all: Some(0),
            max_f16_ulp_above_floor: 0,
            ulp_magnitude_floor: 0.0,
            max_abs_err: 1e-5,
            max_rel_err: 1e-5,
            rel_err_floor: 1e-4,
            max_rmse: 1e-5,
            allclose_atol: 1e-5,
            allclose_rtol: 1e-5,
            min_cosine_similarity: 0.999_999,
            max_hwx_vs_fp16_ref_ulp: 0,
            max_oracle_vs_fp32_abs_err: 2e-5,
            max_sram_bytes: WEEK4_MAX_SRAM_BYTES,
            require_zero_agx_vram: true,
            require_bit_exact_hwx_roundtrip: true,
            require_balanced_dma_buf_sync: true,
        }
    }

    /// Tighten the raw all-element FP16 ULP ceiling.
    #[must_use]
    pub const fn with_max_f16_ulp_all(mut self, max_ulp: u16) -> Self {
        self.max_f16_ulp_all = Some(max_ulp);
        self
    }

    /// Override the SRAM ceiling (validated to remain `<= 32 MiB`).
    #[must_use]
    pub const fn with_max_sram_bytes(mut self, max_sram_bytes: usize) -> Self {
        self.max_sram_bytes = max_sram_bytes;
        self
    }

    /// Validate that all configured thresholds are finite, non-negative, and `<= 32 MiB` SRAM.
    pub fn validate(&self) -> Result<(), StencilGateError> {
        if self.max_sram_bytes == 0 || self.max_sram_bytes > WEEK4_MAX_SRAM_BYTES {
            return Err(StencilGateError::InvalidConfig(format!(
                "max_sram_bytes={} outside valid 1..={}",
                self.max_sram_bytes, WEEK4_MAX_SRAM_BYTES
            )));
        }
        if !self.max_abs_err.is_finite() || self.max_abs_err < 0.0 {
            return Err(StencilGateError::InvalidConfig(
                "max_abs_err must be finite >= 0".to_string(),
            ));
        }
        if !self.max_rel_err.is_finite() || self.max_rel_err < 0.0 {
            return Err(StencilGateError::InvalidConfig(
                "max_rel_err must be finite >= 0".to_string(),
            ));
        }
        if !self.max_rmse.is_finite() || self.max_rmse < 0.0 {
            return Err(StencilGateError::InvalidConfig(
                "max_rmse must be finite >= 0".to_string(),
            ));
        }
        if !self.min_cosine_similarity.is_finite()
            || self.min_cosine_similarity < -1.0
            || self.min_cosine_similarity > 1.0
        {
            return Err(StencilGateError::InvalidConfig(
                "min_cosine_similarity must be within [-1.0, 1.0]".to_string(),
            ));
        }
        if !self.allclose_atol.is_finite()
            || self.allclose_atol < 0.0
            || !self.allclose_rtol.is_finite()
            || self.allclose_rtol < 0.0
        {
            return Err(StencilGateError::InvalidConfig(
                "allclose tolerances must be finite >= 0".to_string(),
            ));
        }
        Ok(())
    }
}

impl Default for ParityBounds {
    fn default() -> Self {
        Self::fused_five_op_block()
    }
}

/// Specific, actionable kill-gate violation recorded when a differential assertion fails.
#[derive(Debug, Clone, PartialEq)]
pub enum GateFailureReason {
    NonFiniteOutput {
        tensor_id: TensorId,
        comparison: &'static str,
    },
    MaxF16UlpAllExceeded {
        tensor_id: TensorId,
        actual: u16,
        limit: u16,
        worst_index: usize,
    },
    MaxF16UlpAboveFloorExceeded {
        tensor_id: TensorId,
        actual: u16,
        limit: u16,
        floor: f32,
        worst_index: usize,
    },
    MaxAbsErrExceeded {
        tensor_id: TensorId,
        actual: f32,
        limit: f32,
        worst_index: usize,
    },
    MaxRelErrExceeded {
        tensor_id: TensorId,
        actual: f32,
        limit: f32,
        floor: f32,
    },
    MaxRmseExceeded {
        tensor_id: TensorId,
        actual: f32,
        limit: f32,
    },
    AllcloseViolated {
        tensor_id: TensorId,
        failed_elements: usize,
        total_elements: usize,
        max_excess: f32,
    },
    CosineSimilarityTooLow {
        tensor_id: TensorId,
        actual: f64,
        min_required: f64,
    },
    HwxVsFp16RefDrift {
        tensor_id: TensorId,
        actual_ulp: u16,
        limit_ulp: u16,
        max_abs_err: f32,
    },
    OracleVsFp32RefDrift {
        tensor_id: TensorId,
        max_abs_err: f32,
        limit: f32,
    },
    SramLimitExceeded {
        stage: &'static str,
        actual_bytes: usize,
        limit_bytes: usize,
    },
    NonZeroAgxVram {
        stage: &'static str,
        bytes: u64,
        gpu_mem_limit_pct: f64,
    },
    HwxRoundtripMismatch {
        expected_len: usize,
        actual_len: usize,
    },
    UnbalancedDmaBufSync {
        starts: u32,
        ends: u32,
    },
    LeakedHostBos {
        live_bos: usize,
        live_bytes: u64,
    },
    MissingOutputTensor(TensorId),
    CustomInvariantFailed(String),
}

impl fmt::Display for GateFailureReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteOutput {
                tensor_id,
                comparison,
            } => write!(f, "tensor t{} produced NaN/Inf in {comparison}", tensor_id.0),
            Self::MaxF16UlpAllExceeded {
                tensor_id,
                actual,
                limit,
                worst_index,
            } => write!(
                f,
                "tensor t{} max_f16_ulp={actual} > limit={limit} at idx={worst_index}",
                tensor_id.0
            ),
            Self::MaxF16UlpAboveFloorExceeded {
                tensor_id,
                actual,
                limit,
                floor,
                worst_index,
            } => write!(
                f,
                "tensor t{} max_f16_ulp(|ref|>={floor})={actual} > limit={limit} at idx={worst_index}",
                tensor_id.0
            ),
            Self::MaxAbsErrExceeded {
                tensor_id,
                actual,
                limit,
                worst_index,
            } => write!(
                f,
                "tensor t{} max_abs_err={actual:.6e} > limit={limit:.6e} at idx={worst_index}",
                tensor_id.0
            ),
            Self::MaxRelErrExceeded {
                tensor_id,
                actual,
                limit,
                floor,
            } => write!(
                f,
                "tensor t{} max_rel_err(|ref|>={floor})={actual:.6e} > limit={limit:.6e}",
                tensor_id.0
            ),
            Self::MaxRmseExceeded {
                tensor_id,
                actual,
                limit,
            } => write!(
                f,
                "tensor t{} rmse={actual:.6e} > limit={limit:.6e}",
                tensor_id.0
            ),
            Self::AllcloseViolated {
                tensor_id,
                failed_elements,
                total_elements,
                max_excess,
            } => write!(
                f,
                "tensor t{} failed allclose on {failed_elements}/{total_elements} elems (max excess={max_excess:.6e})",
                tensor_id.0
            ),
            Self::CosineSimilarityTooLow {
                tensor_id,
                actual,
                min_required,
            } => write!(
                f,
                "tensor t{} cosine_similarity={actual:.8} < min={min_required:.8}",
                tensor_id.0
            ),
            Self::HwxVsFp16RefDrift {
                tensor_id,
                actual_ulp,
                limit_ulp,
                max_abs_err,
            } => write!(
                f,
                "tensor t{} compiled HWX drifted from FP16 ref: ulp={actual_ulp} > {limit_ulp} (max_abs={max_abs_err:.6e})",
                tensor_id.0
            ),
            Self::OracleVsFp32RefDrift {
                tensor_id,
                max_abs_err,
                limit,
            } => write!(
                f,
                "tensor t{} IR FP32 ref drifted from f64 oracle: max_abs={max_abs_err:.6e} > {limit:.6e}",
                tensor_id.0
            ),
            Self::SramLimitExceeded {
                stage,
                actual_bytes,
                limit_bytes,
            } => write!(
                f,
                "SRAM cap exceeded in {stage}: {actual_bytes} B > {limit_bytes} B"
            ),
            Self::NonZeroAgxVram {
                stage,
                bytes,
                gpu_mem_limit_pct,
            } => write!(
                f,
                "forbidden AGX GPU VRAM in {stage}: {bytes} B ({gpu_mem_limit_pct:.2}% gpu_mem_limit_pct)"
            ),
            Self::HwxRoundtripMismatch {
                expected_len,
                actual_len,
            } => write!(
                f,
                "HWX bit-exact round-trip mismatch (expected {expected_len} B, re-encoded {actual_len} B)"
            ),
            Self::UnbalancedDmaBufSync { starts, ends } => {
                write!(f, "unbalanced DMA_BUF_IOCTL_SYNC brackets: starts={starts}, ends={ends}")
            }
            Self::LeakedHostBos {
                live_bos,
                live_bytes,
            } => write!(
                f,
                "leaked ANE host BOs after teardown: {live_bos} BOs ({live_bytes} B)"
            ),
            Self::MissingOutputTensor(tid) => {
                write!(f, "missing output tensor t{} in execution results", tid.0)
            }
            Self::CustomInvariantFailed(msg) => write!(f, "invariant failed: {msg}"),
        }
    }
}

// ============================================================================
// Rich Differential Numerical Parity Metrics
// ============================================================================

/// Detailed elementwise differential parity statistics comparing `actual` against `reference`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DifferentialMetrics {
    pub count: usize,
    pub all_finite: bool,
    pub exact_bit_match: bool,
    pub max_abs_err: f32,
    pub mean_abs_err: f32,
    pub p99_abs_err: f32,
    pub rmse: f32,
    /// Max relative error evaluated on elements with `|reference| >= rel_err_floor`.
    pub max_rel_err: f32,
    /// Raw maximum IEEE-754 binary16 ULP distance across every element.
    pub max_f16_ulp: u16,
    /// Maximum IEEE-754 binary16 ULP distance across elements with `|reference| >= ulp_floor`.
    pub max_f16_ulp_above_floor: u16,
    pub max_f32_ulp: u32,
    pub cosine_similarity: f64,
    pub allclose_failures: usize,
    pub max_allclose_excess: f32,
    pub worst_abs_index: usize,
    pub worst_ulp_index: usize,
    pub worst_ulp_above_floor_index: usize,
    pub ir_parity: NumericalParityMetrics,
}

/// Compute comprehensive differential numerical parity metrics between `actual` and `reference`.
pub fn compute_differential_metrics(
    actual: &[f32],
    reference: &[f32],
    ulp_magnitude_floor: f32,
    rel_err_floor: f32,
    allclose_atol: f32,
    allclose_rtol: f32,
) -> Result<DifferentialMetrics, StencilGateError> {
    if actual.len() != reference.len() {
        return Err(StencilGateError::ShapeMismatch(format!(
            "differential metric length mismatch: actual={} vs reference={}",
            actual.len(),
            reference.len()
        )));
    }
    let ir_parity = compare_tensors_f32(actual, reference)?;
    if actual.is_empty() {
        return Ok(DifferentialMetrics {
            count: 0,
            all_finite: true,
            exact_bit_match: true,
            max_abs_err: 0.0,
            mean_abs_err: 0.0,
            p99_abs_err: 0.0,
            rmse: 0.0,
            max_rel_err: 0.0,
            max_f16_ulp: 0,
            max_f16_ulp_above_floor: 0,
            max_f32_ulp: 0,
            cosine_similarity: 1.0,
            allclose_failures: 0,
            max_allclose_excess: 0.0,
            worst_abs_index: 0,
            worst_ulp_index: 0,
            worst_ulp_above_floor_index: 0,
            ir_parity,
        });
    }

    let mut all_finite = true;
    let mut exact_bit_match = true;
    let mut max_abs_err = 0.0f32;
    let mut abs_err_sum = 0.0f64;
    let mut sq_err_sum = 0.0f64;
    let mut max_rel_err = 0.0f32;
    let mut max_f16_ulp = 0u16;
    let mut max_f16_ulp_above_floor = 0u16;
    let mut max_f32_ulp = 0u32;
    let mut allclose_failures = 0usize;
    let mut max_allclose_excess = 0.0f32;
    let mut worst_abs_index = 0usize;
    let mut worst_ulp_index = 0usize;
    let mut worst_ulp_above_floor_index = 0usize;
    let mut abs_errors = Vec::with_capacity(actual.len());

    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_r = 0.0f64;

    for (idx, (&a, &r)) in actual.iter().zip(reference.iter()).enumerate() {
        if !a.is_finite() || !r.is_finite() {
            all_finite = false;
            exact_bit_match = false;
            max_f16_ulp = u16::MAX;
            max_f16_ulp_above_floor = u16::MAX;
            max_f32_ulp = u32::MAX;
            allclose_failures += 1;
            abs_errors.push(f32::INFINITY);
            continue;
        }

        // Signed zeros (+0.0 vs -0.0) are numerically equal.
        if a.to_bits() != r.to_bits() && !(a == 0.0 && r == 0.0) {
            exact_bit_match = false;
        }

        let abs_err = (a - r).abs();
        abs_errors.push(abs_err);
        abs_err_sum += f64::from(abs_err);
        let diff_f64 = f64::from(a) - f64::from(r);
        sq_err_sum += diff_f64 * diff_f64;

        if abs_err > max_abs_err {
            max_abs_err = abs_err;
            worst_abs_index = idx;
        }

        let r_mag = r.abs();
        if r_mag >= rel_err_floor && r_mag > 0.0 {
            let rel_err = abs_err / r_mag;
            if rel_err > max_rel_err {
                max_rel_err = rel_err;
            }
        }

        let tol = allclose_atol + allclose_rtol * r_mag;
        if abs_err > tol {
            allclose_failures += 1;
            let excess = abs_err - tol;
            if excess > max_allclose_excess {
                max_allclose_excess = excess;
            }
        }

        let a16 = f32_to_f16_bits(a);
        let r16 = f32_to_f16_bits(r);
        let ulp16 = f16_ulp_distance(a16, r16).unwrap_or(u16::MAX);
        if ulp16 > max_f16_ulp {
            max_f16_ulp = ulp16;
            worst_ulp_index = idx;
        }
        if r_mag >= ulp_magnitude_floor && ulp16 > max_f16_ulp_above_floor {
            max_f16_ulp_above_floor = ulp16;
            worst_ulp_above_floor_index = idx;
        }

        let ulp32 = f32_ulp_distance(a, r).unwrap_or(u32::MAX);
        if ulp32 > max_f32_ulp {
            max_f32_ulp = ulp32;
        }

        let fa = f64::from(a);
        let fr = f64::from(r);
        dot += fa * fr;
        norm_a += fa * fa;
        norm_r += fr * fr;
    }

    abs_errors.sort_by(|x, y| x.total_cmp(y));
    let p99_idx = ((abs_errors.len() - 1) * 99) / 100;
    let p99_abs_err = abs_errors[p99_idx];

    let mean_abs_err = (abs_err_sum / (actual.len() as f64)) as f32;
    let rmse = (sq_err_sum / (actual.len() as f64)).sqrt() as f32;
    let cosine_similarity = if !all_finite {
        f64::NAN
    } else if norm_a == 0.0 && norm_r == 0.0 {
        1.0
    } else if norm_a == 0.0 || norm_r == 0.0 {
        0.0
    } else {
        (dot / (norm_a.sqrt() * norm_r.sqrt())).clamp(-1.0, 1.0)
    };

    Ok(DifferentialMetrics {
        count: actual.len(),
        all_finite,
        exact_bit_match,
        max_abs_err,
        mean_abs_err,
        p99_abs_err,
        rmse,
        max_rel_err,
        max_f16_ulp,
        max_f16_ulp_above_floor,
        max_f32_ulp,
        cosine_similarity,
        allclose_failures,
        max_allclose_excess,
        worst_abs_index,
        worst_ulp_index,
        worst_ulp_above_floor_index,
        ir_parity,
    })
}

/// Complete differential parity breakdown for one output tensor.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorParityReport {
    pub tensor_id: TensorId,
    pub tensor_name: String,
    pub dtype: DType,
    /// Compiled HWX (via PingPong loopback) vs H14G FP16 IR reference (expected bit-exact `0` ULP).
    pub hwx_vs_fp16_ref: DifferentialMetrics,
    /// Compiled HWX (via PingPong loopback) vs IR FP32 ground-truth reference.
    pub hwx_vs_fp32_ref: DifferentialMetrics,
    /// Compiled HWX (via PingPong loopback) vs independent double-precision `f64` oracle.
    pub hwx_vs_f64_oracle: DifferentialMetrics,
    /// Cross-check between `h14_ir::eval_graph(..., Fp32Reference)` and independent `f64` oracle.
    pub fp32_ref_vs_f64_oracle: DifferentialMetrics,
}

/// Evaluate one output tensor against all three references and enforce [`ParityBounds`].
#[allow(clippy::too_many_arguments)]
pub fn check_parity_bounds(
    tensor_id: TensorId,
    tensor_name: impl Into<String>,
    dtype: DType,
    hwx_out: &[f32],
    fp16_ref: &[f32],
    fp32_ref: &[f32],
    oracle_f64: &[f32],
    bounds: &ParityBounds,
) -> Result<(TensorParityReport, Vec<GateFailureReason>), StencilGateError> {
    bounds.validate()?;

    let hwx_vs_fp16_ref = compute_differential_metrics(
        hwx_out,
        fp16_ref,
        0.0,
        bounds.rel_err_floor,
        0.0,
        0.0,
    )?;
    let hwx_vs_fp32_ref = compute_differential_metrics(
        hwx_out,
        fp32_ref,
        bounds.ulp_magnitude_floor,
        bounds.rel_err_floor,
        bounds.allclose_atol,
        bounds.allclose_rtol,
    )?;
    let hwx_vs_f64_oracle = compute_differential_metrics(
        hwx_out,
        oracle_f64,
        bounds.ulp_magnitude_floor,
        bounds.rel_err_floor,
        bounds.allclose_atol,
        bounds.allclose_rtol,
    )?;
    let fp32_ref_vs_f64_oracle = compute_differential_metrics(
        fp32_ref,
        oracle_f64,
        0.0,
        1e-4,
        bounds.max_oracle_vs_fp32_abs_err,
        1e-5,
    )?;

    let mut failures = Vec::new();

    if !hwx_vs_fp16_ref.all_finite {
        failures.push(GateFailureReason::NonFiniteOutput {
            tensor_id,
            comparison: "hwx_vs_fp16_ref",
        });
    }
    if !hwx_vs_fp32_ref.all_finite {
        failures.push(GateFailureReason::NonFiniteOutput {
            tensor_id,
            comparison: "hwx_vs_fp32_ref",
        });
    }
    if !fp32_ref_vs_f64_oracle.all_finite {
        failures.push(GateFailureReason::NonFiniteOutput {
            tensor_id,
            comparison: "fp32_ref_vs_f64_oracle",
        });
    }

    if hwx_vs_fp16_ref.max_f16_ulp > bounds.max_hwx_vs_fp16_ref_ulp {
        failures.push(GateFailureReason::HwxVsFp16RefDrift {
            tensor_id,
            actual_ulp: hwx_vs_fp16_ref.max_f16_ulp,
            limit_ulp: bounds.max_hwx_vs_fp16_ref_ulp,
            max_abs_err: hwx_vs_fp16_ref.max_abs_err,
        });
    }

    if fp32_ref_vs_f64_oracle.max_abs_err > bounds.max_oracle_vs_fp32_abs_err {
        failures.push(GateFailureReason::OracleVsFp32RefDrift {
            tensor_id,
            max_abs_err: fp32_ref_vs_f64_oracle.max_abs_err,
            limit: bounds.max_oracle_vs_fp32_abs_err,
        });
    }

    if let Some(limit) = bounds.max_f16_ulp_all
        && hwx_vs_fp32_ref.max_f16_ulp > limit
    {
        failures.push(GateFailureReason::MaxF16UlpAllExceeded {
            tensor_id,
            actual: hwx_vs_fp32_ref.max_f16_ulp,
            limit,
            worst_index: hwx_vs_fp32_ref.worst_ulp_index,
        });
    }

    if hwx_vs_fp32_ref.max_f16_ulp_above_floor > bounds.max_f16_ulp_above_floor {
        failures.push(GateFailureReason::MaxF16UlpAboveFloorExceeded {
            tensor_id,
            actual: hwx_vs_fp32_ref.max_f16_ulp_above_floor,
            limit: bounds.max_f16_ulp_above_floor,
            floor: bounds.ulp_magnitude_floor,
            worst_index: hwx_vs_fp32_ref.worst_ulp_above_floor_index,
        });
    }

    if hwx_vs_fp32_ref.max_abs_err > bounds.max_abs_err {
        failures.push(GateFailureReason::MaxAbsErrExceeded {
            tensor_id,
            actual: hwx_vs_fp32_ref.max_abs_err,
            limit: bounds.max_abs_err,
            worst_index: hwx_vs_fp32_ref.worst_abs_index,
        });
    }

    if hwx_vs_fp32_ref.max_rel_err > bounds.max_rel_err {
        failures.push(GateFailureReason::MaxRelErrExceeded {
            tensor_id,
            actual: hwx_vs_fp32_ref.max_rel_err,
            limit: bounds.max_rel_err,
            floor: bounds.rel_err_floor,
        });
    }

    if hwx_vs_fp32_ref.rmse > bounds.max_rmse {
        failures.push(GateFailureReason::MaxRmseExceeded {
            tensor_id,
            actual: hwx_vs_fp32_ref.rmse,
            limit: bounds.max_rmse,
        });
    }

    if hwx_vs_fp32_ref.allclose_failures > 0 {
        failures.push(GateFailureReason::AllcloseViolated {
            tensor_id,
            failed_elements: hwx_vs_fp32_ref.allclose_failures,
            total_elements: hwx_vs_fp32_ref.count,
            max_excess: hwx_vs_fp32_ref.max_allclose_excess,
        });
    }

    if !hwx_vs_fp32_ref.cosine_similarity.is_finite()
        || hwx_vs_fp32_ref.cosine_similarity < bounds.min_cosine_similarity
    {
        failures.push(GateFailureReason::CosineSimilarityTooLow {
            tensor_id,
            actual: hwx_vs_fp32_ref.cosine_similarity,
            min_required: bounds.min_cosine_similarity,
        });
    }

    let report = TensorParityReport {
        tensor_id,
        tensor_name: tensor_name.into(),
        dtype,
        hwx_vs_fp16_ref,
        hwx_vs_fp32_ref,
        hwx_vs_f64_oracle,
        fp32_ref_vs_f64_oracle,
    };

    Ok((report, failures))
}

// ============================================================================
// Independent Double-Precision `f64` Ground-Truth Oracle (All 5 StencilANE Ops)
// ============================================================================

/// Independent pure-Rust double-precision `erf(x)` accurate to `< 1e-13` across
/// all finite inputs (Maclaurin series for `|x| <= 2.5` + 48-level Laplace continued
/// fraction for `erfc(|x|)` when `|x| > 2.5`).
#[must_use]
pub fn erf_f64_oracle(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return x;
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    if ax >= 6.5 {
        return sign;
    }

    let sqrt_pi = core::f64::consts::PI.sqrt();

    if ax <= 2.5 {
        // erf(x) = (2 / sqrt(pi)) * sum_{n=0..} (-1)^n * x^(2n+1) / (n! * (2n+1))
        let x2 = ax * ax;
        let mut term = ax;
        let mut sum = ax;
        for n in 1..=64 {
            term *= -x2 / (n as f64);
            let contrib = term / ((2 * n + 1) as f64);
            sum += contrib;
            if contrib.abs() <= 1e-17 * sum.abs() {
                break;
            }
        }
        return sign * (2.0 / sqrt_pi) * sum;
    }

    // Laplace continued fraction for erfc(ax):
    // erfc(x) = exp(-x^2) / (sqrt(pi) * (x + (1/2)/(x + 1/(x + (3/2)/(x + ...)))))
    let mut cf = 0.0f64;
    for k in (1..=48).rev() {
        cf = (0.5 * (k as f64)) / (ax + cf);
    }
    let erfc = (-ax * ax).exp() / (sqrt_pi * (ax + cf));
    sign * (1.0 - erfc)
}

/// Independent double-precision (`f64`) mathematical oracle evaluating all 5 Week-4
/// StencilANE operators without sharing implementation code with `h14_ir::eval_graph`.
pub fn eval_graph_f64_oracle(
    graph: &H14Graph,
    inputs: &BTreeMap<TensorId, Vec<f32>>,
) -> Result<BTreeMap<TensorId, Vec<f32>>, StencilGateError> {
    graph.validate()?;

    let mut env: BTreeMap<TensorId, Vec<f64>> = BTreeMap::new();

    for t in &graph.tensors {
        if let Some(provided) = inputs.get(&t.id) {
            let expected = t.shape.numel().unwrap_or(0);
            if provided.len() != expected {
                return Err(StencilGateError::ShapeMismatch(format!(
                    "oracle input `{}` expects {expected} elems, got {}",
                    t.name,
                    provided.len()
                )));
            }
            env.insert(t.id, provided.iter().map(|&v| f64::from(v)).collect());
        } else if let Some(ref cdata) = t.const_data_f32 {
            env.insert(t.id, cdata.iter().map(|&v| f64::from(v)).collect());
        }
    }

    for &inp in &graph.inputs {
        if !env.contains_key(&inp) {
            return Err(StencilGateError::Ir(IrError::MissingInputData(inp)));
        }
    }

    for node in &graph.nodes {
        let produced = match &node.op {
            H14Op::MatMulConv1x1(op) => {
                let inp_d = graph.require_tensor(op.input)?;
                let wt_d = graph.require_tensor(op.weight)?;
                let out_d = graph.require_tensor(op.output)?;
                let x = env
                    .get(&op.input)
                    .ok_or(IrError::MissingInputData(op.input))?;
                let w = env
                    .get(&op.weight)
                    .ok_or(IrError::MissingInputData(op.weight))?;
                let bias = match op.bias {
                    Some(bid) => Some(env.get(&bid).ok_or(IrError::MissingInputData(bid))?),
                    None => None,
                };
                let scale = f64::from(op.weight_scale);
                let out_numel = out_d
                    .shape
                    .numel()
                    .ok_or(IrError::SizeOverflow("oracle matmul output"))?;
                let mut out = vec![0.0f64; out_numel];

                match op.form {
                    MatMulForm::Conv1x1 => {
                        let (b_cnt, c_in, h_dim, w_dim) =
                            (inp_d.shape.n, inp_d.shape.c, inp_d.shape.h, inp_d.shape.w);
                        let c_out = wt_d.shape.n;
                        for b in 0..b_cnt {
                            for co in 0..c_out {
                                let b_val = bias.map_or(0.0, |bv| bv[co]);
                                for h in 0..h_dim {
                                    for ww in 0..w_dim {
                                        let mut acc = 0.0f64;
                                        for ci in 0..c_in {
                                            let xi = inp_d.shape.flat_index(b, ci, h, ww);
                                            let wi = wt_d.shape.flat_index(co, ci, 0, 0);
                                            acc += x[xi] * w[wi];
                                        }
                                        let oi = out_d.shape.flat_index(b, co, h, ww);
                                        out[oi] = acc * scale + b_val;
                                    }
                                }
                            }
                        }
                    }
                    MatMulForm::MatMul => {
                        let (b_cnt, h_cnt, m, k) =
                            (inp_d.shape.n, inp_d.shape.c, inp_d.shape.h, inp_d.shape.w);
                        let n = out_d.shape.w;
                        for b in 0..b_cnt {
                            let wb = if wt_d.shape.n == 1 { 0 } else { b };
                            for h in 0..h_cnt {
                                let wh = if wt_d.shape.c == 1 { 0 } else { h };
                                for i in 0..m {
                                    for j in 0..n {
                                        let mut acc = 0.0f64;
                                        for p in 0..k {
                                            let ai = inp_d.shape.flat_index(b, h, i, p);
                                            let wi = if op.transpose_rhs {
                                                wt_d.shape.flat_index(wb, wh, j, p)
                                            } else {
                                                wt_d.shape.flat_index(wb, wh, p, j)
                                            };
                                            acc += x[ai] * w[wi];
                                        }
                                        let b_val = bias.map_or(0.0, |bv| bv[j]);
                                        let oi = out_d.shape.flat_index(b, h, i, j);
                                        out[oi] = acc * scale + b_val;
                                    }
                                }
                            }
                        }
                    }
                }
                out
            }
            H14Op::LayerNorm(op) => {
                let inp_d = graph.require_tensor(op.input)?;
                let x = env
                    .get(&op.input)
                    .ok_or(IrError::MissingInputData(op.input))?;
                let gamma = match op.gamma {
                    Some(gid) => Some(env.get(&gid).ok_or(IrError::MissingInputData(gid))?),
                    None => None,
                };
                let beta = match op.beta {
                    Some(bid) => Some(env.get(&bid).ok_or(IrError::MissingInputData(bid))?),
                    None => None,
                };
                let (outer, axis_len, inner) = oracle_axis_strides(inp_d.shape, op.axis);
                let mut out = vec![0.0f64; x.len()];
                let eps = f64::from(op.eps);
                for o in 0..outer {
                    for inn in 0..inner {
                        let base = o * axis_len * inner + inn;
                        let mean = if op.rms_norm {
                            0.0
                        } else {
                            let s: f64 = (0..axis_len).map(|a| x[base + a * inner]).sum();
                            s / (axis_len as f64)
                        };
                        let var: f64 = (0..axis_len)
                            .map(|a| {
                                let d = x[base + a * inner] - mean;
                                d * d
                            })
                            .sum::<f64>()
                            / (axis_len as f64);
                        let inv_std = 1.0 / (var + eps).sqrt();
                        for a in 0..axis_len {
                            let idx = base + a * inner;
                            let g = gamma.map_or(1.0, |gv| gv[a]);
                            let b = beta.map_or(0.0, |bv| bv[a]);
                            out[idx] = (x[idx] - mean) * inv_std * g + b;
                        }
                    }
                }
                out
            }
            H14Op::Activation(op) => {
                let x = env
                    .get(&op.input)
                    .ok_or(IrError::MissingInputData(op.input))?;
                x.iter()
                    .map(|&v| match op.kind {
                        ActivationKind::GeluExact => {
                            0.5 * v * (1.0 + erf_f64_oracle(v * core::f64::consts::FRAC_1_SQRT_2))
                        }
                        ActivationKind::GeluTanh => {
                            let c = (2.0 / core::f64::consts::PI).sqrt();
                            0.5 * v * (1.0 + (c * (v + 0.044715 * v * v * v)).tanh())
                        }
                        ActivationKind::Silu => {
                            let sig = if v >= 0.0 {
                                1.0 / (1.0 + (-v).exp())
                            } else {
                                let ev = v.exp();
                                ev / (1.0 + ev)
                            };
                            v * sig
                        }
                        ActivationKind::Relu => v.max(0.0),
                        ActivationKind::Sigmoid => {
                            if v >= 0.0 {
                                1.0 / (1.0 + (-v).exp())
                            } else {
                                let ev = v.exp();
                                ev / (1.0 + ev)
                            }
                        }
                    })
                    .collect()
            }
            H14Op::Softmax(op) => {
                let inp_d = graph.require_tensor(op.input)?;
                let x = env
                    .get(&op.input)
                    .ok_or(IrError::MissingInputData(op.input))?;
                let (outer, axis_len, inner) = oracle_axis_strides(inp_d.shape, op.axis);
                let mut out = vec![0.0f64; x.len()];
                let scale = f64::from(op.scale);
                let h_dim = inp_d.shape.h;
                for o in 0..outer {
                    let row_h = if op.causal_mask { o % h_dim } else { axis_len };
                    for inn in 0..inner {
                        let base = o * axis_len * inner + inn;
                        let mut max_v = f64::NEG_INFINITY;
                        for a in 0..axis_len {
                            if op.causal_mask && a > row_h {
                                continue;
                            }
                            let scaled = x[base + a * inner] * scale;
                            if scaled > max_v {
                                max_v = scaled;
                            }
                        }
                        let mut sum = 0.0f64;
                        let mut exps = vec![0.0f64; axis_len];
                        for (a, slot) in exps.iter_mut().enumerate() {
                            if op.causal_mask && a > row_h {
                                continue;
                            }
                            let e = (x[base + a * inner] * scale - max_v).exp();
                            *slot = e;
                            sum += e;
                        }
                        for (a, &e) in exps.iter().enumerate() {
                            out[base + a * inner] = if sum > 0.0 { e / sum } else { 0.0 };
                        }
                    }
                }
                out
            }
            H14Op::ResidualAdd(op) => {
                let ld = graph.require_tensor(op.lhs)?;
                let rd = graph.require_tensor(op.rhs)?;
                let lhs = env.get(&op.lhs).ok_or(IrError::MissingInputData(op.lhs))?;
                let rhs = env.get(&op.rhs).ok_or(IrError::MissingInputData(op.rhs))?;
                let alpha = f64::from(op.alpha);
                let beta = f64::from(op.beta);
                let mut out = vec![0.0f64; lhs.len()];
                for n in 0..ld.shape.n {
                    let rn = if rd.shape.n == 1 { 0 } else { n };
                    for c in 0..ld.shape.c {
                        let rc = if rd.shape.c == 1 { 0 } else { c };
                        for h in 0..ld.shape.h {
                            let rh = if rd.shape.h == 1 { 0 } else { h };
                            for w in 0..ld.shape.w {
                                let rw = if rd.shape.w == 1 { 0 } else { w };
                                let li = ld.shape.flat_index(n, c, h, w);
                                let ri = rd.shape.flat_index(rn, rc, rh, rw);
                                out[li] = alpha * lhs[li] + beta * rhs[ri];
                            }
                        }
                    }
                }
                out
            }
            H14Op::DepthwiseConv1d(op) => {
                let inp_d = graph.require_tensor(op.input)?;
                let out_d = graph.require_tensor(op.output)?;
                let x = env
                    .get(&op.input)
                    .ok_or(IrError::MissingInputData(op.input))?;
                let w = env
                    .get(&op.weight)
                    .ok_or(IrError::MissingInputData(op.weight))?;
                let bias = match op.bias {
                    Some(bid) => Some(env.get(&bid).ok_or(IrError::MissingInputData(bid))?),
                    None => None,
                };
                let (n_cnt, c_cnt, h_cnt, w_in) =
                    (inp_d.shape.n, inp_d.shape.c, inp_d.shape.h, inp_d.shape.w);
                let w_out = out_d.shape.w;
                let k = op.kernel_size;
                let left_pad = op.padding as isize;
                let out_numel = out_d
                    .shape
                    .numel()
                    .ok_or(IrError::SizeOverflow("oracle dwconv1d output"))?;
                let mut out = vec![0.0f64; out_numel];
                for n in 0..n_cnt {
                    for c in 0..c_cnt {
                        let b_val = bias.map_or(0.0, |bv| bv[c]);
                        let w_base = c * k;
                        for h in 0..h_cnt {
                            for ow in 0..w_out {
                                let mut acc = 0.0f64;
                                for ki in 0..k {
                                    let iw =
                                        (ow * op.stride + ki * op.dilation) as isize - left_pad;
                                    if iw >= 0 && (iw as usize) < w_in {
                                        let xi = inp_d.shape.flat_index(n, c, h, iw as usize);
                                        acc += x[xi] * w[w_base + ki];
                                    }
                                }
                                let oi = out_d.shape.flat_index(n, c, h, ow);
                                out[oi] = acc + b_val;
                            }
                        }
                    }
                }
                out
            }
            H14Op::FlashAttention(op) => {
                let q_d = graph.require_tensor(op.q)?;
                let k_d = graph.require_tensor(op.k)?;
                let out_d = graph.require_tensor(op.output)?;
                let q = env.get(&op.q).ok_or(IrError::MissingInputData(op.q))?;
                let k = env.get(&op.k).ok_or(IrError::MissingInputData(op.k))?;
                let v = env.get(&op.v).ok_or(IrError::MissingInputData(op.v))?;
                let (b_cnt, h_q, s_q, d_head) =
                    (q_d.shape.n, q_d.shape.c, q_d.shape.h, q_d.shape.w);
                let (h_kv, s_kv) = (k_d.shape.c, k_d.shape.h);
                let gqa_ratio = h_q / h_kv;
                let scale = f64::from(op.scale);
                let out_numel = out_d
                    .shape
                    .numel()
                    .ok_or(IrError::SizeOverflow("oracle flash_attn out"))?;
                let mut out = vec![0.0f64; out_numel];
                let mut scores = vec![f64::NEG_INFINITY; s_kv];
                let mut probs = vec![0.0f64; s_kv];

                for b in 0..b_cnt {
                    for hq in 0..h_q {
                        let hkv = hq / gqa_ratio;
                        let slope = if op.alibi_slopes {
                            flash_attention_alibi_slope(hq, h_q)
                        } else {
                            0.0
                        };
                        let q_head = (b * h_q + hq) * s_q * d_head;
                        let kv_head = (b * h_kv + hkv) * s_kv * d_head;
                        for qi in 0..s_q {
                            let q_abs = qi + s_kv.saturating_sub(s_q);
                            let mut m_max = f64::NEG_INFINITY;
                            for (kvi, slot) in scores.iter_mut().enumerate() {
                                if flash_attention_is_masked(
                                    op.mask,
                                    qi,
                                    kvi,
                                    s_q,
                                    s_kv,
                                    op.window_or_chunk_size,
                                ) {
                                    *slot = f64::NEG_INFINITY;
                                    continue;
                                }
                                let mut dot = 0.0f64;
                                for r in 0..d_head {
                                    dot += q[q_head + qi * d_head + r]
                                        * k[kv_head + kvi * d_head + r];
                                }
                                let mut logit = dot * scale;
                                if op.alibi_slopes {
                                    logit -= slope * (q_abs.abs_diff(kvi) as f64);
                                }
                                *slot = logit;
                                if logit > m_max {
                                    m_max = logit;
                                }
                            }
                            if !m_max.is_finite() {
                                continue;
                            }
                            let mut l_sum = 0.0f64;
                            for (kvi, &sc) in scores.iter().enumerate() {
                                if sc.is_finite() {
                                    let p = (sc - m_max).exp();
                                    probs[kvi] = p;
                                    l_sum += p;
                                } else {
                                    probs[kvi] = 0.0;
                                }
                            }
                            let inv_l = if l_sum > 0.0 { 1.0 / l_sum } else { 0.0 };
                            for r in 0..d_head {
                                let mut acc = 0.0f64;
                                for (kvi, &p) in probs.iter().enumerate() {
                                    if p != 0.0 {
                                        acc += p * v[kv_head + kvi * d_head + r];
                                    }
                                }
                                out[q_head + qi * d_head + r] = acc * inv_l;
                            }
                        }
                    }
                }
                out
            }
            H14Op::QuantizedMatMul(op) => {
                let inp_d = graph.require_tensor(op.input)?;
                let wt_d = graph.require_tensor(op.weight_q4)?;
                let out_d = graph.require_tensor(op.output)?;
                let x = env.get(&op.input).ok_or(IrError::MissingInputData(op.input))?;
                let w = env
                    .get(&op.weight_q4)
                    .ok_or(IrError::MissingInputData(op.weight_q4))?;
                let sz = env
                    .get(&op.scale_zero)
                    .ok_or(IrError::MissingInputData(op.scale_zero))?;
                let dims = op.extract_dims(graph)?;
                let group_elems = op.group_size.resolve(dims.k);
                let asym = wt_d.dtype == DType::UInt4Asym;
                let sz_planes = if asym { 2 } else { 1 };
                let global_scale = f64::from(op.act_scale) * f64::from(op.weight_global_scale);
                let out_numel = out_d
                    .shape
                    .numel()
                    .ok_or(IrError::SizeOverflow("oracle qmatmul out"))?;
                let mut out = vec![0.0f64; out_numel];

                let dequant_w = |q_raw: f64, n_idx: usize, k_idx: usize| -> f64 {
                    let g = k_idx / group_elems;
                    let q = if asym {
                        q_raw.round().clamp(0.0, 15.0)
                    } else {
                        q_raw.round().clamp(-8.0, 7.0)
                    };
                    let s = sz[g * sz_planes * dims.n + n_idx];
                    let neg_zp_s = if asym {
                        sz[(g * 2 + 1) * dims.n + n_idx]
                    } else {
                        0.0
                    };
                    q * s + neg_zp_s
                };

                match op.form {
                    MatMulForm::Conv1x1 => {
                        let spatial = inp_d.shape.h * inp_d.shape.w;
                        for b in 0..dims.batch {
                            for co in 0..dims.n {
                                for s in 0..spatial {
                                    let mut acc = 0.0f64;
                                    for ci in 0..dims.k {
                                        let xv = x[(b * dims.k + ci) * spatial + s];
                                        let wv = dequant_w(w[co * dims.k + ci], co, ci);
                                        acc += xv * wv;
                                    }
                                    out[(b * dims.n + co) * spatial + s] = acc * global_scale;
                                }
                            }
                        }
                    }
                    MatMulForm::MatMul => {
                        for bh in 0..dims.batch {
                            let a_base = bh * dims.m * dims.k;
                            let o_base = bh * dims.m * dims.n;
                            for i in 0..dims.m {
                                for j in 0..dims.n {
                                    let mut acc = 0.0f64;
                                    for p in 0..dims.k {
                                        let xv = x[a_base + i * dims.k + p];
                                        let q = if op.transpose_rhs {
                                            w[j * dims.k + p]
                                        } else {
                                            w[p * dims.n + j]
                                        };
                                        acc += xv * dequant_w(q, j, p);
                                    }
                                    out[o_base + i * dims.n + j] = acc * global_scale;
                                }
                            }
                        }
                    }
                }
                out
            }
        };
        env.insert(node.op.output(), produced);
    }

    Ok(env
        .into_iter()
        .map(|(tid, vals)| (tid, vals.into_iter().map(|v| v as f32).collect()))
        .collect())
}

fn oracle_axis_strides(shape: TensorShape, axis: TensorAxis) -> (usize, usize, usize) {
    let dims = shape.dims();
    let ax = axis as usize;
    let outer: usize = dims[..ax].iter().product();
    let axis_len = dims[ax];
    let inner: usize = dims[ax + 1..].iter().product();
    (outer, axis_len, inner)
}

// ============================================================================
// Wire Tensor Codecs & HWX-over-PingPong Loopback Kernel
// ============================================================================

/// Pack `f32` tensor elements into exact wire-format little-endian bytes for `dtype`.
#[must_use]
pub fn pack_tensor_wire_bytes(values: &[f32], dtype: DType) -> Vec<u8> {
    match dtype {
        DType::Fp16 => pack_f32_slice_to_f16_le(values),
        DType::Fp32 => {
            let mut out = Vec::with_capacity(values.len().saturating_mul(4));
            for &v in values {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }
        DType::Int8 => values
            .iter()
            .map(|&v| (v.round().clamp(-128.0, 127.0) as i8) as u8)
            .collect(),
        DType::Int4Sym => pack_f32_slice_to_int4_le(values, false),
        DType::UInt4Asym => pack_f32_slice_to_int4_le(values, true),
    }
}

/// Unpack `elem_count` wire-format elements of `dtype` from the prefix of `bytes`.
pub fn unpack_tensor_wire_bytes(
    bytes: &[u8],
    dtype: DType,
    elem_count: usize,
) -> Result<Vec<f32>, StencilGateError> {
    let needed = dtype
        .storage_bytes_for_elems(elem_count)
        .ok_or_else(|| StencilGateError::ShapeMismatch("wire byte count overflow".to_string()))?;
    if bytes.len() < needed {
        return Err(StencilGateError::ShapeMismatch(format!(
            "wire buffer too short for {elem_count}x{dtype:?}: got {} B, need {needed} B",
            bytes.len()
        )));
    }
    let slice = &bytes[..needed];
    match dtype {
        DType::Fp16 => Ok(unpack_f16_le_to_f32(slice)?),
        DType::Fp32 => {
            let mut out = Vec::with_capacity(elem_count);
            for chunk in slice.as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(*chunk));
            }
            Ok(out)
        }
        DType::Int8 => Ok(slice.iter().map(|&b| f32::from(b as i8)).collect()),
        DType::Int4Sym => Ok(unpack_int4_le_to_f32(slice, elem_count, false)?),
        DType::UInt4Asym => Ok(unpack_int4_le_to_f32(slice, elem_count, true)?),
    }
}

/// Real compiled-HWX kernel callback executed inside `PingPongRuntime<LoopbackBackend>`'s
/// E-core worker thread on every `DRM_IOCTL_ANE_EXEC` dispatch.
///
/// Strictly:
/// 1. Decodes and CRC-verifies `ctx.program_hwx()` via [`decode_hwx`].
/// 2. Enforces `<= 32 MiB` peak SRAM and `0 B` AGX GPU VRAM in the decoded HWX header.
/// 3. Unpacks all input `DrmAneExecIo` BOs using exact wire `DType` codecs.
/// 4. Executes the decoded HWX binary (including Section 5 weights and Section 2 TDs)
///    via [`execute_decoded_hwx`].
/// 5. Packs every output tensor back into its output `DrmAneExecIo` BO.
pub fn execute_hwx_loopback_kernel(
    ctx: &LoopbackExecContext<'_>,
    precision: EvalPrecision,
) -> Result<(), i32> {
    let raw_hwx = ctx.program_hwx();
    if raw_hwx.is_empty() {
        return Err(EINVAL);
    }

    let decoded = decode_hwx(raw_hwx).map_err(|_| EINVAL)?;
    if !decoded.fits_within_32mib_zero_vram() {
        return Err(EINVAL);
    }

    let mut input_indices: Vec<(usize, &DrmAneExecIo)> = Vec::new();
    let mut output_indices: Vec<(usize, &DrmAneExecIo)> = Vec::new();
    for idx in 0..ctx.io_count() {
        let entry = ctx.io_entry(idx).ok_or(EINVAL)?;
        match entry.buf_type {
            ANE_BUF_TYPE_INPUT => input_indices.push((idx, entry)),
            ANE_BUF_TYPE_OUTPUT => output_indices.push((idx, entry)),
            _ => return Err(EINVAL),
        }
    }

    if input_indices.len() != decoded.generic.inputs.len()
        || output_indices.len() != decoded.generic.outputs.len()
    {
        return Err(EINVAL);
    }

    let mut input_map: BTreeMap<TensorId, Vec<f32>> = BTreeMap::new();
    for (pos, (io_idx, entry)) in input_indices.into_iter().enumerate() {
        let candidate_id = TensorId(entry.buffer_id);
        let tid = if decoded.generic.inputs.contains(&candidate_id) {
            candidate_id
        } else {
            decoded.generic.inputs[pos]
        };
        let trec = decoded
            .generic
            .tensors
            .iter()
            .find(|t| t.tensor_id == tid)
            .ok_or(EINVAL)?;
        let numel = trec.shape.numel().ok_or(EINVAL)?;
        let raw_bytes = ctx.read_io(io_idx)?;
        let unpacked = unpack_tensor_wire_bytes(&raw_bytes, trec.dtype, numel).map_err(|_| EINVAL)?;
        input_map.insert(tid, unpacked);
    }

    let results = execute_decoded_hwx(&decoded, &input_map, precision).map_err(|_| EIO)?;

    for (pos, (io_idx, entry)) in output_indices.into_iter().enumerate() {
        let candidate_id = TensorId(entry.buffer_id);
        let tid = if decoded.generic.outputs.contains(&candidate_id) {
            candidate_id
        } else {
            decoded.generic.outputs[pos]
        };
        let trec = decoded
            .generic
            .tensors
            .iter()
            .find(|t| t.tensor_id == tid)
            .ok_or(EINVAL)?;
        let vals = results.get(&tid).ok_or(EIO)?;
        let packed = pack_tensor_wire_bytes(vals, trec.dtype);
        ctx.write_io(io_idx, &packed)?;
    }

    Ok(())
}

/// Construct a reusable [`LoopbackKernel`] executing compiled HWX binaries in `precision`.
#[must_use]
pub fn make_hwx_loopback_kernel(precision: EvalPrecision) -> Arc<LoopbackKernel> {
    Arc::new(move |ctx: &LoopbackExecContext<'_>| execute_hwx_loopback_kernel(ctx, precision))
}

/// Spawn a double-buffered E-core [`PingPongRuntime<LoopbackBackend>`] wired to execute
/// compiled H14G HWX binaries cleanly with zero ANE hardware (`ane_t6021` untouched).
pub fn spawn_hwx_pingpong_runtime(
    precision: EvalPrecision,
    runtime_cfg: RuntimeConfig,
) -> Result<PingPongRuntime<LoopbackBackend>, StencilGateError> {
    let backend = LoopbackBackend::with_custom_kernel(move |ctx| {
        execute_hwx_loopback_kernel(ctx, precision)
    });
    PingPongRuntime::spawn(backend, runtime_cfg).map_err(|err| StencilGateError::Io(err.to_string()))
}

// ============================================================================
// Differential Kill-Gate Runner, Telemetry & Scoreboard Report
// ============================================================================

/// One self-contained Week-4 StencilANE differential verification case.
#[derive(Debug, Clone)]
pub struct StencilGateCase {
    pub name: String,
    pub graph: H14Graph,
    pub inputs: BTreeMap<TensorId, Vec<f32>>,
    pub scheduler_config: SchedulerConfig,
    pub emit_config: EmitConfig,
    pub bounds: ParityBounds,
    pub readback_mode: ReadbackMode,
    pub preferred_slot: Option<SlotId>,
}

impl StencilGateCase {
    /// Construct a case with safe M2 defaults (`30 MiB` SRAM cap, `ExplicitReadback`, `0 B` VRAM).
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        graph: H14Graph,
        inputs: BTreeMap<TensorId, Vec<f32>>,
        bounds: ParityBounds,
    ) -> Self {
        Self {
            name: name.into(),
            graph,
            inputs,
            scheduler_config: SchedulerConfig::m2_h14_safe(),
            emit_config: EmitConfig::m2_h14_default(),
            bounds,
            readback_mode: ReadbackMode::ExplicitReadback,
            preferred_slot: None,
        }
    }

    #[must_use]
    pub fn with_scheduler_config(mut self, cfg: SchedulerConfig) -> Self {
        self.scheduler_config = cfg;
        self
    }

    #[must_use]
    pub fn with_emit_config(mut self, cfg: EmitConfig) -> Self {
        self.emit_config = cfg;
        self
    }

    #[must_use]
    pub fn with_readback_mode(mut self, mode: ReadbackMode) -> Self {
        self.readback_mode = mode;
        self
    }

    #[must_use]
    pub fn with_preferred_slot(mut self, slot: SlotId) -> Self {
        self.preferred_slot = Some(slot);
        self
    }
}

/// Hardware, memory, compiler, and PingPong runtime telemetry collected for one verified case.
#[derive(Debug, Clone, PartialEq)]
pub struct CaseExecutionTelemetry {
    pub opcodes_covered: Vec<OpOpcode>,
    pub covers_all_five_ops: bool,
    pub peak_sram_bytes: usize,
    pub hwx_header_peak_sram_bytes: usize,
    pub runtime_peak_sram_bytes: usize,
    pub sram_budget_bytes: usize,
    pub sram_reuse_ratio: f32,
    pub agx_gpu_vram_bytes: u64,
    pub gpu_mem_limit_pct: f64,
    pub host_bo_total_bytes: usize,
    pub tile_count: usize,
    pub is_tiled: bool,
    pub td_count: usize,
    pub hwx_bytes: usize,
    pub hwx_bit_exact_roundtrip: bool,
    pub disassembly_lines: usize,
    pub executed_slot: SlotId,
    pub fw_generation: u64,
    pub retried_after_reset: bool,
    pub sync_brackets_balanced: bool,
    pub leaked_bos: usize,
}

/// Complete verification verdict for a single [`StencilGateCase`].
#[derive(Debug, Clone, PartialEq)]
pub struct CaseGateReport {
    pub case_name: String,
    pub passed: bool,
    pub telemetry: CaseExecutionTelemetry,
    pub outputs: Vec<TensorParityReport>,
    pub failures: Vec<GateFailureReason>,
}

impl CaseGateReport {
    /// Worst FP16 ULP distance vs FP32 reference across normal-scale elements (`|ref| >= floor`).
    #[must_use]
    pub fn worst_f16_ulp_above_floor(&self) -> u16 {
        self.outputs
            .iter()
            .map(|o| o.hwx_vs_fp32_ref.max_f16_ulp_above_floor)
            .max()
            .unwrap_or(0)
    }

    /// Worst FP16 ULP distance between compiled HWX execution and H14G FP16 reference (`0` ideal).
    #[must_use]
    pub fn worst_f16_ulp_vs_fp16_ref(&self) -> u16 {
        self.outputs
            .iter()
            .map(|o| o.hwx_vs_fp16_ref.max_f16_ulp)
            .max()
            .unwrap_or(0)
    }

    /// Worst absolute error vs FP32 reference across all output tensors.
    #[must_use]
    pub fn worst_abs_err(&self) -> f32 {
        self.outputs
            .iter()
            .map(|o| o.hwx_vs_fp32_ref.max_abs_err)
            .fold(0.0f32, f32::max)
    }

    /// Worst RMSE vs FP32 reference across all output tensors.
    #[must_use]
    pub fn worst_rmse(&self) -> f32 {
        self.outputs
            .iter()
            .map(|o| o.hwx_vs_fp32_ref.rmse)
            .fold(0.0f32, f32::max)
    }

    /// Minimum cosine similarity vs FP32 reference across all output tensors.
    #[must_use]
    pub fn min_cosine_similarity(&self) -> f64 {
        self.outputs
            .iter()
            .map(|o| o.hwx_vs_fp32_ref.cosine_similarity)
            .fold(1.0f64, |acc, v| if v < acc { v } else { acc })
    }
}

/// RAII host-side allocation bundle ensuring every BO is freed even on early error paths.
struct LoadedHwxProgram<'a> {
    runtime: &'a PingPongRuntime<LoopbackBackend>,
    program: ProgramHandle,
    program_bo: BufferHandle,
    weight_bos: Vec<BufferHandle>,
}

impl<'a> LoadedHwxProgram<'a> {
    fn load(
        runtime: &'a PingPongRuntime<LoopbackBackend>,
        label: &str,
        hwx: &HwxBinary,
    ) -> Result<Self, StencilGateError> {
        let decoded = hwx.decoded();
        let raw_bytes = hwx.as_bytes();
        let program_bo = runtime.allocate_bo(BufferSpec::ane_bo(raw_bytes.len() as u64))?;
        if let Err(err) = runtime.write_bo(program_bo, 0, raw_bytes) {
            let _ = runtime.free_bo(program_bo);
            return Err(err.into());
        }

        let plan = match decoded.to_uapi_program_plan(program_bo.bo_handle) {
            Ok(p) => p,
            Err(err) => {
                let _ = runtime.free_bo(program_bo);
                return Err(err.into());
            }
        };

        // Allocate real 16 KiB-aligned weight BOs backing every DrmAneGenericBind.
        let mut weight_bos = Vec::with_capacity(plan.generic_binds.len());
        let mut remapped_generics = Vec::with_capacity(plan.generic_binds.len());
        for bind in &plan.generic_binds {
            match runtime.allocate_bo(BufferSpec::ane_bo(bind.size)) {
                Ok(wbo) => {
                    weight_bos.push(wbo);
                    remapped_generics.push(DrmAneGenericBind::new(
                        bind.buffer_id,
                        wbo.bo_handle,
                        bind.buf_type,
                        wbo.aligned_size,
                    ));
                }
                Err(err) => {
                    for bo in weight_bos {
                        let _ = runtime.free_bo(bo);
                    }
                    let _ = runtime.free_bo(program_bo);
                    return Err(err.into());
                }
            }
        }

        let image = ProgramImage::new(
            label,
            plan.sections,
            remapped_generics,
            raw_bytes.to_vec(),
            decoded.header.peak_sram_bytes as usize,
        );
        let program = match runtime.load_program(&image) {
            Ok(handle) => handle,
            Err(err) => {
                for bo in weight_bos {
                    let _ = runtime.free_bo(bo);
                }
                let _ = runtime.free_bo(program_bo);
                return Err(err.into());
            }
        };

        Ok(Self {
            runtime,
            program,
            program_bo,
            weight_bos,
        })
    }
}

impl Drop for LoadedHwxProgram<'_> {
    fn drop(&mut self) {
        let _ = self.runtime.backend().unload_program(self.program);
        for bo in &self.weight_bos {
            let _ = self.runtime.free_bo(*bo);
        }
        let _ = self.runtime.free_bo(self.program_bo);
    }
}

/// RAII IO BO bundle for a single submission (auto-frees on drop).
struct SubmissionIoBundle<'a> {
    runtime: &'a PingPongRuntime<LoopbackBackend>,
    input_entries: Vec<(TensorId, BufferHandle, DType, usize)>,
    output_entries: Vec<(TensorId, BufferHandle, DType, usize)>,
    exec_io: Vec<DrmAneExecIo>,
}

impl<'a> SubmissionIoBundle<'a> {
    fn allocate(
        runtime: &'a PingPongRuntime<LoopbackBackend>,
        graph: &H14Graph,
    ) -> Result<Self, StencilGateError> {
        let mut input_entries = Vec::with_capacity(graph.inputs.len());
        let mut output_entries = Vec::with_capacity(graph.outputs.len());
        let mut exec_io = Vec::with_capacity(graph.inputs.len() + graph.outputs.len());

        let cleanup = |rt: &PingPongRuntime<LoopbackBackend>,
                       ins: &[(TensorId, BufferHandle, DType, usize)],
                       outs: &[(TensorId, BufferHandle, DType, usize)]| {
            for &(_, bo, _, _) in ins {
                let _ = rt.free_bo(bo);
            }
            for &(_, bo, _, _) in outs {
                let _ = rt.free_bo(bo);
            }
        };

        for &tid in &graph.inputs {
            let t = graph.require_tensor(tid)?;
            let numel = t
                .shape
                .numel()
                .ok_or(IrError::SizeOverflow("input tensor numel"))?;
            let host_bytes = t
                .host_bo_bytes()
                .ok_or(IrError::SizeOverflow("input host_bo_bytes"))? as u64;
            match runtime.allocate_bo(BufferSpec::strict_ane_bo(host_bytes)) {
                Ok(bo) => {
                    exec_io.push(bo.exec_io_sized(tid.0, ANE_BUF_TYPE_INPUT, bo.aligned_size));
                    input_entries.push((tid, bo, t.dtype, numel));
                }
                Err(err) => {
                    cleanup(runtime, &input_entries, &output_entries);
                    return Err(err.into());
                }
            }
        }

        for &tid in &graph.outputs {
            let t = graph.require_tensor(tid)?;
            let numel = t
                .shape
                .numel()
                .ok_or(IrError::SizeOverflow("output tensor numel"))?;
            let host_bytes = t
                .host_bo_bytes()
                .ok_or(IrError::SizeOverflow("output host_bo_bytes"))? as u64;
            match runtime.allocate_bo(BufferSpec::strict_ane_bo(host_bytes)) {
                Ok(bo) => {
                    exec_io.push(bo.exec_io_sized(tid.0, ANE_BUF_TYPE_OUTPUT, bo.aligned_size));
                    output_entries.push((tid, bo, t.dtype, numel));
                }
                Err(err) => {
                    cleanup(runtime, &input_entries, &output_entries);
                    return Err(err.into());
                }
            }
        }

        Ok(Self {
            runtime,
            input_entries,
            output_entries,
            exec_io,
        })
    }

    fn input_bos(&self) -> Vec<BufferHandle> {
        self.input_entries.iter().map(|&(_, bo, _, _)| bo).collect()
    }

    fn output_bos(&self) -> Vec<BufferHandle> {
        self.output_entries.iter().map(|&(_, bo, _, _)| bo).collect()
    }
}

impl Drop for SubmissionIoBundle<'_> {
    fn drop(&mut self) {
        for &(_, bo, _, _) in &self.input_entries {
            let _ = self.runtime.free_bo(bo);
        }
        for &(_, bo, _, _) in &self.output_entries {
            let _ = self.runtime.free_bo(bo);
        }
    }
}

/// Automated differential verification runner driving the full `h14_ir -> tile_scheduler ->
/// hwx_emit -> pingpong_runtime` pipeline against FP16, FP32, and `f64` oracle references.
pub struct StencilGateRunner {
    runtime: PingPongRuntime<LoopbackBackend>,
}

impl StencilGateRunner {
    /// Spawn a runner backed by a default E-core PingPong HWX loopback runtime.
    pub fn new() -> Result<Self, StencilGateError> {
        Self::with_config(RuntimeConfig::default())
    }

    /// Spawn a runner with a custom [`RuntimeConfig`].
    pub fn with_config(runtime_cfg: RuntimeConfig) -> Result<Self, StencilGateError> {
        let runtime = spawn_hwx_pingpong_runtime(EvalPrecision::H14Fp16AccumFp32, runtime_cfg)?;
        Ok(Self { runtime })
    }

    /// Borrow the underlying E-core [`PingPongRuntime<LoopbackBackend>`].
    #[must_use]
    pub fn runtime(&self) -> &PingPongRuntime<LoopbackBackend> {
        &self.runtime
    }

    /// Snapshot cumulative runtime statistics and memory ledger state.
    #[must_use]
    pub fn stats(&self) -> RuntimeStats {
        self.runtime.stats()
    }

    /// Compile, schedule, emit, round-trip, execute via E-core PingPong loopback, and
    /// differentially verify one [`StencilGateCase`].
    pub fn verify_case(&self, case: &StencilGateCase) -> Result<CaseGateReport, StencilGateError> {
        case.bounds.validate()?;

        // 1. Validate SSA IR & compute 3 independent reference outputs.
        let summary = case.graph.validate()?;
        let fp32_ref_env = eval_graph(&case.graph, &case.inputs, EvalPrecision::Fp32Reference)?;
        let fp16_ref_env = eval_graph(&case.graph, &case.inputs, EvalPrecision::H14Fp16AccumFp32)?;
        let f64_oracle_env = eval_graph_f64_oracle(&case.graph, &case.inputs)?;

        // 2. Schedule static 32 MiB H14G SRAM buffer lifetimes & verify invariants.
        let schedule = schedule_graph(&case.graph, &case.scheduler_config)?;
        schedule.verify_invariants()?;

        // 3. Emit checksummed H14G TD / HWX binary & verify bit-exact round-trip + disassembly.
        let hwx = compile_and_emit(&case.graph, &schedule, &case.emit_config)?;
        let decoded = decode_hwx(hwx.as_bytes())?;
        let reencoded = encode_decoded_hwx(&decoded)?;
        let hwx_bit_exact_roundtrip = reencoded == hwx.as_bytes();
        let disasm_from_bytes = disassemble_hwx(hwx.as_bytes())?;
        let disasm_from_bin = hwx.disassemble();
        let disassembly_lines = disasm_from_bytes.lines().count();

        let mut failures: Vec<GateFailureReason> = Vec::new();
        if case.bounds.require_bit_exact_hwx_roundtrip && !hwx_bit_exact_roundtrip {
            failures.push(GateFailureReason::HwxRoundtripMismatch {
                expected_len: hwx.len(),
                actual_len: reencoded.len(),
            });
        }
        if disasm_from_bytes != disasm_from_bin {
            failures.push(GateFailureReason::CustomInvariantFailed(
                "disassemble_hwx(bytes) disagreed with HwxBinary::disassemble()".to_string(),
            ));
        }

        // Verify SRAM <= bounds.max_sram_bytes <= 32 MiB and AGX VRAM == 0 B at IR, schedule & HWX stages.
        check_memory_limits(
            "ir_summary",
            0,
            summary.agx_gpu_vram_bytes as u64,
            0.0,
            &case.bounds,
            &mut failures,
        );
        check_memory_limits(
            "tile_schedule",
            schedule.report.peak_sram_bytes,
            schedule.report.agx_gpu_vram_bytes as u64,
            f64::from(schedule.report.gpu_mem_limit_pct),
            &case.bounds,
            &mut failures,
        );
        check_memory_limits(
            "hwx_header",
            decoded.header.peak_sram_bytes as usize,
            u64::from(decoded.header.agx_gpu_vram_bytes),
            if decoded.header.agx_gpu_vram_bytes == 0 {
                0.0
            } else {
                100.0
            },
            &case.bounds,
            &mut failures,
        );

        // 4. Execute compiled HWX bytes through the E-core PingPong runtime with full DMA-BUF sync.
        let (
            hwx_outputs,
            executed_slot,
            fw_generation,
            retried_after_reset,
            sync_brackets_balanced,
            exec_mem_snapshot,
        ) = {
            let loaded = LoadedHwxProgram::load(&self.runtime, &case.name, &hwx)?;
            let io_bundle = SubmissionIoBundle::allocate(&self.runtime, &case.graph)?;

            let mut lease = match case.preferred_slot {
                Some(slot) => self.runtime.try_acquire_slot(slot)?,
                None => self.runtime.acquire_slot_blocking(Some(Duration::from_secs(5)))?,
            };

            let in_bos = io_bundle.input_bos();
            lease.begin_cpu_write(&in_bos)?;
            for &(tid, bo, dtype, _) in &io_bundle.input_entries {
                let vals = case
                    .inputs
                    .get(&tid)
                    .ok_or(IrError::MissingInputData(tid))?;
                let wire = pack_tensor_wire_bytes(vals, dtype);
                lease.write_bo(bo, 0, &wire)?;
            }
            lease.end_cpu_write(&in_bos)?;

            let submission = RuntimeSubmission::new(loaded.program, io_bundle.exec_io.clone())
                .with_priority(case.emit_config.default_priority)
                .with_timeout_ms(case.emit_config.default_timeout_ms)
                .with_input_bos(in_bos)
                .with_output_bos(io_bundle.output_bos())
                .with_sram_working_set_bytes(schedule.report.peak_sram_bytes)
                .with_readback_mode(case.readback_mode);

            let fut = lease.submit(submission)?;
            let mut receipt = block_on(fut)?;

            let mut hwx_outputs: BTreeMap<TensorId, Vec<f32>> = BTreeMap::new();
            let audit = if let Some(guard) = receipt.readback_guard.take() {
                for &(tid, bo, dtype, numel) in &io_bundle.output_entries {
                    let needed = dtype.storage_bytes_for_elems(numel).ok_or_else(|| {
                        StencilGateError::ShapeMismatch("output byte count overflow".to_string())
                    })?;
                    let mut raw = vec![0u8; needed];
                    guard.read_bo(bo, 0, &mut raw)?;
                    let unpacked = unpack_tensor_wire_bytes(&raw, dtype, numel)?;
                    hwx_outputs.insert(tid, unpacked);
                }
                guard.finish()?
            } else {
                for &(tid, bo, dtype, numel) in &io_bundle.output_entries {
                    let needed = dtype.storage_bytes_for_elems(numel).ok_or_else(|| {
                        StencilGateError::ShapeMismatch("output byte count overflow".to_string())
                    })?;
                    let mut raw = vec![0u8; needed];
                    self.runtime.read_bo(bo, 0, &mut raw)?;
                    let unpacked = unpack_tensor_wire_bytes(&raw, dtype, numel)?;
                    hwx_outputs.insert(tid, unpacked);
                }
                receipt.handoff_audit.take().ok_or_else(|| {
                    StencilGateError::Io("AutoRelease receipt missing handoff_audit".to_string())
                })?
            };

            let balanced = audit.sync_brackets_balanced();
            if case.bounds.require_balanced_dma_buf_sync && !balanced {
                failures.push(GateFailureReason::UnbalancedDmaBufSync {
                    starts: audit.dma_buf_sync_starts,
                    ends: audit.dma_buf_sync_ends,
                });
            }

            (
                hwx_outputs,
                receipt.slot,
                receipt.fw_generation,
                receipt.retried_after_reset,
                balanced,
                receipt.memory_snapshot,
            )
        };

        // 5. Verify post-teardown BO hygiene & cumulative runtime memory accounting
        //    (`0 B` AGX VRAM, cumulative runtime peak SRAM `<= 32 MiB` hard ceiling).
        let post_mem = self.runtime.memory_snapshot();
        check_memory_limits_with_cap(
            "pingpong_runtime_exec",
            exec_mem_snapshot.sram_working_set_peak_bytes,
            WEEK4_MAX_SRAM_BYTES,
            exec_mem_snapshot
                .agx_vram_bytes_live
                .max(exec_mem_snapshot.agx_vram_bytes_peak),
            exec_mem_snapshot.gpu_mem_limit_pct(),
            case.bounds.require_zero_agx_vram,
            &mut failures,
        );
        check_memory_limits_with_cap(
            "pingpong_runtime_post",
            post_mem.sram_working_set_peak_bytes,
            WEEK4_MAX_SRAM_BYTES,
            post_mem
                .agx_vram_bytes_live
                .max(post_mem.agx_vram_bytes_peak),
            post_mem.gpu_mem_limit_pct(),
            case.bounds.require_zero_agx_vram,
            &mut failures,
        );
        if case.bounds.require_balanced_dma_buf_sync && post_mem.active_bo_count != 0 {
            failures.push(GateFailureReason::LeakedHostBos {
                live_bos: post_mem.active_bo_count,
                live_bytes: post_mem.ane_bo_bytes_live,
            });
        }

        // 6. Differentially compare every output tensor against FP16 ref, FP32 ref, and f64 oracle.
        let mut output_reports = Vec::with_capacity(case.graph.outputs.len());
        for &out_id in &case.graph.outputs {
            let desc = case.graph.require_tensor(out_id)?;
            let Some(hwx_vals) = hwx_outputs.get(&out_id) else {
                failures.push(GateFailureReason::MissingOutputTensor(out_id));
                continue;
            };
            let fp16_vals = fp16_ref_env
                .get(&out_id)
                .ok_or(IrError::MissingInputData(out_id))?;
            let fp32_vals = fp32_ref_env
                .get(&out_id)
                .ok_or(IrError::MissingInputData(out_id))?;
            let oracle_vals = f64_oracle_env
                .get(&out_id)
                .ok_or(IrError::MissingInputData(out_id))?;

            let (tensor_report, tensor_failures) = check_parity_bounds(
                out_id,
                desc.name.clone(),
                desc.dtype,
                hwx_vals,
                fp16_vals,
                fp32_vals,
                oracle_vals,
                &case.bounds,
            )?;
            output_reports.push(tensor_report);
            failures.extend(tensor_failures);
        }

        let agx_vram = (summary.agx_gpu_vram_bytes as u64)
            .max(schedule.report.agx_gpu_vram_bytes as u64)
            .max(u64::from(decoded.header.agx_gpu_vram_bytes))
            .max(exec_mem_snapshot.agx_vram_bytes_peak)
            .max(post_mem.agx_vram_bytes_peak);
        let gpu_pct = exec_mem_snapshot
            .gpu_mem_limit_pct()
            .max(post_mem.gpu_mem_limit_pct())
            .max(f64::from(schedule.report.gpu_mem_limit_pct));

        let telemetry = CaseExecutionTelemetry {
            opcodes_covered: summary.distinct_opcodes,
            covers_all_five_ops: summary.covers_all_five_stencil_ops,
            peak_sram_bytes: schedule.report.peak_sram_bytes,
            hwx_header_peak_sram_bytes: decoded.header.peak_sram_bytes as usize,
            runtime_peak_sram_bytes: exec_mem_snapshot.sram_working_set_peak_bytes,
            sram_budget_bytes: schedule.config.sram_budget_bytes,
            sram_reuse_ratio: schedule.report.sram_reuse_ratio,
            agx_gpu_vram_bytes: agx_vram,
            gpu_mem_limit_pct: gpu_pct,
            host_bo_total_bytes: schedule.report.host_bo_total_bytes,
            tile_count: schedule.report.tile_count,
            is_tiled: schedule.report.is_tiled,
            td_count: decoded.task_descriptors.len(),
            hwx_bytes: hwx.len(),
            hwx_bit_exact_roundtrip,
            disassembly_lines,
            executed_slot,
            fw_generation,
            retried_after_reset,
            sync_brackets_balanced,
            leaked_bos: post_mem.active_bo_count,
        };

        Ok(CaseGateReport {
            case_name: case.name.clone(),
            passed: failures.is_empty(),
            telemetry,
            outputs: output_reports,
            failures,
        })
    }

    /// Compile `graph` once to HWX and pipeline a batch of distinct inputs across alternating
    /// double-buffered `Slot0` / `Slot1` slots (overlapping submission of frame `i+1` while
    /// frame `i` executes on the E-core worker) with `SoftwareSyncFence` handoffs and full
    /// differential verification on every frame.
    pub fn verify_pingpong_pipelined_batch(
        &self,
        label: &str,
        graph: &H14Graph,
        scheduler_config: &SchedulerConfig,
        emit_config: &EmitConfig,
        input_batches: &[BTreeMap<TensorId, Vec<f32>>],
        bounds: &ParityBounds,
    ) -> Result<Vec<CaseGateReport>, StencilGateError> {
        bounds.validate()?;
        if input_batches.is_empty() {
            return Err(StencilGateError::InvalidConfig(
                "input_batches must contain at least one frame".to_string(),
            ));
        }

        let summary = graph.validate()?;
        let schedule = schedule_graph(graph, scheduler_config)?;
        schedule.verify_invariants()?;
        let hwx = compile_and_emit(graph, &schedule, emit_config)?;
        let decoded = decode_hwx(hwx.as_bytes())?;
        let hwx_bit_exact_roundtrip = encode_decoded_hwx(&decoded)? == hwx.as_bytes();
        let disassembly_lines = disassemble_hwx(hwx.as_bytes())?.lines().count();

        let loaded = LoadedHwxProgram::load(&self.runtime, label, &hwx)?;
        // Allocate two independent double-buffered IO bundles: one for Slot0, one for Slot1.
        let slot_bundles = [
            SubmissionIoBundle::allocate(&self.runtime, graph)?,
            SubmissionIoBundle::allocate(&self.runtime, graph)?,
        ];

        struct InFlightFrame {
            frame_idx: usize,
            slot: SlotId,
            future: RuntimeFuture<LoopbackBackend>,
            done_fence: Arc<SoftwareSyncFence>,
        }

        let mut reports = Vec::with_capacity(input_batches.len());
        let mut inflight: [Option<InFlightFrame>; 2] = [None, None];
        let mut prev_fence: Option<Arc<SoftwareSyncFence>> = None;

        // Helper closure to drain and differentially verify one completed slot frame.
        let drain_slot = |frame: InFlightFrame,
                          bundle: &SubmissionIoBundle<'_>,
                          reports: &mut Vec<CaseGateReport>|
         -> Result<(), StencilGateError> {
            let mut receipt = block_on(frame.future)?;
            frame
                .done_fence
                .wait(Some(Duration::from_secs(5)))
                .map_err(RuntimeError::Handoff)?;

            let mut hwx_outputs: BTreeMap<TensorId, Vec<f32>> = BTreeMap::new();
            let guard = receipt.readback_guard.take().ok_or_else(|| {
                StencilGateError::Io("expected ExplicitReadback guard on pipelined batch".into())
            })?;
            for &(tid, bo, dtype, numel) in &bundle.output_entries {
                let needed = dtype.storage_bytes_for_elems(numel).ok_or_else(|| {
                    StencilGateError::ShapeMismatch("pipelined output byte count overflow".into())
                })?;
                let mut raw = vec![0u8; needed];
                guard.read_bo(bo, 0, &mut raw)?;
                hwx_outputs.insert(tid, unpack_tensor_wire_bytes(&raw, dtype, numel)?);
            }
            let audit = guard.finish()?;

            let inputs = &input_batches[frame.frame_idx];
            let fp32_ref = eval_graph(graph, inputs, EvalPrecision::Fp32Reference)?;
            let fp16_ref = eval_graph(graph, inputs, EvalPrecision::H14Fp16AccumFp32)?;
            let f64_oracle = eval_graph_f64_oracle(graph, inputs)?;

            let mut failures = Vec::new();
            if bounds.require_bit_exact_hwx_roundtrip && !hwx_bit_exact_roundtrip {
                failures.push(GateFailureReason::HwxRoundtripMismatch {
                    expected_len: hwx.len(),
                    actual_len: 0,
                });
            }
            if bounds.require_balanced_dma_buf_sync && !audit.sync_brackets_balanced() {
                failures.push(GateFailureReason::UnbalancedDmaBufSync {
                    starts: audit.dma_buf_sync_starts,
                    ends: audit.dma_buf_sync_ends,
                });
            }
            check_memory_limits(
                "pipelined_schedule",
                schedule.report.peak_sram_bytes,
                schedule.report.agx_gpu_vram_bytes as u64,
                f64::from(schedule.report.gpu_mem_limit_pct),
                bounds,
                &mut failures,
            );
            check_memory_limits_with_cap(
                "pipelined_exec",
                receipt.memory_snapshot.sram_working_set_peak_bytes,
                WEEK4_MAX_SRAM_BYTES,
                receipt.memory_snapshot.agx_vram_bytes_peak,
                receipt.memory_snapshot.gpu_mem_limit_pct(),
                bounds.require_zero_agx_vram,
                &mut failures,
            );

            let mut out_reports = Vec::with_capacity(graph.outputs.len());
            for &out_id in &graph.outputs {
                let desc = graph.require_tensor(out_id)?;
                let hwx_vals = hwx_outputs
                    .get(&out_id)
                    .ok_or(IrError::MissingInputData(out_id))?;
                let (rep, errs) = check_parity_bounds(
                    out_id,
                    desc.name.clone(),
                    desc.dtype,
                    hwx_vals,
                    &fp16_ref[&out_id],
                    &fp32_ref[&out_id],
                    &f64_oracle[&out_id],
                    bounds,
                )?;
                out_reports.push(rep);
                failures.extend(errs);
            }

            reports.push(CaseGateReport {
                case_name: format!("{label}#frame{}", frame.frame_idx),
                passed: failures.is_empty(),
                telemetry: CaseExecutionTelemetry {
                    opcodes_covered: summary.distinct_opcodes.clone(),
                    covers_all_five_ops: summary.covers_all_five_stencil_ops,
                    peak_sram_bytes: schedule.report.peak_sram_bytes,
                    hwx_header_peak_sram_bytes: decoded.header.peak_sram_bytes as usize,
                    runtime_peak_sram_bytes: receipt.memory_snapshot.sram_working_set_peak_bytes,
                    sram_budget_bytes: schedule.config.sram_budget_bytes,
                    sram_reuse_ratio: schedule.report.sram_reuse_ratio,
                    agx_gpu_vram_bytes: receipt.memory_snapshot.agx_vram_bytes_peak,
                    gpu_mem_limit_pct: receipt.memory_snapshot.gpu_mem_limit_pct(),
                    host_bo_total_bytes: schedule.report.host_bo_total_bytes,
                    tile_count: schedule.report.tile_count,
                    is_tiled: schedule.report.is_tiled,
                    td_count: decoded.task_descriptors.len(),
                    hwx_bytes: hwx.len(),
                    hwx_bit_exact_roundtrip,
                    disassembly_lines,
                    executed_slot: receipt.slot,
                    fw_generation: receipt.fw_generation,
                    retried_after_reset: receipt.retried_after_reset,
                    sync_brackets_balanced: audit.sync_brackets_balanced(),
                    leaked_bos: 0,
                },
                outputs: out_reports,
                failures,
            });
            let _ = frame.slot;
            Ok(())
        };

        for (frame_idx, inputs) in input_batches.iter().enumerate() {
            let slot = if frame_idx % 2 == 0 {
                SlotId::Slot0
            } else {
                SlotId::Slot1
            };
            let sidx = slot.index();

            // Drain any previous frame occupying `slot` before reusing its IO BOs.
            if let Some(prev) = inflight[sidx].take() {
                drain_slot(prev, &slot_bundles[sidx], &mut reports)?;
            }

            let bundle = &slot_bundles[sidx];
            let mut lease = self.runtime.try_acquire_slot(slot)?;
            let in_bos = bundle.input_bos();
            lease.begin_cpu_write(&in_bos)?;
            for &(tid, bo, dtype, _) in &bundle.input_entries {
                let vals = inputs.get(&tid).ok_or(IrError::MissingInputData(tid))?;
                let wire = pack_tensor_wire_bytes(vals, dtype);
                lease.write_bo(bo, 0, &wire)?;
            }
            lease.end_cpu_write(&in_bos)?;

            let done_fence = SoftwareSyncFence::new(format!("{label}_f{frame_idx}"));
            let mut sub = RuntimeSubmission::new(loaded.program, bundle.exec_io.clone())
                .with_priority(emit_config.default_priority)
                .with_timeout_ms(emit_config.default_timeout_ms)
                .with_input_bos(in_bos)
                .with_output_bos(bundle.output_bos())
                .with_sram_working_set_bytes(schedule.report.peak_sram_bytes)
                .with_signal_fence(Arc::clone(&done_fence))
                .with_readback_mode(ReadbackMode::ExplicitReadback);

            if let Some(wait_f) = prev_fence.take() {
                sub = sub.with_wait_fence(SyncFence::Software(wait_f));
            }
            prev_fence = Some(Arc::clone(&done_fence));

            let future = lease.submit(sub)?;
            inflight[sidx] = Some(InFlightFrame {
                frame_idx,
                slot,
                future,
                done_fence,
            });
        }

        // Drain any remaining in-flight frames in submission order.
        let mut remaining: Vec<InFlightFrame> = inflight.into_iter().flatten().collect();
        remaining.sort_by_key(|f| f.frame_idx);
        for frame in remaining {
            let sidx = frame.slot.index();
            drain_slot(frame, &slot_bundles[sidx], &mut reports)?;
        }

        drop(slot_bundles);
        drop(loaded);

        let post_mem = self.runtime.memory_snapshot();
        if bounds.require_balanced_dma_buf_sync
            && post_mem.active_bo_count != 0
            && let Some(last) = reports.last_mut()
        {
            last.passed = false;
            last.telemetry.leaked_bos = post_mem.active_bo_count;
            last.failures.push(GateFailureReason::LeakedHostBos {
                live_bos: post_mem.active_bo_count,
                live_bytes: post_mem.ane_bo_bytes_live,
            });
        }

        Ok(reports)
    }
}

fn check_memory_limits(
    stage: &'static str,
    sram_bytes: usize,
    agx_vram_bytes: u64,
    gpu_mem_limit_pct: f64,
    bounds: &ParityBounds,
    failures: &mut Vec<GateFailureReason>,
) {
    check_memory_limits_with_cap(
        stage,
        sram_bytes,
        bounds.max_sram_bytes,
        agx_vram_bytes,
        gpu_mem_limit_pct,
        bounds.require_zero_agx_vram,
        failures,
    );
}

fn check_memory_limits_with_cap(
    stage: &'static str,
    sram_bytes: usize,
    sram_limit_bytes: usize,
    agx_vram_bytes: u64,
    gpu_mem_limit_pct: f64,
    require_zero_agx_vram: bool,
    failures: &mut Vec<GateFailureReason>,
) {
    let effective_limit = sram_limit_bytes.min(WEEK4_MAX_SRAM_BYTES);
    if sram_bytes > effective_limit {
        failures.push(GateFailureReason::SramLimitExceeded {
            stage,
            actual_bytes: sram_bytes,
            limit_bytes: effective_limit,
        });
    }
    if require_zero_agx_vram
        && (agx_vram_bytes != WEEK4_REQUIRED_AGX_VRAM_BYTES || gpu_mem_limit_pct > 0.0)
    {
        failures.push(GateFailureReason::NonZeroAgxVram {
            stage,
            bytes: agx_vram_bytes,
            gpu_mem_limit_pct,
        });
    }
}

/// Aggregated Week-4 5-op StencilANE differential kill-gate report across an entire suite.
#[derive(Debug, Clone, PartialEq)]
pub struct Week4KillGateReport {
    pub cases: Vec<CaseGateReport>,
    pub distinct_opcodes_verified: Vec<OpOpcode>,
    pub all_five_ops_covered: bool,
    pub max_peak_sram_bytes: usize,
    pub max_agx_gpu_vram_bytes: u64,
    pub max_gpu_mem_limit_pct: f64,
    pub worst_f16_ulp_above_floor: u16,
    pub worst_f16_ulp_vs_fp16_ref: u16,
    pub worst_abs_err_vs_fp32: f32,
    pub min_cosine_vs_fp32: f64,
    pub runtime_stats: RuntimeStats,
}

impl Week4KillGateReport {
    /// Returns `true` iff every case passed, all 5 StencilANE ops were verified,
    /// peak SRAM stayed `<= 32 MiB`, and AGX GPU VRAM remained `0 B` (`0.0%`).
    #[must_use]
    pub fn all_passed(&self) -> bool {
        !self.cases.is_empty()
            && self.cases.iter().all(|c| c.passed)
            && self.all_five_ops_covered
            && self.max_peak_sram_bytes <= WEEK4_MAX_SRAM_BYTES
            && self.max_agx_gpu_vram_bytes == WEEK4_REQUIRED_AGX_VRAM_BYTES
            && self.max_gpu_mem_limit_pct == 0.0
            && self.runtime_stats.memory.active_bo_count == 0
    }

    /// Render a deterministic human-readable scoreboard summarizing every kill-gate case.
    #[must_use]
    pub fn format_scoreboard(&self) -> String {
        let mut out = String::new();
        let passed_count = self.cases.iter().filter(|c| c.passed).count();
        let _ = writeln!(
            out,
            "=== Week-4 StencilANE 5-Op Differential Kill-Gate Scoreboard ({passed_count}/{} PASS) ===",
            self.cases.len()
        );
        let _ = writeln!(
            out,
            "5-Op Coverage: {} ({}/5) | Max Peak SRAM: {} B ({:.2} MiB / 32.00 MiB) | AGX VRAM: {} B ({:.1}%)",
            if self.all_five_ops_covered { "COMPLETE" } else { "INCOMPLETE" },
            self.distinct_opcodes_verified.len(),
            self.max_peak_sram_bytes,
            (self.max_peak_sram_bytes as f64) / (1024.0 * 1024.0),
            self.max_agx_gpu_vram_bytes,
            self.max_gpu_mem_limit_pct,
        );
        let _ = writeln!(
            out,
            "Worst Parity: HWX-vs-FP16-Ref={} ULP | HWX-vs-FP32-Ref={} ULP (|ref|>=floor) | max_abs={:.3e} | min_cos={:.6}",
            self.worst_f16_ulp_vs_fp16_ref,
            self.worst_f16_ulp_above_floor,
            self.worst_abs_err_vs_fp32,
            self.min_cosine_vs_fp32,
        );
        let _ = writeln!(
            out,
            "PingPong Runtime: jobs={} (slot0={}, slot1={}) | hung_resets={} | live_bos={} | ecore_cpus={:?}",
            self.runtime_stats.completed_jobs,
            self.runtime_stats.slot0_executions,
            self.runtime_stats.slot1_executions,
            self.runtime_stats.hung_resets,
            self.runtime_stats.memory.active_bo_count,
            self.runtime_stats.pinned_cpus,
        );
        let _ = writeln!(
            out,
            "{:<34} {:<6} {:>4} {:>8} {:>9} {:>9} {:>10} {:>6} {:>7}",
            "CASE", "STATUS", "ULP", "MAX_ABS", "COSINE", "SRAM_KB", "HWX_B", "TILES", "VRAM_B"
        );
        for c in &self.cases {
            let status = if c.passed { "PASS" } else { "FAIL" };
            let _ = writeln!(
                out,
                "{:<34} {:<6} {:>4} {:>8.2e} {:>9.6} {:>9.1} {:>10} {:>6} {:>7}",
                c.case_name,
                status,
                c.worst_f16_ulp_above_floor(),
                c.worst_abs_err(),
                c.min_cosine_similarity(),
                (c.telemetry.peak_sram_bytes as f64) / 1024.0,
                c.telemetry.hwx_bytes,
                c.telemetry.tile_count,
                c.telemetry.agx_gpu_vram_bytes,
            );
            for err in &c.failures {
                let _ = writeln!(out, "    FAIL: {err}");
            }
        }
        out
    }
}

/// Inspect a [`MemorySnapshot`] directly for strict Week-4 memory invariants.
pub fn assert_memory_snapshot_invariants(
    snapshot: &MemorySnapshot,
    max_sram_bytes: usize,
) -> Result<(), GateFailureReason> {
    if snapshot.sram_working_set_peak_bytes > max_sram_bytes
        || snapshot.sram_working_set_peak_bytes > WEEK4_MAX_SRAM_BYTES
    {
        return Err(GateFailureReason::SramLimitExceeded {
            stage: "memory_snapshot",
            actual_bytes: snapshot.sram_working_set_peak_bytes,
            limit_bytes: max_sram_bytes.min(WEEK4_MAX_SRAM_BYTES),
        });
    }
    if snapshot.agx_vram_bytes_live != 0
        || snapshot.agx_vram_bytes_peak != 0
        || snapshot.gpu_mem_limit_pct() > 0.0
    {
        return Err(GateFailureReason::NonZeroAgxVram {
            stage: "memory_snapshot",
            bytes: snapshot.agx_vram_bytes_live.max(snapshot.agx_vram_bytes_peak),
            gpu_mem_limit_pct: snapshot.gpu_mem_limit_pct(),
        });
    }
    Ok(())
}

// ============================================================================
// Canonical Week-4 5-Op StencilANE Differential Test Case Builders
// ============================================================================

/// Case 1a: Isolated native ANE `Conv1x1` (`[1, 64, 1, 17] -> [1, 128, 1, 17]`, non-64B spatial width).
pub fn build_conv1x1_gate_case() -> Result<StencilGateCase, StencilGateError> {
    let (c_in, c_out, seq) = (64usize, 128usize, 17usize);
    let mut b = H14GraphBuilder::new("op1_conv1x1_fp16_s17");
    let x = b.input("x", TensorShape::seq_channels(1, c_in, seq), DType::Fp16)?;
    let w = b.weight(
        "w_conv1x1",
        TensorShape::conv1x1_weight(c_out, c_in),
        DType::Fp16,
        Some(deterministic_weights_f32(
            0x4101,
            c_out * c_in,
            1.0 / (c_in as f32).sqrt(),
        )),
    )?;
    let bias = b.weight(
        "b_conv1x1",
        TensorShape::channel_vec(c_out),
        DType::Fp16,
        Some(deterministic_weights_f32(0x4102, c_out, 0.1)),
    )?;
    let y = b.conv1x1("conv1x1", x, w, Some(bias), DType::Fp16)?;
    b.mark_output(y)?;
    let graph = b.build()?;

    let mut inputs = BTreeMap::new();
    inputs.insert(x, deterministic_weights_f32(0x4103, c_in * seq, 0.8));
    Ok(StencilGateCase::new(
        "op1a_conv1x1_s17_fp16",
        graph,
        inputs,
        ParityBounds::strict_single_op(),
    ))
}

/// Case 1b: Isolated batched multi-head `MatMul` (`[2, 4, 16, 32] x [2, 4, 24, 32]^T`, scaled + bias).
pub fn build_matmul_gate_case() -> Result<StencilGateCase, StencilGateError> {
    let (batch, heads, m, k, n) = (2usize, 4usize, 16usize, 32usize, 24usize);
    let mut b = H14GraphBuilder::new("op1_matmul_batched_tr_rhs");
    let a = b.input("a", TensorShape::batched_matrix(batch, heads, m, k), DType::Fp16)?;
    let w = b.weight(
        "w_rhs_t",
        TensorShape::batched_matrix(batch, heads, n, k),
        DType::Fp16,
        Some(deterministic_weights_f32(0x4111, batch * heads * n * k, 0.5)),
    )?;
    let bias = b.weight(
        "b_matmul",
        TensorShape::nchw(1, 1, 1, n),
        DType::Fp16,
        Some(deterministic_weights_f32(0x4112, n, 0.05)),
    )?;
    let scale = 1.0 / (k as f32).sqrt();
    let y = b.matmul("qkt_matmul", a, w, Some(bias), true, scale, DType::Fp16)?;
    b.mark_output(y)?;
    let graph = b.build()?;

    let mut inputs = BTreeMap::new();
    inputs.insert(a, deterministic_weights_f32(0x4113, batch * heads * m * k, 0.9));
    Ok(StencilGateCase::new(
        "op1b_matmul_batched_tr_fp16",
        graph,
        inputs,
        ParityBounds::strict_single_op(),
    ))
}

/// Case 2a: Isolated `LayerNorm` along `TensorAxis::C` with learned affine `gamma` / `beta`.
pub fn build_layernorm_gate_case() -> Result<StencilGateCase, StencilGateError> {
    let (channels, seq) = (64usize, 32usize);
    let mut b = H14GraphBuilder::new("op2_layernorm_c_affine");
    let x = b.input("x", TensorShape::seq_channels(1, channels, seq), DType::Fp16)?;
    let gamma = b.weight(
        "gamma",
        TensorShape::channel_vec(channels),
        DType::Fp16,
        Some(
            deterministic_weights_f32(0x4201, channels, 0.25)
                .into_iter()
                .map(|d| 1.0 + d)
                .collect(),
        ),
    )?;
    let beta = b.weight(
        "beta",
        TensorShape::channel_vec(channels),
        DType::Fp16,
        Some(deterministic_weights_f32(0x4202, channels, 0.15)),
    )?;
    let y = b.layer_norm(
        "ln_c",
        x,
        Some(gamma),
        Some(beta),
        TensorAxis::C,
        1e-5,
        false,
        DType::Fp16,
    )?;
    b.mark_output(y)?;
    let graph = b.build()?;

    let mut inputs = BTreeMap::new();
    inputs.insert(x, deterministic_weights_f32(0x4203, channels * seq, 2.0));
    Ok(StencilGateCase::new(
        "op2a_layernorm_c_fp16",
        graph,
        inputs,
        ParityBounds::strict_single_op(),
    ))
}

/// Case 2b: Isolated `RMSNorm` along `TensorAxis::W` (`[1, 4, 16, 64]`).
pub fn build_rmsnorm_gate_case() -> Result<StencilGateCase, StencilGateError> {
    let mut b = H14GraphBuilder::new("op2_rmsnorm_w");
    let x = b.input("x", TensorShape::nchw(1, 4, 16, 64), DType::Fp16)?;
    let gamma = b.weight(
        "rms_gamma",
        TensorShape::nchw(1, 1, 1, 64),
        DType::Fp16,
        Some(
            deterministic_weights_f32(0x4211, 64, 0.2)
                .into_iter()
                .map(|d| 1.0 + d)
                .collect(),
        ),
    )?;
    let y = b.layer_norm(
        "rms_w",
        x,
        Some(gamma),
        None,
        TensorAxis::W,
        1e-5,
        true,
        DType::Fp16,
    )?;
    b.mark_output(y)?;
    let graph = b.build()?;

    let mut inputs = BTreeMap::new();
    inputs.insert(x, deterministic_weights_f32(0x4212, 4 * 16 * 64, 1.5));
    Ok(StencilGateCase::new(
        "op2b_rmsnorm_w_fp16",
        graph,
        inputs,
        ParityBounds::strict_single_op(),
    ))
}

/// Case 3: Isolated `GELU` (`Exact` / `Tanh`) or `SiLU` activation across wide dynamic range.
pub fn build_activation_gate_case(
    name: &str,
    kind: ActivationKind,
    approx: ActivationApprox,
) -> Result<StencilGateCase, StencilGateError> {
    let mut b = H14GraphBuilder::new(name);
    let x = b.input("x", TensorShape::seq_channels(1, 32, 64), DType::Fp16)?;
    let y = b.activation("act", x, kind, approx, DType::Fp16)?;
    b.mark_output(y)?;
    let graph = b.build()?;

    // Sweep densely across [-8.0, +8.0] (inflection region, negative tail, linear positive tail).
    let count = 32 * 64;
    let sweep: Vec<f32> = (0..count)
        .map(|i| -8.0 + 16.0 * (i as f32) / ((count - 1) as f32))
        .collect();
    let mut inputs = BTreeMap::new();
    inputs.insert(x, sweep);

    let bounds = match approx {
        ActivationApprox::AneLut256 => ParityBounds::single_op_lut256(),
        ActivationApprox::ExactFp32 | ActivationApprox::PolyTanh => {
            ParityBounds::strict_single_op()
        }
    };
    Ok(StencilGateCase::new(name, graph, inputs, bounds))
}

/// Case 4a: Isolated numerically-stabilized `Softmax` along `TensorAxis::C` with wide logits `[-12, 12]`.
pub fn build_softmax_gate_case() -> Result<StencilGateCase, StencilGateError> {
    let (channels, seq) = (64usize, 32usize);
    let mut b = H14GraphBuilder::new("op4_softmax_c_wide_logits");
    let x = b.input("logits", TensorShape::seq_channels(1, channels, seq), DType::Fp16)?;
    let y = b.softmax("softmax_c", x, TensorAxis::C, 0.5, false, DType::Fp16)?;
    b.mark_output(y)?;
    let graph = b.build()?;

    let mut inputs = BTreeMap::new();
    inputs.insert(x, deterministic_weights_f32(0x4401, channels * seq, 6.0));
    Ok(StencilGateCase::new(
        "op4a_softmax_c_fp16",
        graph,
        inputs,
        ParityBounds::strict_single_op(),
    ))
}

/// Case 4b: Isolated causal attention `Softmax` (`[1, 4, 16, 16]`, `causal_mask = true`).
pub fn build_causal_softmax_gate_case() -> Result<StencilGateCase, StencilGateError> {
    let mut b = H14GraphBuilder::new("op4_softmax_causal_attn");
    let x = b.input("scores", TensorShape::nchw(1, 4, 16, 16), DType::Fp16)?;
    let y = b.softmax(
        "causal_softmax",
        x,
        TensorAxis::W,
        1.0 / 8.0,
        true,
        DType::Fp16,
    )?;
    b.mark_output(y)?;
    let graph = b.build()?;

    let mut inputs = BTreeMap::new();
    inputs.insert(x, deterministic_weights_f32(0x4411, 4 * 16 * 16, 4.0));
    Ok(StencilGateCase::new(
        "op4b_softmax_causal_fp16",
        graph,
        inputs,
        ParityBounds::strict_single_op(),
    ))
}

/// Case 5: Isolated `ResidualAdd` exercising both scaled skip (`alpha=0.75, beta=0.25`) and 4D broadcast.
pub fn build_residual_add_gate_case() -> Result<StencilGateCase, StencilGateError> {
    let (channels, seq) = (64usize, 32usize);
    let mut b = H14GraphBuilder::new("op5_residual_add_scaled_bcast");
    let lhs = b.input("lhs", TensorShape::seq_channels(1, channels, seq), DType::Fp16)?;
    let rhs = b.input("rhs", TensorShape::seq_channels(1, channels, seq), DType::Fp16)?;
    let chan_bias = b.weight(
        "chan_bias",
        TensorShape::channel_vec(channels),
        DType::Fp16,
        Some(deterministic_weights_f32(0x4501, channels, 0.2)),
    )?;
    let skip = b.residual_add("res_skip", lhs, rhs, 0.75, 0.25, true, DType::Fp16)?;
    let out = b.residual_add("res_bcast", skip, chan_bias, 1.0, 1.0, true, DType::Fp16)?;
    b.mark_output(out)?;
    let graph = b.build()?;

    let mut inputs = BTreeMap::new();
    inputs.insert(lhs, deterministic_weights_f32(0x4502, channels * seq, 1.5));
    inputs.insert(rhs, deterministic_weights_f32(0x4503, channels * seq, 1.5));
    Ok(StencilGateCase::new(
        "op5_residual_add_fp16",
        graph,
        inputs,
        ParityBounds::strict_single_op(),
    ))
}

/// Case 6: Full canonical Week-4 fused 5-op StencilANE micro-transformer block.
pub fn build_fused_five_op_gate_case(
    name: &str,
    seq_len: usize,
    hidden_dim: usize,
    ffn_dim: usize,
    activation: ActivationKind,
    approx: ActivationApprox,
) -> Result<StencilGateCase, StencilGateError> {
    let graph =
        build_stencil_ane_five_op_block(seq_len, hidden_dim, ffn_dim, activation, approx)?;
    let x_id = graph.inputs[0];
    let mut inputs = BTreeMap::new();
    inputs.insert(
        x_id,
        deterministic_weights_f32(0x55AA_1400 ^ (seq_len as u64), hidden_dim * seq_len, 0.85),
    );
    let bounds = match approx {
        ActivationApprox::AneLut256 => ParityBounds::fused_five_op_lut256(),
        ActivationApprox::ExactFp32 | ActivationApprox::PolyTanh => {
            ParityBounds::fused_five_op_block()
        }
    };
    Ok(StencilGateCase::new(name, graph, inputs, bounds))
}

/// Case 7: Full Transformer Attention + FFN composite exercising all 5 StencilANE ops
/// (`LayerNorm -> MatMul Q*K^T -> Causal Softmax -> MatMul P*V -> ResidualAdd -> SiLU LUT256`).
pub fn build_transformer_attn_ffn_gate_case() -> Result<StencilGateCase, StencilGateError> {
    let (heads, seq, d_head) = (2usize, 16usize, 32usize);
    let mut b = H14GraphBuilder::new("stencil_5op_attn_ffn_composite");

    let x = b.input("x", TensorShape::batched_matrix(1, heads, seq, d_head), DType::Fp16)?;
    let ln_gamma = b.weight(
        "ln_gamma",
        TensorShape::nchw(1, 1, 1, d_head),
        DType::Fp16,
        Some(vec![1.0f32; d_head]),
    )?;
    let w_k = b.weight(
        "w_k",
        TensorShape::batched_matrix(1, heads, seq, d_head),
        DType::Fp16,
        Some(deterministic_weights_f32(0x6101, heads * seq * d_head, 0.35)),
    )?;
    let w_v = b.weight(
        "w_v",
        TensorShape::batched_matrix(1, heads, seq, d_head),
        DType::Fp16,
        Some(deterministic_weights_f32(0x6102, heads * seq * d_head, 0.35)),
    )?;
    let w_o = b.weight(
        "w_o",
        TensorShape::batched_matrix(1, heads, d_head, d_head),
        DType::Fp16,
        Some(deterministic_weights_f32(
            0x6103,
            heads * d_head * d_head,
            1.0 / (d_head as f32).sqrt(),
        )),
    )?;

    let h_ln = b.layer_norm(
        "pre_ln",
        x,
        Some(ln_gamma),
        None,
        TensorAxis::W,
        1e-5,
        true,
        DType::Fp16,
    )?;
    let scores = b.matmul(
        "qk_scores",
        h_ln,
        w_k,
        None,
        true,
        1.0 / (d_head as f32).sqrt(),
        DType::Fp16,
    )?;
    let probs = b.softmax("causal_attn", scores, TensorAxis::W, 1.0, true, DType::Fp16)?;
    let ctx = b.matmul("pv_ctx", probs, w_v, None, false, 1.0, DType::Fp16)?;
    let proj = b.matmul("out_proj", ctx, w_o, None, false, 1.0, DType::Fp16)?;
    let gated = b.silu("silu_gate", proj, ActivationApprox::AneLut256, DType::Fp16)?;
    let out = b.residual_add("attn_res", x, gated, 1.0, 1.0, true, DType::Fp16)?;
    b.mark_output(out)?;
    let graph = b.build()?;

    let mut inputs = BTreeMap::new();
    inputs.insert(
        x,
        deterministic_weights_f32(0x6104, heads * seq * d_head, 0.75),
    );
    Ok(StencilGateCase::new(
        "fused_attn_causal_silu_5op",
        graph,
        inputs,
        ParityBounds::fused_five_op_lut256(),
    ))
}

/// Case 8: Strategy 1 fused spatial tiling with dual-bank PingPong SRAM (`<= budget / 2` per tile).
pub fn build_tiled_spatial_pingpong_gate_case() -> Result<StencilGateCase, StencilGateError> {
    let mut case = build_fused_five_op_gate_case(
        "tiled_s1_spatial_pingpong_5op",
        64,
        32,
        64,
        ActivationKind::GeluTanh,
        ActivationApprox::PolyTanh,
    )?;
    let mut cfg = SchedulerConfig::with_sram_budget(64 * 1024);
    cfg.double_buffer_pingpong = true;
    case.scheduler_config = cfg;
    case.bounds = case.bounds.with_max_sram_bytes(64 * 1024);
    Ok(case)
}

/// Case 9: Strategy 2 3D `(M, N, K)` tiled Conv1x1 under tight SRAM budget forcing multi-tile HWX.
pub fn build_tiled_mnk_gate_case() -> Result<StencilGateCase, StencilGateError> {
    let (c_in, c_out, seq) = (64usize, 128usize, 32usize);
    let mut b = H14GraphBuilder::new("tiled_s2_mnk_conv1x1");
    let x = b.input("x", TensorShape::seq_channels(1, c_in, seq), DType::Fp16)?;
    let w = b.weight(
        "w",
        TensorShape::conv1x1_weight(c_out, c_in),
        DType::Fp16,
        Some(deterministic_weights_f32(
            0x7201,
            c_out * c_in,
            1.0 / (c_in as f32).sqrt(),
        )),
    )?;
    let y = b.conv1x1("conv_mnk", x, w, None, DType::Fp16)?;
    b.mark_output(y)?;
    let graph = b.build()?;

    let mut inputs = BTreeMap::new();
    inputs.insert(x, deterministic_weights_f32(0x7202, c_in * seq, 0.8));

    // Weight alone is 16 KiB + activations 12 KiB = 28 KiB -> 16 KiB budget forces Strategy 2 3D MNK tiling!
    let cfg = SchedulerConfig::with_sram_budget(16 * 1024);
    Ok(
        StencilGateCase::new(
            "tiled_s2_mnk_conv1x1_16kib",
            graph,
            inputs,
            ParityBounds::strict_single_op().with_max_sram_bytes(16 * 1024),
        )
        .with_scheduler_config(cfg),
    )
}

/// Build the complete canonical Week-4 StencilANE 5-op differential kill-gate suite (14 cases).
pub fn default_week4_stencil_cases() -> Result<Vec<StencilGateCase>, StencilGateError> {
    Ok(vec![
        build_conv1x1_gate_case()?,
        build_matmul_gate_case()?,
        build_layernorm_gate_case()?,
        build_rmsnorm_gate_case()?,
        build_activation_gate_case(
            "op3a_gelu_exact_fp16",
            ActivationKind::GeluExact,
            ActivationApprox::ExactFp32,
        )?,
        build_activation_gate_case(
            "op3b_gelu_tanh_lut256_fp16",
            ActivationKind::GeluTanh,
            ActivationApprox::AneLut256,
        )?,
        build_activation_gate_case(
            "op3c_silu_lut256_fp16",
            ActivationKind::Silu,
            ActivationApprox::AneLut256,
        )?,
        build_softmax_gate_case()?,
        build_causal_softmax_gate_case()?,
        build_residual_add_gate_case()?,
        build_fused_five_op_gate_case(
            "fused_5op_gelu_exact_fp16",
            32,
            64,
            128,
            ActivationKind::GeluExact,
            ActivationApprox::ExactFp32,
        )?,
        build_fused_five_op_gate_case(
            "fused_5op_silu_lut256_fp16",
            32,
            64,
            128,
            ActivationKind::Silu,
            ActivationApprox::AneLut256,
        )?,
        build_transformer_attn_ffn_gate_case()?,
        build_tiled_spatial_pingpong_gate_case()?,
        build_tiled_mnk_gate_case()?,
    ])
}

/// Execute the full automated Week-4 5-op StencilANE differential kill-gate suite.
pub fn run_week4_stencil_kill_gate() -> Result<Week4KillGateReport, StencilGateError> {
    let cases = default_week4_stencil_cases()?;
    run_week4_stencil_kill_gate_with_cases(&cases)
}

/// Execute a custom slice of [`StencilGateCase`]s and aggregate a [`Week4KillGateReport`].
pub fn run_week4_stencil_kill_gate_with_cases(
    cases: &[StencilGateCase],
) -> Result<Week4KillGateReport, StencilGateError> {
    let runner = StencilGateRunner::new()?;
    let mut results = Vec::with_capacity(cases.len());
    let mut opcode_seen = [false; 5];
    let mut max_peak_sram_bytes = 0usize;
    let mut max_agx_gpu_vram_bytes = 0u64;
    let mut max_gpu_mem_limit_pct = 0.0f64;
    let mut worst_f16_ulp_above_floor = 0u16;
    let mut worst_f16_ulp_vs_fp16_ref = 0u16;
    let mut worst_abs_err_vs_fp32 = 0.0f32;
    let mut min_cosine_vs_fp32 = 1.0f64;

    for case in cases {
        let rep = runner.verify_case(case)?;
        for &op in &rep.telemetry.opcodes_covered {
            if let Some(pos) = WEEK4_REQUIRED_OPCODES.iter().position(|&req| req == op) {
                opcode_seen[pos] = true;
            }
        }
        max_peak_sram_bytes = max_peak_sram_bytes
            .max(rep.telemetry.peak_sram_bytes)
            .max(rep.telemetry.hwx_header_peak_sram_bytes)
            .max(rep.telemetry.runtime_peak_sram_bytes);
        max_agx_gpu_vram_bytes = max_agx_gpu_vram_bytes.max(rep.telemetry.agx_gpu_vram_bytes);
        max_gpu_mem_limit_pct = max_gpu_mem_limit_pct.max(rep.telemetry.gpu_mem_limit_pct);
        worst_f16_ulp_above_floor =
            worst_f16_ulp_above_floor.max(rep.worst_f16_ulp_above_floor());
        worst_f16_ulp_vs_fp16_ref =
            worst_f16_ulp_vs_fp16_ref.max(rep.worst_f16_ulp_vs_fp16_ref());
        worst_abs_err_vs_fp32 = worst_abs_err_vs_fp32.max(rep.worst_abs_err());
        let cos = rep.min_cosine_similarity();
        if cos < min_cosine_vs_fp32 {
            min_cosine_vs_fp32 = cos;
        }
        results.push(rep);
    }

    let distinct_opcodes_verified: Vec<OpOpcode> = WEEK4_REQUIRED_OPCODES
        .into_iter()
        .enumerate()
        .filter_map(|(i, op)| opcode_seen[i].then_some(op))
        .collect();
    let all_five_ops_covered = distinct_opcodes_verified.len() == WEEK4_REQUIRED_OPCODES.len();
    let runtime_stats = runner.stats();

    Ok(Week4KillGateReport {
        cases: results,
        distinct_opcodes_verified,
        all_five_ops_covered,
        max_peak_sram_bytes,
        max_agx_gpu_vram_bytes,
        max_gpu_mem_limit_pct,
        worst_f16_ulp_above_floor,
        worst_f16_ulp_vs_fp16_ref,
        worst_abs_err_vs_fp32,
        min_cosine_vs_fp32,
        runtime_stats,
    })
}

/// Structural verification helper for full M2-scale (`> 32 MiB` raw weights) tiled HWX graphs
/// that validates IR, `<= 32 MiB` 3D MNK tiling, `0 B` AGX VRAM, HWX bit-exact round-trip,
/// and `ane_t6021` ABI V2 UAPI request plans without allocating dense multi-gigabyte CPU buffers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LargeScaleTilingGateSummary {
    pub graph_name: String,
    pub peak_sram_bytes: usize,
    pub tile_count: usize,
    pub td_count: usize,
    pub hwx_bytes: usize,
    pub agx_gpu_vram_bytes: u64,
    pub bit_exact_roundtrip: bool,
    pub uapi_plan_valid: bool,
    pub covers_all_five_ops: bool,
}

/// Compile and verify an M2-scale (`> 32 MiB` raw weight footprint) graph stays strictly
/// `<= 32 MiB` SRAM with `0 B` AGX GPU VRAM across scheduler, HWX emission, and UAPI plans.
pub fn verify_large_scale_32mib_tiling_gate(
    graph: &H14Graph,
    scheduler_config: &SchedulerConfig,
    emit_config: &EmitConfig,
) -> Result<LargeScaleTilingGateSummary, StencilGateError> {
    let summary = graph.validate()?;
    if summary.agx_gpu_vram_bytes != 0 {
        return Err(StencilGateError::InvalidConfig(format!(
            "graph reported non-zero AGX VRAM: {} B",
            summary.agx_gpu_vram_bytes
        )));
    }
    let schedule = schedule_graph(graph, scheduler_config)?;
    schedule.verify_invariants()?;
    if !schedule.fits_within_32mib_zero_vram() {
        return Err(StencilGateError::Schedule(
            ScheduleError::SramBudgetExceeded {
                required_bytes: schedule.report.peak_sram_bytes,
                budget_bytes: scheduler_config.sram_budget_bytes,
                hard_limit_bytes: WEEK4_MAX_SRAM_BYTES,
            },
        ));
    }

    let hwx = compile_and_emit(graph, &schedule, emit_config)?;
    let decoded = decode_hwx(hwx.as_bytes())?;
    let bit_exact_roundtrip = encode_decoded_hwx(&decoded)? == hwx.as_bytes();
    let uapi_plan_valid = hwx.uapi_plan().validate().is_ok()
        && hwx.uapi_plan().build_bo_init_request().is_ok()
        && hwx.uapi_plan().build_prog_load_ioctl().is_ok()
        && hwx.uapi_plan().build_exec_ioctl(1, 1).is_ok();

    if !decoded.fits_within_32mib_zero_vram() {
        return Err(StencilGateError::Hwx(HwxError::SramLimitExceeded {
            required_bytes: u64::from(decoded.header.peak_sram_bytes),
            limit_bytes: WEEK4_MAX_SRAM_BYTES as u64,
        }));
    }

    Ok(LargeScaleTilingGateSummary {
        graph_name: graph.name.clone(),
        peak_sram_bytes: schedule.report.peak_sram_bytes,
        tile_count: schedule.report.tile_count,
        td_count: decoded.task_descriptors.len(),
        hwx_bytes: hwx.len(),
        agx_gpu_vram_bytes: u64::from(decoded.header.agx_gpu_vram_bytes),
        bit_exact_roundtrip,
        uapi_plan_valid,
        covers_all_five_ops: summary.covers_all_five_stencil_ops,
    })
}

/// Ensure the `HwxSectionKind::Operation` TD stream is present in an emitted binary.
#[must_use]
pub fn hwx_contains_all_required_sections(hwx: &HwxBinary) -> bool {
    [
        HwxSectionKind::Generic,
        HwxSectionKind::Operation,
        HwxSectionKind::Procedure,
        HwxSectionKind::TextProperties,
        HwxSectionKind::IoBinds,
        HwxSectionKind::SramPlan,
    ]
    .into_iter()
    .all(|k| hwx.section_bytes(k).is_some())
}

// ============================================================================
// Unit Tests (100% offline/loopback; `ane_t6021` strictly untouched)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::h14_ir::{MemorySpace, erf_f64};
    use crate::pingpong_runtime::{ENODEV, FaultStep, MemoryPolicyError};

    #[test]
    fn independent_f64_erf_oracle_matches_high_precision_reference_and_h14_ir() {
        let exact_table = [
            (0.0, 0.0),
            (0.25, 0.276_326_390_168_236_9),
            (0.5, 0.520_499_877_813_046_5),
            (1.0, 0.842_700_792_949_714_9),
            (1.5, 0.966_105_146_475_310_8),
            (2.0, 0.995_322_265_018_952_7),
            (2.5, 0.999_593_047_982_555),
            (3.0, 0.999_977_909_503_001_4),
            (4.0, 0.999_999_984_582_742_1),
            (-2.75, -0.999_899_378_077_880_4),
        ];
        for (x, expected) in exact_table {
            let oracle = erf_f64_oracle(x);
            assert!(
                (oracle - expected).abs() < 1e-12,
                "erf_f64_oracle({x})={oracle} vs {expected}"
            );
            let ir_val = erf_f64(x);
            assert!(
                (oracle - ir_val).abs() < 2e-7,
                "h14_ir::erf_f64({x}) drifted from oracle: {ir_val} vs {oracle}"
            );
        }
    }

    #[test]
    fn week4_full_five_op_differential_kill_gate_suite_passes() {
        let report = run_week4_stencil_kill_gate().expect("run Week-4 kill-gate suite");
        let scoreboard = report.format_scoreboard();
        assert!(
            report.all_passed(),
            "Week-4 StencilANE kill-gate FAILED:\n{scoreboard}"
        );
        assert!(report.all_five_ops_covered);
        assert_eq!(report.distinct_opcodes_verified.len(), 5);
        assert!(report.max_peak_sram_bytes <= WEEK4_MAX_SRAM_BYTES);
        assert_eq!(report.max_agx_gpu_vram_bytes, 0);
        assert_eq!(report.max_gpu_mem_limit_pct, 0.0);
        assert_eq!(report.worst_f16_ulp_vs_fp16_ref, 0);
        assert!(report.min_cosine_vs_fp32 >= 0.9995);
        assert_eq!(report.runtime_stats.memory.active_bo_count, 0);
        assert!(report.runtime_stats.slot0_executions > 0);
        assert!(report.runtime_stats.slot1_executions > 0);
        assert!(scoreboard.contains("5-Op Coverage: COMPLETE (5/5)"));
        assert!(scoreboard.contains("AGX VRAM: 0 B (0.0%)"));

        // Confirm both tiling strategies actually produced multi-tile schedules.
        let s1 = report
            .cases
            .iter()
            .find(|c| c.case_name == "tiled_s1_spatial_pingpong_5op")
            .expect("Strategy 1 case present");
        assert!(s1.telemetry.is_tiled && s1.telemetry.tile_count >= 2);
        assert!(s1.telemetry.peak_sram_bytes <= 64 * 1024);

        let s2 = report
            .cases
            .iter()
            .find(|c| c.case_name == "tiled_s2_mnk_conv1x1_16kib")
            .expect("Strategy 2 case present");
        assert!(s2.telemetry.is_tiled && s2.telemetry.tile_count >= 2);
        assert!(s2.telemetry.peak_sram_bytes <= 16 * 1024);
    }

    #[test]
    fn double_buffered_pingpong_pipelined_batch_preserves_bit_exact_fp16_parity() {
        let runner = StencilGateRunner::new().expect("spawn runner");
        let graph = build_stencil_ane_five_op_block(
            16,
            32,
            64,
            ActivationKind::GeluTanh,
            ActivationApprox::PolyTanh,
        )
        .expect("build 5-op block");
        let x_id = graph.inputs[0];

        let batches: Vec<BTreeMap<TensorId, Vec<f32>>> = (0..12u64)
            .map(|seed| {
                let mut m = BTreeMap::new();
                m.insert(x_id, deterministic_weights_f32(0x9000 + seed, 32 * 16, 0.9));
                m
            })
            .collect();

        let reports = runner
            .verify_pingpong_pipelined_batch(
                "pingpong_5op_stream",
                &graph,
                &SchedulerConfig::m2_h14_safe(),
                &EmitConfig::m2_h14_default(),
                &batches,
                &ParityBounds::fused_five_op_block(),
            )
            .expect("pipelined batch");

        assert_eq!(reports.len(), 12);
        let mut saw_slot0 = false;
        let mut saw_slot1 = false;
        for rep in &reports {
            assert!(
                rep.passed,
                "frame {} failed: {:?}",
                rep.case_name, rep.failures
            );
            assert_eq!(rep.worst_f16_ulp_vs_fp16_ref(), 0);
            assert_eq!(rep.telemetry.agx_gpu_vram_bytes, 0);
            assert!(rep.telemetry.peak_sram_bytes <= WEEK4_MAX_SRAM_BYTES);
            assert!(rep.telemetry.sync_brackets_balanced);
            match rep.telemetry.executed_slot {
                SlotId::Slot0 => saw_slot0 = true,
                SlotId::Slot1 => saw_slot1 = true,
            }
        }
        assert!(saw_slot0 && saw_slot1, "both PingPong slots must execute");
        let stats = runner.stats();
        assert_eq!(stats.completed_jobs, 12);
        assert_eq!(stats.memory.active_bo_count, 0);
        assert_eq!(stats.memory.gpu_mem_limit_pct(), 0.0);
    }

    #[test]
    fn hung_stop_reset_recovery_during_hwx_execution_preserves_numerical_parity() {
        let runner = StencilGateRunner::new().expect("spawn runner");
        runner
            .runtime()
            .backend()
            .enqueue_exec_faults([FaultStep::ExecErrno(ENODEV), FaultStep::Pass]);

        let case = build_fused_five_op_gate_case(
            "hung_stop_recovery_5op",
            16,
            32,
            64,
            ActivationKind::Silu,
            ActivationApprox::AneLut256,
        )
        .expect("build case");

        let report = runner.verify_case(&case).expect("verify after ENODEV reload");
        assert!(report.passed, "failures: {:?}", report.failures);
        assert!(report.telemetry.retried_after_reset);
        assert_eq!(report.telemetry.fw_generation, 2);
        assert_eq!(report.worst_f16_ulp_vs_fp16_ref(), 0);
        assert_eq!(report.telemetry.agx_gpu_vram_bytes, 0);
        assert_eq!(runner.stats().hung_resets, 1);
        assert_eq!(runner.stats().memory.active_bo_count, 0);
    }

    #[test]
    fn kill_gate_rejects_numerical_drift_nan_tampered_hwx_agx_vram_and_sram_overflow() {
        // 1. Numerical drift + NaN kill checks via `check_parity_bounds`.
        let reference = vec![1.0f32, -0.5, 0.25, 2.0, -1.25, 0.75];
        let mut drifted = reference.clone();
        drifted[3] += 0.15;
        let (_, failures) = check_parity_bounds(
            TensorId(0),
            "drifted",
            DType::Fp16,
            &drifted,
            &reference,
            &reference,
            &reference,
            &ParityBounds::strict_single_op(),
        )
        .expect("check bounds");
        assert!(
            failures
                .iter()
                .any(|f| matches!(f, GateFailureReason::MaxAbsErrExceeded { .. })),
            "expected MaxAbsErrExceeded, got {failures:?}"
        );
        assert!(
            failures
                .iter()
                .any(|f| matches!(f, GateFailureReason::HwxVsFp16RefDrift { .. })),
            "expected HwxVsFp16RefDrift, got {failures:?}"
        );

        let mut with_nan = reference.clone();
        with_nan[1] = f32::NAN;
        let (_, nan_failures) = check_parity_bounds(
            TensorId(1),
            "nan_out",
            DType::Fp16,
            &with_nan,
            &reference,
            &reference,
            &reference,
            &ParityBounds::strict_single_op(),
        )
        .expect("check nan bounds");
        assert!(
            nan_failures
                .iter()
                .any(|f| matches!(f, GateFailureReason::NonFiniteOutput { .. })),
            "expected NonFiniteOutput, got {nan_failures:?}"
        );

        // 2. Tampered HWX binary CRC rejection inside the PingPong E-core loopback kernel.
        let runner = StencilGateRunner::new().expect("spawn runner");
        let graph = build_conv1x1_gate_case().expect("case").graph;
        let schedule = schedule_graph(&graph, &SchedulerConfig::m2_h14_safe()).expect("schedule");
        let hwx = compile_and_emit(&graph, &schedule, &EmitConfig::m2_h14_default()).expect("emit");
        let mut corrupted = hwx.as_bytes().to_vec();
        let mid = corrupted.len() / 2;
        corrupted[mid] ^= 0x80; // single-bit flip in HWX payload

        let prog_bo = runner
            .runtime()
            .allocate_bo(BufferSpec::ane_bo(corrupted.len() as u64))
            .expect("prog bo");
        let in_bo = runner
            .runtime()
            .allocate_bo(BufferSpec::ane_bo(65_536))
            .expect("in bo");
        let out_bo = runner
            .runtime()
            .allocate_bo(BufferSpec::ane_bo(65_536))
            .expect("out bo");
        let img = ProgramImage::single_section(
            "corrupted_hwx",
            prog_bo,
            corrupted,
            schedule.report.peak_sram_bytes,
        );
        let prog = runner.runtime().load_program(&img).expect("load corrupted");
        let sub = RuntimeSubmission::new(
            prog,
            vec![
                in_bo.exec_io_sized(0, ANE_BUF_TYPE_INPUT, in_bo.aligned_size),
                out_bo.exec_io_sized(1, ANE_BUF_TYPE_OUTPUT, out_bo.aligned_size),
            ],
        )
        .with_sram_working_set_bytes(schedule.report.peak_sram_bytes);
        let err = block_on(
            runner
                .runtime()
                .submit_next_idle(sub)
                .expect("submit corrupted"),
        )
        .expect_err("corrupted HWX must be rejected by E-core loopback kernel");
        assert!(matches!(err, RuntimeError::ExecFailed { errno: EINVAL, .. }));
        let _ = runner.runtime().free_bo(out_bo);
        let _ = runner.runtime().free_bo(in_bo);
        let _ = runner.runtime().free_bo(prog_bo);

        // 3. Forbidden AGX GPU VRAM rejection (both IR and PingPong memory ledger).
        let mut bad_graph = graph.clone();
        bad_graph.tensors[0].memory_space = MemorySpace::AgxGpuVram;
        assert!(matches!(
            bad_graph.validate(),
            Err(IrError::ForbiddenAgxGpuVram { .. })
        ));
        let vram_err = runner
            .runtime()
            .allocate_bo(BufferSpec::agx_gpu_vram_forbidden(4096))
            .expect_err("AGX GPU VRAM must be forbidden");
        assert!(matches!(
            vram_err,
            RuntimeError::Backend(crate::pingpong_runtime::BackendError::MemoryPolicy(
                MemoryPolicyError::AgxVramForbidden { .. }
            ))
        ));
        assert_eq!(runner.stats().memory.agx_vram_bytes_peak, 0);
        assert_eq!(runner.stats().memory.gpu_mem_limit_pct(), 0.0);

        // 4. Hard >32 MiB SRAM cap rejection in bounds, scheduler, and runtime.
        assert!(
            ParityBounds::fused_five_op_block()
                .with_max_sram_bytes(WEEK4_MAX_SRAM_BYTES + 64)
                .validate()
                .is_err()
        );
        assert!(
            SchedulerConfig::with_sram_budget(WEEK4_MAX_SRAM_BYTES + 64)
                .validate()
                .is_err()
        );
    }

    #[test]
    fn large_scale_over_32mib_weight_graph_tiles_cleanly_under_30mib_zero_vram() {
        // 4096 x 4096 FP16 weight = 32 MiB alone (+ activations > 32 MiB untiled),
        // proving Strategy 2 3D MNK tiling keeps peak SRAM <= 30 MiB and AGX VRAM == 0 B.
        let mut b = H14GraphBuilder::new("m2_scale_4096x4096_proj");
        let x = b
            .input("x", TensorShape::seq_channels(1, 4096, 64), DType::Fp16)
            .unwrap();
        let w = b
            .weight("w_4096", TensorShape::conv1x1_weight(4096, 4096), DType::Fp16, None)
            .unwrap();
        let y = b.conv1x1("proj_4096", x, w, None, DType::Fp16).unwrap();
        b.mark_output(y).unwrap();
        let graph = b.build().unwrap();

        let summary = verify_large_scale_32mib_tiling_gate(
            &graph,
            &SchedulerConfig::m2_h14_safe(),
            &EmitConfig::m2_h14_default(),
        )
        .expect("large-scale 32 MiB tiling gate");

        assert!(summary.peak_sram_bytes <= WEEK4_SAFE_SRAM_BYTES);
        assert!(summary.peak_sram_bytes <= WEEK4_MAX_SRAM_BYTES);
        assert!(summary.tile_count >= 2);
        assert!(summary.td_count >= summary.tile_count);
        assert_eq!(summary.agx_gpu_vram_bytes, 0);
        assert!(summary.bit_exact_roundtrip);
        assert!(summary.uapi_plan_valid);
    }

    #[test]
    fn flash_attention_and_w4a16_quantized_matmul_pass_pingpong_differential_kill_gate() {
        use crate::h14_ir::{AttentionMaskKind, QuantGroupSize, quantize_weight_int4_grouped};

        // 1. Wire codec roundtrip for sub-byte Int4Sym & UInt4Asym (including odd tail).
        let s4 = vec![-8.0f32, -3.0, 0.0, 4.0, 7.0];
        let p_s4 = pack_tensor_wire_bytes(&s4, DType::Int4Sym);
        assert_eq!(p_s4.len(), 3);
        assert_eq!(unpack_tensor_wire_bytes(&p_s4, DType::Int4Sym, 5).unwrap(), s4);
        let u4 = vec![0.0f32, 5.0, 10.0, 15.0, 1.0];
        let p_u4 = pack_tensor_wire_bytes(&u4, DType::UInt4Asym);
        assert_eq!(p_u4.len(), 3);
        assert_eq!(
            unpack_tensor_wire_bytes(&p_u4, DType::UInt4Asym, 5).unwrap(),
            u4
        );

        let runner = StencilGateRunner::new().expect("spawn loopback runner");

        // 2. End-to-end PingPong loopback execution of FlashAttention (GQA + Causal + ALiBi).
        {
            let (b_cnt, h_q, h_kv, s_q, s_kv, d) = (1, 4, 2, 16, 20, 32);
            let mut b = H14GraphBuilder::new("gate_flash_attn_gqa_causal_alibi");
            let q = b
                .input("q", TensorShape::nchw(b_cnt, h_q, s_q, d), DType::Fp16)
                .unwrap();
            let k = b
                .input("k", TensorShape::nchw(b_cnt, h_kv, s_kv, d), DType::Fp16)
                .unwrap();
            let v = b
                .input("v", TensorShape::nchw(b_cnt, h_kv, s_kv, d), DType::Fp16)
                .unwrap();
            let o = b
                .flash_attention(
                    "fa",
                    q,
                    k,
                    v,
                    1.0 / (d as f32).sqrt(),
                    AttentionMaskKind::Causal,
                    0,
                    true,
                    DType::Fp16,
                )
                .unwrap();
            b.mark_output(o).unwrap();
            let g = b.build().unwrap();
            let mut ins = BTreeMap::new();
            ins.insert(q, deterministic_weights_f32(0xCA01, b_cnt * h_q * s_q * d, 0.8));
            ins.insert(k, deterministic_weights_f32(0xCA02, b_cnt * h_kv * s_kv * d, 0.8));
            ins.insert(v, deterministic_weights_f32(0xCA03, b_cnt * h_kv * s_kv * d, 0.8));

            let case = StencilGateCase::new(
                "flash_attn_gqa_causal_alibi",
                g,
                ins,
                ParityBounds::fused_five_op_block(),
            );
            let rep = runner.verify_case(&case).expect("verify flash_attn gate");
            assert!(rep.passed, "FlashAttention gate failed: {:?}", rep.failures);
            assert_eq!(rep.telemetry.agx_gpu_vram_bytes, 0);
            assert!(rep.telemetry.hwx_bit_exact_roundtrip);
            assert_eq!(rep.outputs[0].hwx_vs_fp16_ref.max_f16_ulp, 0);
        }

        // 3. End-to-end PingPong loopback execution of W4A16 QuantizedMatMul (Int4Sym G=32 + bias).
        {
            let (m, k_dim, n) = (16, 64, 32);
            let group_elems = QuantGroupSize::G32.resolve(k_dim);
            let k_groups = k_dim / group_elems;
            let raw_w = deterministic_weights_f32(0xDA01, n * k_dim, 0.5);
            let (q4, sz) =
                quantize_weight_int4_grouped(&raw_w, n, k_dim, group_elems, false).unwrap();
            let mut b = H14GraphBuilder::new("gate_quantized_matmul_w4a16");
            let x = b
                .input("x", TensorShape::matrix2d(m, k_dim), DType::Fp16)
                .unwrap();
            let w_q4 = b
                .weight("w_q4", TensorShape::matrix2d(n, k_dim), DType::Int4Sym, Some(q4))
                .unwrap();
            let sz_t = b
                .weight("sz", TensorShape::nchw(1, k_groups, 1, n), DType::Fp16, Some(sz))
                .unwrap();
            let bias = b
                .weight(
                    "bias",
                    TensorShape::nchw(1, 1, 1, n),
                    DType::Fp16,
                    Some(deterministic_weights_f32(0xDA02, n, 0.1)),
                )
                .unwrap();
            let y = b
                .quantized_matmul(
                    "qmm",
                    x,
                    w_q4,
                    sz_t,
                    Some(bias),
                    QuantGroupSize::G32,
                    true,
                    1.0,
                    1.0,
                    DType::Fp16,
                )
                .unwrap();
            b.mark_output(y).unwrap();
            let g = b.build().unwrap();
            let mut ins = BTreeMap::new();
            ins.insert(x, deterministic_weights_f32(0xDA03, m * k_dim, 0.7));

            let case = StencilGateCase::new(
                "quantized_matmul_w4a16_g32",
                g,
                ins,
                ParityBounds::fused_five_op_block(),
            );
            let rep = runner.verify_case(&case).expect("verify qmm gate");
            assert!(rep.passed, "QuantizedMatMul gate failed: {:?}", rep.failures);
            assert_eq!(rep.telemetry.agx_gpu_vram_bytes, 0);
            assert!(rep.telemetry.hwx_bit_exact_roundtrip);
            assert_eq!(rep.outputs[0].hwx_vs_fp16_ref.max_f16_ulp, 0);
        }
    }
}
