//! Bit-Accurate Apple M2 H14G (`T8112`) `32 MiB` SRAM Tile Simulator & Roofline Model.
//!
//! Executes compiled [`H14Graph`] + [`TileSchedule`] (and decoded [`DecodedHwx`]) programs
//! tile-by-tile against an explicit byte-addressable `32 MiB` H14G on-chip SRAM scratchpad
//! model with:
//!
//! 1. **Exact IEEE-754 binary16 (FP16 round-to-nearest-even) & INT8 byte storage** inside
//!    H14G SRAM (`64 B` row-stride alignment matching [`TensorShape::ane_padded_bytes`]).
//! 2. **Hard `<= 32 MiB` SRAM & `0 B` AGX GPU VRAM enforcement** on every DMA load/store
//!    and every SRAM scratchpad read/write, plus runtime pairwise live-buffer overlap checks.
//! 3. **True tiled execution** across all 3 scheduling regimes:
//!    - Untiled single-island SRAM execution (with dynamic weight lifetime reuse & in-place aliasing)
//!    - Strategy 1 fused spatial/sequence tiling (`W` or `H` slices stitched into Host BO)
//!    - Strategy 2 per-op 3D `(M, N, K)` tiling (with persistent FP32 `K`-partial accumulation),
//!      channel-tiled `DepthwiseConv1d`, and slice-tiled `LayerNorm`/`Softmax`/`Activation`/`ResidualAdd`.
//! 4. **M2 H14G Power & Latency Roofline Model (`<= 3.5 W`, `0 B` AGX GPU):**
//!    tracks exact peak SRAM bytes, DMA in/out bytes, FP16/INT8 MAC ops, elementwise ops,
//!    tile count, operational intensity, compute/DMA/DART bottleneck, latency (`us`), active
//!    power (`W`), and energy per inference (`uJ`).
//!
//! **Safety guardrail:** `#![forbid(unsafe_code)]`, zero external dependencies, strictly offline
//! (NEVER touches or loads `ane_t6021`).

#![forbid(unsafe_code)]

use core::fmt;
use std::collections::{BTreeMap, BTreeSet};

use ane_abi::{H14_SRAM_BYTES, M2_PAGE_SIZE};

use crate::h14_ir::{
    ActivationApprox, ActivationKind, ActivationOp, DType, DepthwiseConv1dOp, EvalPrecision,
    FlashAttentionOp, H14_PEAK_FP16_TFLOPS, H14_SRAM_ALIGN_BYTES, H14Graph, H14GraphBuilder, H14Op,
    IrError, LayerNormOp, MatMulConv1x1Op, MatMulForm, MemoryRole, NodeId, OpOpcode,
    QuantGroupSize, QuantizedMatMulOp, ResidualAddOp, SoftmaxOp, TensorAxis, TensorId, TensorShape,
    align_up, deterministic_weights_f32, eval_activation_scalar, eval_graph, f16_bits_to_f32,
    f32_to_f16_bits, flash_attention_alibi_slope, flash_attention_is_masked,
    flash_attention_scratch_layout, pack_f32_slice_to_int4_le, quantize_f32_to_f16,
    unpack_int4_le_to_f32,
};
use crate::hwx_emit::{
    DecodedHwx, EmitConfig, H14TaskDescriptor, HWX_NO_ID, HwxError, HwxTensorRecord,
    HwxWeightBlob, PROP_FLAG_DOUBLE_BUFFER_PINGPONG, compile_and_emit, decode_hwx,
    td_operand_sram_spans_with_map,
};
use crate::stencil_gate::{DifferentialMetrics, compute_differential_metrics};
use crate::tile_scheduler::{
    BufferKind, H14_HARD_SRAM_LIMIT_BYTES, OperandSlot, ScheduleError, ScheduledTile,
    SchedulerConfig, SramAllocation, SramSpanRecord, TileRange, TileSchedule, TileStrategy,
    schedule_graph, verify_sram_allocations, verify_sram_span_records,
};

// ============================================================================
// Apple M2 H14G Hardware Constants & Roofline Model
// ============================================================================

/// Hard Apple M2 H14G on-chip SRAM capacity (`32 MiB`).
pub const H14_SIM_SRAM_BYTES: usize = H14_SRAM_BYTES;

/// Maximum elements per simulated tensor (`16,777,216` `f32` = `64 MiB`).
pub const H14_SIM_MAX_TENSOR_ELEMENTS: usize = 16 * 1024 * 1024;

/// Maximum cumulative simulated Host-BO `f32` bytes across all graph tensors (`256 MiB`).
pub const H14_SIM_MAX_TOTAL_HOST_BO_BYTES: usize = 256 * 1024 * 1024;

/// Apple M2 Air (fanless J415) H14G ANE active power envelope ceiling (`3.5 W`).
pub const H14_MAX_ACTIVE_POWER_W: f64 = 3.5;

/// Peak theoretical Apple M2 H14G INT8 throughput (`31.6 TOPS`, 2x FP16).
pub const H14_PEAK_INT8_TOPS: f64 = H14_PEAK_FP16_TFLOPS * 2.0;

/// Estimated H14G internal on-chip SRAM scratchpad bandwidth (`400 GB/s`).
pub const H14_SRAM_BW_GBPS: f64 = 400.0;

/// Estimated effective non-coherent LPDDR5 -> H14G ANE DART DMA bandwidth (`50 GB/s`).
pub const H14_ANE_DMA_BW_GBPS: f64 = 50.0;

/// Primary performance bottleneck classified by [`H14RooflineModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RooflineBottleneck {
    /// Dominated by H14G MAC/ALU throughput.
    ComputeBound,
    /// Dominated by Host-BO <-> H14G SRAM DMA transfer bandwidth.
    MemoryDmaBound,
    /// Dominated by on-chip SRAM scratchpad bandwidth.
    SramBandwidthBound,
    /// Dominated by non-coherent `apple,t8112-ane` DART TLB/cache flush latency.
    DartLatencyBound,
}

impl RooflineBottleneck {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ComputeBound => "compute_bound",
            Self::MemoryDmaBound => "memory_dma_bound",
            Self::SramBandwidthBound => "sram_bandwidth_bound",
            Self::DartLatencyBound => "dart_latency_bound",
        }
    }
}

/// Configurable analytical M2 H14G latency & power roofline model (`<= 3.5 W`, `0 B` AGX GPU).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct H14RooflineModel {
    pub peak_fp16_tflops: f64,
    pub peak_int8_tops: f64,
    pub compute_efficiency: f64,
    pub sram_bw_gbps: f64,
    pub dma_bw_gbps: f64,
    pub dart_fixed_overhead_us: f64,
    pub dart_flush_us_per_mib: f64,
    pub static_active_power_w: f64,
    pub pj_per_fp16_mac: f64,
    pub pj_per_int8_mac: f64,
    pub pj_per_int4_dequant_mac: f64,
    pub pj_per_elemwise_op: f64,
    pub pj_per_dma_byte: f64,
    pub pj_per_sram_byte: f64,
    pub max_active_power_w: f64,
}

impl H14RooflineModel {
    /// Calibrated Apple M2 (`T8112` / H14G, fanless J415) roofline parameters.
    #[must_use]
    pub const fn m2_h14_default() -> Self {
        Self {
            peak_fp16_tflops: H14_PEAK_FP16_TFLOPS,
            peak_int8_tops: H14_PEAK_INT8_TOPS,
            compute_efficiency: 0.50,
            sram_bw_gbps: H14_SRAM_BW_GBPS,
            dma_bw_gbps: H14_ANE_DMA_BW_GBPS,
            dart_fixed_overhead_us: 45.0,
            dart_flush_us_per_mib: 12.0,
            static_active_power_w: 0.25,
            pj_per_fp16_mac: 0.18,
            pj_per_int8_mac: 0.09,
            pj_per_int4_dequant_mac: 0.20,
            pj_per_elemwise_op: 0.25,
            pj_per_dma_byte: 18.0,
            pj_per_sram_byte: 1.5,
            max_active_power_w: H14_MAX_ACTIVE_POWER_W,
        }
    }

    /// Evaluate the M2 H14G latency, bottleneck, power, and energy roofline from measured counters.
    #[must_use]
    pub fn evaluate(&self, metrics: &SimMetricsCounters) -> RooflineEstimate {
        let eff_fp16_flops_per_us = self.peak_fp16_tflops * self.compute_efficiency * 1_000_000.0;
        let eff_int8_ops_per_us = self.peak_int8_tops * self.compute_efficiency * 1_000_000.0;
        let eff_alu_ops_per_us = (self.peak_fp16_tflops * 0.25) * 1_000_000.0;

        let fp16_compute_us = ((metrics.fp16_mac_ops.saturating_add(metrics.int4_dequant_mac_ops))
            as f64
            * 2.0)
            / eff_fp16_flops_per_us;
        let int8_compute_us = (metrics.int8_mac_ops as f64 * 2.0) / eff_int8_ops_per_us;
        let alu_compute_us = (metrics.elementwise_ops as f64) / eff_alu_ops_per_us;
        let compute_us = fp16_compute_us + int8_compute_us + alu_compute_us;

        let total_dma_bytes = metrics.total_dma_in_bytes.saturating_add(metrics.total_dma_out_bytes);
        let total_sram_rw = metrics
            .total_sram_read_bytes
            .saturating_add(metrics.total_sram_write_bytes);

        // 1 GB/s = 1000 B/us (SI decimal GB/s).
        let dma_transfer_us = (total_dma_bytes as f64) / (self.dma_bw_gbps * 1_000.0);
        let sram_access_us = (total_sram_rw as f64) / (self.sram_bw_gbps * 1_000.0);

        let dma_mib = (total_dma_bytes as f64) / (1024.0 * 1024.0);
        let dart_flush_us = self.dart_fixed_overhead_us + dma_mib * self.dart_flush_us_per_mib;

        let roofline_exec_us = compute_us.max(dma_transfer_us).max(sram_access_us);
        let total_latency_us = roofline_exec_us + dart_flush_us;

        let total_ops = metrics
            .fp16_mac_ops
            .saturating_mul(2)
            .saturating_add(metrics.int4_dequant_mac_ops.saturating_mul(2))
            .saturating_add(metrics.int8_mac_ops.saturating_mul(2))
            .saturating_add(metrics.elementwise_ops);
        let operational_intensity_ops_per_byte = if total_dma_bytes == 0 {
            total_ops as f64
        } else {
            (total_ops as f64) / (total_dma_bytes as f64)
        };

        let bottleneck = if dart_flush_us >= roofline_exec_us {
            RooflineBottleneck::DartLatencyBound
        } else if compute_us >= dma_transfer_us && compute_us >= sram_access_us {
            RooflineBottleneck::ComputeBound
        } else if dma_transfer_us >= sram_access_us {
            RooflineBottleneck::MemoryDmaBound
        } else {
            RooflineBottleneck::SramBandwidthBound
        };

        // Dynamic energy (pJ) from measured MACs, ALU ops, DMA traffic, and SRAM accesses.
        let dynamic_energy_pj = (metrics.fp16_mac_ops as f64) * self.pj_per_fp16_mac
            + (metrics.int8_mac_ops as f64) * self.pj_per_int8_mac
            + (metrics.int4_dequant_mac_ops as f64) * self.pj_per_int4_dequant_mac
            + (metrics.elementwise_ops as f64) * self.pj_per_elemwise_op
            + (total_dma_bytes as f64) * self.pj_per_dma_byte
            + (total_sram_rw as f64) * self.pj_per_sram_byte;

        // Uncapped active power during kernel execution + DART boundary (never clamped before
        // checking the thermal/power envelope so real violations are accurately reported).
        let active_window_s = (total_latency_us.max(1.0)) * 1e-6;
        let dynamic_power_w = (dynamic_energy_pj * 1e-12) / active_window_s;
        let uncapped_power_w = self.static_active_power_w + dynamic_power_w;
        // Exact energy per run (uJ): static_W * latency_us + dynamic_pJ * 1e-6.
        let energy_per_run_uj =
            self.static_active_power_w * total_latency_us + dynamic_energy_pj * 1e-6;
        let power_limit_w = self.max_active_power_w.min(H14_MAX_ACTIVE_POWER_W);
        let achieved_tflops = if total_latency_us > 0.0 {
            (total_ops as f64) / (total_latency_us * 1_000_000.0)
        } else {
            0.0
        };

        RooflineEstimate {
            compute_us,
            dma_transfer_us,
            sram_access_us,
            dart_flush_us,
            roofline_exec_us,
            total_latency_us,
            operational_intensity_ops_per_byte,
            achieved_tflops,
            bottleneck,
            estimated_active_power_w: uncapped_power_w,
            energy_per_run_uj,
            within_power_envelope: uncapped_power_w <= power_limit_w,
        }
    }
}

impl Default for H14RooflineModel {
    fn default() -> Self {
        Self::m2_h14_default()
    }
}

/// Raw simulator hardware counters fed into [`H14RooflineModel::evaluate`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SimMetricsCounters {
    pub fp16_mac_ops: u64,
    pub int8_mac_ops: u64,
    pub int4_dequant_mac_ops: u64,
    pub elementwise_ops: u64,
    pub total_dma_in_bytes: u64,
    pub total_dma_out_bytes: u64,
    pub total_sram_read_bytes: u64,
    pub total_sram_write_bytes: u64,
}

/// Estimated Apple M2 H14G power & latency roofline summary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RooflineEstimate {
    pub compute_us: f64,
    pub dma_transfer_us: f64,
    pub sram_access_us: f64,
    pub dart_flush_us: f64,
    pub roofline_exec_us: f64,
    pub total_latency_us: f64,
    pub operational_intensity_ops_per_byte: f64,
    pub achieved_tflops: f64,
    pub bottleneck: RooflineBottleneck,
    pub estimated_active_power_w: f64,
    pub energy_per_run_uj: f64,
    pub within_power_envelope: bool,
}

/// Complete exact telemetry returned by a simulator run.
#[derive(Debug, Clone, PartialEq)]
pub struct SimMetrics {
    pub peak_sram_bytes: usize,
    pub sram_capacity_bytes: usize,
    pub sram_utilization_pct: f32,
    pub total_dma_in_bytes: u64,
    pub total_dma_out_bytes: u64,
    pub total_dma_bytes: u64,
    pub total_sram_read_bytes: u64,
    pub total_sram_write_bytes: u64,
    pub fp16_mac_ops: u64,
    pub int8_mac_ops: u64,
    pub int4_dequant_mac_ops: u64,
    pub elementwise_ops: u64,
    pub total_flops: u64,
    pub tile_count: usize,
    pub op_executions: usize,
    pub agx_gpu_vram_bytes: u64,
    pub roofline: RooflineEstimate,
}

impl SimMetrics {
    /// Returns `true` iff all M2 H14G guardrails hold (`<= 32 MiB` SRAM, `<= 3.5 W`, `0 B` AGX GPU).
    #[must_use]
    pub fn meets_h14_guardrails(&self) -> bool {
        self.peak_sram_bytes <= H14_SIM_SRAM_BYTES
            && self.agx_gpu_vram_bytes == 0
            && self.roofline.within_power_envelope
            && self.roofline.estimated_active_power_w <= H14_MAX_ACTIVE_POWER_W
    }
}

/// Complete output & metrics bundle returned by [`simulate_scheduled_graph`] / [`simulate_hwx`].
#[derive(Debug, Clone, PartialEq)]
pub struct SimResult {
    pub outputs: BTreeMap<TensorId, Vec<f32>>,
    pub metrics: SimMetrics,
}

// ============================================================================
// Simulator Errors
// ============================================================================

/// Errors raised by the bit-accurate H14G SRAM simulator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SimError {
    Ir(IrError),
    Schedule(ScheduleError),
    Hwx(HwxError),
    SramOutOfBounds {
        offset: usize,
        len: usize,
        capacity: usize,
    },
    SramAlignmentViolation {
        offset: usize,
        align: usize,
    },
    ForbiddenAgxGpuVram {
        bytes: usize,
    },
    MissingAllocation {
        tile_index: usize,
        tensor_id: TensorId,
    },
    MissingTensorData(TensorId),
    ShapeMismatch(String),
    UnsupportedSchedule(String),
}

impl fmt::Display for SimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ir(e) => write!(f, "H14 sim IR error: {e}"),
            Self::Schedule(e) => write!(f, "H14 sim schedule error: {e}"),
            Self::Hwx(e) => write!(f, "H14 sim HWX error: {e}"),
            Self::SramOutOfBounds {
                offset,
                len,
                capacity,
            } => write!(
                f,
                "H14 SRAM out-of-bounds access: [{offset:#x}..{:#x}) exceeds {capacity:#x} B (32 MiB cap)",
                offset.saturating_add(*len)
            ),
            Self::SramAlignmentViolation { offset, align } => {
                write!(f, "H14 SRAM offset {offset:#x} is not aligned to {align} B")
            }
            Self::ForbiddenAgxGpuVram { bytes } => {
                write!(f, "forbidden AGX GPU VRAM allocation: {bytes} B (must be 0 B)")
            }
            Self::MissingAllocation {
                tile_index,
                tensor_id,
            } => write!(
                f,
                "tile {tile_index} missing static SRAM allocation for TensorId({})",
                tensor_id.0
            ),
            Self::MissingTensorData(id) => {
                write!(f, "missing host input/weight data for TensorId({})", id.0)
            }
            Self::ShapeMismatch(msg) => write!(f, "H14 sim shape mismatch: {msg}"),
            Self::UnsupportedSchedule(msg) => write!(f, "H14 sim unsupported schedule: {msg}"),
        }
    }
}

impl std::error::Error for SimError {}

impl From<IrError> for SimError {
    fn from(err: IrError) -> Self {
        Self::Ir(err)
    }
}

impl From<ScheduleError> for SimError {
    fn from(err: ScheduleError) -> Self {
        Self::Schedule(err)
    }
}

impl From<HwxError> for SimError {
    fn from(err: HwxError) -> Self {
        Self::Hwx(err)
    }
}

// ============================================================================
// Explicit 32 MiB Byte-Addressable H14G SRAM Scratchpad Model
// ============================================================================

/// Explicit byte-addressable Apple H14G `32 MiB` on-chip SRAM scratchpad model.
///
/// Stores real IEEE-754 binary16 LE, signed INT8, and IEEE-754 FP32 bytes using exact
/// `64 B` H14G row-stride packing ([`TensorShape::ane_padded_bytes`]), checking `[0, 32 MiB)`
/// bounds and `64 B` alignment on every access.
#[derive(Debug, Clone)]
pub struct H14SramModel {
    capacity_bytes: usize,
    bank_window: Option<(usize, usize)>,
    mem: Vec<u8>,
    peak_sram_bytes: usize,
    counters: SimMetricsCounters,
}

impl H14SramModel {
    /// Construct a new H14G SRAM model capped strictly at `capacity_bytes <= 32 MiB`.
    pub fn new(capacity_bytes: usize) -> Result<Self, SimError> {
        if capacity_bytes == 0 || capacity_bytes > H14_SIM_SRAM_BYTES {
            return Err(SimError::SramOutOfBounds {
                offset: 0,
                len: capacity_bytes,
                capacity: H14_SIM_SRAM_BYTES,
            });
        }
        Ok(Self {
            capacity_bytes,
            bank_window: None,
            mem: Vec::new(),
            peak_sram_bytes: 0,
            counters: SimMetricsCounters::default(),
        })
    }

    /// Construct the standard Apple M2 H14G `32 MiB` SRAM scratchpad model.
    #[must_use]
    pub fn m2_h14_32mib() -> Self {
        Self {
            capacity_bytes: H14_SIM_SRAM_BYTES,
            bank_window: None,
            mem: Vec::new(),
            peak_sram_bytes: 0,
            counters: SimMetricsCounters::default(),
        }
    }

    /// Restrict subsequent SRAM reads/writes to the active bank window `[base, base + len)`.
    pub fn set_bank_window(&mut self, base: usize, len: usize) -> Result<(), SimError> {
        if !base.is_multiple_of(H14_SRAM_ALIGN_BYTES) {
            return Err(SimError::SramAlignmentViolation {
                offset: base,
                align: H14_SRAM_ALIGN_BYTES,
            });
        }
        let end = base.checked_add(len).ok_or(SimError::SramOutOfBounds {
            offset: base,
            len,
            capacity: self.capacity_bytes,
        })?;
        if len == 0 || end > self.capacity_bytes {
            return Err(SimError::SramOutOfBounds {
                offset: base,
                len,
                capacity: self.capacity_bytes,
            });
        }
        self.bank_window = Some((base, end));
        Ok(())
    }

    /// Clear any active bank window restriction.
    pub fn clear_bank_window(&mut self) {
        self.bank_window = None;
    }

    /// Configured SRAM ceiling in bytes (`<= 32 MiB`).
    #[must_use]
    pub const fn capacity_bytes(&self) -> usize {
        self.capacity_bytes
    }

    /// Measured high-water-mark byte address touched inside SRAM.
    #[must_use]
    pub const fn peak_sram_bytes(&self) -> usize {
        self.peak_sram_bytes
    }

    /// Current accumulated MAC, ALU, DMA, and SRAM byte counters.
    #[must_use]
    pub const fn counters(&self) -> SimMetricsCounters {
        self.counters
    }

    fn check_alloc_fit(
        offset: usize,
        required_bytes: usize,
        alloc_aligned_bytes: usize,
    ) -> Result<(), SimError> {
        if required_bytes > alloc_aligned_bytes {
            return Err(SimError::SramOutOfBounds {
                offset,
                len: required_bytes,
                capacity: alloc_aligned_bytes,
            });
        }
        Ok(())
    }

    fn check_and_grow(&mut self, offset: usize, len: usize) -> Result<usize, SimError> {
        if !offset.is_multiple_of(H14_SRAM_ALIGN_BYTES) {
            return Err(SimError::SramAlignmentViolation {
                offset,
                align: H14_SRAM_ALIGN_BYTES,
            });
        }
        let end = offset.checked_add(len).ok_or(SimError::SramOutOfBounds {
            offset,
            len,
            capacity: self.capacity_bytes,
        })?;
        if end > self.capacity_bytes {
            return Err(SimError::SramOutOfBounds {
                offset,
                len,
                capacity: self.capacity_bytes,
            });
        }
        if let Some((win_base, win_end)) = self.bank_window
            && (offset < win_base || end > win_end)
        {
            return Err(SimError::SramOutOfBounds {
                offset,
                len,
                capacity: win_end,
            });
        }
        if end > self.mem.len() {
            self.mem.resize(end, 0);
        }
        if end > self.peak_sram_bytes {
            self.peak_sram_bytes = end;
        }
        Ok(end)
    }

    fn check_read_span(&self, offset: usize, len: usize) -> Result<usize, SimError> {
        if !offset.is_multiple_of(H14_SRAM_ALIGN_BYTES) {
            return Err(SimError::SramAlignmentViolation {
                offset,
                align: H14_SRAM_ALIGN_BYTES,
            });
        }
        let end = offset.checked_add(len).ok_or(SimError::SramOutOfBounds {
            offset,
            len,
            capacity: self.capacity_bytes,
        })?;
        if end > self.capacity_bytes {
            return Err(SimError::SramOutOfBounds {
                offset,
                len,
                capacity: self.capacity_bytes,
            });
        }
        if let Some((win_base, win_end)) = self.bank_window
            && (offset < win_base || end > win_end)
        {
            return Err(SimError::SramOutOfBounds {
                offset,
                len,
                capacity: win_end,
            });
        }
        Ok(end)
    }

    /// DMA-load a tensor from Host BO (`AneHostBo`) into H14G SRAM at `offset`,
    /// enforcing that `shape.ane_padded_bytes(dtype) <= alloc_aligned_bytes`.
    pub fn dma_load_tensor(
        &mut self,
        offset: usize,
        alloc_aligned_bytes: usize,
        shape: TensorShape,
        dtype: DType,
        values: &[f32],
    ) -> Result<usize, SimError> {
        let written = self.write_tensor(offset, alloc_aligned_bytes, shape, dtype, values)?;
        self.counters.total_dma_in_bytes = self
            .counters
            .total_dma_in_bytes
            .saturating_add(written as u64);
        Ok(written)
    }

    /// Write a tensor into H14G SRAM at `offset` in native `64 B` row-strided format,
    /// enforcing that `padded_bytes <= alloc_aligned_bytes` so mixed-dtype writes cannot overrun
    /// into adjacent live buffers.
    pub fn write_tensor(
        &mut self,
        offset: usize,
        alloc_aligned_bytes: usize,
        shape: TensorShape,
        dtype: DType,
        values: &[f32],
    ) -> Result<usize, SimError> {
        let numel = shape
            .numel()
            .ok_or_else(|| SimError::ShapeMismatch("tensor numel overflow".to_string()))?;
        if values.len() != numel {
            return Err(SimError::ShapeMismatch(format!(
                "write_tensor {:?} expected {numel} elems, got {}",
                shape.dims(),
                values.len()
            )));
        }
        let padded_bytes = shape
            .ane_padded_bytes(dtype)
            .ok_or_else(|| SimError::ShapeMismatch("ane_padded_bytes overflow".to_string()))?;
        Self::check_alloc_fit(offset, padded_bytes, alloc_aligned_bytes)?;
        let end = self.check_and_grow(offset, padded_bytes)?;
        // Clear padded span so alignment tail bytes remain deterministic zero.
        self.mem[offset..end].fill(0);

        if shape.h == 1 && shape.w == 1 {
            let row_bytes = dtype
                .storage_bytes_for_elems(shape.c)
                .ok_or_else(|| SimError::ShapeMismatch("c row_bytes overflow".to_string()))?;
            let c_stride = align_up(row_bytes, H14_SRAM_ALIGN_BYTES);
            for n in 0..shape.n {
                let row_off = offset + n * c_stride;
                let src_base = n * shape.c;
                pack_elems_into_sram(
                    &mut self.mem[row_off..row_off + row_bytes],
                    dtype,
                    &values[src_base..src_base + shape.c],
                );
            }
        } else {
            let row_bytes = dtype
                .storage_bytes_for_elems(shape.w)
                .ok_or_else(|| SimError::ShapeMismatch("w row_bytes overflow".to_string()))?;
            let row_stride = shape
                .row_stride_bytes(dtype)
                .ok_or_else(|| SimError::ShapeMismatch("row_stride overflow".to_string()))?;
            let rows = shape.n * shape.c * shape.h;
            for r in 0..rows {
                let row_off = offset + r * row_stride;
                let src_base = r * shape.w;
                pack_elems_into_sram(
                    &mut self.mem[row_off..row_off + row_bytes],
                    dtype,
                    &values[src_base..src_base + shape.w],
                );
            }
        }

        self.counters.total_sram_write_bytes = self
            .counters
            .total_sram_write_bytes
            .saturating_add(padded_bytes as u64);
        Ok(padded_bytes)
    }

    /// Read a tensor out of H14G SRAM at `offset`, decoding exact binary16/INT8/FP32 values
    /// while enforcing `padded_bytes <= alloc_aligned_bytes`.
    pub fn read_tensor(
        &mut self,
        offset: usize,
        alloc_aligned_bytes: usize,
        shape: TensorShape,
        dtype: DType,
    ) -> Result<Vec<f32>, SimError> {
        let numel = shape
            .numel()
            .ok_or_else(|| SimError::ShapeMismatch("tensor numel overflow".to_string()))?;
        let padded_bytes = shape
            .ane_padded_bytes(dtype)
            .ok_or_else(|| SimError::ShapeMismatch("ane_padded_bytes overflow".to_string()))?;
        Self::check_alloc_fit(offset, padded_bytes, alloc_aligned_bytes)?;
        let end = self.check_read_span(offset, padded_bytes)?;
        if end > self.mem.len() {
            self.mem.resize(end, 0);
        }

        let mut out = vec![0.0f32; numel];

        if shape.h == 1 && shape.w == 1 {
            let row_bytes = dtype
                .storage_bytes_for_elems(shape.c)
                .ok_or_else(|| SimError::ShapeMismatch("c row_bytes overflow".to_string()))?;
            let c_stride = align_up(row_bytes, H14_SRAM_ALIGN_BYTES);
            for n in 0..shape.n {
                let row_off = offset + n * c_stride;
                let dst_base = n * shape.c;
                unpack_elems_from_sram(
                    &self.mem[row_off..row_off + row_bytes],
                    dtype,
                    &mut out[dst_base..dst_base + shape.c],
                );
            }
        } else {
            let row_bytes = dtype
                .storage_bytes_for_elems(shape.w)
                .ok_or_else(|| SimError::ShapeMismatch("w row_bytes overflow".to_string()))?;
            let row_stride = shape
                .row_stride_bytes(dtype)
                .ok_or_else(|| SimError::ShapeMismatch("row_stride overflow".to_string()))?;
            let rows = shape.n * shape.c * shape.h;
            for r in 0..rows {
                let row_off = offset + r * row_stride;
                let dst_base = r * shape.w;
                unpack_elems_from_sram(
                    &self.mem[row_off..row_off + row_bytes],
                    dtype,
                    &mut out[dst_base..dst_base + shape.w],
                );
            }
        }

        self.counters.total_sram_read_bytes = self
            .counters
            .total_sram_read_bytes
            .saturating_add(padded_bytes as u64);
        Ok(out)
    }

    /// DMA-store a tensor from H14G SRAM at `offset` back to Host BO (`AneHostBo`),
    /// enforcing `padded_bytes <= alloc_aligned_bytes`.
    pub fn dma_store_tensor(
        &mut self,
        offset: usize,
        alloc_aligned_bytes: usize,
        shape: TensorShape,
        dtype: DType,
    ) -> Result<Vec<f32>, SimError> {
        let padded_bytes = shape
            .ane_padded_bytes(dtype)
            .ok_or_else(|| SimError::ShapeMismatch("ane_padded_bytes overflow".to_string()))?;
        let out = self.read_tensor(offset, alloc_aligned_bytes, shape, dtype)?;
        self.counters.total_dma_out_bytes = self
            .counters
            .total_dma_out_bytes
            .saturating_add(padded_bytes as u64);
        Ok(out)
    }

    /// Touch & zero an op-local scratchpad span inside SRAM to enforce bounds & peak accounting.
    pub fn touch_scratch(&mut self, offset: usize, bytes: usize) -> Result<(), SimError> {
        if bytes == 0 {
            return Ok(());
        }
        let end = self.check_and_grow(offset, bytes)?;
        self.mem[offset..end].fill(0);
        self.counters.total_sram_write_bytes = self
            .counters
            .total_sram_write_bytes
            .saturating_add(bytes as u64);
        self.counters.total_sram_read_bytes = self
            .counters
            .total_sram_read_bytes
            .saturating_add(bytes as u64);
        Ok(())
    }

    /// Write raw `f32` values into an SRAM scratchpad slot (e.g. FP32 tile accumulator).
    pub fn write_scratch_f32(
        &mut self,
        offset: usize,
        alloc_aligned_bytes: usize,
        values: &[f32],
    ) -> Result<(), SimError> {
        let raw_bytes = values.len().saturating_mul(4);
        let aligned = align_up(raw_bytes, H14_SRAM_ALIGN_BYTES);
        Self::check_alloc_fit(offset, aligned, alloc_aligned_bytes)?;
        let end = self.check_and_grow(offset, aligned)?;
        self.mem[offset..end].fill(0);
        for (i, &v) in values.iter().enumerate() {
            let p = offset + i * 4;
            self.mem[p..p + 4].copy_from_slice(&v.to_le_bytes());
        }
        self.counters.total_sram_write_bytes = self
            .counters
            .total_sram_write_bytes
            .saturating_add(aligned as u64);
        Ok(())
    }

    /// Read raw `f32` values back from an SRAM scratchpad slot.
    pub fn read_scratch_f32(
        &mut self,
        offset: usize,
        alloc_aligned_bytes: usize,
        count: usize,
    ) -> Result<Vec<f32>, SimError> {
        let raw_bytes = count.saturating_mul(4);
        let aligned = align_up(raw_bytes, H14_SRAM_ALIGN_BYTES);
        Self::check_alloc_fit(offset, aligned, alloc_aligned_bytes)?;
        let end = self.check_read_span(offset, aligned)?;
        if end > self.mem.len() {
            self.mem.resize(end, 0);
        }
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let p = offset + i * 4;
            out.push(f32::from_le_bytes([
                self.mem[p],
                self.mem[p + 1],
                self.mem[p + 2],
                self.mem[p + 3],
            ]));
        }
        self.counters.total_sram_read_bytes = self
            .counters
            .total_sram_read_bytes
            .saturating_add(aligned as u64);
        Ok(out)
    }

    /// Write raw `i32` values into an SRAM scratchpad slot (exact INT8 K-split accumulator).
    pub fn write_scratch_i32(
        &mut self,
        offset: usize,
        alloc_aligned_bytes: usize,
        values: &[i32],
    ) -> Result<(), SimError> {
        let raw_bytes = values.len().saturating_mul(4);
        let aligned = align_up(raw_bytes, H14_SRAM_ALIGN_BYTES);
        Self::check_alloc_fit(offset, aligned, alloc_aligned_bytes)?;
        let end = self.check_and_grow(offset, aligned)?;
        self.mem[offset..end].fill(0);
        for (i, &v) in values.iter().enumerate() {
            let p = offset + i * 4;
            self.mem[p..p + 4].copy_from_slice(&v.to_le_bytes());
        }
        self.counters.total_sram_write_bytes = self
            .counters
            .total_sram_write_bytes
            .saturating_add(aligned as u64);
        Ok(())
    }

    /// Read raw `i32` values back from an SRAM scratchpad slot (exact INT8 K-split accumulator).
    pub fn read_scratch_i32(
        &mut self,
        offset: usize,
        alloc_aligned_bytes: usize,
        count: usize,
    ) -> Result<Vec<i32>, SimError> {
        let raw_bytes = count.saturating_mul(4);
        let aligned = align_up(raw_bytes, H14_SRAM_ALIGN_BYTES);
        Self::check_alloc_fit(offset, aligned, alloc_aligned_bytes)?;
        let end = self.check_read_span(offset, aligned)?;
        if end > self.mem.len() {
            self.mem.resize(end, 0);
        }
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let p = offset + i * 4;
            out.push(i32::from_le_bytes([
                self.mem[p],
                self.mem[p + 1],
                self.mem[p + 2],
                self.mem[p + 3],
            ]));
        }
        self.counters.total_sram_read_bytes = self
            .counters
            .total_sram_read_bytes
            .saturating_add(aligned as u64);
        Ok(out)
    }

    fn record_macs(&mut self, is_int8: bool, macs: u64) {
        if is_int8 {
            self.counters.int8_mac_ops = self.counters.int8_mac_ops.saturating_add(macs);
        } else {
            self.counters.fp16_mac_ops = self.counters.fp16_mac_ops.saturating_add(macs);
        }
    }

    fn record_int4_dequant_macs(&mut self, macs: u64) {
        self.counters.int4_dequant_mac_ops =
            self.counters.int4_dequant_mac_ops.saturating_add(macs);
    }

    fn record_elemwise(&mut self, ops: u64) {
        self.counters.elementwise_ops = self.counters.elementwise_ops.saturating_add(ops);
    }
}

fn pack_elems_into_sram(dst: &mut [u8], dtype: DType, src: &[f32]) {
    match dtype {
        DType::Fp16 => {
            for (i, &v) in src.iter().enumerate() {
                let bits = f32_to_f16_bits(v).to_le_bytes();
                dst[i * 2] = bits[0];
                dst[i * 2 + 1] = bits[1];
            }
        }
        DType::Fp32 => {
            for (i, &v) in src.iter().enumerate() {
                dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        DType::Int8 => {
            for (i, &v) in src.iter().enumerate() {
                dst[i] = (v.round().clamp(-128.0, 127.0) as i8) as u8;
            }
        }
        DType::Int4Sym => {
            let packed = pack_f32_slice_to_int4_le(src, false);
            dst[..packed.len()].copy_from_slice(&packed);
        }
        DType::UInt4Asym => {
            let packed = pack_f32_slice_to_int4_le(src, true);
            dst[..packed.len()].copy_from_slice(&packed);
        }
    }
}

fn unpack_elems_from_sram(src: &[u8], dtype: DType, dst: &mut [f32]) {
    match dtype {
        DType::Fp16 => {
            for (i, slot) in dst.iter_mut().enumerate() {
                let bits = u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]);
                *slot = f16_bits_to_f32(bits);
            }
        }
        DType::Fp32 => {
            for (i, slot) in dst.iter_mut().enumerate() {
                *slot = f32::from_le_bytes([
                    src[i * 4],
                    src[i * 4 + 1],
                    src[i * 4 + 2],
                    src[i * 4 + 3],
                ]);
            }
        }
        DType::Int8 => {
            for (i, slot) in dst.iter_mut().enumerate() {
                *slot = f32::from(src[i] as i8);
            }
        }
        DType::Int4Sym => {
            let unpacked = unpack_int4_le_to_f32(src, dst.len(), false).unwrap_or_default();
            dst[..unpacked.len()].copy_from_slice(&unpacked);
        }
        DType::UInt4Asym => {
            let unpacked = unpack_int4_le_to_f32(src, dst.len(), true).unwrap_or_default();
            dst[..unpacked.len()].copy_from_slice(&unpacked);
        }
    }
}

#[inline]
fn quantize_for_dtype(value: f32, dtype: DType) -> f32 {
    match dtype {
        DType::Fp16 => quantize_f32_to_f16(value),
        DType::Fp32 => value,
        DType::Int8 => value.round().clamp(-128.0, 127.0),
        DType::Int4Sym => value.round().clamp(-8.0, 7.0),
        DType::UInt4Asym => value.round().clamp(0.0, 15.0),
    }
}

// ============================================================================
// Main Bit-Accurate Tiled Execution Engine
// ============================================================================

/// Execute a validated [`H14Graph`] + [`TileSchedule`] on the explicit `32 MiB` H14G SRAM
/// scratchpad simulator using the default Apple M2 H14G roofline model.
pub fn simulate_scheduled_graph(
    graph: &H14Graph,
    schedule: &TileSchedule,
    inputs: &BTreeMap<TensorId, Vec<f32>>,
) -> Result<SimResult, SimError> {
    simulate_scheduled_graph_with_roofline(
        graph,
        schedule,
        inputs,
        &H14RooflineModel::m2_h14_default(),
    )
}

#[derive(Debug, Clone, Copy)]
struct TensorMeta {
    shape: TensorShape,
    dtype: DType,
    role: MemoryRole,
}

#[derive(Debug, Clone, Copy)]
struct TileSramBindings {
    tile_index: usize,
    m_range: TileRange,
    n_range: TileRange,
    k_range: TileRange,
    accumulate_partial: bool,
    src0: (usize, usize),
    src1: Option<(usize, usize)>,
    src2: Option<(usize, usize)>,
    dst: (usize, usize),
    scratch: Option<(usize, usize)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveAccumKind {
    MatMulF32,
    MatMulI32,
    QuantMatMulF32,
    FlashAttn {
        q_phys_offset: usize,
        q_aligned_bytes: usize,
        tile_bc: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ActiveKAccum {
    node_id: NodeId,
    m_range: TileRange,
    n_range: TileRange,
    next_k_start: usize,
    phys_sram_offset: usize,
    aligned_bytes: usize,
    kind: ActiveAccumKind,
}

fn checked_sim_numel(shape: TensorShape, ctx: &str) -> Result<usize, SimError> {
    if !shape.is_valid() {
        return Err(SimError::ShapeMismatch(format!(
            "{ctx}: invalid zero dimension in {:?}",
            shape.dims()
        )));
    }
    let numel = shape
        .numel()
        .ok_or_else(|| SimError::ShapeMismatch(format!("{ctx}: tensor numel overflow")))?;
    if numel > H14_SIM_MAX_TENSOR_ELEMENTS {
        return Err(SimError::ShapeMismatch(format!(
            "{ctx}: tensor numel {numel} exceeds simulator cap {H14_SIM_MAX_TENSOR_ELEMENTS}"
        )));
    }
    Ok(numel)
}

fn checked_sim_elem_count(count: usize, ctx: &str) -> Result<usize, SimError> {
    if count == 0 || count > H14_SIM_MAX_TENSOR_ELEMENTS {
        return Err(SimError::ShapeMismatch(format!(
            "{ctx}: element count {count} outside 1..={H14_SIM_MAX_TENSOR_ELEMENTS}"
        )));
    }
    Ok(count)
}

fn checked_tile_range(
    start: usize,
    len: usize,
    limit: usize,
    tile_index: usize,
    axis_label: &str,
) -> Result<usize, SimError> {
    if len == 0 {
        return Err(SimError::ShapeMismatch(format!(
            "tile {tile_index} has zero {axis_label} length"
        )));
    }
    let end = start.checked_add(len).ok_or_else(|| {
        SimError::ShapeMismatch(format!("tile {tile_index} {axis_label} range overflow"))
    })?;
    if end > limit {
        return Err(SimError::ShapeMismatch(format!(
            "tile {tile_index} {axis_label} range {start}..{end} exceeds extent {limit}"
        )));
    }
    Ok(end)
}

struct MatMulTileDims {
    batch: usize,
    m: usize,
    n: usize,
    k: usize,
}

fn matmul_dims_from_meta(
    op: &MatMulConv1x1Op,
    inp_shape: TensorShape,
    wt_shape: TensorShape,
    out_shape: TensorShape,
) -> Result<MatMulTileDims, SimError> {
    match op.form {
        MatMulForm::Conv1x1 => Ok(MatMulTileDims {
            batch: inp_shape.n,
            m: inp_shape
                .h
                .checked_mul(inp_shape.w)
                .ok_or_else(|| SimError::ShapeMismatch("conv1x1 spatial overflow".to_string()))?,
            n: wt_shape.n,
            k: inp_shape.c,
        }),
        MatMulForm::MatMul => Ok(MatMulTileDims {
            batch: inp_shape
                .n
                .checked_mul(inp_shape.c)
                .ok_or_else(|| SimError::ShapeMismatch("matmul batch overflow".to_string()))?,
            m: inp_shape.h,
            n: out_shape.w,
            k: inp_shape.w,
        }),
    }
}

fn graph_tensor_meta_map(graph: &H14Graph) -> BTreeMap<TensorId, TensorMeta> {
    graph
        .tensors
        .iter()
        .map(|t| {
            (
                t.id,
                TensorMeta {
                    shape: t.shape,
                    dtype: t.dtype,
                    role: t.role,
                },
            )
        })
        .collect()
}

fn unpack_hwx_weight_blob(blob: &HwxWeightBlob) -> Result<Vec<f32>, SimError> {
    let n = blob.elem_count as usize;
    let expected_bytes = blob
        .dtype
        .storage_bytes_for_elems(n)
        .ok_or_else(|| SimError::ShapeMismatch("HWX weight byte length overflow".to_string()))?;
    if blob.data.len() != expected_bytes {
        return Err(SimError::ShapeMismatch(format!(
            "HWX weight blob for TensorId({}) has {} B, expected {expected_bytes} B",
            blob.tensor_id.0,
            blob.data.len()
        )));
    }
    let mut out = Vec::with_capacity(n);
    match blob.dtype {
        DType::Fp16 => {
            for chunk in blob.data.as_chunks::<2>().0 {
                out.push(f16_bits_to_f32(u16::from_le_bytes(*chunk)));
            }
        }
        DType::Fp32 => {
            for chunk in blob.data.as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(*chunk));
            }
        }
        DType::Int8 => {
            for &b in &blob.data {
                out.push(f32::from(b as i8));
            }
        }
        DType::Int4Sym => {
            return Ok(unpack_int4_le_to_f32(&blob.data, n, false)?);
        }
        DType::UInt4Asym => {
            return Ok(unpack_int4_le_to_f32(&blob.data, n, true)?);
        }
    }
    Ok(out)
}

fn build_sim_metrics(
    sram: &H14SramModel,
    measured_peak_sram: usize,
    tile_count: usize,
    op_executions: usize,
    roofline_model: &H14RooflineModel,
) -> Result<SimMetrics, SimError> {
    if measured_peak_sram > H14_SIM_SRAM_BYTES {
        return Err(SimError::SramOutOfBounds {
            offset: 0,
            len: measured_peak_sram,
            capacity: H14_SIM_SRAM_BYTES,
        });
    }
    let counters = sram.counters();
    let total_dma_bytes = counters
        .total_dma_in_bytes
        .saturating_add(counters.total_dma_out_bytes);
    let total_flops = counters
        .fp16_mac_ops
        .saturating_mul(2)
        .saturating_add(counters.int4_dequant_mac_ops.saturating_mul(2))
        .saturating_add(counters.int8_mac_ops.saturating_mul(2))
        .saturating_add(counters.elementwise_ops);
    let roofline = roofline_model.evaluate(&counters);

    Ok(SimMetrics {
        peak_sram_bytes: measured_peak_sram,
        sram_capacity_bytes: H14_SIM_SRAM_BYTES,
        sram_utilization_pct: ((measured_peak_sram as f64) / (H14_SIM_SRAM_BYTES as f64) * 100.0)
            as f32,
        total_dma_in_bytes: counters.total_dma_in_bytes,
        total_dma_out_bytes: counters.total_dma_out_bytes,
        total_dma_bytes,
        total_sram_read_bytes: counters.total_sram_read_bytes,
        total_sram_write_bytes: counters.total_sram_write_bytes,
        fp16_mac_ops: counters.fp16_mac_ops,
        int8_mac_ops: counters.int8_mac_ops,
        int4_dequant_mac_ops: counters.int4_dequant_mac_ops,
        elementwise_ops: counters.elementwise_ops,
        total_flops,
        tile_count,
        op_executions,
        agx_gpu_vram_bytes: 0,
        roofline,
    })
}

/// Execute a decoded, CRC-verified [`DecodedHwx`] binary directly on the `32 MiB` SRAM simulator
/// using `decoded.task_descriptors`, `decoded.tiles`, and `decoded.sram_plan` (without calling
/// `reconstruct_graph()` or re-running `schedule_graph()`).
pub fn simulate_hwx(
    decoded: &DecodedHwx,
    inputs: &BTreeMap<TensorId, Vec<f32>>,
    scheduler_cfg: &SchedulerConfig,
) -> Result<SimResult, SimError> {
    simulate_hwx_with_roofline(
        decoded,
        inputs,
        scheduler_cfg,
        &H14RooflineModel::m2_h14_default(),
    )
}

/// Execute a decoded [`DecodedHwx`] binary directly on [`H14SramModel`] with a custom roofline model.
pub fn simulate_hwx_with_roofline(
    decoded: &DecodedHwx,
    inputs: &BTreeMap<TensorId, Vec<f32>>,
    scheduler_cfg: &SchedulerConfig,
    roofline_model: &H14RooflineModel,
) -> Result<SimResult, SimError> {
    if decoded.header.agx_gpu_vram_bytes != 0 {
        return Err(SimError::ForbiddenAgxGpuVram {
            bytes: decoded.header.agx_gpu_vram_bytes as usize,
        });
    }
    if !decoded.fits_within_32mib_zero_vram() {
        return Err(SimError::SramOutOfBounds {
            offset: 0,
            len: decoded.header.peak_sram_bytes as usize,
            capacity: H14_SIM_SRAM_BYTES,
        });
    }
    if decoded.tiles.is_empty() || decoded.task_descriptors.is_empty() {
        return Err(SimError::UnsupportedSchedule(
            "decoded HWX has empty tiles or task_descriptors".to_string(),
        ));
    }

    let align_bytes = (decoded.text_properties.sram_align_bytes as usize).max(H14_SRAM_ALIGN_BYTES);
    let budget = (decoded.text_properties.sram_budget_bytes as usize)
        .min(scheduler_cfg.sram_budget_bytes)
        .min(H14_SIM_SRAM_BYTES);
    if (decoded.header.peak_sram_bytes as usize) > budget {
        return Err(SimError::SramOutOfBounds {
            offset: 0,
            len: decoded.header.peak_sram_bytes as usize,
            capacity: budget,
        });
    }

    let pingpong =
        (decoded.text_properties.property_flags & PROP_FLAG_DOUBLE_BUFFER_PINGPONG) != 0;
    let per_tile_cap = if pingpong {
        ((budget / 2) / align_bytes) * align_bytes
    } else {
        budget
    };
    if per_tile_cap == 0 {
        return Err(SimError::SramOutOfBounds {
            offset: 0,
            len: align_bytes,
            capacity: budget,
        });
    }

    // Verify decoded Section 7 SRAM plan directly via zero-allocation O(N log N) sweep-line.
    let plan_spans: Vec<SramSpanRecord> = decoded
        .sram_plan
        .allocations
        .iter()
        .map(|r| SramSpanRecord {
            buffer_id: r.buffer_id,
            sram_offset: r.sram_offset as usize,
            raw_bytes: r.raw_bytes as usize,
            aligned_bytes: r.aligned_bytes as usize,
            start_step: r.start_step as usize,
            end_step: r.end_step as usize,
            physical_slot_id: r.physical_slot_id,
            aliased_from: r.aliased_from,
        })
        .collect();
    verify_sram_span_records(&plan_spans, per_tile_cap.min(H14_SIM_SRAM_BYTES), align_bytes)?;

    // Build tensor metadata, O(log T) lookup index, and Host BO from Section 1 & Section 5,
    // enforcing strict per-tensor and cumulative host-BO caps against untrusted shape OOM bombs.
    let mut tensor_map: BTreeMap<TensorId, &HwxTensorRecord> = BTreeMap::new();
    let mut meta_map: BTreeMap<TensorId, TensorMeta> = BTreeMap::new();
    let mut host_bo: BTreeMap<TensorId, Vec<f32>> = BTreeMap::new();
    let mut cumulative_host_f32_bytes = 0usize;
    for tr in &decoded.generic.tensors {
        if tensor_map.insert(tr.tensor_id, tr).is_some() {
            return Err(SimError::UnsupportedSchedule(format!(
                "duplicate TensorId({}) in decoded HWX Generic section",
                tr.tensor_id.0
            )));
        }
        let expected = checked_sim_numel(tr.shape, "HWX tensor")?;
        let f32_bytes = expected
            .checked_mul(4)
            .ok_or_else(|| SimError::ShapeMismatch("HWX tensor host f32 byte overflow".to_string()))?;
        cumulative_host_f32_bytes = cumulative_host_f32_bytes
            .checked_add(f32_bytes)
            .ok_or_else(|| SimError::ShapeMismatch("HWX cumulative host BO overflow".to_string()))?;
        if cumulative_host_f32_bytes > H14_SIM_MAX_TOTAL_HOST_BO_BYTES {
            return Err(SimError::ShapeMismatch(format!(
                "HWX cumulative host BO {cumulative_host_f32_bytes} B exceeds cap {H14_SIM_MAX_TOTAL_HOST_BO_BYTES} B"
            )));
        }
        let expected_bo = tr
            .shape
            .host_bo_bytes(tr.dtype)
            .ok_or_else(|| SimError::ShapeMismatch("HWX tensor host_bo_bytes overflow".to_string()))?
            as u64;
        if tr.host_bo_bytes != expected_bo {
            return Err(SimError::ShapeMismatch(format!(
                "HWX TensorId({}) host_bo_bytes={} != expected {expected_bo}",
                tr.tensor_id.0, tr.host_bo_bytes
            )));
        }
        meta_map.insert(
            tr.tensor_id,
            TensorMeta {
                shape: tr.shape,
                dtype: tr.dtype,
                role: tr.role,
            },
        );
        if let Some(provided) = inputs.get(&tr.tensor_id) {
            if provided.len() != expected {
                return Err(SimError::ShapeMismatch(format!(
                    "HWX input TensorId({}) expects {expected} elems, got {}",
                    tr.tensor_id.0,
                    provided.len()
                )));
            }
            host_bo.insert(tr.tensor_id, provided.clone());
        } else if let Some(w_idx) = tr.weight_index {
            let ws = decoded.weights.as_ref().ok_or_else(|| {
                SimError::UnsupportedSchedule(format!(
                    "HWX tensor {} references weight_index={w_idx} but Section 5 is absent",
                    tr.tensor_id.0
                ))
            })?;
            let blob = ws.weights.get(w_idx as usize).ok_or_else(|| {
                SimError::UnsupportedSchedule(format!("HWX weight_index={w_idx} out of range"))
            })?;
            let unpacked = unpack_hwx_weight_blob(blob)?;
            if unpacked.len() != expected {
                return Err(SimError::ShapeMismatch(format!(
                    "HWX weight TensorId({}) expects {expected} elems, got {}",
                    tr.tensor_id.0,
                    unpacked.len()
                )));
            }
            host_bo.insert(tr.tensor_id, unpacked);
        }
    }
    for &inp_id in &decoded.generic.inputs {
        if !host_bo.contains_key(&inp_id) {
            return Err(SimError::MissingTensorData(inp_id));
        }
    }

    let strategy = decoded.tile_strategy();
    for td in &decoded.task_descriptors {
        td.validate()?;
        let _ = td_operand_sram_spans_with_map(td, &tensor_map, strategy, align_bytes)?;
    }

    let mut sram = H14SramModel::new(budget)?;
    let mut op_executions = 0usize;

    let outputs = match strategy {
        TileStrategy::Untiled => {
            let tile_rec = &decoded.tiles[0];
            sram.set_bank_window(tile_rec.sram_bank_base_offset as usize, per_tile_cap)?;
            let first = tile_rec.first_td_index as usize;
            let count = tile_rec.td_count as usize;
            let tds = decoded
                .task_descriptors
                .get(first..first + count)
                .ok_or_else(|| {
                    SimError::UnsupportedSchedule("HWX tile TD slice out of range".to_string())
                })?;
            execute_hwx_island_tds(
                &decoded.generic.outputs,
                &tensor_map,
                strategy,
                align_bytes,
                tile_rec.tile_index,
                tds,
                &meta_map,
                &host_bo,
                &mut sram,
                &mut op_executions,
            )?
        }
        TileStrategy::FusedSpatial(axis) => {
            let mut full_outputs: BTreeMap<TensorId, Vec<f32>> = BTreeMap::new();
            for &out_id in &decoded.generic.outputs {
                let out_shape = meta_map
                    .get(&out_id)
                    .ok_or(SimError::MissingTensorData(out_id))?
                    .shape;
                let numel = checked_sim_numel(out_shape, "HWX FusedSpatial output")?;
                full_outputs.insert(out_id, vec![0.0f32; numel]);
            }

            for tile_rec in &decoded.tiles {
                sram.set_bank_window(tile_rec.sram_bank_base_offset as usize, per_tile_cap)?;
                let first = tile_rec.first_td_index as usize;
                let count = tile_rec.td_count as usize;
                let tds = decoded
                    .task_descriptors
                    .get(first..first + count)
                    .ok_or_else(|| {
                        SimError::UnsupportedSchedule("HWX tile TD slice out of range".to_string())
                    })?;

                let mut tile_meta = BTreeMap::new();
                let mut tile_bo = BTreeMap::new();
                for (&tid, &m) in &meta_map {
                    if m.role == MemoryRole::Weight {
                        tile_meta.insert(tid, m);
                        if let Some(full) = host_bo.get(&tid) {
                            tile_bo.insert(tid, full.clone());
                        }
                    } else {
                        let _ = checked_tile_range(
                            tile_rec.m_start as usize,
                            tile_rec.m_len as usize,
                            m.shape.dim(axis),
                            tile_rec.tile_index as usize,
                            "fused_spatial_m",
                        )?;
                        tile_meta.insert(
                            tid,
                            TensorMeta {
                                shape: m.shape.with_dim(axis, tile_rec.m_len as usize),
                                dtype: m.dtype,
                                role: m.role,
                            },
                        );
                        if let Some(full) = host_bo.get(&tid) {
                            tile_bo.insert(
                                tid,
                                slice_tensor_along_axis(
                                    m.shape,
                                    full,
                                    axis,
                                    tile_rec.m_start as usize,
                                    tile_rec.m_len as usize,
                                )?,
                            );
                        }
                    }
                }

                let tile_out = execute_hwx_island_tds(
                    &decoded.generic.outputs,
                    &tensor_map,
                    strategy,
                    align_bytes,
                    tile_rec.tile_index,
                    tds,
                    &tile_meta,
                    &tile_bo,
                    &mut sram,
                    &mut op_executions,
                )?;
                for &out_id in &decoded.generic.outputs {
                    let full_shape = meta_map[&out_id].shape;
                    let tile_shape = full_shape.with_dim(axis, tile_rec.m_len as usize);
                    let dst = full_outputs
                        .get_mut(&out_id)
                        .ok_or(SimError::MissingTensorData(out_id))?;
                    scatter_tensor_along_axis(
                        full_shape,
                        dst,
                        axis,
                        tile_rec.m_start as usize,
                        tile_shape,
                        &tile_out[&out_id],
                    )?;
                }
            }
            full_outputs
        }
        TileStrategy::PerOp3d => {
            let mut active_k_accum: Option<ActiveKAccum> = None;
            for tile_rec in &decoded.tiles {
                sram.set_bank_window(tile_rec.sram_bank_base_offset as usize, per_tile_cap)?;
                if tile_rec.td_count != 1 {
                    return Err(SimError::UnsupportedSchedule(format!(
                        "PerOp3d HWX tile {} expected td_count=1, got {}",
                        tile_rec.tile_index, tile_rec.td_count
                    )));
                }
                let td = decoded
                    .task_descriptors
                    .get(tile_rec.first_td_index as usize)
                    .ok_or_else(|| {
                        SimError::UnsupportedSchedule("HWX PerOp3d TD index out of range".to_string())
                    })?;
                if td.tile_index != tile_rec.tile_index {
                    return Err(SimError::UnsupportedSchedule(format!(
                        "HWX TD {} tile_index={} mismatches tile record {}",
                        td.td_index, td.tile_index, tile_rec.tile_index
                    )));
                }
                let (s0_span, s1_span, s2_span, dst_span) = td_operand_sram_spans_with_map(
                    td,
                    &tensor_map,
                    TileStrategy::PerOp3d,
                    align_bytes,
                )?;
                let op = td.to_h14_op()?;
                let td_accum_partial = match td.opcode {
                    OpOpcode::MatMulConv1x1 => (td.subop_flags & (1 << 4)) != 0,
                    OpOpcode::QuantizedMatMul => (td.subop_flags & (1 << 6)) != 0,
                    OpOpcode::FlashAttention => (td.subop_flags & (1 << 3)) == 0,
                    _ => false,
                };
                if td_accum_partial != tile_rec.accumulate_partial {
                    return Err(SimError::UnsupportedSchedule(format!(
                        "HWX TD {} accumulate_partial={} mismatches tile record {}",
                        td.td_index, td_accum_partial, tile_rec.accumulate_partial
                    )));
                }
                match op {
                    H14Op::MatMulConv1x1(ref mm) => {
                        let is_last_k = u64::from(td.tile_k_start) + u64::from(td.tile_k_len)
                            == u64::from(td.aux_k_or_stride);
                        if !is_last_k && mm.bias.is_some() {
                            return Err(SimError::UnsupportedSchedule(format!(
                                "HWX MatMul TD {} sets has_bias on non-last K-tile",
                                td.td_index
                            )));
                        }
                    }
                    H14Op::FlashAttention(_) => {
                        let is_first_kv = (td.subop_flags & (1 << 3)) != 0;
                        let is_last_kv = (td.subop_flags & (1 << 4)) != 0;
                        let range_is_first = td.tile_k_start == 0;
                        let range_is_last = u64::from(td.tile_k_start) + u64::from(td.tile_k_len)
                            == u64::from(td.aux_k_or_stride);
                        if is_first_kv != range_is_first || is_last_kv != range_is_last {
                            return Err(SimError::UnsupportedSchedule(format!(
                                "HWX FlashAttention TD {} KV-flag mismatch (first={is_first_kv}/{range_is_first}, last={is_last_kv}/{range_is_last})",
                                td.td_index
                            )));
                        }
                    }
                    H14Op::QuantizedMatMul(_) => {
                        let is_last_k = (td.subop_flags & (1 << 7)) != 0;
                        let range_is_last = u64::from(td.tile_k_start) + u64::from(td.tile_k_len)
                            == u64::from(td.aux_k_or_stride);
                        if is_last_k != range_is_last {
                            return Err(SimError::UnsupportedSchedule(format!(
                                "HWX QuantizedMatMul TD {} is_last_k flag mismatch ({is_last_k}/{range_is_last})",
                                td.td_index
                            )));
                        }
                    }
                    _ => {}
                }
                let bindings = TileSramBindings {
                    tile_index: tile_rec.tile_index as usize,
                    m_range: TileRange::new(td.tile_m_start as usize, td.tile_m_len as usize),
                    n_range: TileRange::new(td.tile_n_start as usize, td.tile_n_len as usize),
                    k_range: TileRange::new(td.tile_k_start as usize, td.tile_k_len as usize),
                    accumulate_partial: td_accum_partial,
                    src0: (td.src0_sram_offset as usize, s0_span as usize),
                    src1: s1_span.map(|len| (td.src1_sram_offset as usize, len as usize)),
                    src2: s2_span.map(|len| (td.src2_sram_offset as usize, len as usize)),
                    dst: (td.dst_sram_offset as usize, dst_span as usize),
                    scratch: (td.scratch_sram_bytes > 0)
                        .then_some((td.scratch_sram_offset as usize, td.scratch_sram_bytes as usize)),
                };
                execute_per_op_with_bindings(
                    &meta_map,
                    NodeId(td.node_id),
                    &op,
                    &bindings,
                    &mut host_bo,
                    &mut active_k_accum,
                    &mut sram,
                )?;
                op_executions += 1;
            }
            if active_k_accum.is_some() {
                return Err(SimError::UnsupportedSchedule(
                    "HWX PerOp3d schedule ended with unfinished K-split accumulator".to_string(),
                ));
            }
            let mut outs = BTreeMap::new();
            for &out_id in &decoded.generic.outputs {
                let vals = host_bo
                    .get(&out_id)
                    .cloned()
                    .ok_or(SimError::MissingTensorData(out_id))?;
                outs.insert(out_id, vals);
            }
            outs
        }
    };

    sram.clear_bank_window();
    let measured_peak_sram = sram
        .peak_sram_bytes()
        .max(decoded.header.peak_sram_bytes as usize);
    let metrics = build_sim_metrics(
        &sram,
        measured_peak_sram,
        decoded.tiles.len(),
        op_executions,
        roofline_model,
    )?;

    Ok(SimResult { outputs, metrics })
}

#[allow(clippy::too_many_arguments)]
fn execute_hwx_island_tds(
    graph_outputs: &[TensorId],
    tensor_map: &BTreeMap<TensorId, &HwxTensorRecord>,
    strategy: TileStrategy,
    align_bytes: usize,
    tile_index: u32,
    tds: &[H14TaskDescriptor],
    meta_map: &BTreeMap<TensorId, TensorMeta>,
    host_bo: &BTreeMap<TensorId, Vec<f32>>,
    sram: &mut H14SramModel,
    op_executions: &mut usize,
) -> Result<BTreeMap<TensorId, Vec<f32>>, SimError> {
    let mut loaded_this_tile: BTreeSet<TensorId> = BTreeSet::new();
    let mut output_sram_loc: BTreeMap<TensorId, (usize, usize)> = BTreeMap::new();

    for td in tds {
        if td.tile_index != tile_index {
            return Err(SimError::UnsupportedSchedule(format!(
                "HWX TD {} tile_index={} mismatches tile {}",
                td.td_index, td.tile_index, tile_index
            )));
        }
        let (s0_span, s1_span, s2_span, dst_span) =
            td_operand_sram_spans_with_map(td, tensor_map, strategy, align_bytes)?;
        let op = td.to_h14_op()?;

        // DMA-load any GraphInput / Weight operand referenced by this TD once per tile at the
        // exact TD SRAM offset so any TD offset aliasing bug corrupts SRAM identically to hardware.
        for (raw_tid, off, span_opt) in [
            (td.src0_tensor_id, td.src0_sram_offset, Some(s0_span)),
            (td.src1_tensor_id, td.src1_sram_offset, s1_span),
            (td.src2_tensor_id, td.src2_sram_offset, s2_span),
        ] {
            if raw_tid == HWX_NO_ID {
                continue;
            }
            let tid = TensorId(raw_tid);
            let meta = meta_map.get(&tid).ok_or(SimError::MissingTensorData(tid))?;
            if matches!(meta.role, MemoryRole::GraphInput | MemoryRole::Weight)
                && loaded_this_tile.insert(tid)
            {
                let span = span_opt.ok_or(SimError::MissingAllocation {
                    tile_index: tile_index as usize,
                    tensor_id: tid,
                })?;
                let data = host_bo.get(&tid).ok_or(SimError::MissingTensorData(tid))?;
                sram.dma_load_tensor(off as usize, span as usize, meta.shape, meta.dtype, data)?;
            }
        }

        if td.scratch_sram_bytes > 0 {
            sram.touch_scratch(td.scratch_sram_offset as usize, td.scratch_sram_bytes as usize)?;
        }

        let td_bindings = IslandOpSpans {
            src0: (td.src0_sram_offset as usize, s0_span as usize),
            src1: s1_span.map(|len| (td.src1_sram_offset as usize, len as usize)),
            src2: s2_span.map(|len| (td.src2_sram_offset as usize, len as usize)),
            dst: (td.dst_sram_offset as usize, dst_span as usize),
            scratch: (td.scratch_sram_bytes > 0)
                .then_some((td.scratch_sram_offset as usize, td.scratch_sram_bytes as usize)),
        };
        execute_node_in_sram_with_spans(meta_map, &op, td_bindings, tile_index as usize, sram)?;
        output_sram_loc.insert(
            TensorId(td.dst_tensor_id),
            (td.dst_sram_offset as usize, dst_span as usize),
        );
        *op_executions += 1;
    }

    let mut outputs = BTreeMap::new();
    for &out_id in graph_outputs {
        let meta = meta_map
            .get(&out_id)
            .ok_or(SimError::MissingTensorData(out_id))?;
        let &(out_off, out_span) =
            output_sram_loc
                .get(&out_id)
                .ok_or(SimError::MissingAllocation {
                    tile_index: tile_index as usize,
                    tensor_id: out_id,
                })?;
        let vals = sram.dma_store_tensor(out_off, out_span, meta.shape, meta.dtype)?;
        outputs.insert(out_id, vals);
    }
    Ok(outputs)
}

#[derive(Debug, Clone, Copy)]
struct IslandOpSpans {
    src0: (usize, usize),
    src1: Option<(usize, usize)>,
    src2: Option<(usize, usize)>,
    dst: (usize, usize),
    scratch: Option<(usize, usize)>,
}

/// Execute a validated [`H14Graph`] + [`TileSchedule`] with a custom [`H14RooflineModel`].
pub fn simulate_scheduled_graph_with_roofline(
    graph: &H14Graph,
    schedule: &TileSchedule,
    inputs: &BTreeMap<TensorId, Vec<f32>>,
    roofline_model: &H14RooflineModel,
) -> Result<SimResult, SimError> {
    let summary = graph.validate()?;
    schedule.verify_invariants()?;
    if summary.agx_gpu_vram_bytes != 0 || schedule.report.agx_gpu_vram_bytes != 0 {
        return Err(SimError::ForbiddenAgxGpuVram {
            bytes: summary
                .agx_gpu_vram_bytes
                .max(schedule.report.agx_gpu_vram_bytes),
        });
    }

    // Populate Host BO store (AneHostBo: 16 KiB-aligned host RAM, 0 B AGX GPU VRAM),
    // enforcing strict per-tensor and cumulative host-BO caps.
    let mut host_bo: BTreeMap<TensorId, Vec<f32>> = BTreeMap::new();
    let mut cumulative_host_f32_bytes = 0usize;
    for t in &graph.tensors {
        let expected = checked_sim_numel(t.shape, "graph tensor")?;
        let f32_bytes = expected
            .checked_mul(4)
            .ok_or_else(|| SimError::ShapeMismatch("graph host f32 byte overflow".to_string()))?;
        cumulative_host_f32_bytes = cumulative_host_f32_bytes
            .checked_add(f32_bytes)
            .ok_or_else(|| SimError::ShapeMismatch("graph cumulative host BO overflow".to_string()))?;
        if cumulative_host_f32_bytes > H14_SIM_MAX_TOTAL_HOST_BO_BYTES {
            return Err(SimError::ShapeMismatch(format!(
                "graph cumulative host BO {cumulative_host_f32_bytes} B exceeds cap {H14_SIM_MAX_TOTAL_HOST_BO_BYTES} B"
            )));
        }
        if let Some(provided) = inputs.get(&t.id) {
            if provided.len() != expected {
                return Err(SimError::ShapeMismatch(format!(
                    "input `{}` expects {expected} elems, got {}",
                    t.name,
                    provided.len()
                )));
            }
            host_bo.insert(t.id, provided.clone());
        } else if let Some(ref cdata) = t.const_data_f32 {
            host_bo.insert(t.id, cdata.clone());
        }
    }
    for &inp_id in &graph.inputs {
        if !host_bo.contains_key(&inp_id) {
            return Err(SimError::MissingTensorData(inp_id));
        }
    }

    let sram_cap = schedule.config.sram_budget_bytes.min(H14_SIM_SRAM_BYTES);
    let per_tile_cap = schedule.config.per_tile_sram_budget();
    let mut sram = H14SramModel::new(sram_cap)?;
    let mut op_executions = 0usize;

    let outputs = match schedule.strategy {
        TileStrategy::Untiled => {
            let tile = schedule
                .tiles
                .first()
                .ok_or_else(|| SimError::UnsupportedSchedule("empty schedule".to_string()))?;
            sram.set_bank_window(tile.sram_bank_base_offset, per_tile_cap)?;
            execute_untiled_island(graph, tile, &host_bo, &mut sram, &mut op_executions)?
        }
        TileStrategy::FusedSpatial(axis) => execute_fused_spatial_tiled(
            graph,
            schedule,
            axis,
            per_tile_cap,
            &host_bo,
            &mut sram,
            &mut op_executions,
        )?,
        TileStrategy::PerOp3d => execute_per_op_tiled(
            graph,
            schedule,
            per_tile_cap,
            &mut host_bo,
            &mut sram,
            &mut op_executions,
        )?,
    };

    sram.clear_bank_window();
    // Bank-offset PingPong tiles physically address Bank 0 and Bank 1 inside H14SramModel,
    // so sram.peak_sram_bytes() already captures the true multi-bank physical high-water mark.
    let measured_peak_sram = sram.peak_sram_bytes().max(schedule.report.peak_sram_bytes);
    let metrics = build_sim_metrics(
        &sram,
        measured_peak_sram,
        schedule.tiles.len(),
        op_executions,
        roofline_model,
    )?;

    Ok(SimResult { outputs, metrics })
}

fn tile_phys_offset(tile: &ScheduledTile, alloc: &SramAllocation) -> Result<usize, SimError> {
    tile.physical_sram_offset(alloc.sram_offset)
        .ok_or(SimError::SramOutOfBounds {
            offset: tile.sram_bank_base_offset,
            len: alloc.sram_offset,
            capacity: H14_SIM_SRAM_BYTES,
        })
}

// ============================================================================
// Mode 1: Untiled Single-Island SRAM Execution (With Dynamic Lifetime Reuse)
// ============================================================================

fn execute_untiled_island(
    graph: &H14Graph,
    tile: &ScheduledTile,
    host_bo: &BTreeMap<TensorId, Vec<f32>>,
    sram: &mut H14SramModel,
    op_executions: &mut usize,
) -> Result<BTreeMap<TensorId, Vec<f32>>, SimError> {
    verify_sram_allocations(
        &tile.sram_allocations,
        tile.peak_sram_bytes,
        H14_SRAM_ALIGN_BYTES,
    )?;

    let meta_map = graph_tensor_meta_map(graph);
    let alloc_by_tensor: BTreeMap<TensorId, &SramAllocation> = tile
        .sram_allocations
        .iter()
        .filter_map(|a| a.tensor_id.map(|tid| (tid, a)))
        .collect();

    for (step, node) in graph.nodes.iter().enumerate() {
        // 1. DMA-load any GraphInput or Weight born at `step` into its exact physical SRAM offset.
        for alloc in &tile.sram_allocations {
            if alloc.start_step != step {
                continue;
            }
            if !matches!(alloc.kind, BufferKind::GraphInput | BufferKind::Weight) {
                continue;
            }
            let Some(tid) = alloc.tensor_id else {
                continue;
            };
            let desc = graph.require_tensor(tid)?;
            let data = host_bo
                .get(&tid)
                .ok_or(SimError::MissingTensorData(tid))?;
            let phys_off = tile_phys_offset(tile, alloc)?;
            sram.dma_load_tensor(phys_off, alloc.aligned_bytes, desc.shape, desc.dtype, data)?;
        }

        // 2. Touch op-local scratchpad span if allocated for this node.
        let scratch_span = if let Some(scratch) = tile
            .sram_allocations
            .iter()
            .find(|a| a.kind == BufferKind::OpScratch && a.owner_node == Some(node.id))
        {
            let phys_off = tile_phys_offset(tile, scratch)?;
            sram.touch_scratch(phys_off, scratch.aligned_bytes)?;
            Some((phys_off, scratch.aligned_bytes))
        } else {
            None
        };

        // 3. Execute op reading operands strictly from H14 SRAM and writing output to H14 SRAM.
        let require_span = |tid: TensorId| -> Result<(usize, usize), SimError> {
            let alloc = alloc_by_tensor
                .get(&tid)
                .copied()
                .ok_or(SimError::MissingAllocation {
                    tile_index: tile.tile_index,
                    tensor_id: tid,
                })?;
            Ok((tile_phys_offset(tile, alloc)?, alloc.aligned_bytes))
        };
        let spans = match &node.op {
            H14Op::MatMulConv1x1(m) => IslandOpSpans {
                src0: require_span(m.input)?,
                src1: Some(require_span(m.weight)?),
                src2: match m.bias {
                    Some(bid) => Some(require_span(bid)?),
                    None => None,
                },
                dst: require_span(m.output)?,
                scratch: scratch_span,
            },
            H14Op::LayerNorm(ln) => IslandOpSpans {
                src0: require_span(ln.input)?,
                src1: match ln.gamma {
                    Some(gid) => Some(require_span(gid)?),
                    None => None,
                },
                src2: match ln.beta {
                    Some(bid) => Some(require_span(bid)?),
                    None => None,
                },
                dst: require_span(ln.output)?,
                scratch: scratch_span,
            },
            H14Op::Activation(act) => IslandOpSpans {
                src0: require_span(act.input)?,
                src1: None,
                src2: None,
                dst: require_span(act.output)?,
                scratch: scratch_span,
            },
            H14Op::Softmax(sm) => IslandOpSpans {
                src0: require_span(sm.input)?,
                src1: None,
                src2: None,
                dst: require_span(sm.output)?,
                scratch: scratch_span,
            },
            H14Op::ResidualAdd(add) => IslandOpSpans {
                src0: require_span(add.lhs)?,
                src1: Some(require_span(add.rhs)?),
                src2: None,
                dst: require_span(add.output)?,
                scratch: scratch_span,
            },
            H14Op::DepthwiseConv1d(dw) => IslandOpSpans {
                src0: require_span(dw.input)?,
                src1: Some(require_span(dw.weight)?),
                src2: match dw.bias {
                    Some(bid) => Some(require_span(bid)?),
                    None => None,
                },
                dst: require_span(dw.output)?,
                scratch: scratch_span,
            },
            H14Op::FlashAttention(fa) => IslandOpSpans {
                src0: require_span(fa.q)?,
                src1: Some(require_span(fa.k)?),
                src2: Some(require_span(fa.v)?),
                dst: require_span(fa.output)?,
                scratch: scratch_span,
            },
            H14Op::QuantizedMatMul(qm) => IslandOpSpans {
                src0: require_span(qm.input)?,
                src1: Some(require_span(qm.weight_q4)?),
                src2: Some(require_span(qm.scale_zero)?),
                dst: require_span(qm.output)?,
                scratch: scratch_span,
            },
        };
        execute_node_in_sram_with_spans(&meta_map, &node.op, spans, tile.tile_index, sram)?;
        *op_executions += 1;
    }

    // 4. DMA-store every graph output from its static physical SRAM offset back to Host BO.
    let mut outputs = BTreeMap::new();
    for &out_id in &graph.outputs {
        let desc = graph.require_tensor(out_id)?;
        let alloc = alloc_by_tensor
            .get(&out_id)
            .ok_or(SimError::MissingAllocation {
                tile_index: tile.tile_index,
                tensor_id: out_id,
            })?;
        let phys_off = tile_phys_offset(tile, alloc)?;
        let vals = sram.dma_store_tensor(phys_off, alloc.aligned_bytes, desc.shape, desc.dtype)?;
        outputs.insert(out_id, vals);
    }

    Ok(outputs)
}

fn execute_node_in_sram_with_spans(
    meta_map: &BTreeMap<TensorId, TensorMeta>,
    op: &H14Op,
    spans: IslandOpSpans,
    tile_index: usize,
    sram: &mut H14SramModel,
) -> Result<(), SimError> {
    let require_meta = |tid: TensorId| -> Result<TensorMeta, SimError> {
        meta_map
            .get(&tid)
            .copied()
            .ok_or(SimError::MissingTensorData(tid))
    };

    match op {
        H14Op::MatMulConv1x1(m) => {
            let inp_d = require_meta(m.input)?;
            let wt_d = require_meta(m.weight)?;
            let out_d = require_meta(m.output)?;
            let (w_off, w_len) = spans.src1.ok_or(SimError::MissingAllocation {
                tile_index,
                tensor_id: m.weight,
            })?;

            let inp = sram.read_tensor(spans.src0.0, spans.src0.1, inp_d.shape, inp_d.dtype)?;
            let wt = sram.read_tensor(w_off, w_len, wt_d.shape, wt_d.dtype)?;
            let bias = match m.bias {
                Some(bid) => {
                    let bd = require_meta(bid)?;
                    let (b_off, b_len) = spans.src2.ok_or(SimError::MissingAllocation {
                        tile_index,
                        tensor_id: bid,
                    })?;
                    Some(sram.read_tensor(b_off, b_len, bd.shape, bd.dtype)?)
                }
                None => None,
            };

            let (out_vals, macs, elemwise) = compute_matmul_conv1x1_h14(
                m,
                inp_d.shape,
                inp_d.dtype,
                &inp,
                wt_d.shape,
                wt_d.dtype,
                &wt,
                bias.as_deref(),
                out_d.shape,
                out_d.dtype,
            )?;
            let is_int8 = inp_d.dtype == DType::Int8 && wt_d.dtype == DType::Int8;
            sram.record_macs(is_int8, macs);
            sram.record_elemwise(elemwise);
            sram.write_tensor(spans.dst.0, spans.dst.1, out_d.shape, out_d.dtype, &out_vals)?;
        }
        H14Op::LayerNorm(ln) => {
            let inp_d = require_meta(ln.input)?;
            let out_d = require_meta(ln.output)?;
            let inp = sram.read_tensor(spans.src0.0, spans.src0.1, inp_d.shape, inp_d.dtype)?;
            let gamma = match ln.gamma {
                Some(gid) => {
                    let gd = require_meta(gid)?;
                    let (g_off, g_len) = spans.src1.ok_or(SimError::MissingAllocation {
                        tile_index,
                        tensor_id: gid,
                    })?;
                    Some(sram.read_tensor(g_off, g_len, gd.shape, gd.dtype)?)
                }
                None => None,
            };
            let beta = match ln.beta {
                Some(bid) => {
                    let bd = require_meta(bid)?;
                    let (b_off, b_len) = spans.src2.ok_or(SimError::MissingAllocation {
                        tile_index,
                        tensor_id: bid,
                    })?;
                    Some(sram.read_tensor(b_off, b_len, bd.shape, bd.dtype)?)
                }
                None => None,
            };
            let out_vals = compute_layernorm_h14(
                ln,
                inp_d.shape,
                &inp,
                gamma.as_deref(),
                beta.as_deref(),
                out_d.dtype,
            );
            sram.record_elemwise((inp.len() as u64).saturating_mul(8));
            sram.write_tensor(spans.dst.0, spans.dst.1, out_d.shape, out_d.dtype, &out_vals)?;
        }
        H14Op::Activation(act) => {
            let inp_d = require_meta(act.input)?;
            let out_d = require_meta(act.output)?;
            let inp = sram.read_tensor(spans.src0.0, spans.src0.1, inp_d.shape, inp_d.dtype)?;
            let out_vals: Vec<f32> = inp
                .iter()
                .map(|&x| {
                    let y = eval_activation_scalar(x, act.kind, act.approx);
                    quantize_for_dtype(y, out_d.dtype)
                })
                .collect();
            let ops_per = match act.kind {
                ActivationKind::Relu => 1u64,
                ActivationKind::Sigmoid => 5,
                ActivationKind::Silu => 6,
                ActivationKind::GeluExact | ActivationKind::GeluTanh => 10,
            };
            sram.record_elemwise((inp.len() as u64).saturating_mul(ops_per));
            sram.write_tensor(spans.dst.0, spans.dst.1, out_d.shape, out_d.dtype, &out_vals)?;
        }
        H14Op::Softmax(sm) => {
            let inp_d = require_meta(sm.input)?;
            let out_d = require_meta(sm.output)?;
            let inp = sram.read_tensor(spans.src0.0, spans.src0.1, inp_d.shape, inp_d.dtype)?;
            let out_vals = compute_softmax_h14(sm, inp_d.shape, &inp, out_d.dtype);
            sram.record_elemwise((inp.len() as u64).saturating_mul(6));
            sram.write_tensor(spans.dst.0, spans.dst.1, out_d.shape, out_d.dtype, &out_vals)?;
        }
        H14Op::ResidualAdd(add) => {
            let ld = require_meta(add.lhs)?;
            let rd = require_meta(add.rhs)?;
            let od = require_meta(add.output)?;
            let (r_off, r_len) = spans.src1.ok_or(SimError::MissingAllocation {
                tile_index,
                tensor_id: add.rhs,
            })?;
            let lhs = sram.read_tensor(spans.src0.0, spans.src0.1, ld.shape, ld.dtype)?;
            let rhs = sram.read_tensor(r_off, r_len, rd.shape, rd.dtype)?;
            let out_vals = compute_residual_add_h14(add, ld.shape, &lhs, rd.shape, &rhs, od.dtype);
            sram.record_elemwise((out_vals.len() as u64).saturating_mul(3));
            sram.write_tensor(spans.dst.0, spans.dst.1, od.shape, od.dtype, &out_vals)?;
        }
        H14Op::DepthwiseConv1d(dw) => {
            let inp_d = require_meta(dw.input)?;
            let wt_d = require_meta(dw.weight)?;
            let out_d = require_meta(dw.output)?;
            let (w_off, w_len) = spans.src1.ok_or(SimError::MissingAllocation {
                tile_index,
                tensor_id: dw.weight,
            })?;
            let inp = sram.read_tensor(spans.src0.0, spans.src0.1, inp_d.shape, inp_d.dtype)?;
            let wt = sram.read_tensor(w_off, w_len, wt_d.shape, wt_d.dtype)?;
            let bias = match dw.bias {
                Some(bid) => {
                    let bd = require_meta(bid)?;
                    let (b_off, b_len) = spans.src2.ok_or(SimError::MissingAllocation {
                        tile_index,
                        tensor_id: bid,
                    })?;
                    Some(sram.read_tensor(b_off, b_len, bd.shape, bd.dtype)?)
                }
                None => None,
            };
            let (out_vals, macs, elemwise) = compute_dwconv1d_h14(
                dw,
                inp_d.shape,
                inp_d.dtype,
                &inp,
                wt_d.dtype,
                &wt,
                bias.as_deref(),
                out_d.shape,
                out_d.dtype,
            )?;
            let is_int8 = inp_d.dtype == DType::Int8 && wt_d.dtype == DType::Int8;
            sram.record_macs(is_int8, macs);
            sram.record_elemwise(elemwise);
            sram.write_tensor(spans.dst.0, spans.dst.1, out_d.shape, out_d.dtype, &out_vals)?;
        }
        H14Op::FlashAttention(fa) => {
            let q_d = require_meta(fa.q)?;
            let k_d = require_meta(fa.k)?;
            let v_d = require_meta(fa.v)?;
            let out_d = require_meta(fa.output)?;
            let (k_off, k_len) = spans.src1.ok_or(SimError::MissingAllocation {
                tile_index,
                tensor_id: fa.k,
            })?;
            let (v_off, v_len) = spans.src2.ok_or(SimError::MissingAllocation {
                tile_index,
                tensor_id: fa.v,
            })?;
            let q_sram = sram.read_tensor(spans.src0.0, spans.src0.1, q_d.shape, q_d.dtype)?;
            let k_sram = sram.read_tensor(k_off, k_len, k_d.shape, k_d.dtype)?;
            let v_sram = sram.read_tensor(v_off, v_len, v_d.shape, v_d.dtype)?;
            let (out_vals, macs, elemwise) = compute_flash_attention_h14(
                fa,
                q_d.shape,
                q_d.dtype,
                &q_sram,
                k_d.shape,
                &k_sram,
                &v_sram,
                out_d.dtype,
                spans.scratch,
                sram,
            )?;
            sram.record_macs(false, macs);
            sram.record_elemwise(elemwise);
            sram.write_tensor(spans.dst.0, spans.dst.1, out_d.shape, out_d.dtype, &out_vals)?;
        }
        H14Op::QuantizedMatMul(qm) => {
            let inp_d = require_meta(qm.input)?;
            let wt_d = require_meta(qm.weight_q4)?;
            let sz_d = require_meta(qm.scale_zero)?;
            let out_d = require_meta(qm.output)?;
            let (w_off, w_len) = spans.src1.ok_or(SimError::MissingAllocation {
                tile_index,
                tensor_id: qm.weight_q4,
            })?;
            let (sz_off, sz_len) = spans.src2.ok_or(SimError::MissingAllocation {
                tile_index,
                tensor_id: qm.scale_zero,
            })?;
            let inp_sram = sram.read_tensor(spans.src0.0, spans.src0.1, inp_d.shape, inp_d.dtype)?;
            let wt_sram = sram.read_tensor(w_off, w_len, wt_d.shape, wt_d.dtype)?;
            let sz_sram = sram.read_tensor(sz_off, sz_len, sz_d.shape, sz_d.dtype)?;
            let (out_vals, macs) = compute_quantized_matmul_h14(
                qm,
                inp_d.shape,
                &inp_sram,
                wt_d.shape,
                wt_d.dtype,
                &wt_sram,
                sz_d.shape,
                &sz_sram,
                out_d.shape,
                out_d.dtype,
            )?;
            sram.record_int4_dequant_macs(macs);
            sram.write_tensor(spans.dst.0, spans.dst.1, out_d.shape, out_d.dtype, &out_vals)?;
        }
    }

    Ok(())
}

// ============================================================================
// Mode 2: Strategy 1 Fused Spatial / Sequence Tiling
// ============================================================================

fn slice_tensor_along_axis(
    shape: TensorShape,
    data: &[f32],
    axis: TensorAxis,
    start: usize,
    len: usize,
) -> Result<Vec<f32>, SimError> {
    let expected_src = checked_sim_numel(shape, "slice_tensor_along_axis src")?;
    if data.len() != expected_src {
        return Err(SimError::ShapeMismatch(format!(
            "slice_tensor_along_axis src len {} != expected {expected_src}",
            data.len()
        )));
    }
    let _ = checked_tile_range(start, len, shape.dim(axis), 0, "slice_axis")?;
    let out_shape = shape.with_dim(axis, len);
    let out_numel = checked_sim_numel(out_shape, "slice_tensor_along_axis dst")?;
    let mut out = vec![0.0f32; out_numel];
    for n in 0..out_shape.n {
        let sn = if axis == TensorAxis::N { start + n } else { n };
        for c in 0..out_shape.c {
            let sc = if axis == TensorAxis::C { start + c } else { c };
            for h in 0..out_shape.h {
                let sh = if axis == TensorAxis::H { start + h } else { h };
                for w in 0..out_shape.w {
                    let sw = if axis == TensorAxis::W { start + w } else { w };
                    out[out_shape.flat_index(n, c, h, w)] = data[shape.flat_index(sn, sc, sh, sw)];
                }
            }
        }
    }
    Ok(out)
}

fn scatter_tensor_along_axis(
    full_shape: TensorShape,
    dst: &mut [f32],
    axis: TensorAxis,
    start: usize,
    tile_shape: TensorShape,
    src: &[f32],
) -> Result<(), SimError> {
    let expected_dst = checked_sim_numel(full_shape, "scatter_tensor_along_axis dst")?;
    if dst.len() != expected_dst {
        return Err(SimError::ShapeMismatch(format!(
            "scatter_tensor_along_axis dst len {} != expected {expected_dst}",
            dst.len()
        )));
    }
    let expected_src = checked_sim_numel(tile_shape, "scatter_tensor_along_axis src")?;
    if src.len() != expected_src {
        return Err(SimError::ShapeMismatch(format!(
            "scatter_tensor_along_axis src len {} != expected {expected_src}",
            src.len()
        )));
    }
    let tile_len = tile_shape.dim(axis);
    if tile_shape != full_shape.with_dim(axis, tile_len) {
        return Err(SimError::ShapeMismatch(format!(
            "scatter_tensor_along_axis tile {:?} incompatible with full {:?} on {:?}",
            tile_shape.dims(),
            full_shape.dims(),
            axis
        )));
    }
    let _ = checked_tile_range(start, tile_len, full_shape.dim(axis), 0, "scatter_axis")?;
    for n in 0..tile_shape.n {
        let dn = if axis == TensorAxis::N { start + n } else { n };
        for c in 0..tile_shape.c {
            let dc = if axis == TensorAxis::C { start + c } else { c };
            for h in 0..tile_shape.h {
                let dh = if axis == TensorAxis::H { start + h } else { h };
                for w in 0..tile_shape.w {
                    let dw = if axis == TensorAxis::W { start + w } else { w };
                    dst[full_shape.flat_index(dn, dc, dh, dw)] =
                        src[tile_shape.flat_index(n, c, h, w)];
                }
            }
        }
    }
    Ok(())
}

fn execute_fused_spatial_tiled(
    graph: &H14Graph,
    schedule: &TileSchedule,
    axis: TensorAxis,
    per_tile_cap: usize,
    host_bo: &BTreeMap<TensorId, Vec<f32>>,
    sram: &mut H14SramModel,
    op_executions: &mut usize,
) -> Result<BTreeMap<TensorId, Vec<f32>>, SimError> {
    let mut full_outputs: BTreeMap<TensorId, Vec<f32>> = BTreeMap::new();
    for &out_id in &graph.outputs {
        let out_shape = graph.require_tensor(out_id)?.shape;
        let numel = checked_sim_numel(out_shape, "FusedSpatial output")?;
        full_outputs.insert(out_id, vec![0.0f32; numel]);
    }

    for tile in &schedule.tiles {
        sram.set_bank_window(tile.sram_bank_base_offset, per_tile_cap)?;
        let mut sub_graph = graph.clone();
        for t in &mut sub_graph.tensors {
            if t.role != MemoryRole::Weight {
                let _ = checked_tile_range(
                    tile.m_range.start,
                    tile.m_range.len,
                    t.shape.dim(axis),
                    tile.tile_index,
                    "fused_spatial_m",
                )?;
                t.shape = t.shape.with_dim(axis, tile.m_range.len);
                t.const_data_f32 = None;
            }
        }
        let mut tile_bo: BTreeMap<TensorId, Vec<f32>> = BTreeMap::new();
        for t in &graph.tensors {
            let Some(full_data) = host_bo.get(&t.id) else {
                continue;
            };
            if t.role == MemoryRole::Weight {
                tile_bo.insert(t.id, full_data.clone());
            } else {
                tile_bo.insert(
                    t.id,
                    slice_tensor_along_axis(
                        t.shape,
                        full_data,
                        axis,
                        tile.m_range.start,
                        tile.m_range.len,
                    )?,
                );
            }
        }

        let tile_out = execute_untiled_island(&sub_graph, tile, &tile_bo, sram, op_executions)?;
        for &out_id in &graph.outputs {
            let full_shape = graph.require_tensor(out_id)?.shape;
            let tile_shape = full_shape.with_dim(axis, tile.m_range.len);
            let dst = full_outputs
                .get_mut(&out_id)
                .ok_or(SimError::MissingTensorData(out_id))?;
            scatter_tensor_along_axis(
                full_shape,
                dst,
                axis,
                tile.m_range.start,
                tile_shape,
                &tile_out[&out_id],
            )?;
        }
    }

    Ok(full_outputs)
}

// ============================================================================
// Mode 3: Strategy 2 Per-Op 3D (M, N, K) / Channel / Slice Tiling
// ============================================================================

fn execute_per_op_tiled(
    graph: &H14Graph,
    schedule: &TileSchedule,
    per_tile_cap: usize,
    host_bo: &mut BTreeMap<TensorId, Vec<f32>>,
    sram: &mut H14SramModel,
    op_executions: &mut usize,
) -> Result<BTreeMap<TensorId, Vec<f32>>, SimError> {
    let meta_map = graph_tensor_meta_map(graph);
    // Metadata-only tracker for SRAM-resident K-split partial sums (NO host float bypass!).
    let mut active_k_accum: Option<ActiveKAccum> = None;

    for tile in &schedule.tiles {
        verify_sram_allocations(
            &tile.sram_allocations,
            tile.peak_sram_bytes,
            H14_SRAM_ALIGN_BYTES,
        )?;
        sram.set_bank_window(tile.sram_bank_base_offset, per_tile_cap)?;
        if tile.op_end != tile.op_start + 1 || tile.op_start >= graph.nodes.len() {
            return Err(SimError::UnsupportedSchedule(format!(
                "tile {} has unexpected op range {}..{}",
                tile.tile_index, tile.op_start, tile.op_end
            )));
        }
        let node = &graph.nodes[tile.op_start];

        let opcode = node.op.opcode();
        let resolve_alloc = |slot: OperandSlot, tid: TensorId| -> Result<(usize, usize), SimError> {
            let a = find_tile_alloc(tile, opcode, slot, tid)?;
            Ok((tile_phys_offset(tile, a)?, a.aligned_bytes))
        };
        let scratch_span = match tile
            .sram_allocations
            .iter()
            .find(|a| a.kind == BufferKind::OpScratch && a.owner_node == Some(node.id))
            .or_else(|| {
                tile.sram_allocations
                    .iter()
                    .find(|a| a.kind == BufferKind::OpScratch && a.owner_node.is_none())
            }) {
            Some(sc) => Some((tile_phys_offset(tile, sc)?, sc.aligned_bytes)),
            None => None,
        };

        let (op_for_tile, bindings) = match &node.op {
            H14Op::MatMulConv1x1(m) => {
                let dims = m.extract_dims(graph)?;
                let is_last_k = tile.k_range.end() == dims.k;
                let mut m_tile = *m;
                if !is_last_k {
                    m_tile.bias = None;
                }
                let src2 = match m_tile.bias {
                    Some(bid) => Some(resolve_alloc(OperandSlot::Src2, bid)?),
                    None => None,
                };
                (
                    H14Op::MatMulConv1x1(m_tile),
                    TileSramBindings {
                        tile_index: tile.tile_index,
                        m_range: tile.m_range,
                        n_range: tile.n_range,
                        k_range: tile.k_range,
                        accumulate_partial: tile.accumulate_partial,
                        src0: resolve_alloc(OperandSlot::Src0, m.input)?,
                        src1: Some(resolve_alloc(OperandSlot::Src1, m.weight)?),
                        src2,
                        dst: resolve_alloc(OperandSlot::Dst, m.output)?,
                        scratch: scratch_span,
                    },
                )
            }
            H14Op::DepthwiseConv1d(dw) => (
                node.op,
                TileSramBindings {
                    tile_index: tile.tile_index,
                    m_range: tile.m_range,
                    n_range: tile.n_range,
                    k_range: tile.k_range,
                    accumulate_partial: false,
                    src0: resolve_alloc(OperandSlot::Src0, dw.input)?,
                    src1: Some(resolve_alloc(OperandSlot::Src1, dw.weight)?),
                    src2: match dw.bias {
                        Some(bid) => Some(resolve_alloc(OperandSlot::Src2, bid)?),
                        None => None,
                    },
                    dst: resolve_alloc(OperandSlot::Dst, dw.output)?,
                    scratch: scratch_span,
                },
            ),
            H14Op::LayerNorm(ln) => (
                node.op,
                TileSramBindings {
                    tile_index: tile.tile_index,
                    m_range: tile.m_range,
                    n_range: tile.n_range,
                    k_range: tile.k_range,
                    accumulate_partial: false,
                    src0: resolve_alloc(OperandSlot::Src0, ln.input)?,
                    src1: match ln.gamma {
                        Some(gid) => Some(resolve_alloc(OperandSlot::Src1, gid)?),
                        None => None,
                    },
                    src2: match ln.beta {
                        Some(bid) => Some(resolve_alloc(OperandSlot::Src2, bid)?),
                        None => None,
                    },
                    dst: resolve_alloc(OperandSlot::Dst, ln.output)?,
                    scratch: scratch_span,
                },
            ),
            H14Op::Softmax(sm) => (
                node.op,
                TileSramBindings {
                    tile_index: tile.tile_index,
                    m_range: tile.m_range,
                    n_range: tile.n_range,
                    k_range: tile.k_range,
                    accumulate_partial: false,
                    src0: resolve_alloc(OperandSlot::Src0, sm.input)?,
                    src1: None,
                    src2: None,
                    dst: resolve_alloc(OperandSlot::Dst, sm.output)?,
                    scratch: scratch_span,
                },
            ),
            H14Op::Activation(act) => (
                node.op,
                TileSramBindings {
                    tile_index: tile.tile_index,
                    m_range: tile.m_range,
                    n_range: tile.n_range,
                    k_range: tile.k_range,
                    accumulate_partial: false,
                    src0: resolve_alloc(OperandSlot::Src0, act.input)?,
                    src1: None,
                    src2: None,
                    dst: resolve_alloc(OperandSlot::Dst, act.output)?,
                    scratch: scratch_span,
                },
            ),
            H14Op::ResidualAdd(add) => (
                node.op,
                TileSramBindings {
                    tile_index: tile.tile_index,
                    m_range: tile.m_range,
                    n_range: tile.n_range,
                    k_range: tile.k_range,
                    accumulate_partial: false,
                    src0: resolve_alloc(OperandSlot::Src0, add.lhs)?,
                    src1: Some(resolve_alloc(OperandSlot::Src1, add.rhs)?),
                    src2: None,
                    dst: resolve_alloc(OperandSlot::Dst, add.output)?,
                    scratch: scratch_span,
                },
            ),
            H14Op::FlashAttention(fa) => (
                node.op,
                TileSramBindings {
                    tile_index: tile.tile_index,
                    m_range: tile.m_range,
                    n_range: tile.n_range,
                    k_range: tile.k_range,
                    accumulate_partial: tile.accumulate_partial,
                    src0: resolve_alloc(OperandSlot::Src0, fa.q)?,
                    src1: Some(resolve_alloc(OperandSlot::Src1, fa.k)?),
                    src2: Some(resolve_alloc(OperandSlot::Src2, fa.v)?),
                    dst: resolve_alloc(OperandSlot::Dst, fa.output)?,
                    scratch: scratch_span,
                },
            ),
            H14Op::QuantizedMatMul(qm) => (
                node.op,
                TileSramBindings {
                    tile_index: tile.tile_index,
                    m_range: tile.m_range,
                    n_range: tile.n_range,
                    k_range: tile.k_range,
                    accumulate_partial: tile.accumulate_partial,
                    src0: resolve_alloc(OperandSlot::Src0, qm.input)?,
                    src1: Some(resolve_alloc(OperandSlot::Src1, qm.weight_q4)?),
                    src2: Some(resolve_alloc(OperandSlot::Src2, qm.scale_zero)?),
                    dst: resolve_alloc(OperandSlot::Dst, qm.output)?,
                    scratch: scratch_span,
                },
            ),
        };

        execute_per_op_with_bindings(
            &meta_map,
            node.id,
            &op_for_tile,
            &bindings,
            host_bo,
            &mut active_k_accum,
            sram,
        )?;
        *op_executions += 1;
    }

    if active_k_accum.is_some() {
        return Err(SimError::UnsupportedSchedule(
            "PerOp3d schedule ended with unfinished K-split accumulator".to_string(),
        ));
    }

    let mut outputs = BTreeMap::new();
    for &out_id in &graph.outputs {
        let vals = host_bo
            .get(&out_id)
            .cloned()
            .ok_or(SimError::MissingTensorData(out_id))?;
        outputs.insert(out_id, vals);
    }
    Ok(outputs)
}

#[allow(clippy::too_many_arguments)]
fn execute_per_op_with_bindings(
    meta_map: &BTreeMap<TensorId, TensorMeta>,
    node_id: NodeId,
    op: &H14Op,
    bindings: &TileSramBindings,
    host_bo: &mut BTreeMap<TensorId, Vec<f32>>,
    active_k_accum: &mut Option<ActiveKAccum>,
    sram: &mut H14SramModel,
) -> Result<(), SimError> {
    if !bindings.accumulate_partial && active_k_accum.is_some() {
        return Err(SimError::UnsupportedSchedule(format!(
            "tile {} started without finalizing previous K-split accumulator",
            bindings.tile_index
        )));
    }
    match op {
        H14Op::MatMulConv1x1(m) => {
            execute_matmul_3d_tile(meta_map, node_id, m, bindings, host_bo, active_k_accum, sram)
        }
        H14Op::DepthwiseConv1d(dw) => {
            execute_dwconv1d_channel_tile(meta_map, dw, bindings, host_bo, sram)
        }
        H14Op::LayerNorm(ln) => {
            execute_layernorm_slice_tile(meta_map, ln, bindings, host_bo, sram)
        }
        H14Op::Softmax(sm) => execute_softmax_slice_tile(meta_map, sm, bindings, host_bo, sram),
        H14Op::Activation(act) => {
            execute_activation_slice_tile(meta_map, act, bindings, host_bo, sram)
        }
        H14Op::ResidualAdd(add) => {
            execute_residual_add_slice_tile(meta_map, add, bindings, host_bo, sram)
        }
        H14Op::FlashAttention(fa) => execute_flash_attention_3d_tile(
            meta_map,
            node_id,
            fa,
            bindings,
            host_bo,
            active_k_accum,
            sram,
        ),
        H14Op::QuantizedMatMul(qm) => execute_quantized_matmul_3d_tile(
            meta_map,
            node_id,
            qm,
            bindings,
            host_bo,
            active_k_accum,
            sram,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_matmul_3d_tile(
    meta_map: &BTreeMap<TensorId, TensorMeta>,
    node_id: NodeId,
    op: &MatMulConv1x1Op,
    bindings: &TileSramBindings,
    host_bo: &mut BTreeMap<TensorId, Vec<f32>>,
    active_k_accum: &mut Option<ActiveKAccum>,
    sram: &mut H14SramModel,
) -> Result<(), SimError> {
    let inp_d = meta_map
        .get(&op.input)
        .copied()
        .ok_or(SimError::MissingTensorData(op.input))?;
    let wt_d = meta_map
        .get(&op.weight)
        .copied()
        .ok_or(SimError::MissingTensorData(op.weight))?;
    let out_d = meta_map
        .get(&op.output)
        .copied()
        .ok_or(SimError::MissingTensorData(op.output))?;
    let dims = matmul_dims_from_meta(op, inp_d.shape, wt_d.shape, out_d.shape)?;
    match op.form {
        MatMulForm::Conv1x1 => {
            let expected_out =
                TensorShape::nchw(inp_d.shape.n, wt_d.shape.n, inp_d.shape.h, inp_d.shape.w);
            if wt_d.shape.c != dims.k
                || wt_d.shape.h != 1
                || wt_d.shape.w != 1
                || out_d.shape != expected_out
            {
                return Err(SimError::ShapeMismatch(format!(
                    "tile {} Conv1x1 incompatible tensor shapes",
                    bindings.tile_index
                )));
            }
        }
        MatMulForm::MatMul => {
            let (wt_k, wt_n) = if op.transpose_rhs {
                (wt_d.shape.w, wt_d.shape.h)
            } else {
                (wt_d.shape.h, wt_d.shape.w)
            };
            let expected_out =
                TensorShape::nchw(inp_d.shape.n, inp_d.shape.c, dims.m, wt_n);
            if wt_k != dims.k
                || (wt_d.shape.n != 1 && wt_d.shape.n != inp_d.shape.n)
                || (wt_d.shape.c != 1 && wt_d.shape.c != inp_d.shape.c)
                || out_d.shape != expected_out
            {
                return Err(SimError::ShapeMismatch(format!(
                    "tile {} MatMul incompatible tensor shapes",
                    bindings.tile_index
                )));
            }
        }
    }

    let (m0, cur_m) = (bindings.m_range.start, bindings.m_range.len);
    let (n0, cur_n) = (bindings.n_range.start, bindings.n_range.len);
    let (k0, cur_k) = (bindings.k_range.start, bindings.k_range.len);
    let _m_end = checked_tile_range(m0, cur_m, dims.m, bindings.tile_index, "m")?;
    let n_end = checked_tile_range(n0, cur_n, dims.n, bindings.tile_index, "n")?;
    let k_end = checked_tile_range(k0, cur_k, dims.k, bindings.tile_index, "k")?;
    let is_last_k = k_end == dims.k;
    let is_int8 = inp_d.dtype == DType::Int8 && wt_d.dtype == DType::Int8;

    let (wt_off, wt_bytes) = bindings.src1.ok_or(SimError::MissingAllocation {
        tile_index: bindings.tile_index,
        tensor_id: op.weight,
    })?;

    // Validate K-split SRAM-resident accumulator offset and contiguous K-range invariance.
    if bindings.accumulate_partial {
        let (acc_off, acc_bytes) = bindings.scratch.ok_or_else(|| {
            SimError::UnsupportedSchedule(format!(
                "tile {} K-split accumulate_partial missing SRAM accumulator scratchpad",
                bindings.tile_index
            ))
        })?;
        let prev = active_k_accum.ok_or_else(|| {
            SimError::UnsupportedSchedule(format!(
                "tile {} set accumulate_partial without active K-split accumulator",
                bindings.tile_index
            ))
        })?;
        if prev.next_k_start != k0 {
            return Err(SimError::UnsupportedSchedule(format!(
                "tile {} K-split range starts at k0={k0}, expected contiguous next_k_start={}",
                bindings.tile_index, prev.next_k_start
            )));
        }
        let expected_kind = if is_int8 {
            ActiveAccumKind::MatMulI32
        } else {
            ActiveAccumKind::MatMulF32
        };
        if prev.node_id != node_id
            || prev.m_range != bindings.m_range
            || prev.n_range != bindings.n_range
            || prev.phys_sram_offset != acc_off
            || prev.aligned_bytes != acc_bytes
            || prev.kind != expected_kind
        {
            return Err(SimError::UnsupportedSchedule(format!(
                "tile {} K-split accumulator shifted SRAM span from ({:#x}, {} B) to ({:#x}, {} B)",
                bindings.tile_index,
                prev.phys_sram_offset,
                prev.aligned_bytes,
                acc_off,
                acc_bytes
            )));
        }
    } else if k0 != 0 {
        return Err(SimError::UnsupportedSchedule(format!(
            "tile {} non-partial MatMul K-slice must start at k0=0, got k0={k0}",
            bindings.tile_index
        )));
    }

    let inp_full = host_bo
        .get(&op.input)
        .ok_or(SimError::MissingTensorData(op.input))?;
    let wt_full = host_bo
        .get(&op.weight)
        .ok_or(SimError::MissingTensorData(op.weight))?;
    let expected_inp_len = checked_sim_numel(inp_d.shape, "matmul input")?;
    let expected_wt_len = checked_sim_numel(wt_d.shape, "matmul weight")?;
    if inp_full.len() != expected_inp_len || wt_full.len() != expected_wt_len {
        return Err(SimError::ShapeMismatch(format!(
            "tile {} MatMul host_bo length mismatch (inp={} vs {}, wt={} vs {})",
            bindings.tile_index,
            inp_full.len(),
            expected_inp_len,
            wt_full.len(),
            expected_wt_len
        )));
    }

    let inp_tile_elems = dims
        .batch
        .checked_mul(cur_m)
        .and_then(|v| v.checked_mul(cur_k))
        .ok_or_else(|| SimError::ShapeMismatch("matmul inp_tile overflow".to_string()))?;
    let inp_tile_elems = checked_sim_elem_count(inp_tile_elems, "matmul inp_tile")?;
    let mut inp_tile = vec![0.0f32; inp_tile_elems];
    match op.form {
        MatMulForm::Conv1x1 => {
            let spatial = inp_d.shape.h * inp_d.shape.w;
            for b in 0..dims.batch {
                for mi in 0..cur_m {
                    let s = m0 + mi;
                    for ki in 0..cur_k {
                        let ci = k0 + ki;
                        inp_tile[(b * cur_m + mi) * cur_k + ki] =
                            inp_full[(b * dims.k + ci) * spatial + s];
                    }
                }
            }
        }
        MatMulForm::MatMul => {
            for bh in 0..dims.batch {
                let a_base = bh * dims.m * dims.k;
                for mi in 0..cur_m {
                    for ki in 0..cur_k {
                        inp_tile[(bh * cur_m + mi) * cur_k + ki] =
                            inp_full[a_base + (m0 + mi) * dims.k + (k0 + ki)];
                    }
                }
            }
        }
    }

    let inp_tile_shape = TensorShape::nchw(dims.batch, 1, cur_m, cur_k);
    let wt_tile_shape = TensorShape::nchw(1, 1, cur_n, cur_k);

    // DMA-load input and (on final K-tile) bias into SRAM BEFORE reading them back so any
    // SRAM address aliasing immediately corrupts live bytes instead of being masked.
    sram.dma_load_tensor(
        bindings.src0.0,
        bindings.src0.1,
        inp_tile_shape,
        inp_d.dtype,
        &inp_tile,
    )?;

    let bias_spec = if is_last_k
        && let Some(bid) = op.bias
    {
        let bd = meta_map
            .get(&bid)
            .copied()
            .ok_or(SimError::MissingTensorData(bid))?;
        let b_full = host_bo.get(&bid).ok_or(SimError::MissingTensorData(bid))?;
        if b_full.len() < n_end {
            return Err(SimError::ShapeMismatch(format!(
                "tile {} MatMul bias len {} < n_end {n_end}",
                bindings.tile_index,
                b_full.len()
            )));
        }
        let (b_off, b_bytes) = bindings.src2.ok_or(SimError::MissingAllocation {
            tile_index: bindings.tile_index,
            tensor_id: bid,
        })?;
        let b_shape = TensorShape::channel_vec(cur_n);
        sram.dma_load_tensor(b_off, b_bytes, b_shape, bd.dtype, &b_full[n0..n_end])?;
        Some((b_off, b_bytes, b_shape, bd.dtype))
    } else {
        None
    };

    let acc_len = dims
        .batch
        .checked_mul(cur_m)
        .and_then(|v| v.checked_mul(cur_n))
        .ok_or_else(|| SimError::ShapeMismatch("matmul acc_len overflow".to_string()))?;
    let acc_len = checked_sim_elem_count(acc_len, "matmul acc_len")?;
    let wt_tile_elems = cur_n
        .checked_mul(cur_k)
        .ok_or_else(|| SimError::ShapeMismatch("matmul wt_tile overflow".to_string()))?;
    let wt_tile_elems = checked_sim_elem_count(wt_tile_elems, "matmul wt_tile")?;
    let mut tile_acc_i32 = Vec::new();
    let mut tile_acc_f32 = Vec::new();

    for bh in 0..dims.batch {
        let mut wt_tile = vec![0.0f32; wt_tile_elems];
        match op.form {
            MatMulForm::Conv1x1 => {
                for ni in 0..cur_n {
                    let co = n0 + ni;
                    for ki in 0..cur_k {
                        wt_tile[ni * cur_k + ki] = wt_full[co * dims.k + (k0 + ki)];
                    }
                }
            }
            MatMulForm::MatMul => {
                let h_cnt = inp_d.shape.c;
                let b = bh / h_cnt;
                let h = bh % h_cnt;
                let wb = if wt_d.shape.n == 1 { 0 } else { b };
                let wh = if wt_d.shape.c == 1 { 0 } else { h };
                let w_base = (wb * wt_d.shape.c + wh) * (wt_d.shape.h * wt_d.shape.w);
                for ni in 0..cur_n {
                    let j = n0 + ni;
                    for ki in 0..cur_k {
                        let p = k0 + ki;
                        wt_tile[ni * cur_k + ki] = if op.transpose_rhs {
                            wt_full[w_base + j * dims.k + p]
                        } else {
                            wt_full[w_base + p * dims.n + j]
                        };
                    }
                }
            }
        }

        // DMA-load weight tile into SRAM before reading operands or partial accumulator.
        if bh == 0 || (op.form == MatMulForm::MatMul && (wt_d.shape.n > 1 || wt_d.shape.c > 1)) {
            sram.dma_load_tensor(wt_off, wt_bytes, wt_tile_shape, wt_d.dtype, &wt_tile)?;
        }

        // Read operands and SRAM-resident accumulator AFTER all DMA loads for this K-tile so any
        // SRAM clobbering of inputs, weights, bias, or partial sums is faithfully exposed.
        let inp_sram = sram.read_tensor(
            bindings.src0.0,
            bindings.src0.1,
            inp_tile_shape,
            inp_d.dtype,
        )?;
        let wt_sram = sram.read_tensor(wt_off, wt_bytes, wt_tile_shape, wt_d.dtype)?;

        if bh == 0 {
            if is_int8 {
                if bindings.accumulate_partial {
                    let (acc_off, acc_bytes) = bindings.scratch.expect("checked above");
                    tile_acc_i32 = sram.read_scratch_i32(acc_off, acc_bytes, acc_len)?;
                } else {
                    tile_acc_i32 = vec![0i32; acc_len];
                    if let Some((acc_off, acc_bytes)) = bindings.scratch {
                        sram.write_scratch_i32(acc_off, acc_bytes, &tile_acc_i32)?;
                        tile_acc_i32 = sram.read_scratch_i32(acc_off, acc_bytes, acc_len)?;
                    }
                }
            } else if bindings.accumulate_partial {
                let (acc_off, acc_bytes) = bindings.scratch.expect("checked above");
                tile_acc_f32 = sram.read_scratch_f32(acc_off, acc_bytes, acc_len)?;
            } else {
                tile_acc_f32 = vec![0.0f32; acc_len];
                if let Some((acc_off, acc_bytes)) = bindings.scratch {
                    sram.write_scratch_f32(acc_off, acc_bytes, &tile_acc_f32)?;
                    tile_acc_f32 = sram.read_scratch_f32(acc_off, acc_bytes, acc_len)?;
                }
            }
        }

        for mi in 0..cur_m {
            for ni in 0..cur_n {
                let acc_slot = (bh * cur_m + mi) * cur_n + ni;
                if is_int8 {
                    let mut sum_i32 = tile_acc_i32[acc_slot];
                    for ki in 0..cur_k {
                        let a = inp_sram[(bh * cur_m + mi) * cur_k + ki] as i32;
                        let w = wt_sram[ni * cur_k + ki] as i32;
                        sum_i32 = sum_i32.saturating_add(a * w);
                    }
                    tile_acc_i32[acc_slot] = sum_i32;
                } else {
                    let mut sum = tile_acc_f32[acc_slot];
                    for ki in 0..cur_k {
                        let a = inp_sram[(bh * cur_m + mi) * cur_k + ki];
                        let w = wt_sram[ni * cur_k + ki];
                        if op.accumulate_fp32 {
                            sum += a * w;
                        } else {
                            sum = quantize_f32_to_f16(sum + quantize_f32_to_f16(a * w));
                        }
                    }
                    tile_acc_f32[acc_slot] = sum;
                }
            }
        }
    }

    let tile_macs = (dims.batch as u64)
        .saturating_mul(cur_m as u64)
        .saturating_mul(cur_n as u64)
        .saturating_mul(cur_k as u64);
    sram.record_macs(is_int8, tile_macs);

    // Persist partial sums strictly inside H14SramModel (zero host bypass).
    if let Some((acc_off, acc_bytes)) = bindings.scratch {
        if is_int8 {
            sram.write_scratch_i32(acc_off, acc_bytes, &tile_acc_i32)?;
        } else {
            sram.write_scratch_f32(acc_off, acc_bytes, &tile_acc_f32)?;
        }
    }

    if !is_last_k {
        let (acc_off, acc_bytes) = bindings.scratch.ok_or_else(|| {
            SimError::UnsupportedSchedule(format!(
                "tile {} non-last K-tile missing SRAM accumulator scratchpad",
                bindings.tile_index
            ))
        })?;
        *active_k_accum = Some(ActiveKAccum {
            node_id,
            m_range: bindings.m_range,
            n_range: bindings.n_range,
            next_k_start: k_end,
            phys_sram_offset: acc_off,
            aligned_bytes: acc_bytes,
            kind: if is_int8 {
                ActiveAccumKind::MatMulI32
            } else {
                ActiveAccumKind::MatMulF32
            },
        });
        return Ok(());
    }

    *active_k_accum = None;

    // On final K tile: read bias from SRAM (after weight DMA), apply scale & bias, quantize into
    // output SRAM buffer, and DMA-store to Host BO.
    let bias_sram = match bias_spec {
        Some((b_off, b_bytes, b_shape, b_dtype)) => {
            Some(sram.read_tensor(b_off, b_bytes, b_shape, b_dtype)?)
        }
        None => None,
    };

    let mut out_tile = vec![0.0f32; acc_len];
    for bh in 0..dims.batch {
        for mi in 0..cur_m {
            for ni in 0..cur_n {
                let idx = (bh * cur_m + mi) * cur_n + ni;
                let b_val = bias_sram.as_ref().map_or(0.0f32, |bv| bv[ni]);
                let raw_acc = if is_int8 {
                    tile_acc_i32[idx] as f32
                } else {
                    tile_acc_f32[idx]
                };
                let val = raw_acc * op.weight_scale + b_val;
                out_tile[idx] = quantize_for_dtype(val, out_d.dtype);
            }
        }
    }
    if bias_sram.is_some() {
        sram.record_elemwise(acc_len as u64);
    }
    let out_tile_shape = TensorShape::nchw(dims.batch, 1, cur_m, cur_n);
    sram.write_tensor(
        bindings.dst.0,
        bindings.dst.1,
        out_tile_shape,
        out_d.dtype,
        &out_tile,
    )?;
    let dma_out = sram.dma_store_tensor(bindings.dst.0, bindings.dst.1, out_tile_shape, out_d.dtype)?;

    let out_numel = checked_sim_numel(out_d.shape, "matmul output")?;
    let out_full = host_bo
        .entry(op.output)
        .or_insert_with(|| vec![0.0f32; out_numel]);
    if out_full.len() != out_numel {
        return Err(SimError::ShapeMismatch(format!(
            "tile {} MatMul output buffer len {} != expected {out_numel}",
            bindings.tile_index,
            out_full.len()
        )));
    }
    for bh in 0..dims.batch {
        for mi in 0..cur_m {
            for ni in 0..cur_n {
                let full_idx =
                    matmul_output_flat_index(op.form, out_d.shape, bh, m0 + mi, n0 + ni);
                out_full[full_idx] = dma_out[(bh * cur_m + mi) * cur_n + ni];
            }
        }
    }

    Ok(())
}

fn matmul_output_flat_index(
    form: MatMulForm,
    out_shape: TensorShape,
    bh: usize,
    m_idx: usize,
    n_idx: usize,
) -> usize {
    match form {
        MatMulForm::Conv1x1 => {
            let spatial = out_shape.h * out_shape.w;
            (bh * out_shape.c + n_idx) * spatial + m_idx
        }
        MatMulForm::MatMul => (bh * out_shape.h + m_idx) * out_shape.w + n_idx,
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_flash_attention_3d_tile(
    meta_map: &BTreeMap<TensorId, TensorMeta>,
    node_id: NodeId,
    op: &FlashAttentionOp,
    bindings: &TileSramBindings,
    host_bo: &mut BTreeMap<TensorId, Vec<f32>>,
    active_k_accum: &mut Option<ActiveKAccum>,
    sram: &mut H14SramModel,
) -> Result<(), SimError> {
    let q_d = meta_map
        .get(&op.q)
        .copied()
        .ok_or(SimError::MissingTensorData(op.q))?;
    let k_d = meta_map
        .get(&op.k)
        .copied()
        .ok_or(SimError::MissingTensorData(op.k))?;
    let v_d = meta_map
        .get(&op.v)
        .copied()
        .ok_or(SimError::MissingTensorData(op.v))?;
    let out_d = meta_map
        .get(&op.output)
        .copied()
        .ok_or(SimError::MissingTensorData(op.output))?;

    let (b_cnt, h_q, s_q, d_head) = (q_d.shape.n, q_d.shape.c, q_d.shape.h, q_d.shape.w);
    let (h_kv, s_kv) = (k_d.shape.c, k_d.shape.h);
    if k_d.shape.n != b_cnt
        || k_d.shape.w != d_head
        || v_d.shape != k_d.shape
        || out_d.shape != q_d.shape
        || h_kv == 0
        || !h_q.is_multiple_of(h_kv)
    {
        return Err(SimError::ShapeMismatch(format!(
            "tile {} FlashAttention incompatible shapes Q={:?} K={:?} V={:?} O={:?}",
            bindings.tile_index,
            q_d.shape.dims(),
            k_d.shape.dims(),
            v_d.shape.dims(),
            out_d.shape.dims()
        )));
    }
    let gqa_ratio = h_q / h_kv;

    let (q0, cur_br) = (bindings.m_range.start, bindings.m_range.len);
    let (h0, cur_hg) = (bindings.n_range.start, bindings.n_range.len);
    let (kv0, cur_bc) = (bindings.k_range.start, bindings.k_range.len);
    let _q_end = checked_tile_range(q0, cur_br, s_q, bindings.tile_index, "flash_q")?;
    let _h_end = checked_tile_range(h0, cur_hg, h_q, bindings.tile_index, "flash_h")?;
    let kv_end = checked_tile_range(kv0, cur_bc, s_kv, bindings.tile_index, "flash_kv")?;
    if !h0.is_multiple_of(gqa_ratio) || !cur_hg.is_multiple_of(gqa_ratio) {
        return Err(SimError::ShapeMismatch(format!(
            "tile {} FlashAttention head range {h0}..{} not aligned to gqa_ratio={gqa_ratio}",
            bindings.tile_index,
            h0 + cur_hg
        )));
    }
    let cur_hkv = cur_hg / gqa_ratio;
    let hkv0 = h0 / gqa_ratio;
    let is_last_kv = kv_end == s_kv;

    let (k_off, k_bytes) = bindings.src1.ok_or(SimError::MissingAllocation {
        tile_index: bindings.tile_index,
        tensor_id: op.k,
    })?;
    let (v_off, v_bytes) = bindings.src2.ok_or(SimError::MissingAllocation {
        tile_index: bindings.tile_index,
        tensor_id: op.v,
    })?;
    let (sc_off, sc_bytes) = bindings.scratch.ok_or_else(|| {
        SimError::UnsupportedSchedule(format!(
            "tile {} FlashAttention missing SRAM online-softmax scratchpad",
            bindings.tile_index
        ))
    })?;

    let tile_bc = if bindings.accumulate_partial {
        let prev = active_k_accum.ok_or_else(|| {
            SimError::UnsupportedSchedule(format!(
                "tile {} FlashAttention set accumulate_partial without active KV accumulator",
                bindings.tile_index
            ))
        })?;
        if prev.next_k_start != kv0 {
            return Err(SimError::UnsupportedSchedule(format!(
                "tile {} FlashAttention KV-split starts at kv0={kv0}, expected contiguous {}",
                bindings.tile_index, prev.next_k_start
            )));
        }
        let ActiveAccumKind::FlashAttn {
            q_phys_offset,
            q_aligned_bytes,
            tile_bc,
        } = prev.kind
        else {
            return Err(SimError::UnsupportedSchedule(format!(
                "tile {} FlashAttention active accumulator kind mismatch",
                bindings.tile_index
            )));
        };
        if prev.node_id != node_id
            || prev.m_range != bindings.m_range
            || prev.n_range != bindings.n_range
            || prev.phys_sram_offset != sc_off
            || prev.aligned_bytes != sc_bytes
            || q_phys_offset != bindings.src0.0
            || q_aligned_bytes != bindings.src0.1
        {
            return Err(SimError::UnsupportedSchedule(format!(
                "tile {} FlashAttention persistent Q_tile or scratch shifted in SRAM",
                bindings.tile_index
            )));
        }
        if cur_bc > tile_bc {
            return Err(SimError::ShapeMismatch(format!(
                "tile {} FlashAttention tail cur_bc={cur_bc} exceeds pinned tile_bc={tile_bc}",
                bindings.tile_index
            )));
        }
        tile_bc
    } else {
        if kv0 != 0 {
            return Err(SimError::UnsupportedSchedule(format!(
                "tile {} non-partial FlashAttention KV-slice must start at kv0=0, got kv0={kv0}",
                bindings.tile_index
            )));
        }
        cur_bc
    };

    let bh_g = b_cnt
        .checked_mul(cur_hg)
        .ok_or_else(|| SimError::ShapeMismatch("flash_attn bh_g overflow".to_string()))?;
    let layout = flash_attention_scratch_layout(bh_g, cur_br, tile_bc, d_head).ok_or_else(|| {
        SimError::ShapeMismatch("flash_attention_scratch_layout overflow".to_string())
    })?;
    if sc_bytes < layout.total_bytes {
        return Err(SimError::SramOutOfBounds {
            offset: sc_off,
            len: layout.total_bytes,
            capacity: sc_bytes,
        });
    }

    let q_tile_shape = TensorShape::nchw(b_cnt, cur_hg, cur_br, d_head);
    let kv_tile_shape = TensorShape::nchw(b_cnt, cur_hkv, cur_bc, d_head);

    // DMA-load Q_tile ONLY on kv0 == 0; on subsequent KV tiles Q_tile stays pinned in SRAM!
    if !bindings.accumulate_partial {
        let q_full = host_bo
            .get(&op.q)
            .ok_or(SimError::MissingTensorData(op.q))?;
        let expected_q = checked_sim_numel(q_d.shape, "flash_attn Q")?;
        if q_full.len() != expected_q {
            return Err(SimError::ShapeMismatch(format!(
                "tile {} FlashAttention Q len {} != expected {expected_q}",
                bindings.tile_index,
                q_full.len()
            )));
        }
        let q_tile_elems = checked_sim_numel(q_tile_shape, "flash_attn Q_tile")?;
        let mut q_tile = vec![0.0f32; q_tile_elems];
        for b in 0..b_cnt {
            for hi in 0..cur_hg {
                let hq = h0 + hi;
                for qi in 0..cur_br {
                    let src_base = ((b * h_q + hq) * s_q + (q0 + qi)) * d_head;
                    let dst_base = ((b * cur_hg + hi) * cur_br + qi) * d_head;
                    q_tile[dst_base..dst_base + d_head]
                        .copy_from_slice(&q_full[src_base..src_base + d_head]);
                }
            }
        }
        sram.dma_load_tensor(
            bindings.src0.0,
            bindings.src0.1,
            q_tile_shape,
            q_d.dtype,
            &q_tile,
        )?;
    }

    // DMA-load K_tile and V_tile for the current KV block.
    let k_full = host_bo
        .get(&op.k)
        .ok_or(SimError::MissingTensorData(op.k))?;
    let v_full = host_bo
        .get(&op.v)
        .ok_or(SimError::MissingTensorData(op.v))?;
    let expected_kv = checked_sim_numel(k_d.shape, "flash_attn KV")?;
    if k_full.len() != expected_kv || v_full.len() != expected_kv {
        return Err(SimError::ShapeMismatch(format!(
            "tile {} FlashAttention KV len mismatch (K={}, V={}, expected={expected_kv})",
            bindings.tile_index,
            k_full.len(),
            v_full.len()
        )));
    }
    let kv_tile_elems = checked_sim_numel(kv_tile_shape, "flash_attn KV_tile")?;
    let mut k_tile = vec![0.0f32; kv_tile_elems];
    let mut v_tile = vec![0.0f32; kv_tile_elems];
    for b in 0..b_cnt {
        for hi in 0..cur_hkv {
            let hkv = hkv0 + hi;
            for ki in 0..cur_bc {
                let src_base = ((b * h_kv + hkv) * s_kv + (kv0 + ki)) * d_head;
                let dst_base = ((b * cur_hkv + hi) * cur_bc + ki) * d_head;
                k_tile[dst_base..dst_base + d_head]
                    .copy_from_slice(&k_full[src_base..src_base + d_head]);
                v_tile[dst_base..dst_base + d_head]
                    .copy_from_slice(&v_full[src_base..src_base + d_head]);
            }
        }
    }
    sram.dma_load_tensor(k_off, k_bytes, kv_tile_shape, k_d.dtype, &k_tile)?;
    sram.dma_load_tensor(v_off, v_bytes, kv_tile_shape, v_d.dtype, &v_tile)?;

    // Read operands and persistent online-softmax accumulators strictly from H14 SRAM AFTER all DMAs.
    let q_sram = sram.read_tensor(bindings.src0.0, bindings.src0.1, q_tile_shape, q_d.dtype)?;
    let k_sram = sram.read_tensor(k_off, k_bytes, kv_tile_shape, k_d.dtype)?;
    let v_sram = sram.read_tensor(v_off, v_bytes, kv_tile_shape, v_d.dtype)?;

    let rows = checked_sim_elem_count(bh_g * cur_br, "flash_attn rows")?;
    let o_elems = checked_sim_elem_count(rows * d_head, "flash_attn o_acc")?;
    let s_elems = checked_sim_elem_count(rows * cur_bc, "flash_attn s_tile")?;

    let (mut o_acc, mut m_i, mut l_i) = if bindings.accumulate_partial {
        (
            sram.read_scratch_f32(
                sc_off + layout.off_o_acc,
                layout.len_o_acc,
                o_elems,
            )?,
            sram.read_scratch_f32(sc_off + layout.off_m, layout.len_m, rows)?,
            sram.read_scratch_f32(sc_off + layout.off_l, layout.len_l, rows)?,
        )
    } else {
        let init_o = vec![0.0f32; o_elems];
        let init_m = vec![f32::NEG_INFINITY; rows];
        let init_l = vec![0.0f32; rows];
        sram.write_scratch_f32(
            sc_off + layout.off_o_acc,
            layout.len_o_acc,
            &init_o,
        )?;
        sram.write_scratch_f32(
            sc_off + layout.off_m,
            layout.len_m,
            &init_m,
        )?;
        sram.write_scratch_f32(
            sc_off + layout.off_l,
            layout.len_l,
            &init_l,
        )?;
        (init_o, init_m, init_l)
    };

    let mut s_tile = vec![f32::NEG_INFINITY; s_elems];
    let quantize_p = q_d.dtype == DType::Fp16;

    // 1. S_tile = Q_tile @ K_tile^T * scale (+ mask + ALiBi), stored inside the S_tile sub-arena.
    for b in 0..b_cnt {
        for hi in 0..cur_hg {
            let hq = h0 + hi;
            let local_hkv = hi / gqa_ratio;
            let slope = if op.alibi_slopes {
                flash_attention_alibi_slope(hq, h_q) as f32
            } else {
                0.0
            };
            let q_head = (b * cur_hg + hi) * cur_br * d_head;
            let kv_head = (b * cur_hkv + local_hkv) * cur_bc * d_head;
            for qi in 0..cur_br {
                let global_q = q0 + qi;
                let q_abs = global_q + s_kv.saturating_sub(s_q);
                let row_idx = (b * cur_hg + hi) * cur_br + qi;
                for ki in 0..cur_bc {
                    let global_kv = kv0 + ki;
                    let slot = row_idx * cur_bc + ki;
                    if flash_attention_is_masked(
                        op.mask,
                        global_q,
                        global_kv,
                        s_q,
                        s_kv,
                        op.window_or_chunk_size,
                    ) {
                        s_tile[slot] = f32::NEG_INFINITY;
                        continue;
                    }
                    let mut dot = 0.0f32;
                    for r in 0..d_head {
                        dot += q_sram[q_head + qi * d_head + r]
                            * k_sram[kv_head + ki * d_head + r];
                    }
                    let mut logit = dot * op.scale;
                    if op.alibi_slopes {
                        logit -= slope * (q_abs.abs_diff(global_kv) as f32);
                    }
                    s_tile[slot] = logit;
                }
            }
        }
    }
    sram.write_scratch_f32(
        sc_off + layout.off_s,
        layout.len_s,
        &s_tile,
    )?;
    let s_sram = sram.read_scratch_f32(
        sc_off + layout.off_s,
        layout.len_s,
        s_elems,
    )?;

    // 2. Online FlashAttention-2 softmax rescale + P_tilde @ V_tile into FP32 O_acc.
    for b in 0..b_cnt {
        for hi in 0..cur_hg {
            let local_hkv = hi / gqa_ratio;
            let kv_head = (b * cur_hkv + local_hkv) * cur_bc * d_head;
            for qi in 0..cur_br {
                let row_idx = (b * cur_hg + hi) * cur_br + qi;
                let s_base = row_idx * cur_bc;
                let o_base = row_idx * d_head;

                let mut m_block = f32::NEG_INFINITY;
                for &sc in &s_sram[s_base..s_base + cur_bc] {
                    if sc > m_block {
                        m_block = sc;
                    }
                }
                let m_prev = m_i[row_idx];
                let m_new = m_prev.max(m_block);
                if !m_new.is_finite() {
                    m_i[row_idx] = f32::NEG_INFINITY;
                    l_i[row_idx] = 0.0;
                    continue;
                }
                let alpha = if m_prev.is_finite() {
                    (m_prev - m_new).exp()
                } else {
                    0.0f32
                };
                let mut l_new = l_i[row_idx] * alpha;
                if alpha != 1.0 {
                    for slot in &mut o_acc[o_base..o_base + d_head] {
                        *slot *= alpha;
                    }
                }
                for ki in 0..cur_bc {
                    let sc = s_sram[s_base + ki];
                    if !sc.is_finite() {
                        continue;
                    }
                    let p_raw = (sc - m_new).exp();
                    let p_mat = if quantize_p {
                        quantize_f32_to_f16(p_raw)
                    } else {
                        p_raw
                    };
                    l_new += p_mat;
                    if p_mat != 0.0 {
                        let v_row = kv_head + ki * d_head;
                        for r in 0..d_head {
                            o_acc[o_base + r] += p_mat * v_sram[v_row + r];
                        }
                    }
                }
                m_i[row_idx] = m_new;
                l_i[row_idx] = l_new;
            }
        }
    }

    // Record accurate FlashAttention-2 tile MACs (Q@K^T + P@V) and online-softmax elemwise ops.
    let tile_macs = (rows as u64)
        .saturating_mul(cur_bc as u64)
        .saturating_mul(d_head as u64)
        .saturating_mul(2);
    let tile_elemwise = (rows as u64)
        .saturating_mul(cur_bc as u64)
        .saturating_mul(6)
        .saturating_add((rows as u64).saturating_mul(d_head as u64).saturating_mul(2));
    sram.record_macs(false, tile_macs);
    sram.record_elemwise(tile_elemwise);

    // Persist updated (O_acc, m_i, l_i) strictly inside H14SramModel.
    sram.write_scratch_f32(
        sc_off + layout.off_o_acc,
        layout.len_o_acc,
        &o_acc,
    )?;
    sram.write_scratch_f32(sc_off + layout.off_m, layout.len_m, &m_i)?;
    sram.write_scratch_f32(sc_off + layout.off_l, layout.len_l, &l_i)?;

    if !is_last_kv {
        *active_k_accum = Some(ActiveKAccum {
            node_id,
            m_range: bindings.m_range,
            n_range: bindings.n_range,
            next_k_start: kv_end,
            phys_sram_offset: sc_off,
            aligned_bytes: sc_bytes,
            kind: ActiveAccumKind::FlashAttn {
                q_phys_offset: bindings.src0.0,
                q_aligned_bytes: bindings.src0.1,
                tile_bc,
            },
        });
        return Ok(());
    }

    *active_k_accum = None;

    // Final KV block: normalize O_tile = O_acc / l_i, write to dst SRAM, DMA-store to Host BO.
    let mut out_tile = vec![0.0f32; o_elems];
    for (row_idx, &l_val) in l_i.iter().enumerate().take(rows) {
        let inv_l = if l_val > 0.0 {
            1.0f32 / l_val
        } else {
            0.0f32
        };
        let base = row_idx * d_head;
        for r in 0..d_head {
            out_tile[base + r] = quantize_for_dtype(o_acc[base + r] * inv_l, out_d.dtype);
        }
    }
    sram.write_tensor(
        bindings.dst.0,
        bindings.dst.1,
        q_tile_shape,
        out_d.dtype,
        &out_tile,
    )?;
    let dma_out = sram.dma_store_tensor(bindings.dst.0, bindings.dst.1, q_tile_shape, out_d.dtype)?;

    let out_numel = checked_sim_numel(out_d.shape, "flash_attn output")?;
    let out_full = host_bo
        .entry(op.output)
        .or_insert_with(|| vec![0.0f32; out_numel]);
    if out_full.len() != out_numel {
        return Err(SimError::ShapeMismatch(format!(
            "tile {} FlashAttention output buffer len {} != expected {out_numel}",
            bindings.tile_index,
            out_full.len()
        )));
    }
    for b in 0..b_cnt {
        for hi in 0..cur_hg {
            let hq = h0 + hi;
            for qi in 0..cur_br {
                let src_base = ((b * cur_hg + hi) * cur_br + qi) * d_head;
                let dst_base = ((b * h_q + hq) * s_q + (q0 + qi)) * d_head;
                out_full[dst_base..dst_base + d_head]
                    .copy_from_slice(&dma_out[src_base..src_base + d_head]);
            }
        }
    }

    Ok(())
}

fn quantized_matmul_dims_from_meta(
    op: &QuantizedMatMulOp,
    inp_shape: TensorShape,
    wt_shape: TensorShape,
    wt_dtype: DType,
    sz_shape: TensorShape,
    sz_dtype: DType,
    out_shape: TensorShape,
) -> Result<(MatMulTileDims, usize, usize), SimError> {
    if !wt_dtype.is_quantized_int4() {
        return Err(SimError::ShapeMismatch(format!(
            "QuantizedMatMul weight_q4 must be Int4Sym or UInt4Asym, got {wt_dtype:?}"
        )));
    }
    if sz_dtype != DType::Fp16 {
        return Err(SimError::ShapeMismatch(format!(
            "QuantizedMatMul scale_zero must be Fp16, got {sz_dtype:?}"
        )));
    }
    let dims = match op.form {
        MatMulForm::Conv1x1 => {
            let expected_out =
                TensorShape::nchw(inp_shape.n, wt_shape.n, inp_shape.h, inp_shape.w);
            if wt_shape.c != inp_shape.c
                || wt_shape.h != 1
                || wt_shape.w != 1
                || out_shape != expected_out
            {
                return Err(SimError::ShapeMismatch(
                    "QuantizedMatMul Conv1x1 incompatible shapes".to_string(),
                ));
            }
            MatMulTileDims {
                batch: inp_shape.n,
                m: inp_shape
                    .h
                    .checked_mul(inp_shape.w)
                    .ok_or_else(|| SimError::ShapeMismatch("qmatmul spatial overflow".into()))?,
                n: wt_shape.n,
                k: inp_shape.c,
            }
        }
        MatMulForm::MatMul => {
            let (wt_k, wt_n) = if op.transpose_rhs {
                (wt_shape.w, wt_shape.h)
            } else {
                (wt_shape.h, wt_shape.w)
            };
            let expected_out = TensorShape::nchw(inp_shape.n, inp_shape.c, inp_shape.h, wt_n);
            if wt_shape.n != 1 || wt_shape.c != 1 || wt_k != inp_shape.w || out_shape != expected_out
            {
                return Err(SimError::ShapeMismatch(
                    "QuantizedMatMul MatMul incompatible shapes".to_string(),
                ));
            }
            MatMulTileDims {
                batch: inp_shape
                    .n
                    .checked_mul(inp_shape.c)
                    .ok_or_else(|| SimError::ShapeMismatch("qmatmul batch overflow".into()))?,
                m: inp_shape.h,
                n: wt_n,
                k: inp_shape.w,
            }
        }
    };
    let group_elems = op.group_size.resolve(dims.k);
    if group_elems == 0 || !dims.k.is_multiple_of(group_elems) {
        return Err(SimError::ShapeMismatch(format!(
            "QuantizedMatMul K={} not divisible by group_size={group_elems}",
            dims.k
        )));
    }
    let k_groups = dims.k / group_elems;
    let sz_planes = if wt_dtype == DType::UInt4Asym { 2 } else { 1 };
    let expected_sz = TensorShape::nchw(1, k_groups, sz_planes, dims.n);
    if sz_shape != expected_sz {
        return Err(SimError::ShapeMismatch(format!(
            "QuantizedMatMul scale_zero shape {:?} != expected {:?}",
            sz_shape.dims(),
            expected_sz.dims()
        )));
    }
    Ok((dims, group_elems, sz_planes))
}

#[allow(clippy::too_many_arguments)]
fn execute_quantized_matmul_3d_tile(
    meta_map: &BTreeMap<TensorId, TensorMeta>,
    node_id: NodeId,
    op: &QuantizedMatMulOp,
    bindings: &TileSramBindings,
    host_bo: &mut BTreeMap<TensorId, Vec<f32>>,
    active_k_accum: &mut Option<ActiveKAccum>,
    sram: &mut H14SramModel,
) -> Result<(), SimError> {
    let inp_d = meta_map
        .get(&op.input)
        .copied()
        .ok_or(SimError::MissingTensorData(op.input))?;
    let wt_d = meta_map
        .get(&op.weight_q4)
        .copied()
        .ok_or(SimError::MissingTensorData(op.weight_q4))?;
    let sz_d = meta_map
        .get(&op.scale_zero)
        .copied()
        .ok_or(SimError::MissingTensorData(op.scale_zero))?;
    let out_d = meta_map
        .get(&op.output)
        .copied()
        .ok_or(SimError::MissingTensorData(op.output))?;

    let (dims, group_elems, sz_planes) = quantized_matmul_dims_from_meta(
        op,
        inp_d.shape,
        wt_d.shape,
        wt_d.dtype,
        sz_d.shape,
        sz_d.dtype,
        out_d.shape,
    )?;

    let (m0, cur_m) = (bindings.m_range.start, bindings.m_range.len);
    let (n0, cur_n) = (bindings.n_range.start, bindings.n_range.len);
    let (k0, cur_k) = (bindings.k_range.start, bindings.k_range.len);
    let _m_end = checked_tile_range(m0, cur_m, dims.m, bindings.tile_index, "qmm_m")?;
    let _n_end = checked_tile_range(n0, cur_n, dims.n, bindings.tile_index, "qmm_n")?;
    let k_end = checked_tile_range(k0, cur_k, dims.k, bindings.tile_index, "qmm_k")?;
    let is_last_k = k_end == dims.k;
    let asym = wt_d.dtype == DType::UInt4Asym;

    let (g_start, tile_k_groups, local_group_elems) =
        if op.group_size == QuantGroupSize::PerChannel {
            (0usize, 1usize, cur_k)
        } else {
            if !k0.is_multiple_of(group_elems) || !cur_k.is_multiple_of(group_elems) {
                return Err(SimError::ShapeMismatch(format!(
                    "tile {} QuantizedMatMul K-range {k0}..{k_end} not aligned to group_size={group_elems}",
                    bindings.tile_index
                )));
            }
            (k0 / group_elems, cur_k / group_elems, group_elems)
        };

    let (wt_off, wt_bytes) = bindings.src1.ok_or(SimError::MissingAllocation {
        tile_index: bindings.tile_index,
        tensor_id: op.weight_q4,
    })?;
    let (sz_off, sz_bytes) = bindings.src2.ok_or(SimError::MissingAllocation {
        tile_index: bindings.tile_index,
        tensor_id: op.scale_zero,
    })?;

    if bindings.accumulate_partial {
        let (acc_off, acc_bytes) = bindings.scratch.ok_or_else(|| {
            SimError::UnsupportedSchedule(format!(
                "tile {} QuantizedMatMul K-split accumulate_partial missing SRAM accumulator",
                bindings.tile_index
            ))
        })?;
        let prev = active_k_accum.ok_or_else(|| {
            SimError::UnsupportedSchedule(format!(
                "tile {} QuantizedMatMul set accumulate_partial without active K-split accumulator",
                bindings.tile_index
            ))
        })?;
        if prev.next_k_start != k0 {
            return Err(SimError::UnsupportedSchedule(format!(
                "tile {} QuantizedMatMul K-split starts at k0={k0}, expected contiguous {}",
                bindings.tile_index, prev.next_k_start
            )));
        }
        if prev.node_id != node_id
            || prev.m_range != bindings.m_range
            || prev.n_range != bindings.n_range
            || prev.phys_sram_offset != acc_off
            || prev.aligned_bytes != acc_bytes
            || prev.kind != ActiveAccumKind::QuantMatMulF32
        {
            return Err(SimError::UnsupportedSchedule(format!(
                "tile {} QuantizedMatMul K-split accumulator shifted in SRAM",
                bindings.tile_index
            )));
        }
    } else if k0 != 0 {
        return Err(SimError::UnsupportedSchedule(format!(
            "tile {} non-partial QuantizedMatMul K-slice must start at k0=0, got k0={k0}",
            bindings.tile_index
        )));
    }

    let inp_full = host_bo
        .get(&op.input)
        .ok_or(SimError::MissingTensorData(op.input))?;
    let wt_full = host_bo
        .get(&op.weight_q4)
        .ok_or(SimError::MissingTensorData(op.weight_q4))?;
    let sz_full = host_bo
        .get(&op.scale_zero)
        .ok_or(SimError::MissingTensorData(op.scale_zero))?;
    let expected_inp = checked_sim_numel(inp_d.shape, "qmatmul input")?;
    let expected_wt = checked_sim_numel(wt_d.shape, "qmatmul weight_q4")?;
    let expected_sz = checked_sim_numel(sz_d.shape, "qmatmul scale_zero")?;
    if inp_full.len() != expected_inp
        || wt_full.len() != expected_wt
        || sz_full.len() != expected_sz
    {
        return Err(SimError::ShapeMismatch(format!(
            "tile {} QuantizedMatMul host_bo length mismatch",
            bindings.tile_index
        )));
    }

    let inp_tile_elems = checked_sim_elem_count(dims.batch * cur_m * cur_k, "qmm inp_tile")?;
    let mut inp_tile = vec![0.0f32; inp_tile_elems];
    match op.form {
        MatMulForm::Conv1x1 => {
            let spatial = inp_d.shape.h * inp_d.shape.w;
            for b in 0..dims.batch {
                for mi in 0..cur_m {
                    let s = m0 + mi;
                    for ki in 0..cur_k {
                        let ci = k0 + ki;
                        inp_tile[(b * cur_m + mi) * cur_k + ki] =
                            inp_full[(b * dims.k + ci) * spatial + s];
                    }
                }
            }
        }
        MatMulForm::MatMul => {
            for bh in 0..dims.batch {
                let a_base = bh * dims.m * dims.k;
                for mi in 0..cur_m {
                    for ki in 0..cur_k {
                        inp_tile[(bh * cur_m + mi) * cur_k + ki] =
                            inp_full[a_base + (m0 + mi) * dims.k + (k0 + ki)];
                    }
                }
            }
        }
    }

    let wt_tile_elems = checked_sim_elem_count(cur_n * cur_k, "qmm wt_tile")?;
    let mut wt_tile = vec![0.0f32; wt_tile_elems];
    match op.form {
        MatMulForm::Conv1x1 => {
            for ni in 0..cur_n {
                let co = n0 + ni;
                for ki in 0..cur_k {
                    wt_tile[ni * cur_k + ki] = wt_full[co * dims.k + (k0 + ki)];
                }
            }
        }
        MatMulForm::MatMul => {
            for ni in 0..cur_n {
                let j = n0 + ni;
                for ki in 0..cur_k {
                    let p = k0 + ki;
                    wt_tile[ni * cur_k + ki] = if op.transpose_rhs {
                        wt_full[j * dims.k + p]
                    } else {
                        wt_full[p * dims.n + j]
                    };
                }
            }
        }
    }

    let sz_tile_elems = checked_sim_elem_count(tile_k_groups * sz_planes * cur_n, "qmm sz_tile")?;
    let mut sz_tile = vec![0.0f32; sz_tile_elems];
    for lg in 0..tile_k_groups {
        let g = g_start + lg;
        for p in 0..sz_planes {
            for ni in 0..cur_n {
                sz_tile[(lg * sz_planes + p) * cur_n + ni] =
                    sz_full[(g * sz_planes + p) * dims.n + (n0 + ni)];
            }
        }
    }

    let inp_tile_shape = TensorShape::nchw(dims.batch, 1, cur_m, cur_k);
    let wt_tile_shape = TensorShape::nchw(1, 1, cur_n, cur_k);
    let sz_tile_shape = TensorShape::nchw(1, tile_k_groups, sz_planes, cur_n);

    // DMA-load activations, packed 4-bit weights, and FP16 scale/zero BEFORE reading back from SRAM.
    sram.dma_load_tensor(
        bindings.src0.0,
        bindings.src0.1,
        inp_tile_shape,
        inp_d.dtype,
        &inp_tile,
    )?;
    sram.dma_load_tensor(wt_off, wt_bytes, wt_tile_shape, wt_d.dtype, &wt_tile)?;
    sram.dma_load_tensor(sz_off, sz_bytes, sz_tile_shape, sz_d.dtype, &sz_tile)?;

    let inp_sram = sram.read_tensor(bindings.src0.0, bindings.src0.1, inp_tile_shape, inp_d.dtype)?;
    let wt_sram = sram.read_tensor(wt_off, wt_bytes, wt_tile_shape, wt_d.dtype)?;
    let sz_sram = sram.read_tensor(sz_off, sz_bytes, sz_tile_shape, sz_d.dtype)?;

    let acc_len = checked_sim_elem_count(dims.batch * cur_m * cur_n, "qmm acc_len")?;
    let mut tile_acc_f32 = if bindings.accumulate_partial {
        let (acc_off, acc_bytes) = bindings.scratch.expect("checked above");
        sram.read_scratch_f32(acc_off, acc_bytes, acc_len)?
    } else {
        let init = vec![0.0f32; acc_len];
        if let Some((acc_off, acc_bytes)) = bindings.scratch {
            sram.write_scratch_f32(acc_off, acc_bytes, &init)?;
            sram.read_scratch_f32(acc_off, acc_bytes, acc_len)?
        } else {
            init
        }
    };

    for bh in 0..dims.batch {
        for mi in 0..cur_m {
            for ni in 0..cur_n {
                let acc_slot = (bh * cur_m + mi) * cur_n + ni;
                let mut sum = tile_acc_f32[acc_slot];
                for ki in 0..cur_k {
                    let lg = ki / local_group_elems;
                    let q = wt_sram[ni * cur_k + ki];
                    let s = sz_sram[(lg * sz_planes) * cur_n + ni];
                    let neg_zp_s = if asym {
                        sz_sram[(lg * 2 + 1) * cur_n + ni]
                    } else {
                        0.0f32
                    };
                    let w_hat = quantize_f32_to_f16(q * s + neg_zp_s);
                    let a = inp_sram[(bh * cur_m + mi) * cur_k + ki];
                    sum += a * w_hat;
                }
                tile_acc_f32[acc_slot] = sum;
            }
        }
    }

    let tile_macs = (dims.batch as u64)
        .saturating_mul(cur_m as u64)
        .saturating_mul(cur_n as u64)
        .saturating_mul(cur_k as u64);
    sram.record_int4_dequant_macs(tile_macs);

    if let Some((acc_off, acc_bytes)) = bindings.scratch {
        sram.write_scratch_f32(acc_off, acc_bytes, &tile_acc_f32)?;
    }

    if !is_last_k {
        let (acc_off, acc_bytes) = bindings.scratch.ok_or_else(|| {
            SimError::UnsupportedSchedule(format!(
                "tile {} QuantizedMatMul non-last K-tile missing SRAM accumulator",
                bindings.tile_index
            ))
        })?;
        *active_k_accum = Some(ActiveKAccum {
            node_id,
            m_range: bindings.m_range,
            n_range: bindings.n_range,
            next_k_start: k_end,
            phys_sram_offset: acc_off,
            aligned_bytes: acc_bytes,
            kind: ActiveAccumKind::QuantMatMulF32,
        });
        return Ok(());
    }

    *active_k_accum = None;

    let global_scale = op.act_scale * op.weight_global_scale;
    let out_tile: Vec<f32> = tile_acc_f32
        .iter()
        .map(|&sum| quantize_for_dtype(sum * global_scale, out_d.dtype))
        .collect();
    let out_tile_shape = TensorShape::nchw(dims.batch, 1, cur_m, cur_n);
    sram.write_tensor(
        bindings.dst.0,
        bindings.dst.1,
        out_tile_shape,
        out_d.dtype,
        &out_tile,
    )?;
    let dma_out = sram.dma_store_tensor(bindings.dst.0, bindings.dst.1, out_tile_shape, out_d.dtype)?;

    let out_numel = checked_sim_numel(out_d.shape, "qmatmul output")?;
    let out_full = host_bo
        .entry(op.output)
        .or_insert_with(|| vec![0.0f32; out_numel]);
    if out_full.len() != out_numel {
        return Err(SimError::ShapeMismatch(format!(
            "tile {} QuantizedMatMul output buffer len {} != expected {out_numel}",
            bindings.tile_index,
            out_full.len()
        )));
    }
    for bh in 0..dims.batch {
        for mi in 0..cur_m {
            for ni in 0..cur_n {
                let full_idx =
                    matmul_output_flat_index(op.form, out_d.shape, bh, m0 + mi, n0 + ni);
                out_full[full_idx] = dma_out[(bh * cur_m + mi) * cur_n + ni];
            }
        }
    }

    Ok(())
}

fn execute_dwconv1d_channel_tile(
    meta_map: &BTreeMap<TensorId, TensorMeta>,
    op: &DepthwiseConv1dOp,
    bindings: &TileSramBindings,
    host_bo: &mut BTreeMap<TensorId, Vec<f32>>,
    sram: &mut H14SramModel,
) -> Result<(), SimError> {
    let inp_d = meta_map
        .get(&op.input)
        .copied()
        .ok_or(SimError::MissingTensorData(op.input))?;
    let wt_d = meta_map
        .get(&op.weight)
        .copied()
        .ok_or(SimError::MissingTensorData(op.weight))?;
    let out_d = meta_map
        .get(&op.output)
        .copied()
        .ok_or(SimError::MissingTensorData(op.output))?;

    let (c0, cur_c) = (bindings.n_range.start, bindings.n_range.len);
    let c_end = checked_tile_range(c0, cur_c, inp_d.shape.c, bindings.tile_index, "dwconv_c")?;
    if inp_d.shape.n != out_d.shape.n
        || inp_d.shape.c != out_d.shape.c
        || inp_d.shape.h != out_d.shape.h
        || wt_d.shape != TensorShape::nchw(inp_d.shape.c, 1, 1, op.kernel_size)
    {
        return Err(SimError::ShapeMismatch(format!(
            "tile {} DepthwiseConv1d incompatible tensor shapes",
            bindings.tile_index
        )));
    }
    let inp_full = host_bo
        .get(&op.input)
        .ok_or(SimError::MissingTensorData(op.input))?;
    let wt_full = host_bo
        .get(&op.weight)
        .ok_or(SimError::MissingTensorData(op.weight))?;

    let inp_tile_shape = TensorShape::nchw(inp_d.shape.n, cur_c, inp_d.shape.h, inp_d.shape.w);
    let wt_tile_shape = TensorShape::nchw(cur_c, 1, 1, op.kernel_size);
    let out_tile_shape = TensorShape::nchw(out_d.shape.n, cur_c, out_d.shape.h, out_d.shape.w);

    let inp_slice = slice_tensor_along_axis(inp_d.shape, inp_full, TensorAxis::C, c0, cur_c)?;
    let wt_slice = slice_tensor_along_axis(wt_d.shape, wt_full, TensorAxis::N, c0, cur_c)?;

    let (wt_off, wt_bytes) = bindings.src1.ok_or(SimError::MissingAllocation {
        tile_index: bindings.tile_index,
        tensor_id: op.weight,
    })?;

    sram.dma_load_tensor(
        bindings.src0.0,
        bindings.src0.1,
        inp_tile_shape,
        inp_d.dtype,
        &inp_slice,
    )?;
    sram.dma_load_tensor(wt_off, wt_bytes, wt_tile_shape, wt_d.dtype, &wt_slice)?;

    let bias_spec = match op.bias {
        Some(bid) => {
            let bd = meta_map
                .get(&bid)
                .copied()
                .ok_or(SimError::MissingTensorData(bid))?;
            let b_full = host_bo.get(&bid).ok_or(SimError::MissingTensorData(bid))?;
            if b_full.len() < c_end {
                return Err(SimError::ShapeMismatch(format!(
                    "tile {} DepthwiseConv1d bias len {} < c_end {c_end}",
                    bindings.tile_index,
                    b_full.len()
                )));
            }
            let (b_off, b_bytes) = bindings.src2.ok_or(SimError::MissingAllocation {
                tile_index: bindings.tile_index,
                tensor_id: bid,
            })?;
            let b_shape = TensorShape::channel_vec(cur_c);
            sram.dma_load_tensor(b_off, b_bytes, b_shape, bd.dtype, &b_full[c0..c_end])?;
            Some((b_off, b_bytes, b_shape, bd.dtype))
        }
        None => None,
    };

    if let Some((sc_off, sc_bytes)) = bindings.scratch {
        sram.touch_scratch(sc_off, sc_bytes)?;
    }

    let inp_sram = sram.read_tensor(
        bindings.src0.0,
        bindings.src0.1,
        inp_tile_shape,
        inp_d.dtype,
    )?;
    let wt_sram = sram.read_tensor(wt_off, wt_bytes, wt_tile_shape, wt_d.dtype)?;
    let bias_sram = match bias_spec {
        Some((b_off, b_bytes, b_shape, b_dtype)) => {
            Some(sram.read_tensor(b_off, b_bytes, b_shape, b_dtype)?)
        }
        None => None,
    };

    let (out_vals, macs, elemwise) = compute_dwconv1d_h14(
        op,
        inp_tile_shape,
        inp_d.dtype,
        &inp_sram,
        wt_d.dtype,
        &wt_sram,
        bias_sram.as_deref(),
        out_tile_shape,
        out_d.dtype,
    )?;
    let is_int8 = inp_d.dtype == DType::Int8 && wt_d.dtype == DType::Int8;
    sram.record_macs(is_int8, macs);
    sram.record_elemwise(elemwise);

    sram.write_tensor(
        bindings.dst.0,
        bindings.dst.1,
        out_tile_shape,
        out_d.dtype,
        &out_vals,
    )?;
    let dma_out =
        sram.dma_store_tensor(bindings.dst.0, bindings.dst.1, out_tile_shape, out_d.dtype)?;

    let out_numel = checked_sim_numel(out_d.shape, "dwconv1d output")?;
    let out_full = host_bo
        .entry(op.output)
        .or_insert_with(|| vec![0.0f32; out_numel]);
    if out_full.len() != out_numel {
        return Err(SimError::ShapeMismatch(format!(
            "tile {} DepthwiseConv1d output len {} != expected {out_numel}",
            bindings.tile_index,
            out_full.len()
        )));
    }
    scatter_tensor_along_axis(
        out_d.shape,
        out_full,
        TensorAxis::C,
        c0,
        out_tile_shape,
        &dma_out,
    )?;

    Ok(())
}

fn execute_layernorm_slice_tile(
    meta_map: &BTreeMap<TensorId, TensorMeta>,
    op: &LayerNormOp,
    bindings: &TileSramBindings,
    host_bo: &mut BTreeMap<TensorId, Vec<f32>>,
    sram: &mut H14SramModel,
) -> Result<(), SimError> {
    let inp_d = meta_map
        .get(&op.input)
        .copied()
        .ok_or(SimError::MissingTensorData(op.input))?;
    let out_d = meta_map
        .get(&op.output)
        .copied()
        .ok_or(SimError::MissingTensorData(op.output))?;
    if inp_d.shape != out_d.shape {
        return Err(SimError::ShapeMismatch(format!(
            "tile {} LayerNorm input/output shape mismatch",
            bindings.tile_index
        )));
    }
    let total_len = checked_sim_numel(inp_d.shape, "layernorm input")?;
    let inp_full = host_bo
        .get(&op.input)
        .ok_or(SimError::MissingTensorData(op.input))?;
    if inp_full.len() != total_len {
        return Err(SimError::ShapeMismatch(format!(
            "tile {} LayerNorm input len {} != expected {total_len}",
            bindings.tile_index,
            inp_full.len()
        )));
    }

    let (outer, axis_len, inner) = axis_strides(inp_d.shape, op.axis);
    let total_slices = outer
        .checked_mul(inner)
        .ok_or_else(|| SimError::ShapeMismatch("layernorm total_slices overflow".to_string()))?;
    let (s0, cur_s) = (bindings.m_range.start, bindings.m_range.len);
    let s_end = checked_tile_range(s0, cur_s, total_slices, bindings.tile_index, "ln_slices")?;
    let slice_elems = cur_s
        .checked_mul(axis_len)
        .ok_or_else(|| SimError::ShapeMismatch("layernorm slice_elems overflow".to_string()))?;
    let slice_elems = checked_sim_elem_count(slice_elems, "layernorm slice")?;
    let mut slice_in = Vec::with_capacity(slice_elems);
    for s in s0..s_end {
        let o = s / inner;
        let inn = s % inner;
        let base = o * axis_len * inner + inn;
        for a in 0..axis_len {
            slice_in.push(inp_full[base + a * inner]);
        }
    }

    let slice_shape = TensorShape::nchw(1, 1, 1, slice_elems);
    let param_shape = TensorShape::channel_vec(axis_len);

    // DMA-load input, gamma, and beta into their dedicated H14 SRAM slots (no host bypass!)
    // BEFORE reading them back so any SRAM offset aliasing immediately corrupts live bytes.
    sram.dma_load_tensor(
        bindings.src0.0,
        bindings.src0.1,
        slice_shape,
        inp_d.dtype,
        &slice_in,
    )?;

    let gamma_spec = match op.gamma {
        Some(gid) => {
            let gd = meta_map
                .get(&gid)
                .copied()
                .ok_or(SimError::MissingTensorData(gid))?;
            let gv = host_bo.get(&gid).ok_or(SimError::MissingTensorData(gid))?;
            if gv.len() != axis_len {
                return Err(SimError::ShapeMismatch(format!(
                    "tile {} LayerNorm gamma len {} != axis_len {axis_len}",
                    bindings.tile_index,
                    gv.len()
                )));
            }
            let (g_off, g_bytes) = bindings.src1.ok_or(SimError::MissingAllocation {
                tile_index: bindings.tile_index,
                tensor_id: gid,
            })?;
            sram.dma_load_tensor(g_off, g_bytes, param_shape, gd.dtype, gv)?;
            Some((g_off, g_bytes, gd.dtype))
        }
        None => None,
    };
    let beta_spec = match op.beta {
        Some(bid) => {
            let bd = meta_map
                .get(&bid)
                .copied()
                .ok_or(SimError::MissingTensorData(bid))?;
            let (b_off, b_bytes) = bindings.src2.ok_or(SimError::MissingAllocation {
                tile_index: bindings.tile_index,
                tensor_id: bid,
            })?;
            if op.beta != op.gamma {
                let bv = host_bo.get(&bid).ok_or(SimError::MissingTensorData(bid))?;
                if bv.len() != axis_len {
                    return Err(SimError::ShapeMismatch(format!(
                        "tile {} LayerNorm beta len {} != axis_len {axis_len}",
                        bindings.tile_index,
                        bv.len()
                    )));
                }
                sram.dma_load_tensor(b_off, b_bytes, param_shape, bd.dtype, bv)?;
            }
            Some((b_off, b_bytes, bd.dtype))
        }
        None => None,
    };

    if let Some((sc_off, sc_bytes)) = bindings.scratch {
        sram.touch_scratch(sc_off, sc_bytes)?;
    }

    let in_sram = sram.read_tensor(bindings.src0.0, bindings.src0.1, slice_shape, inp_d.dtype)?;
    let gamma = match gamma_spec {
        Some((g_off, g_bytes, g_dtype)) => {
            Some(sram.read_tensor(g_off, g_bytes, param_shape, g_dtype)?)
        }
        None => None,
    };
    let beta = match beta_spec {
        Some((b_off, b_bytes, b_dtype)) => {
            Some(sram.read_tensor(b_off, b_bytes, param_shape, b_dtype)?)
        }
        None => None,
    };

    let tile_ln = LayerNormOp {
        axis: TensorAxis::W,
        ..*op
    };
    let ln_shape = TensorShape::nchw(1, 1, cur_s, axis_len);
    let out_vals = compute_layernorm_h14(
        &tile_ln,
        ln_shape,
        &in_sram,
        gamma.as_deref(),
        beta.as_deref(),
        out_d.dtype,
    );
    sram.record_elemwise((in_sram.len() as u64).saturating_mul(8));

    sram.write_tensor(
        bindings.dst.0,
        bindings.dst.1,
        slice_shape,
        out_d.dtype,
        &out_vals,
    )?;
    let dma_out = sram.dma_store_tensor(bindings.dst.0, bindings.dst.1, slice_shape, out_d.dtype)?;

    let out_full = host_bo
        .entry(op.output)
        .or_insert_with(|| vec![0.0f32; total_len]);
    if out_full.len() != total_len {
        return Err(SimError::ShapeMismatch(format!(
            "tile {} LayerNorm output len {} != expected {total_len}",
            bindings.tile_index,
            out_full.len()
        )));
    }
    for local_s in 0..cur_s {
        let s = s0 + local_s;
        let o = s / inner;
        let inn = s % inner;
        let base = o * axis_len * inner + inn;
        for a in 0..axis_len {
            out_full[base + a * inner] = dma_out[local_s * axis_len + a];
        }
    }
    Ok(())
}

fn execute_softmax_slice_tile(
    meta_map: &BTreeMap<TensorId, TensorMeta>,
    op: &SoftmaxOp,
    bindings: &TileSramBindings,
    host_bo: &mut BTreeMap<TensorId, Vec<f32>>,
    sram: &mut H14SramModel,
) -> Result<(), SimError> {
    let inp_d = meta_map
        .get(&op.input)
        .copied()
        .ok_or(SimError::MissingTensorData(op.input))?;
    let out_d = meta_map
        .get(&op.output)
        .copied()
        .ok_or(SimError::MissingTensorData(op.output))?;
    if inp_d.shape != out_d.shape {
        return Err(SimError::ShapeMismatch(format!(
            "tile {} Softmax input/output shape mismatch",
            bindings.tile_index
        )));
    }
    let total_len = checked_sim_numel(inp_d.shape, "softmax input")?;
    let inp_full = host_bo
        .get(&op.input)
        .ok_or(SimError::MissingTensorData(op.input))?;
    if inp_full.len() != total_len {
        return Err(SimError::ShapeMismatch(format!(
            "tile {} Softmax input len {} != expected {total_len}",
            bindings.tile_index,
            inp_full.len()
        )));
    }

    let (outer, axis_len, inner) = axis_strides(inp_d.shape, op.axis);
    let total_slices = outer
        .checked_mul(inner)
        .ok_or_else(|| SimError::ShapeMismatch("softmax total_slices overflow".to_string()))?;
    let (s0, cur_s) = (bindings.m_range.start, bindings.m_range.len);
    let s_end = checked_tile_range(s0, cur_s, total_slices, bindings.tile_index, "sm_slices")?;
    let slice_elems = cur_s
        .checked_mul(axis_len)
        .ok_or_else(|| SimError::ShapeMismatch("softmax slice_elems overflow".to_string()))?;
    let slice_elems = checked_sim_elem_count(slice_elems, "softmax slice")?;
    let mut slice_in = Vec::with_capacity(slice_elems);
    for s in s0..s_end {
        let o = s / inner;
        let inn = s % inner;
        let base = o * axis_len * inner + inn;
        for a in 0..axis_len {
            slice_in.push(inp_full[base + a * inner]);
        }
    }

    let slice_shape = TensorShape::nchw(1, 1, 1, slice_elems);
    sram.dma_load_tensor(
        bindings.src0.0,
        bindings.src0.1,
        slice_shape,
        inp_d.dtype,
        &slice_in,
    )?;
    if let Some((sc_off, sc_bytes)) = bindings.scratch {
        sram.touch_scratch(sc_off, sc_bytes)?;
    }
    let in_sram = sram.read_tensor(bindings.src0.0, bindings.src0.1, slice_shape, inp_d.dtype)?;

    let scale = f64::from(op.scale);
    let h_dim = inp_d.shape.h;
    let mut out_vals = vec![0.0f32; in_sram.len()];
    for local_s in 0..cur_s {
        let s = s0 + local_s;
        let o = s / inner;
        let row_h = if op.causal_mask { o % h_dim } else { axis_len };
        let base = local_s * axis_len;

        let mut max_v = f64::NEG_INFINITY;
        for a in 0..axis_len {
            if op.causal_mask && a > row_h {
                continue;
            }
            let v = f64::from(in_sram[base + a]) * scale;
            if v > max_v {
                max_v = v;
            }
        }
        let mut exps = vec![0.0f64; axis_len];
        let mut sum = 0.0f64;
        for (a, slot) in exps.iter_mut().enumerate() {
            if op.causal_mask && a > row_h {
                continue;
            }
            let e = (f64::from(in_sram[base + a]) * scale - max_v).exp();
            *slot = e;
            sum += e;
        }
        let inv_sum = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        for (a, &e) in exps.iter().enumerate() {
            out_vals[base + a] = quantize_for_dtype((e * inv_sum) as f32, out_d.dtype);
        }
    }

    sram.record_elemwise((in_sram.len() as u64).saturating_mul(6));
    sram.write_tensor(
        bindings.dst.0,
        bindings.dst.1,
        slice_shape,
        out_d.dtype,
        &out_vals,
    )?;
    let dma_out = sram.dma_store_tensor(bindings.dst.0, bindings.dst.1, slice_shape, out_d.dtype)?;

    let out_full = host_bo
        .entry(op.output)
        .or_insert_with(|| vec![0.0f32; total_len]);
    if out_full.len() != total_len {
        return Err(SimError::ShapeMismatch(format!(
            "tile {} Softmax output len {} != expected {total_len}",
            bindings.tile_index,
            out_full.len()
        )));
    }
    for local_s in 0..cur_s {
        let s = s0 + local_s;
        let o = s / inner;
        let inn = s % inner;
        let base = o * axis_len * inner + inn;
        for a in 0..axis_len {
            out_full[base + a * inner] = dma_out[local_s * axis_len + a];
        }
    }
    Ok(())
}

fn execute_activation_slice_tile(
    meta_map: &BTreeMap<TensorId, TensorMeta>,
    op: &ActivationOp,
    bindings: &TileSramBindings,
    host_bo: &mut BTreeMap<TensorId, Vec<f32>>,
    sram: &mut H14SramModel,
) -> Result<(), SimError> {
    let inp_d = meta_map
        .get(&op.input)
        .copied()
        .ok_or(SimError::MissingTensorData(op.input))?;
    let out_d = meta_map
        .get(&op.output)
        .copied()
        .ok_or(SimError::MissingTensorData(op.output))?;
    if inp_d.shape != out_d.shape {
        return Err(SimError::ShapeMismatch(format!(
            "tile {} Activation input/output shape mismatch",
            bindings.tile_index
        )));
    }
    let total_len = checked_sim_numel(inp_d.shape, "activation input")?;
    let inp_full = host_bo
        .get(&op.input)
        .ok_or(SimError::MissingTensorData(op.input))?;
    if inp_full.len() != total_len {
        return Err(SimError::ShapeMismatch(format!(
            "tile {} Activation input len {} != expected {total_len}",
            bindings.tile_index,
            inp_full.len()
        )));
    }

    let (e0, cur) = (bindings.m_range.start, bindings.m_range.len);
    let e_end = checked_tile_range(e0, cur, total_len, bindings.tile_index, "act_elems")?;
    let slice_shape = TensorShape::nchw(1, 1, 1, cur);

    sram.dma_load_tensor(
        bindings.src0.0,
        bindings.src0.1,
        slice_shape,
        inp_d.dtype,
        &inp_full[e0..e_end],
    )?;
    let in_sram = sram.read_tensor(bindings.src0.0, bindings.src0.1, slice_shape, inp_d.dtype)?;

    let out_vals: Vec<f32> = in_sram
        .iter()
        .map(|&x| quantize_for_dtype(eval_activation_scalar(x, op.kind, op.approx), out_d.dtype))
        .collect();
    let ops_per = match op.kind {
        ActivationKind::Relu => 1u64,
        ActivationKind::Sigmoid => 5,
        ActivationKind::Silu => 6,
        ActivationKind::GeluExact | ActivationKind::GeluTanh => 10,
    };
    sram.record_elemwise((cur as u64).saturating_mul(ops_per));

    sram.write_tensor(
        bindings.dst.0,
        bindings.dst.1,
        slice_shape,
        out_d.dtype,
        &out_vals,
    )?;
    let dma_out = sram.dma_store_tensor(bindings.dst.0, bindings.dst.1, slice_shape, out_d.dtype)?;

    let out_full = host_bo
        .entry(op.output)
        .or_insert_with(|| vec![0.0f32; total_len]);
    if out_full.len() != total_len {
        return Err(SimError::ShapeMismatch(format!(
            "tile {} Activation output len {} != expected {total_len}",
            bindings.tile_index,
            out_full.len()
        )));
    }
    out_full[e0..e_end].copy_from_slice(&dma_out);
    Ok(())
}

fn execute_residual_add_slice_tile(
    meta_map: &BTreeMap<TensorId, TensorMeta>,
    op: &ResidualAddOp,
    bindings: &TileSramBindings,
    host_bo: &mut BTreeMap<TensorId, Vec<f32>>,
    sram: &mut H14SramModel,
) -> Result<(), SimError> {
    let ld = meta_map
        .get(&op.lhs)
        .copied()
        .ok_or(SimError::MissingTensorData(op.lhs))?;
    let rd = meta_map
        .get(&op.rhs)
        .copied()
        .ok_or(SimError::MissingTensorData(op.rhs))?;
    let od = meta_map
        .get(&op.output)
        .copied()
        .ok_or(SimError::MissingTensorData(op.output))?;
    if ld.shape != od.shape {
        return Err(SimError::ShapeMismatch(format!(
            "tile {} ResidualAdd lhs/output shape mismatch",
            bindings.tile_index
        )));
    }
    let lhs_len = checked_sim_numel(ld.shape, "residual_add lhs")?;
    let rhs_len = checked_sim_numel(rd.shape, "residual_add rhs")?;
    let lhs_full = host_bo
        .get(&op.lhs)
        .ok_or(SimError::MissingTensorData(op.lhs))?;
    let rhs_full = host_bo
        .get(&op.rhs)
        .ok_or(SimError::MissingTensorData(op.rhs))?;
    if lhs_full.len() != lhs_len || rhs_full.len() != rhs_len {
        return Err(SimError::ShapeMismatch(format!(
            "tile {} ResidualAdd host_bo length mismatch",
            bindings.tile_index
        )));
    }
    let same_shape_rhs = rd.shape == ld.shape;
    if !same_shape_rhs
        && !((rd.shape.n == 1 || rd.shape.n == ld.shape.n)
            && (rd.shape.c == 1 || rd.shape.c == ld.shape.c)
            && (rd.shape.h == 1 || rd.shape.h == ld.shape.h)
            && (rd.shape.w == 1 || rd.shape.w == ld.shape.w))
    {
        return Err(SimError::ShapeMismatch(format!(
            "tile {} ResidualAdd rhs {:?} not broadcast-compatible with lhs {:?}",
            bindings.tile_index,
            rd.shape.dims(),
            ld.shape.dims()
        )));
    }

    let (e0, cur) = (bindings.m_range.start, bindings.m_range.len);
    let e_end = checked_tile_range(e0, cur, lhs_len, bindings.tile_index, "add_elems")?;
    let slice_shape = TensorShape::nchw(1, 1, 1, cur);

    // DMA-load both lhs and rhs into their dedicated H14 SRAM slots (no host bypass!)
    // BEFORE reading them back so any src0/src1 SRAM aliasing corrupts live bytes.
    sram.dma_load_tensor(
        bindings.src0.0,
        bindings.src0.1,
        slice_shape,
        ld.dtype,
        &lhs_full[e0..e_end],
    )?;

    let (rhs_off, rhs_bytes) = bindings.src1.ok_or(SimError::MissingAllocation {
        tile_index: bindings.tile_index,
        tensor_id: op.rhs,
    })?;
    let rhs_sram_shape = if same_shape_rhs {
        slice_shape
    } else {
        rd.shape
    };
    if op.rhs != op.lhs {
        let rhs_payload: &[f32] = if same_shape_rhs {
            &rhs_full[e0..e_end]
        } else {
            rhs_full
        };
        sram.dma_load_tensor(rhs_off, rhs_bytes, rhs_sram_shape, rd.dtype, rhs_payload)?;
    }

    let lhs_sram = sram.read_tensor(bindings.src0.0, bindings.src0.1, slice_shape, ld.dtype)?;
    let rhs_sram = sram.read_tensor(rhs_off, rhs_bytes, rhs_sram_shape, rd.dtype)?;

    let ls = ld.shape;
    let rs = rd.shape;
    let mut out_vals = vec![0.0f32; cur];
    for (local_i, slot) in out_vals.iter_mut().enumerate() {
        let rhs_val = if same_shape_rhs {
            rhs_sram[local_i]
        } else {
            let flat = e0 + local_i;
            let w = flat % ls.w;
            let tmp = flat / ls.w;
            let h = tmp % ls.h;
            let tmp = tmp / ls.h;
            let c = tmp % ls.c;
            let n = tmp / ls.c;
            let rn = if rs.n == 1 { 0 } else { n };
            let rc = if rs.c == 1 { 0 } else { c };
            let rh = if rs.h == 1 { 0 } else { h };
            let rw = if rs.w == 1 { 0 } else { w };
            rhs_sram[rs.flat_index(rn, rc, rh, rw)]
        };
        *slot = quantize_for_dtype(op.alpha * lhs_sram[local_i] + op.beta * rhs_val, od.dtype);
    }

    sram.record_elemwise((cur as u64).saturating_mul(3));
    sram.write_tensor(
        bindings.dst.0,
        bindings.dst.1,
        slice_shape,
        od.dtype,
        &out_vals,
    )?;
    let dma_out = sram.dma_store_tensor(bindings.dst.0, bindings.dst.1, slice_shape, od.dtype)?;

    let out_full = host_bo
        .entry(op.output)
        .or_insert_with(|| vec![0.0f32; lhs_len]);
    if out_full.len() != lhs_len {
        return Err(SimError::ShapeMismatch(format!(
            "tile {} ResidualAdd output len {} != expected {lhs_len}",
            bindings.tile_index,
            out_full.len()
        )));
    }
    out_full[e0..e_end].copy_from_slice(&dma_out);
    Ok(())
}

fn find_tile_alloc(
    tile: &ScheduledTile,
    opcode: OpOpcode,
    slot: OperandSlot,
    tid: TensorId,
) -> Result<&SramAllocation, SimError> {
    tile.allocation_for_operand(TileStrategy::PerOp3d, opcode, slot, tid)
        .ok_or(SimError::MissingAllocation {
            tile_index: tile.tile_index,
            tensor_id: tid,
        })
}

// ============================================================================
// Pure H14G Arithmetic Kernels (FP16 Binary16 + INT8 i32 MAC + FP32 Accum)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn compute_matmul_conv1x1_h14(
    op: &MatMulConv1x1Op,
    inp_shape: TensorShape,
    inp_dtype: DType,
    inp: &[f32],
    wt_shape: TensorShape,
    wt_dtype: DType,
    wt: &[f32],
    bias: Option<&[f32]>,
    out_shape: TensorShape,
    out_dtype: DType,
) -> Result<(Vec<f32>, u64, u64), SimError> {
    let out_numel = out_shape
        .numel()
        .ok_or_else(|| SimError::ShapeMismatch("matmul out numel overflow".to_string()))?;
    let mut out = vec![0.0f32; out_numel];
    let is_int8 = inp_dtype == DType::Int8 && wt_dtype == DType::Int8;

    match op.form {
        MatMulForm::Conv1x1 => {
            let (b_cnt, c_in, spatial) = (inp_shape.n, inp_shape.c, inp_shape.h * inp_shape.w);
            let c_out = wt_shape.n;
            for b in 0..b_cnt {
                for co in 0..c_out {
                    let b_val = bias.map_or(0.0f32, |bv| bv[co]);
                    let w_row = co * c_in;
                    let out_plane = (b * c_out + co) * spatial;
                    for s in 0..spatial {
                        let acc = if is_int8 {
                            let mut sum_i32 = 0i32;
                            for ci in 0..c_in {
                                let x_v = inp[(b * c_in + ci) * spatial + s] as i32;
                                let w_v = wt[w_row + ci] as i32;
                                sum_i32 = sum_i32.saturating_add(x_v * w_v);
                            }
                            sum_i32 as f32
                        } else {
                            let mut sum = 0.0f32;
                            for ci in 0..c_in {
                                let x_v = inp[(b * c_in + ci) * spatial + s];
                                let w_v = wt[w_row + ci];
                                if op.accumulate_fp32 {
                                    sum += x_v * w_v;
                                } else {
                                    sum = quantize_f32_to_f16(sum + quantize_f32_to_f16(x_v * w_v));
                                }
                            }
                            sum
                        };
                        out[out_plane + s] =
                            quantize_for_dtype(acc * op.weight_scale + b_val, out_dtype);
                    }
                }
            }
            let macs = (b_cnt as u64)
                .saturating_mul(c_out as u64)
                .saturating_mul(spatial as u64)
                .saturating_mul(c_in as u64);
            let elem = if bias.is_some() {
                (b_cnt * c_out * spatial) as u64
            } else {
                0
            };
            Ok((out, macs, elem))
        }
        MatMulForm::MatMul => {
            let (b_cnt, h_cnt, m, k) = (inp_shape.n, inp_shape.c, inp_shape.h, inp_shape.w);
            let n = out_shape.w;
            for b in 0..b_cnt {
                let wb = if wt_shape.n == 1 { 0 } else { b };
                for h in 0..h_cnt {
                    let wh = if wt_shape.c == 1 { 0 } else { h };
                    let a_base = (b * h_cnt + h) * (m * k);
                    let w_base = (wb * wt_shape.c + wh) * (wt_shape.h * wt_shape.w);
                    let o_base = (b * h_cnt + h) * (m * n);
                    for i in 0..m {
                        for j in 0..n {
                            let acc = if is_int8 {
                                let mut sum_i32 = 0i32;
                                for p in 0..k {
                                    let a_v = inp[a_base + i * k + p] as i32;
                                    let w_v = if op.transpose_rhs {
                                        wt[w_base + j * k + p] as i32
                                    } else {
                                        wt[w_base + p * n + j] as i32
                                    };
                                    sum_i32 = sum_i32.saturating_add(a_v * w_v);
                                }
                                sum_i32 as f32
                            } else {
                                let mut sum = 0.0f32;
                                for p in 0..k {
                                    let a_v = inp[a_base + i * k + p];
                                    let w_v = if op.transpose_rhs {
                                        wt[w_base + j * k + p]
                                    } else {
                                        wt[w_base + p * n + j]
                                    };
                                    if op.accumulate_fp32 {
                                        sum += a_v * w_v;
                                    } else {
                                        sum = quantize_f32_to_f16(
                                            sum + quantize_f32_to_f16(a_v * w_v),
                                        );
                                    }
                                }
                                sum
                            };
                            let b_val = bias.map_or(0.0f32, |bv| bv[j]);
                            out[o_base + i * n + j] =
                                quantize_for_dtype(acc * op.weight_scale + b_val, out_dtype);
                        }
                    }
                }
            }
            let macs = (b_cnt as u64)
                .saturating_mul(h_cnt as u64)
                .saturating_mul(m as u64)
                .saturating_mul(n as u64)
                .saturating_mul(k as u64);
            let elem = if bias.is_some() {
                (b_cnt * h_cnt * m * n) as u64
            } else {
                0
            };
            Ok((out, macs, elem))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_dwconv1d_h14(
    op: &DepthwiseConv1dOp,
    inp_shape: TensorShape,
    inp_dtype: DType,
    inp: &[f32],
    wt_dtype: DType,
    wt: &[f32],
    bias: Option<&[f32]>,
    out_shape: TensorShape,
    out_dtype: DType,
) -> Result<(Vec<f32>, u64, u64), SimError> {
    let out_numel = out_shape
        .numel()
        .ok_or_else(|| SimError::ShapeMismatch("dwconv1d out numel overflow".to_string()))?;
    let mut out = vec![0.0f32; out_numel];
    let is_int8 = inp_dtype == DType::Int8 && wt_dtype == DType::Int8;
    let k = op.kernel_size;
    let left_pad = op.padding as isize;

    for n in 0..inp_shape.n {
        for c in 0..inp_shape.c {
            let b_val = bias.map_or(0.0f32, |bv| bv[c]);
            let w_base = c * k;
            for h in 0..inp_shape.h {
                for ow in 0..out_shape.w {
                    let acc = if is_int8 {
                        let mut sum_i32 = 0i32;
                        for ki in 0..k {
                            let iw = (ow * op.stride + ki * op.dilation) as isize - left_pad;
                            if iw >= 0 && (iw as usize) < inp_shape.w {
                                let xi = inp_shape.flat_index(n, c, h, iw as usize);
                                sum_i32 = sum_i32
                                    .saturating_add((inp[xi] as i32) * (wt[w_base + ki] as i32));
                            }
                        }
                        sum_i32 as f32
                    } else {
                        let mut sum = 0.0f32;
                        for ki in 0..k {
                            let iw = (ow * op.stride + ki * op.dilation) as isize - left_pad;
                            if iw >= 0 && (iw as usize) < inp_shape.w {
                                let xi = inp_shape.flat_index(n, c, h, iw as usize);
                                let xv = inp[xi];
                                let wv = wt[w_base + ki];
                                if op.accumulate_fp32 {
                                    sum += xv * wv;
                                } else {
                                    sum = quantize_f32_to_f16(sum + quantize_f32_to_f16(xv * wv));
                                }
                            }
                        }
                        sum
                    };
                    let oi = out_shape.flat_index(n, c, h, ow);
                    out[oi] = quantize_for_dtype(acc + b_val, out_dtype);
                }
            }
        }
    }

    let macs = (out_numel as u64).saturating_mul(k as u64);
    let elem = if bias.is_some() { out_numel as u64 } else { 0 };
    Ok((out, macs, elem))
}

fn axis_strides(shape: TensorShape, axis: TensorAxis) -> (usize, usize, usize) {
    let dims = shape.dims();
    let ax = axis as usize;
    let outer: usize = dims[..ax].iter().product();
    let axis_len = dims[ax];
    let inner: usize = dims[ax + 1..].iter().product();
    (outer, axis_len, inner)
}

fn compute_layernorm_h14(
    op: &LayerNormOp,
    shape: TensorShape,
    inp: &[f32],
    gamma: Option<&[f32]>,
    beta: Option<&[f32]>,
    out_dtype: DType,
) -> Vec<f32> {
    let (outer, axis_len, inner) = axis_strides(shape, op.axis);
    let mut out = vec![0.0f32; inp.len()];
    let inv_len = 1.0f64 / (axis_len as f64);

    for o in 0..outer {
        for inn in 0..inner {
            let base = o * axis_len * inner + inn;
            let mean = if op.rms_norm {
                0.0f64
            } else {
                let mut sum = 0.0f64;
                for a in 0..axis_len {
                    sum += f64::from(inp[base + a * inner]);
                }
                sum * inv_len
            };
            let mut var_sum = 0.0f64;
            for a in 0..axis_len {
                let d = f64::from(inp[base + a * inner]) - mean;
                var_sum += d * d;
            }
            let inv_std = 1.0f64 / (var_sum * inv_len + f64::from(op.eps)).sqrt();
            for a in 0..axis_len {
                let idx = base + a * inner;
                let norm = (f64::from(inp[idx]) - mean) * inv_std;
                let g = gamma.map_or(1.0f64, |gv| f64::from(gv[a]));
                let b = beta.map_or(0.0f64, |bv| f64::from(bv[a]));
                out[idx] = quantize_for_dtype((norm * g + b) as f32, out_dtype);
            }
        }
    }
    out
}

fn compute_softmax_h14(
    op: &SoftmaxOp,
    shape: TensorShape,
    inp: &[f32],
    out_dtype: DType,
) -> Vec<f32> {
    let (outer, axis_len, inner) = axis_strides(shape, op.axis);
    let mut out = vec![0.0f32; inp.len()];
    let h_dim = shape.h;
    let scale = f64::from(op.scale);

    for o in 0..outer {
        let row_h = if op.causal_mask { o % h_dim } else { axis_len };
        for inn in 0..inner {
            let base = o * axis_len * inner + inn;
            let mut max_val = f64::NEG_INFINITY;
            for a in 0..axis_len {
                if op.causal_mask && a > row_h {
                    continue;
                }
                let v = f64::from(inp[base + a * inner]) * scale;
                if v > max_val {
                    max_val = v;
                }
            }
            let mut exps = vec![0.0f64; axis_len];
            let mut sum = 0.0f64;
            for (a, slot) in exps.iter_mut().enumerate() {
                if op.causal_mask && a > row_h {
                    continue;
                }
                let e = (f64::from(inp[base + a * inner]) * scale - max_val).exp();
                *slot = e;
                sum += e;
            }
            let inv_sum = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            for (a, &e) in exps.iter().enumerate() {
                out[base + a * inner] = quantize_for_dtype((e * inv_sum) as f32, out_dtype);
            }
        }
    }
    out
}

fn compute_residual_add_h14(
    op: &ResidualAddOp,
    ls: TensorShape,
    lhs: &[f32],
    rs: TensorShape,
    rhs: &[f32],
    out_dtype: DType,
) -> Vec<f32> {
    let mut out = vec![0.0f32; lhs.len()];
    for n in 0..ls.n {
        let rn = if rs.n == 1 { 0 } else { n };
        for c in 0..ls.c {
            let rc = if rs.c == 1 { 0 } else { c };
            for h in 0..ls.h {
                let rh = if rs.h == 1 { 0 } else { h };
                for w in 0..ls.w {
                    let rw = if rs.w == 1 { 0 } else { w };
                    let li = ls.flat_index(n, c, h, w);
                    let ri = rs.flat_index(rn, rc, rh, rw);
                    let val = op.alpha * lhs[li] + op.beta * rhs[ri];
                    out[li] = quantize_for_dtype(val, out_dtype);
                }
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn compute_flash_attention_h14(
    op: &FlashAttentionOp,
    q_shape: TensorShape,
    q_dtype: DType,
    q: &[f32],
    k_shape: TensorShape,
    k: &[f32],
    v: &[f32],
    out_dtype: DType,
    scratch: Option<(usize, usize)>,
    sram: &mut H14SramModel,
) -> Result<(Vec<f32>, u64, u64), SimError> {
    let (b_cnt, h_q, s_q, d_head) = (q_shape.n, q_shape.c, q_shape.h, q_shape.w);
    let (h_kv, s_kv) = (k_shape.c, k_shape.h);
    if k_shape.n != b_cnt || k_shape.w != d_head || h_kv == 0 || !h_q.is_multiple_of(h_kv) {
        return Err(SimError::ShapeMismatch(
            "compute_flash_attention_h14 incompatible shapes".to_string(),
        ));
    }
    let gqa_ratio = h_q / h_kv;
    let bh = b_cnt * h_q;
    let rows = bh * s_q;
    let quantize_p = q_dtype == DType::Fp16;

    let mut s_tile = vec![f32::NEG_INFINITY; rows * s_kv];
    let mut m_i = vec![f32::NEG_INFINITY; rows];
    let mut l_i = vec![0.0f32; rows];
    let mut o_acc = vec![0.0f32; rows * d_head];

    for b in 0..b_cnt {
        for hq in 0..h_q {
            let hkv = hq / gqa_ratio;
            let slope = if op.alibi_slopes {
                flash_attention_alibi_slope(hq, h_q) as f32
            } else {
                0.0
            };
            let q_head = (b * h_q + hq) * s_q * d_head;
            let kv_head = (b * h_kv + hkv) * s_kv * d_head;
            for qi in 0..s_q {
                let row_idx = (b * h_q + hq) * s_q + qi;
                let q_abs = qi + s_kv.saturating_sub(s_q);
                let mut m_block = f32::NEG_INFINITY;
                for kvi in 0..s_kv {
                    let s_slot = row_idx * s_kv + kvi;
                    if flash_attention_is_masked(
                        op.mask,
                        qi,
                        kvi,
                        s_q,
                        s_kv,
                        op.window_or_chunk_size,
                    ) {
                        s_tile[s_slot] = f32::NEG_INFINITY;
                        continue;
                    }
                    let mut dot = 0.0f32;
                    for r in 0..d_head {
                        dot += q[q_head + qi * d_head + r] * k[kv_head + kvi * d_head + r];
                    }
                    let mut logit = dot * op.scale;
                    if op.alibi_slopes {
                        logit -= slope * (q_abs.abs_diff(kvi) as f32);
                    }
                    s_tile[s_slot] = logit;
                    if logit > m_block {
                        m_block = logit;
                    }
                }
                m_i[row_idx] = m_block;
                if m_block.is_finite() {
                    let mut l_sum = 0.0f32;
                    let o_base = row_idx * d_head;
                    for kvi in 0..s_kv {
                        let sc = s_tile[row_idx * s_kv + kvi];
                        if !sc.is_finite() {
                            continue;
                        }
                        let p_raw = (sc - m_block).exp();
                        let p_mat = if quantize_p {
                            quantize_f32_to_f16(p_raw)
                        } else {
                            p_raw
                        };
                        l_sum += p_mat;
                        if p_mat != 0.0 {
                            for r in 0..d_head {
                                o_acc[o_base + r] += p_mat * v[kv_head + kvi * d_head + r];
                            }
                        }
                    }
                    l_i[row_idx] = l_sum;
                }
            }
        }
    }

    // Exercise the 4 disjoint scratch sub-arenas inside H14SramModel when untiled scratch is bound.
    if let Some((sc_off, sc_bytes)) = scratch {
        let layout = flash_attention_scratch_layout(bh, s_q, s_kv, d_head).ok_or_else(|| {
            SimError::ShapeMismatch("flash_attention_scratch_layout overflow".to_string())
        })?;
        if sc_bytes < layout.total_bytes {
            return Err(SimError::SramOutOfBounds {
                offset: sc_off,
                len: layout.total_bytes,
                capacity: sc_bytes,
            });
        }
        sram.write_scratch_f32(
            sc_off + layout.off_o_acc,
            layout.len_o_acc,
            &o_acc,
        )?;
        sram.write_scratch_f32(sc_off + layout.off_m, layout.len_m, &m_i)?;
        sram.write_scratch_f32(sc_off + layout.off_l, layout.len_l, &l_i)?;
        sram.write_scratch_f32(
            sc_off + layout.off_s,
            layout.len_s,
            &s_tile,
        )?;
        o_acc = sram.read_scratch_f32(
            sc_off + layout.off_o_acc,
            layout.len_o_acc,
            o_acc.len(),
        )?;
        l_i = sram.read_scratch_f32(sc_off + layout.off_l, layout.len_l, rows)?;
    }

    let mut out = vec![0.0f32; rows * d_head];
    for (row_idx, &l_val) in l_i.iter().enumerate().take(rows) {
        let inv_l = if l_val > 0.0 {
            1.0f32 / l_val
        } else {
            0.0f32
        };
        let base = row_idx * d_head;
        for r in 0..d_head {
            out[base + r] = quantize_for_dtype(o_acc[base + r] * inv_l, out_dtype);
        }
    }

    let macs = (rows as u64)
        .saturating_mul(s_kv as u64)
        .saturating_mul(d_head as u64)
        .saturating_mul(2);
    let elemwise = (rows as u64)
        .saturating_mul(s_kv as u64)
        .saturating_mul(6)
        .saturating_add((rows as u64).saturating_mul(d_head as u64).saturating_mul(2));
    Ok((out, macs, elemwise))
}

#[allow(clippy::too_many_arguments)]
fn compute_quantized_matmul_h14(
    op: &QuantizedMatMulOp,
    inp_shape: TensorShape,
    inp: &[f32],
    wt_shape: TensorShape,
    wt_dtype: DType,
    wt: &[f32],
    sz_shape: TensorShape,
    sz: &[f32],
    out_shape: TensorShape,
    out_dtype: DType,
) -> Result<(Vec<f32>, u64), SimError> {
    let (dims, group_elems, sz_planes) = quantized_matmul_dims_from_meta(
        op,
        inp_shape,
        wt_shape,
        wt_dtype,
        sz_shape,
        DType::Fp16,
        out_shape,
    )?;
    let asym = wt_dtype == DType::UInt4Asym;
    let global_scale = op.act_scale * op.weight_global_scale;
    let out_numel = checked_sim_numel(out_shape, "compute_quantized_matmul_h14 out")?;
    let mut out = vec![0.0f32; out_numel];

    let dequant_w = |q: f32, n_idx: usize, k_idx: usize| -> f32 {
        let g = k_idx / group_elems;
        let s = sz[g * sz_planes * dims.n + n_idx];
        let neg_zp_s = if asym {
            sz[(g * 2 + 1) * dims.n + n_idx]
        } else {
            0.0f32
        };
        quantize_f32_to_f16(q * s + neg_zp_s)
    };

    match op.form {
        MatMulForm::Conv1x1 => {
            let spatial = inp_shape.h * inp_shape.w;
            for b in 0..dims.batch {
                for co in 0..dims.n {
                    for s in 0..spatial {
                        let mut acc = 0.0f32;
                        for ci in 0..dims.k {
                            let a = inp[(b * dims.k + ci) * spatial + s];
                            let w_hat = dequant_w(wt[co * dims.k + ci], co, ci);
                            acc += a * w_hat;
                        }
                        out[(b * dims.n + co) * spatial + s] =
                            quantize_for_dtype(acc * global_scale, out_dtype);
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
                        let mut acc = 0.0f32;
                        for p in 0..dims.k {
                            let a = inp[a_base + i * dims.k + p];
                            let q = if op.transpose_rhs {
                                wt[j * dims.k + p]
                            } else {
                                wt[p * dims.n + j]
                            };
                            let w_hat = dequant_w(q, j, p);
                            acc += a * w_hat;
                        }
                        out[o_base + i * dims.n + j] =
                            quantize_for_dtype(acc * global_scale, out_dtype);
                    }
                }
            }
        }
    }

    let macs = (dims.batch as u64)
        .saturating_mul(dims.m as u64)
        .saturating_mul(dims.n as u64)
        .saturating_mul(dims.k as u64);
    Ok((out, macs))
}

// ============================================================================
// Core-Ops Simulator Verification Suite (5 Core Ops + DepthwiseConv1d + Sigmoid + INT8)
// ============================================================================

/// Differential simulator verification report for one operator or tiled subgraph.
#[derive(Debug, Clone, PartialEq)]
pub struct SimOpVerificationRow {
    pub name: String,
    pub opcodes: Vec<OpOpcode>,
    pub passed: bool,
    pub is_tiled: bool,
    pub tile_count: usize,
    pub peak_sram_bytes: usize,
    pub total_dma_bytes: u64,
    pub fp16_mac_ops: u64,
    pub int8_mac_ops: u64,
    pub latency_us: f64,
    pub power_w: f64,
    pub agx_gpu_vram_bytes: u64,
    pub sim_vs_fp16_ref_ulp: u16,
    pub sim_vs_fp32_ref: DifferentialMetrics,
}

/// Aggregated result of [`run_core_ops_simulator_verification`].
#[derive(Debug, Clone, PartialEq)]
pub struct SimVerificationSuiteReport {
    pub rows: Vec<SimOpVerificationRow>,
    pub all_passed: bool,
    pub max_peak_sram_bytes: usize,
    pub max_power_w: f64,
    pub max_agx_gpu_vram_bytes: u64,
    pub worst_sim_vs_fp16_ulp: u16,
    pub worst_f16_ulp_vs_fp32_above_floor: u16,
    pub worst_abs_err_vs_fp32: f32,
}

fn verify_one_sim_case(
    name: &str,
    graph: &H14Graph,
    inputs: &BTreeMap<TensorId, Vec<f32>>,
    sched_cfg: &SchedulerConfig,
    max_ulp_above_floor: u16,
    max_abs_err: f32,
) -> Result<SimOpVerificationRow, SimError> {
    let sched = schedule_graph(graph, sched_cfg)?;
    let hwx = compile_and_emit(graph, &sched, &EmitConfig::m2_h14_default())?;
    let decoded = decode_hwx(hwx.as_bytes())?;
    let sim = simulate_scheduled_graph(graph, &sched, inputs)?;
    let hwx_sim = simulate_hwx(&decoded, inputs, sched_cfg)?;

    let fp32_ref = eval_graph(graph, inputs, EvalPrecision::Fp32Reference)?;
    let fp16_ref = eval_graph(graph, inputs, EvalPrecision::H14Fp16AccumFp32)?;

    let out_id = graph.outputs[0];
    let vs_fp16 = compute_differential_metrics(&sim.outputs[&out_id], &fp16_ref[&out_id], 0.0, 0.05, 0.0, 0.0)
        .map_err(|e| SimError::ShapeMismatch(e.to_string()))?;
    let vs_fp32 = compute_differential_metrics(
        &sim.outputs[&out_id],
        &fp32_ref[&out_id],
        0.05,
        0.05,
        max_abs_err,
        2e-2,
    )
    .map_err(|e| SimError::ShapeMismatch(e.to_string()))?;

    let passed = sim.metrics.meets_h14_guardrails()
        && hwx_sim.metrics.meets_h14_guardrails()
        && hwx_sim.outputs == sim.outputs
        && decoded.fits_within_32mib_zero_vram()
        && vs_fp16.max_f16_ulp == 0
        && vs_fp16.exact_bit_match
        && vs_fp32.all_finite
        && vs_fp32.max_f16_ulp_above_floor <= max_ulp_above_floor
        && vs_fp32.max_abs_err <= max_abs_err
        && vs_fp32.cosine_similarity >= 0.999;

    Ok(SimOpVerificationRow {
        name: name.to_string(),
        opcodes: graph.used_opcodes(),
        passed,
        is_tiled: sched.report.is_tiled,
        tile_count: sim.metrics.tile_count,
        peak_sram_bytes: sim.metrics.peak_sram_bytes,
        total_dma_bytes: sim.metrics.total_dma_bytes,
        fp16_mac_ops: sim.metrics.fp16_mac_ops,
        int8_mac_ops: sim.metrics.int8_mac_ops,
        latency_us: sim.metrics.roofline.total_latency_us,
        power_w: sim.metrics.roofline.estimated_active_power_w,
        agx_gpu_vram_bytes: sim.metrics.agx_gpu_vram_bytes,
        sim_vs_fp16_ref_ulp: vs_fp16.max_f16_ulp,
        sim_vs_fp32_ref: vs_fp32,
    })
}

/// Run the full bit-accurate H14 tile simulator verification suite across all 5 core ops
/// (`Conv1x1`, `ReLU`, `Add`, `MatMul`, `Softmax`) plus `DepthwiseConv1d`, `Sigmoid`,
/// `INT8` MAC execution, and multi-tile 3D `(M, N, K)` / channel-tiled execution.
pub fn run_core_ops_simulator_verification() -> Result<SimVerificationSuiteReport, SimError> {
    let safe_cfg = SchedulerConfig::m2_h14_safe();
    let mut rows = Vec::new();

    // 1. Conv1x1 (FP16)
    {
        let mut b = H14GraphBuilder::new("sim_conv1x1_fp16");
        let x = b.input("x", TensorShape::seq_channels(1, 64, 16), DType::Fp16)?;
        let w = b.weight(
            "w",
            TensorShape::conv1x1_weight(64, 64),
            DType::Fp16,
            Some(deterministic_weights_f32(0xA101, 64 * 64, 1.0 / 8.0)),
        )?;
        let bias = b.weight(
            "b",
            TensorShape::channel_vec(64),
            DType::Fp16,
            Some(deterministic_weights_f32(0xA102, 64, 0.1)),
        )?;
        let y = b.conv1x1("conv1x1", x, w, Some(bias), DType::Fp16)?;
        b.mark_output(y)?;
        let g = b.build()?;
        let mut ins = BTreeMap::new();
        ins.insert(x, deterministic_weights_f32(0xA103, 64 * 16, 0.8));
        rows.push(verify_one_sim_case("conv1x1_fp16", &g, &ins, &safe_cfg, 10, 5e-3)?);
    }

    // 2. ReLU (FP16)
    {
        let mut b = H14GraphBuilder::new("sim_relu_fp16");
        let x = b.input("x", TensorShape::seq_channels(1, 64, 32), DType::Fp16)?;
        let y = b.relu("relu", x, DType::Fp16)?;
        b.mark_output(y)?;
        let g = b.build()?;
        let mut ins = BTreeMap::new();
        ins.insert(x, deterministic_weights_f32(0xA201, 64 * 32, 3.0));
        rows.push(verify_one_sim_case("relu_fp16", &g, &ins, &safe_cfg, 1, 2e-3)?);
    }

    // 3. ResidualAdd (FP16)
    {
        let mut b = H14GraphBuilder::new("sim_add_fp16");
        let x = b.input("x", TensorShape::seq_channels(1, 64, 16), DType::Fp16)?;
        let skip = b.input("skip", TensorShape::seq_channels(1, 64, 16), DType::Fp16)?;
        let y = b.residual_add("add", x, skip, 1.0, 0.75, true, DType::Fp16)?;
        b.mark_output(y)?;
        let g = b.build()?;
        let mut ins = BTreeMap::new();
        ins.insert(x, deterministic_weights_f32(0xA301, 64 * 16, 1.5));
        ins.insert(skip, deterministic_weights_f32(0xA302, 64 * 16, 1.0));
        rows.push(verify_one_sim_case("add_fp16", &g, &ins, &safe_cfg, 6, 4e-3)?);
    }

    // 4. MatMul (FP16, untiled + 3D MNK tiled!)
    {
        let mut b = H14GraphBuilder::new("sim_matmul_3d_tiled_fp16");
        let a = b.input("a", TensorShape::matrix2d(32, 64), DType::Fp16)?;
        let w = b.weight(
            "w",
            TensorShape::matrix2d(48, 64),
            DType::Fp16,
            Some(deterministic_weights_f32(0xA401, 48 * 64, 1.0 / 8.0)),
        )?;
        let bias = b.weight(
            "b",
            TensorShape::nchw(1, 1, 1, 48),
            DType::Fp16,
            Some(deterministic_weights_f32(0xA402, 48, 0.05)),
        )?;
        let y = b.matmul("matmul", a, w, Some(bias), true, 1.0, DType::Fp16)?;
        b.mark_output(y)?;
        let g = b.build()?;
        let mut ins = BTreeMap::new();
        ins.insert(a, deterministic_weights_f32(0xA403, 32 * 64, 0.9));

        rows.push(verify_one_sim_case("matmul_untiled_fp16", &g, &ins, &safe_cfg, 10, 5e-3)?);
        let tight_cfg = SchedulerConfig::with_sram_budget(8 * 1024);
        let tiled_row =
            verify_one_sim_case("matmul_3d_mnk_tiled_fp16", &g, &ins, &tight_cfg, 10, 5e-3)?;
        rows.push(tiled_row);
    }

    // 5. Softmax (FP16)
    {
        let mut b = H14GraphBuilder::new("sim_softmax_fp16");
        let x = b.input("x", TensorShape::batched_matrix(1, 4, 16, 32), DType::Fp16)?;
        let y = b.softmax("softmax", x, TensorAxis::W, 0.5, false, DType::Fp16)?;
        b.mark_output(y)?;
        let g = b.build()?;
        let mut ins = BTreeMap::new();
        ins.insert(x, deterministic_weights_f32(0xA501, 4 * 16 * 32, 2.0));
        rows.push(verify_one_sim_case("softmax_fp16", &g, &ins, &safe_cfg, 6, 3e-3)?);
    }

    // 6. DepthwiseConv1d (FP16 causal k=5, untiled + channel-tiled!)
    {
        let mut b = H14GraphBuilder::new("sim_dwconv1d_causal_fp16");
        let x = b.input("x", TensorShape::seq_channels(1, 64, 16), DType::Fp16)?;
        let w = b.weight(
            "w_dw",
            TensorShape::nchw(64, 1, 1, 5),
            DType::Fp16,
            Some(deterministic_weights_f32(0xA601, 64 * 5, 0.35)),
        )?;
        let bias = b.weight(
            "b_dw",
            TensorShape::channel_vec(64),
            DType::Fp16,
            Some(deterministic_weights_f32(0xA602, 64, 0.05)),
        )?;
        let y = b.depthwise_conv1d("dw_k5", x, w, Some(bias), 1, 4, 1, true, DType::Fp16)?;
        b.mark_output(y)?;
        let g = b.build()?;
        let mut ins = BTreeMap::new();
        ins.insert(x, deterministic_weights_f32(0xA603, 64 * 16, 1.0));

        rows.push(verify_one_sim_case("dwconv1d_causal_fp16", &g, &ins, &safe_cfg, 10, 5e-3)?);
        let tight_dw = SchedulerConfig::with_sram_budget(8 * 1024);
        rows.push(verify_one_sim_case(
            "dwconv1d_channel_tiled_fp16",
            &g,
            &ins,
            &tight_dw,
            10,
            5e-3,
        )?);
    }

    // 7. Sigmoid (FP16 Exact & LUT256)
    {
        let mut b = H14GraphBuilder::new("sim_sigmoid_fp16");
        let x = b.input("x", TensorShape::seq_channels(1, 64, 16), DType::Fp16)?;
        let y = b.sigmoid("sigmoid", x, ActivationApprox::AneLut256, DType::Fp16)?;
        b.mark_output(y)?;
        let g = b.build()?;
        let mut ins = BTreeMap::new();
        ins.insert(x, deterministic_weights_f32(0xA701, 64 * 16, 4.0));
        rows.push(verify_one_sim_case(
            "sigmoid_lut256_fp16",
            &g,
            &ins,
            &safe_cfg,
            16,
            3e-3,
        )?);
    }

    // 8. INT8 Quantized Conv1x1 MAC (exact integer MAC arithmetic!)
    {
        let mut b = H14GraphBuilder::new("sim_conv1x1_int8");
        let x = b.input("x_i8", TensorShape::seq_channels(1, 32, 16), DType::Int8)?;
        let w = b.weight(
            "w_i8",
            TensorShape::conv1x1_weight(32, 32),
            DType::Int8,
            Some((0..32i32 * 32).map(|i| (((i * 7 + 3) % 9) - 4) as f32).collect()),
        )?;
        let y = b.conv1x1("conv_i8", x, w, None, DType::Fp16)?;
        b.mark_output(y)?;
        let g = b.build()?;
        let mut ins = BTreeMap::new();
        ins.insert(
            x,
            (0..32i32 * 16)
                .map(|i| (((i * 5 + 1) % 11) - 5) as f32)
                .collect(),
        );
        rows.push(verify_one_sim_case("conv1x1_int8_mac", &g, &ins, &safe_cfg, 1, 1e-1)?);
    }

    let all_passed = rows.iter().all(|r| r.passed);
    let max_peak_sram_bytes = rows.iter().map(|r| r.peak_sram_bytes).max().unwrap_or(0);
    let max_power_w = rows
        .iter()
        .map(|r| r.power_w)
        .fold(0.0f64, |acc, v| acc.max(v));
    let max_agx_gpu_vram_bytes = rows
        .iter()
        .map(|r| r.agx_gpu_vram_bytes)
        .max()
        .unwrap_or(0);
    let worst_sim_vs_fp16_ulp = rows
        .iter()
        .map(|r| r.sim_vs_fp16_ref_ulp)
        .max()
        .unwrap_or(0);
    let worst_f16_ulp_vs_fp32_above_floor = rows
        .iter()
        .map(|r| r.sim_vs_fp32_ref.max_f16_ulp_above_floor)
        .max()
        .unwrap_or(0);
    let worst_abs_err_vs_fp32 = rows
        .iter()
        .map(|r| r.sim_vs_fp32_ref.max_abs_err)
        .fold(0.0f32, f32::max);

    Ok(SimVerificationSuiteReport {
        rows,
        all_passed,
        max_peak_sram_bytes,
        max_power_w,
        max_agx_gpu_vram_bytes,
        worst_sim_vs_fp16_ulp,
        worst_f16_ulp_vs_fp32_above_floor,
        worst_abs_err_vs_fp32,
    })
}

/// Compile, tile-schedule, emit HWX, decode, and simulate a graph in one convenience call.
#[allow(dead_code)]
pub fn compile_emit_and_simulate(
    graph: &H14Graph,
    inputs: &BTreeMap<TensorId, Vec<f32>>,
    sched_cfg: &SchedulerConfig,
    emit_cfg: &EmitConfig,
) -> Result<(TileSchedule, DecodedHwx, SimResult), SimError> {
    let schedule = schedule_graph(graph, sched_cfg)?;
    let hwx = compile_and_emit(graph, &schedule, emit_cfg)?;
    let decoded = decode_hwx(hwx.as_bytes())?;
    let sim = simulate_scheduled_graph(graph, &schedule, inputs)?;
    let _ = M2_PAGE_SIZE;
    let _ = H14_HARD_SRAM_LIMIT_BYTES;
    Ok((schedule, decoded, sim))
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::h14_ir::build_stencil_ane_five_op_block;

    #[test]
    fn core_ops_simulator_verification_passes_all_ops_including_tiled_and_int8() {
        let report = run_core_ops_simulator_verification().expect("run sim verification");
        for row in &report.rows {
            assert!(
                row.passed,
                "sim case `{}` failed: vs_fp16_ulp={} vs_fp32_ulp_floor={} abs_err={:.3e} cos={:.6} power={:.3}W sram={}B",
                row.name,
                row.sim_vs_fp16_ref_ulp,
                row.sim_vs_fp32_ref.max_f16_ulp_above_floor,
                row.sim_vs_fp32_ref.max_abs_err,
                row.sim_vs_fp32_ref.cosine_similarity,
                row.power_w,
                row.peak_sram_bytes
            );
            assert_eq!(row.agx_gpu_vram_bytes, 0);
            assert!(row.peak_sram_bytes <= H14_SIM_SRAM_BYTES);
            assert!(row.power_w <= H14_MAX_ACTIVE_POWER_W);
            assert_eq!(row.sim_vs_fp16_ref_ulp, 0);
        }
        assert!(report.all_passed);
        // Confirm multi-tile 3D MNK matmul, channel-tiled dwconv1d, and INT8 MACs all executed.
        let tiled_mm = report
            .rows
            .iter()
            .find(|r| r.name == "matmul_3d_mnk_tiled_fp16")
            .unwrap();
        assert!(tiled_mm.is_tiled && tiled_mm.tile_count >= 2);
        assert!(tiled_mm.fp16_mac_ops > 0);

        let tiled_dw = report
            .rows
            .iter()
            .find(|r| r.name == "dwconv1d_channel_tiled_fp16")
            .unwrap();
        assert!(tiled_dw.is_tiled && tiled_dw.tile_count >= 2);

        let int8_row = report
            .rows
            .iter()
            .find(|r| r.name == "conv1x1_int8_mac")
            .unwrap();
        assert_eq!(int8_row.int8_mac_ops, 32 * 32 * 16);
        assert_eq!(int8_row.fp16_mac_ops, 0);
    }

    #[test]
    fn fused_spatial_tiled_five_op_block_matches_untiled_bit_exact() {
        let g = build_stencil_ane_five_op_block(
            128,
            32,
            64,
            ActivationKind::Silu,
            ActivationApprox::AneLut256,
        )
        .unwrap();
        let x_id = g.inputs[0];
        let y_id = g.outputs[0];
        let mut ins = BTreeMap::new();
        ins.insert(x_id, deterministic_weights_f32(0x51A7, 32 * 128, 0.75));

        let untiled_sched = schedule_graph(&g, &SchedulerConfig::m2_h14_safe()).unwrap();
        let untiled_sim = simulate_scheduled_graph(&g, &untiled_sched, &ins).unwrap();

        let mut tiled_cfg = SchedulerConfig::with_sram_budget(64 * 1024);
        tiled_cfg.double_buffer_pingpong = true;
        let tiled_sched = schedule_graph(&g, &tiled_cfg).unwrap();
        assert!(tiled_sched.report.is_tiled && tiled_sched.tiles.len() >= 2);
        let tiled_sim = simulate_scheduled_graph(&g, &tiled_sched, &ins).unwrap();
        let tiled_hwx = compile_and_emit(&g, &tiled_sched, &EmitConfig::m2_h14_default()).unwrap();
        let tiled_dec = decode_hwx(tiled_hwx.as_bytes()).unwrap();
        let tiled_hwx_sim = simulate_hwx(&tiled_dec, &ins, &tiled_cfg).unwrap();

        assert_eq!(tiled_sim.outputs[&y_id], untiled_sim.outputs[&y_id]);
        assert_eq!(tiled_hwx_sim.outputs[&y_id], untiled_sim.outputs[&y_id]);
        assert!(tiled_sim.metrics.meets_h14_guardrails());
        assert!(tiled_hwx_sim.metrics.meets_h14_guardrails());
        assert!(tiled_sim.metrics.peak_sram_bytes <= 64 * 1024);
        assert!(tiled_hwx_sim.metrics.peak_sram_bytes <= 64 * 1024);
        assert_eq!(tiled_sim.metrics.agx_gpu_vram_bytes, 0);
    }

    #[test]
    fn sram_model_rejects_out_of_bounds_over_32mib_and_unaligned_offsets() {
        let mut sram = H14SramModel::m2_h14_32mib();
        // Unaligned offset rejected.
        assert!(matches!(
            sram.write_tensor(16, 64, TensorShape::channel_vec(16), DType::Fp16, &[0.0; 16]),
            Err(SimError::SramAlignmentViolation {
                offset: 16,
                align: 64
            })
        ));
        // Mixed-dtype overrun: 32 x Fp32 needs 128 B, MUST fail when slot is only 64 B.
        assert!(matches!(
            sram.write_tensor(0, 64, TensorShape::channel_vec(32), DType::Fp32, &[1.0; 32]),
            Err(SimError::SramOutOfBounds {
                offset: 0,
                len: 128,
                capacity: 64
            })
        ));
        // Access crossing 32 MiB boundary rejected.
        assert!(matches!(
            sram.write_tensor(
                H14_SIM_SRAM_BYTES - 64,
                256,
                TensorShape::seq_channels(1, 2, 32),
                DType::Fp16,
                &[0.0; 64]
            ),
            Err(SimError::SramOutOfBounds { .. })
        ));
        // Bank window enforcement rejects writes outside [base, base + len).
        sram.set_bank_window(4096, 4096).unwrap();
        assert!(matches!(
            sram.write_tensor(0, 64, TensorShape::channel_vec(16), DType::Fp16, &[0.0; 16]),
            Err(SimError::SramOutOfBounds { .. })
        ));
        sram.write_tensor(4096, 64, TensorShape::channel_vec(16), DType::Fp16, &[0.0; 16])
            .unwrap();
        sram.clear_bank_window();
        // Over-32 MiB capacity rejected at construction.
        assert!(matches!(
            H14SramModel::new(H14_SIM_SRAM_BYTES + 64),
            Err(SimError::SramOutOfBounds { .. })
        ));
    }

    #[test]
    fn roofline_high_dynamic_power_reports_uncapped_envelope_violation() {
        let mut model = H14RooflineModel::m2_h14_default();
        model.pj_per_fp16_mac = 200.0; // artificially high dynamic energy per MAC
        let counters = SimMetricsCounters {
            fp16_mac_ops: 2_000_000,
            int8_mac_ops: 0,
            int4_dequant_mac_ops: 0,
            elementwise_ops: 0,
            total_dma_in_bytes: 65_536,
            total_dma_out_bytes: 65_536,
            total_sram_read_bytes: 131_072,
            total_sram_write_bytes: 65_536,
        };
        let est = model.evaluate(&counters);
        assert!(
            est.estimated_active_power_w > H14_MAX_ACTIVE_POWER_W,
            "uncapped dynamic power must exceed 3.5 W, got {} W",
            est.estimated_active_power_w
        );
        assert!(!est.within_power_envelope);
        assert!(
            est.energy_per_run_uj > H14_MAX_ACTIVE_POWER_W * est.total_latency_us,
            "energy must reflect true uncapped dynamic energy, not clamped power"
        );
    }

    #[test]
    fn simulate_hwx_executes_decoded_tds_directly_and_detects_corrupted_td_offset() {
        // Build a biased K-split MatMul under PerOp3d.
        let mut b = H14GraphBuilder::new("hwx_direct_td_test");
        let a = b
            .input("a", TensorShape::matrix2d(4, 100), DType::Fp16)
            .unwrap();
        let w = b
            .weight(
                "w",
                TensorShape::matrix2d(64, 100),
                DType::Fp16,
                Some(deterministic_weights_f32(0x4141, 64 * 100, 0.25)),
            )
            .unwrap();
        let bias = b
            .weight(
                "b",
                TensorShape::nchw(1, 1, 1, 64),
                DType::Fp16,
                Some(deterministic_weights_f32(0x4242, 64, 1.5)),
            )
            .unwrap();
        let y = b
            .matmul("mm", a, w, Some(bias), true, 1.0, DType::Fp16)
            .unwrap();
        b.mark_output(y).unwrap();
        let g = b.build().unwrap();
        let mut ins = BTreeMap::new();
        ins.insert(a, deterministic_weights_f32(0x4343, 4 * 100, 0.7));

        let cfg = SchedulerConfig::with_sram_budget(4096);
        let sched = schedule_graph(&g, &cfg).unwrap();
        assert_eq!(sched.strategy, TileStrategy::PerOp3d);
        let hwx = compile_and_emit(&g, &sched, &EmitConfig::m2_h14_default()).unwrap();
        let decoded = decode_hwx(hwx.as_bytes()).unwrap();

        let ref_sim = simulate_scheduled_graph(&g, &sched, &ins).unwrap();
        let hwx_sim = simulate_hwx(&decoded, &ins, &cfg).unwrap();
        assert_eq!(hwx_sim.outputs[&y], ref_sim.outputs[&y]);

        // 1. Corrupt a TD's dst_sram_offset to 32 MiB - 64 -> must fail hard.
        let mut oob = decoded.clone();
        oob.task_descriptors[0].dst_sram_offset = (H14_SIM_SRAM_BYTES - 64) as u32;
        assert!(simulate_hwx(&oob, &ins, &cfg).is_err());

        // 2. Corrupt the final K-tile TD so src2 (bias) aliases src1 (weight) inside valid SRAM:
        //    simulate_hwx MUST observe the corrupted bytes (NOT bypass via reconstruct_graph).
        let mut aliased = decoded.clone();
        let final_td = aliased
            .task_descriptors
            .iter_mut()
            .find(|td| td.src2_tensor_id != HWX_NO_ID)
            .expect("must have final K-tile TD with bias");
        assert_ne!(final_td.src2_sram_offset, final_td.src1_sram_offset);
        final_td.src2_sram_offset = final_td.src1_sram_offset;
        let bad_sim = simulate_hwx(&aliased, &ins, &cfg).unwrap();
        assert_ne!(
            bad_sim.outputs[&y], ref_sim.outputs[&y],
            "simulate_hwx must execute decoded TD offsets directly so aliased src2 corrupts output"
        );
    }

    #[test]
    fn k_split_int8_and_fp16_matmul_accumulate_in_sram_without_clobbering() {
        // 1. INT8 K-split where first K-half reaches +17,532,223 (> 2^24, odd!) and second
        //    K-half cancels it back to 0. Exact i32 accumulation gives 0.0; f32 accumulation
        //    would round +17,532,223 -> +17,532,224.0 and produce +1.0!
        let k_half = 1088usize;
        let k_total = k_half * 2;
        let mut b = H14GraphBuilder::new("int8_ksplit_exact_i32");
        let a = b
            .input("a", TensorShape::matrix2d(2, k_total), DType::Int8)
            .unwrap();
        let mut w_vals = vec![0.0f32; 4 * k_total];
        let mut a_vals = vec![0.0f32; 2 * k_total];
        for m in 0..2 {
            for k in 0..1087 {
                a_vals[m * k_total + k] = 127.0;
                a_vals[m * k_total + k_half + k] = 127.0;
            }
        }
        for n in 0..4 {
            for k in 0..1087 {
                w_vals[n * k_total + k] = 127.0;
                w_vals[n * k_total + k_half + k] = -127.0;
            }
        }
        let w = b
            .weight("w", TensorShape::matrix2d(4, k_total), DType::Int8, Some(w_vals))
            .unwrap();
        let y = b.matmul("mm", a, w, None, true, 1.0, DType::Fp16).unwrap();
        b.mark_output(y).unwrap();
        let g_i8 = b.build().unwrap();
        let mut ins_i8 = BTreeMap::new();
        ins_i8.insert(a, a_vals);

        let cfg = SchedulerConfig::with_sram_budget(4096);
        let sched = schedule_graph(&g_i8, &cfg).unwrap();
        assert_eq!(sched.strategy, TileStrategy::PerOp3d);
        assert!(
            sched.tiles.iter().any(|t| t.accumulate_partial),
            "must split K across multiple tiles"
        );
        let hwx = compile_and_emit(&g_i8, &sched, &EmitConfig::m2_h14_default()).unwrap();
        let decoded = decode_hwx(hwx.as_bytes()).unwrap();

        let ref_eval = eval_graph(&g_i8, &ins_i8, EvalPrecision::H14Fp16AccumFp32).unwrap();
        let sim_sched = simulate_scheduled_graph(&g_i8, &sched, &ins_i8).unwrap();
        let sim_bin = simulate_hwx(&decoded, &ins_i8, &cfg).unwrap();
        assert_eq!(ref_eval[&y], vec![0.0f32; 8]);
        assert_eq!(sim_sched.outputs[&y], ref_eval[&y]);
        assert_eq!(sim_bin.outputs[&y], ref_eval[&y]);

        // 2. FP16 K-split with non-power-of-two tail K=100 + double-buffered PingPong.
        let mut b2 = H14GraphBuilder::new("fp16_ksplit_pingpong");
        let a2 = b2
            .input("a", TensorShape::matrix2d(4, 100), DType::Fp16)
            .unwrap();
        let w2 = b2
            .weight(
                "w",
                TensorShape::matrix2d(64, 100),
                DType::Fp16,
                Some(deterministic_weights_f32(0x6161, 64 * 100, 0.2)),
            )
            .unwrap();
        let bias2 = b2
            .weight(
                "b",
                TensorShape::nchw(1, 1, 1, 64),
                DType::Fp16,
                Some(deterministic_weights_f32(0x6262, 64, 0.3)),
            )
            .unwrap();
        let y2 = b2
            .matmul("mm", a2, w2, Some(bias2), true, 1.0, DType::Fp16)
            .unwrap();
        b2.mark_output(y2).unwrap();
        let g_fp16 = b2.build().unwrap();
        let mut ins_fp16 = BTreeMap::new();
        ins_fp16.insert(a2, deterministic_weights_f32(0x6363, 4 * 100, 0.5));

        let mut pp_cfg = SchedulerConfig::with_sram_budget(8192);
        pp_cfg.double_buffer_pingpong = true;
        let pp_sched = schedule_graph(&g_fp16, &pp_cfg).unwrap();
        assert!(pp_sched.tiles.iter().any(|t| t.accumulate_partial));
        assert!(pp_sched.tiles.iter().any(|t| t.sram_bank_base_offset == 4096));
        let pp_hwx = compile_and_emit(&g_fp16, &pp_sched, &EmitConfig::m2_h14_default()).unwrap();
        let pp_dec = decode_hwx(pp_hwx.as_bytes()).unwrap();

        let fp16_ref = eval_graph(&g_fp16, &ins_fp16, EvalPrecision::H14Fp16AccumFp32).unwrap();
        let pp_sim = simulate_scheduled_graph(&g_fp16, &pp_sched, &ins_fp16).unwrap();
        let pp_bin = simulate_hwx(&pp_dec, &ins_fp16, &pp_cfg).unwrap();
        assert_eq!(pp_sim.outputs[&y2], fp16_ref[&y2]);
        assert_eq!(pp_bin.outputs[&y2], fp16_ref[&y2]);
    }

    #[test]
    fn mixed_dtype_per_op_3d_bias_layernorm_and_residual_add_respect_sram_bounds() {
        // 1. Mixed-dtype PerOp3d MatMul: Int8 input/weight + Fp32 bias + Int8 output.
        let mut b1 = H14GraphBuilder::new("mixed_int8_fp32_bias");
        let a = b1
            .input("a", TensorShape::matrix2d(4, 100), DType::Int8)
            .unwrap();
        let w = b1
            .weight(
                "w",
                TensorShape::matrix2d(64, 100),
                DType::Int8,
                Some((0..64i32 * 100).map(|i| ((i % 7) - 3) as f32).collect()),
            )
            .unwrap();
        let bias = b1
            .weight(
                "b",
                TensorShape::nchw(1, 1, 1, 64),
                DType::Fp32,
                Some((0..64).map(|i| (i as f32) * 0.25 - 4.0).collect()),
            )
            .unwrap();
        let y1 = b1
            .matmul("mm", a, w, Some(bias), true, 0.05, DType::Int8)
            .unwrap();
        b1.mark_output(y1).unwrap();
        let g1 = b1.build().unwrap();
        let mut ins1 = BTreeMap::new();
        ins1.insert(a, (0..4i32 * 100).map(|i| ((i % 9) - 4) as f32).collect());
        let cfg1 = SchedulerConfig::with_sram_budget(4096);
        let s1 = schedule_graph(&g1, &cfg1).unwrap();
        assert_eq!(s1.strategy, TileStrategy::PerOp3d);
        let h1 = compile_and_emit(&g1, &s1, &EmitConfig::m2_h14_default()).unwrap();
        let d1 = decode_hwx(h1.as_bytes()).unwrap();
        let r1 = eval_graph(&g1, &ins1, EvalPrecision::H14Fp16AccumFp32).unwrap();
        assert_eq!(simulate_scheduled_graph(&g1, &s1, &ins1).unwrap().outputs[&y1], r1[&y1]);
        assert_eq!(simulate_hwx(&d1, &ins1, &cfg1).unwrap().outputs[&y1], r1[&y1]);

        // 2. Mixed-dtype PerOp3d LayerNorm: Fp16 input/output + Fp32 gamma & beta (axis = W, H = 1).
        let mut b2 = H14GraphBuilder::new("mixed_fp16_fp32_ln");
        let x2 = b2
            .input("x", TensorShape::nchw(1, 32, 1, 64), DType::Fp16)
            .unwrap();
        let g_t = b2
            .weight(
                "gamma",
                TensorShape::channel_vec(64),
                DType::Fp32,
                Some((0..64).map(|i| 0.8 + (i as f32) * 0.01).collect()),
            )
            .unwrap();
        let bt_t = b2
            .weight(
                "beta",
                TensorShape::channel_vec(64),
                DType::Fp32,
                Some((0..64).map(|i| -0.5 + (i as f32) * 0.02).collect()),
            )
            .unwrap();
        let y2 = b2
            .layer_norm("ln", x2, Some(g_t), Some(bt_t), TensorAxis::W, 1e-5, false, DType::Fp16)
            .unwrap();
        b2.mark_output(y2).unwrap();
        let g2 = b2.build().unwrap();
        let mut ins2 = BTreeMap::new();
        ins2.insert(x2, deterministic_weights_f32(0x7171, 32 * 64, 1.5));
        let cfg2 = SchedulerConfig::with_sram_budget(2048);
        let s2 = schedule_graph(&g2, &cfg2).unwrap();
        assert_eq!(s2.strategy, TileStrategy::PerOp3d);
        let h2 = compile_and_emit(&g2, &s2, &EmitConfig::m2_h14_default()).unwrap();
        let d2 = decode_hwx(h2.as_bytes()).unwrap();
        let r2 = eval_graph(&g2, &ins2, EvalPrecision::H14Fp16AccumFp32).unwrap();
        assert_eq!(simulate_scheduled_graph(&g2, &s2, &ins2).unwrap().outputs[&y2], r2[&y2]);
        assert_eq!(simulate_hwx(&d2, &ins2, &cfg2).unwrap().outputs[&y2], r2[&y2]);

        // 3. PerOp3d ResidualAdd with same-shape rhs: H=1, W=1 forces PerOp3d so lhs & rhs
        //    are DMA-loaded via dedicated SRAM allocations (zero host bypass).
        let mut b3 = H14GraphBuilder::new("per_op_3d_res_add");
        let lhs = b3
            .input("lhs", TensorShape::nchw(1, 2048, 1, 1), DType::Fp16)
            .unwrap();
        let rhs = b3
            .input("rhs", TensorShape::nchw(1, 2048, 1, 1), DType::Fp16)
            .unwrap();
        let y3 = b3
            .residual_add("add", lhs, rhs, 1.0, 0.5, false, DType::Fp16)
            .unwrap();
        b3.mark_output(y3).unwrap();
        let g3 = b3.build().unwrap();
        let mut ins3 = BTreeMap::new();
        ins3.insert(lhs, deterministic_weights_f32(0x8181, 2048, 1.2));
        ins3.insert(rhs, deterministic_weights_f32(0x8282, 2048, 0.9));
        let cfg3 = SchedulerConfig::with_sram_budget(2048);
        let s3 = schedule_graph(&g3, &cfg3).unwrap();
        assert_eq!(s3.strategy, TileStrategy::PerOp3d);
        let h3 = compile_and_emit(&g3, &s3, &EmitConfig::m2_h14_default()).unwrap();
        let d3 = decode_hwx(h3.as_bytes()).unwrap();
        let r3 = eval_graph(&g3, &ins3, EvalPrecision::H14Fp16AccumFp32).unwrap();
        assert_eq!(simulate_scheduled_graph(&g3, &s3, &ins3).unwrap().outputs[&y3], r3[&y3]);
        assert_eq!(simulate_hwx(&d3, &ins3, &cfg3).unwrap().outputs[&y3], r3[&y3]);
    }

    #[test]
    fn self_operand_per_op_3d_matmul_x_xt_matches_reference_including_tail_tiles() {
        // Test both 64x64 (exact tile multiples) and 40x40 (tail cur_m=8 < cur_n=16, which
        // previously overran 512 B into adjacent SRAM when src0 and src1 aliased!).
        for dim in [64usize, 40usize] {
            let mut b = H14GraphBuilder::new(format!("self_matmul_{dim}x{dim}"));
            let x = b
                .input("x", TensorShape::matrix2d(dim, dim), DType::Fp16)
                .unwrap();
            let y = b.matmul("x_xt", x, x, None, true, 1.0, DType::Fp16).unwrap();
            b.mark_output(y).unwrap();
            let g = b.build().unwrap();

            let mut ins = BTreeMap::new();
            ins.insert(x, deterministic_weights_f32(0x9191 + dim as u64, dim * dim, 0.5));

            let cfg = SchedulerConfig::with_sram_budget(8192);
            let sched = schedule_graph(&g, &cfg).unwrap();
            assert_eq!(sched.strategy, TileStrategy::PerOp3d);
            let hwx = compile_and_emit(&g, &sched, &EmitConfig::m2_h14_default()).unwrap();
            let decoded = decode_hwx(hwx.as_bytes()).unwrap();

            let ref_fp16 = eval_graph(&g, &ins, EvalPrecision::H14Fp16AccumFp32).unwrap();
            let sim_sched = simulate_scheduled_graph(&g, &sched, &ins).unwrap();
            let sim_hwx = simulate_hwx(&decoded, &ins, &cfg).unwrap();

            assert_eq!(
                sim_sched.outputs[&y], ref_fp16[&y],
                "PerOp3d schedule sim for {dim}x{dim} X @ X^T must match H14 FP16 reference bit-for-bit"
            );
            assert_eq!(
                sim_hwx.outputs[&y], ref_fp16[&y],
                "PerOp3d HWX sim for {dim}x{dim} X @ X^T must match H14 FP16 reference bit-for-bit"
            );
            assert!(sim_sched.metrics.meets_h14_guardrails());
            assert!(sim_hwx.metrics.meets_h14_guardrails());
        }
    }

    #[test]
    fn k_split_simulator_rejects_truncated_gapped_overlapping_oob_tiles_and_oom_bomb() {
        let mut b = H14GraphBuilder::new("ksplit_range_guards");
        let a = b
            .input("a", TensorShape::matrix2d(16, 64), DType::Fp16)
            .unwrap();
        let w = b
            .weight(
                "w",
                TensorShape::matrix2d(32, 64),
                DType::Fp16,
                Some(deterministic_weights_f32(0x5252, 32 * 64, 0.25)),
            )
            .unwrap();
        let y = b.matmul("mm", a, w, None, true, 1.0, DType::Fp16).unwrap();
        b.mark_output(y).unwrap();
        let g = b.build().unwrap();
        let mut ins = BTreeMap::new();
        ins.insert(a, deterministic_weights_f32(0x5353, 16 * 64, 0.5));

        let cfg = SchedulerConfig::with_sram_budget(4096);
        let sched = schedule_graph(&g, &cfg).unwrap();
        assert_eq!(sched.strategy, TileStrategy::PerOp3d);
        assert!(sched.tiles.iter().any(|t| t.accumulate_partial));
        let hwx = compile_and_emit(&g, &sched, &EmitConfig::m2_h14_default()).unwrap();
        let decoded = decode_hwx(hwx.as_bytes()).unwrap();

        // 1. Truncated K-range starting at k0 = 32 with accumulate_partial = false -> MUST fail!
        let mut trunc = decoded.clone();
        trunc.tiles.truncate(1);
        trunc.task_descriptors.truncate(1);
        trunc.tiles[0].k_start = 32;
        trunc.tiles[0].k_len = 32;
        trunc.tiles[0].accumulate_partial = false;
        trunc.task_descriptors[0].tile_k_start = 32;
        trunc.task_descriptors[0].tile_k_len = 32;
        trunc.task_descriptors[0].subop_flags &= !(1 << 4);
        trunc.task_descriptors[0].td_flags = crate::hwx_emit::TD_FLAG_FINAL;
        trunc.task_descriptors[0].next_td_offset = 0;
        assert!(
            simulate_hwx(&trunc, &ins, &cfg).is_err(),
            "truncated K-slice starting at k0=32 must be rejected"
        );

        // 2. Gapped K-split (tile 1 skips ahead in K) -> MUST fail!
        let mut gapped = decoded.clone();
        let k_step = gapped.task_descriptors[0].tile_k_len;
        assert!(gapped.tiles.len() >= 2 && gapped.tiles[1].accumulate_partial);
        gapped.tiles[1].k_start = k_step + 8;
        gapped.tiles[1].k_len = 8;
        gapped.task_descriptors[1].tile_k_start = k_step + 8;
        gapped.task_descriptors[1].tile_k_len = 8;
        assert!(
            simulate_hwx(&gapped, &ins, &cfg).is_err(),
            "gapped K-split continuation must be rejected"
        );

        // 3. Overlapping K-split (tile 1 restarts at k0 = 0 while accumulate_partial = true) -> MUST fail!
        let mut overlap = decoded.clone();
        overlap.tiles[1].k_start = 0;
        overlap.task_descriptors[1].tile_k_start = 0;
        assert!(
            simulate_hwx(&overlap, &ins, &cfg).is_err(),
            "overlapping K-split continuation must be rejected"
        );

        // 4. Out-of-bounds tile_k_start + tile_k_len > dims.k -> MUST return Err (never panic!).
        let mut oob_k = decoded.clone();
        oob_k.tiles[0].k_start = 48;
        oob_k.tiles[0].k_len = 32;
        oob_k.task_descriptors[0].tile_k_start = 48;
        oob_k.task_descriptors[0].tile_k_len = 32;
        assert!(
            simulate_hwx(&oob_k, &ins, &cfg).is_err(),
            "out-of-bounds K tile range must return Err without panicking"
        );

        // 5. In-memory OOM bomb DecodedHwx with huge shape (1,1,1,0x7FFF_FFFF) -> MUST return Err!
        let mut oom = decoded;
        oom.generic.tensors[0].shape = TensorShape::nchw(1, 1, 1, 0x7fff_ffff);
        assert!(matches!(
            simulate_hwx(&oom, &ins, &cfg),
            Err(SimError::ShapeMismatch(_))
        ));
    }

    #[test]
    fn flash_attention_tiled_pingpong_sim_and_hwx_match_online_and_f64_oracle() {
        use crate::h14_ir::AttentionMaskKind;

        // GQA (H_q=4, H_kv=2) + Causal + ALiBi + non-multiple tail sequence lengths (S_q=20, S_kv=28, d=32)
        // under a tight PingPong SRAM budget that forces BOTH Q-block and KV-block tiling!
        let (b_cnt, h_q, h_kv, s_q, s_kv, d) = (1, 4, 2, 20, 28, 32);
        let mut b = H14GraphBuilder::new("sim_flash_attn_pingpong");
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
        ins.insert(q, deterministic_weights_f32(0xFA10, b_cnt * h_q * s_q * d, 0.9));
        ins.insert(k, deterministic_weights_f32(0xFA20, b_cnt * h_kv * s_kv * d, 0.9));
        ins.insert(v, deterministic_weights_f32(0xFA30, b_cnt * h_kv * s_kv * d, 0.8));

        // 1. Untiled simulation must match eval_graph(H14Fp16AccumFp32) at 0 ULP bit-exact.
        let untiled_cfg = SchedulerConfig::m2_h14_safe();
        let untiled_sched = schedule_graph(&g, &untiled_cfg).unwrap();
        assert_eq!(untiled_sched.strategy, TileStrategy::Untiled);
        let untiled_hwx = compile_and_emit(&g, &untiled_sched, &EmitConfig::m2_h14_default()).unwrap();
        let untiled_sim = simulate_scheduled_graph(&g, &untiled_sched, &ins).unwrap();
        let untiled_hwx_sim = simulate_hwx(untiled_hwx.decoded(), &ins, &untiled_cfg).unwrap();
        let fp16_ref = eval_graph(&g, &ins, EvalPrecision::H14Fp16AccumFp32).unwrap();
        let fp32_ref = eval_graph(&g, &ins, EvalPrecision::Fp32Reference).unwrap();
        assert_eq!(untiled_sim.outputs[&o], fp16_ref[&o]);
        assert_eq!(untiled_hwx_sim.outputs[&o], fp16_ref[&o]);

        // 2. Tight PingPong budget forcing multi-Q, multi-KV PerOp3d tiling with Bank 0 / Bank 1.
        let mut tiled_cfg = SchedulerConfig::with_sram_budget(32 * 1024);
        tiled_cfg.double_buffer_pingpong = true;
        let tiled_sched = schedule_graph(&g, &tiled_cfg).unwrap();
        assert_eq!(tiled_sched.strategy, TileStrategy::PerOp3d);
        assert!(tiled_sched.tiles.iter().any(|t| t.accumulate_partial));
        assert!(tiled_sched.tiles.iter().any(|t| t.sram_bank_base_offset > 0));

        let tiled_hwx = compile_and_emit(&g, &tiled_sched, &EmitConfig::m2_h14_default()).unwrap();
        let tiled_sim = simulate_scheduled_graph(&g, &tiled_sched, &ins).unwrap();
        let tiled_hwx_sim = simulate_hwx(tiled_hwx.decoded(), &ins, &tiled_cfg).unwrap();

        // Schedule simulator and direct HWX TD simulator must agree bit-for-bit (0 ULP)!
        assert_eq!(tiled_hwx_sim.outputs[&o], tiled_sim.outputs[&o]);
        assert!(tiled_sim.metrics.meets_h14_guardrails());
        assert!(tiled_hwx_sim.metrics.meets_h14_guardrails());
        assert!(tiled_sim.metrics.peak_sram_bytes <= 32 * 1024);
        assert_eq!(tiled_sim.metrics.agx_gpu_vram_bytes, 0);

        let diff = compute_differential_metrics(
            &tiled_hwx_sim.outputs[&o],
            &fp32_ref[&o],
            0.05,
            0.05,
            5e-3,
            2e-2,
        )
        .unwrap();
        assert!(
            diff.all_finite && diff.max_abs_err <= 2e-3 && diff.cosine_similarity >= 0.9999,
            "tiled PingPong FlashAttention drift vs f64/fp32 oracle: {diff:?}"
        );

        // 3. Corrupting a continuation KV-tile TD to alias K_tile onto pinned Q_tile MUST corrupt output.
        let mut corrupted = tiled_hwx.decoded().clone();
        let cont_td = corrupted
            .task_descriptors
            .iter_mut()
            .find(|td| (td.subop_flags & (1 << 3)) == 0)
            .expect("must have KV continuation TD");
        cont_td.src1_sram_offset = cont_td.src0_sram_offset;
        let bad_sim = simulate_hwx(&corrupted, &ins, &tiled_cfg).unwrap();
        assert_ne!(
            bad_sim.outputs[&o], tiled_hwx_sim.outputs[&o],
            "aliasing K_tile onto pinned Q_tile must visibly corrupt simulated SRAM output"
        );
    }

    #[test]
    fn quantized_matmul_w4a16_k_split_pingpong_sim_and_hwx_match_dequant_bit_exact() {
        use crate::h14_ir::{dequantize_weight_int4_grouped, quantize_weight_int4_grouped};

        for (wt_dtype, gs) in [
            (DType::Int4Sym, QuantGroupSize::G32),
            (DType::UInt4Asym, QuantGroupSize::G64),
        ] {
            let (m, k, n) = (16, 256, 64);
            let group_elems = gs.resolve(k);
            let k_groups = k / group_elems;
            let asym = wt_dtype == DType::UInt4Asym;
            let raw_w = deterministic_weights_f32(0x9401 + wt_dtype as u64, n * k, 0.5);
            let (q4, sz) = quantize_weight_int4_grouped(&raw_w, n, k, group_elems, asym)
                .expect("quantize W4");
            let sz_planes = if asym { 2 } else { 1 };
            let deq_w =
                dequantize_weight_int4_grouped(&q4, &sz, n, k, group_elems, asym, true).unwrap();

            let mut b = H14GraphBuilder::new("sim_w4a16_ksplit");
            let a = b.input("a", TensorShape::matrix2d(m, k), DType::Fp16).unwrap();
            let w_q4 = b
                .weight("w_q4", TensorShape::matrix2d(n, k), wt_dtype, Some(q4))
                .unwrap();
            let sz_t = b
                .weight(
                    "sz",
                    TensorShape::nchw(1, k_groups, sz_planes, n),
                    DType::Fp16,
                    Some(sz),
                )
                .unwrap();
            let y = b
                .quantized_matmul("qmm", a, w_q4, sz_t, None, gs, true, 1.0, 1.0, DType::Fp16)
                .unwrap();
            b.mark_output(y).unwrap();
            let q_graph = b.build().unwrap();

            // Naive dequantized FP16 MatMul graph for bit-exact parity proof.
            let mut b_ref = H14GraphBuilder::new("sim_w4a16_naive_dequant");
            let a_ref = b_ref
                .input("a", TensorShape::matrix2d(m, k), DType::Fp16)
                .unwrap();
            let w_ref = b_ref
                .weight("w_fp16", TensorShape::matrix2d(n, k), DType::Fp16, Some(deq_w))
                .unwrap();
            let y_ref = b_ref
                .matmul("mm_ref", a_ref, w_ref, None, true, 1.0, DType::Fp16)
                .unwrap();
            b_ref.mark_output(y_ref).unwrap();
            let ref_graph = b_ref.build().unwrap();

            let x_vals = deterministic_weights_f32(0x9409 + wt_dtype as u64, m * k, 0.75);
            let mut ins = BTreeMap::new();
            ins.insert(a, x_vals.clone());
            let mut ref_ins = BTreeMap::new();
            ref_ins.insert(a_ref, x_vals);
            let naive_out = eval_graph(&ref_graph, &ref_ins, EvalPrecision::H14Fp16AccumFp32).unwrap();

            // 1. Untiled simulation + HWX match naive dequantized FP16 MatMul at 0 ULP!
            let safe_cfg = SchedulerConfig::m2_h14_safe();
            let untiled_sched = schedule_graph(&q_graph, &safe_cfg).unwrap();
            let untiled_hwx =
                compile_and_emit(&q_graph, &untiled_sched, &EmitConfig::m2_h14_default()).unwrap();
            let untiled_sim = simulate_scheduled_graph(&q_graph, &untiled_sched, &ins).unwrap();
            let untiled_hwx_sim =
                simulate_hwx(untiled_hwx.decoded(), &ins, &safe_cfg).unwrap();
            assert_eq!(untiled_sim.outputs[&y], naive_out[&y_ref]);
            assert_eq!(untiled_hwx_sim.outputs[&y], naive_out[&y_ref]);
            assert_eq!(untiled_sim.metrics.int4_dequant_mac_ops, (m * n * k) as u64);

            // 2. Tight PingPong K-split (forces group-aligned K-split + Bank 0/1 PingPong!).
            let mut tight_cfg = SchedulerConfig::with_sram_budget(16 * 1024);
            tight_cfg.double_buffer_pingpong = true;
            let tiled_sched = schedule_graph(&q_graph, &tight_cfg).unwrap();
            assert_eq!(tiled_sched.strategy, TileStrategy::PerOp3d);
            assert!(
                tiled_sched.tiles.iter().any(|t| t.accumulate_partial),
                "expected K-split accumulate_partial tiles for {wt_dtype:?} {gs:?}"
            );
            let tiled_hwx =
                compile_and_emit(&q_graph, &tiled_sched, &EmitConfig::m2_h14_default()).unwrap();
            let tiled_sim = simulate_scheduled_graph(&q_graph, &tiled_sched, &ins).unwrap();
            let tiled_hwx_sim =
                simulate_hwx(tiled_hwx.decoded(), &ins, &tight_cfg).unwrap();

            // Exact bit-for-bit 0 ULP parity across K-split PingPong sim, HWX sim, and naive dequant!
            assert_eq!(tiled_sim.outputs[&y], naive_out[&y_ref]);
            assert_eq!(tiled_hwx_sim.outputs[&y], naive_out[&y_ref]);
            assert_eq!(tiled_sim.metrics.int4_dequant_mac_ops, (m * n * k) as u64);
            assert!(tiled_sim.metrics.meets_h14_guardrails());
            assert!(tiled_hwx_sim.metrics.meets_h14_guardrails());
            assert!(tiled_sim.metrics.peak_sram_bytes <= 16 * 1024);
            assert_eq!(tiled_sim.metrics.agx_gpu_vram_bytes, 0);
        }
    }
}
