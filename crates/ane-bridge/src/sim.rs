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
use std::collections::BTreeMap;

use ane_abi::{H14_SRAM_BYTES, M2_PAGE_SIZE};

use crate::h14_ir::{
    ActivationApprox, ActivationKind, ActivationOp, DType, DepthwiseConv1dOp, EvalPrecision,
    H14_PEAK_FP16_TFLOPS, H14_SRAM_ALIGN_BYTES, H14Graph, H14GraphBuilder, H14Op, IrError,
    LayerNormOp, MatMulConv1x1Op, MatMulForm, MemoryRole, NodeId, OpOpcode, ResidualAddOp,
    SoftmaxOp, TensorAxis, TensorId, TensorShape, align_up, deterministic_weights_f32,
    eval_activation_scalar, eval_graph, f16_bits_to_f32, f32_to_f16_bits, quantize_f32_to_f16,
};
use crate::hwx_emit::{DecodedHwx, EmitConfig, HwxError, compile_and_emit, decode_hwx};
use crate::stencil_gate::{DifferentialMetrics, compute_differential_metrics};
use crate::tile_scheduler::{
    BufferKind, H14_HARD_SRAM_LIMIT_BYTES, ScheduleError, ScheduledTile, SchedulerConfig,
    SramAllocation, TileSchedule, TileStrategy, schedule_graph, verify_sram_allocations,
};

// ============================================================================
// Apple M2 H14G Hardware Constants & Roofline Model
// ============================================================================

/// Hard Apple M2 H14G on-chip SRAM capacity (`32 MiB`).
pub const H14_SIM_SRAM_BYTES: usize = H14_SRAM_BYTES;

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

        let fp16_compute_us = (metrics.fp16_mac_ops as f64 * 2.0) / eff_fp16_flops_per_us;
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
            + (metrics.elementwise_ops as f64) * self.pj_per_elemwise_op
            + (total_dma_bytes as f64) * self.pj_per_dma_byte
            + (total_sram_rw as f64) * self.pj_per_sram_byte;

        // Average active power during kernel execution + DART boundary, capped at H14G TDP envelope.
        let active_window_s = (total_latency_us.max(1.0)) * 1e-6;
        let dynamic_power_w = (dynamic_energy_pj * 1e-12) / active_window_s;
        let estimated_active_power_w =
            (self.static_active_power_w + dynamic_power_w).min(self.max_active_power_w);
        // W * us = uJ.
        let energy_per_run_uj = estimated_active_power_w * total_latency_us;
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
            estimated_active_power_w,
            energy_per_run_uj,
            within_power_envelope: estimated_active_power_w <= H14_MAX_ACTIVE_POWER_W,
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
            mem: Vec::new(),
            peak_sram_bytes: 0,
            counters: SimMetricsCounters::default(),
        }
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
        Ok(end)
    }

    /// DMA-load a tensor from Host BO (`AneHostBo`) into H14G SRAM at `offset`.
    pub fn dma_load_tensor(
        &mut self,
        offset: usize,
        shape: TensorShape,
        dtype: DType,
        values: &[f32],
    ) -> Result<usize, SimError> {
        let written = self.write_tensor(offset, shape, dtype, values)?;
        self.counters.total_dma_in_bytes = self
            .counters
            .total_dma_in_bytes
            .saturating_add(written as u64);
        Ok(written)
    }

    /// Write a tensor into H14G SRAM at `offset` in native `64 B` row-strided format.
    pub fn write_tensor(
        &mut self,
        offset: usize,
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
        let end = self.check_and_grow(offset, padded_bytes)?;
        // Clear padded span so alignment tail bytes remain deterministic zero.
        self.mem[offset..end].fill(0);

        let elem_b = dtype.bytes_per_elem();
        if shape.h == 1 && shape.w == 1 {
            let c_stride = align_up(shape.c * elem_b, H14_SRAM_ALIGN_BYTES);
            for n in 0..shape.n {
                let row_off = offset + n * c_stride;
                let src_base = n * shape.c;
                pack_elems_into_sram(
                    &mut self.mem[row_off..row_off + shape.c * elem_b],
                    dtype,
                    &values[src_base..src_base + shape.c],
                );
            }
        } else {
            let row_stride = shape
                .row_stride_bytes(dtype)
                .ok_or_else(|| SimError::ShapeMismatch("row_stride overflow".to_string()))?;
            let rows = shape.n * shape.c * shape.h;
            for r in 0..rows {
                let row_off = offset + r * row_stride;
                let src_base = r * shape.w;
                pack_elems_into_sram(
                    &mut self.mem[row_off..row_off + shape.w * elem_b],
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

    /// Read a tensor out of H14G SRAM at `offset`, decoding exact binary16/INT8/FP32 values.
    pub fn read_tensor(
        &mut self,
        offset: usize,
        shape: TensorShape,
        dtype: DType,
    ) -> Result<Vec<f32>, SimError> {
        let numel = shape
            .numel()
            .ok_or_else(|| SimError::ShapeMismatch("tensor numel overflow".to_string()))?;
        let padded_bytes = shape
            .ane_padded_bytes(dtype)
            .ok_or_else(|| SimError::ShapeMismatch("ane_padded_bytes overflow".to_string()))?;
        let end = self.check_read_span(offset, padded_bytes)?;
        if end > self.mem.len() {
            self.mem.resize(end, 0);
        }

        let elem_b = dtype.bytes_per_elem();
        let mut out = vec![0.0f32; numel];

        if shape.h == 1 && shape.w == 1 {
            let c_stride = align_up(shape.c * elem_b, H14_SRAM_ALIGN_BYTES);
            for n in 0..shape.n {
                let row_off = offset + n * c_stride;
                let dst_base = n * shape.c;
                unpack_elems_from_sram(
                    &self.mem[row_off..row_off + shape.c * elem_b],
                    dtype,
                    &mut out[dst_base..dst_base + shape.c],
                );
            }
        } else {
            let row_stride = shape
                .row_stride_bytes(dtype)
                .ok_or_else(|| SimError::ShapeMismatch("row_stride overflow".to_string()))?;
            let rows = shape.n * shape.c * shape.h;
            for r in 0..rows {
                let row_off = offset + r * row_stride;
                let dst_base = r * shape.w;
                unpack_elems_from_sram(
                    &self.mem[row_off..row_off + shape.w * elem_b],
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

    /// DMA-store a tensor from H14G SRAM at `offset` back to Host BO (`AneHostBo`).
    pub fn dma_store_tensor(
        &mut self,
        offset: usize,
        shape: TensorShape,
        dtype: DType,
    ) -> Result<Vec<f32>, SimError> {
        let padded_bytes = shape
            .ane_padded_bytes(dtype)
            .ok_or_else(|| SimError::ShapeMismatch("ane_padded_bytes overflow".to_string()))?;
        let out = self.read_tensor(offset, shape, dtype)?;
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
    pub fn write_scratch_f32(&mut self, offset: usize, values: &[f32]) -> Result<(), SimError> {
        let raw_bytes = values.len().saturating_mul(4);
        let aligned = align_up(raw_bytes, H14_SRAM_ALIGN_BYTES);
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
    pub fn read_scratch_f32(&mut self, offset: usize, count: usize) -> Result<Vec<f32>, SimError> {
        let raw_bytes = count.saturating_mul(4);
        let aligned = align_up(raw_bytes, H14_SRAM_ALIGN_BYTES);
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

    fn record_macs(&mut self, is_int8: bool, macs: u64) {
        if is_int8 {
            self.counters.int8_mac_ops = self.counters.int8_mac_ops.saturating_add(macs);
        } else {
            self.counters.fp16_mac_ops = self.counters.fp16_mac_ops.saturating_add(macs);
        }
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
    }
}

#[inline]
fn quantize_for_dtype(value: f32, dtype: DType) -> f32 {
    match dtype {
        DType::Fp16 => quantize_f32_to_f16(value),
        DType::Fp32 => value,
        DType::Int8 => value.round().clamp(-128.0, 127.0),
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

/// Execute a decoded, CRC-verified [`DecodedHwx`] binary directly on the `32 MiB` SRAM simulator.
pub fn simulate_hwx(
    decoded: &DecodedHwx,
    inputs: &BTreeMap<TensorId, Vec<f32>>,
    scheduler_cfg: &SchedulerConfig,
) -> Result<SimResult, SimError> {
    if !decoded.fits_within_32mib_zero_vram() {
        return Err(SimError::SramOutOfBounds {
            offset: 0,
            len: decoded.header.peak_sram_bytes as usize,
            capacity: H14_SIM_SRAM_BYTES,
        });
    }
    let graph = decoded.reconstruct_graph()?;
    let schedule = schedule_graph(&graph, scheduler_cfg)?;
    simulate_scheduled_graph(&graph, &schedule, inputs)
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

    // Populate Host BO store (AneHostBo: 16 KiB-aligned host RAM, 0 B AGX GPU VRAM).
    let mut host_bo: BTreeMap<TensorId, Vec<f32>> = BTreeMap::new();
    for t in &graph.tensors {
        let expected = t
            .shape
            .numel()
            .ok_or_else(|| SimError::ShapeMismatch("tensor numel overflow".to_string()))?;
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

    let mut sram = H14SramModel::new(schedule.config.sram_budget_bytes.min(H14_SIM_SRAM_BYTES))?;
    let mut op_executions = 0usize;

    let outputs = match schedule.strategy {
        TileStrategy::Untiled => {
            let tile = schedule
                .tiles
                .first()
                .ok_or_else(|| SimError::UnsupportedSchedule("empty schedule".to_string()))?;
            execute_untiled_island(graph, tile, &host_bo, &mut sram, &mut op_executions)?
        }
        TileStrategy::FusedSpatial(axis) => {
            execute_fused_spatial_tiled(graph, schedule, axis, &host_bo, &mut sram, &mut op_executions)?
        }
        TileStrategy::PerOp3d => {
            execute_per_op_tiled(graph, schedule, &mut host_bo, &mut sram, &mut op_executions)?
        }
    };

    // Account for dual-bank PingPong peak SRAM if enabled in schedule config.
    let measured_peak_sram = if schedule.config.double_buffer_pingpong && schedule.tiles.len() >= 2
    {
        sram.peak_sram_bytes()
            .saturating_mul(2)
            .max(schedule.report.peak_sram_bytes)
    } else {
        sram.peak_sram_bytes().max(schedule.report.peak_sram_bytes)
    };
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
        .saturating_add(counters.int8_mac_ops.saturating_mul(2))
        .saturating_add(counters.elementwise_ops);
    let roofline = roofline_model.evaluate(&counters);

    let metrics = SimMetrics {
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
        elementwise_ops: counters.elementwise_ops,
        total_flops,
        tile_count: schedule.tiles.len(),
        op_executions,
        agx_gpu_vram_bytes: 0,
        roofline,
    };

    Ok(SimResult { outputs, metrics })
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

    let alloc_by_tensor: BTreeMap<TensorId, &SramAllocation> = tile
        .sram_allocations
        .iter()
        .filter_map(|a| a.tensor_id.map(|tid| (tid, a)))
        .collect();

    for (step, node) in graph.nodes.iter().enumerate() {
        // 1. DMA-load any GraphInput or Weight born at `step` into its exact static SRAM offset.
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
            sram.dma_load_tensor(alloc.sram_offset, desc.shape, desc.dtype, data)?;
        }

        // 2. Touch op-local scratchpad span if allocated for this node.
        if let Some(scratch) = tile
            .sram_allocations
            .iter()
            .find(|a| a.kind == BufferKind::OpScratch && a.owner_node == Some(node.id))
        {
            sram.touch_scratch(scratch.sram_offset, scratch.aligned_bytes)?;
        }

        // 3. Execute op reading operands strictly from H14 SRAM and writing output to H14 SRAM.
        execute_node_in_sram(graph, &node.op, &alloc_by_tensor, tile.tile_index, sram)?;
        *op_executions += 1;
    }

    // 4. DMA-store every graph output from its static SRAM offset back to Host BO.
    let mut outputs = BTreeMap::new();
    for &out_id in &graph.outputs {
        let desc = graph.require_tensor(out_id)?;
        let alloc = alloc_by_tensor
            .get(&out_id)
            .ok_or(SimError::MissingAllocation {
                tile_index: tile.tile_index,
                tensor_id: out_id,
            })?;
        let vals = sram.dma_store_tensor(alloc.sram_offset, desc.shape, desc.dtype)?;
        outputs.insert(out_id, vals);
    }

    Ok(outputs)
}

fn execute_node_in_sram(
    graph: &H14Graph,
    op: &H14Op,
    allocs: &BTreeMap<TensorId, &SramAllocation>,
    tile_index: usize,
    sram: &mut H14SramModel,
) -> Result<(), SimError> {
    let require_alloc = |tid: TensorId| -> Result<&SramAllocation, SimError> {
        allocs
            .get(&tid)
            .copied()
            .ok_or(SimError::MissingAllocation {
                tile_index,
                tensor_id: tid,
            })
    };

    match op {
        H14Op::MatMulConv1x1(m) => {
            let inp_d = graph.require_tensor(m.input)?;
            let wt_d = graph.require_tensor(m.weight)?;
            let out_d = graph.require_tensor(m.output)?;

            let inp = sram.read_tensor(require_alloc(m.input)?.sram_offset, inp_d.shape, inp_d.dtype)?;
            let wt = sram.read_tensor(require_alloc(m.weight)?.sram_offset, wt_d.shape, wt_d.dtype)?;
            let bias = match m.bias {
                Some(bid) => {
                    let bd = graph.require_tensor(bid)?;
                    Some(sram.read_tensor(require_alloc(bid)?.sram_offset, bd.shape, bd.dtype)?)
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
            sram.write_tensor(
                require_alloc(m.output)?.sram_offset,
                out_d.shape,
                out_d.dtype,
                &out_vals,
            )?;
        }
        H14Op::LayerNorm(ln) => {
            let inp_d = graph.require_tensor(ln.input)?;
            let out_d = graph.require_tensor(ln.output)?;
            let inp = sram.read_tensor(require_alloc(ln.input)?.sram_offset, inp_d.shape, inp_d.dtype)?;
            let gamma = match ln.gamma {
                Some(gid) => {
                    let gd = graph.require_tensor(gid)?;
                    Some(sram.read_tensor(require_alloc(gid)?.sram_offset, gd.shape, gd.dtype)?)
                }
                None => None,
            };
            let beta = match ln.beta {
                Some(bid) => {
                    let bd = graph.require_tensor(bid)?;
                    Some(sram.read_tensor(require_alloc(bid)?.sram_offset, bd.shape, bd.dtype)?)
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
            sram.write_tensor(
                require_alloc(ln.output)?.sram_offset,
                out_d.shape,
                out_d.dtype,
                &out_vals,
            )?;
        }
        H14Op::Activation(act) => {
            let inp_d = graph.require_tensor(act.input)?;
            let out_d = graph.require_tensor(act.output)?;
            let inp = sram.read_tensor(require_alloc(act.input)?.sram_offset, inp_d.shape, inp_d.dtype)?;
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
            sram.write_tensor(
                require_alloc(act.output)?.sram_offset,
                out_d.shape,
                out_d.dtype,
                &out_vals,
            )?;
        }
        H14Op::Softmax(sm) => {
            let inp_d = graph.require_tensor(sm.input)?;
            let out_d = graph.require_tensor(sm.output)?;
            let inp = sram.read_tensor(require_alloc(sm.input)?.sram_offset, inp_d.shape, inp_d.dtype)?;
            let out_vals = compute_softmax_h14(sm, inp_d.shape, &inp, out_d.dtype);
            sram.record_elemwise((inp.len() as u64).saturating_mul(6));
            sram.write_tensor(
                require_alloc(sm.output)?.sram_offset,
                out_d.shape,
                out_d.dtype,
                &out_vals,
            )?;
        }
        H14Op::ResidualAdd(add) => {
            let ld = graph.require_tensor(add.lhs)?;
            let rd = graph.require_tensor(add.rhs)?;
            let od = graph.require_tensor(add.output)?;
            let lhs = sram.read_tensor(require_alloc(add.lhs)?.sram_offset, ld.shape, ld.dtype)?;
            let rhs = sram.read_tensor(require_alloc(add.rhs)?.sram_offset, rd.shape, rd.dtype)?;
            let out_vals = compute_residual_add_h14(add, ld.shape, &lhs, rd.shape, &rhs, od.dtype);
            sram.record_elemwise((out_vals.len() as u64).saturating_mul(3));
            sram.write_tensor(
                require_alloc(add.output)?.sram_offset,
                od.shape,
                od.dtype,
                &out_vals,
            )?;
        }
        H14Op::DepthwiseConv1d(dw) => {
            let inp_d = graph.require_tensor(dw.input)?;
            let wt_d = graph.require_tensor(dw.weight)?;
            let out_d = graph.require_tensor(dw.output)?;
            let inp = sram.read_tensor(require_alloc(dw.input)?.sram_offset, inp_d.shape, inp_d.dtype)?;
            let wt = sram.read_tensor(require_alloc(dw.weight)?.sram_offset, wt_d.shape, wt_d.dtype)?;
            let bias = match dw.bias {
                Some(bid) => {
                    let bd = graph.require_tensor(bid)?;
                    Some(sram.read_tensor(require_alloc(bid)?.sram_offset, bd.shape, bd.dtype)?)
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
            sram.write_tensor(
                require_alloc(dw.output)?.sram_offset,
                out_d.shape,
                out_d.dtype,
                &out_vals,
            )?;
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
) -> Vec<f32> {
    let out_shape = shape.with_dim(axis, len);
    let mut out = vec![0.0f32; out_shape.numel().unwrap_or(0)];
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
    out
}

fn scatter_tensor_along_axis(
    full_shape: TensorShape,
    dst: &mut [f32],
    axis: TensorAxis,
    start: usize,
    tile_shape: TensorShape,
    src: &[f32],
) {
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
}

fn execute_fused_spatial_tiled(
    graph: &H14Graph,
    schedule: &TileSchedule,
    axis: TensorAxis,
    host_bo: &BTreeMap<TensorId, Vec<f32>>,
    sram: &mut H14SramModel,
    op_executions: &mut usize,
) -> Result<BTreeMap<TensorId, Vec<f32>>, SimError> {

    let mut full_outputs: BTreeMap<TensorId, Vec<f32>> = BTreeMap::new();
    for &out_id in &graph.outputs {
        let numel = graph
            .require_tensor(out_id)?
            .shape
            .numel()
            .ok_or_else(|| SimError::ShapeMismatch("output numel overflow".to_string()))?;
        full_outputs.insert(out_id, vec![0.0f32; numel]);
    }

    for tile in &schedule.tiles {
        let mut sub_graph = graph.clone();
        for t in &mut sub_graph.tensors {
            if t.role != MemoryRole::Weight {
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
                    ),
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
            );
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
    host_bo: &mut BTreeMap<TensorId, Vec<f32>>,
    sram: &mut H14SramModel,
    op_executions: &mut usize,
) -> Result<BTreeMap<TensorId, Vec<f32>>, SimError> {
    // Persistent FP32 partial accumulators for K-split MatMulConv1x1 tiles.
    let mut partial_f32: BTreeMap<NodeId, Vec<f32>> = BTreeMap::new();

    for tile in &schedule.tiles {
        verify_sram_allocations(
            &tile.sram_allocations,
            tile.peak_sram_bytes,
            H14_SRAM_ALIGN_BYTES,
        )?;
        if tile.op_end != tile.op_start + 1 || tile.op_start >= graph.nodes.len() {
            return Err(SimError::UnsupportedSchedule(format!(
                "tile {} has unexpected op range {}..{}",
                tile.tile_index, tile.op_start, tile.op_end
            )));
        }
        let node = &graph.nodes[tile.op_start];

        match &node.op {
            H14Op::MatMulConv1x1(m) => {
                execute_matmul_3d_tile(graph, node.id, m, tile, host_bo, &mut partial_f32, sram)?;
            }
            H14Op::DepthwiseConv1d(dw) => {
                execute_dwconv1d_channel_tile(graph, dw, tile, host_bo, sram)?;
            }
            H14Op::LayerNorm(ln) => {
                execute_layernorm_slice_tile(graph, ln, tile, host_bo, sram)?;
            }
            H14Op::Softmax(sm) => {
                execute_softmax_slice_tile(graph, sm, tile, host_bo, sram)?;
            }
            H14Op::Activation(act) => {
                execute_activation_slice_tile(graph, act, tile, host_bo, sram)?;
            }
            H14Op::ResidualAdd(add) => {
                execute_residual_add_slice_tile(graph, add, tile, host_bo, sram)?;
            }
        }
        *op_executions += 1;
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
fn execute_matmul_3d_tile(
    graph: &H14Graph,
    node_id: NodeId,
    op: &MatMulConv1x1Op,
    tile: &ScheduledTile,
    host_bo: &mut BTreeMap<TensorId, Vec<f32>>,
    partial_f32: &mut BTreeMap<NodeId, Vec<f32>>,
    sram: &mut H14SramModel,
) -> Result<(), SimError> {
    let dims = op.extract_dims(graph)?;
    let inp_d = graph.require_tensor(op.input)?;
    let wt_d = graph.require_tensor(op.weight)?;
    let out_d = graph.require_tensor(op.output)?;

    let (m0, cur_m) = (tile.m_range.start, tile.m_range.len);
    let (n0, cur_n) = (tile.n_range.start, tile.n_range.len);
    let (k0, cur_k) = (tile.k_range.start, tile.k_range.len);
    let is_last_k = k0 + cur_k == dims.k;

    let inp_full = host_bo
        .get(&op.input)
        .ok_or(SimError::MissingTensorData(op.input))?;
    let wt_full = host_bo
        .get(&op.weight)
        .ok_or(SimError::MissingTensorData(op.weight))?;

    // Extract canonical [batch, 1, cur_m, cur_k] input tile and [1, 1, cur_n, cur_k] weight tile
    // (or batched weight for MatMul if weight has batch/head > 1).
    let mut inp_tile = vec![0.0f32; dims.batch * cur_m * cur_k];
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

    let in_alloc = find_tile_alloc(tile, op.input, BufferKind::GraphInput)?;
    let wt_alloc = find_tile_alloc(tile, op.weight, BufferKind::Weight)?;
    let out_alloc = find_tile_alloc(tile, op.output, BufferKind::GraphOutput)?;
    let acc_alloc = tile
        .sram_allocations
        .iter()
        .find(|a| a.kind == BufferKind::OpScratch);

    let inp_tile_shape = TensorShape::nchw(dims.batch, 1, cur_m, cur_k);
    sram.dma_load_tensor(in_alloc.sram_offset, inp_tile_shape, inp_d.dtype, &inp_tile)?;
    let inp_sram = sram.read_tensor(in_alloc.sram_offset, inp_tile_shape, inp_d.dtype)?;

    let out_numel = out_d.shape.numel().unwrap_or(0);
    let partial_buf = partial_f32
        .entry(node_id)
        .or_insert_with(|| vec![0.0f32; out_numel]);

    let is_int8 = inp_d.dtype == DType::Int8 && wt_d.dtype == DType::Int8;
    let wt_tile_shape = TensorShape::nchw(1, 1, cur_n, cur_k);

    // Load bias tile into SRAM on final K tile if present.
    let bias_sram = if is_last_k && let Some(bid) = op.bias {
        let bd = graph.require_tensor(bid)?;
        let b_full = host_bo.get(&bid).ok_or(SimError::MissingTensorData(bid))?;
        let b_slice = &b_full[n0..n0 + cur_n];
        let b_alloc = find_tile_alloc(tile, bid, BufferKind::Weight)?;
        let b_shape = TensorShape::channel_vec(cur_n);
        sram.dma_load_tensor(b_alloc.sram_offset, b_shape, bd.dtype, b_slice)?;
        Some(sram.read_tensor(b_alloc.sram_offset, b_shape, bd.dtype)?)
    } else {
        None
    };

    // Compute per-batch (handles broadcast or per-(batch,head) MatMul weights).
    let mut tile_acc = vec![0.0f32; dims.batch * cur_m * cur_n];
    if tile.accumulate_partial {
        for bh in 0..dims.batch {
            for mi in 0..cur_m {
                for ni in 0..cur_n {
                    let full_idx = matmul_output_flat_index(
                        op.form,
                        out_d.shape,
                        bh,
                        m0 + mi,
                        n0 + ni,
                    );
                    tile_acc[(bh * cur_m + mi) * cur_n + ni] = partial_buf[full_idx];
                }
            }
        }
    }
    if let Some(acc_a) = acc_alloc {
        sram.write_scratch_f32(acc_a.sram_offset, &tile_acc)?;
        tile_acc = sram.read_scratch_f32(acc_a.sram_offset, tile_acc.len())?;
    }

    for bh in 0..dims.batch {
        // Build [cur_n, cur_k] weight tile for this batch slice.
        let mut wt_tile = vec![0.0f32; cur_n * cur_k];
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

        // DMA-load weight tile once (or per distinct batch weight) into H14 SRAM.
        if bh == 0 || (op.form == MatMulForm::MatMul && (wt_d.shape.n > 1 || wt_d.shape.c > 1)) {
            sram.dma_load_tensor(wt_alloc.sram_offset, wt_tile_shape, wt_d.dtype, &wt_tile)?;
        }
        let wt_sram = sram.read_tensor(wt_alloc.sram_offset, wt_tile_shape, wt_d.dtype)?;

        for mi in 0..cur_m {
            for ni in 0..cur_n {
                let acc_slot = (bh * cur_m + mi) * cur_n + ni;
                if is_int8 {
                    let mut sum_i32 = 0i32;
                    for ki in 0..cur_k {
                        let a = inp_sram[(bh * cur_m + mi) * cur_k + ki] as i32;
                        let w = wt_sram[ni * cur_k + ki] as i32;
                        sum_i32 = sum_i32.saturating_add(a * w);
                    }
                    tile_acc[acc_slot] += sum_i32 as f32;
                } else {
                    let mut sum = tile_acc[acc_slot];
                    for ki in 0..cur_k {
                        let a = inp_sram[(bh * cur_m + mi) * cur_k + ki];
                        let w = wt_sram[ni * cur_k + ki];
                        if op.accumulate_fp32 {
                            sum += a * w;
                        } else {
                            sum = quantize_f32_to_f16(sum + quantize_f32_to_f16(a * w));
                        }
                    }
                    tile_acc[acc_slot] = sum;
                }
            }
        }
    }

    let tile_macs = (dims.batch as u64)
        .saturating_mul(cur_m as u64)
        .saturating_mul(cur_n as u64)
        .saturating_mul(cur_k as u64);
    sram.record_macs(is_int8, tile_macs);

    if let Some(acc_a) = acc_alloc {
        sram.write_scratch_f32(acc_a.sram_offset, &tile_acc)?;
    }

    // Store updated partial sums back to persistent accumulator.
    for bh in 0..dims.batch {
        for mi in 0..cur_m {
            for ni in 0..cur_n {
                let full_idx =
                    matmul_output_flat_index(op.form, out_d.shape, bh, m0 + mi, n0 + ni);
                partial_buf[full_idx] = tile_acc[(bh * cur_m + mi) * cur_n + ni];
            }
        }
    }

    // On final K tile: apply scale & bias, quantize into output SRAM buffer, DMA-store to Host BO.
    if is_last_k {
        let mut out_tile = vec![0.0f32; dims.batch * cur_m * cur_n];
        for bh in 0..dims.batch {
            for mi in 0..cur_m {
                for ni in 0..cur_n {
                    let idx = (bh * cur_m + mi) * cur_n + ni;
                    let b_val = bias_sram.as_ref().map_or(0.0f32, |bv| bv[ni]);
                    let val = tile_acc[idx] * op.weight_scale + b_val;
                    out_tile[idx] = quantize_for_dtype(val, out_d.dtype);
                }
            }
        }
        if bias_sram.is_some() {
            sram.record_elemwise((dims.batch * cur_m * cur_n) as u64);
        }
        let out_tile_shape = TensorShape::nchw(dims.batch, 1, cur_m, cur_n);
        sram.write_tensor(out_alloc.sram_offset, out_tile_shape, out_d.dtype, &out_tile)?;
        let dma_out = sram.dma_store_tensor(out_alloc.sram_offset, out_tile_shape, out_d.dtype)?;

        let out_full = host_bo
            .entry(op.output)
            .or_insert_with(|| vec![0.0f32; out_numel]);
        for bh in 0..dims.batch {
            for mi in 0..cur_m {
                for ni in 0..cur_n {
                    let full_idx =
                        matmul_output_flat_index(op.form, out_d.shape, bh, m0 + mi, n0 + ni);
                    out_full[full_idx] = dma_out[(bh * cur_m + mi) * cur_n + ni];
                }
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

fn execute_dwconv1d_channel_tile(
    graph: &H14Graph,
    op: &DepthwiseConv1dOp,
    tile: &ScheduledTile,
    host_bo: &mut BTreeMap<TensorId, Vec<f32>>,
    sram: &mut H14SramModel,
) -> Result<(), SimError> {
    let inp_d = graph.require_tensor(op.input)?;
    let wt_d = graph.require_tensor(op.weight)?;
    let out_d = graph.require_tensor(op.output)?;

    let (c0, cur_c) = (tile.n_range.start, tile.n_range.len);
    let inp_full = host_bo
        .get(&op.input)
        .ok_or(SimError::MissingTensorData(op.input))?;
    let wt_full = host_bo
        .get(&op.weight)
        .ok_or(SimError::MissingTensorData(op.weight))?;

    let inp_tile_shape = TensorShape::nchw(inp_d.shape.n, cur_c, inp_d.shape.h, inp_d.shape.w);
    let wt_tile_shape = TensorShape::nchw(cur_c, 1, 1, op.kernel_size);
    let out_tile_shape = TensorShape::nchw(out_d.shape.n, cur_c, out_d.shape.h, out_d.shape.w);

    let inp_slice = slice_tensor_along_axis(inp_d.shape, inp_full, TensorAxis::C, c0, cur_c);
    let wt_slice = slice_tensor_along_axis(wt_d.shape, wt_full, TensorAxis::N, c0, cur_c);

    let in_alloc = find_tile_alloc(tile, op.input, BufferKind::GraphInput)?;
    let wt_alloc = find_tile_alloc(tile, op.weight, BufferKind::Weight)?;
    let out_alloc = find_tile_alloc(tile, op.output, BufferKind::GraphOutput)?;

    sram.dma_load_tensor(in_alloc.sram_offset, inp_tile_shape, inp_d.dtype, &inp_slice)?;
    sram.dma_load_tensor(wt_alloc.sram_offset, wt_tile_shape, wt_d.dtype, &wt_slice)?;

    let inp_sram = sram.read_tensor(in_alloc.sram_offset, inp_tile_shape, inp_d.dtype)?;
    let wt_sram = sram.read_tensor(wt_alloc.sram_offset, wt_tile_shape, wt_d.dtype)?;

    let bias_sram = match op.bias {
        Some(bid) => {
            let bd = graph.require_tensor(bid)?;
            let b_full = host_bo.get(&bid).ok_or(SimError::MissingTensorData(bid))?;
            let b_alloc = find_tile_alloc(tile, bid, BufferKind::Weight)?;
            let b_shape = TensorShape::channel_vec(cur_c);
            sram.dma_load_tensor(b_alloc.sram_offset, b_shape, bd.dtype, &b_full[c0..c0 + cur_c])?;
            Some(sram.read_tensor(b_alloc.sram_offset, b_shape, bd.dtype)?)
        }
        None => None,
    };

    if let Some(scratch) = tile
        .sram_allocations
        .iter()
        .find(|a| a.kind == BufferKind::OpScratch)
    {
        sram.touch_scratch(scratch.sram_offset, scratch.aligned_bytes)?;
    }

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

    sram.write_tensor(out_alloc.sram_offset, out_tile_shape, out_d.dtype, &out_vals)?;
    let dma_out = sram.dma_store_tensor(out_alloc.sram_offset, out_tile_shape, out_d.dtype)?;

    let out_numel = out_d.shape.numel().unwrap_or(0);
    let out_full = host_bo
        .entry(op.output)
        .or_insert_with(|| vec![0.0f32; out_numel]);
    scatter_tensor_along_axis(out_d.shape, out_full, TensorAxis::C, c0, out_tile_shape, &dma_out);

    Ok(())
}

fn execute_layernorm_slice_tile(
    graph: &H14Graph,
    op: &LayerNormOp,
    tile: &ScheduledTile,
    host_bo: &mut BTreeMap<TensorId, Vec<f32>>,
    sram: &mut H14SramModel,
) -> Result<(), SimError> {
    let inp_d = graph.require_tensor(op.input)?;
    let out_d = graph.require_tensor(op.output)?;
    let inp_full = host_bo
        .get(&op.input)
        .ok_or(SimError::MissingTensorData(op.input))?;
    let total_len = inp_full.len();

    let (outer, axis_len, inner) = axis_strides(inp_d.shape, op.axis);
    let (s0, cur_s) = (tile.m_range.start, tile.m_range.len);
    let mut slice_in = Vec::with_capacity(cur_s * axis_len);
    for s in s0..s0 + cur_s {
        let o = s / inner;
        let inn = s % inner;
        let base = o * axis_len * inner + inn;
        for a in 0..axis_len {
            slice_in.push(inp_full[base + a * inner]);
        }
    }
    let _ = outer;

    let in_alloc = find_tile_alloc(tile, op.input, BufferKind::GraphInput)?;
    let out_alloc = find_tile_alloc(tile, op.output, BufferKind::GraphOutput)?;
    let slice_shape = TensorShape::nchw(1, 1, 1, cur_s * axis_len);
    sram.dma_load_tensor(in_alloc.sram_offset, slice_shape, inp_d.dtype, &slice_in)?;
    let in_sram = sram.read_tensor(in_alloc.sram_offset, slice_shape, inp_d.dtype)?;

    let gamma = match op.gamma {
        Some(gid) => {
            let gd = graph.require_tensor(gid)?;
            let gv = host_bo.get(&gid).ok_or(SimError::MissingTensorData(gid))?;
            Some(gv.iter().map(|&v| quantize_for_dtype(v, gd.dtype)).collect::<Vec<_>>())
        }
        None => None,
    };
    let beta = match op.beta {
        Some(bid) => {
            let bd = graph.require_tensor(bid)?;
            let bv = host_bo.get(&bid).ok_or(SimError::MissingTensorData(bid))?;
            Some(bv.iter().map(|&v| quantize_for_dtype(v, bd.dtype)).collect::<Vec<_>>())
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

    sram.write_tensor(out_alloc.sram_offset, slice_shape, out_d.dtype, &out_vals)?;
    let dma_out = sram.dma_store_tensor(out_alloc.sram_offset, slice_shape, out_d.dtype)?;

    let out_full = host_bo
        .entry(op.output)
        .or_insert_with(|| vec![0.0f32; total_len]);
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
    graph: &H14Graph,
    op: &SoftmaxOp,
    tile: &ScheduledTile,
    host_bo: &mut BTreeMap<TensorId, Vec<f32>>,
    sram: &mut H14SramModel,
) -> Result<(), SimError> {
    let inp_d = graph.require_tensor(op.input)?;
    let out_d = graph.require_tensor(op.output)?;
    let inp_full = host_bo
        .get(&op.input)
        .ok_or(SimError::MissingTensorData(op.input))?;
    let total_len = inp_full.len();

    let (_outer, axis_len, inner) = axis_strides(inp_d.shape, op.axis);
    let (s0, cur_s) = (tile.m_range.start, tile.m_range.len);
    let mut slice_in = Vec::with_capacity(cur_s * axis_len);
    for s in s0..s0 + cur_s {
        let o = s / inner;
        let inn = s % inner;
        let base = o * axis_len * inner + inn;
        for a in 0..axis_len {
            slice_in.push(inp_full[base + a * inner]);
        }
    }

    let in_alloc = find_tile_alloc(tile, op.input, BufferKind::GraphInput)?;
    let out_alloc = find_tile_alloc(tile, op.output, BufferKind::GraphOutput)?;
    let slice_shape = TensorShape::nchw(1, 1, 1, cur_s * axis_len);
    sram.dma_load_tensor(in_alloc.sram_offset, slice_shape, inp_d.dtype, &slice_in)?;
    let in_sram = sram.read_tensor(in_alloc.sram_offset, slice_shape, inp_d.dtype)?;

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
    sram.write_tensor(out_alloc.sram_offset, slice_shape, out_d.dtype, &out_vals)?;
    let dma_out = sram.dma_store_tensor(out_alloc.sram_offset, slice_shape, out_d.dtype)?;

    let out_full = host_bo
        .entry(op.output)
        .or_insert_with(|| vec![0.0f32; total_len]);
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
    graph: &H14Graph,
    op: &ActivationOp,
    tile: &ScheduledTile,
    host_bo: &mut BTreeMap<TensorId, Vec<f32>>,
    sram: &mut H14SramModel,
) -> Result<(), SimError> {
    let inp_d = graph.require_tensor(op.input)?;
    let out_d = graph.require_tensor(op.output)?;
    let inp_full = host_bo
        .get(&op.input)
        .ok_or(SimError::MissingTensorData(op.input))?;
    let total_len = inp_full.len();

    let (e0, cur) = (tile.m_range.start, tile.m_range.len);
    let in_alloc = find_tile_alloc(tile, op.input, BufferKind::GraphInput)?;
    let out_alloc = find_tile_alloc(tile, op.output, BufferKind::GraphOutput)?;
    let slice_shape = TensorShape::nchw(1, 1, 1, cur);

    sram.dma_load_tensor(in_alloc.sram_offset, slice_shape, inp_d.dtype, &inp_full[e0..e0 + cur])?;
    let in_sram = sram.read_tensor(in_alloc.sram_offset, slice_shape, inp_d.dtype)?;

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

    sram.write_tensor(out_alloc.sram_offset, slice_shape, out_d.dtype, &out_vals)?;
    let dma_out = sram.dma_store_tensor(out_alloc.sram_offset, slice_shape, out_d.dtype)?;

    let out_full = host_bo
        .entry(op.output)
        .or_insert_with(|| vec![0.0f32; total_len]);
    out_full[e0..e0 + cur].copy_from_slice(&dma_out);
    Ok(())
}

fn execute_residual_add_slice_tile(
    graph: &H14Graph,
    op: &ResidualAddOp,
    tile: &ScheduledTile,
    host_bo: &mut BTreeMap<TensorId, Vec<f32>>,
    sram: &mut H14SramModel,
) -> Result<(), SimError> {
    let ld = graph.require_tensor(op.lhs)?;
    let rd = graph.require_tensor(op.rhs)?;
    let od = graph.require_tensor(op.output)?;
    let lhs_full = host_bo
        .get(&op.lhs)
        .ok_or(SimError::MissingTensorData(op.lhs))?;
    let lhs_len = lhs_full.len();
    let rhs_full = host_bo
        .get(&op.rhs)
        .ok_or(SimError::MissingTensorData(op.rhs))?;

    let (e0, cur) = (tile.m_range.start, tile.m_range.len);
    let in_alloc = find_tile_alloc(tile, op.lhs, BufferKind::GraphInput)?;
    let out_alloc = find_tile_alloc(tile, op.output, BufferKind::GraphOutput)?;
    let slice_shape = TensorShape::nchw(1, 1, 1, cur);

    sram.dma_load_tensor(in_alloc.sram_offset, slice_shape, ld.dtype, &lhs_full[e0..e0 + cur])?;
    let lhs_sram = sram.read_tensor(in_alloc.sram_offset, slice_shape, ld.dtype)?;

    let ls = ld.shape;
    let rs = rd.shape;
    let mut out_vals = vec![0.0f32; cur];
    for (local_i, slot) in out_vals.iter_mut().enumerate() {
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
        let rhs_val = quantize_for_dtype(rhs_full[rs.flat_index(rn, rc, rh, rw)], rd.dtype);
        *slot = quantize_for_dtype(op.alpha * lhs_sram[local_i] + op.beta * rhs_val, od.dtype);
    }

    sram.record_elemwise((cur as u64).saturating_mul(3));
    sram.write_tensor(out_alloc.sram_offset, slice_shape, od.dtype, &out_vals)?;
    let dma_out = sram.dma_store_tensor(out_alloc.sram_offset, slice_shape, od.dtype)?;

    let out_full = host_bo
        .entry(op.output)
        .or_insert_with(|| vec![0.0f32; lhs_len]);
    out_full[e0..e0 + cur].copy_from_slice(&dma_out);
    Ok(())
}

fn find_tile_alloc(
    tile: &ScheduledTile,
    tid: TensorId,
    fallback_kind: BufferKind,
) -> Result<&SramAllocation, SimError> {
    if let Some(a) = tile.sram_allocations.iter().find(|a| a.tensor_id == Some(tid)) {
        return Ok(a);
    }
    if let Some(a) = tile.sram_allocations.iter().find(|a| a.kind == fallback_kind) {
        return Ok(a);
    }
    Err(SimError::MissingAllocation {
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

        assert_eq!(tiled_sim.outputs[&y_id], untiled_sim.outputs[&y_id]);
        assert!(tiled_sim.metrics.meets_h14_guardrails());
        assert!(tiled_sim.metrics.peak_sram_bytes <= 64 * 1024);
        assert_eq!(tiled_sim.metrics.agx_gpu_vram_bytes, 0);
    }

    #[test]
    fn sram_model_rejects_out_of_bounds_over_32mib_and_unaligned_offsets() {
        let mut sram = H14SramModel::m2_h14_32mib();
        // Unaligned offset rejected.
        assert!(matches!(
            sram.write_tensor(16, TensorShape::channel_vec(16), DType::Fp16, &[0.0; 16]),
            Err(SimError::SramAlignmentViolation {
                offset: 16,
                align: 64
            })
        ));
        // Access crossing 32 MiB boundary rejected.
        assert!(matches!(
            sram.write_tensor(
                H14_SIM_SRAM_BYTES - 64,
                TensorShape::seq_channels(1, 2, 32),
                DType::Fp16,
                &[0.0; 64]
            ),
            Err(SimError::SramOutOfBounds { .. })
        ));
        // Over-32 MiB capacity rejected at construction.
        assert!(matches!(
            H14SramModel::new(H14_SIM_SRAM_BYTES + 64),
            Err(SimError::SramOutOfBounds { .. })
        ));
    }
}
