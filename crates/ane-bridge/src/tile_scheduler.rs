//! Apple H14G (`T8112` / M2 ANE) `32 MiB` SRAM static buffer-lifetime tile allocator.
//!
//! Computes deterministic static SRAM byte offsets and automatic multi-tile
//! decompositions for validated [`H14Graph`]s while enforcing hard M2 hardware
//! guardrails:
//!
//! 1. **Hard `<= 32 MiB` H14G SRAM ceiling** ([`H14_HARD_SRAM_LIMIT_BYTES`], with
//!    [`H14_DEFAULT_SRAM_BUDGET_BYTES`] = `30 MiB` default safe cap).
//! 2. **Strict `0 B` AGX / Honeykrisp GPU VRAM (`0%` `gpu_mem_limit_pct`):**
//!    every buffer lives either in on-chip [`MemorySpace::H14Sram`] or in
//!    `16 KiB`-aligned [`MemorySpace::AneHostBo`] (`DRM_IOCTL_ANE_BO_INIT`).
//! 3. **Static buffer-lifetime reuse + pairwise soundness verification:**
//!    dead activations immediately return their SRAM span to a coalescing
//!    best-fit pool (with optional safe in-place aliasing for elementwise ops),
//!    and an independent `O(A^2)` verifier proves zero byte-range overlaps among
//!    all simultaneously live allocations.
//! 4. **Automatic spatial & 3D `(M, N, K)` tiling:** when an untiled graph
//!    exceeds the SRAM budget (even when a single weight matrix exceeds `32 MiB`),
//!    the scheduler automatically decomposes it into SRAM-resident tiles verified
//!    to stay `<= sram_budget_bytes <= 32 MiB`.

#![forbid(unsafe_code)]

use core::fmt;
use std::collections::{BTreeMap, BTreeSet};

use ane_abi::{
    AbiValidationError, DRM_ANE_MAX_BINDS, DrmAneExecIo, DrmAneGenericBind,
    H14_DART_FLUSH_MAX_RATIO_PCT, H14_ISLAND_MIN_US, H14_SAFE_BO_TOTAL_MAX_MB,
    H14_SAFE_SRAM_CAP_BYTES, H14_SRAM_BYTES, M2_PAGE_SIZE,
};

use crate::h14_ir::{
    DType, H14Graph, H14Op, H14_PEAK_FP16_TFLOPS, H14_SRAM_ALIGN_BYTES, IrError, MatMulForm,
    MemoryRole, MemorySpace, NodeId, OpOpcode, QuantGroupSize, TensorAxis, TensorId, TensorShape,
    align_up, checked_align_up, flash_attention_scratch_layout,
};

// ============================================================================
// Hardware ceilings & ABI buffer-type constants
// ============================================================================

/// Apple H14G hard on-chip SRAM ceiling (`32 MiB`).
pub const H14_HARD_SRAM_LIMIT_BYTES: usize = H14_SRAM_BYTES;

/// Conservative default SRAM working-set budget (`30 MiB`).
pub const H14_DEFAULT_SRAM_BUDGET_BYTES: usize = H14_SAFE_SRAM_CAP_BYTES;

/// Default host BO working-set cap (`512 MiB`, `0%` GPU GEM).
pub const H14_HOST_BO_CAP_BYTES: usize = (H14_SAFE_BO_TOTAL_MAX_MB as usize) * 1024 * 1024;

/// `DrmAneExecIo.buf_type` tag for external activation inputs.
pub const ANE_BUF_TYPE_INPUT: u32 = 1;
/// `DrmAneExecIo.buf_type` tag for external activation outputs.
pub const ANE_BUF_TYPE_OUTPUT: u32 = 2;
/// `DrmAneExecIo.buf_type` tag for static weights / affine parameters.
pub const ANE_BUF_TYPE_WEIGHT: u32 = 3;

// ============================================================================
// Configuration & Error Types
// ============================================================================

/// Configuration for the H14G static SRAM buffer-lifetime tile scheduler.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchedulerConfig {
    /// Target peak SRAM cap in bytes (`1..=32 MiB`, default `30 MiB`).
    pub sram_budget_bytes: usize,
    /// On-chip SRAM allocation alignment (power-of-two, `>= 64 B`, default `64 B`).
    pub sram_align_bytes: usize,
    /// Host `DRM_IOCTL_ANE_BO_INIT` page alignment (power-of-two, `>= 16 KiB`).
    pub host_bo_align_bytes: usize,
    /// Total host BO budget in bytes (default `512 MiB`, `0 B` AGX GPU VRAM).
    pub host_bo_cap_bytes: usize,
    /// Automatically decompose graphs whose untiled working set exceeds `sram_budget_bytes`.
    pub allow_tiling: bool,
    /// Allow safe in-place SRAM aliasing for elementwise ops (`Activation`, `ResidualAdd`).
    pub enable_inplace_reuse: bool,
    /// Reserve dual PingPong SRAM banks (each tile `<= sram_budget_bytes / 2`) for async overlap.
    pub double_buffer_pingpong: bool,
    /// Sustained effective FP16 TFLOPS for ANE island compute-time estimation.
    pub effective_tflops: f64,
    /// Per-MiB DMA/DART flush cost in microseconds on non-coherent `apple,t8112-ane`.
    pub dart_flush_us_per_mb: f64,
    /// Fixed 3x DART TLB invalidation overhead per ANE island in microseconds.
    pub dart_fixed_overhead_us: f64,
}

impl SchedulerConfig {
    /// Default conservative Apple M2 H14G config (`30 MiB` SRAM cap, `0 B` AGX VRAM).
    #[must_use]
    pub const fn m2_h14_safe() -> Self {
        Self {
            sram_budget_bytes: H14_DEFAULT_SRAM_BUDGET_BYTES,
            sram_align_bytes: H14_SRAM_ALIGN_BYTES,
            host_bo_align_bytes: M2_PAGE_SIZE,
            host_bo_cap_bytes: H14_HOST_BO_CAP_BYTES,
            allow_tiling: true,
            enable_inplace_reuse: true,
            double_buffer_pingpong: false,
            effective_tflops: H14_PEAK_FP16_TFLOPS * 0.5,
            dart_flush_us_per_mb: 12.0,
            dart_fixed_overhead_us: 45.0,
        }
    }

    /// Full `32 MiB` H14G hardware SRAM ceiling configuration (`0 B` AGX VRAM).
    #[must_use]
    pub const fn m2_h14_full_32mib() -> Self {
        let mut cfg = Self::m2_h14_safe();
        cfg.sram_budget_bytes = H14_HARD_SRAM_LIMIT_BYTES;
        cfg
    }

    /// Custom SRAM budget configuration (must remain `<= 32 MiB`).
    #[must_use]
    pub const fn with_sram_budget(sram_budget_bytes: usize) -> Self {
        let mut cfg = Self::m2_h14_safe();
        cfg.sram_budget_bytes = sram_budget_bytes;
        cfg
    }

    /// Effective per-tile SRAM ceiling (halved and aligned down to `sram_align_bytes`
    /// when `double_buffer_pingpong` is enabled).
    #[must_use]
    pub const fn per_tile_sram_budget(&self) -> usize {
        if self.double_buffer_pingpong {
            let half = self.sram_budget_bytes / 2;
            if self.sram_align_bytes > 0 && self.sram_align_bytes.is_power_of_two() {
                half & !(self.sram_align_bytes - 1)
            } else {
                half
            }
        } else {
            self.sram_budget_bytes
        }
    }

    /// Validate configuration invariants.
    pub fn validate(&self) -> Result<(), ScheduleError> {
        if self.sram_budget_bytes == 0 || self.sram_budget_bytes > H14_HARD_SRAM_LIMIT_BYTES {
            return Err(ScheduleError::InvalidConfig(format!(
                "sram_budget_bytes={} outside valid 1..={}",
                self.sram_budget_bytes, H14_HARD_SRAM_LIMIT_BYTES
            )));
        }
        if !self.sram_align_bytes.is_power_of_two() || self.sram_align_bytes < H14_SRAM_ALIGN_BYTES
        {
            return Err(ScheduleError::InvalidConfig(format!(
                "sram_align_bytes={} must be power-of-two >= {}",
                self.sram_align_bytes, H14_SRAM_ALIGN_BYTES
            )));
        }
        if !self.host_bo_align_bytes.is_power_of_two() || self.host_bo_align_bytes < M2_PAGE_SIZE {
            return Err(ScheduleError::InvalidConfig(format!(
                "host_bo_align_bytes={} must be power-of-two >= {}",
                self.host_bo_align_bytes, M2_PAGE_SIZE
            )));
        }
        if self.host_bo_cap_bytes == 0 {
            return Err(ScheduleError::InvalidConfig(
                "host_bo_cap_bytes must be > 0".to_string(),
            ));
        }
        if self.per_tile_sram_budget() < self.sram_align_bytes {
            return Err(ScheduleError::InvalidConfig(format!(
                "per-tile SRAM budget {} is smaller than alignment {}",
                self.per_tile_sram_budget(),
                self.sram_align_bytes
            )));
        }
        if !self.effective_tflops.is_finite() || self.effective_tflops <= 0.0 {
            return Err(ScheduleError::InvalidConfig(
                "effective_tflops must be finite > 0".to_string(),
            ));
        }
        Ok(())
    }
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self::m2_h14_safe()
    }
}

/// Errors returned by H14G SRAM static scheduling and invariant verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScheduleError {
    InvalidIr(IrError),
    InvalidConfig(String),
    SramBudgetExceeded {
        required_bytes: usize,
        budget_bytes: usize,
        hard_limit_bytes: usize,
    },
    HostBoCapExceeded {
        required_bytes: usize,
        cap_bytes: usize,
    },
    NonZeroAgxVram {
        requested_bytes: usize,
    },
    OverlapDetected {
        buf_a: u32,
        buf_b: u32,
        detail: String,
    },
    AlignmentViolation {
        buffer_id: u32,
        value: usize,
        align: usize,
    },
    TooManyExecIoBindings {
        count: usize,
        max: usize,
    },
    InvalidAbi(AbiValidationError),
    SizeOverflow(&'static str),
}

impl fmt::Display for ScheduleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidIr(err) => write!(f, "invalid H14Graph: {err}"),
            Self::InvalidConfig(msg) => write!(f, "invalid SchedulerConfig: {msg}"),
            Self::SramBudgetExceeded {
                required_bytes,
                budget_bytes,
                hard_limit_bytes,
            } => write!(
                f,
                "H14G SRAM budget exceeded: required={required_bytes} B > budget={budget_bytes} B (hard limit={hard_limit_bytes} B)"
            ),
            Self::HostBoCapExceeded {
                required_bytes,
                cap_bytes,
            } => write!(
                f,
                "ANE host BO cap exceeded: required={required_bytes} B > cap={cap_bytes} B"
            ),
            Self::NonZeroAgxVram { requested_bytes } => write!(
                f,
                "AGX GPU VRAM allocation forbidden: requested {requested_bytes} B (must be 0 B)"
            ),
            Self::OverlapDetected {
                buf_a,
                buf_b,
                detail,
            } => write!(
                f,
                "SRAM lifetime overlap detected between buffer {buf_a} and {buf_b}: {detail}"
            ),
            Self::AlignmentViolation {
                buffer_id,
                value,
                align,
            } => write!(
                f,
                "buffer {buffer_id} value {value} is not aligned to {align} B"
            ),
            Self::TooManyExecIoBindings { count, max } => write!(
                f,
                "DRM_IOCTL_ANE_EXEC IO count {count} exceeds DRM_ANE_MAX_BINDS ({max})"
            ),
            Self::InvalidAbi(err) => write!(f, "ABI validation error: {err}"),
            Self::SizeOverflow(ctx) => write!(f, "size overflow in {ctx}"),
        }
    }
}

impl std::error::Error for ScheduleError {}

impl From<IrError> for ScheduleError {
    fn from(err: IrError) -> Self {
        Self::InvalidIr(err)
    }
}

impl From<AbiValidationError> for ScheduleError {
    fn from(err: AbiValidationError) -> Self {
        Self::InvalidAbi(err)
    }
}

// ============================================================================
// Lifetime Analysis & Static SRAM Allocation Records
// ============================================================================

/// Category of an on-chip H14G SRAM buffer lifetime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BufferKind {
    GraphInput,
    GraphOutput,
    Activation,
    Weight,
    OpScratch,
}

/// Static liveness interval `[start_step, end_step]` (inclusive) for one SRAM buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BufferLifetime {
    pub buffer_id: u32,
    pub tensor_id: Option<TensorId>,
    pub owner_node: Option<NodeId>,
    pub name: String,
    pub kind: BufferKind,
    pub raw_bytes: usize,
    pub aligned_bytes: usize,
    pub start_step: usize,
    pub end_step: usize,
    /// Optional predecessor `buffer_id` whose SRAM span may be safely reused in-place.
    pub inplace_alias_of: Option<u32>,
}

/// Finalized static H14G SRAM byte allocation produced by the lifetime packer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SramAllocation {
    pub buffer_id: u32,
    pub tensor_id: Option<TensorId>,
    pub owner_node: Option<NodeId>,
    pub name: String,
    pub kind: BufferKind,
    /// Deterministic static byte offset inside H14G `32 MiB` on-chip SRAM.
    pub sram_offset: usize,
    pub raw_bytes: usize,
    pub aligned_bytes: usize,
    pub start_step: usize,
    pub end_step: usize,
    /// Shared physical SRAM slot identifier (identical across an in-place alias chain).
    pub physical_slot_id: u32,
    /// Immediate predecessor `buffer_id` if this allocation reused its span in-place.
    pub aliased_from: Option<u32>,
}

impl SramAllocation {
    /// Exclusive end byte offset inside SRAM (`sram_offset + aligned_bytes`).
    #[must_use]
    pub const fn sram_end(&self) -> usize {
        self.sram_offset.saturating_add(self.aligned_bytes)
    }
}

/// Half-open coordinate interval `[start, start + len)` along one tiled dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TileRange {
    pub start: usize,
    pub len: usize,
}

impl TileRange {
    #[must_use]
    pub const fn new(start: usize, len: usize) -> Self {
        Self { start, len }
    }

    #[must_use]
    pub const fn end(self) -> usize {
        self.start + self.len
    }
}

/// One SRAM-resident execution tile emitted by the tile scheduler.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScheduledTile {
    pub tile_index: usize,
    /// Inclusive first graph node index executed by this tile.
    pub op_start: usize,
    /// Exclusive last graph node index executed by this tile.
    pub op_end: usize,
    /// Spatial / sequence / row tile range `M`.
    pub m_range: TileRange,
    /// Output-channel / column tile range `N`.
    pub n_range: TileRange,
    /// Reduction-channel tile range `K`.
    pub k_range: TileRange,
    /// `true` iff this tile accumulates into a partial FP32 output from an earlier `K` tile.
    pub accumulate_partial: bool,
    /// Physical SRAM bank base offset in bytes (`0` for single-bank or bank-0 tiles;
    /// `per_tile_sram_budget()` for bank-1 tiles when `double_buffer_pingpong && tiles.len() >= 2`).
    pub sram_bank_base_offset: usize,
    /// Peak concurrent H14G SRAM usage during this tile (`<= per_tile_sram_budget`).
    pub peak_sram_bytes: usize,
    /// Host BO -> SRAM DMA input bytes for this tile.
    pub dma_in_bytes: usize,
    /// SRAM -> Host BO DMA output bytes for this tile.
    pub dma_out_bytes: usize,
    /// Complete non-overlapping static SRAM map for this tile (bank-relative offsets).
    pub sram_allocations: Vec<SramAllocation>,
}

/// Logical operand slot of an H14 operator / Task Descriptor.
///
/// Disambiguates `PerOp3d` self-operand tiles (e.g., `X @ X^T`, `bias == weight`,
/// `gamma == input`) where distinct static SRAM tile buffers share the same [`TensorId`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OperandSlot {
    /// Primary input (`input` / `lhs`).
    Src0,
    /// Secondary input (`weight` / `gamma` / `rhs`).
    Src1,
    /// Tertiary input (`bias` / `beta`).
    Src2,
    /// Output tensor (`output`).
    Dst,
}

/// Lightweight `Copy` view of a static SRAM allocation for zero-allocation `O(N log N)` verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SramSpanRecord {
    pub buffer_id: u32,
    pub sram_offset: usize,
    pub raw_bytes: usize,
    pub aligned_bytes: usize,
    pub start_step: usize,
    pub end_step: usize,
    pub physical_slot_id: u32,
    pub aliased_from: Option<u32>,
}

impl ScheduledTile {
    /// Translate a tile-local SRAM offset into its physical H14G SRAM byte address.
    #[must_use]
    pub const fn physical_sram_offset(&self, local_offset: usize) -> Option<usize> {
        self.sram_bank_base_offset.checked_add(local_offset)
    }

    /// Resolve the exact static SRAM allocation for `(opcode, slot, tensor_id)` inside this tile.
    ///
    /// Under [`TileStrategy::PerOp3d`], operands are disambiguated by their deterministic per-op
    /// buffer slot and [`BufferKind`] rather than `tensor_id` alone, preventing self-operand ops
    /// such as `X @ X^T` or `bias == input/weight` from aliasing distinct tile buffers.
    #[must_use]
    pub fn allocation_for_operand(
        &self,
        strategy: TileStrategy,
        opcode: OpOpcode,
        slot: OperandSlot,
        tensor_id: TensorId,
    ) -> Option<&SramAllocation> {
        if strategy != TileStrategy::PerOp3d {
            return self
                .sram_allocations
                .iter()
                .find(|a| a.tensor_id == Some(tensor_id));
        }

        match opcode {
            OpOpcode::MatMulConv1x1 | OpOpcode::DepthwiseConv1d => {
                let (expected_id, expected_kind) = match slot {
                    OperandSlot::Src0 => (0u32, BufferKind::GraphInput),
                    OperandSlot::Src1 => (1u32, BufferKind::Weight),
                    OperandSlot::Dst => (2u32, BufferKind::GraphOutput),
                    OperandSlot::Src2 => (3u32, BufferKind::Weight),
                };
                self.sram_allocations.iter().find(|a| {
                    a.buffer_id == expected_id
                        && a.kind == expected_kind
                        && a.tensor_id == Some(tensor_id)
                })
            }
            OpOpcode::FlashAttention | OpOpcode::QuantizedMatMul => {
                let expected_id = match slot {
                    OperandSlot::Src0 => 0u32,
                    OperandSlot::Src1 => 1u32,
                    OperandSlot::Dst => 2u32,
                    OperandSlot::Src2 => 3u32,
                };
                self.sram_allocations.iter().find(|a| {
                    a.buffer_id == expected_id
                        && a.tensor_id == Some(tensor_id)
                        && match slot {
                            OperandSlot::Dst => a.kind == BufferKind::GraphOutput,
                            OperandSlot::Src0 | OperandSlot::Src1 | OperandSlot::Src2 => {
                                matches!(a.kind, BufferKind::GraphInput | BufferKind::Weight)
                            }
                        }
                })
            }
            OpOpcode::LayerNorm => match slot {
                OperandSlot::Src0 => self.sram_allocations.iter().find(|a| {
                    a.buffer_id == 0
                        && a.kind == BufferKind::GraphInput
                        && a.tensor_id == Some(tensor_id)
                }),
                OperandSlot::Dst => self.sram_allocations.iter().find(|a| {
                    a.buffer_id == 1
                        && a.kind == BufferKind::GraphOutput
                        && a.tensor_id == Some(tensor_id)
                }),
                OperandSlot::Src1 => self.sram_allocations.iter().find(|a| {
                    a.buffer_id == 2
                        && a.kind == BufferKind::Weight
                        && a.tensor_id == Some(tensor_id)
                }),
                OperandSlot::Src2 => self
                    .sram_allocations
                    .iter()
                    .find(|a| {
                        a.buffer_id == 3
                            && a.kind == BufferKind::Weight
                            && a.tensor_id == Some(tensor_id)
                    })
                    .or_else(|| {
                        self.sram_allocations.iter().find(|a| {
                            a.buffer_id == 2
                                && a.kind == BufferKind::Weight
                                && a.tensor_id == Some(tensor_id)
                        })
                    }),
            },
            OpOpcode::Softmax | OpOpcode::Activation => match slot {
                OperandSlot::Src0 => self.sram_allocations.iter().find(|a| {
                    a.buffer_id == 0
                        && a.kind == BufferKind::GraphInput
                        && a.tensor_id == Some(tensor_id)
                }),
                OperandSlot::Dst => self.sram_allocations.iter().find(|a| {
                    a.buffer_id == 1
                        && a.kind == BufferKind::GraphOutput
                        && a.tensor_id == Some(tensor_id)
                }),
                OperandSlot::Src1 | OperandSlot::Src2 => None,
            },
            OpOpcode::ResidualAdd => match slot {
                OperandSlot::Src0 => self.sram_allocations.iter().find(|a| {
                    a.buffer_id == 0
                        && a.kind == BufferKind::GraphInput
                        && a.tensor_id == Some(tensor_id)
                }),
                OperandSlot::Dst => self.sram_allocations.iter().find(|a| {
                    a.buffer_id == 1
                        && a.kind == BufferKind::GraphOutput
                        && a.tensor_id == Some(tensor_id)
                }),
                OperandSlot::Src1 => self
                    .sram_allocations
                    .iter()
                    .find(|a| a.buffer_id == 2 && a.tensor_id == Some(tensor_id))
                    .or_else(|| {
                        self.sram_allocations.iter().find(|a| {
                            a.buffer_id == 0
                                && a.kind == BufferKind::GraphInput
                                && a.tensor_id == Some(tensor_id)
                        })
                    }),
                OperandSlot::Src2 => None,
            },
        }
    }
}

/// Zero-copy `16 KiB`-aligned host DMA buffer binding (`DRM_IOCTL_ANE_BO_INIT`, `0%` GPU GEM).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostBoBinding {
    pub buffer_id: u32,
    pub tensor_id: TensorId,
    pub name: String,
    pub role: MemoryRole,
    pub buf_type: u32,
    pub raw_bytes: usize,
    pub aligned_bytes: usize,
    pub memory_space: MemorySpace,
}

/// Complete SRAM, Host BO, AGX VRAM (`0 B`), and DART cost-model summary.
#[derive(Debug, Clone, PartialEq)]
pub struct SramMemoryReport {
    pub peak_sram_bytes: usize,
    pub sram_budget_bytes: usize,
    pub hard_sram_limit_bytes: usize,
    pub sram_utilization_pct: f32,
    /// Naive sum of all SRAM allocations without lifetime reuse (for reuse-ratio telemetry).
    pub naive_sum_bytes: usize,
    /// Ratio `naive_sum_bytes / peak_sram_bytes` (`>= 1.0` for single-tile reuse).
    pub sram_reuse_ratio: f32,
    /// Total `16 KiB`-aligned `DRM_IOCTL_ANE_BO_INIT` host RAM (`0%` Honeykrisp GPU GEM).
    pub host_bo_total_bytes: usize,
    /// Guaranteed `0 B` Apple AGX / Honeykrisp GPU VRAM allocation.
    pub agx_gpu_vram_bytes: usize,
    /// Guaranteed `0%` of Honeykrisp `gpu_mem_limit_pct`.
    pub gpu_mem_limit_pct: u8,
    pub tile_count: usize,
    pub is_tiled: bool,
    pub dma_in_total_bytes: usize,
    pub dma_out_total_bytes: usize,
    pub estimated_flops: u64,
    pub estimated_compute_us: u64,
    pub estimated_dart_flush_us: u64,
    pub meets_island_floor: bool,
}

/// Tiling strategy selected by [`schedule_graph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TileStrategy {
    /// Entire graph fits in a single SRAM-resident island (`tile_count == 1`).
    Untiled,
    /// Strategy 1: all graph ops remain fused inside SRAM across slices of `TensorAxis`.
    FusedSpatial(TensorAxis),
    /// Strategy 2: per-op 3D `(M, N, K)` / channel / slice tiling.
    PerOp3d,
}

/// Finalized, verified static H14G SRAM schedule for an [`H14Graph`].
#[derive(Debug, Clone, PartialEq)]
pub struct TileSchedule {
    pub graph_name: String,
    pub config: SchedulerConfig,
    pub strategy: TileStrategy,
    /// Primary static SRAM allocations (full graph for untiled; tile-0 template for tiled).
    pub allocations: Vec<SramAllocation>,
    pub tiles: Vec<ScheduledTile>,
    pub host_bindings: Vec<HostBoBinding>,
    pub report: SramMemoryReport,
}

impl TileSchedule {
    /// Returns `true` iff peak SRAM `<= 32 MiB`, `<= budget`, and AGX GPU VRAM is `0 B`.
    #[must_use]
    pub const fn fits_within_32mib_zero_vram(&self) -> bool {
        self.report.peak_sram_bytes <= H14_HARD_SRAM_LIMIT_BYTES
            && self.report.peak_sram_bytes <= self.config.sram_budget_bytes
            && self.report.agx_gpu_vram_bytes == 0
            && self.report.gpu_mem_limit_pct == 0
    }

    /// Look up the static SRAM allocation for a [`TensorId`] in the primary allocation table.
    #[must_use]
    pub fn allocation_for_tensor(&self, id: TensorId) -> Option<&SramAllocation> {
        self.allocations.iter().find(|a| a.tensor_id == Some(id))
    }

    /// Look up the op-local SRAM scratchpad allocation for `node_id` (if the op needs scratch).
    #[must_use]
    pub fn scratch_for_node(&self, node_id: NodeId) -> Option<&SramAllocation> {
        self.allocations
            .iter()
            .find(|a| a.kind == BufferKind::OpScratch && a.owner_node == Some(node_id))
    }

    /// Return every static SRAM allocation simultaneously live during topological `step`.
    #[must_use]
    pub fn sram_allocations_live_at_step(&self, step: usize) -> Vec<&SramAllocation> {
        self.allocations
            .iter()
            .filter(|a| a.start_step <= step && step <= a.end_step)
            .collect()
    }

    /// Re-verify every memory, alignment, non-overlap, `<= 32 MiB` SRAM, and `0 B` VRAM invariant.
    pub fn verify_invariants(&self) -> Result<(), ScheduleError> {
        self.config.validate()?;

        if self.report.agx_gpu_vram_bytes != 0 || self.report.gpu_mem_limit_pct != 0 {
            return Err(ScheduleError::NonZeroAgxVram {
                requested_bytes: self.report.agx_gpu_vram_bytes.max(1),
            });
        }
        if self.report.peak_sram_bytes > self.config.sram_budget_bytes
            || self.report.peak_sram_bytes > H14_HARD_SRAM_LIMIT_BYTES
        {
            return Err(ScheduleError::SramBudgetExceeded {
                required_bytes: self.report.peak_sram_bytes,
                budget_bytes: self.config.sram_budget_bytes,
                hard_limit_bytes: H14_HARD_SRAM_LIMIT_BYTES,
            });
        }

        // Verify host BO bindings: 0 B AGX VRAM, 16 KiB alignment, cap & bind limit.
        let mut host_total = 0usize;
        for b in &self.host_bindings {
            if b.memory_space == MemorySpace::AgxGpuVram {
                return Err(ScheduleError::NonZeroAgxVram {
                    requested_bytes: b.aligned_bytes,
                });
            }
            if !b.aligned_bytes.is_multiple_of(self.config.host_bo_align_bytes) {
                return Err(ScheduleError::AlignmentViolation {
                    buffer_id: b.buffer_id,
                    value: b.aligned_bytes,
                    align: self.config.host_bo_align_bytes,
                });
            }
            host_total = host_total
                .checked_add(b.aligned_bytes)
                .ok_or(ScheduleError::SizeOverflow("host_bo_total_bytes"))?;
        }
        if host_total > self.config.host_bo_cap_bytes {
            return Err(ScheduleError::HostBoCapExceeded {
                required_bytes: host_total,
                cap_bytes: self.config.host_bo_cap_bytes,
            });
        }

        if self.tiles.is_empty() {
            return Err(ScheduleError::InvalidConfig(
                "TileSchedule must contain at least one tile".to_string(),
            ));
        }

        // Verify top-level static SRAM plan (`self.allocations`, serialized to HWX Section 7).
        let per_tile_cap = self.config.per_tile_sram_budget();
        verify_sram_allocations(
            &self.allocations,
            self.report.peak_sram_bytes.min(per_tile_cap),
            self.config.sram_align_bytes,
        )?;

        // Verify every tile's static SRAM layout for alignment, bank bounds, cap, and pairwise non-overlap.
        let mut max_tile_peak = 0usize;
        let mut max_phys_end = 0usize;
        for tile in &self.tiles {
            if !tile
                .sram_bank_base_offset
                .is_multiple_of(self.config.sram_align_bytes)
            {
                return Err(ScheduleError::AlignmentViolation {
                    buffer_id: tile.tile_index as u32,
                    value: tile.sram_bank_base_offset,
                    align: self.config.sram_align_bytes,
                });
            }
            if tile.peak_sram_bytes > per_tile_cap
                || tile.peak_sram_bytes > H14_HARD_SRAM_LIMIT_BYTES
            {
                return Err(ScheduleError::SramBudgetExceeded {
                    required_bytes: tile.peak_sram_bytes,
                    budget_bytes: per_tile_cap,
                    hard_limit_bytes: H14_HARD_SRAM_LIMIT_BYTES,
                });
            }
            let phys_end = tile
                .sram_bank_base_offset
                .checked_add(tile.peak_sram_bytes)
                .ok_or(ScheduleError::SizeOverflow("tile physical SRAM end"))?;
            if phys_end > self.config.sram_budget_bytes || phys_end > H14_HARD_SRAM_LIMIT_BYTES {
                return Err(ScheduleError::SramBudgetExceeded {
                    required_bytes: phys_end,
                    budget_bytes: self.config.sram_budget_bytes,
                    hard_limit_bytes: H14_HARD_SRAM_LIMIT_BYTES,
                });
            }
            if self.config.double_buffer_pingpong && self.tiles.len() >= 2 {
                if tile.sram_bank_base_offset != 0 && tile.sram_bank_base_offset != per_tile_cap {
                    return Err(ScheduleError::InvalidConfig(format!(
                        "tile {} has invalid PingPong bank base {:#x} (expected 0 or {:#x})",
                        tile.tile_index, tile.sram_bank_base_offset, per_tile_cap
                    )));
                }
            } else if tile.sram_bank_base_offset != 0 {
                return Err(ScheduleError::InvalidConfig(format!(
                    "tile {} has non-zero bank base {:#x} without dual-bank PingPong",
                    tile.tile_index, tile.sram_bank_base_offset
                )));
            }
            verify_sram_allocations(
                &tile.sram_allocations,
                tile.peak_sram_bytes,
                self.config.sram_align_bytes,
            )?;
            if tile.peak_sram_bytes > max_tile_peak {
                max_tile_peak = tile.peak_sram_bytes;
            }
            if phys_end > max_phys_end {
                max_phys_end = phys_end;
            }
        }

        let min_concurrent_peak = if self.config.double_buffer_pingpong && self.tiles.len() >= 2 {
            max_tile_peak
                .checked_mul(2)
                .ok_or(ScheduleError::SizeOverflow("dual-bank peak_sram_bytes"))?
        } else {
            max_tile_peak
        };
        let expected_peak = min_concurrent_peak.max(max_phys_end);
        if self.report.peak_sram_bytes < expected_peak {
            return Err(ScheduleError::SramBudgetExceeded {
                required_bytes: expected_peak,
                budget_bytes: self.report.peak_sram_bytes,
                hard_limit_bytes: H14_HARD_SRAM_LIMIT_BYTES,
            });
        }

        // Verify K-split persistent accumulator offset/size/bank invariance across consecutive K-tiles.
        if self.strategy == TileStrategy::PerOp3d {
            for (idx, cur) in self.tiles.iter().enumerate() {
                if !cur.accumulate_partial {
                    continue;
                }
                if idx == 0 {
                    return Err(ScheduleError::InvalidConfig(format!(
                        "tile {} sets accumulate_partial=true without a preceding K-tile",
                        cur.tile_index
                    )));
                }
                let prev = &self.tiles[idx - 1];
                if prev.op_start != cur.op_start
                    || prev.op_end != cur.op_end
                    || prev.m_range != cur.m_range
                    || prev.n_range != cur.n_range
                    || prev.k_range.end() != cur.k_range.start
                    || prev.sram_bank_base_offset != cur.sram_bank_base_offset
                {
                    return Err(ScheduleError::InvalidConfig(format!(
                        "K-split tile {} does not continue tile {} on the same (M,N) block and bank",
                        cur.tile_index, prev.tile_index
                    )));
                }
                let prev_acc = prev
                    .sram_allocations
                    .iter()
                    .find(|a| a.kind == BufferKind::OpScratch)
                    .ok_or_else(|| {
                        ScheduleError::InvalidConfig(format!(
                            "K-split tile {} missing persistent OpScratch accumulator",
                            prev.tile_index
                        ))
                    })?;
                let cur_acc = cur
                    .sram_allocations
                    .iter()
                    .find(|a| a.kind == BufferKind::OpScratch)
                    .ok_or_else(|| {
                        ScheduleError::InvalidConfig(format!(
                            "K-split tile {} missing persistent OpScratch accumulator",
                            cur.tile_index
                        ))
                    })?;
                if prev_acc.sram_offset != cur_acc.sram_offset
                    || prev_acc.aligned_bytes != cur_acc.aligned_bytes
                    || prev_acc.raw_bytes != cur_acc.raw_bytes
                {
                    return Err(ScheduleError::OverlapDetected {
                        buf_a: prev_acc.buffer_id,
                        buf_b: cur_acc.buffer_id,
                        detail: format!(
                            "K-split accumulator drifted between tile {} ([{:#x}..{:#x}]) and tile {} ([{:#x}..{:#x}])",
                            prev.tile_index,
                            prev_acc.sram_offset,
                            prev_acc.sram_end(),
                            cur.tile_index,
                            cur_acc.sram_offset,
                            cur_acc.sram_end()
                        ),
                    });
                }
                if prev_acc.name.ends_with("_flash_scratch") {
                    let prev_q = prev.sram_allocations.iter().find(|a| a.buffer_id == 0);
                    let cur_q = cur.sram_allocations.iter().find(|a| a.buffer_id == 0);
                    match (prev_q, cur_q) {
                        (Some(pq), Some(cq))
                            if pq.sram_offset == cq.sram_offset
                                && pq.aligned_bytes == cq.aligned_bytes
                                && pq.raw_bytes == cq.raw_bytes => {}
                        (Some(pq), Some(cq)) => {
                            return Err(ScheduleError::OverlapDetected {
                                buf_a: pq.buffer_id,
                                buf_b: cq.buffer_id,
                                detail: format!(
                                    "FlashAttention Q_tile drifted between tile {} ([{:#x}..{:#x}]) and tile {} ([{:#x}..{:#x}])",
                                    prev.tile_index,
                                    pq.sram_offset,
                                    pq.sram_end(),
                                    cur.tile_index,
                                    cq.sram_offset,
                                    cq.sram_end()
                                ),
                            });
                        }
                        _ => {
                            return Err(ScheduleError::InvalidConfig(format!(
                                "FlashAttention KV-split tile {} missing pinned Q_tile",
                                cur.tile_index
                            )));
                        }
                    }
                }
            }
        }

        Ok(())
    }

    /// Build validated `ane_abi::DrmAneExecIo` descriptors for the graph's external
    /// inputs & outputs (`base_bo_handle >= 1`, `16 KiB`-aligned, zero flags/reserved).
    pub fn to_exec_io_descriptors(
        &self,
        base_bo_handle: u32,
    ) -> Result<Vec<DrmAneExecIo>, ScheduleError> {
        if base_bo_handle == 0 {
            return Err(ScheduleError::InvalidConfig(
                "base_bo_handle must be >= 1".to_string(),
            ));
        }
        let io_bindings: Vec<&HostBoBinding> = self
            .host_bindings
            .iter()
            .filter(|b| matches!(b.role, MemoryRole::GraphInput | MemoryRole::GraphOutput))
            .collect();

        if io_bindings.is_empty() || io_bindings.len() > DRM_ANE_MAX_BINDS as usize {
            return Err(ScheduleError::TooManyExecIoBindings {
                count: io_bindings.len(),
                max: DRM_ANE_MAX_BINDS as usize,
            });
        }

        let mut out = Vec::with_capacity(io_bindings.len());
        for (idx, binding) in io_bindings.iter().enumerate() {
            let handle = base_bo_handle
                .checked_add(idx as u32)
                .ok_or(ScheduleError::SizeOverflow("bo_handle"))?;
            let entry = DrmAneExecIo::new(
                binding.buffer_id,
                handle,
                binding.buf_type,
                binding.aligned_bytes as u64,
            );
            entry.validate()?;
            out.push(entry);
        }
        Ok(out)
    }

    /// Build validated `ane_abi::DrmAneGenericBind` descriptors for static weight BOs
    /// (`DRM_IOCTL_ANE_PROG_LOAD`, `16 KiB`-aligned, zero pad).
    pub fn to_generic_weight_binds(
        &self,
        base_bo_handle: u32,
    ) -> Result<Vec<DrmAneGenericBind>, ScheduleError> {
        if base_bo_handle == 0 {
            return Err(ScheduleError::InvalidConfig(
                "base_bo_handle must be >= 1".to_string(),
            ));
        }
        let weight_bindings: Vec<&HostBoBinding> = self
            .host_bindings
            .iter()
            .filter(|b| b.role == MemoryRole::Weight)
            .collect();

        if weight_bindings.len() > DRM_ANE_MAX_BINDS as usize {
            return Err(ScheduleError::TooManyExecIoBindings {
                count: weight_bindings.len(),
                max: DRM_ANE_MAX_BINDS as usize,
            });
        }

        let mut out = Vec::with_capacity(weight_bindings.len());
        for (idx, binding) in weight_bindings.iter().enumerate() {
            let handle = base_bo_handle
                .checked_add(idx as u32)
                .ok_or(ScheduleError::SizeOverflow("weight bo_handle"))?;
            let bind = DrmAneGenericBind::new(
                binding.buffer_id,
                handle,
                binding.buf_type,
                binding.aligned_bytes as u64,
            );
            bind.validate()?;
            out.push(bind);
        }
        Ok(out)
    }
}

// ============================================================================
// Core Static Liveness Analysis & Best-Fit Coalescing SRAM Allocator
// ============================================================================

/// Compute exact `[start_step, end_step]` SRAM lifetimes for every tensor and op scratchpad.
pub fn analyze_lifetimes(
    graph: &H14Graph,
    config: &SchedulerConfig,
) -> Result<Vec<BufferLifetime>, ScheduleError> {
    graph.validate()?;
    config.validate()?;

    let num_ops = graph.nodes.len();
    let last_op_step = num_ops.saturating_sub(1);

    let mut def_step: BTreeMap<TensorId, usize> = BTreeMap::new();
    let mut first_use: BTreeMap<TensorId, usize> = BTreeMap::new();
    let mut last_use: BTreeMap<TensorId, usize> = BTreeMap::new();

    for &inp in &graph.inputs {
        def_step.insert(inp, 0);
    }
    for (step, node) in graph.nodes.iter().enumerate() {
        for inp_id in node.op.inputs() {
            first_use.entry(inp_id).or_insert(step);
            last_use.insert(inp_id, step);
        }
        def_step.insert(node.op.output(), step);
    }

    let mut lifetimes: Vec<BufferLifetime> = Vec::new();
    let mut tensor_to_buf_id: BTreeMap<TensorId, u32> = BTreeMap::new();
    let mut next_buf_id = 0u32;

    // 1. Tensor buffer lifetimes.
    for t in &graph.tensors {
        let is_input = graph.inputs.contains(&t.id);
        let is_output = graph.outputs.contains(&t.id);

        let (start_step, end_step, kind) = if is_input {
            let end = if is_output {
                last_op_step
            } else {
                *last_use.get(&t.id).unwrap_or(&0)
            };
            (0, end, BufferKind::GraphInput)
        } else if t.role == MemoryRole::Weight {
            let Some(&first) = first_use.get(&t.id) else {
                // Unused weight occupies no SRAM.
                continue;
            };
            let end = *last_use.get(&t.id).unwrap_or(&first);
            (first, end, BufferKind::Weight)
        } else {
            let Some(&start) = def_step.get(&t.id) else {
                continue;
            };
            let end = if is_output {
                last_op_step
            } else {
                *last_use.get(&t.id).unwrap_or(&start)
            };
            let kind = if is_output {
                BufferKind::GraphOutput
            } else {
                BufferKind::Activation
            };
            (start, end, kind)
        };

        let raw_bytes = t
            .sram_bytes()
            .ok_or(ScheduleError::SizeOverflow("tensor sram_bytes"))?;
        let aligned_bytes = checked_align_up(raw_bytes, config.sram_align_bytes)
            .ok_or(ScheduleError::SizeOverflow("tensor aligned_bytes"))?;

        let buf_id = next_buf_id;
        next_buf_id += 1;
        tensor_to_buf_id.insert(t.id, buf_id);

        lifetimes.push(BufferLifetime {
            buffer_id: buf_id,
            tensor_id: Some(t.id),
            owner_node: None,
            name: t.name.clone(),
            kind,
            raw_bytes,
            aligned_bytes,
            start_step,
            end_step,
            inplace_alias_of: None,
        });
    }

    // 2. Annotate safe in-place SRAM reuse hints for elementwise ops.
    if config.enable_inplace_reuse {
        let mut claimed_sources: BTreeMap<u32, bool> = BTreeMap::new();
        for (step, node) in graph.nodes.iter().enumerate() {
            let Some(cand_in) = node.op.inplace_candidate_input() else {
                continue;
            };
            let out_id = node.op.output();
            let (Some(&in_buf_id), Some(&out_buf_id)) =
                (tensor_to_buf_id.get(&cand_in), tensor_to_buf_id.get(&out_id))
            else {
                continue;
            };
            if claimed_sources.contains_key(&in_buf_id) {
                continue;
            }
            let in_idx = lifetimes
                .iter()
                .position(|l| l.buffer_id == in_buf_id)
                .unwrap();
            let out_idx = lifetimes
                .iter()
                .position(|l| l.buffer_id == out_buf_id)
                .unwrap();

            // Only alias dying intermediate activations (never GraphInput/Weight/GraphOutput)
            // with matching aligned byte size and identical element dtype so mixed-dtype widening
            // elementwise writes (e.g., Int8 -> Fp32 inside 64 B alignment) never clobber unread lanes.
            let in_dtype = graph.require_tensor(cand_in)?.dtype;
            let out_dtype = graph.require_tensor(out_id)?.dtype;
            let can_alias = lifetimes[in_idx].kind == BufferKind::Activation
                && lifetimes[in_idx].end_step == step
                && lifetimes[out_idx].start_step == step
                && lifetimes[in_idx].aligned_bytes == lifetimes[out_idx].aligned_bytes
                && in_dtype == out_dtype;

            if can_alias {
                lifetimes[out_idx].inplace_alias_of = Some(in_buf_id);
                claimed_sources.insert(in_buf_id, true);
            }
        }
    }

    // 3. Op-local temporary SRAM scratchpads (live only during [step, step]).
    for (step, node) in graph.nodes.iter().enumerate() {
        let scratch = node.op.scratch_sram_bytes(graph)?;
        if scratch == 0 {
            continue;
        }
        let aligned = checked_align_up(scratch, config.sram_align_bytes)
            .ok_or(ScheduleError::SizeOverflow("scratch aligned_bytes"))?;
        let buf_id = next_buf_id;
        next_buf_id += 1;
        lifetimes.push(BufferLifetime {
            buffer_id: buf_id,
            tensor_id: None,
            owner_node: Some(node.id),
            name: format!("{}_scratch", node.name),
            kind: BufferKind::OpScratch,
            raw_bytes: scratch,
            aligned_bytes: aligned,
            start_step: step,
            end_step: step,
            inplace_alias_of: None,
        });
    }

    Ok(lifetimes)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FreeSpan {
    offset: usize,
    len: usize,
}

#[derive(Debug, Clone)]
struct PackedSram {
    allocations: Vec<SramAllocation>,
    peak_sram_bytes: usize,
    naive_sum_bytes: usize,
}

fn insert_and_coalesce_free_span(free_spans: &mut Vec<FreeSpan>, offset: usize, len: usize) {
    if len == 0 {
        return;
    }
    free_spans.push(FreeSpan { offset, len });
    free_spans.sort_unstable_by_key(|s| s.offset);

    let mut merged: Vec<FreeSpan> = Vec::with_capacity(free_spans.len());
    for span in free_spans.drain(..) {
        if let Some(last) = merged.last_mut()
            && last.offset.saturating_add(last.len) == span.offset
        {
            last.len = last.len.saturating_add(span.len);
            continue;
        }
        merged.push(span);
    }
    *free_spans = merged;
}

/// Deterministic Best-Fit-Decreasing static lifetime packer with free-span coalescing.
///
/// Enforces `peak_sram_bytes <= budget_bytes.min(H14_HARD_SRAM_LIMIT_BYTES)` and runs
/// [`verify_sram_allocations`] on every accepted layout.
fn pack_lifetimes(
    lifetimes: &[BufferLifetime],
    align_bytes: usize,
    budget_bytes: usize,
) -> Result<PackedSram, ScheduleError> {
    pack_lifetimes_pinned(lifetimes, align_bytes, budget_bytes, None)
}

/// Deterministic Best-Fit-Decreasing packer that optionally pins `pinned_buf_id`
/// first at SRAM offset `0` (e.g., persistent K-split accumulators).
fn pack_lifetimes_pinned(
    lifetimes: &[BufferLifetime],
    align_bytes: usize,
    budget_bytes: usize,
    pinned_buf_id: Option<u32>,
) -> Result<PackedSram, ScheduleError> {
    match pinned_buf_id {
        Some(id) => pack_lifetimes_pinned_slice(lifetimes, align_bytes, budget_bytes, &[id]),
        None => pack_lifetimes_pinned_slice(lifetimes, align_bytes, budget_bytes, &[]),
    }
}

/// Deterministic Best-Fit-Decreasing packer that pins buffers in `pinned_order`
/// first in exact canonical order (e.g., `[flash_scratch, q_tile]` across KV-split tiles).
///
/// Enforces `peak_sram_bytes <= budget_bytes.min(H14_HARD_SRAM_LIMIT_BYTES)` and runs
/// [`verify_sram_allocations`] on every accepted layout.
fn pack_lifetimes_pinned_slice(
    lifetimes: &[BufferLifetime],
    align_bytes: usize,
    budget_bytes: usize,
    pinned_order: &[u32],
) -> Result<PackedSram, ScheduleError> {
    if align_bytes == 0 || !align_bytes.is_power_of_two() {
        return Err(ScheduleError::InvalidConfig(format!(
            "align_bytes={align_bytes} must be power-of-two > 0"
        )));
    }
    if lifetimes.is_empty() {
        return Ok(PackedSram {
            allocations: Vec::new(),
            peak_sram_bytes: 0,
            naive_sum_bytes: 0,
        });
    }

    let max_step = lifetimes.iter().map(|l| l.end_step).max().unwrap_or(0);
    let mut naive_sum_bytes = 0usize;

    // Track which predecessor buffers transfer their physical span to an in-place alias.
    let mut transferred_to_alias: BTreeMap<u32, u32> = BTreeMap::new();
    for l in lifetimes {
        if let Some(src) = l.inplace_alias_of {
            transferred_to_alias.insert(src, l.buffer_id);
        }
        naive_sum_bytes = naive_sum_bytes.saturating_add(l.aligned_bytes);
    }

    let mut free_spans: Vec<FreeSpan> = Vec::new();
    let mut high_water_mark = 0usize;
    let mut peak_sram_bytes = 0usize;
    let mut next_physical_slot = 0u32;

    // Active map: buffer_id -> (offset, aligned_bytes, physical_slot_id, end_step)
    let mut active: BTreeMap<u32, (usize, usize, u32, usize)> = BTreeMap::new();
    let mut allocations: Vec<SramAllocation> = Vec::with_capacity(lifetimes.len());

    for step in 0..=max_step {
        // 1. Collect buffers born at `step`, allocating non-aliases first (largest-first)
        //    and in-place aliases immediately after their predecessor is known.
        let mut born_indices: Vec<usize> = lifetimes
            .iter()
            .enumerate()
            .filter(|(_, l)| l.start_step == step)
            .map(|(i, _)| i)
            .collect();

        born_indices.sort_by(|&ia, &ib| {
            let a = &lifetimes[ia];
            let b = &lifetimes[ib];
            let a_pin = pinned_order.iter().position(|&id| id == a.buffer_id);
            let b_pin = pinned_order.iter().position(|&id| id == b.buffer_id);
            // Pinned buffers first in exact `pinned_order` rank (fixed offsets at step 0),
            // then non-aliases before aliases, then largest aligned_bytes first, then buffer_id.
            match (a_pin, b_pin) {
                (Some(pa), Some(pb)) => pa.cmp(&pb),
                (Some(_), None) => core::cmp::Ordering::Less,
                (None, Some(_)) => core::cmp::Ordering::Greater,
                (None, None) => a
                    .inplace_alias_of
                    .is_some()
                    .cmp(&b.inplace_alias_of.is_some())
                    .then_with(|| b.aligned_bytes.cmp(&a.aligned_bytes))
                    .then_with(|| a.buffer_id.cmp(&b.buffer_id)),
            }
        });

        for idx in born_indices {
            let life = &lifetimes[idx];
            let (offset, physical_slot_id, aliased_from) =
                if let Some(src_id) = life.inplace_alias_of
                    && let Some(&(src_off, src_len, src_slot, _)) = active.get(&src_id)
                    && src_len == life.aligned_bytes
                {
                    (src_off, src_slot, Some(src_id))
                } else {
                    // Best-fit search in coalesced free spans.
                    let best_pos = free_spans
                        .iter()
                        .enumerate()
                        .filter(|(_, s)| s.len >= life.aligned_bytes)
                        .min_by_key(|(_, s)| (s.len, s.offset))
                        .map(|(i, _)| i);

                    let off = if let Some(pos) = best_pos {
                        let span = free_spans.remove(pos);
                        let rem = span.len - life.aligned_bytes;
                        if rem > 0 {
                            insert_and_coalesce_free_span(
                                &mut free_spans,
                                span.offset + life.aligned_bytes,
                                rem,
                            );
                        }
                        span.offset
                    } else {
                        let aligned_hwm = checked_align_up(high_water_mark, align_bytes)
                            .ok_or(ScheduleError::SizeOverflow("SRAM high_water_mark"))?;
                        high_water_mark = aligned_hwm
                            .checked_add(life.aligned_bytes)
                            .ok_or(ScheduleError::SizeOverflow("SRAM bump"))?;
                        aligned_hwm
                    };

                    let slot = next_physical_slot;
                    next_physical_slot += 1;
                    (off, slot, None)
                };

            let end_off = offset
                .checked_add(life.aligned_bytes)
                .ok_or(ScheduleError::SizeOverflow("SRAM end offset"))?;
            if end_off > peak_sram_bytes {
                peak_sram_bytes = end_off;
            }

            active.insert(
                life.buffer_id,
                (offset, life.aligned_bytes, physical_slot_id, life.end_step),
            );
            allocations.push(SramAllocation {
                buffer_id: life.buffer_id,
                tensor_id: life.tensor_id,
                owner_node: life.owner_node,
                name: life.name.clone(),
                kind: life.kind,
                sram_offset: offset,
                raw_bytes: life.raw_bytes,
                aligned_bytes: life.aligned_bytes,
                start_step: life.start_step,
                end_step: life.end_step,
                physical_slot_id,
                aliased_from,
            });
        }

        // 2. Expire all buffers whose lifetime ends at `step`.
        //    Buffers whose physical span transferred to an in-place successor do NOT free.
        let expiring: Vec<u32> = active
            .iter()
            .filter(|(_, (_, _, _, end))| *end == step)
            .map(|(&buf_id, _)| buf_id)
            .collect();

        for buf_id in expiring {
            if let Some((off, len, _, _)) = active.remove(&buf_id)
                && !transferred_to_alias.contains_key(&buf_id)
            {
                insert_and_coalesce_free_span(&mut free_spans, off, len);
            }
        }
    }

    let effective_budget = budget_bytes.min(H14_HARD_SRAM_LIMIT_BYTES);
    if peak_sram_bytes > effective_budget {
        return Err(ScheduleError::SramBudgetExceeded {
            required_bytes: peak_sram_bytes,
            budget_bytes: effective_budget,
            hard_limit_bytes: H14_HARD_SRAM_LIMIT_BYTES,
        });
    }

    allocations.sort_unstable_by_key(|a| a.buffer_id);
    verify_sram_allocations(&allocations, peak_sram_bytes, align_bytes)?;

    Ok(PackedSram {
        allocations,
        peak_sram_bytes,
        naive_sum_bytes,
    })
}

fn is_valid_alias_handoff(a: &SramSpanRecord, b: &SramSpanRecord) -> bool {
    a.physical_slot_id == b.physical_slot_id
        && a.sram_offset == b.sram_offset
        && a.aligned_bytes == b.aligned_bytes
        && ((b.aliased_from == Some(a.buffer_id) && a.end_step == b.start_step)
            || (a.aliased_from == Some(b.buffer_id) && b.end_step == a.start_step))
}

fn format_overlap_error(
    idx_a: usize,
    a: &SramSpanRecord,
    idx_b: usize,
    b: &SramSpanRecord,
    named: Option<&[SramAllocation]>,
) -> ScheduleError {
    let (first_idx, first, second_idx, second) = if idx_a <= idx_b {
        (idx_a, a, idx_b, b)
    } else {
        (idx_b, b, idx_a, a)
    };
    let name_a = named
        .and_then(|s| s.get(first_idx))
        .map_or("buf", |x| x.name.as_str());
    let name_b = named
        .and_then(|s| s.get(second_idx))
        .map_or("buf", |x| x.name.as_str());
    ScheduleError::OverlapDetected {
        buf_a: first.buffer_id,
        buf_b: second.buffer_id,
        detail: format!(
            "`{name_a}` [{:#x}..{:#x}] steps {}..={} conflicts with `{name_b}` [{:#x}..{:#x}] steps {}..={}",
            first.sram_offset,
            first.sram_offset + first.aligned_bytes,
            first.start_step,
            first.end_step,
            second.sram_offset,
            second.sram_offset + second.aligned_bytes,
            second.start_step,
            second.end_step
        ),
    }
}

fn verify_sram_span_records_inner(
    records: &[SramSpanRecord],
    named: Option<&[SramAllocation]>,
    peak_sram_bytes: usize,
    align_bytes: usize,
) -> Result<(), ScheduleError> {
    if align_bytes == 0 || !align_bytes.is_power_of_two() {
        return Err(ScheduleError::InvalidConfig(format!(
            "align_bytes={align_bytes} must be power-of-two > 0"
        )));
    }

    let mut events: Vec<(usize, u8, usize, usize)> =
        Vec::with_capacity(records.len().saturating_mul(2));

    for (idx, a) in records.iter().enumerate() {
        let label = named
            .and_then(|s| s.get(idx))
            .map_or("buf", |x| x.name.as_str());
        if a.aligned_bytes == 0 || a.aligned_bytes < a.raw_bytes {
            return Err(ScheduleError::InvalidConfig(format!(
                "buffer {} `{label}` has invalid sizes raw_bytes={} aligned_bytes={}",
                a.buffer_id, a.raw_bytes, a.aligned_bytes
            )));
        }
        if a.start_step > a.end_step {
            return Err(ScheduleError::InvalidConfig(format!(
                "buffer {} `{label}` has inverted lifetime start_step={} > end_step={}",
                a.buffer_id, a.start_step, a.end_step
            )));
        }
        if !a.sram_offset.is_multiple_of(align_bytes) {
            return Err(ScheduleError::AlignmentViolation {
                buffer_id: a.buffer_id,
                value: a.sram_offset,
                align: align_bytes,
            });
        }
        if !a.aligned_bytes.is_multiple_of(align_bytes) {
            return Err(ScheduleError::AlignmentViolation {
                buffer_id: a.buffer_id,
                value: a.aligned_bytes,
                align: align_bytes,
            });
        }
        let end = a
            .sram_offset
            .checked_add(a.aligned_bytes)
            .ok_or(ScheduleError::SizeOverflow("SramAllocation sram_end"))?;
        if end > peak_sram_bytes || end > H14_HARD_SRAM_LIMIT_BYTES {
            return Err(ScheduleError::SramBudgetExceeded {
                required_bytes: end,
                budget_bytes: peak_sram_bytes,
                hard_limit_bytes: H14_HARD_SRAM_LIMIT_BYTES,
            });
        }

        // Start events (0) precede End events (1) at identical steps because lifetimes are closed.
        events.push((a.start_step, 0, a.sram_offset, idx));
        events.push((a.end_step, 1, a.sram_offset, idx));
    }

    if records.len() < 2 {
        return Ok(());
    }

    events.sort_unstable();
    // Active intervals ordered by `(sram_offset, sram_end, record_index)`.
    // Every pair in `active` is either byte-disjoint or a validated exact-span alias handoff.
    let mut active: BTreeSet<(usize, usize, usize)> = BTreeSet::new();

    for (_, ev_kind, _, idx) in events {
        let cur = &records[idx];
        let cur_off = cur.sram_offset;
        let cur_end = cur.sram_offset + cur.aligned_bytes;

        if ev_kind == 0 {
            // Check nearest active intervals starting strictly before `cur_off`.
            for &(_, other_end, other_idx) in active.range(..(cur_off, 0, 0)).rev() {
                if other_end <= cur_off {
                    break;
                }
                let other = &records[other_idx];
                if !is_valid_alias_handoff(other, cur) {
                    return Err(format_overlap_error(other_idx, other, idx, cur, named));
                }
            }
            // Check all active intervals starting in `[cur_off, cur_end)`.
            for &(_, _, other_idx) in active.range((cur_off, 0, 0)..(cur_end, 0, 0)) {
                let other = &records[other_idx];
                if !is_valid_alias_handoff(other, cur) {
                    return Err(format_overlap_error(other_idx, other, idx, cur, named));
                }
            }
            active.insert((cur_off, cur_end, idx));
        } else {
            active.remove(&(cur_off, cur_end, idx));
        }
    }

    Ok(())
}

/// Independent `O(N log N)` sweep-line verifier proving alignment, bounds, lifetime monotonicity,
/// and zero illegal live byte-range overlaps over zero-allocation [`SramSpanRecord`] slices.
pub fn verify_sram_span_records(
    records: &[SramSpanRecord],
    peak_sram_bytes: usize,
    align_bytes: usize,
) -> Result<(), ScheduleError> {
    verify_sram_span_records_inner(records, None, peak_sram_bytes, align_bytes)
}

/// Independent `O(N log N)` sweep-line verifier proving alignment, bounds, and zero pairwise live overlaps.
pub fn verify_sram_allocations(
    allocations: &[SramAllocation],
    peak_sram_bytes: usize,
    align_bytes: usize,
) -> Result<(), ScheduleError> {
    let records: Vec<SramSpanRecord> = allocations
        .iter()
        .map(|a| SramSpanRecord {
            buffer_id: a.buffer_id,
            sram_offset: a.sram_offset,
            raw_bytes: a.raw_bytes,
            aligned_bytes: a.aligned_bytes,
            start_step: a.start_step,
            end_step: a.end_step,
            physical_slot_id: a.physical_slot_id,
            aliased_from: a.aliased_from,
        })
        .collect();
    verify_sram_span_records_inner(&records, Some(allocations), peak_sram_bytes, align_bytes)
}

// ============================================================================
// Main Scheduler Entry Point & Multi-Tile Decomposition
// ============================================================================

/// Schedule a validated [`H14Graph`] into static `<= 32 MiB` H14G SRAM tiles with `0 B` AGX VRAM.
pub fn schedule_graph(
    graph: &H14Graph,
    config: &SchedulerConfig,
) -> Result<TileSchedule, ScheduleError> {
    config.validate()?;
    let summary = graph.validate()?;
    if summary.agx_gpu_vram_bytes != 0 {
        return Err(ScheduleError::NonZeroAgxVram {
            requested_bytes: summary.agx_gpu_vram_bytes,
        });
    }

    // 1. Construct 16 KiB-aligned AneHostBo bindings (0 B AGX GPU VRAM).
    let (host_bindings, host_bo_total_bytes) = build_host_bo_bindings(graph, config)?;

    let per_tile_budget = config.per_tile_sram_budget();

    // 2. Attempt untiled single-island static lifetime allocation first.
    let untiled_lifetimes = analyze_lifetimes(graph, config)?;
    match pack_lifetimes(&untiled_lifetimes, config.sram_align_bytes, per_tile_budget) {
        Ok(untiled_packed) => {
            let (dma_in_bytes, dma_out_bytes) = compute_untiled_dma_bytes(graph);
            let (m_len, n_len, k_len) = primary_graph_extent(graph);
            let tile = ScheduledTile {
                tile_index: 0,
                op_start: 0,
                op_end: graph.nodes.len(),
                m_range: TileRange::new(0, m_len),
                n_range: TileRange::new(0, n_len),
                k_range: TileRange::new(0, k_len),
                accumulate_partial: false,
                sram_bank_base_offset: 0,
                peak_sram_bytes: untiled_packed.peak_sram_bytes,
                dma_in_bytes,
                dma_out_bytes,
                sram_allocations: untiled_packed.allocations.clone(),
            };
            let report = build_memory_report(
                untiled_packed.peak_sram_bytes,
                untiled_packed.naive_sum_bytes,
                host_bo_total_bytes,
                std::slice::from_ref(&tile),
                false,
                summary.total_flops,
                config,
            );
            let schedule = TileSchedule {
                graph_name: graph.name.clone(),
                config: *config,
                strategy: TileStrategy::Untiled,
                allocations: untiled_packed.allocations,
                tiles: vec![tile],
                host_bindings,
                report,
            };
            schedule.verify_invariants()?;
            return Ok(schedule);
        }
        Err(err @ ScheduleError::SramBudgetExceeded { .. }) => {
            if !config.allow_tiling {
                return Err(err);
            }
        }
        Err(err) => return Err(err),
    }

    // 3. Strategy 1: Fused spatial/sequence tiling keeping all ops fused inside SRAM.
    if let Some(plan) = try_fused_spatial_tiling(graph, config, per_tile_budget)? {
        let max_tile_peak = plan
            .tiles
            .iter()
            .map(|t| t.peak_sram_bytes)
            .max()
            .unwrap_or(0);
        let max_phys_end = plan
            .tiles
            .iter()
            .map(|t| t.sram_bank_base_offset.saturating_add(t.peak_sram_bytes))
            .max()
            .unwrap_or(0);
        let concurrent_peak = if config.double_buffer_pingpong && plan.tiles.len() >= 2 {
            max_tile_peak.saturating_mul(2).max(max_phys_end)
        } else {
            max_tile_peak.max(max_phys_end)
        };
        let report = build_memory_report(
            concurrent_peak,
            plan.naive_sum_bytes,
            host_bo_total_bytes,
            &plan.tiles,
            true,
            summary.total_flops,
            config,
        );
        let schedule = TileSchedule {
            graph_name: graph.name.clone(),
            config: *config,
            strategy: TileStrategy::FusedSpatial(plan.axis),
            allocations: plan.template_allocations,
            tiles: plan.tiles,
            host_bindings,
            report,
        };
        schedule.verify_invariants()?;
        return Ok(schedule);
    }

    // 4. Strategy 2: Per-op 3D (M, N, K) tiling (handles >32 MiB weight matrices too).
    let (tiles, naive_sum) = try_per_op_3d_tiling(graph, config, per_tile_budget)?;
    let max_tile_peak = tiles.iter().map(|t| t.peak_sram_bytes).max().unwrap_or(0);
    let max_phys_end = tiles
        .iter()
        .map(|t| t.sram_bank_base_offset.saturating_add(t.peak_sram_bytes))
        .max()
        .unwrap_or(0);
    let concurrent_peak = if config.double_buffer_pingpong && tiles.len() >= 2 {
        max_tile_peak.saturating_mul(2).max(max_phys_end)
    } else {
        max_tile_peak.max(max_phys_end)
    };
    let template_allocs = tiles
        .first()
        .map(|t| t.sram_allocations.clone())
        .unwrap_or_default();
    let report = build_memory_report(
        concurrent_peak,
        naive_sum,
        host_bo_total_bytes,
        &tiles,
        true,
        summary.total_flops,
        config,
    );
    let schedule = TileSchedule {
        graph_name: graph.name.clone(),
        config: *config,
        strategy: TileStrategy::PerOp3d,
        allocations: template_allocs,
        tiles,
        host_bindings,
        report,
    };
    schedule.verify_invariants()?;
    Ok(schedule)
}

fn build_host_bo_bindings(
    graph: &H14Graph,
    config: &SchedulerConfig,
) -> Result<(Vec<HostBoBinding>, usize), ScheduleError> {
    let mut bindings = Vec::new();
    let mut total = 0usize;
    let mut next_buf_id = 0u32;

    for t in &graph.tensors {
        let is_io_or_weight = matches!(
            t.role,
            MemoryRole::GraphInput | MemoryRole::GraphOutput | MemoryRole::Weight
        ) || graph.inputs.contains(&t.id)
            || graph.outputs.contains(&t.id);

        if !is_io_or_weight {
            continue;
        }
        if t.memory_space == MemorySpace::AgxGpuVram {
            return Err(ScheduleError::NonZeroAgxVram {
                requested_bytes: t.sram_bytes().unwrap_or(1),
            });
        }
        let raw_bytes = t
            .sram_bytes()
            .ok_or(ScheduleError::SizeOverflow("host BO raw_bytes"))?;
        let aligned_bytes = checked_align_up(raw_bytes, config.host_bo_align_bytes)
            .ok_or(ScheduleError::SizeOverflow("host BO aligned_bytes"))?;
        total = total
            .checked_add(aligned_bytes)
            .ok_or(ScheduleError::SizeOverflow("host_bo_total_bytes"))?;

        let buf_type = if graph.inputs.contains(&t.id) || t.role == MemoryRole::GraphInput {
            ANE_BUF_TYPE_INPUT
        } else if graph.outputs.contains(&t.id) || t.role == MemoryRole::GraphOutput {
            ANE_BUF_TYPE_OUTPUT
        } else {
            ANE_BUF_TYPE_WEIGHT
        };

        bindings.push(HostBoBinding {
            buffer_id: next_buf_id,
            tensor_id: t.id,
            name: t.name.clone(),
            role: if graph.outputs.contains(&t.id) {
                MemoryRole::GraphOutput
            } else {
                t.role
            },
            buf_type,
            raw_bytes,
            aligned_bytes,
            memory_space: MemorySpace::AneHostBo,
        });
        next_buf_id += 1;
    }

    if total > config.host_bo_cap_bytes {
        return Err(ScheduleError::HostBoCapExceeded {
            required_bytes: total,
            cap_bytes: config.host_bo_cap_bytes,
        });
    }

    Ok((bindings, total))
}

fn compute_untiled_dma_bytes(graph: &H14Graph) -> (usize, usize) {
    let mut dma_in = 0usize;
    let mut dma_out = 0usize;
    for t in &graph.tensors {
        let bytes = t.sram_bytes().unwrap_or(0);
        if graph.inputs.contains(&t.id) || t.role == MemoryRole::Weight {
            dma_in = dma_in.saturating_add(bytes);
        }
        if graph.outputs.contains(&t.id) {
            dma_out = dma_out.saturating_add(bytes);
        }
    }
    (dma_in, dma_out)
}

fn primary_graph_extent(graph: &H14Graph) -> (usize, usize, usize) {
    if let Some(&first_in) = graph.inputs.first()
        && let Some(t) = graph.tensor(first_in)
    {
        let m = t.shape.h.saturating_mul(t.shape.w);
        let k = t.shape.c;
        let n = graph
            .outputs
            .first()
            .and_then(|&id| graph.tensor(id))
            .map_or(k, |ot| ot.shape.c);
        return (m, n, k);
    }
    (1, 1, 1)
}

fn build_memory_report(
    peak_sram_bytes: usize,
    naive_sum_bytes: usize,
    host_bo_total_bytes: usize,
    tiles: &[ScheduledTile],
    is_tiled: bool,
    estimated_flops: u64,
    config: &SchedulerConfig,
) -> SramMemoryReport {
    let dma_in_total_bytes: usize = tiles.iter().map(|t| t.dma_in_bytes).sum();
    let dma_out_total_bytes: usize = tiles.iter().map(|t| t.dma_out_bytes).sum();
    let total_dma_bytes = dma_in_total_bytes.saturating_add(dma_out_total_bytes);

    // Estimate H14G compute time in microseconds: FLOPs / (effective_tflops * 1e6 FLOPs/us).
    let flops_per_us = config.effective_tflops * 1_000_000.0;
    let compute_us = if estimated_flops == 0 {
        0
    } else {
        ((estimated_flops as f64) / flops_per_us).ceil().max(1.0) as u64
    };

    let dma_mb = (total_dma_bytes as f64) / (1024.0 * 1024.0);
    let dart_flush_us = (config.dart_fixed_overhead_us + dma_mb * config.dart_flush_us_per_mb)
        .ceil()
        .max(1.0) as u64;

    let meets_island_floor = compute_us >= H14_ISLAND_MIN_US
        && dart_flush_us.saturating_mul(100)
            <= compute_us.saturating_mul(H14_DART_FLUSH_MAX_RATIO_PCT);

    let utilization = ((peak_sram_bytes as f64) / (H14_HARD_SRAM_LIMIT_BYTES as f64) * 100.0) as f32;
    let reuse_ratio = if peak_sram_bytes > 0 {
        ((naive_sum_bytes as f64) / (peak_sram_bytes as f64)) as f32
    } else {
        1.0
    };

    SramMemoryReport {
        peak_sram_bytes,
        sram_budget_bytes: config.sram_budget_bytes,
        hard_sram_limit_bytes: H14_HARD_SRAM_LIMIT_BYTES,
        sram_utilization_pct: utilization,
        naive_sum_bytes,
        sram_reuse_ratio: reuse_ratio,
        host_bo_total_bytes,
        agx_gpu_vram_bytes: 0,
        gpu_mem_limit_pct: 0,
        tile_count: tiles.len(),
        is_tiled,
        dma_in_total_bytes,
        dma_out_total_bytes,
        estimated_flops,
        estimated_compute_us: compute_us,
        estimated_dart_flush_us: dart_flush_us,
        meets_island_floor,
    }
}

// ============================================================================
// Strategy 1: Fused Spatial / Sequence Tiling
// ============================================================================

fn detect_fused_tile_axis(graph: &H14Graph) -> Option<(TensorAxis, usize)> {
    // Prefer tiling along W (sequence length in ANE [B, C, 1, S]), then H (rows in MatMul).
    for candidate in [TensorAxis::W, TensorAxis::H] {
        let mut common_extent: Option<usize> = None;
        let mut valid = true;

        for t in &graph.tensors {
            if t.role == MemoryRole::Weight {
                continue;
            }
            let ext = t.shape.dim(candidate);
            if ext <= 1 {
                valid = false;
                break;
            }
            match common_extent {
                None => common_extent = Some(ext),
                Some(prev) if prev != ext => {
                    valid = false;
                    break;
                }
                _ => {}
            }
        }
        if !valid {
            continue;
        }
        let Some(extent) = common_extent else {
            continue;
        };

        // Ensure no op reduces across `candidate` or uses MatMul along `W` (K/N axis).
        let ops_compatible = graph.nodes.iter().all(|n| match &n.op {
            H14Op::MatMulConv1x1(m) => match m.form {
                MatMulForm::Conv1x1 => true,
                MatMulForm::MatMul => candidate == TensorAxis::H,
            },
            H14Op::LayerNorm(ln) => ln.axis != candidate,
            H14Op::Softmax(sm) => sm.axis != candidate && !sm.causal_mask,
            H14Op::Activation(_) => true,
            H14Op::ResidualAdd(add) => {
                let lhs_ok = graph.tensor(add.lhs).is_some_and(|t| {
                    t.role != MemoryRole::Weight || t.shape.dim(candidate) == 1
                });
                let rhs_ok = graph.tensor(add.rhs).is_some_and(|t| {
                    t.role != MemoryRole::Weight || t.shape.dim(candidate) == 1
                });
                lhs_ok && rhs_ok
            }
            H14Op::DepthwiseConv1d(dw) => {
                candidate == TensorAxis::H
                    || (dw.kernel_size == 1 && dw.stride == 1 && dw.padding == 0)
            }
            H14Op::FlashAttention(_) => false,
            H14Op::QuantizedMatMul(qm) => {
                let wt_is_weight = graph
                    .tensor(qm.weight_q4)
                    .is_some_and(|t| t.role == MemoryRole::Weight);
                let sz_is_weight = graph
                    .tensor(qm.scale_zero)
                    .is_some_and(|t| t.role == MemoryRole::Weight);
                wt_is_weight
                    && sz_is_weight
                    && match qm.form {
                        MatMulForm::Conv1x1 => true,
                        MatMulForm::MatMul => candidate == TensorAxis::H,
                    }
            }
        });

        if ops_compatible {
            return Some((candidate, extent));
        }
    }
    None
}

fn clone_graph_with_tiled_axis(
    graph: &H14Graph,
    axis: TensorAxis,
    tile_len: usize,
) -> H14Graph {
    let mut cloned = graph.clone();
    for t in &mut cloned.tensors {
        if t.role != MemoryRole::Weight {
            t.shape = t.shape.with_dim(axis, tile_len);
            t.const_data_f32 = None;
        }
    }
    cloned
}

fn candidate_tile_sizes(total: usize) -> Vec<usize> {
    let mut cands = Vec::new();
    let mut cur = total / 2;
    while cur >= 1 {
        let snapped = if cur >= 32 { (cur / 16) * 16 } else { cur };
        if snapped > 0 && snapped < total && !cands.contains(&snapped) {
            cands.push(snapped);
        }
        if cur == 1 {
            break;
        }
        cur /= 2;
    }
    if !cands.contains(&1) && total > 1 {
        cands.push(1);
    }
    cands
}

struct FusedTilePlan {
    axis: TensorAxis,
    tiles: Vec<ScheduledTile>,
    template_allocations: Vec<SramAllocation>,
    naive_sum_bytes: usize,
}

fn try_fused_spatial_tiling(
    graph: &H14Graph,
    config: &SchedulerConfig,
    per_tile_budget: usize,
) -> Result<Option<FusedTilePlan>, ScheduleError> {
    let Some((axis, total_extent)) = detect_fused_tile_axis(graph) else {
        return Ok(None);
    };

    let mut chosen: Option<(usize, PackedSram)> = None;
    for tile_len in candidate_tile_sizes(total_extent) {
        let sub = clone_graph_with_tiled_axis(graph, axis, tile_len);
        let Ok(lifetimes) = analyze_lifetimes(&sub, config) else {
            return Ok(None);
        };
        match pack_lifetimes(&lifetimes, config.sram_align_bytes, per_tile_budget) {
            Ok(packed) => {
                chosen = Some((tile_len, packed));
                break;
            }
            Err(ScheduleError::SramBudgetExceeded { .. }) => continue,
            Err(err) => return Err(err),
        }
    }

    let Some((tile_len, full_tile_packed)) = chosen else {
        return Ok(None);
    };

    let (_, n_len, k_len) = primary_graph_extent(graph);
    let mut tiles = Vec::new();
    let mut offset = 0usize;
    let mut tile_index = 0usize;
    let mut total_naive_sum = 0usize;

    while offset < total_extent {
        let len = (total_extent - offset).min(tile_len);
        let sub = clone_graph_with_tiled_axis(graph, axis, len);
        let packed = if len == tile_len {
            full_tile_packed.clone()
        } else {
            let Ok(lifetimes) = analyze_lifetimes(&sub, config) else {
                return Ok(None);
            };
            match pack_lifetimes(&lifetimes, config.sram_align_bytes, per_tile_budget) {
                Ok(p) => p,
                Err(ScheduleError::SramBudgetExceeded { .. }) => return Ok(None),
                Err(err) => return Err(err),
            }
        };

        // Conservatively include per-tile input + weight DMA-in since later ops in a
        // tile may reuse freed earlier weight SRAM spans.
        let (dma_in_bytes, dma_out_bytes) = compute_untiled_dma_bytes(&sub);

        total_naive_sum = total_naive_sum.saturating_add(packed.naive_sum_bytes);
        tiles.push(ScheduledTile {
            tile_index,
            op_start: 0,
            op_end: graph.nodes.len(),
            m_range: TileRange::new(offset, len),
            n_range: TileRange::new(0, n_len),
            k_range: TileRange::new(0, k_len),
            accumulate_partial: false,
            sram_bank_base_offset: 0,
            peak_sram_bytes: packed.peak_sram_bytes,
            dma_in_bytes,
            dma_out_bytes,
            sram_allocations: packed.allocations,
        });

        offset += len;
        tile_index += 1;
    }

    if config.double_buffer_pingpong && tiles.len() >= 2 {
        for (idx, tile) in tiles.iter_mut().enumerate() {
            tile.sram_bank_base_offset = if idx % 2 == 1 { per_tile_budget } else { 0 };
        }
    }

    Ok(Some(FusedTilePlan {
        axis,
        tiles,
        template_allocations: full_tile_packed.allocations,
        naive_sum_bytes: total_naive_sum,
    }))
}

// ============================================================================
// Strategy 2: Per-Op 3D (M, N, K) Tiling (Handles >32 MiB Weights & Huge Tensors)
// ============================================================================

fn try_per_op_3d_tiling(
    graph: &H14Graph,
    config: &SchedulerConfig,
    per_tile_budget: usize,
) -> Result<(Vec<ScheduledTile>, usize), ScheduleError> {
    let mut tiles = Vec::new();
    let mut total_naive_sum = 0usize;
    let mut next_tile_index = 0usize;

    for (op_idx, node) in graph.nodes.iter().enumerate() {
        match &node.op {
            H14Op::MatMulConv1x1(m) => {
                let dims = m.extract_dims(graph)?;
                let inp_dtype = graph.require_tensor(m.input)?.dtype;
                let wt_dtype = graph.require_tensor(m.weight)?.dtype;
                let out_dtype = graph.require_tensor(m.output)?.dtype;
                let bias_dtype = match m.bias {
                    Some(bid) => Some(graph.require_tensor(bid)?.dtype),
                    None => None,
                };

                let (tm, tn, tk) = find_matmul_3d_tile(
                    dims.batch,
                    dims.m,
                    dims.n,
                    dims.k,
                    inp_dtype,
                    wt_dtype,
                    out_dtype,
                    bias_dtype,
                    m.accumulate_fp32,
                    config.sram_align_bytes,
                    per_tile_budget,
                )?;

                let mut m0 = 0usize;
                while m0 < dims.m {
                    let cur_m = (dims.m - m0).min(tm);
                    let mut n0 = 0usize;
                    while n0 < dims.n {
                        let cur_n = (dims.n - n0).min(tn);
                        let mut k0 = 0usize;
                        while k0 < dims.k {
                            let cur_k = (dims.k - k0).min(tk);
                            let is_first_k = k0 == 0;
                            let is_last_k = k0 + cur_k == dims.k;
                            let need_accum = m.accumulate_fp32 || dims.k > tk;

                            let (lifetimes, dma_in, dma_out, accum_buf_id) =
                                build_matmul_tile_lifetimes(
                                    &node.name,
                                    node.id,
                                    m.input,
                                    m.weight,
                                    m.bias,
                                    m.output,
                                    dims.batch,
                                    cur_m,
                                    cur_n,
                                    cur_k,
                                    inp_dtype,
                                    wt_dtype,
                                    out_dtype,
                                    if is_last_k { bias_dtype } else { None },
                                    need_accum,
                                    is_last_k,
                                    config.sram_align_bytes,
                                )?;
                            // Pin `fp32_accum` at fixed offset 0 across every K-tile of `(m0, n0)`
                            // so tail `cur_k < tk` or `is_last_k` bias cannot shift/clobber partial sums.
                            let packed = pack_lifetimes_pinned(
                                &lifetimes,
                                config.sram_align_bytes,
                                per_tile_budget,
                                accum_buf_id,
                            )?;

                            total_naive_sum =
                                total_naive_sum.saturating_add(packed.naive_sum_bytes);
                            tiles.push(ScheduledTile {
                                tile_index: next_tile_index,
                                op_start: op_idx,
                                op_end: op_idx + 1,
                                m_range: TileRange::new(m0, cur_m),
                                n_range: TileRange::new(n0, cur_n),
                                k_range: TileRange::new(k0, cur_k),
                                accumulate_partial: !is_first_k,
                                sram_bank_base_offset: 0,
                                peak_sram_bytes: packed.peak_sram_bytes,
                                dma_in_bytes: dma_in,
                                dma_out_bytes: dma_out,
                                sram_allocations: packed.allocations,
                            });
                            next_tile_index += 1;
                            k0 += cur_k;
                        }
                        n0 += cur_n;
                    }
                    m0 += cur_m;
                }
            }
            H14Op::LayerNorm(ln) => {
                let inp = graph.require_tensor(ln.input)?;
                let out = graph.require_tensor(ln.output)?;
                let norm_dim = inp.shape.dim(ln.axis);
                let total_slices = inp.shape.numel().unwrap_or(0) / norm_dim.max(1);
                let mut const_params = Vec::with_capacity(2);
                if let Some(gid) = ln.gamma {
                    let g = graph.require_tensor(gid)?;
                    let g_raw = TensorShape::channel_vec(norm_dim)
                        .ane_padded_bytes(g.dtype)
                        .ok_or(ScheduleError::SizeOverflow("layernorm gamma"))?;
                    const_params.push(ConstParamSpec {
                        tensor_id: gid,
                        kind: BufferKind::Weight,
                        name_suffix: "gamma",
                        raw_bytes: g_raw,
                    });
                }
                if let Some(bid) = ln.beta
                    && ln.beta != ln.gamma
                {
                    let b = graph.require_tensor(bid)?;
                    let b_raw = TensorShape::channel_vec(norm_dim)
                        .ane_padded_bytes(b.dtype)
                        .ok_or(ScheduleError::SizeOverflow("layernorm beta"))?;
                    const_params.push(ConstParamSpec {
                        tensor_id: bid,
                        kind: BufferKind::Weight,
                        name_suffix: "beta",
                        raw_bytes: b_raw,
                    });
                }

                emit_slice_tiled_op(
                    &node.name,
                    node.id,
                    op_idx,
                    ln.input,
                    ln.output,
                    total_slices,
                    norm_dim,
                    inp.dtype,
                    out.dtype,
                    &const_params,
                    None,
                    8, // FP32 mean + inv_std scratch per slice
                    config.sram_align_bytes,
                    per_tile_budget,
                    &mut tiles,
                    &mut total_naive_sum,
                    &mut next_tile_index,
                )?;
            }
            H14Op::Softmax(sm) => {
                let inp = graph.require_tensor(sm.input)?;
                let out = graph.require_tensor(sm.output)?;
                let sm_dim = inp.shape.dim(sm.axis);
                let total_slices = inp.shape.numel().unwrap_or(0) / sm_dim.max(1);

                emit_slice_tiled_op(
                    &node.name,
                    node.id,
                    op_idx,
                    sm.input,
                    sm.output,
                    total_slices,
                    sm_dim,
                    inp.dtype,
                    out.dtype,
                    &[],
                    None,
                    8, // FP32 max + sum_exp scratch per slice
                    config.sram_align_bytes,
                    per_tile_budget,
                    &mut tiles,
                    &mut total_naive_sum,
                    &mut next_tile_index,
                )?;
            }
            H14Op::Activation(act) => {
                let inp = graph.require_tensor(act.input)?;
                let out = graph.require_tensor(act.output)?;
                let total_elems = inp.shape.numel().unwrap_or(0);
                emit_slice_tiled_op(
                    &node.name,
                    node.id,
                    op_idx,
                    act.input,
                    act.output,
                    total_elems,
                    1,
                    inp.dtype,
                    out.dtype,
                    &[],
                    None,
                    0,
                    config.sram_align_bytes,
                    per_tile_budget,
                    &mut tiles,
                    &mut total_naive_sum,
                    &mut next_tile_index,
                )?;
            }
            H14Op::ResidualAdd(add) => {
                let lhs = graph.require_tensor(add.lhs)?;
                let rhs = graph.require_tensor(add.rhs)?;
                let out = graph.require_tensor(add.output)?;
                let total_elems = lhs.shape.numel().unwrap_or(0);
                let rhs_kind = if rhs.role == MemoryRole::Weight {
                    BufferKind::Weight
                } else {
                    BufferKind::GraphInput
                };
                let mut const_params = Vec::new();
                let mut sliced_extra = None;
                if add.rhs != add.lhs {
                    if rhs.shape == lhs.shape {
                        sliced_extra = Some(SlicedExtraInput {
                            tensor_id: add.rhs,
                            kind: rhs_kind,
                            name_suffix: "rhs_slice",
                            dtype: rhs.dtype,
                        });
                    } else {
                        let rhs_raw = rhs
                            .sram_bytes()
                            .ok_or(ScheduleError::SizeOverflow("residual_add rhs"))?;
                        const_params.push(ConstParamSpec {
                            tensor_id: add.rhs,
                            kind: rhs_kind,
                            name_suffix: "rhs_bcast",
                            raw_bytes: rhs_raw,
                        });
                    }
                }
                emit_slice_tiled_op(
                    &node.name,
                    node.id,
                    op_idx,
                    add.lhs,
                    add.output,
                    total_elems,
                    1,
                    lhs.dtype,
                    out.dtype,
                    &const_params,
                    sliced_extra,
                    0,
                    config.sram_align_bytes,
                    per_tile_budget,
                    &mut tiles,
                    &mut total_naive_sum,
                    &mut next_tile_index,
                )?;
            }
            H14Op::DepthwiseConv1d(dw) => {
                let inp = graph.require_tensor(dw.input)?;
                let wt = graph.require_tensor(dw.weight)?;
                let out = graph.require_tensor(dw.output)?;
                let bias_dtype = match dw.bias {
                    Some(bid) => Some(graph.require_tensor(bid)?.dtype),
                    None => None,
                };
                emit_depthwise_conv1d_channel_tiles(
                    &node.name,
                    node.id,
                    op_idx,
                    dw.input,
                    dw.weight,
                    dw.bias,
                    dw.output,
                    inp.shape,
                    out.shape,
                    dw.kernel_size,
                    inp.dtype,
                    wt.dtype,
                    bias_dtype,
                    out.dtype,
                    dw.accumulate_fp32 && out.dtype != DType::Fp32,
                    config.sram_align_bytes,
                    per_tile_budget,
                    &mut tiles,
                    &mut total_naive_sum,
                    &mut next_tile_index,
                )?;
            }
            H14Op::FlashAttention(fa) => {
                let q = graph.require_tensor(fa.q)?;
                let k = graph.require_tensor(fa.k)?;
                let v = graph.require_tensor(fa.v)?;
                let out = graph.require_tensor(fa.output)?;
                let (batch, h_q, s_q, d_head) = (q.shape.n, q.shape.c, q.shape.h, q.shape.w);
                let (h_kv, s_kv) = (k.shape.c, k.shape.h);
                let gqa_ratio = h_q / h_kv;

                let (tile_hg, tile_br, tile_bc) = find_flash_attention_tile(
                    batch,
                    h_q,
                    h_kv,
                    s_q,
                    s_kv,
                    d_head,
                    q.dtype,
                    k.dtype,
                    out.dtype,
                    config.sram_align_bytes,
                    per_tile_budget,
                )?;

                let k_kind = if k.role == MemoryRole::Weight {
                    BufferKind::Weight
                } else {
                    BufferKind::GraphInput
                };
                let v_kind = if v.role == MemoryRole::Weight {
                    BufferKind::Weight
                } else {
                    BufferKind::GraphInput
                };

                let mut q0 = 0usize;
                while q0 < s_q {
                    let cur_br = (s_q - q0).min(tile_br);
                    let mut h0 = 0usize;
                    while h0 < h_q {
                        let cur_hg = (h_q - h0).min(tile_hg);
                        let cur_hkv = cur_hg / gqa_ratio;
                        let mut kv0 = 0usize;
                        while kv0 < s_kv {
                            let cur_bc = (s_kv - kv0).min(tile_bc);
                            let is_first_kv = kv0 == 0;
                            let is_last_kv = kv0 + cur_bc == s_kv;

                            let (lifetimes, dma_in, dma_out, scratch_buf_id) =
                                build_flash_attention_tile_lifetimes(
                                    &node.name,
                                    node.id,
                                    fa.q,
                                    fa.k,
                                    fa.v,
                                    fa.output,
                                    batch,
                                    cur_hg,
                                    cur_hkv,
                                    cur_br,
                                    cur_bc,
                                    tile_bc,
                                    d_head,
                                    q.dtype,
                                    k.dtype,
                                    out.dtype,
                                    k_kind,
                                    v_kind,
                                    is_first_kv,
                                    is_last_kv,
                                    config.sram_align_bytes,
                                )?;

                            // Pin both `flash_scratch` (offset 0) and `q_tile` (immediately after)
                            // across every KV-tile of `(q0, h0)` so tail KV tiles never shift them.
                            let packed = pack_lifetimes_pinned_slice(
                                &lifetimes,
                                config.sram_align_bytes,
                                per_tile_budget,
                                &[scratch_buf_id, 0],
                            )?;

                            total_naive_sum =
                                total_naive_sum.saturating_add(packed.naive_sum_bytes);
                            tiles.push(ScheduledTile {
                                tile_index: next_tile_index,
                                op_start: op_idx,
                                op_end: op_idx + 1,
                                m_range: TileRange::new(q0, cur_br),
                                n_range: TileRange::new(h0, cur_hg),
                                k_range: TileRange::new(kv0, cur_bc),
                                accumulate_partial: !is_first_kv,
                                sram_bank_base_offset: 0,
                                peak_sram_bytes: packed.peak_sram_bytes,
                                dma_in_bytes: dma_in,
                                dma_out_bytes: dma_out,
                                sram_allocations: packed.allocations,
                            });
                            next_tile_index += 1;
                            kv0 += cur_bc;
                        }
                        h0 += cur_hg;
                    }
                    q0 += cur_br;
                }
            }
            H14Op::QuantizedMatMul(qm) => {
                let dims = qm.extract_dims(graph)?;
                let inp_dtype = graph.require_tensor(qm.input)?.dtype;
                let wt_dtype = graph.require_tensor(qm.weight_q4)?.dtype;
                let sz_dtype = graph.require_tensor(qm.scale_zero)?.dtype;
                let out_dtype = graph.require_tensor(qm.output)?.dtype;
                let sz_planes = if wt_dtype == DType::UInt4Asym { 2 } else { 1 };

                let (tm, tn, tk) = find_quantized_matmul_3d_tile(
                    dims.batch,
                    dims.m,
                    dims.n,
                    dims.k,
                    qm.group_size,
                    inp_dtype,
                    wt_dtype,
                    sz_dtype,
                    sz_planes,
                    out_dtype,
                    config.sram_align_bytes,
                    per_tile_budget,
                )?;

                let mut m0 = 0usize;
                while m0 < dims.m {
                    let cur_m = (dims.m - m0).min(tm);
                    let mut n0 = 0usize;
                    while n0 < dims.n {
                        let cur_n = (dims.n - n0).min(tn);
                        let mut k0 = 0usize;
                        while k0 < dims.k {
                            let cur_k = (dims.k - k0).min(tk);
                            let is_first_k = k0 == 0;
                            let is_last_k = k0 + cur_k == dims.k;

                            let (lifetimes, dma_in, dma_out, accum_buf_id) =
                                build_quantized_matmul_tile_lifetimes(
                                    &node.name,
                                    node.id,
                                    qm.input,
                                    qm.weight_q4,
                                    qm.scale_zero,
                                    qm.output,
                                    dims.batch,
                                    cur_m,
                                    cur_n,
                                    cur_k,
                                    qm.group_size,
                                    dims.k,
                                    inp_dtype,
                                    wt_dtype,
                                    sz_dtype,
                                    sz_planes,
                                    out_dtype,
                                    is_last_k,
                                    config.sram_align_bytes,
                                )?;

                            let packed = pack_lifetimes_pinned(
                                &lifetimes,
                                config.sram_align_bytes,
                                per_tile_budget,
                                Some(accum_buf_id),
                            )?;

                            total_naive_sum =
                                total_naive_sum.saturating_add(packed.naive_sum_bytes);
                            tiles.push(ScheduledTile {
                                tile_index: next_tile_index,
                                op_start: op_idx,
                                op_end: op_idx + 1,
                                m_range: TileRange::new(m0, cur_m),
                                n_range: TileRange::new(n0, cur_n),
                                k_range: TileRange::new(k0, cur_k),
                                accumulate_partial: !is_first_k,
                                sram_bank_base_offset: 0,
                                peak_sram_bytes: packed.peak_sram_bytes,
                                dma_in_bytes: dma_in,
                                dma_out_bytes: dma_out,
                                sram_allocations: packed.allocations,
                            });
                            next_tile_index += 1;
                            k0 += cur_k;
                        }
                        n0 += cur_n;
                    }
                    m0 += cur_m;
                }
            }
        }
    }

    if config.double_buffer_pingpong && tiles.len() >= 2 {
        let mut bank = 0usize;
        for (idx, tile) in tiles.iter_mut().enumerate() {
            if idx > 0 && !tile.accumulate_partial {
                bank ^= 1;
            }
            tile.sram_bank_base_offset = if bank == 1 { per_tile_budget } else { 0 };
        }
    }

    Ok((tiles, total_naive_sum))
}

struct ConstParamSpec {
    tensor_id: TensorId,
    kind: BufferKind,
    name_suffix: &'static str,
    raw_bytes: usize,
}

struct SlicedExtraInput {
    tensor_id: TensorId,
    kind: BufferKind,
    name_suffix: &'static str,
    dtype: DType,
}

#[allow(clippy::too_many_arguments)]
fn matmul_tile_peak_bytes(
    batch: usize,
    tm: usize,
    tn: usize,
    tk: usize,
    inp_dtype: DType,
    wt_dtype: DType,
    out_dtype: DType,
    bias_dtype: Option<DType>,
    need_accum: bool,
    align_bytes: usize,
) -> Option<usize> {
    let inp_bytes = TensorShape::nchw(batch, 1, tm, tk).ane_padded_bytes(inp_dtype)?;
    let wt_bytes = TensorShape::nchw(1, 1, tn, tk).ane_padded_bytes(wt_dtype)?;
    let out_bytes = TensorShape::nchw(batch, 1, tm, tn).ane_padded_bytes(out_dtype)?;
    let bias_bytes = match bias_dtype {
        Some(bd) => checked_align_up(TensorShape::channel_vec(tn).ane_padded_bytes(bd)?, align_bytes)?,
        None => 0,
    };
    let accum_bytes = if need_accum {
        checked_align_up(batch.checked_mul(tm)?.checked_mul(tn)?.checked_mul(4)?, align_bytes)?
    } else {
        0
    };

    checked_align_up(inp_bytes, align_bytes)?
        .checked_add(checked_align_up(wt_bytes, align_bytes)?)?
        .checked_add(checked_align_up(out_bytes, align_bytes)?)?
        .checked_add(bias_bytes)?
        .checked_add(accum_bytes)
}

#[allow(clippy::too_many_arguments)]
fn find_matmul_3d_tile(
    batch: usize,
    total_m: usize,
    total_n: usize,
    total_k: usize,
    inp_dtype: DType,
    wt_dtype: DType,
    out_dtype: DType,
    bias_dtype: Option<DType>,
    accumulate_fp32: bool,
    align_bytes: usize,
    budget: usize,
) -> Result<(usize, usize, usize), ScheduleError> {
    let mut tm = total_m;
    let mut tn = total_n;
    let mut tk = total_k;

    for _ in 0..64 {
        let need_accum = accumulate_fp32 || tk < total_k;
        if let Some(peak) = matmul_tile_peak_bytes(
            batch, tm, tn, tk, inp_dtype, wt_dtype, out_dtype, bias_dtype, need_accum, align_bytes,
        ) && peak <= budget
        {
            return Ok((tm, tn, tk));
        }
        // Shrink the largest active dimension first, preferring multiples of 16.
        if tk >= tm && tk >= tn && tk > 1 {
            tk = shrink_dim(tk);
        } else if tn >= tm && tn > 1 {
            tn = shrink_dim(tn);
        } else if tm > 1 {
            tm = shrink_dim(tm);
        } else {
            break;
        }
    }

    let min_req = matmul_tile_peak_bytes(
        batch, 1, 1, 1, inp_dtype, wt_dtype, out_dtype, bias_dtype, true, align_bytes,
    )
    .unwrap_or(usize::MAX);
    Err(ScheduleError::SramBudgetExceeded {
        required_bytes: min_req,
        budget_bytes: budget,
        hard_limit_bytes: H14_HARD_SRAM_LIMIT_BYTES,
    })
}

fn shrink_dim(d: usize) -> usize {
    if d <= 1 {
        return 1;
    }
    let half = d / 2;
    if half >= 32 {
        (half / 16) * 16
    } else {
        half.max(1)
    }
}

#[allow(clippy::too_many_arguments)]
fn build_matmul_tile_lifetimes(
    op_name: &str,
    node_id: NodeId,
    input_id: TensorId,
    weight_id: TensorId,
    bias_id: Option<TensorId>,
    output_id: TensorId,
    batch: usize,
    cur_m: usize,
    cur_n: usize,
    cur_k: usize,
    inp_dtype: DType,
    wt_dtype: DType,
    out_dtype: DType,
    bias_dtype: Option<DType>,
    need_accum: bool,
    write_output: bool,
    align_bytes: usize,
) -> Result<(Vec<BufferLifetime>, usize, usize, Option<u32>), ScheduleError> {
    let inp_raw = TensorShape::nchw(batch, 1, cur_m, cur_k)
        .ane_padded_bytes(inp_dtype)
        .ok_or(ScheduleError::SizeOverflow("matmul tile input"))?;
    let wt_raw = TensorShape::nchw(1, 1, cur_n, cur_k)
        .ane_padded_bytes(wt_dtype)
        .ok_or(ScheduleError::SizeOverflow("matmul tile weight"))?;
    let out_raw = TensorShape::nchw(batch, 1, cur_m, cur_n)
        .ane_padded_bytes(out_dtype)
        .ok_or(ScheduleError::SizeOverflow("matmul tile output"))?;

    let inp_aligned = checked_align_up(inp_raw, align_bytes)
        .ok_or(ScheduleError::SizeOverflow("matmul tile input aligned"))?;
    let wt_aligned = checked_align_up(wt_raw, align_bytes)
        .ok_or(ScheduleError::SizeOverflow("matmul tile weight aligned"))?;
    let out_aligned = checked_align_up(out_raw, align_bytes)
        .ok_or(ScheduleError::SizeOverflow("matmul tile output aligned"))?;

    let mut lifetimes = vec![
        BufferLifetime {
            buffer_id: 0,
            tensor_id: Some(input_id),
            owner_node: None,
            name: format!("{op_name}_in_tile"),
            kind: BufferKind::GraphInput,
            raw_bytes: inp_raw,
            aligned_bytes: inp_aligned,
            start_step: 0,
            end_step: 0,
            inplace_alias_of: None,
        },
        BufferLifetime {
            buffer_id: 1,
            tensor_id: Some(weight_id),
            owner_node: None,
            name: format!("{op_name}_wt_tile"),
            kind: BufferKind::Weight,
            raw_bytes: wt_raw,
            aligned_bytes: wt_aligned,
            start_step: 0,
            end_step: 0,
            inplace_alias_of: None,
        },
        BufferLifetime {
            buffer_id: 2,
            tensor_id: Some(output_id),
            owner_node: None,
            name: format!("{op_name}_out_tile"),
            kind: BufferKind::GraphOutput,
            raw_bytes: out_raw,
            aligned_bytes: out_aligned,
            start_step: 0,
            end_step: 0,
            inplace_alias_of: None,
        },
    ];

    let mut next_id = 3u32;
    let mut dma_in = inp_raw.saturating_add(wt_raw);

    if let Some(bid) = bias_id
        && let Some(bd) = bias_dtype
    {
        let bias_raw = TensorShape::channel_vec(cur_n)
            .ane_padded_bytes(bd)
            .ok_or(ScheduleError::SizeOverflow("matmul tile bias"))?;
        let bias_aligned = checked_align_up(bias_raw, align_bytes)
            .ok_or(ScheduleError::SizeOverflow("matmul tile bias aligned"))?;
        dma_in = dma_in.saturating_add(bias_raw);
        lifetimes.push(BufferLifetime {
            buffer_id: next_id,
            tensor_id: Some(bid),
            owner_node: None,
            name: format!("{op_name}_bias_tile"),
            kind: BufferKind::Weight,
            raw_bytes: bias_raw,
            aligned_bytes: bias_aligned,
            start_step: 0,
            end_step: 0,
            inplace_alias_of: None,
        });
        next_id += 1;
    }

    let accum_buf_id = if need_accum {
        let acc_raw = batch
            .checked_mul(cur_m)
            .and_then(|v| v.checked_mul(cur_n))
            .and_then(|v| v.checked_mul(4))
            .ok_or(ScheduleError::SizeOverflow("matmul tile accum"))?;
        let acc_aligned = checked_align_up(acc_raw, align_bytes)
            .ok_or(ScheduleError::SizeOverflow("matmul tile accum aligned"))?;
        let id = next_id;
        lifetimes.push(BufferLifetime {
            buffer_id: id,
            tensor_id: None,
            owner_node: Some(node_id),
            name: format!("{op_name}_fp32_accum"),
            kind: BufferKind::OpScratch,
            raw_bytes: acc_raw,
            aligned_bytes: acc_aligned,
            start_step: 0,
            end_step: 0,
            inplace_alias_of: None,
        });
        Some(id)
    } else {
        None
    };

    let dma_out = if write_output { out_raw } else { 0 };
    Ok((lifetimes, dma_in, dma_out, accum_buf_id))
}

#[allow(clippy::too_many_arguments)]
fn emit_slice_tiled_op(
    op_name: &str,
    node_id: NodeId,
    op_idx: usize,
    input_id: TensorId,
    output_id: TensorId,
    total_slices: usize,
    slice_len: usize,
    inp_dtype: DType,
    out_dtype: DType,
    const_params: &[ConstParamSpec],
    sliced_extra: Option<SlicedExtraInput>,
    scratch_per_slice_bytes: usize,
    align_bytes: usize,
    per_tile_budget: usize,
    tiles: &mut Vec<ScheduledTile>,
    total_naive_sum: &mut usize,
    next_tile_index: &mut usize,
) -> Result<(), ScheduleError> {
    let const_aligned_total: usize = const_params
        .iter()
        .try_fold(0usize, |acc, cp| {
            let aligned = checked_align_up(cp.raw_bytes, align_bytes)?;
            acc.checked_add(aligned)
        })
        .ok_or(ScheduleError::SizeOverflow("slice tile const_params"))?;
    let const_raw_total: usize = const_params
        .iter()
        .fold(0usize, |acc, cp| acc.saturating_add(cp.raw_bytes));

    let slice_bytes_for = |slices: usize, dtype: DType| -> Option<usize> {
        let elems = slices.checked_mul(slice_len)?;
        let raw = TensorShape::nchw(1, 1, 1, elems).ane_padded_bytes(dtype)?;
        checked_align_up(raw, align_bytes)
    };

    // Find the largest slice count per tile that fits within `per_tile_budget`.
    let mut tile_slices = total_slices.max(1);
    loop {
        let in_b = slice_bytes_for(tile_slices, inp_dtype)
            .ok_or(ScheduleError::SizeOverflow("slice tile input"))?;
        let out_b = slice_bytes_for(tile_slices, out_dtype)
            .ok_or(ScheduleError::SizeOverflow("slice tile output"))?;
        let extra_b = match sliced_extra {
            Some(ref ex) => slice_bytes_for(tile_slices, ex.dtype)
                .ok_or(ScheduleError::SizeOverflow("slice tile extra input"))?,
            None => 0,
        };
        let scratch_b = if scratch_per_slice_bytes == 0 {
            0
        } else {
            checked_align_up(
                tile_slices.saturating_mul(scratch_per_slice_bytes),
                align_bytes,
            )
            .ok_or(ScheduleError::SizeOverflow("slice tile scratch"))?
        };
        let total = in_b
            .saturating_add(out_b)
            .saturating_add(extra_b)
            .saturating_add(const_aligned_total)
            .saturating_add(scratch_b);
        if total <= per_tile_budget {
            break;
        }
        if tile_slices <= 1 {
            return Err(ScheduleError::SramBudgetExceeded {
                required_bytes: total,
                budget_bytes: per_tile_budget,
                hard_limit_bytes: H14_HARD_SRAM_LIMIT_BYTES,
            });
        }
        tile_slices = shrink_dim(tile_slices);
    }

    let mut s0 = 0usize;
    while s0 < total_slices {
        let cur = (total_slices - s0).min(tile_slices);
        let elems = cur
            .checked_mul(slice_len)
            .ok_or(ScheduleError::SizeOverflow("slice tile elems"))?;
        let in_raw = TensorShape::nchw(1, 1, 1, elems)
            .ane_padded_bytes(inp_dtype)
            .ok_or(ScheduleError::SizeOverflow("slice tile input raw"))?;
        let out_raw = TensorShape::nchw(1, 1, 1, elems)
            .ane_padded_bytes(out_dtype)
            .ok_or(ScheduleError::SizeOverflow("slice tile output raw"))?;
        let scratch_raw = cur.saturating_mul(scratch_per_slice_bytes);

        let mut lifetimes = vec![
            BufferLifetime {
                buffer_id: 0,
                tensor_id: Some(input_id),
                owner_node: None,
                name: format!("{op_name}_in_slice"),
                kind: BufferKind::GraphInput,
                raw_bytes: in_raw,
                aligned_bytes: align_up(in_raw, align_bytes),
                start_step: 0,
                end_step: 0,
                inplace_alias_of: None,
            },
            BufferLifetime {
                buffer_id: 1,
                tensor_id: Some(output_id),
                owner_node: None,
                name: format!("{op_name}_out_slice"),
                kind: BufferKind::GraphOutput,
                raw_bytes: out_raw,
                aligned_bytes: align_up(out_raw, align_bytes),
                start_step: 0,
                end_step: 0,
                inplace_alias_of: None,
            },
        ];

        let mut next_id = 2u32;
        let mut dma_in = in_raw.saturating_add(const_raw_total);

        for cp in const_params {
            lifetimes.push(BufferLifetime {
                buffer_id: next_id,
                tensor_id: Some(cp.tensor_id),
                owner_node: None,
                name: format!("{op_name}_{}", cp.name_suffix),
                kind: cp.kind,
                raw_bytes: cp.raw_bytes,
                aligned_bytes: align_up(cp.raw_bytes, align_bytes),
                start_step: 0,
                end_step: 0,
                inplace_alias_of: None,
            });
            next_id += 1;
        }
        if let Some(ref ex) = sliced_extra {
            let ex_raw = TensorShape::nchw(1, 1, 1, elems)
                .ane_padded_bytes(ex.dtype)
                .ok_or(ScheduleError::SizeOverflow("slice tile extra raw"))?;
            dma_in = dma_in.saturating_add(ex_raw);
            lifetimes.push(BufferLifetime {
                buffer_id: next_id,
                tensor_id: Some(ex.tensor_id),
                owner_node: None,
                name: format!("{op_name}_{}", ex.name_suffix),
                kind: ex.kind,
                raw_bytes: ex_raw,
                aligned_bytes: align_up(ex_raw, align_bytes),
                start_step: 0,
                end_step: 0,
                inplace_alias_of: None,
            });
            next_id += 1;
        }
        if scratch_raw > 0 {
            lifetimes.push(BufferLifetime {
                buffer_id: next_id,
                tensor_id: None,
                owner_node: Some(node_id),
                name: format!("{op_name}_scratch"),
                kind: BufferKind::OpScratch,
                raw_bytes: scratch_raw,
                aligned_bytes: align_up(scratch_raw, align_bytes),
                start_step: 0,
                end_step: 0,
                inplace_alias_of: None,
            });
        }

        let packed = pack_lifetimes(&lifetimes, align_bytes, per_tile_budget)?;
        *total_naive_sum = total_naive_sum.saturating_add(packed.naive_sum_bytes);

        tiles.push(ScheduledTile {
            tile_index: *next_tile_index,
            op_start: op_idx,
            op_end: op_idx + 1,
            m_range: TileRange::new(s0, cur),
            n_range: TileRange::new(0, slice_len),
            k_range: TileRange::new(0, slice_len),
            accumulate_partial: false,
            sram_bank_base_offset: 0,
            peak_sram_bytes: packed.peak_sram_bytes,
            dma_in_bytes: dma_in,
            dma_out_bytes: out_raw,
            sram_allocations: packed.allocations,
        });
        *next_tile_index += 1;
        s0 += cur;
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_depthwise_conv1d_channel_tiles(
    op_name: &str,
    node_id: NodeId,
    op_idx: usize,
    input_id: TensorId,
    weight_id: TensorId,
    bias_id: Option<TensorId>,
    output_id: TensorId,
    inp_shape: TensorShape,
    out_shape: TensorShape,
    kernel_size: usize,
    inp_dtype: DType,
    wt_dtype: DType,
    bias_dtype: Option<DType>,
    out_dtype: DType,
    need_accum: bool,
    align_bytes: usize,
    per_tile_budget: usize,
    tiles: &mut Vec<ScheduledTile>,
    total_naive_sum: &mut usize,
    next_tile_index: &mut usize,
) -> Result<(), ScheduleError> {
    let total_c = inp_shape.c;
    let w_out = out_shape.w;

    let tile_peak_for_c = |cur_c: usize| -> Option<usize> {
        let in_b = TensorShape::nchw(inp_shape.n, cur_c, inp_shape.h, inp_shape.w)
            .ane_padded_bytes(inp_dtype)?;
        let wt_b = TensorShape::nchw(cur_c, 1, 1, kernel_size).ane_padded_bytes(wt_dtype)?;
        let out_b = TensorShape::nchw(out_shape.n, cur_c, out_shape.h, w_out)
            .ane_padded_bytes(out_dtype)?;
        let bias_b = match (bias_id, bias_dtype) {
            (Some(_), Some(bd)) => checked_align_up(
                TensorShape::channel_vec(cur_c).ane_padded_bytes(bd)?,
                align_bytes,
            )?,
            _ => 0,
        };
        let acc_b = if need_accum {
            checked_align_up(
                cur_c.min(64).checked_mul(w_out.min(64))?.checked_mul(4)?,
                align_bytes,
            )?
        } else {
            0
        };
        checked_align_up(in_b, align_bytes)?
            .checked_add(checked_align_up(wt_b, align_bytes)?)?
            .checked_add(checked_align_up(out_b, align_bytes)?)?
            .checked_add(bias_b)?
            .checked_add(acc_b)
    };

    let mut tile_c = total_c.max(1);
    loop {
        if let Some(peak) = tile_peak_for_c(tile_c)
            && peak <= per_tile_budget
        {
            break;
        }
        if tile_c <= 1 {
            let req = tile_peak_for_c(1).unwrap_or(usize::MAX);
            return Err(ScheduleError::SramBudgetExceeded {
                required_bytes: req,
                budget_bytes: per_tile_budget,
                hard_limit_bytes: H14_HARD_SRAM_LIMIT_BYTES,
            });
        }
        tile_c = shrink_dim(tile_c);
    }

    let mut c0 = 0usize;
    while c0 < total_c {
        let cur_c = (total_c - c0).min(tile_c);
        let in_raw = TensorShape::nchw(inp_shape.n, cur_c, inp_shape.h, inp_shape.w)
            .ane_padded_bytes(inp_dtype)
            .ok_or(ScheduleError::SizeOverflow("dwconv1d tile input"))?;
        let wt_raw = TensorShape::nchw(cur_c, 1, 1, kernel_size)
            .ane_padded_bytes(wt_dtype)
            .ok_or(ScheduleError::SizeOverflow("dwconv1d tile weight"))?;
        let out_raw = TensorShape::nchw(out_shape.n, cur_c, out_shape.h, w_out)
            .ane_padded_bytes(out_dtype)
            .ok_or(ScheduleError::SizeOverflow("dwconv1d tile output"))?;

        let mut lifetimes = vec![
            BufferLifetime {
                buffer_id: 0,
                tensor_id: Some(input_id),
                owner_node: None,
                name: format!("{op_name}_in_ctile"),
                kind: BufferKind::GraphInput,
                raw_bytes: in_raw,
                aligned_bytes: align_up(in_raw, align_bytes),
                start_step: 0,
                end_step: 0,
                inplace_alias_of: None,
            },
            BufferLifetime {
                buffer_id: 1,
                tensor_id: Some(weight_id),
                owner_node: None,
                name: format!("{op_name}_wt_ctile"),
                kind: BufferKind::Weight,
                raw_bytes: wt_raw,
                aligned_bytes: align_up(wt_raw, align_bytes),
                start_step: 0,
                end_step: 0,
                inplace_alias_of: None,
            },
            BufferLifetime {
                buffer_id: 2,
                tensor_id: Some(output_id),
                owner_node: None,
                name: format!("{op_name}_out_ctile"),
                kind: BufferKind::GraphOutput,
                raw_bytes: out_raw,
                aligned_bytes: align_up(out_raw, align_bytes),
                start_step: 0,
                end_step: 0,
                inplace_alias_of: None,
            },
        ];

        let mut next_id = 3u32;
        let mut dma_in = in_raw.saturating_add(wt_raw);
        if let Some(bid) = bias_id
            && let Some(bd) = bias_dtype
        {
            let bias_raw = TensorShape::channel_vec(cur_c)
                .ane_padded_bytes(bd)
                .ok_or(ScheduleError::SizeOverflow("dwconv1d tile bias"))?;
            let bias_aligned = checked_align_up(bias_raw, align_bytes)
                .ok_or(ScheduleError::SizeOverflow("dwconv1d tile bias aligned"))?;
            dma_in = dma_in.saturating_add(bias_raw);
            lifetimes.push(BufferLifetime {
                buffer_id: next_id,
                tensor_id: Some(bid),
                owner_node: None,
                name: format!("{op_name}_bias_ctile"),
                kind: BufferKind::Weight,
                raw_bytes: bias_raw,
                aligned_bytes: bias_aligned,
                start_step: 0,
                end_step: 0,
                inplace_alias_of: None,
            });
            next_id += 1;
        }
        if need_accum {
            let acc_raw = cur_c.min(64).saturating_mul(w_out.min(64)).saturating_mul(4);
            lifetimes.push(BufferLifetime {
                buffer_id: next_id,
                tensor_id: None,
                owner_node: Some(node_id),
                name: format!("{op_name}_fp32_accum"),
                kind: BufferKind::OpScratch,
                raw_bytes: acc_raw,
                aligned_bytes: align_up(acc_raw, align_bytes),
                start_step: 0,
                end_step: 0,
                inplace_alias_of: None,
            });
        }

        let packed = pack_lifetimes(&lifetimes, align_bytes, per_tile_budget)?;
        *total_naive_sum = total_naive_sum.saturating_add(packed.naive_sum_bytes);

        tiles.push(ScheduledTile {
            tile_index: *next_tile_index,
            op_start: op_idx,
            op_end: op_idx + 1,
            m_range: TileRange::new(0, w_out),
            n_range: TileRange::new(c0, cur_c),
            k_range: TileRange::new(0, kernel_size),
            accumulate_partial: false,
            sram_bank_base_offset: 0,
            peak_sram_bytes: packed.peak_sram_bytes,
            dma_in_bytes: dma_in,
            dma_out_bytes: out_raw,
            sram_allocations: packed.allocations,
        });
        *next_tile_index += 1;
        c0 += cur_c;
    }

    Ok(())
}

fn shrink_dim_multiple(d: usize, step: usize) -> usize {
    if d <= step {
        return step;
    }
    let half = d / 2;
    let snapped = (half / step) * step;
    if snapped >= step && snapped < d {
        snapped
    } else {
        d - step
    }
}

#[allow(clippy::too_many_arguments)]
fn flash_attention_tile_peak_bytes(
    batch: usize,
    h_g: usize,
    h_kv_g: usize,
    b_r: usize,
    b_c: usize,
    d_head: usize,
    q_dtype: DType,
    kv_dtype: DType,
    out_dtype: DType,
    align_bytes: usize,
) -> Option<usize> {
    let q_bytes = TensorShape::nchw(batch, h_g, b_r, d_head).ane_padded_bytes(q_dtype)?;
    let k_bytes = TensorShape::nchw(batch, h_kv_g, b_c, d_head).ane_padded_bytes(kv_dtype)?;
    let v_bytes = k_bytes;
    let o_bytes = TensorShape::nchw(batch, h_g, b_r, d_head).ane_padded_bytes(out_dtype)?;
    let bh_g = batch.checked_mul(h_g)?;
    let sc = flash_attention_scratch_layout(bh_g, b_r, b_c, d_head)?;

    checked_align_up(q_bytes, align_bytes)?
        .checked_add(checked_align_up(k_bytes, align_bytes)?)?
        .checked_add(checked_align_up(v_bytes, align_bytes)?)?
        .checked_add(checked_align_up(o_bytes, align_bytes)?)?
        .checked_add(checked_align_up(sc.total_bytes, align_bytes)?)
}

#[allow(clippy::too_many_arguments)]
fn find_flash_attention_tile(
    batch: usize,
    h_q: usize,
    h_kv: usize,
    s_q: usize,
    s_kv: usize,
    d_head: usize,
    q_dtype: DType,
    kv_dtype: DType,
    out_dtype: DType,
    align_bytes: usize,
    budget: usize,
) -> Result<(usize, usize, usize), ScheduleError> {
    let gqa_ratio = h_q / h_kv;
    // Roofline-optimal defaults (B_r=256, B_c=128) hide 100% of K/V DMA behind FP16 MAC compute
    // on Apple M2 H14G (B_r * gqa_ratio >= 158) while keeping Whisper-v3-turbo at ~5.66 MiB/bank.
    let mut kv_h_tiles = h_kv;
    let mut b_r = s_q.clamp(1, 256);
    let mut b_c = s_kv.clamp(1, 128);

    for _ in 0..96 {
        let h_g = kv_h_tiles.saturating_mul(gqa_ratio);
        if let Some(peak) = flash_attention_tile_peak_bytes(
            batch, h_g, kv_h_tiles, b_r, b_c, d_head, q_dtype, kv_dtype, out_dtype, align_bytes,
        ) && peak <= budget
        {
            return Ok((h_g, b_r, b_c));
        }

        // Prefer shrinking B_c first (cuts S_tile linearly while preserving Q_tile reuse),
        // then B_r, then head-group count kv_h_tiles.
        if b_c > 16 && b_c >= b_r / 2 {
            b_c = shrink_dim(b_c);
        } else if b_r > 16 {
            b_r = shrink_dim(b_r);
        } else if kv_h_tiles > 1 {
            kv_h_tiles = shrink_dim(kv_h_tiles);
        } else if b_c > 1 && b_c >= b_r {
            b_c = shrink_dim(b_c);
        } else if b_r > 1 {
            b_r = shrink_dim(b_r);
        } else if b_c > 1 {
            b_c = shrink_dim(b_c);
        } else {
            break;
        }
    }

    let min_req = flash_attention_tile_peak_bytes(
        batch,
        gqa_ratio,
        1,
        1,
        1,
        d_head,
        q_dtype,
        kv_dtype,
        out_dtype,
        align_bytes,
    )
    .unwrap_or(usize::MAX);
    Err(ScheduleError::SramBudgetExceeded {
        required_bytes: min_req,
        budget_bytes: budget,
        hard_limit_bytes: H14_HARD_SRAM_LIMIT_BYTES,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_flash_attention_tile_lifetimes(
    op_name: &str,
    node_id: NodeId,
    q_id: TensorId,
    k_id: TensorId,
    v_id: TensorId,
    out_id: TensorId,
    batch: usize,
    cur_hg: usize,
    cur_hkv: usize,
    cur_br: usize,
    cur_bc: usize,
    tile_bc: usize,
    d_head: usize,
    q_dtype: DType,
    kv_dtype: DType,
    out_dtype: DType,
    k_kind: BufferKind,
    v_kind: BufferKind,
    is_first_kv: bool,
    is_last_kv: bool,
    align_bytes: usize,
) -> Result<(Vec<BufferLifetime>, usize, usize, u32), ScheduleError> {
    let q_raw = TensorShape::nchw(batch, cur_hg, cur_br, d_head)
        .ane_padded_bytes(q_dtype)
        .ok_or(ScheduleError::SizeOverflow("flash_attn q_tile"))?;
    let k_raw = TensorShape::nchw(batch, cur_hkv, cur_bc, d_head)
        .ane_padded_bytes(kv_dtype)
        .ok_or(ScheduleError::SizeOverflow("flash_attn k_tile"))?;
    let v_raw = k_raw;
    let o_raw = TensorShape::nchw(batch, cur_hg, cur_br, d_head)
        .ane_padded_bytes(out_dtype)
        .ok_or(ScheduleError::SizeOverflow("flash_attn o_tile"))?;

    let bh_g = batch
        .checked_mul(cur_hg)
        .ok_or(ScheduleError::SizeOverflow("flash_attn bh_g"))?;
    // Size scratch using constant `tile_bc` across all KV tiles of `(q0, h0)` so
    // `O_acc | m_i | l_i | S_tile` never shifts or shrinks on tail KV tiles.
    let sc_layout = flash_attention_scratch_layout(bh_g, cur_br, tile_bc, d_head)
        .ok_or(ScheduleError::SizeOverflow("flash_attn scratch"))?;
    let sc_raw = sc_layout.total_bytes;

    let q_aligned = checked_align_up(q_raw, align_bytes)
        .ok_or(ScheduleError::SizeOverflow("flash_attn q_tile aligned"))?;
    let k_aligned = checked_align_up(k_raw, align_bytes)
        .ok_or(ScheduleError::SizeOverflow("flash_attn k_tile aligned"))?;
    let v_aligned = checked_align_up(v_raw, align_bytes)
        .ok_or(ScheduleError::SizeOverflow("flash_attn v_tile aligned"))?;
    let o_aligned = checked_align_up(o_raw, align_bytes)
        .ok_or(ScheduleError::SizeOverflow("flash_attn o_tile aligned"))?;
    let sc_aligned = checked_align_up(sc_raw, align_bytes)
        .ok_or(ScheduleError::SizeOverflow("flash_attn scratch aligned"))?;

    let lifetimes = vec![
        BufferLifetime {
            buffer_id: 0,
            tensor_id: Some(q_id),
            owner_node: None,
            name: format!("{op_name}_q_tile"),
            kind: BufferKind::GraphInput,
            raw_bytes: q_raw,
            aligned_bytes: q_aligned,
            start_step: 0,
            end_step: 0,
            inplace_alias_of: None,
        },
        BufferLifetime {
            buffer_id: 1,
            tensor_id: Some(k_id),
            owner_node: None,
            name: format!("{op_name}_k_tile"),
            kind: k_kind,
            raw_bytes: k_raw,
            aligned_bytes: k_aligned,
            start_step: 0,
            end_step: 0,
            inplace_alias_of: None,
        },
        BufferLifetime {
            buffer_id: 2,
            tensor_id: Some(out_id),
            owner_node: None,
            name: format!("{op_name}_o_tile"),
            kind: BufferKind::GraphOutput,
            raw_bytes: o_raw,
            aligned_bytes: o_aligned,
            start_step: 0,
            end_step: 0,
            inplace_alias_of: None,
        },
        BufferLifetime {
            buffer_id: 3,
            tensor_id: Some(v_id),
            owner_node: None,
            name: format!("{op_name}_v_tile"),
            kind: v_kind,
            raw_bytes: v_raw,
            aligned_bytes: v_aligned,
            start_step: 0,
            end_step: 0,
            inplace_alias_of: None,
        },
        BufferLifetime {
            buffer_id: 4,
            tensor_id: None,
            owner_node: Some(node_id),
            name: format!("{op_name}_flash_scratch"),
            kind: BufferKind::OpScratch,
            raw_bytes: sc_raw,
            aligned_bytes: sc_aligned,
            start_step: 0,
            end_step: 0,
            inplace_alias_of: None,
        },
    ];

    let dma_in = if is_first_kv {
        q_raw.saturating_add(k_raw).saturating_add(v_raw)
    } else {
        k_raw.saturating_add(v_raw)
    };
    let dma_out = if is_last_kv { o_raw } else { 0 };
    Ok((lifetimes, dma_in, dma_out, 4))
}

#[allow(clippy::too_many_arguments)]
fn quantized_matmul_tile_peak_bytes(
    batch: usize,
    tm: usize,
    tn: usize,
    tk: usize,
    group_size: QuantGroupSize,
    total_k: usize,
    inp_dtype: DType,
    wt_dtype: DType,
    sz_dtype: DType,
    sz_planes: usize,
    out_dtype: DType,
    align_bytes: usize,
) -> Option<usize> {
    let inp_bytes = TensorShape::nchw(batch, 1, tm, tk).ane_padded_bytes(inp_dtype)?;
    let wt_bytes = TensorShape::nchw(1, 1, tn, tk).ane_padded_bytes(wt_dtype)?;
    let k_groups = match group_size {
        QuantGroupSize::PerChannel => 1,
        _ => tk / group_size.resolve(total_k).max(1),
    };
    let sz_bytes = TensorShape::nchw(1, k_groups.max(1), sz_planes, tn).ane_padded_bytes(sz_dtype)?;
    let out_bytes = TensorShape::nchw(batch, 1, tm, tn).ane_padded_bytes(out_dtype)?;
    let accum_bytes =
        checked_align_up(batch.checked_mul(tm)?.checked_mul(tn)?.checked_mul(4)?, align_bytes)?;

    checked_align_up(inp_bytes, align_bytes)?
        .checked_add(checked_align_up(wt_bytes, align_bytes)?)?
        .checked_add(checked_align_up(sz_bytes, align_bytes)?)?
        .checked_add(checked_align_up(out_bytes, align_bytes)?)?
        .checked_add(accum_bytes)
}

#[allow(clippy::too_many_arguments)]
fn find_quantized_matmul_3d_tile(
    batch: usize,
    total_m: usize,
    total_n: usize,
    total_k: usize,
    group_size: QuantGroupSize,
    inp_dtype: DType,
    wt_dtype: DType,
    sz_dtype: DType,
    sz_planes: usize,
    out_dtype: DType,
    align_bytes: usize,
    budget: usize,
) -> Result<(usize, usize, usize), ScheduleError> {
    let k_step = match group_size {
        QuantGroupSize::PerChannel => 2,
        _ => group_size.resolve(total_k),
    };
    let mut tm = total_m;
    let mut tn = total_n;
    let mut tk = total_k;

    for _ in 0..96 {
        if let Some(peak) = quantized_matmul_tile_peak_bytes(
            batch, tm, tn, tk, group_size, total_k, inp_dtype, wt_dtype, sz_dtype, sz_planes,
            out_dtype, align_bytes,
        ) && peak <= budget
        {
            return Ok((tm, tn, tk));
        }
        if tk >= tm && tk >= tn && tk > k_step {
            tk = shrink_dim_multiple(tk, k_step);
        } else if tn >= tm && tn > 1 {
            tn = shrink_dim(tn);
        } else if tm > 1 {
            tm = shrink_dim(tm);
        } else if tk > k_step {
            tk = shrink_dim_multiple(tk, k_step);
        } else {
            break;
        }
    }

    let min_req = quantized_matmul_tile_peak_bytes(
        batch,
        1,
        1,
        k_step,
        group_size,
        total_k,
        inp_dtype,
        wt_dtype,
        sz_dtype,
        sz_planes,
        out_dtype,
        align_bytes,
    )
    .unwrap_or(usize::MAX);
    Err(ScheduleError::SramBudgetExceeded {
        required_bytes: min_req,
        budget_bytes: budget,
        hard_limit_bytes: H14_HARD_SRAM_LIMIT_BYTES,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_quantized_matmul_tile_lifetimes(
    op_name: &str,
    node_id: NodeId,
    input_id: TensorId,
    weight_q4_id: TensorId,
    scale_zero_id: TensorId,
    output_id: TensorId,
    batch: usize,
    cur_m: usize,
    cur_n: usize,
    cur_k: usize,
    group_size: QuantGroupSize,
    total_k: usize,
    inp_dtype: DType,
    wt_dtype: DType,
    sz_dtype: DType,
    sz_planes: usize,
    out_dtype: DType,
    write_output: bool,
    align_bytes: usize,
) -> Result<(Vec<BufferLifetime>, usize, usize, u32), ScheduleError> {
    let k_groups = match group_size {
        QuantGroupSize::PerChannel => 1,
        _ => cur_k / group_size.resolve(total_k).max(1),
    };
    let inp_raw = TensorShape::nchw(batch, 1, cur_m, cur_k)
        .ane_padded_bytes(inp_dtype)
        .ok_or(ScheduleError::SizeOverflow("qmm tile input"))?;
    let wt_raw = TensorShape::nchw(1, 1, cur_n, cur_k)
        .ane_padded_bytes(wt_dtype)
        .ok_or(ScheduleError::SizeOverflow("qmm tile weight_q4"))?;
    let sz_raw = TensorShape::nchw(1, k_groups.max(1), sz_planes, cur_n)
        .ane_padded_bytes(sz_dtype)
        .ok_or(ScheduleError::SizeOverflow("qmm tile scale_zero"))?;
    let out_raw = TensorShape::nchw(batch, 1, cur_m, cur_n)
        .ane_padded_bytes(out_dtype)
        .ok_or(ScheduleError::SizeOverflow("qmm tile output"))?;
    let acc_raw = batch
        .checked_mul(cur_m)
        .and_then(|v| v.checked_mul(cur_n))
        .and_then(|v| v.checked_mul(4))
        .ok_or(ScheduleError::SizeOverflow("qmm tile fp32_accum"))?;

    let inp_aligned = checked_align_up(inp_raw, align_bytes)
        .ok_or(ScheduleError::SizeOverflow("qmm tile input aligned"))?;
    let wt_aligned = checked_align_up(wt_raw, align_bytes)
        .ok_or(ScheduleError::SizeOverflow("qmm tile weight_q4 aligned"))?;
    let sz_aligned = checked_align_up(sz_raw, align_bytes)
        .ok_or(ScheduleError::SizeOverflow("qmm tile scale_zero aligned"))?;
    let out_aligned = checked_align_up(out_raw, align_bytes)
        .ok_or(ScheduleError::SizeOverflow("qmm tile output aligned"))?;
    let acc_aligned = checked_align_up(acc_raw, align_bytes)
        .ok_or(ScheduleError::SizeOverflow("qmm tile accum aligned"))?;

    let lifetimes = vec![
        BufferLifetime {
            buffer_id: 0,
            tensor_id: Some(input_id),
            owner_node: None,
            name: format!("{op_name}_in_tile"),
            kind: BufferKind::GraphInput,
            raw_bytes: inp_raw,
            aligned_bytes: inp_aligned,
            start_step: 0,
            end_step: 0,
            inplace_alias_of: None,
        },
        BufferLifetime {
            buffer_id: 1,
            tensor_id: Some(weight_q4_id),
            owner_node: None,
            name: format!("{op_name}_wt_q4_tile"),
            kind: BufferKind::Weight,
            raw_bytes: wt_raw,
            aligned_bytes: wt_aligned,
            start_step: 0,
            end_step: 0,
            inplace_alias_of: None,
        },
        BufferLifetime {
            buffer_id: 2,
            tensor_id: Some(output_id),
            owner_node: None,
            name: format!("{op_name}_out_tile"),
            kind: BufferKind::GraphOutput,
            raw_bytes: out_raw,
            aligned_bytes: out_aligned,
            start_step: 0,
            end_step: 0,
            inplace_alias_of: None,
        },
        BufferLifetime {
            buffer_id: 3,
            tensor_id: Some(scale_zero_id),
            owner_node: None,
            name: format!("{op_name}_scale_zero_tile"),
            kind: BufferKind::Weight,
            raw_bytes: sz_raw,
            aligned_bytes: sz_aligned,
            start_step: 0,
            end_step: 0,
            inplace_alias_of: None,
        },
        BufferLifetime {
            buffer_id: 4,
            tensor_id: None,
            owner_node: Some(node_id),
            name: format!("{op_name}_fp32_accum"),
            kind: BufferKind::OpScratch,
            raw_bytes: acc_raw,
            aligned_bytes: acc_aligned,
            start_step: 0,
            end_step: 0,
            inplace_alias_of: None,
        },
    ];

    let dma_in = inp_raw.saturating_add(wt_raw).saturating_add(sz_raw);
    let dma_out = if write_output { out_raw } else { 0 };
    Ok((lifetimes, dma_in, dma_out, 4))
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::h14_ir::{
        ActivationApprox, ActivationKind, H14GraphBuilder, build_stencil_ane_five_op_block,
    };

    #[test]
    fn five_op_stencil_block_fits_single_island_within_32mib_with_buffer_reuse_and_zero_vram() {
        let graph = build_stencil_ane_five_op_block(
            256,
            512,
            2048,
            ActivationKind::GeluTanh,
            ActivationApprox::AneLut256,
        )
        .expect("build 5-op block");

        let cfg = SchedulerConfig::m2_h14_safe();
        let sched = schedule_graph(&graph, &cfg).expect("schedule 5-op block");

        assert!(sched.fits_within_32mib_zero_vram());
        assert_eq!(sched.report.agx_gpu_vram_bytes, 0);
        assert_eq!(sched.report.gpu_mem_limit_pct, 0);
        assert!(!sched.report.is_tiled);
        assert_eq!(sched.report.tile_count, 1);
        assert!(sched.report.peak_sram_bytes <= H14_DEFAULT_SRAM_BUDGET_BYTES);
        assert!(sched.report.peak_sram_bytes <= H14_HARD_SRAM_LIMIT_BYTES);

        // Static lifetime reuse + in-place aliasing must beat naive sum significantly!
        assert!(
            sched.report.sram_reuse_ratio > 1.25,
            "expected >1.25x SRAM reuse, got {:.2}x (peak={}, naive={})",
            sched.report.sram_reuse_ratio,
            sched.report.peak_sram_bytes,
            sched.report.naive_sum_bytes
        );

        // Exec IO descriptors must validate cleanly against ane_abi::DrmAneExecIo.
        let io = sched.to_exec_io_descriptors(10).expect("exec io descriptors");
        assert_eq!(io.len(), 2); // 1 graph input + 1 graph output
        assert_eq!(io[0].buf_type, ANE_BUF_TYPE_INPUT);
        assert_eq!(io[1].buf_type, ANE_BUF_TYPE_OUTPUT);
        for entry in &io {
            assert_eq!(entry.validate(), Ok(()));
            assert_eq!(entry.size as usize % M2_PAGE_SIZE, 0);
        }
    }

    #[test]
    fn deep_activation_chain_demonstrates_dead_buffer_reclamation_and_inplace_aliasing() {
        let mut b = H14GraphBuilder::new("deep_activation_chain");
        let x = b
            .input("x", TensorShape::seq_channels(1, 256, 1024), DType::Fp16)
            .unwrap();
        let mut cur = x;
        for i in 0..8 {
            cur = b
                .silu(
                    format!("silu_{i}"),
                    cur,
                    ActivationApprox::ExactFp32,
                    DType::Fp16,
                )
                .unwrap();
        }
        b.mark_output(cur).unwrap();
        let graph = b.build().unwrap();

        // Each tensor is 256 * 1024 * 2 B = 512 KiB. Naive sum for 9 tensors = 4.5 MiB.
        // With lifetime reuse + in-place aliasing: peak should be <= 1.0 MiB (input + 1 active)!
        let sched = schedule_graph(&graph, &SchedulerConfig::m2_h14_safe()).unwrap();
        assert!(sched.fits_within_32mib_zero_vram());
        assert_eq!(sched.report.agx_gpu_vram_bytes, 0);
        assert!(
            sched.report.peak_sram_bytes <= 1024 * 1024,
            "expected <= 1 MiB peak via in-place reuse, got {} B",
            sched.report.peak_sram_bytes
        );
        assert!(
            sched.report.sram_reuse_ratio >= 4.0,
            "expected >= 4.0x reuse ratio, got {:.2}x",
            sched.report.sram_reuse_ratio
        );
    }

    #[test]
    fn oversized_sequence_automatically_tiles_spatially_within_budget_and_zero_vram() {
        // S=4096, C=512, FFN=2048: single FFN activation is 16 MiB, so untiled exceeds 16 MiB/30 MiB
        // under a tight 8 MiB SRAM budget; Strategy 1 fused spatial tiling must keep all ops fused!
        let graph = build_stencil_ane_five_op_block(
            4096,
            512,
            1024,
            ActivationKind::Silu,
            ActivationApprox::ExactFp32,
        )
        .unwrap();

        let cfg = SchedulerConfig::with_sram_budget(8 * 1024 * 1024);
        let sched = schedule_graph(&graph, &cfg).expect("fused spatial tiling");

        assert!(sched.fits_within_32mib_zero_vram());
        assert!(sched.report.is_tiled);
        assert!(sched.report.tile_count > 1);
        assert!(sched.report.peak_sram_bytes <= 8 * 1024 * 1024);
        assert_eq!(sched.report.agx_gpu_vram_bytes, 0);

        // Verify spatial tiles partition [0..4096) completely with zero gaps.
        let mut covered = 0usize;
        for t in &sched.tiles {
            assert_eq!(t.op_start, 0);
            assert_eq!(t.op_end, graph.nodes.len());
            assert_eq!(t.m_range.start, covered);
            assert!(t.peak_sram_bytes <= 8 * 1024 * 1024);
            covered = t.m_range.end();
        }
        assert_eq!(covered, 4096);
    }

    #[test]
    fn huge_matmul_weight_exceeding_32mib_uses_3d_mnk_tiling_under_32mib_limit() {
        // 4096 x 4096 FP16 weight = 32 MiB by itself; plus 1024 x 4096 input (8 MiB)
        // and output (8 MiB) = 48 MiB untiled! Strategy 2 3D (M, N, K) tiling MUST bring
        // peak SRAM strictly <= 30 MiB with K-accumulation and 0 B AGX GPU VRAM.
        let mut b = H14GraphBuilder::new("huge_4096_matmul");
        let x = b
            .input("x", TensorShape::matrix2d(1024, 4096), DType::Fp16)
            .unwrap();
        let w = b
            .weight("w", TensorShape::matrix2d(4096, 4096), DType::Fp16, None)
            .unwrap();
        let y = b
            .matmul("gemm", x, w, None, true, 1.0, DType::Fp16)
            .unwrap();
        b.mark_output(y).unwrap();
        let graph = b.build().unwrap();

        let cfg = SchedulerConfig::m2_h14_safe(); // 30 MiB cap
        let sched = schedule_graph(&graph, &cfg).expect("3D MNK tiling");

        assert!(sched.fits_within_32mib_zero_vram());
        assert!(sched.report.is_tiled);
        assert!(sched.report.tile_count >= 2);
        assert!(sched.report.peak_sram_bytes <= H14_DEFAULT_SRAM_BUDGET_BYTES);
        assert!(sched.report.peak_sram_bytes <= H14_HARD_SRAM_LIMIT_BYTES);
        assert_eq!(sched.report.agx_gpu_vram_bytes, 0);
        assert!(
            sched.tiles.iter().any(|t| t.accumulate_partial)
                || sched.tiles.iter().any(|t| t.n_range.len < 4096)
        );
    }

    #[test]
    fn double_buffered_pingpong_keeps_combined_dual_banks_within_32mib() {
        let graph = build_stencil_ane_five_op_block(
            2048,
            512,
            1024,
            ActivationKind::GeluExact,
            ActivationApprox::ExactFp32,
        )
        .unwrap();

        let mut cfg = SchedulerConfig::m2_h14_full_32mib();
        cfg.double_buffer_pingpong = true;
        let sched = schedule_graph(&graph, &cfg).expect("double-buffered pingpong schedule");

        assert!(sched.fits_within_32mib_zero_vram());
        assert!(sched.report.peak_sram_bytes <= H14_HARD_SRAM_LIMIT_BYTES);
        for t in &sched.tiles {
            assert!(t.peak_sram_bytes <= H14_HARD_SRAM_LIMIT_BYTES / 2);
        }
    }

    #[test]
    fn rejects_exceeding_budget_when_tiling_disabled_and_rejects_over_32mib_config() {
        // Config > 32 MiB must be rejected unconditionally.
        let bad_cfg = SchedulerConfig::with_sram_budget(H14_HARD_SRAM_LIMIT_BYTES + 64);
        assert!(matches!(
            bad_cfg.validate(),
            Err(ScheduleError::InvalidConfig(_))
        ));

        // Oversized graph with allow_tiling = false must return SramBudgetExceeded.
        let graph = build_stencil_ane_five_op_block(
            1024,
            512,
            2048,
            ActivationKind::GeluTanh,
            ActivationApprox::PolyTanh,
        )
        .unwrap();
        let mut strict_cfg = SchedulerConfig::with_sram_budget(256 * 1024);
        strict_cfg.allow_tiling = false;
        assert!(matches!(
            schedule_graph(&graph, &strict_cfg),
            Err(ScheduleError::SramBudgetExceeded { .. })
        ));
    }

    #[test]
    fn pairwise_verifier_catches_corrupted_overlapping_sram_allocations() {
        let allocs = vec![
            SramAllocation {
                buffer_id: 0,
                tensor_id: Some(TensorId(0)),
                owner_node: None,
                name: "a".to_string(),
                kind: BufferKind::Activation,
                sram_offset: 0,
                raw_bytes: 256,
                aligned_bytes: 256,
                start_step: 0,
                end_step: 2,
                physical_slot_id: 0,
                aliased_from: None,
            },
            SramAllocation {
                buffer_id: 1,
                tensor_id: Some(TensorId(1)),
                owner_node: None,
                name: "b".to_string(),
                kind: BufferKind::Activation,
                sram_offset: 128, // overlaps [0..256) while both live at step 1..=2!
                raw_bytes: 256,
                aligned_bytes: 256,
                start_step: 1,
                end_step: 3,
                physical_slot_id: 1,
                aliased_from: None,
            },
        ];
        assert!(matches!(
            verify_sram_allocations(&allocs, 512, 64),
            Err(ScheduleError::OverlapDetected {
                buf_a: 0,
                buf_b: 1,
                ..
            })
        ));
    }

    #[test]
    fn generic_weight_binds_step_queries_and_nonzero_vram_rejection() {
        let graph = build_stencil_ane_five_op_block(
            64,
            128,
            256,
            ActivationKind::GeluExact,
            ActivationApprox::ExactFp32,
        )
        .unwrap();
        let mut sched = schedule_graph(&graph, &SchedulerConfig::m2_h14_safe()).unwrap();

        // Generic weight binds match ane_abi::DrmAneGenericBind invariants (6 weight tensors).
        let weight_binds = sched.to_generic_weight_binds(100).unwrap();
        assert_eq!(weight_binds.len(), 6);
        for bind in &weight_binds {
            assert_eq!(bind.validate(), Ok(()));
            assert_eq!(bind.buf_type, ANE_BUF_TYPE_WEIGHT);
            assert_eq!(bind.size as usize % M2_PAGE_SIZE, 0);
        }

        // LayerNorm node (NodeId(0)) has an OpScratch allocation and live tensors at step 0.
        assert!(sched.scratch_for_node(NodeId(0)).is_some());
        assert!(!sched.sram_allocations_live_at_step(0).is_empty());
        assert!(sched.allocation_for_tensor(graph.inputs[0]).is_some());
        assert!(sched.allocation_for_tensor(graph.outputs[0]).is_some());

        // Tampering AGX VRAM > 0 must immediately fail verify_invariants!
        sched.report.agx_gpu_vram_bytes = 4096;
        assert!(!sched.fits_within_32mib_zero_vram());
        assert!(matches!(
            sched.verify_invariants(),
            Err(ScheduleError::NonZeroAgxVram {
                requested_bytes: 4096
            })
        ));
    }

    #[test]
    fn verify_invariants_and_sram_allocations_catch_gaps_empty_tiles_and_inverted_lifetimes() {
        let graph = build_stencil_ane_five_op_block(
            16,
            32,
            64,
            ActivationKind::Relu,
            ActivationApprox::ExactFp32,
        )
        .unwrap();
        let valid = schedule_graph(&graph, &SchedulerConfig::m2_h14_safe()).unwrap();

        // 1. Empty tiles rejected.
        let mut empty_tiles = valid.clone();
        empty_tiles.tiles.clear();
        assert!(matches!(
            empty_tiles.verify_invariants(),
            Err(ScheduleError::InvalidConfig(_))
        ));

        // 2. Under-reported report.peak_sram_bytes rejected.
        let mut under_peak = valid.clone();
        under_peak.report.peak_sram_bytes = under_peak.tiles[0].peak_sram_bytes.saturating_sub(64);
        assert!(matches!(
            under_peak.verify_invariants(),
            Err(ScheduleError::SramBudgetExceeded { .. })
        ));

        // 3. Corrupted top-level `self.allocations` overlap caught even when `tiles` untouched.
        let mut bad_top = valid.clone();
        if bad_top.allocations.len() >= 2 {
            let off0 = bad_top.allocations[0].sram_offset;
            bad_top.allocations[1].sram_offset = off0;
            bad_top.allocations[1].start_step = bad_top.allocations[0].start_step;
            bad_top.allocations[1].end_step = bad_top.allocations[0].end_step;
            bad_top.allocations[1].physical_slot_id =
                bad_top.allocations[0].physical_slot_id.wrapping_add(77);
            bad_top.allocations[1].aliased_from = None;
            assert!(bad_top.verify_invariants().is_err());
        }

        // 4. Inverted lifetime (start_step > end_step), zero aligned_bytes, aligned < raw, overflow.
        let base_alloc = SramAllocation {
            buffer_id: 0,
            tensor_id: Some(TensorId(0)),
            owner_node: None,
            name: "a".to_string(),
            kind: BufferKind::Activation,
            sram_offset: 0,
            raw_bytes: 128,
            aligned_bytes: 128,
            start_step: 0,
            end_step: 1,
            physical_slot_id: 0,
            aliased_from: None,
        };
        let mut inverted = base_alloc.clone();
        inverted.start_step = 3;
        inverted.end_step = 1;
        assert!(verify_sram_allocations(&[inverted], 512, 64).is_err());

        let mut zero_len = base_alloc.clone();
        zero_len.raw_bytes = 0;
        zero_len.aligned_bytes = 0;
        assert!(verify_sram_allocations(&[zero_len], 512, 64).is_err());

        let mut too_small = base_alloc.clone();
        too_small.raw_bytes = 256;
        too_small.aligned_bytes = 128;
        assert!(verify_sram_allocations(&[too_small], 512, 64).is_err());

        let mut wrap = base_alloc;
        wrap.sram_offset = usize::MAX & !63usize;
        wrap.aligned_bytes = 128;
        assert!(matches!(
            verify_sram_allocations(&[wrap], H14_HARD_SRAM_LIMIT_BYTES, 64),
            Err(ScheduleError::SizeOverflow(_))
        ));
    }

    #[test]
    fn strategy1_falls_back_to_per_op_3d_on_positional_weight_residual_add() {
        // Positional bias [1, 32, 1, 64] has MemoryRole::Weight and dim(W) = 64 > 1.
        // Under a tight SRAM budget, Strategy 1 must NOT abort with ShapeMismatch;
        // schedule_graph must fall back cleanly to Strategy 2 (PerOp3d) with explicit rhs tensor_id.
        let mut b = H14GraphBuilder::new("pos_bias_add");
        let x = b
            .input("x", TensorShape::seq_channels(1, 32, 64), DType::Fp16)
            .unwrap();
        let pos_bias = b
            .weight("pos_bias", TensorShape::seq_channels(1, 32, 64), DType::Fp16, None)
            .unwrap();
        let y = b
            .residual_add("add_pos", x, pos_bias, 1.0, 1.0, false, DType::Fp16)
            .unwrap();
        b.mark_output(y).unwrap();
        let g = b.build().unwrap();

        let sched = schedule_graph(&g, &SchedulerConfig::with_sram_budget(2048))
            .expect("must fall back cleanly to PerOp3d");
        assert_eq!(sched.strategy, TileStrategy::PerOp3d);
        assert!(sched.tiles.len() >= 2);
        for t in &sched.tiles {
            let lhs_a = t.sram_allocations.iter().find(|a| a.tensor_id == Some(x)).unwrap();
            let rhs_a = t
                .sram_allocations
                .iter()
                .find(|a| a.tensor_id == Some(pos_bias))
                .unwrap();
            assert_ne!(lhs_a.sram_offset, rhs_a.sram_offset);
            // dma_in_bytes must include BOTH lhs and rhs bytes.
            assert!(t.dma_in_bytes >= lhs_a.raw_bytes + rhs_a.raw_bytes);
        }
    }

    #[test]
    fn k_split_accum_pinned_across_tail_and_mixed_dtype_bias_layernorm_sized_exactly() {
        // 1. K-split MatMul with K=100 (splits 48+48+4, forcing tail cur_k < tk) + Fp32 bias
        // on Int8 activations. Weight alone is 64 * 128 = 8192 B > 4096 B so Strategy 1 cannot fit,
        // forcing Strategy 2 (PerOp3d) with cur_n=32 where Fp32 bias needs 128 B (> 64 B for Int8).
        let mut b = H14GraphBuilder::new("mixed_ksplit_mm");
        let x = b
            .input("x", TensorShape::matrix2d(4, 100), DType::Int8)
            .unwrap();
        let w = b
            .weight("w", TensorShape::matrix2d(64, 100), DType::Int8, None)
            .unwrap();
        let bias = b
            .weight("bias_f32", TensorShape::channel_vec(64), DType::Fp32, None)
            .unwrap();
        let y = b
            .matmul("mm", x, w, Some(bias), true, 1.0, DType::Int8)
            .unwrap();
        b.mark_output(y).unwrap();
        let g = b.build().unwrap();

        let mut sched = schedule_graph(&g, &SchedulerConfig::with_sram_budget(4096))
            .expect("schedule mixed K-split matmul");
        assert_eq!(sched.strategy, TileStrategy::PerOp3d);
        assert!(sched.tiles.iter().any(|t| t.accumulate_partial));

        // Verify fp32_accum stays pinned at offset 0 on every K-tile and Fp32 bias slot == 128 B.
        for t in &sched.tiles {
            let acc = t
                .sram_allocations
                .iter()
                .find(|a| a.kind == BufferKind::OpScratch)
                .expect("persistent accum present");
            assert_eq!(acc.sram_offset, 0);
            if t.k_range.end() == 100 {
                let b_alloc = t
                    .sram_allocations
                    .iter()
                    .find(|a| a.tensor_id == Some(bias))
                    .expect("final K-tile has bias allocation");
                let expected_min = TensorShape::channel_vec(t.n_range.len)
                    .ane_padded_bytes(DType::Fp32)
                    .unwrap();
                assert_eq!(expected_min, 128);
                assert!(b_alloc.aligned_bytes >= expected_min);
            } else {
                assert!(
                    t.sram_allocations.iter().all(|a| a.tensor_id != Some(bias)),
                    "non-last K-tile must not allocate bias"
                );
            }
        }

        // Tampering accumulator offset on a partial K-tile must fail verify_invariants!
        if let Some(partial_tile) = sched.tiles.iter_mut().find(|t| t.accumulate_partial) {
            for a in &mut partial_tile.sram_allocations {
                if a.kind == BufferKind::OpScratch {
                    a.sram_offset = 64;
                } else {
                    a.sram_offset += 1024;
                }
            }
            partial_tile.peak_sram_bytes += 1024;
            assert!(sched.verify_invariants().is_err());
        }

        // 2. Mixed-dtype PerOp3d LayerNorm (Int8 activation + Fp32 gamma & beta).
        // Normalize along W=64 with H=1 so Strategy 1 cannot slice W or H, forcing PerOp3d!
        let mut lb = H14GraphBuilder::new("mixed_ln_per_op");
        let lx = lb
            .input("lx", TensorShape::seq_channels(1, 32, 64), DType::Int8)
            .unwrap();
        let gamma = lb
            .weight("gamma_f32", TensorShape::channel_vec(64), DType::Fp32, None)
            .unwrap();
        let beta = lb
            .weight("beta_f32", TensorShape::channel_vec(64), DType::Fp32, None)
            .unwrap();
        let ly = lb
            .layer_norm("ln", lx, Some(gamma), Some(beta), TensorAxis::W, 1e-5, false, DType::Int8)
            .unwrap();
        lb.mark_output(ly).unwrap();
        let lg = lb.build().unwrap();

        let lsched = schedule_graph(&lg, &SchedulerConfig::with_sram_budget(2048))
            .expect("schedule mixed LayerNorm");
        assert_eq!(lsched.strategy, TileStrategy::PerOp3d);
        let expected_param_bytes = TensorShape::channel_vec(64)
            .ane_padded_bytes(DType::Fp32)
            .unwrap();
        for t in &lsched.tiles {
            let g_alloc = t
                .sram_allocations
                .iter()
                .find(|a| a.tensor_id == Some(gamma))
                .expect("explicit gamma allocation");
            let b_alloc = t
                .sram_allocations
                .iter()
                .find(|a| a.tensor_id == Some(beta))
                .expect("explicit beta allocation");
            assert_ne!(g_alloc.sram_offset, b_alloc.sram_offset);
            assert!(g_alloc.aligned_bytes >= expected_param_bytes);
            assert!(b_alloc.aligned_bytes >= expected_param_bytes);
        }
    }

    #[test]
    fn double_buffered_pingpong_assigns_disjoint_bank_base_offsets() {
        let graph = build_stencil_ane_five_op_block(
            512,
            64,
            128,
            ActivationKind::Silu,
            ActivationApprox::PolyTanh,
        )
        .unwrap();
        let mut cfg = SchedulerConfig::with_sram_budget(128 * 1024);
        cfg.double_buffer_pingpong = true;
        let sched = schedule_graph(&graph, &cfg).unwrap();
        assert!(sched.tiles.len() >= 2);
        let bank1 = cfg.per_tile_sram_budget();
        for (i, t) in sched.tiles.iter().enumerate() {
            let expected = if i % 2 == 1 { bank1 } else { 0 };
            assert_eq!(t.sram_bank_base_offset, expected);
            assert!(t.sram_bank_base_offset + t.peak_sram_bytes <= cfg.sram_budget_bytes);
        }
    }

    #[test]
    fn over_32mib_spatial_probe_shrinks_cleanly_and_hard_sram_verifier_remains_strict() {
        // 1. Untiled activation chain > 64 MiB (32 MiB input + 32 MiB output = 64 MiB):
        //    first Strategy 1 candidate (W/2) is STILL 32 MiB (> 30 MiB budget) and W/2 of a
        //    96 MiB activation pair is 48 MiB (> 32 MiB hard limit), proving Strategy 1 continues
        //    shrinking past >32 MiB intermediate candidates instead of aborting early.
        let mut b = H14GraphBuilder::new("huge_activation_spatial_shrink");
        let x = b
            .input("x", TensorShape::seq_channels(1, 2048, 12288), DType::Fp16) // 48 MiB
            .unwrap();
        let y = b
            .silu("silu", x, ActivationApprox::ExactFp32, DType::Fp16)
            .unwrap();
        b.mark_output(y).unwrap();
        let graph = b.build().unwrap();

        let cfg = SchedulerConfig::m2_h14_safe(); // 30 MiB budget
        let sched = schedule_graph(&graph, &cfg).expect("Strategy 1 shrinks past >32 MiB W/2");
        assert_eq!(sched.strategy, TileStrategy::FusedSpatial(TensorAxis::W));
        assert!(sched.fits_within_32mib_zero_vram());
        assert!(sched.report.peak_sram_bytes <= H14_DEFAULT_SRAM_BUDGET_BYTES);
        assert!(sched.tiles.len() >= 4);

        // 2. With allow_tiling = false, the >32 MiB graph must fail with exact budget_bytes.
        let mut no_tile = cfg;
        no_tile.allow_tiling = false;
        let err = schedule_graph(&graph, &no_tile).expect_err("must reject when tiling disabled");
        assert!(matches!(
            err,
            ScheduleError::SramBudgetExceeded {
                required_bytes,
                budget_bytes,
                hard_limit_bytes: H14_HARD_SRAM_LIMIT_BYTES,
            } if required_bytes > H14_HARD_SRAM_LIMIT_BYTES
                && budget_bytes == H14_DEFAULT_SRAM_BUDGET_BYTES
        ));

        // 3. Direct verify_sram_allocations still strictly rejects >32 MiB allocations.
        let over_32mib = SramAllocation {
            buffer_id: 0,
            tensor_id: Some(TensorId(0)),
            owner_node: None,
            name: "over_32mib".to_string(),
            kind: BufferKind::Activation,
            sram_offset: 0,
            raw_bytes: H14_HARD_SRAM_LIMIT_BYTES + 64,
            aligned_bytes: H14_HARD_SRAM_LIMIT_BYTES + 64,
            start_step: 0,
            end_step: 0,
            physical_slot_id: 0,
            aliased_from: None,
        };
        assert!(matches!(
            verify_sram_allocations(&[over_32mib], H14_HARD_SRAM_LIMIT_BYTES + 64, 64),
            Err(ScheduleError::SramBudgetExceeded {
                hard_limit_bytes: H14_HARD_SRAM_LIMIT_BYTES,
                ..
            })
        ));
    }

    #[test]
    fn self_operand_per_op_3d_matmul_disambiguates_src0_src1_and_widening_inplace_blocked() {
        // 1. Self-operand X @ X^T under 8 KiB budget forces PerOp3d; Src0 and Src1 MUST resolve
        //    to distinct non-overlapping tile buffers via `allocation_for_operand`.
        let mut b = H14GraphBuilder::new("self_matmul_x_xt");
        let x = b
            .input("x", TensorShape::matrix2d(64, 64), DType::Fp16)
            .unwrap();
        let y = b.matmul("x_xt", x, x, None, true, 1.0, DType::Fp16).unwrap();
        b.mark_output(y).unwrap();
        let g = b.build().unwrap();

        let sched = schedule_graph(&g, &SchedulerConfig::with_sram_budget(8192))
            .expect("schedule self-operand X @ X^T");
        assert_eq!(sched.strategy, TileStrategy::PerOp3d);
        assert!(sched.tiles.len() >= 2);
        for t in &sched.tiles {
            let s0 = t
                .allocation_for_operand(sched.strategy, OpOpcode::MatMulConv1x1, OperandSlot::Src0, x)
                .expect("src0 tile alloc");
            let s1 = t
                .allocation_for_operand(sched.strategy, OpOpcode::MatMulConv1x1, OperandSlot::Src1, x)
                .expect("src1 tile alloc");
            let dst = t
                .allocation_for_operand(sched.strategy, OpOpcode::MatMulConv1x1, OperandSlot::Dst, y)
                .expect("dst tile alloc");
            assert_ne!(s0.buffer_id, s1.buffer_id);
            assert_ne!(s0.sram_offset, s1.sram_offset);
            assert_ne!(dst.sram_offset, s0.sram_offset);
            assert_ne!(dst.sram_offset, s1.sram_offset);
        }

        // 2. Mixed-dtype widening Activation ([1,1,1,16] Int8 -> Fp32, both 64 B padded)
        //    MUST NOT grant `inplace_alias_of` (writing Fp32 out[0] would clobber unread Int8 in[1..]).
        let mut wb = H14GraphBuilder::new("mixed_dtype_widening_act");
        let wx = wb
            .input("wx", TensorShape::nchw(1, 1, 1, 16), DType::Int8)
            .unwrap();
        let mid = wb.relu("r0_i8", wx, DType::Int8).unwrap();
        let wide = wb.relu("r1_widen_f32", mid, DType::Fp32).unwrap();
        wb.mark_output(wide).unwrap();
        let wg = wb.build().unwrap();

        let wlifetimes = analyze_lifetimes(&wg, &SchedulerConfig::m2_h14_safe()).unwrap();
        let wide_life = wlifetimes
            .iter()
            .find(|l| l.tensor_id == Some(wide))
            .expect("wide output lifetime");
        assert_eq!(
            wide_life.inplace_alias_of, None,
            "widening Int8 -> Fp32 activation must never alias in-place"
        );

        // 3. Sweep-line verifier MUST reject shifted partial alias overlaps even when
        //    physical_slot_id, aliased_from, and a.end_step == b.start_step match.
        let shifted_alias = vec![
            SramAllocation {
                buffer_id: 0,
                tensor_id: Some(TensorId(0)),
                owner_node: None,
                name: "in_act".to_string(),
                kind: BufferKind::Activation,
                sram_offset: 0,
                raw_bytes: 128,
                aligned_bytes: 128,
                start_step: 0,
                end_step: 1,
                physical_slot_id: 7,
                aliased_from: None,
            },
            SramAllocation {
                buffer_id: 1,
                tensor_id: Some(TensorId(1)),
                owner_node: None,
                name: "shifted_out".to_string(),
                kind: BufferKind::Activation,
                sram_offset: 64, // shifted by +64 B -> partial overlap [64..128)!
                raw_bytes: 128,
                aligned_bytes: 128,
                start_step: 1,
                end_step: 2,
                physical_slot_id: 7,
                aliased_from: Some(0),
            },
        ];
        assert!(matches!(
            verify_sram_allocations(&shifted_alias, 512, 64),
            Err(ScheduleError::OverlapDetected {
                buf_a: 0,
                buf_b: 1,
                ..
            })
        ));
    }

    #[test]
    fn whisper_turbo_flash_attention_schedules_pingpong_within_30mib_and_pins_q_and_scratch() {
        use crate::h14_ir::AttentionMaskKind;

        // Whisper-large-v3-turbo Encoder self-attention: S=1500, H=20, d=64.
        // Materialized attention scores would require 172.12 MiB (>5.3x over 32 MiB SRAM).
        let mut b = H14GraphBuilder::new("whisper_v3_turbo_flash_attn");
        let q = b
            .input("q", TensorShape::nchw(1, 20, 1500, 64), DType::Fp16)
            .unwrap();
        let k = b
            .input("k", TensorShape::nchw(1, 20, 1500, 64), DType::Fp16)
            .unwrap();
        let v = b
            .input("v", TensorShape::nchw(1, 20, 1500, 64), DType::Fp16)
            .unwrap();
        let o = b
            .flash_attention(
                "fa_enc",
                q,
                k,
                v,
                1.0 / 8.0,
                AttentionMaskKind::None,
                0,
                false,
                DType::Fp16,
            )
            .unwrap();
        b.mark_output(o).unwrap();
        let g = b.build().unwrap();

        let mut cfg = SchedulerConfig::m2_h14_safe();
        cfg.double_buffer_pingpong = true;
        let sched = schedule_graph(&g, &cfg).expect("schedule whisper FlashAttention-2");

        assert!(sched.fits_within_32mib_zero_vram());
        assert_eq!(sched.strategy, TileStrategy::PerOp3d);
        assert_eq!(sched.report.agx_gpu_vram_bytes, 0);
        // 6 Q-blocks (B_r=256) x 12 KV-blocks (B_c=128) = 72 tiles!
        assert_eq!(sched.tiles.len(), 72);
        let max_per_bank_peak = sched
            .tiles
            .iter()
            .map(|t| t.peak_sram_bytes)
            .max()
            .unwrap_or(0);
        assert!(
            max_per_bank_peak * 2 <= 12 * 1024 * 1024,
            "dual-bank Whisper-v3-turbo FlashAttn live working set {} B should stay <= 12 MiB (vs 172 MiB naive)",
            max_per_bank_peak * 2
        );
        assert!(
            sched.report.peak_sram_bytes <= H14_DEFAULT_SRAM_BUDGET_BYTES,
            "physical Bank 1 high-water mark {} B must stay <= 30 MiB safe budget",
            sched.report.peak_sram_bytes
        );

        // Verify Bank 0 / Bank 1 alternate cleanly across outer Q-blocks while staying constant
        // across KV-split partial tiles, and both OpScratch + Q_tile stay offset-invariant.
        let bank1_base = cfg.per_tile_sram_budget();
        for q_block in 0..6 {
            let expected_bank = if q_block % 2 == 1 { bank1_base } else { 0 };
            let first = &sched.tiles[q_block * 12];
            assert!(!first.accumulate_partial);
            assert_eq!(first.sram_bank_base_offset, expected_bank);
            let sc0 = first
                .sram_allocations
                .iter()
                .find(|a| a.kind == BufferKind::OpScratch)
                .unwrap();
            let q0 = first
                .sram_allocations
                .iter()
                .find(|a| a.buffer_id == 0)
                .unwrap();
            assert_eq!(sc0.sram_offset, 0);
            assert_eq!(q0.sram_offset, sc0.aligned_bytes);

            for kv_block in 1..12 {
                let t = &sched.tiles[q_block * 12 + kv_block];
                assert!(t.accumulate_partial);
                assert_eq!(t.sram_bank_base_offset, expected_bank);
                let sc = t
                    .sram_allocations
                    .iter()
                    .find(|a| a.kind == BufferKind::OpScratch)
                    .unwrap();
                let qt = t.sram_allocations.iter().find(|a| a.buffer_id == 0).unwrap();
                assert_eq!((sc.sram_offset, sc.aligned_bytes), (sc0.sram_offset, sc0.aligned_bytes));
                assert_eq!((qt.sram_offset, qt.aligned_bytes), (q0.sram_offset, q0.aligned_bytes));
            }
        }
    }

    #[test]
    fn quantized_matmul_w4a16_k_split_preserves_group_alignment_and_3_75x_compression() {
        // Whisper-large-v3-turbo W_ffn_down [1280, 5120] in Int4Sym G=64 vs FP16.
        let mut b = H14GraphBuilder::new("whisper_v3_turbo_w4a16_ffn_down");
        let x = b
            .input("x", TensorShape::matrix2d(1500, 5120), DType::Fp16)
            .unwrap();
        let w_q4 = b
            .weight("w_q4", TensorShape::matrix2d(1280, 5120), DType::Int4Sym, None)
            .unwrap();
        let sz = b
            .weight("sz", TensorShape::nchw(1, 5120 / 64, 1, 1280), DType::Fp16, None)
            .unwrap();
        let y = b
            .quantized_matmul(
                "ffn_down",
                x,
                w_q4,
                sz,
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

        // Check exact 3.75x weight storage compression: FP16 = 13,107,200 B; W4A16 = 3,276,800 + 204,800 = 3,481,600 B.
        let fp16_wt = TensorShape::matrix2d(1280, 5120)
            .ane_padded_bytes(DType::Fp16)
            .unwrap();
        let w4_wt = g.require_tensor(w_q4).unwrap().sram_bytes().unwrap();
        let sz_bytes = g.require_tensor(sz).unwrap().sram_bytes().unwrap();
        assert_eq!(fp16_wt, 13_107_200);
        assert_eq!(w4_wt + sz_bytes, 3_481_600);

        // Under 8 MiB PingPong (4 MiB/bank), 3.32 MiB W4A16 weight fits whole via FusedSpatial(H)
        // (impossible for 12.5 MiB FP16 weights!).
        let mut mid_cfg = SchedulerConfig::with_sram_budget(8 * 1024 * 1024);
        mid_cfg.double_buffer_pingpong = true;
        let mid_sched = schedule_graph(&g, &mid_cfg).expect("schedule W4A16 FusedSpatial");
        assert!(mid_sched.fits_within_32mib_zero_vram());
        assert_eq!(mid_sched.strategy, TileStrategy::FusedSpatial(TensorAxis::H));

        // Under 4 MiB PingPong (2 MiB/bank < 3.32 MiB weight), scheduler falls back to PerOp3d K-split.
        let mut cfg = SchedulerConfig::with_sram_budget(4 * 1024 * 1024);
        cfg.double_buffer_pingpong = true;
        let sched = schedule_graph(&g, &cfg).expect("schedule W4A16 K-split PingPong");
        assert!(sched.fits_within_32mib_zero_vram());
        assert_eq!(sched.strategy, TileStrategy::PerOp3d);
        assert!(sched.tiles.len() >= 4);
        assert!(sched.tiles.iter().any(|t| t.accumulate_partial));

        // Every K-tile must respect exact group_size=64 boundaries and pin fp32_accum at offset 0.
        for t in &sched.tiles {
            assert_eq!(t.k_range.start % 64, 0);
            assert_eq!(t.k_range.len % 64, 0);
            let acc = t
                .sram_allocations
                .iter()
                .find(|a| a.kind == BufferKind::OpScratch)
                .unwrap();
            assert_eq!(acc.sram_offset, 0);
        }
    }
}
