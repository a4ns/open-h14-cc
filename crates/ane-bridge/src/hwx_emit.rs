//! Clean-room Open-H14 (`"H14X"` / `"T41H"`) IR/Task-Descriptor Container Emitter,
//! Verifier & Disassembler for Apple M2 H14G (`T8112`).
//!
//! **Format Boundary (Clean-Room IR Container vs. Apple Proprietary HWX):**
//! This module emits `open-h14-cc`'s open clean-room `"H14X"` container and `128 B`
//! (`32 x u32`) `"T41H"` Task Descriptor (`TD`) wire stream for offline compilation,
//! Z3 `QF_BV` SRAM safety verification, and bit-accurate `32 MiB` SRAM simulation.
//! It is **NOT** Apple's proprietary Mach-O (`MH_MAGIC_64`) HWX firmware binary format
//! (`h14_ane_fw_bia_j4xx.macho`) consumed directly by `ane_t6021.ko`. Live DRM backends
//! reject synthetic `"H14X"` payloads by default unless targeting a compatible shim.
//!
//! Section/bind/IO UAPI descriptors emitted alongside the container conform strictly to
//! the live verified `ane_t6021` Linux 7.3 UAPI ABI structs in [`ane_abi`]:
//!
//! - **ABI V2 (`DRM_ANE_ABI_V2`, H14G `ane_t6021.ko`):** Projects validated `1..=9`
//!   [`DrmAneSection`] descriptors, `0..=64` [`DrmAneGenericBind`] descriptors, `1..=64`
//!   [`DrmAneExecIo`] descriptors, `16 KiB`-aligned [`DrmAneBoInit`], [`DrmAneProgLoad`],
//!   [`DrmAneProcCreate`], and [`DrmAneExec`] request plans with strict zero-padding/flags.
//! - **ABI V3 (`DRM_ANE_ABI_V3`, H16/H17) & V1 (`DRM_ANE_ABI_V1`, H13) layout projections:**
//!   Sections `1..=4` (`Generic`, `Operation`, `Procedure`, `TextProperties`) satisfy
//!   `DRM_ANE_H16_SECTION_MIN (0x28)..=DRM_ANE_H16_SECTION_MAX (0x10000)` and 4-byte alignment
//!   for [`DrmAneH16Section`], while the TD stream satisfies V1 [`DrmAneSubmit`] bounds.
//! - **Bit-exact round-trip & disassembler:** [`decode_hwx`] strictly verifies magic, ABI/chip
//!   contract, header/payload/section/TD IEEE CRC-32 checksums, non-overlapping aligned bounds,
//!   zero reserved/padding bytes, `<= 32 MiB` SRAM, and `0 B` AGX GPU VRAM. [`encode_decoded_hwx`]
//!   reproduces the exact byte stream bit-for-bit, and [`disassemble_hwx`] renders deterministic
//!   human-readable assembly.
//! - **Safety & isolation guardrails:** Zero external crates, `100%` safe Rust (zero `unsafe`),
//!   and NEVER loads, probes, or unblacklists `ane_t6021`.

#![forbid(unsafe_code)]

use core::fmt;
use core::mem::size_of;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use ane_abi::{
    AbiValidationError, DRM_ANE_ABI_V2, DRM_ANE_CHIP_H14, DRM_ANE_CMD_GRAN,
    DRM_ANE_EXEC_PRIORITY_MAX, DRM_ANE_EXEC_PRIORITY_MIN, DRM_ANE_EXEC_TIMEOUT_MAX_MS,
    DRM_ANE_H16_SECTION_GENERIC, DRM_ANE_H16_SECTION_MAX, DRM_ANE_H16_SECTION_MIN,
    DRM_ANE_H16_SECTION_OPERATION, DRM_ANE_H16_SECTION_PROCEDURE,
    DRM_ANE_H16_SECTION_TEXT_PROPERTIES, DRM_ANE_H16_SECTIONS, DRM_ANE_MAX_BINDS,
    DRM_ANE_MAX_SECTIONS, DRM_ANE_TILE_COUNT, DrmAneBoInit, DrmAneExec, DrmAneExecIo,
    DrmAneGenericBind, DrmAneH16Section, DrmAneProcCreate, DrmAneProgLoad, DrmAneSection,
    DrmAneSubmit, H14_DART_FLUSH_MAX_RATIO_PCT, H14_ISLAND_MIN_US, H14_SAFE_BO_TOTAL_MAX_MB,
    H14_SAFE_SRAM_CAP_BYTES, H14_SRAM_BYTES, M2_PAGE_SIZE,
};

use crate::h14_ir::{
    ActivationApprox, ActivationKind, ActivationOp, AttentionMaskKind, DType, DepthwiseConv1dOp,
    EvalPrecision, FlashAttentionOp, H14_CHANNEL_TILE_MIN, H14_SRAM_ALIGN_BYTES, H14Graph,
    H14Node, H14Op, IrError, LayerNormOp, MatMulConv1x1Op, MatMulForm, MemoryRole, MemorySpace,
    NodeId, OpOpcode, QuantGroupSize, QuantizedMatMulOp, ResidualAddOp, SoftmaxOp, TensorAxis,
    TensorDesc, TensorId, TensorShape, align_up, checked_align_up, eval_graph,
    flash_attention_scratch_layout, pack_f32_slice_to_f16_le, pack_f32_slice_to_int4_le,
    unpack_f16_le_to_f32, unpack_int4_le_to_f32,
};
use crate::tile_scheduler::{
    BufferKind, H14_HARD_SRAM_LIMIT_BYTES, OperandSlot, ScheduleError, ScheduledTile,
    SramSpanRecord, TileSchedule, TileStrategy, verify_sram_span_records,
};

// ============================================================================
// Clean-Room Open-H14 ("H14X" / "T41H") IR Container Wire Constants
// (Distinct from Apple proprietary Mach-O MH_MAGIC_64 HWX firmware binaries)
// ============================================================================

/// 4-byte clean-room Open-H14 IR container magic (`"H14X"`, NOT Apple Mach-O `MH_MAGIC_64`).
pub const HWX_MAGIC: [u8; 4] = *b"H14X";

/// Clean-room `"H14X"` IR container format version (paired with `DRM_ANE_ABI_V2` UAPI layouts).
pub const HWX_FORMAT_VERSION: u16 = 2;

/// Fixed HWX file header size in bytes (`64 B`, H14G cacheline aligned).
pub const HWX_HEADER_SIZE: usize = 64;

/// Fixed HWX section directory entry size in bytes (`32 B`).
pub const HWX_SECTION_ENTRY_SIZE: usize = 32;

/// 4-byte little-endian clean-room H14 Task Descriptor word-0 magic (`"T41H"` / `0x4831_3454`).
pub const HWX_TD_MAGIC: u32 = 0x4831_3454;

/// Fixed H14G Task Descriptor size in bytes (`128 B` = `32 x u32` words).
pub const HWX_TD_SIZE_BYTES: usize = 128;

/// Number of `u32` words in one [`H14TaskDescriptor`].
pub const HWX_TD_WORDS: usize = HWX_TD_SIZE_BYTES / 4;

/// Maximum HWX sections per program (matches `DRM_ANE_MAX_SECTIONS = 9`).
pub const HWX_MAX_SECTIONS: usize = DRM_ANE_MAX_SECTIONS as usize;

/// Maximum IO / generic buffer bindings per program (matches `DRM_ANE_MAX_BINDS = 64`).
pub const HWX_MAX_BINDS: usize = DRM_ANE_MAX_BINDS as usize;

/// Command / weight payload byte alignment (matches `DRM_ANE_CMD_GRAN = 0x10`).
pub const HWX_CMD_ALIGN: usize = DRM_ANE_CMD_GRAN as usize;

/// Maximum task descriptors per HWX binary (matches `drm_ane_submit.td_count` upper bound `0xffff`).
pub const HWX_MAX_TD_COUNT: usize = 0xffff;

/// Defensive maximum HWX binary payload size accepted by [`decode_hwx`] (`64 MiB`).
pub const HWX_MAX_BINARY_BYTES: usize = 64 * 1024 * 1024;

/// Defensive maximum tensor directory entries accepted by [`decode_hwx`].
pub const HWX_MAX_TENSORS: usize = 65_536;

/// Defensive maximum `SramPlan` allocation records accepted by [`decode_hwx`].
pub const HWX_MAX_SRAM_ALLOCS: usize = 65_536;

/// Defensive maximum elements per tensor (`67,108,864` elements = `64 MiB` `Int8` / `32 Mi` `Fp16` / `16 Mi` `Fp32`).
pub const HWX_MAX_TENSOR_ELEMENTS: usize = 64 * 1024 * 1024;

/// Defensive maximum per-tensor host BO allocation accepted by [`decode_hwx`] (`64 MiB`).
pub const HWX_MAX_TENSOR_HOST_BO_BYTES: u64 = 64 * 1024 * 1024;

/// Defensive maximum cumulative host BO bytes across all tensors (`512 MiB`, `H14_SAFE_BO_TOTAL_MAX_MB`).
pub const HWX_MAX_TOTAL_HOST_BO_BYTES: u64 = (H14_SAFE_BO_TOTAL_MAX_MB as u64) * 1024 * 1024;

/// Maximum graph name length in UTF-8 bytes stored inside Section 1 (`Generic`).
pub const HWX_MAX_GRAPH_NAME_BYTES: usize = 256;

/// Sentinel value encoding an absent optional [`TensorId`] or [`NodeId`] in wire records.
pub const HWX_NO_ID: u32 = u32::MAX;

/// Fixed Section 1 (`Generic`) header size in bytes (`48 B`).
const GENERIC_HEADER_SIZE: usize = 48;
/// Fixed Section 1 tensor directory entry size in bytes (`48 B`).
const TENSOR_RECORD_SIZE: usize = 48;
/// Fixed Section 3 (`Procedure`) header size in bytes (`16 B`).
const PROCEDURE_HEADER_SIZE: usize = 16;
/// Fixed Section 3 tile procedure record size in bytes (`64 B`).
const TILE_RECORD_SIZE: usize = 64;
/// Fixed Section 4 (`TextProperties`) payload size in bytes (`64 B`).
const TEXT_PROPS_SIZE: usize = 64;
/// Fixed Section 5 (`Weights`) header size in bytes (`16 B`).
const WEIGHTS_HEADER_SIZE: usize = 16;
/// Fixed Section 5 weight directory entry size in bytes (`24 B`).
const WEIGHT_ENTRY_SIZE: usize = 24;
/// Fixed Section 6 (`IoBinds`) header size in bytes (`16 B`).
const IO_BINDS_HEADER_SIZE: usize = 16;
/// Fixed Section 7 (`SramPlan`) header size in bytes (`16 B`).
const SRAM_PLAN_HEADER_SIZE: usize = 16;
/// Fixed Section 7 SRAM allocation record size in bytes (`48 B`).
const SRAM_ALLOC_RECORD_SIZE: usize = 48;

// Task Descriptor control flags (`td_flags`, bits 24..32 of word 1).
/// Chain execution directly to `next_td_offset` without host round-trip.
pub const TD_FLAG_CHAIN_NEXT: u8 = 1 << 0;
/// Insert H14G SRAM/DMA barrier before issuing this Task Descriptor.
pub const TD_FLAG_BARRIER_BEFORE: u8 = 1 << 1;
/// Insert H14G SRAM/DMA barrier after completing this Task Descriptor.
pub const TD_FLAG_BARRIER_AFTER: u8 = 1 << 2;
/// Task Descriptor initiates Host-BO -> H14G SRAM DMA input fetch.
pub const TD_FLAG_DMA_LOAD_IN: u8 = 1 << 3;
/// Task Descriptor initiates H14G SRAM -> Host-BO DMA output writeback.
pub const TD_FLAG_DMA_STORE_OUT: u8 = 1 << 4;
/// Marks the final Task Descriptor in the operation stream (`next_td_offset == 0`).
pub const TD_FLAG_FINAL: u8 = 1 << 5;
/// Bitmask of all defined `td_flags` bits (bits 6..8 reserved and must be zero).
pub const TD_FLAGS_VALID_MASK: u8 = TD_FLAG_CHAIN_NEXT
    | TD_FLAG_BARRIER_BEFORE
    | TD_FLAG_BARRIER_AFTER
    | TD_FLAG_DMA_LOAD_IN
    | TD_FLAG_DMA_STORE_OUT
    | TD_FLAG_FINAL;

// TextProperties feature flags (`property_flags`).
/// Schedule meets the `>= 10 ms` island floor and `<= 10%` non-coherent DART flush tax.
pub const PROP_FLAG_MEETS_ISLAND_FLOOR: u32 = 1 << 0;
/// Schedule decomposed the graph into multiple SRAM-resident tiles.
pub const PROP_FLAG_IS_TILED: u32 = 1 << 1;
/// Schedule reserves dual-bank PingPong SRAM halves (`<= budget / 2` per tile).
pub const PROP_FLAG_DOUBLE_BUFFER_PINGPONG: u32 = 1 << 2;
/// Graph exercises all 5 Week-4 StencilANE kill-gate opcodes.
pub const PROP_FLAG_COVERS_ALL_FIVE_OPS: u32 = 1 << 3;
/// Schedule uses Strategy 1 fused spatial tiling along `TensorAxis::W`.
pub const PROP_FLAG_STRATEGY_FUSED_W: u32 = 1 << 4;
/// Schedule uses Strategy 1 fused spatial tiling along `TensorAxis::H`.
pub const PROP_FLAG_STRATEGY_FUSED_H: u32 = 1 << 5;
/// Schedule uses Strategy 2 per-op 3D `(M, N, K)` / channel / slice tiling.
pub const PROP_FLAG_STRATEGY_PER_OP_3D: u32 = 1 << 6;
/// Bitmask of all defined `property_flags` bits.
pub const PROP_FLAGS_VALID_MASK: u32 = PROP_FLAG_MEETS_ISLAND_FLOOR
    | PROP_FLAG_IS_TILED
    | PROP_FLAG_DOUBLE_BUFFER_PINGPONG
    | PROP_FLAG_COVERS_ALL_FIVE_OPS
    | PROP_FLAG_STRATEGY_FUSED_W
    | PROP_FLAG_STRATEGY_FUSED_H
    | PROP_FLAG_STRATEGY_PER_OP_3D;

// Compile-time checks pinning our wire sizes to `ane-abi` UAPI struct sizes.
const _: () = {
    assert!(size_of::<DrmAneSection>() == 24);
    assert!(size_of::<DrmAneGenericBind>() == 24);
    assert!(size_of::<DrmAneExecIo>() == 32);
    assert!(size_of::<DrmAneProgLoad>() == 32);
    assert!(size_of::<DrmAneExec>() == 32);
    assert!(size_of::<DrmAneProcCreate>() == 8);
    assert!(size_of::<DrmAneBoInit>() == 24);
    assert!(HWX_HEADER_SIZE == 64);
    assert!(HWX_TD_SIZE_BYTES == 128);
    assert!(HWX_TD_SIZE_BYTES.is_multiple_of(4));
    assert!(HWX_TD_SIZE_BYTES.is_multiple_of(HWX_CMD_ALIGN));
    assert!(TEXT_PROPS_SIZE >= DRM_ANE_H16_SECTION_MIN as usize);
    assert!(TEXT_PROPS_SIZE.is_multiple_of(4));
    assert!(HWX_SRAM_BYTES_CONST == 32 * 1024 * 1024);
};

const HWX_SRAM_BYTES_CONST: usize = H14_SRAM_BYTES;

// ============================================================================
// Pure-Rust IEEE 802.3 CRC-32 (Zero Dependencies)
// ============================================================================

/// Compute standard IEEE 802.3 CRC-32 (`0xEDB8_8320`, `crc32(b"123456789") == 0xCBF4_3926`).
#[must_use]
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320u32 & mask);
        }
    }
    !crc
}

// ============================================================================
// Errors, Configuration & Section Identifiers
// ============================================================================

/// Errors produced during HWX emission, decoding, validation, or disassembly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HwxError {
    /// Upstream `H14Graph` validation failed.
    InvalidIr(IrError),
    /// Upstream `TileSchedule` validation failed.
    InvalidSchedule(ScheduleError),
    /// Outgoing or decoded UAPI struct failed `ane-abi` validation (`-EINVAL`).
    InvalidAbi(AbiValidationError),
    /// Invalid [`EmitConfig`] parameter.
    InvalidConfig(String),
    /// Unrecognized magic bytes in HWX header or Task Descriptor.
    InvalidMagic {
        context: &'static str,
        found: u32,
        expected: u32,
    },
    /// Unsupported HWX format, ABI version, or chip family.
    UnsupportedTarget {
        field: &'static str,
        value: u32,
        expected: u32,
    },
    /// Input buffer ended prematurely or contained trailing unparsed bytes.
    InvalidLength {
        context: &'static str,
        actual: usize,
        expected: usize,
    },
    /// Buffer exceeded hard safety limit or overflowed checked arithmetic.
    BoundsExceeded {
        context: &'static str,
        value: u64,
        limit: u64,
    },
    /// Alignment requirement violated (e.g., 4 B, 16 B, 64 B, or 16 KiB).
    AlignmentViolation {
        context: &'static str,
        value: u64,
        align: u64,
    },
    /// Reserved bit, flag, or alignment padding byte was non-zero.
    NonZeroReservedField(&'static str),
    /// CRC-32 integrity check failed (bit flip or truncation).
    ChecksumMismatch {
        context: &'static str,
        expected: u32,
        actual: u32,
    },
    /// Non-zero Apple AGX / Honeykrisp GPU VRAM detected (`0 B` invariant violated).
    ForbiddenAgxGpuVram { bytes: u64 },
    /// Peak SRAM or a Task Descriptor SRAM address exceeded `32 MiB` (or configured cap).
    SramLimitExceeded { required_bytes: u64, limit_bytes: u64 },
    /// Malformed section table (duplicate, out-of-order, missing required, or overlapping).
    InvalidSectionTable(String),
    /// Malformed Task Descriptor field, opcode, enum discriminant, or chaining invariant.
    InvalidTaskDescriptor { td_index: usize, detail: String },
    /// Malformed section payload or UTF-8 string.
    MalformedPayload { section: &'static str, detail: String },
}

impl fmt::Display for HwxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidIr(err) => write!(f, "invalid H14Graph: {err}"),
            Self::InvalidSchedule(err) => write!(f, "invalid TileSchedule: {err}"),
            Self::InvalidAbi(err) => write!(f, "UAPI ABI validation failed: {err}"),
            Self::InvalidConfig(msg) => write!(f, "invalid EmitConfig: {msg}"),
            Self::InvalidMagic {
                context,
                found,
                expected,
            } => write!(
                f,
                "invalid magic in {context}: found 0x{found:08x}, expected 0x{expected:08x}"
            ),
            Self::UnsupportedTarget {
                field,
                value,
                expected,
            } => write!(f, "unsupported {field}={value} (expected {expected})"),
            Self::InvalidLength {
                context,
                actual,
                expected,
            } => write!(
                f,
                "invalid length in {context}: actual={actual} B, expected={expected} B"
            ),
            Self::BoundsExceeded {
                context,
                value,
                limit,
            } => write!(f, "bounds exceeded in {context}: {value} > {limit}"),
            Self::AlignmentViolation {
                context,
                value,
                align,
            } => write!(
                f,
                "alignment violation in {context}: {value} is not aligned to {align} B"
            ),
            Self::NonZeroReservedField(field) => {
                write!(f, "reserved/padding field `{field}` must be zero")
            }
            Self::ChecksumMismatch {
                context,
                expected,
                actual,
            } => write!(
                f,
                "CRC-32 mismatch in {context}: header=0x{expected:08x}, computed=0x{actual:08x}"
            ),
            Self::ForbiddenAgxGpuVram { bytes } => write!(
                f,
                "AGX GPU VRAM must be 0 B, found {bytes} B"
            ),
            Self::SramLimitExceeded {
                required_bytes,
                limit_bytes,
            } => write!(
                f,
                "H14G SRAM limit exceeded: {required_bytes} B > {limit_bytes} B"
            ),
            Self::InvalidSectionTable(msg) => write!(f, "invalid HWX section table: {msg}"),
            Self::InvalidTaskDescriptor { td_index, detail } => {
                write!(f, "invalid Task Descriptor #{td_index}: {detail}")
            }
            Self::MalformedPayload { section, detail } => {
                write!(f, "malformed HWX section `{section}`: {detail}")
            }
        }
    }
}

impl std::error::Error for HwxError {}

impl From<IrError> for HwxError {
    fn from(err: IrError) -> Self {
        Self::InvalidIr(err)
    }
}

impl From<ScheduleError> for HwxError {
    fn from(err: ScheduleError) -> Self {
        Self::InvalidSchedule(err)
    }
}

impl From<AbiValidationError> for HwxError {
    fn from(err: AbiValidationError) -> Self {
        Self::InvalidAbi(err)
    }
}

/// Configuration for H14G HWX binary emission and UAPI request plan construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmitConfig {
    /// `DRM_IOCTL_ANE_BO_INIT` handle backing the uploaded HWX program sections (`>= 1`).
    pub program_bo_handle: u32,
    /// Starting `bo_handle` assigned to external IO buffers (`DrmAneExecIo`, `>= 1`).
    pub io_base_bo_handle: u32,
    /// Starting `bo_handle` assigned to static weight BOs (`DrmAneGenericBind`, `>= 1`).
    pub weight_base_bo_handle: u32,
    /// Default `drm_ane_exec.priority` (`2..=7`, default `4`).
    pub default_priority: u32,
    /// Default `drm_ane_exec.timeout_ms` (`0..=5000`; `0` uses driver default `5000 ms`).
    pub default_timeout_ms: u32,
    /// Emit Section 5 (`Weights`) whenever embedded `const_data_f32` weights are present.
    pub include_weights_section: bool,
    /// Enforce the conservative `30 MiB` (`H14_SAFE_SRAM_CAP_BYTES`) ceiling in addition to `32 MiB`.
    pub strict_safe_sram_cap: bool,
}

impl EmitConfig {
    /// Default Apple M2 H14G (`DRM_ANE_ABI_V2`) emitter configuration.
    #[must_use]
    pub const fn m2_h14_default() -> Self {
        Self {
            program_bo_handle: 1,
            io_base_bo_handle: 2,
            weight_base_bo_handle: 100,
            default_priority: 4,
            default_timeout_ms: 0,
            include_weights_section: true,
            strict_safe_sram_cap: false,
        }
    }

    /// Validate all emitter configuration parameters against live `ane_t6021` ABI V2 bounds.
    pub fn validate(&self) -> Result<(), HwxError> {
        if self.program_bo_handle == 0 {
            return Err(HwxError::InvalidConfig(
                "program_bo_handle must be >= 1".to_string(),
            ));
        }
        if self.io_base_bo_handle == 0 {
            return Err(HwxError::InvalidConfig(
                "io_base_bo_handle must be >= 1".to_string(),
            ));
        }
        if self.weight_base_bo_handle == 0 {
            return Err(HwxError::InvalidConfig(
                "weight_base_bo_handle must be >= 1".to_string(),
            ));
        }
        if !matches!(
            self.default_priority,
            DRM_ANE_EXEC_PRIORITY_MIN..=DRM_ANE_EXEC_PRIORITY_MAX
        ) {
            return Err(HwxError::InvalidAbi(AbiValidationError::OutOfRange {
                field: "drm_ane_exec.priority",
                value: u64::from(self.default_priority),
                min: u64::from(DRM_ANE_EXEC_PRIORITY_MIN),
                max: u64::from(DRM_ANE_EXEC_PRIORITY_MAX),
            }));
        }
        if self.default_timeout_ms > DRM_ANE_EXEC_TIMEOUT_MAX_MS {
            return Err(HwxError::InvalidAbi(AbiValidationError::OutOfRange {
                field: "drm_ane_exec.timeout_ms",
                value: u64::from(self.default_timeout_ms),
                min: 0,
                max: u64::from(DRM_ANE_EXEC_TIMEOUT_MAX_MS),
            }));
        }
        Ok(())
    }
}

impl Default for EmitConfig {
    fn default() -> Self {
        Self::m2_h14_default()
    }
}

/// Clean-room HWX section identifiers (`1..=9`, strictly within `DRM_ANE_MAX_SECTIONS`).
///
/// Sections `1..=4` match the canonical `DRM_ANE_H16_SECTION_{GENERIC,OPERATION,PROCEDURE,TEXT_PROPERTIES}`
/// slots, while `5..=7` carry weights, UAPI IO/generic binds, and the verified `<= 32 MiB` SRAM map.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HwxSectionKind {
    /// Section 1 (`__TEXT,__generic`): graph metadata, tensor directory, IO IDs.
    Generic = DRM_ANE_H16_SECTION_GENERIC,
    /// Section 2 (`__TEXT,__operation`): contiguous `128 B` H14G Task Descriptor stream.
    Operation = DRM_ANE_H16_SECTION_OPERATION,
    /// Section 3 (`__TEXT,__procedure`): multi-tile execution procedure table.
    Procedure = DRM_ANE_H16_SECTION_PROCEDURE,
    /// Section 4 (`__TEXT,__text_props`): dispatch defaults & DART cost-model metrics.
    TextProperties = DRM_ANE_H16_SECTION_TEXT_PROPERTIES,
    /// Section 5 (`__DATA_CONST,__weights`): `16 B`-aligned packed static weight blob.
    Weights = 5,
    /// Section 6 (`__DATA,__io_binds`): wire-exact `DrmAneExecIo` & `DrmAneGenericBind` templates.
    IoBinds = 6,
    /// Section 7 (`__DATA,__sram_plan`): verified `<= 32 MiB` static H14G SRAM allocation map.
    SramPlan = 7,
}

impl HwxSectionKind {
    /// Convert raw section id (`1..=7`) back to [`HwxSectionKind`].
    #[must_use]
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            1 => Some(Self::Generic),
            2 => Some(Self::Operation),
            3 => Some(Self::Procedure),
            4 => Some(Self::TextProperties),
            5 => Some(Self::Weights),
            6 => Some(Self::IoBinds),
            7 => Some(Self::SramPlan),
            _ => None,
        }
    }

    /// Canonical Mach-O / HWX segment-section label for disassembler output.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Generic => "__TEXT,__generic",
            Self::Operation => "__TEXT,__operation",
            Self::Procedure => "__TEXT,__procedure",
            Self::TextProperties => "__TEXT,__text_props",
            Self::Weights => "__DATA_CONST,__weights",
            Self::IoBinds => "__DATA,__io_binds",
            Self::SramPlan => "__DATA,__sram_plan",
        }
    }
}

// ============================================================================
// Safe Wire Codecs for Live `ane-abi` UAPI Structs
// ============================================================================

/// Encode an [`ane_abi::DrmAneSection`] (`24 B` LE) after verifying `validate()`.
pub fn encode_drm_ane_section(sec: &DrmAneSection) -> Result<[u8; 24], HwxError> {
    sec.validate()?;
    let mut out = [0u8; 24];
    out[0..4].copy_from_slice(&sec.id.to_le_bytes());
    out[4..8].copy_from_slice(&sec.bo_handle.to_le_bytes());
    out[8..16].copy_from_slice(&sec.size.to_le_bytes());
    out[16..24].copy_from_slice(&sec.offset.to_le_bytes());
    Ok(out)
}

/// Decode and validate a `24 B` little-endian [`ane_abi::DrmAneSection`].
pub fn decode_drm_ane_section(bytes: &[u8]) -> Result<DrmAneSection, HwxError> {
    if bytes.len() != 24 {
        return Err(HwxError::InvalidLength {
            context: "DrmAneSection",
            actual: bytes.len(),
            expected: 24,
        });
    }
    let sec = DrmAneSection {
        id: read_u32_le(bytes, 0),
        bo_handle: read_u32_le(bytes, 4),
        size: read_u64_le(bytes, 8),
        offset: read_u64_le(bytes, 16),
    };
    sec.validate()?;
    Ok(sec)
}

/// Encode an [`ane_abi::DrmAneGenericBind`] (`24 B` LE) after verifying `validate()`.
pub fn encode_drm_ane_generic_bind(bind: &DrmAneGenericBind) -> Result<[u8; 24], HwxError> {
    bind.validate()?;
    let mut out = [0u8; 24];
    out[0..4].copy_from_slice(&bind.buffer_id.to_le_bytes());
    out[4..8].copy_from_slice(&bind.bo_handle.to_le_bytes());
    out[8..12].copy_from_slice(&bind.buf_type.to_le_bytes());
    out[12..16].copy_from_slice(&bind.pad.to_le_bytes());
    out[16..24].copy_from_slice(&bind.size.to_le_bytes());
    Ok(out)
}

/// Decode and validate a `24 B` little-endian [`ane_abi::DrmAneGenericBind`].
pub fn decode_drm_ane_generic_bind(bytes: &[u8]) -> Result<DrmAneGenericBind, HwxError> {
    if bytes.len() != 24 {
        return Err(HwxError::InvalidLength {
            context: "DrmAneGenericBind",
            actual: bytes.len(),
            expected: 24,
        });
    }
    let bind = DrmAneGenericBind {
        buffer_id: read_u32_le(bytes, 0),
        bo_handle: read_u32_le(bytes, 4),
        buf_type: read_u32_le(bytes, 8),
        pad: read_u32_le(bytes, 12),
        size: read_u64_le(bytes, 16),
    };
    bind.validate()?;
    Ok(bind)
}

/// Encode an [`ane_abi::DrmAneExecIo`] (`32 B` LE) after verifying `validate()`.
pub fn encode_drm_ane_exec_io(io: &DrmAneExecIo) -> Result<[u8; 32], HwxError> {
    io.validate()?;
    let mut out = [0u8; 32];
    out[0..4].copy_from_slice(&io.buffer_id.to_le_bytes());
    out[4..8].copy_from_slice(&io.bo_handle.to_le_bytes());
    out[8..12].copy_from_slice(&io.buf_type.to_le_bytes());
    out[12..16].copy_from_slice(&io.flags.to_le_bytes());
    out[16..24].copy_from_slice(&io.reserved.to_le_bytes());
    out[24..32].copy_from_slice(&io.size.to_le_bytes());
    Ok(out)
}

/// Decode and validate a `32 B` little-endian [`ane_abi::DrmAneExecIo`].
pub fn decode_drm_ane_exec_io(bytes: &[u8]) -> Result<DrmAneExecIo, HwxError> {
    if bytes.len() != 32 {
        return Err(HwxError::InvalidLength {
            context: "DrmAneExecIo",
            actual: bytes.len(),
            expected: 32,
        });
    }
    let io = DrmAneExecIo {
        buffer_id: read_u32_le(bytes, 0),
        bo_handle: read_u32_le(bytes, 4),
        buf_type: read_u32_le(bytes, 8),
        flags: read_u32_le(bytes, 12),
        reserved: read_u64_le(bytes, 16),
        size: read_u64_le(bytes, 24),
    };
    io.validate()?;
    Ok(io)
}

// ============================================================================
// H14G Task Descriptor (`128 B` = `32 x u32` LE words)
// ============================================================================

/// Clean-room Apple H14G (`T8112`) `128 B` (`32 x u32` LE) Task Descriptor.
///
/// Losslessly encodes any of the 5 Week-4 StencilANE kill-gate ops together with its
/// static `64 B`-aligned H14G SRAM offsets, tile coordinates `(M, N, K)`, exact IEEE-754
/// operator parameters, DMA transfer sizes, chaining pointer, and per-TD IEEE CRC-32.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct H14TaskDescriptor {
    /// Monotonic task descriptor index (`0..td_count`).
    pub td_index: u32,
    /// Source [`NodeId`] in the originating [`H14Graph`].
    pub node_id: u32,
    /// Owning [`ScheduledTile::tile_index`].
    pub tile_index: u32,
    /// Canonical Week-4 StencilANE operator opcode (`0x01..=0x05`).
    pub opcode: OpOpcode,
    /// Op-specific subop bitfield (layout validated per `opcode`).
    pub subop_flags: u8,
    /// Primary input element dtype.
    pub input_dtype: DType,
    /// Output element dtype.
    pub output_dtype: DType,
    /// Chaining / barrier / DMA control flags (`TD_FLAG_*`).
    pub td_flags: u8,
    /// Byte offset to the next TD in Section 2 (`(td_index + 1) * 128`, or `0` on `TD_FLAG_FINAL`).
    pub next_td_offset: u32,
    /// Primary input tensor ID (`TensorId.0`).
    pub src0_tensor_id: u32,
    /// Secondary input/weight/gamma/rhs tensor ID, or [`HWX_NO_ID`].
    pub src1_tensor_id: u32,
    /// Tertiary bias/beta tensor ID, or [`HWX_NO_ID`].
    pub src2_tensor_id: u32,
    /// Output tensor ID (`TensorId.0`).
    pub dst_tensor_id: u32,
    /// `64 B`-aligned H14G SRAM byte offset of `src0` (`< 32 MiB`).
    pub src0_sram_offset: u32,
    /// `64 B`-aligned H14G SRAM byte offset of `src1` (`0` if `src1_tensor_id == HWX_NO_ID`).
    pub src1_sram_offset: u32,
    /// `64 B`-aligned H14G SRAM byte offset of `src2` (`0` if `src2_tensor_id == HWX_NO_ID`).
    pub src2_sram_offset: u32,
    /// `64 B`-aligned H14G SRAM byte offset of `dst` (`< 32 MiB`).
    pub dst_sram_offset: u32,
    /// `64 B`-aligned H14G SRAM byte offset of op-local scratchpad (`0` if `scratch_sram_bytes == 0`).
    pub scratch_sram_offset: u32,
    /// `64 B`-aligned op-local scratchpad size in bytes.
    pub scratch_sram_bytes: u32,
    /// Output tensor `N` dimension.
    pub dim_n: u32,
    /// Output tensor `C` dimension.
    pub dim_c: u32,
    /// Output tensor `H` dimension.
    pub dim_h: u32,
    /// Output tensor `W` dimension.
    pub dim_w: u32,
    /// `K` / `C_in` for `MatMulConv1x1`, or input `64 B`-aligned row stride for other ops.
    pub aux_k_or_stride: u32,
    /// Tile `M` range start.
    pub tile_m_start: u32,
    /// Tile `M` range length (`>= 1`).
    pub tile_m_len: u32,
    /// Tile `N` range start.
    pub tile_n_start: u32,
    /// Tile `N` range length (`>= 1`).
    pub tile_n_len: u32,
    /// Tile `K` range start.
    pub tile_k_start: u32,
    /// Tile `K` range length (`>= 1`).
    pub tile_k_len: u32,
    /// Exact IEEE-754 `f32::to_bits()` for primary scalar op parameter (`0` when unused).
    pub param0_bits: u32,
    /// Exact IEEE-754 `f32::to_bits()` for secondary scalar op parameter (`0` when unused).
    pub param1_bits: u32,
    /// Host-BO -> SRAM DMA bytes associated with this descriptor.
    pub dma_in_bytes: u32,
    /// SRAM -> Host-BO DMA bytes associated with this descriptor.
    pub dma_out_bytes: u32,
}

impl H14TaskDescriptor {
    /// Validate every alignment, SRAM range, opcode flag, tensor ID, and float parameter invariant.
    pub fn validate(&self) -> Result<(), HwxError> {
        let idx = self.td_index as usize;
        if (self.td_flags & !TD_FLAGS_VALID_MASK) != 0 {
            return Err(HwxError::NonZeroReservedField("td.td_flags"));
        }
        let is_final = (self.td_flags & TD_FLAG_FINAL) != 0;
        let chains_next = (self.td_flags & TD_FLAG_CHAIN_NEXT) != 0;
        if is_final && chains_next {
            return Err(HwxError::InvalidTaskDescriptor {
                td_index: idx,
                detail: "TD_FLAG_FINAL and TD_FLAG_CHAIN_NEXT are mutually exclusive".to_string(),
            });
        }
        if is_final && self.next_td_offset != 0 {
            return Err(HwxError::InvalidTaskDescriptor {
                td_index: idx,
                detail: format!("final TD must have next_td_offset=0, got {}", self.next_td_offset),
            });
        }
        if !is_final && chains_next {
            let expected_next = (self.td_index as u64 + 1) * (HWX_TD_SIZE_BYTES as u64);
            if u64::from(self.next_td_offset) != expected_next {
                return Err(HwxError::InvalidTaskDescriptor {
                    td_index: idx,
                    detail: format!(
                        "chained next_td_offset={} != expected {}",
                        self.next_td_offset, expected_next
                    ),
                });
            }
        }
        if self.src0_tensor_id == HWX_NO_ID || self.dst_tensor_id == HWX_NO_ID {
            return Err(HwxError::InvalidTaskDescriptor {
                td_index: idx,
                detail: "src0_tensor_id and dst_tensor_id must be valid tensor IDs".to_string(),
            });
        }
        if self.src1_tensor_id == HWX_NO_ID && self.src1_sram_offset != 0 {
            return Err(HwxError::NonZeroReservedField("td.src1_sram_offset"));
        }
        if self.src2_tensor_id == HWX_NO_ID && self.src2_sram_offset != 0 {
            return Err(HwxError::NonZeroReservedField("td.src2_sram_offset"));
        }
        if self.scratch_sram_bytes == 0 && self.scratch_sram_offset != 0 {
            return Err(HwxError::NonZeroReservedField("td.scratch_sram_offset"));
        }

        // Verify all SRAM offsets and scratch size are 64 B-aligned and strictly within 32 MiB.
        for (field, off) in [
            ("td.src0_sram_offset", self.src0_sram_offset),
            ("td.src1_sram_offset", self.src1_sram_offset),
            ("td.src2_sram_offset", self.src2_sram_offset),
            ("td.dst_sram_offset", self.dst_sram_offset),
            ("td.scratch_sram_offset", self.scratch_sram_offset),
            ("td.scratch_sram_bytes", self.scratch_sram_bytes),
        ] {
            if !(off as usize).is_multiple_of(H14_SRAM_ALIGN_BYTES) {
                return Err(HwxError::AlignmentViolation {
                    context: field,
                    value: u64::from(off),
                    align: H14_SRAM_ALIGN_BYTES as u64,
                });
            }
            if (off as usize) > H14_SRAM_BYTES {
                return Err(HwxError::SramLimitExceeded {
                    required_bytes: u64::from(off),
                    limit_bytes: H14_SRAM_BYTES as u64,
                });
            }
        }
        let scratch_end = u64::from(self.scratch_sram_offset)
            .checked_add(u64::from(self.scratch_sram_bytes))
            .ok_or(HwxError::BoundsExceeded {
                context: "td.scratch_end",
                value: u64::MAX,
                limit: H14_SRAM_BYTES as u64,
            })?;
        if scratch_end > H14_SRAM_BYTES as u64 {
            return Err(HwxError::SramLimitExceeded {
                required_bytes: scratch_end,
                limit_bytes: H14_SRAM_BYTES as u64,
            });
        }
        // Non-zero offsets must leave room strictly within 32 MiB.
        for off in [
            self.src0_sram_offset,
            self.src1_sram_offset,
            self.src2_sram_offset,
            self.dst_sram_offset,
        ] {
            if (off as usize) >= H14_SRAM_BYTES {
                return Err(HwxError::SramLimitExceeded {
                    required_bytes: u64::from(off) + H14_SRAM_ALIGN_BYTES as u64,
                    limit_bytes: H14_SRAM_BYTES as u64,
                });
            }
        }

        if self.dim_n == 0 || self.dim_c == 0 || self.dim_h == 0 || self.dim_w == 0 {
            return Err(HwxError::InvalidTaskDescriptor {
                td_index: idx,
                detail: format!(
                    "zero dimension in [{}, {}, {}, {}]",
                    self.dim_n, self.dim_c, self.dim_h, self.dim_w
                ),
            });
        }
        if self.tile_m_len == 0 || self.tile_n_len == 0 || self.tile_k_len == 0 {
            return Err(HwxError::InvalidTaskDescriptor {
                td_index: idx,
                detail: format!(
                    "zero tile extent m={} n={} k={}",
                    self.tile_m_len, self.tile_n_len, self.tile_k_len
                ),
            });
        }

        // Validate opcode-specific subop_flags, tensor slots, and scalar parameters.
        match self.opcode {
            OpOpcode::MatMulConv1x1 => {
                if (self.subop_flags & !0x1f) != 0 {
                    return Err(HwxError::NonZeroReservedField("td.subop_flags(MatMulConv1x1)"));
                }
                if MatMulForm::from_u8(self.subop_flags & 0x01).is_none() {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "invalid MatMulForm".to_string(),
                    });
                }
                if self.src1_tensor_id == HWX_NO_ID {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "MatMulConv1x1 requires weight src1_tensor_id".to_string(),
                    });
                }
                let has_bias = (self.subop_flags & (1 << 3)) != 0;
                if has_bias != (self.src2_tensor_id != HWX_NO_ID) {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "MatMulConv1x1 has_bias flag mismatches src2_tensor_id".to_string(),
                    });
                }
                let weight_scale = f32::from_bits(self.param0_bits);
                if !weight_scale.is_finite() || weight_scale == 0.0 {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "MatMulConv1x1 weight_scale must be finite non-zero".to_string(),
                    });
                }
                if self.param1_bits != 0 {
                    return Err(HwxError::NonZeroReservedField("td.param1_bits(MatMulConv1x1)"));
                }
                if self.aux_k_or_stride == 0 {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "MatMulConv1x1 K dimension must be > 0".to_string(),
                    });
                }
            }
            OpOpcode::LayerNorm => {
                if (self.subop_flags & !0x1f) != 0 {
                    return Err(HwxError::NonZeroReservedField("td.subop_flags(LayerNorm)"));
                }
                if TensorAxis::from_u8(self.subop_flags & 0x03).is_none() {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "invalid LayerNorm axis".to_string(),
                    });
                }
                let has_gamma = (self.subop_flags & (1 << 3)) != 0;
                let has_beta = (self.subop_flags & (1 << 4)) != 0;
                if has_gamma != (self.src1_tensor_id != HWX_NO_ID) {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "LayerNorm has_gamma flag mismatches src1_tensor_id".to_string(),
                    });
                }
                if has_beta != (self.src2_tensor_id != HWX_NO_ID) {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "LayerNorm has_beta flag mismatches src2_tensor_id".to_string(),
                    });
                }
                let eps = f32::from_bits(self.param0_bits);
                if !eps.is_finite() || eps <= 0.0 {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: format!("LayerNorm eps={eps} must be finite > 0"),
                    });
                }
                if self.param1_bits != 0 {
                    return Err(HwxError::NonZeroReservedField("td.param1_bits(LayerNorm)"));
                }
            }
            OpOpcode::Activation => {
                // Bit layout: bits 0..=1 = kind[1:0], bits 2..=3 = approx[1:0], bit 4 = inplace, bit 5 = kind[2].
                if (self.subop_flags & !0x3f) != 0 {
                    return Err(HwxError::NonZeroReservedField("td.subop_flags(Activation)"));
                }
                let raw_kind = (self.subop_flags & 0x03) | (((self.subop_flags >> 5) & 0x01) << 2);
                if ActivationKind::from_u8(raw_kind).is_none() {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: format!("invalid ActivationKind={raw_kind}"),
                    });
                }
                if ActivationApprox::from_u8((self.subop_flags >> 2) & 0x03).is_none() {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: format!(
                            "invalid ActivationApprox={}",
                            (self.subop_flags >> 2) & 0x03
                        ),
                    });
                }
                if self.src1_tensor_id != HWX_NO_ID || self.src2_tensor_id != HWX_NO_ID {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "Activation must not set src1_tensor_id or src2_tensor_id"
                            .to_string(),
                    });
                }
                if self.param0_bits != 0 {
                    return Err(HwxError::NonZeroReservedField("td.param0_bits(Activation)"));
                }
                if self.param1_bits != 0 {
                    return Err(HwxError::NonZeroReservedField("td.param1_bits(Activation)"));
                }
            }
            OpOpcode::Softmax => {
                if (self.subop_flags & !0x07) != 0 {
                    return Err(HwxError::NonZeroReservedField("td.subop_flags(Softmax)"));
                }
                let Some(axis) = TensorAxis::from_u8(self.subop_flags & 0x03) else {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "invalid Softmax axis".to_string(),
                    });
                };
                if (self.subop_flags & (1 << 2)) != 0 && axis != TensorAxis::W {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "Softmax causal_mask requires axis == TensorAxis::W".to_string(),
                    });
                }
                if self.src1_tensor_id != HWX_NO_ID || self.src2_tensor_id != HWX_NO_ID {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "Softmax must not set src1_tensor_id or src2_tensor_id".to_string(),
                    });
                }
                let scale = f32::from_bits(self.param0_bits);
                if !scale.is_finite() || scale <= 0.0 {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: format!("Softmax scale={scale} must be finite > 0"),
                    });
                }
                if self.param1_bits != 0 {
                    return Err(HwxError::NonZeroReservedField("td.param1_bits(Softmax)"));
                }
            }
            OpOpcode::ResidualAdd => {
                if (self.subop_flags & !0x03) != 0 {
                    return Err(HwxError::NonZeroReservedField("td.subop_flags(ResidualAdd)"));
                }
                if self.src1_tensor_id == HWX_NO_ID {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "ResidualAdd requires rhs src1_tensor_id".to_string(),
                    });
                }
                if self.src2_tensor_id != HWX_NO_ID {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "ResidualAdd must not set src2_tensor_id".to_string(),
                    });
                }
                let alpha = f32::from_bits(self.param0_bits);
                let beta = f32::from_bits(self.param1_bits);
                if !alpha.is_finite() || !beta.is_finite() {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: format!("ResidualAdd alpha={alpha}, beta={beta} must be finite"),
                    });
                }
            }
            OpOpcode::DepthwiseConv1d => {
                if (self.subop_flags & !0x07) != 0 {
                    return Err(HwxError::NonZeroReservedField(
                        "td.subop_flags(DepthwiseConv1d)",
                    ));
                }
                if self.src1_tensor_id == HWX_NO_ID {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "DepthwiseConv1d requires weight src1_tensor_id".to_string(),
                    });
                }
                let has_bias = (self.subop_flags & (1 << 1)) != 0;
                if has_bias != (self.src2_tensor_id != HWX_NO_ID) {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "DepthwiseConv1d has_bias flag mismatches src2_tensor_id"
                            .to_string(),
                    });
                }
                if self.aux_k_or_stride == 0 {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "DepthwiseConv1d kernel_size must be > 0".to_string(),
                    });
                }
                let stride = self.param0_bits & 0xffff;
                if stride == 0 {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "DepthwiseConv1d stride must be > 0".to_string(),
                    });
                }
                if self.param1_bits == 0 {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "DepthwiseConv1d dilation must be > 0".to_string(),
                    });
                }
            }
            OpOpcode::FlashAttention => {
                // subop_flags: [1:0]=mask, [2]=fp32_acc, [3]=first_kv, [4]=last_kv, [5]=gqa, [6]=alibi, [7]=0.
                if (self.subop_flags & !0x7f) != 0 {
                    return Err(HwxError::NonZeroReservedField(
                        "td.subop_flags(FlashAttention)",
                    ));
                }
                let Some(mask) = AttentionMaskKind::from_u8(self.subop_flags & 0x03) else {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "invalid FlashAttention AttentionMaskKind".to_string(),
                    });
                };
                if (self.subop_flags & (1 << 2)) == 0 {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "FlashAttention requires accumulate_fp32=1".to_string(),
                    });
                }
                if self.src1_tensor_id == HWX_NO_ID || self.src2_tensor_id == HWX_NO_ID {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "FlashAttention requires K (src1) and V (src2) tensor IDs"
                            .to_string(),
                    });
                }
                if !matches!(self.input_dtype, DType::Fp16 | DType::Fp32)
                    || !matches!(self.output_dtype, DType::Fp16 | DType::Fp32)
                {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: format!(
                            "FlashAttention dtypes ({:?} -> {:?}) must be Fp16 or Fp32",
                            self.input_dtype, self.output_dtype
                        ),
                    });
                }
                let scale = f32::from_bits(self.param0_bits);
                if !scale.is_finite() || scale <= 0.0 {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: format!("FlashAttention scale={scale} must be finite > 0"),
                    });
                }
                let h_kv = ((self.param1_bits >> 16) & 0xffff) as usize;
                let win_chunk = (self.param1_bits & 0xffff) as u16;
                let h_q = self.dim_c as usize;
                let d_head = self.dim_w as usize;
                let s_kv = self.aux_k_or_stride as usize;
                if h_kv == 0 || h_q < h_kv || !h_q.is_multiple_of(h_kv) {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: format!("FlashAttention invalid head counts H_q={h_q}, H_kv={h_kv}"),
                    });
                }
                let is_gqa = (self.subop_flags & (1 << 5)) != 0;
                if is_gqa != (h_q != h_kv) {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "FlashAttention is_gqa flag mismatches H_q != H_kv".to_string(),
                    });
                }
                let needs_win = matches!(
                    mask,
                    AttentionMaskKind::SlidingWindow | AttentionMaskKind::ChunkCausal
                );
                if needs_win != (win_chunk > 0) {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: format!(
                            "FlashAttention window_or_chunk_size={win_chunk} mismatches mask {mask:?}"
                        ),
                    });
                }
                if d_head == 0 || d_head > 256 || !d_head.is_multiple_of(H14_CHANNEL_TILE_MIN) {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: format!(
                            "FlashAttention d_head={d_head} must be multiple of {H14_CHANNEL_TILE_MIN} in 16..=256"
                        ),
                    });
                }
                if s_kv == 0 {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "FlashAttention aux_k_or_stride (S_kv) must be > 0".to_string(),
                    });
                }
                if matches!(
                    mask,
                    AttentionMaskKind::Causal | AttentionMaskKind::SlidingWindow
                ) && (self.dim_h as usize) > s_kv
                {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: format!(
                            "FlashAttention {mask:?} requires S_q ({}) <= S_kv ({s_kv})",
                            self.dim_h
                        ),
                    });
                }
                // Verify scratchpad holds at least the minimum of full vs tiled online-softmax layout.
                let batch = self.dim_n as usize;
                let s_q = self.dim_h as usize;
                let full_sc = batch
                    .checked_mul(h_q)
                    .and_then(|bh| flash_attention_scratch_layout(bh, s_q, s_kv, d_head))
                    .map(|l| l.total_bytes);
                let eff_br = (self.tile_m_len as usize).min(s_q).max(1);
                let eff_hg = (self.tile_n_len as usize).min(h_q).max(1);
                let eff_bc = (self.tile_k_len as usize).min(s_kv).max(1);
                let tile_sc = batch
                    .checked_mul(eff_hg)
                    .and_then(|bh| flash_attention_scratch_layout(bh, eff_br, eff_bc, d_head))
                    .map(|l| l.total_bytes);
                let min_sc = match (full_sc, tile_sc) {
                    (Some(a), Some(b)) => a.min(b),
                    (Some(a), None) => a,
                    (None, Some(b)) => b,
                    (None, None) => {
                        return Err(HwxError::BoundsExceeded {
                            context: "td.flash_attn.scratch",
                            value: u64::MAX,
                            limit: H14_SRAM_BYTES as u64,
                        });
                    }
                };
                if (self.scratch_sram_bytes as usize) < min_sc {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: format!(
                            "FlashAttention scratch_sram_bytes={} < required minimum {min_sc}",
                            self.scratch_sram_bytes
                        ),
                    });
                }
            }
            OpOpcode::QuantizedMatMul => {
                // subop_flags: [0]=form, [1]=tr_rhs, [2]=asym4, [4:3]=group_size, [5]=fp32_acc, [6]=partial, [7]=last_k.
                if MatMulForm::from_u8(self.subop_flags & 0x01).is_none() {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "invalid QuantizedMatMul MatMulForm".to_string(),
                    });
                }
                let Some(group_size) = QuantGroupSize::from_u8((self.subop_flags >> 3) & 0x03)
                else {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "invalid QuantizedMatMul QuantGroupSize".to_string(),
                    });
                };
                if (self.subop_flags & (1 << 5)) == 0 {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "QuantizedMatMul requires accumulate_fp32=1".to_string(),
                    });
                }
                if self.src1_tensor_id == HWX_NO_ID || self.src2_tensor_id == HWX_NO_ID {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "QuantizedMatMul requires weight_q4 (src1) and scale_zero (src2)"
                            .to_string(),
                    });
                }
                if !matches!(self.input_dtype, DType::Fp16 | DType::Int8)
                    || !matches!(self.output_dtype, DType::Fp16 | DType::Fp32)
                {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: format!(
                            "QuantizedMatMul dtypes ({:?} -> {:?}) invalid for W4A16/W4A8",
                            self.input_dtype, self.output_dtype
                        ),
                    });
                }
                let act_scale = f32::from_bits(self.param0_bits);
                let weight_global_scale = f32::from_bits(self.param1_bits);
                if !act_scale.is_finite() || act_scale <= 0.0 {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: format!("QuantizedMatMul act_scale={act_scale} must be finite > 0"),
                    });
                }
                if !weight_global_scale.is_finite() || weight_global_scale == 0.0 {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: format!(
                            "QuantizedMatMul weight_global_scale={weight_global_scale} must be finite non-zero"
                        ),
                    });
                }
                let k = self.aux_k_or_stride as usize;
                let g = group_size.resolve(k);
                if k == 0 || !k.is_multiple_of(2) || g == 0 || !k.is_multiple_of(g) {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: format!(
                            "QuantizedMatMul K={k} must be even > 0 and divisible by group_size={g}"
                        ),
                    });
                }
            }
        }

        // Verify every present operand's minimum required SRAM span fits strictly within 32 MiB.
        let (src0_span, src1_span, src2_span, dst_span) = self.min_operand_sram_spans()?;
        for (field, off, span) in [
            ("td.src0_sram_span", self.src0_sram_offset, Some(src0_span)),
            ("td.src1_sram_span", self.src1_sram_offset, src1_span),
            ("td.src2_sram_span", self.src2_sram_offset, src2_span),
            ("td.dst_sram_span", self.dst_sram_offset, Some(dst_span)),
        ] {
            if let Some(len) = span {
                let end = u64::from(off)
                    .checked_add(len)
                    .ok_or(HwxError::BoundsExceeded {
                        context: field,
                        value: u64::MAX,
                        limit: H14_SRAM_BYTES as u64,
                    })?;
                if end > H14_SRAM_BYTES as u64 {
                    return Err(HwxError::SramLimitExceeded {
                        required_bytes: end,
                        limit_bytes: H14_SRAM_BYTES as u64,
                    });
                }
            }
        }

        Ok(())
    }

    /// Compute conservative minimum guaranteed `ane_padded_bytes` SRAM spans for
    /// `(src0, src1, src2, dst)` using only the descriptor's own extents and dtypes.
    pub fn min_operand_sram_spans(&self) -> Result<(u64, Option<u64>, Option<u64>, u64), HwxError> {
        let out_shape = TensorShape::nchw(
            self.dim_n as usize,
            self.dim_c as usize,
            self.dim_h as usize,
            self.dim_w as usize,
        );
        let full_out_numel = out_shape.numel().ok_or(HwxError::BoundsExceeded {
            context: "td.out_numel",
            value: u64::MAX,
            limit: usize::MAX as u64,
        })?;
        let full_out_bytes = out_shape
            .ane_padded_bytes(self.output_dtype)
            .ok_or(HwxError::BoundsExceeded {
                context: "td.dst_bytes",
                value: u64::MAX,
                limit: H14_SRAM_BYTES as u64,
            })?;
        let tm = self.tile_m_len as usize;
        let tn = self.tile_n_len as usize;
        let tk = self.tile_k_len as usize;

        // Take the minimum of all finite candidate byte spans, mapping `None` (usize overflow)
        // to `usize::MAX` and failing cleanly if every candidate overflows (never falling back to 64 B).
        let min_span = |candidates: &[Option<usize>], ctx: &'static str| -> Result<u64, HwxError> {
            let mut best: Option<usize> = None;
            for &cand in candidates {
                if let Some(bytes) = cand {
                    best = Some(match best {
                        Some(cur) => cur.min(bytes),
                        None => bytes,
                    });
                }
            }
            let raw = best.ok_or(HwxError::BoundsExceeded {
                context: ctx,
                value: u64::MAX,
                limit: H14_SRAM_BYTES as u64,
            })?;
            Ok(raw.max(H14_SRAM_ALIGN_BYTES) as u64)
        };

        match self.opcode {
            OpOpcode::MatMulConv1x1 => {
                let is_conv1x1 = (self.subop_flags & 0x01) == 0;
                let batch = if is_conv1x1 {
                    out_shape.n
                } else {
                    out_shape
                        .n
                        .checked_mul(out_shape.c)
                        .ok_or(HwxError::BoundsExceeded {
                            context: "td.mm.batch",
                            value: u64::MAX,
                            limit: usize::MAX as u64,
                        })?
                };
                let m_full = if is_conv1x1 {
                    out_shape
                        .h
                        .checked_mul(out_shape.w)
                        .ok_or(HwxError::BoundsExceeded {
                            context: "td.mm.m_full",
                            value: u64::MAX,
                            limit: usize::MAX as u64,
                        })?
                } else {
                    out_shape.h
                };
                let n_full = if is_conv1x1 { out_shape.c } else { out_shape.w };
                let k_full = self.aux_k_or_stride as usize;
                let cur_m = tm.min(m_full).max(1);
                let cur_n = tn.min(n_full).max(1);
                let cur_k = tk.min(k_full).max(1);

                let dst_tile =
                    TensorShape::nchw(batch, 1, cur_m, cur_n).ane_padded_bytes(self.output_dtype);
                let dst_fused_w = TensorShape::nchw(
                    out_shape.n,
                    out_shape.c,
                    out_shape.h,
                    out_shape.w.min(tm).max(1),
                )
                .ane_padded_bytes(self.output_dtype);
                let dst_fused_h = TensorShape::nchw(
                    out_shape.n,
                    out_shape.c,
                    out_shape.h.min(tm).max(1),
                    out_shape.w,
                )
                .ane_padded_bytes(self.output_dtype);
                let dst_span = min_span(
                    &[Some(full_out_bytes), dst_tile, dst_fused_w, dst_fused_h],
                    "td.mm.dst_span",
                )?;

                let src0_tile =
                    TensorShape::nchw(batch, 1, cur_m, cur_k).ane_padded_bytes(self.input_dtype);
                let src0_span = if is_conv1x1 {
                    let src0_full =
                        TensorShape::nchw(out_shape.n, k_full, out_shape.h, out_shape.w)
                            .ane_padded_bytes(self.input_dtype);
                    let src0_fused_w = TensorShape::nchw(
                        out_shape.n,
                        k_full,
                        out_shape.h,
                        out_shape.w.min(tm).max(1),
                    )
                    .ane_padded_bytes(self.input_dtype);
                    let src0_fused_h = TensorShape::nchw(
                        out_shape.n,
                        k_full,
                        out_shape.h.min(tm).max(1),
                        out_shape.w,
                    )
                    .ane_padded_bytes(self.input_dtype);
                    min_span(
                        &[src0_full, src0_tile, src0_fused_w, src0_fused_h],
                        "td.mm.src0_span",
                    )?
                } else {
                    let src0_full =
                        TensorShape::nchw(out_shape.n, out_shape.c, out_shape.h, k_full)
                            .ane_padded_bytes(self.input_dtype);
                    let src0_fused_h = TensorShape::nchw(
                        out_shape.n,
                        out_shape.c,
                        out_shape.h.min(tm).max(1),
                        k_full,
                    )
                    .ane_padded_bytes(self.input_dtype);
                    min_span(&[src0_full, src0_tile, src0_fused_h], "td.mm.src0_span")?
                };

                let src1_full =
                    TensorShape::conv1x1_weight(n_full, k_full).ane_padded_bytes(DType::Int8);
                let src1_tile =
                    TensorShape::nchw(1, 1, cur_n, cur_k).ane_padded_bytes(DType::Int8);
                let src1_span = Some(min_span(&[src1_full, src1_tile], "td.mm.src1_span")?);

                let src2_span = if self.src2_tensor_id != HWX_NO_ID {
                    Some(min_span(
                        &[TensorShape::channel_vec(cur_n).ane_padded_bytes(DType::Int8)],
                        "td.mm.src2_span",
                    )?)
                } else {
                    None
                };
                Ok((src0_span, src1_span, src2_span, dst_span))
            }
            OpOpcode::DepthwiseConv1d => {
                let cur_c = tn.min(out_shape.c).max(1);
                let cur_w = tm.min(out_shape.w).max(1);
                let cur_h = out_shape.h.min(tm).max(1);
                let dst_tile = TensorShape::nchw(out_shape.n, cur_c, out_shape.h, cur_w)
                    .ane_padded_bytes(self.output_dtype);
                let dst_fused_h = TensorShape::nchw(out_shape.n, out_shape.c, cur_h, out_shape.w)
                    .ane_padded_bytes(self.output_dtype);
                let dst_span = min_span(
                    &[Some(full_out_bytes), dst_tile, dst_fused_h],
                    "td.dw.dst_span",
                )?;
                let src0_c = TensorShape::nchw(out_shape.n, cur_c, out_shape.h, 1)
                    .ane_padded_bytes(self.input_dtype);
                let src0_h = TensorShape::nchw(out_shape.n, out_shape.c, cur_h, 1)
                    .ane_padded_bytes(self.input_dtype);
                let src0_span = min_span(&[src0_c, src0_h], "td.dw.src0_span")?;
                let src1_span = Some(min_span(
                    &[TensorShape::nchw(
                        cur_c,
                        1,
                        1,
                        (self.aux_k_or_stride as usize).max(1),
                    )
                    .ane_padded_bytes(DType::Int8)],
                    "td.dw.src1_span",
                )?);
                let src2_span = if self.src2_tensor_id != HWX_NO_ID {
                    Some(min_span(
                        &[TensorShape::channel_vec(cur_c).ane_padded_bytes(DType::Int8)],
                        "td.dw.src2_span",
                    )?)
                } else {
                    None
                };
                Ok((src0_span, src1_span, src2_span, dst_span))
            }
            OpOpcode::LayerNorm
            | OpOpcode::Softmax
            | OpOpcode::Activation
            | OpOpcode::ResidualAdd => {
                let slice_elems = tm.saturating_mul(tn).min(full_out_numel).max(1);
                let min_for_dtype = |dt: DType, ctx: &'static str| -> Result<u64, HwxError> {
                    let full = out_shape.ane_padded_bytes(dt);
                    let fused_w = TensorShape::nchw(
                        out_shape.n,
                        out_shape.c,
                        out_shape.h,
                        out_shape.w.min(tm).max(1),
                    )
                    .ane_padded_bytes(dt);
                    let fused_h = TensorShape::nchw(
                        out_shape.n,
                        out_shape.c,
                        out_shape.h.min(tm).max(1),
                        out_shape.w,
                    )
                    .ane_padded_bytes(dt);
                    let flat_slice = TensorShape::nchw(1, 1, 1, slice_elems).ane_padded_bytes(dt);
                    min_span(&[full, fused_w, fused_h, flat_slice], ctx)
                };
                let src0_span = min_for_dtype(self.input_dtype, "td.elem.src0_span")?;
                let dst_span = min_for_dtype(self.output_dtype, "td.elem.dst_span")?;
                let src1_span =
                    (self.src1_tensor_id != HWX_NO_ID).then_some(H14_SRAM_ALIGN_BYTES as u64);
                let src2_span =
                    (self.src2_tensor_id != HWX_NO_ID).then_some(H14_SRAM_ALIGN_BYTES as u64);
                Ok((src0_span, src1_span, src2_span, dst_span))
            }
            OpOpcode::FlashAttention => {
                let batch = out_shape.n;
                let h_q = out_shape.c;
                let s_q = out_shape.h;
                let d_head = out_shape.w;
                let s_kv = (self.aux_k_or_stride as usize).max(1);
                let h_kv = (((self.param1_bits >> 16) & 0xffff) as usize).max(1);
                let gqa_ratio = (h_q / h_kv).max(1);

                let cur_br = tm.min(s_q).max(1);
                let cur_hg = tn.min(h_q).max(1);
                let cur_hkv = (cur_hg / gqa_ratio).max(1);
                let cur_bc = tk.min(s_kv).max(1);

                let q_full = out_shape.ane_padded_bytes(self.input_dtype);
                let q_tile = TensorShape::nchw(batch, cur_hg, cur_br, d_head)
                    .ane_padded_bytes(self.input_dtype);
                let src0_span = min_span(&[q_full, q_tile], "td.fa.src0_span")?;

                // K/V may be Int8 or Fp16 (or Fp32 when Q is Fp32); use minimum valid elem dtype.
                let min_kv_dtype = if self.input_dtype == DType::Fp32 {
                    DType::Fp32
                } else {
                    DType::Int8
                };
                let kv_full = TensorShape::nchw(batch, h_kv, s_kv, d_head)
                    .ane_padded_bytes(min_kv_dtype);
                let kv_tile = TensorShape::nchw(batch, cur_hkv, cur_bc, d_head)
                    .ane_padded_bytes(min_kv_dtype);
                let kv_span = min_span(&[kv_full, kv_tile], "td.fa.kv_span")?;

                let dst_tile = TensorShape::nchw(batch, cur_hg, cur_br, d_head)
                    .ane_padded_bytes(self.output_dtype);
                let dst_span = min_span(&[Some(full_out_bytes), dst_tile], "td.fa.dst_span")?;
                Ok((src0_span, Some(kv_span), Some(kv_span), dst_span))
            }
            OpOpcode::QuantizedMatMul => {
                let is_conv1x1 = (self.subop_flags & 0x01) == 0;
                let asym = (self.subop_flags & (1 << 2)) != 0;
                let sz_planes = if asym { 2 } else { 1 };
                let group_size =
                    QuantGroupSize::from_u8((self.subop_flags >> 3) & 0x03).unwrap_or(QuantGroupSize::G64);
                let batch = if is_conv1x1 {
                    out_shape.n
                } else {
                    out_shape
                        .n
                        .checked_mul(out_shape.c)
                        .ok_or(HwxError::BoundsExceeded {
                            context: "td.qmm.batch",
                            value: u64::MAX,
                            limit: usize::MAX as u64,
                        })?
                };
                let m_full = if is_conv1x1 {
                    out_shape
                        .h
                        .checked_mul(out_shape.w)
                        .ok_or(HwxError::BoundsExceeded {
                            context: "td.qmm.m_full",
                            value: u64::MAX,
                            limit: usize::MAX as u64,
                        })?
                } else {
                    out_shape.h
                };
                let n_full = if is_conv1x1 { out_shape.c } else { out_shape.w };
                let k_full = (self.aux_k_or_stride as usize).max(2);
                let cur_m = tm.min(m_full).max(1);
                let cur_n = tn.min(n_full).max(1);
                let cur_k = tk.min(k_full).max(1);

                let dst_tile =
                    TensorShape::nchw(batch, 1, cur_m, cur_n).ane_padded_bytes(self.output_dtype);
                let dst_fused_w = TensorShape::nchw(
                    out_shape.n,
                    out_shape.c,
                    out_shape.h,
                    out_shape.w.min(tm).max(1),
                )
                .ane_padded_bytes(self.output_dtype);
                let dst_fused_h = TensorShape::nchw(
                    out_shape.n,
                    out_shape.c,
                    out_shape.h.min(tm).max(1),
                    out_shape.w,
                )
                .ane_padded_bytes(self.output_dtype);
                let dst_span = min_span(
                    &[Some(full_out_bytes), dst_tile, dst_fused_w, dst_fused_h],
                    "td.qmm.dst_span",
                )?;

                let src0_tile =
                    TensorShape::nchw(batch, 1, cur_m, cur_k).ane_padded_bytes(self.input_dtype);
                let src0_span = if is_conv1x1 {
                    let src0_full =
                        TensorShape::nchw(out_shape.n, k_full, out_shape.h, out_shape.w)
                            .ane_padded_bytes(self.input_dtype);
                    let src0_fused_w = TensorShape::nchw(
                        out_shape.n,
                        k_full,
                        out_shape.h,
                        out_shape.w.min(tm).max(1),
                    )
                    .ane_padded_bytes(self.input_dtype);
                    let src0_fused_h = TensorShape::nchw(
                        out_shape.n,
                        k_full,
                        out_shape.h.min(tm).max(1),
                        out_shape.w,
                    )
                    .ane_padded_bytes(self.input_dtype);
                    min_span(
                        &[src0_full, src0_tile, src0_fused_w, src0_fused_h],
                        "td.qmm.src0_span",
                    )?
                } else {
                    let src0_full =
                        TensorShape::nchw(out_shape.n, out_shape.c, out_shape.h, k_full)
                            .ane_padded_bytes(self.input_dtype);
                    let src0_fused_h = TensorShape::nchw(
                        out_shape.n,
                        out_shape.c,
                        out_shape.h.min(tm).max(1),
                        k_full,
                    )
                    .ane_padded_bytes(self.input_dtype);
                    min_span(&[src0_full, src0_tile, src0_fused_h], "td.qmm.src0_span")?
                };

                let q4_dt = if asym { DType::UInt4Asym } else { DType::Int4Sym };
                let src1_full = TensorShape::conv1x1_weight(n_full, k_full).ane_padded_bytes(q4_dt);
                let src1_tile = TensorShape::nchw(1, 1, cur_n, cur_k).ane_padded_bytes(q4_dt);
                let src1_span = Some(min_span(&[src1_full, src1_tile], "td.qmm.src1_span")?);

                let g = group_size.resolve(k_full).max(1);
                let full_groups = (k_full / g).max(1);
                let tile_groups = match group_size {
                    QuantGroupSize::PerChannel => 1,
                    _ => (cur_k / g).max(1),
                };
                let sz_full = TensorShape::nchw(1, full_groups, sz_planes, n_full)
                    .ane_padded_bytes(DType::Fp16);
                let sz_tile = TensorShape::nchw(1, tile_groups, sz_planes, cur_n)
                    .ane_padded_bytes(DType::Fp16);
                let src2_span = Some(min_span(&[sz_full, sz_tile], "td.qmm.src2_span")?);

                Ok((src0_span, src1_span, src2_span, dst_span))
            }
        }
    }

    /// Reconstruct the exact [`H14Op`] encoded inside this Task Descriptor.
    pub fn to_h14_op(&self) -> Result<H14Op, HwxError> {
        self.validate()?;
        let op = match self.opcode {
            OpOpcode::MatMulConv1x1 => H14Op::MatMulConv1x1(MatMulConv1x1Op {
                form: MatMulForm::from_u8(self.subop_flags & 0x01).unwrap_or(MatMulForm::Conv1x1),
                input: TensorId(self.src0_tensor_id),
                weight: TensorId(self.src1_tensor_id),
                bias: (self.src2_tensor_id != HWX_NO_ID).then_some(TensorId(self.src2_tensor_id)),
                output: TensorId(self.dst_tensor_id),
                transpose_rhs: (self.subop_flags & (1 << 1)) != 0,
                weight_scale: f32::from_bits(self.param0_bits),
                accumulate_fp32: (self.subop_flags & (1 << 2)) != 0,
            }),
            OpOpcode::LayerNorm => H14Op::LayerNorm(LayerNormOp {
                input: TensorId(self.src0_tensor_id),
                gamma: (self.src1_tensor_id != HWX_NO_ID).then_some(TensorId(self.src1_tensor_id)),
                beta: (self.src2_tensor_id != HWX_NO_ID).then_some(TensorId(self.src2_tensor_id)),
                output: TensorId(self.dst_tensor_id),
                axis: TensorAxis::from_u8(self.subop_flags & 0x03).unwrap_or(TensorAxis::C),
                eps: f32::from_bits(self.param0_bits),
                rms_norm: (self.subop_flags & (1 << 2)) != 0,
            }),
            OpOpcode::Activation => {
                let raw_kind = (self.subop_flags & 0x03) | (((self.subop_flags >> 5) & 0x01) << 2);
                H14Op::Activation(ActivationOp {
                    kind: ActivationKind::from_u8(raw_kind).unwrap_or(ActivationKind::GeluExact),
                    approx: ActivationApprox::from_u8((self.subop_flags >> 2) & 0x03)
                        .unwrap_or(ActivationApprox::ExactFp32),
                    input: TensorId(self.src0_tensor_id),
                    output: TensorId(self.dst_tensor_id),
                })
            }
            OpOpcode::Softmax => H14Op::Softmax(SoftmaxOp {
                input: TensorId(self.src0_tensor_id),
                output: TensorId(self.dst_tensor_id),
                axis: TensorAxis::from_u8(self.subop_flags & 0x03).unwrap_or(TensorAxis::W),
                scale: f32::from_bits(self.param0_bits),
                causal_mask: (self.subop_flags & (1 << 2)) != 0,
            }),
            OpOpcode::ResidualAdd => H14Op::ResidualAdd(ResidualAddOp {
                lhs: TensorId(self.src0_tensor_id),
                rhs: TensorId(self.src1_tensor_id),
                output: TensorId(self.dst_tensor_id),
                alpha: f32::from_bits(self.param0_bits),
                beta: f32::from_bits(self.param1_bits),
                allow_inplace_lhs: (self.subop_flags & (1 << 0)) != 0,
            }),
            OpOpcode::DepthwiseConv1d => H14Op::DepthwiseConv1d(DepthwiseConv1dOp {
                input: TensorId(self.src0_tensor_id),
                weight: TensorId(self.src1_tensor_id),
                bias: (self.src2_tensor_id != HWX_NO_ID).then_some(TensorId(self.src2_tensor_id)),
                output: TensorId(self.dst_tensor_id),
                kernel_size: self.aux_k_or_stride as usize,
                stride: (self.param0_bits & 0xffff) as usize,
                padding: ((self.param0_bits >> 16) & 0xffff) as usize,
                dilation: self.param1_bits as usize,
                causal: (self.subop_flags & (1 << 2)) != 0,
                accumulate_fp32: (self.subop_flags & (1 << 0)) != 0,
            }),
            OpOpcode::FlashAttention => H14Op::FlashAttention(FlashAttentionOp {
                q: TensorId(self.src0_tensor_id),
                k: TensorId(self.src1_tensor_id),
                v: TensorId(self.src2_tensor_id),
                output: TensorId(self.dst_tensor_id),
                scale: f32::from_bits(self.param0_bits),
                mask: AttentionMaskKind::from_u8(self.subop_flags & 0x03)
                    .unwrap_or(AttentionMaskKind::None),
                window_or_chunk_size: (self.param1_bits & 0xffff) as u16,
                accumulate_fp32: (self.subop_flags & (1 << 2)) != 0,
                alibi_slopes: (self.subop_flags & (1 << 6)) != 0,
            }),
            OpOpcode::QuantizedMatMul => H14Op::QuantizedMatMul(QuantizedMatMulOp {
                form: MatMulForm::from_u8(self.subop_flags & 0x01).unwrap_or(MatMulForm::Conv1x1),
                input: TensorId(self.src0_tensor_id),
                weight_q4: TensorId(self.src1_tensor_id),
                scale_zero: TensorId(self.src2_tensor_id),
                output: TensorId(self.dst_tensor_id),
                group_size: QuantGroupSize::from_u8((self.subop_flags >> 3) & 0x03)
                    .unwrap_or(QuantGroupSize::G64),
                transpose_rhs: (self.subop_flags & (1 << 1)) != 0,
                act_scale: f32::from_bits(self.param0_bits),
                weight_global_scale: f32::from_bits(self.param1_bits),
                accumulate_fp32: (self.subop_flags & (1 << 5)) != 0,
            }),
        };
        Ok(op)
    }

    /// Serialize this Task Descriptor into its exact `128 B` (`32 x u32` LE) hardware word image.
    pub fn encode(&self) -> Result<[u8; HWX_TD_SIZE_BYTES], HwxError> {
        self.validate()?;
        let ctrl_word: u32 = u32::from(self.opcode as u8)
            | (u32::from(self.subop_flags) << 8)
            | (u32::from(self.input_dtype as u8) << 16)
            | (u32::from(self.output_dtype as u8) << 20)
            | (u32::from(self.td_flags) << 24);

        let words: [u32; HWX_TD_WORDS - 1] = [
            HWX_TD_MAGIC,             // 0
            ctrl_word,                // 1
            self.td_index,            // 2
            self.node_id,             // 3
            self.tile_index,          // 4
            self.next_td_offset,      // 5
            self.src0_tensor_id,      // 6
            self.src1_tensor_id,      // 7
            self.src2_tensor_id,      // 8
            self.dst_tensor_id,       // 9
            self.src0_sram_offset,    // 10
            self.src1_sram_offset,    // 11
            self.src2_sram_offset,    // 12
            self.dst_sram_offset,     // 13
            self.scratch_sram_offset, // 14
            self.scratch_sram_bytes,  // 15
            self.dim_n,               // 16
            self.dim_c,               // 17
            self.dim_h,               // 18
            self.dim_w,               // 19
            self.aux_k_or_stride,     // 20
            self.tile_m_start,        // 21
            self.tile_m_len,          // 22
            self.tile_n_start,        // 23
            self.tile_n_len,          // 24
            self.tile_k_start,        // 25
            self.tile_k_len,          // 26
            self.param0_bits,         // 27
            self.param1_bits,         // 28
            self.dma_in_bytes,        // 29
            self.dma_out_bytes,       // 30
        ];

        let mut out = [0u8; HWX_TD_SIZE_BYTES];
        for (i, w) in words.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        let crc = crc32_ieee(&out[0..HWX_TD_SIZE_BYTES - 4]);
        out[HWX_TD_SIZE_BYTES - 4..HWX_TD_SIZE_BYTES].copy_from_slice(&crc.to_le_bytes());
        Ok(out)
    }

    /// Decode and strictly validate one `128 B` Task Descriptor byte slice (including CRC-32).
    pub fn decode(bytes: &[u8]) -> Result<Self, HwxError> {
        if bytes.len() != HWX_TD_SIZE_BYTES {
            return Err(HwxError::InvalidLength {
                context: "H14TaskDescriptor",
                actual: bytes.len(),
                expected: HWX_TD_SIZE_BYTES,
            });
        }
        let magic = read_u32_le(bytes, 0);
        if magic != HWX_TD_MAGIC {
            return Err(HwxError::InvalidMagic {
                context: "H14TaskDescriptor",
                found: magic,
                expected: HWX_TD_MAGIC,
            });
        }
        let expected_crc = read_u32_le(bytes, HWX_TD_SIZE_BYTES - 4);
        let actual_crc = crc32_ieee(&bytes[0..HWX_TD_SIZE_BYTES - 4]);
        if expected_crc != actual_crc {
            return Err(HwxError::ChecksumMismatch {
                context: "H14TaskDescriptor",
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        let ctrl_word = read_u32_le(bytes, 4);
        let td_index = read_u32_le(bytes, 8);
        let raw_opcode = (ctrl_word & 0xff) as u8;
        let opcode = OpOpcode::from_u8(raw_opcode).ok_or_else(|| HwxError::InvalidTaskDescriptor {
            td_index: td_index as usize,
            detail: format!("unknown OpOpcode 0x{raw_opcode:02x}"),
        })?;
        let subop_flags = ((ctrl_word >> 8) & 0xff) as u8;
        let raw_in_dtype = ((ctrl_word >> 16) & 0x0f) as u8;
        let input_dtype = DType::from_u8(raw_in_dtype).ok_or_else(|| {
            HwxError::InvalidTaskDescriptor {
                td_index: td_index as usize,
                detail: format!("unknown input DType {raw_in_dtype}"),
            }
        })?;
        let raw_out_dtype = ((ctrl_word >> 20) & 0x0f) as u8;
        let output_dtype = DType::from_u8(raw_out_dtype).ok_or_else(|| {
            HwxError::InvalidTaskDescriptor {
                td_index: td_index as usize,
                detail: format!("unknown output DType {raw_out_dtype}"),
            }
        })?;
        let td_flags = ((ctrl_word >> 24) & 0xff) as u8;

        let td = Self {
            td_index,
            node_id: read_u32_le(bytes, 12),
            tile_index: read_u32_le(bytes, 16),
            opcode,
            subop_flags,
            input_dtype,
            output_dtype,
            td_flags,
            next_td_offset: read_u32_le(bytes, 20),
            src0_tensor_id: read_u32_le(bytes, 24),
            src1_tensor_id: read_u32_le(bytes, 28),
            src2_tensor_id: read_u32_le(bytes, 32),
            dst_tensor_id: read_u32_le(bytes, 36),
            src0_sram_offset: read_u32_le(bytes, 40),
            src1_sram_offset: read_u32_le(bytes, 44),
            src2_sram_offset: read_u32_le(bytes, 48),
            dst_sram_offset: read_u32_le(bytes, 52),
            scratch_sram_offset: read_u32_le(bytes, 56),
            scratch_sram_bytes: read_u32_le(bytes, 60),
            dim_n: read_u32_le(bytes, 64),
            dim_c: read_u32_le(bytes, 68),
            dim_h: read_u32_le(bytes, 72),
            dim_w: read_u32_le(bytes, 76),
            aux_k_or_stride: read_u32_le(bytes, 80),
            tile_m_start: read_u32_le(bytes, 84),
            tile_m_len: read_u32_le(bytes, 88),
            tile_n_start: read_u32_le(bytes, 92),
            tile_n_len: read_u32_le(bytes, 96),
            tile_k_start: read_u32_le(bytes, 100),
            tile_k_len: read_u32_le(bytes, 104),
            param0_bits: read_u32_le(bytes, 108),
            param1_bits: read_u32_le(bytes, 112),
            dma_in_bytes: read_u32_le(bytes, 116),
            dma_out_bytes: read_u32_le(bytes, 120),
        };
        td.validate()?;
        Ok(td)
    }

    /// Return the IEEE CRC-32 computed over words `0..31` of this Task Descriptor.
    pub fn crc32(&self) -> Result<u32, HwxError> {
        let raw = self.encode()?;
        Ok(read_u32_le(&raw, HWX_TD_SIZE_BYTES - 4))
    }
}

/// Encode a contiguous sequence of [`H14TaskDescriptor`]s into raw Operation section bytes,
/// verifying monotonic `td_index` and strict chaining (`next_td_offset` + `TD_FLAG_FINAL`).
pub fn encode_td_stream(tds: &[H14TaskDescriptor]) -> Result<Vec<u8>, HwxError> {
    if tds.is_empty() || tds.len() > HWX_MAX_TD_COUNT {
        return Err(HwxError::BoundsExceeded {
            context: "td_count",
            value: tds.len() as u64,
            limit: HWX_MAX_TD_COUNT as u64,
        });
    }
    let total_bytes = tds
        .len()
        .checked_mul(HWX_TD_SIZE_BYTES)
        .ok_or(HwxError::BoundsExceeded {
            context: "td_stream_bytes",
            value: u64::MAX,
            limit: HWX_MAX_BINARY_BYTES as u64,
        })?;
    let mut out = Vec::with_capacity(total_bytes);
    for (idx, td) in tds.iter().enumerate() {
        validate_td_stream_position(td, idx, tds.len())?;
        let raw = td.encode()?;
        out.extend_from_slice(&raw);
    }
    Ok(out)
}

/// Decode and validate a contiguous `128 B`-strided [`H14TaskDescriptor`] byte stream.
pub fn decode_td_stream(bytes: &[u8]) -> Result<Vec<H14TaskDescriptor>, HwxError> {
    if bytes.is_empty() || !bytes.len().is_multiple_of(HWX_TD_SIZE_BYTES) {
        return Err(HwxError::AlignmentViolation {
            context: "td_stream",
            value: bytes.len() as u64,
            align: HWX_TD_SIZE_BYTES as u64,
        });
    }
    let count = bytes.len() / HWX_TD_SIZE_BYTES;
    if count > HWX_MAX_TD_COUNT {
        return Err(HwxError::BoundsExceeded {
            context: "td_count",
            value: count as u64,
            limit: HWX_MAX_TD_COUNT as u64,
        });
    }
    let mut out = Vec::with_capacity(count);
    for idx in 0..count {
        let start = idx * HWX_TD_SIZE_BYTES;
        let td = H14TaskDescriptor::decode(&bytes[start..start + HWX_TD_SIZE_BYTES])?;
        validate_td_stream_position(&td, idx, count)?;
        out.push(td);
    }
    Ok(out)
}

fn validate_td_stream_position(
    td: &H14TaskDescriptor,
    idx: usize,
    total: usize,
) -> Result<(), HwxError> {
    if td.td_index as usize != idx {
        return Err(HwxError::InvalidTaskDescriptor {
            td_index: idx,
            detail: format!("non-monotonic td_index={} at slot {}", td.td_index, idx),
        });
    }
    let is_last = idx + 1 == total;
    let has_final = (td.td_flags & TD_FLAG_FINAL) != 0;
    let has_chain = (td.td_flags & TD_FLAG_CHAIN_NEXT) != 0;
    if is_last {
        if !has_final || has_chain || td.next_td_offset != 0 {
            return Err(HwxError::InvalidTaskDescriptor {
                td_index: idx,
                detail: "final TD must set TD_FLAG_FINAL, clear TD_FLAG_CHAIN_NEXT, and set next_td_offset=0".to_string(),
            });
        }
    } else if has_final || !has_chain {
        return Err(HwxError::InvalidTaskDescriptor {
            td_index: idx,
            detail: "non-final TD must clear TD_FLAG_FINAL and set TD_FLAG_CHAIN_NEXT".to_string(),
        });
    } else {
        let expected_next = ((idx + 1) * HWX_TD_SIZE_BYTES) as u32;
        if td.next_td_offset != expected_next {
            return Err(HwxError::InvalidTaskDescriptor {
                td_index: idx,
                detail: format!(
                    "next_td_offset={} != expected {}",
                    td.next_td_offset, expected_next
                ),
            });
        }
    }
    Ok(())
}

// ============================================================================
// Decoded HWX Container & Section Data Structures
// ============================================================================

/// Parsed `64 B` HWX container header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HwxHeader {
    pub format_version: u16,
    pub header_size: u16,
    pub abi_version: u32,
    pub chip_family: u32,
    pub section_count: u32,
    pub td_count: u32,
    pub td_size: u32,
    pub flags: u32,
    pub peak_sram_bytes: u32,
    pub agx_gpu_vram_bytes: u32,
    pub io_bind_count: u32,
    pub generic_bind_count: u32,
    pub total_size: u64,
    pub payload_crc32: u32,
    pub header_crc32: u32,
}

/// Parsed `32 B` section directory entry inside an HWX container.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HwxSectionHeader {
    pub kind: HwxSectionKind,
    pub align: u32,
    pub file_offset: u64,
    pub size: u64,
    pub entry_count: u32,
    pub section_crc32: u32,
}

/// Parsed tensor directory entry from Section 1 (`Generic`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HwxTensorRecord {
    pub tensor_id: TensorId,
    pub shape: TensorShape,
    pub dtype: DType,
    pub role: MemoryRole,
    pub memory_space: MemorySpace,
    pub sram_bytes: u32,
    pub host_bo_bytes: u64,
    pub weight_index: Option<u32>,
}

/// Parsed Section 1 (`__TEXT,__generic`) payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HwxGenericSection {
    pub graph_name: String,
    pub node_count: u32,
    pub total_flops: u64,
    pub sram_budget_bytes: u32,
    pub host_bo_total_bytes: u64,
    pub opcode_mask: u32,
    pub tensors: Vec<HwxTensorRecord>,
    pub inputs: Vec<TensorId>,
    pub outputs: Vec<TensorId>,
}

/// Parsed `64 B` tile procedure entry from Section 3 (`__TEXT,__procedure`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HwxTileRecord {
    pub tile_index: u32,
    pub op_start: u32,
    pub op_end: u32,
    pub m_start: u32,
    pub m_len: u32,
    pub n_start: u32,
    pub n_len: u32,
    pub k_start: u32,
    pub k_len: u32,
    pub accumulate_partial: bool,
    pub peak_sram_bytes: u32,
    pub dma_in_bytes: u32,
    pub dma_out_bytes: u32,
    pub first_td_index: u32,
    pub td_count: u32,
    /// Physical SRAM bank base offset (`0` for Bank 0; `per_tile_budget` for Bank 1 in PingPong).
    pub sram_bank_base_offset: u32,
}

/// Parsed `64 B` Section 4 (`__TEXT,__text_props`) dispatch & cost-model properties.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HwxTextProperties {
    pub default_priority: u32,
    pub default_timeout_ms: u32,
    pub sram_align_bytes: u32,
    pub host_bo_align_bytes: u32,
    pub estimated_compute_us: u64,
    pub estimated_dart_flush_us: u64,
    pub island_min_us: u64,
    pub dart_max_ratio_pct: u32,
    pub property_flags: u32,
    pub sram_budget_bytes: u32,
    pub hard_sram_limit_bytes: u32,
}

/// Parsed static weight tensor blob entry from Section 5 (`__DATA_CONST,__weights`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HwxWeightBlob {
    pub tensor_id: TensorId,
    pub dtype: DType,
    pub elem_count: u32,
    pub byte_offset: u32,
    pub data: Vec<u8>,
    pub crc32: u32,
}

/// Parsed Section 5 (`__DATA_CONST,__weights`) payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HwxWeightsSection {
    pub primary_dtype: DType,
    pub weights: Vec<HwxWeightBlob>,
}

/// Parsed `48 B` SRAM allocation entry from Section 7 (`__DATA,__sram_plan`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HwxSramAllocRecord {
    pub buffer_id: u32,
    pub tensor_id: Option<TensorId>,
    pub owner_node: Option<NodeId>,
    pub kind: BufferKind,
    pub sram_offset: u32,
    pub raw_bytes: u32,
    pub aligned_bytes: u32,
    pub start_step: u32,
    pub end_step: u32,
    pub physical_slot_id: u32,
    pub aliased_from: Option<u32>,
}

/// Parsed Section 7 (`__DATA,__sram_plan`) payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HwxSramPlanSection {
    pub peak_sram_bytes: u32,
    pub sram_budget_bytes: u32,
    pub allocations: Vec<HwxSramAllocRecord>,
}

/// Owned, pointer-safe live `ane_t6021` (`DRM_ANE_ABI_V2`) UAPI request plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UapiProgramPlan {
    pub program_bo_handle: u32,
    pub program_bo_size: u64,
    pub sections: Vec<DrmAneSection>,
    pub generic_binds: Vec<DrmAneGenericBind>,
    pub exec_io: Vec<DrmAneExecIo>,
    pub priority: u32,
    pub timeout_ms: u32,
}

impl UapiProgramPlan {
    /// Validate every embedded `DrmAneSection`, `DrmAneGenericBind`, and `DrmAneExecIo`.
    pub fn validate(&self) -> Result<(), HwxError> {
        let bo_req = self.build_bo_init_request()?;
        if !bo_req.is_m2_page_aligned() {
            return Err(HwxError::AlignmentViolation {
                context: "drm_ane_bo_init.size",
                value: bo_req.size,
                align: M2_PAGE_SIZE as u64,
            });
        }
        if self.sections.is_empty() || self.sections.len() > HWX_MAX_SECTIONS {
            return Err(HwxError::BoundsExceeded {
                context: "drm_ane_prog_load.section_count",
                value: self.sections.len() as u64,
                limit: HWX_MAX_SECTIONS as u64,
            });
        }
        let mut seen_ids = [false; HWX_MAX_SECTIONS + 1];
        for sec in &self.sections {
            sec.validate()?;
            if seen_ids[sec.id as usize] {
                return Err(HwxError::InvalidSectionTable(format!(
                    "duplicate DrmAneSection id={}",
                    sec.id
                )));
            }
            seen_ids[sec.id as usize] = true;
            let end = sec
                .offset
                .checked_add(sec.size)
                .ok_or(HwxError::BoundsExceeded {
                    context: "drm_ane_section.end",
                    value: u64::MAX,
                    limit: self.program_bo_size,
                })?;
            if end > self.program_bo_size {
                return Err(HwxError::BoundsExceeded {
                    context: "drm_ane_section.end",
                    value: end,
                    limit: self.program_bo_size,
                });
            }
        }
        if self.generic_binds.len() > HWX_MAX_BINDS {
            return Err(HwxError::BoundsExceeded {
                context: "drm_ane_prog_load.generic_count",
                value: self.generic_binds.len() as u64,
                limit: HWX_MAX_BINDS as u64,
            });
        }
        for bind in &self.generic_binds {
            bind.validate()?;
        }
        if self.exec_io.is_empty() || self.exec_io.len() > HWX_MAX_BINDS {
            return Err(HwxError::BoundsExceeded {
                context: "drm_ane_exec.count",
                value: self.exec_io.len() as u64,
                limit: HWX_MAX_BINDS as u64,
            });
        }
        for io in &self.exec_io {
            io.validate()?;
        }
        let _ = self.build_prog_load_ioctl()?;
        let _ = self.build_exec_ioctl(1, 1)?;
        Ok(())
    }

    /// Construct a `16 KiB` M2 page-aligned `DRM_IOCTL_ANE_BO_INIT` request for the HWX binary.
    pub fn build_bo_init_request(&self) -> Result<DrmAneBoInit, HwxError> {
        let req = DrmAneBoInit::new(self.program_bo_size);
        req.validate_request()?;
        if !req.is_m2_page_aligned() {
            return Err(HwxError::AlignmentViolation {
                context: "drm_ane_bo_init.size",
                value: req.size,
                align: M2_PAGE_SIZE as u64,
            });
        }
        Ok(req)
    }

    /// Construct a validated `DRM_IOCTL_ANE_PROG_LOAD` request pointing into `self`'s slices.
    pub fn build_prog_load_ioctl(&self) -> Result<DrmAneProgLoad, HwxError> {
        let req = DrmAneProgLoad::from_slices(&self.sections, &self.generic_binds);
        req.validate_request()?;
        Ok(req)
    }

    /// Construct a `DRM_IOCTL_ANE_PROC_CREATE` request for a loaded `prog_id`.
    #[must_use]
    pub const fn build_proc_create_ioctl(prog_id: u32) -> DrmAneProcCreate {
        DrmAneProcCreate::new(prog_id)
    }

    /// Construct a validated `DRM_IOCTL_ANE_EXEC` request pointing into `self.exec_io`.
    pub fn build_exec_ioctl(&self, prog_id: u32, proc_id: u32) -> Result<DrmAneExec, HwxError> {
        let req = DrmAneExec::from_io_slice(
            prog_id,
            proc_id,
            self.priority,
            self.timeout_ms,
            &self.exec_io,
        );
        req.validate_request()?;
        Ok(req)
    }
}

/// Fully decoded, integrity-verified representation of an H14G HWX binary container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedHwx {
    pub header: HwxHeader,
    pub section_headers: Vec<HwxSectionHeader>,
    pub generic: HwxGenericSection,
    pub task_descriptors: Vec<H14TaskDescriptor>,
    pub tiles: Vec<HwxTileRecord>,
    pub text_properties: HwxTextProperties,
    pub weights: Option<HwxWeightsSection>,
    pub exec_io: Vec<DrmAneExecIo>,
    pub generic_binds: Vec<DrmAneGenericBind>,
    pub sram_plan: HwxSramPlanSection,
}

impl DecodedHwx {
    /// Returns `true` iff decoded peak SRAM `<= 32 MiB` and AGX GPU VRAM is `0 B`.
    #[must_use]
    pub const fn fits_within_32mib_zero_vram(&self) -> bool {
        (self.header.peak_sram_bytes as usize) <= H14_HARD_SRAM_LIMIT_BYTES
            && self.header.agx_gpu_vram_bytes == 0
    }

    /// Return the exact [`TileStrategy`] recorded in Section 4 (`TextProperties`).
    #[must_use]
    pub const fn tile_strategy(&self) -> TileStrategy {
        let flags = self.text_properties.property_flags;
        if (flags & PROP_FLAG_STRATEGY_FUSED_W) != 0 {
            TileStrategy::FusedSpatial(TensorAxis::W)
        } else if (flags & PROP_FLAG_STRATEGY_FUSED_H) != 0 {
            TileStrategy::FusedSpatial(TensorAxis::H)
        } else if (flags & (PROP_FLAG_STRATEGY_PER_OP_3D | PROP_FLAG_IS_TILED)) != 0 {
            TileStrategy::PerOp3d
        } else {
            TileStrategy::Untiled
        }
    }

    /// Reconstruct an owned, validated `ane_t6021` ABI V2 [`UapiProgramPlan`] for `program_bo_handle`.
    pub fn to_uapi_program_plan(&self, program_bo_handle: u32) -> Result<UapiProgramPlan, HwxError> {
        if program_bo_handle == 0 {
            return Err(HwxError::InvalidConfig(
                "program_bo_handle must be >= 1".to_string(),
            ));
        }
        let program_bo_size = checked_align_up(self.header.total_size as usize, M2_PAGE_SIZE)
            .ok_or(HwxError::BoundsExceeded {
                context: "program_bo_size",
                value: self.header.total_size,
                limit: usize::MAX as u64,
            })? as u64;

        let mut sections = Vec::with_capacity(self.section_headers.len());
        for sh in &self.section_headers {
            let sec = DrmAneSection::new(sh.kind as u32, program_bo_handle, sh.size, sh.file_offset);
            sec.validate()?;
            sections.push(sec);
        }

        let plan = UapiProgramPlan {
            program_bo_handle,
            program_bo_size,
            sections,
            generic_binds: self.generic_binds.clone(),
            exec_io: self.exec_io.clone(),
            priority: self.text_properties.default_priority,
            timeout_ms: self.text_properties.default_timeout_ms,
        };
        plan.validate()?;
        Ok(plan)
    }

    /// Reconstruct a validated [`H14Graph`] losslessly from the decoded HWX binary.
    ///
    /// Restores every tensor descriptor, unpacks embedded FP16/FP32/INT8 weights from
    /// Section 5, and recovers all 5 Week-4 StencilANE operators from Section 2 TDs
    /// (deduplicating tiled operator repetitions while verifying parameter consistency).
    pub fn reconstruct_graph(&self) -> Result<H14Graph, HwxError> {
        let mut tensors = Vec::with_capacity(self.generic.tensors.len());
        for tr in &self.generic.tensors {
            let const_data_f32 = match tr.weight_index {
                None => None,
                Some(idx) => {
                    let ws = self.weights.as_ref().ok_or_else(|| HwxError::MalformedPayload {
                        section: "Weights",
                        detail: format!(
                            "tensor {} references weight_index={idx} but Section 5 is absent",
                            tr.tensor_id.0
                        ),
                    })?;
                    let blob = ws.weights.get(idx as usize).ok_or_else(|| {
                        HwxError::MalformedPayload {
                            section: "Weights",
                            detail: format!(
                                "weight_index={idx} out of range (len={})",
                                ws.weights.len()
                            ),
                        }
                    })?;
                    if blob.tensor_id != tr.tensor_id || blob.dtype != tr.dtype {
                        return Err(HwxError::MalformedPayload {
                            section: "Weights",
                            detail: format!(
                                "weight entry {idx} mismatches tensor {} metadata",
                                tr.tensor_id.0
                            ),
                        });
                    }
                    Some(unpack_weight_blob_to_f32(blob)?)
                }
            };

            tensors.push(TensorDesc {
                id: tr.tensor_id,
                name: format!("t{}", tr.tensor_id.0),
                shape: tr.shape,
                dtype: tr.dtype,
                role: tr.role,
                memory_space: tr.memory_space,
                const_data_f32,
            });
        }

        // Recover unique topological nodes from Task Descriptors (handling multi-tile repeats
        // and K-split biased MatMul where bias is only set on the final K-tile).
        let mut nodes_by_id: BTreeMap<NodeId, (H14Node, bool)> = BTreeMap::new();
        for td in &self.task_descriptors {
            let op = td.to_h14_op()?;
            let nid = NodeId(td.node_id);
            let is_last_k_mm = td.opcode == OpOpcode::MatMulConv1x1
                && (u64::from(td.tile_k_start) + u64::from(td.tile_k_len)
                    == u64::from(td.aux_k_or_stride));
            if let Some((existing, saw_final_k)) = nodes_by_id.get_mut(&nid) {
                if existing.op != op {
                    let k_split_bias_merge_ok = match (&mut existing.op, &op) {
                        (H14Op::MatMulConv1x1(em), H14Op::MatMulConv1x1(nm))
                            if em.form == nm.form
                                && em.input == nm.input
                                && em.weight == nm.weight
                                && em.output == nm.output
                                && em.transpose_rhs == nm.transpose_rhs
                                && em.weight_scale.to_bits() == nm.weight_scale.to_bits()
                                && em.accumulate_fp32 == nm.accumulate_fp32 =>
                        {
                            if is_last_k_mm {
                                if !*saw_final_k && em.bias.is_none() {
                                    em.bias = nm.bias;
                                    *saw_final_k = true;
                                    true
                                } else {
                                    em.bias == nm.bias
                                }
                            } else {
                                // Non-last K-tile must omit bias.
                                nm.bias.is_none()
                            }
                        }
                        _ => false,
                    };
                    if !k_split_bias_merge_ok {
                        return Err(HwxError::InvalidTaskDescriptor {
                            td_index: td.td_index as usize,
                            detail: format!(
                                "tiled TD for NodeId({}) disagrees with earlier tile op definition",
                                nid.0
                            ),
                        });
                    }
                } else if is_last_k_mm {
                    *saw_final_k = true;
                }
            } else {
                nodes_by_id.insert(
                    nid,
                    (
                        H14Node {
                            id: nid,
                            name: format!(
                                "n{}_{}",
                                nid.0,
                                td.opcode.mnemonic().to_ascii_lowercase()
                            ),
                            op,
                        },
                        is_last_k_mm,
                    ),
                );
            }
        }

        if nodes_by_id.len() != self.generic.node_count as usize {
            return Err(HwxError::MalformedPayload {
                section: "Operation",
                detail: format!(
                    "decoded {} unique nodes, but Generic header declared {}",
                    nodes_by_id.len(),
                    self.generic.node_count
                ),
            });
        }

        let graph = H14Graph {
            name: self.generic.graph_name.clone(),
            tensors,
            nodes: nodes_by_id.into_values().map(|(n, _)| n).collect(),
            inputs: self.generic.inputs.clone(),
            outputs: self.generic.outputs.clone(),
        };
        graph.validate()?;
        Ok(graph)
    }

    /// Re-encode this decoded container back into its exact wire bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>, HwxError> {
        encode_decoded_hwx(self)
    }

    /// Render a deterministic human-readable disassembly of this decoded HWX binary.
    #[must_use]
    pub fn disassemble(&self) -> String {
        disassemble_decoded(self)
    }
}

/// Complete emitted H14G HWX binary artifact pairing raw bytes with validated UAPI structures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HwxBinary {
    bytes: Vec<u8>,
    decoded: DecodedHwx,
    uapi_plan: UapiProgramPlan,
}

impl HwxBinary {
    /// Borrow the raw, checksummed HWX binary byte slice.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Total HWX binary byte length.
    #[must_use]
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Returns `true` iff the binary is empty (never true for a valid [`HwxBinary`]).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// Borrow the parsed header & sections view of this emitted binary.
    #[must_use]
    pub fn decoded(&self) -> &DecodedHwx {
        &self.decoded
    }

    /// Borrow the live-verified `ane_t6021` ABI V2 [`UapiProgramPlan`].
    #[must_use]
    pub fn uapi_plan(&self) -> &UapiProgramPlan {
        &self.uapi_plan
    }

    /// Borrow the raw bytes of one emitted section by [`HwxSectionKind`].
    #[must_use]
    pub fn section_bytes(&self, kind: HwxSectionKind) -> Option<&[u8]> {
        let sh = self
            .decoded
            .section_headers
            .iter()
            .find(|s| s.kind == kind)?;
        let start = sh.file_offset as usize;
        let end = start.checked_add(sh.size as usize)?;
        self.bytes.get(start..end)
    }

    /// Project Sections `1..=4` of the clean-room `"H14X"` container into ABI V3
    /// [`DrmAneH16Section`] layout descriptors (for offline ABI verification or compatible
    /// simulator shims; NOT Apple proprietary Mach-O HWX firmware for `DRM_IOCTL_ANE_H16_LOAD`).
    ///
    /// Fails cleanly if any of Sections `1..=4` exceeds the ABI V3 `64 KiB` cap
    /// (`DRM_ANE_H16_SECTION_MAX`).
    pub fn build_h16_v3_sections(
        &self,
    ) -> Result<[DrmAneH16Section; DRM_ANE_H16_SECTIONS as usize], HwxError> {
        let kinds = [
            HwxSectionKind::Generic,
            HwxSectionKind::Operation,
            HwxSectionKind::Procedure,
            HwxSectionKind::TextProperties,
        ];
        let mut out = [DrmAneH16Section::default(); DRM_ANE_H16_SECTIONS as usize];
        for (slot, kind) in kinds.into_iter().enumerate() {
            let slice = self.section_bytes(kind).ok_or_else(|| {
                HwxError::InvalidSectionTable(format!("missing required section {:?}", kind))
            })?;
            let size = u32::try_from(slice.len()).map_err(|_| HwxError::BoundsExceeded {
                context: "drm_ane_h16_section.size",
                value: slice.len() as u64,
                limit: u64::from(DRM_ANE_H16_SECTION_MAX),
            })?;
            let desc = DrmAneH16Section::new(kind as u32, size, slice.as_ptr().addr() as u64);
            desc.validate()?;
            out[slot] = desc;
        }
        Ok(out)
    }

    /// Build a bounds-checked ABI V1 [`DrmAneSubmit`] projection for the emitted TD stream.
    ///
    /// Enforces `handles[0] = tsk_bo_handle`, `handles[1] = 0`, `btsp_handle >= 1`, `pad = 0`,
    /// `td_count in 1..=0xffff`, `td_size == 128`, and `16 B` (`DRM_ANE_CMD_GRAN`) weight offset.
    pub fn build_v1_submit_plan(
        &self,
        tsk_bo_handle: u32,
        btsp_bo_handle: u32,
        tile_io_handles: &[u32],
    ) -> Result<DrmAneSubmit, HwxError> {
        if tsk_bo_handle == 0 || btsp_bo_handle == 0 {
            return Err(HwxError::InvalidConfig(
                "tsk_bo_handle and btsp_bo_handle must be >= 1".to_string(),
            ));
        }
        if tile_io_handles.len() > DRM_ANE_TILE_COUNT.saturating_sub(2) {
            return Err(HwxError::BoundsExceeded {
                context: "drm_ane_submit.handles",
                value: tile_io_handles.len() as u64,
                limit: (DRM_ANE_TILE_COUNT - 2) as u64,
            });
        }
        let op_bytes = self
            .section_bytes(HwxSectionKind::Operation)
            .ok_or_else(|| HwxError::InvalidSectionTable("missing Operation section".to_string()))?;
        let tsk_size = align_up(op_bytes.len(), HWX_CMD_ALIGN) as u64;
        let td_count = self.decoded.header.td_count;
        let td_size = self.decoded.header.td_size;
        if td_count == 0 || td_count as usize > HWX_MAX_TD_COUNT {
            return Err(HwxError::BoundsExceeded {
                context: "drm_ane_submit.td_count",
                value: u64::from(td_count),
                limit: HWX_MAX_TD_COUNT as u64,
            });
        }
        if tsk_size < u64::from(td_count) * u64::from(td_size) {
            return Err(HwxError::BoundsExceeded {
                context: "drm_ane_submit.tsk_size",
                value: tsk_size,
                limit: u64::from(td_count) * u64::from(td_size),
            });
        }

        let mut handles = [0u32; DRM_ANE_TILE_COUNT];
        handles[0] = tsk_bo_handle;
        handles[1] = 0; // Required zero by `uapi/drm/ane_accel.h` (kernel mirrors handles[0]).
        for (idx, &h) in tile_io_handles.iter().enumerate() {
            if h == 0 {
                return Err(HwxError::InvalidConfig(
                    "tile_io_handles entries must be >= 1".to_string(),
                ));
            }
            handles[2 + idx] = h;
        }

        Ok(DrmAneSubmit {
            tsk_size,
            td_count,
            td_size,
            handles,
            btsp_handle: btsp_bo_handle,
            pad: 0,
        })
    }

    /// Disassemble this emitted HWX binary into deterministic human-readable text.
    #[must_use]
    pub fn disassemble(&self) -> String {
        disassemble_decoded(&self.decoded)
    }
}

// ============================================================================
// Compiler Lowering & HWX Binary Emission (`compile_and_emit`)
// ============================================================================

/// Lower a validated [`H14Graph`] + [`TileSchedule`] into a checksummed, UAPI-verified [`HwxBinary`].
///
/// Enforces:
/// 1. `graph.validate()` and `schedule.verify_invariants()`
/// 2. `peak_sram_bytes <= 32 MiB` (and `<= 30 MiB` if `config.strict_safe_sram_cap`)
/// 3. `agx_gpu_vram_bytes == 0` (`0%` Honeykrisp `gpu_mem_limit_pct`)
/// 4. Strict `ane_t6021` ABI V2 `DrmAneSection`, `DrmAneGenericBind`, `DrmAneExecIo`,
///    `DrmAneProgLoad`, and `DrmAneExec` validation.
pub fn compile_and_emit(
    graph: &H14Graph,
    schedule: &TileSchedule,
    config: &EmitConfig,
) -> Result<HwxBinary, HwxError> {
    config.validate()?;
    let summary = graph.validate()?;
    schedule.verify_invariants()?;

    if summary.agx_gpu_vram_bytes != 0 || schedule.report.agx_gpu_vram_bytes != 0 {
        return Err(HwxError::ForbiddenAgxGpuVram {
            bytes: summary
                .agx_gpu_vram_bytes
                .max(schedule.report.agx_gpu_vram_bytes) as u64,
        });
    }
    if !schedule.fits_within_32mib_zero_vram() {
        return Err(HwxError::SramLimitExceeded {
            required_bytes: schedule.report.peak_sram_bytes as u64,
            limit_bytes: H14_HARD_SRAM_LIMIT_BYTES as u64,
        });
    }
    if config.strict_safe_sram_cap && schedule.report.peak_sram_bytes > H14_SAFE_SRAM_CAP_BYTES {
        return Err(HwxError::SramLimitExceeded {
            required_bytes: schedule.report.peak_sram_bytes as u64,
            limit_bytes: H14_SAFE_SRAM_CAP_BYTES as u64,
        });
    }
    if graph.name.len() > HWX_MAX_GRAPH_NAME_BYTES {
        return Err(HwxError::BoundsExceeded {
            context: "graph.name",
            value: graph.name.len() as u64,
            limit: HWX_MAX_GRAPH_NAME_BYTES as u64,
        });
    }

    // 1. Pack embedded weights (Section 5) if present & enabled.
    let mut weight_blobs: Vec<HwxWeightBlob> = Vec::new();
    let mut tensor_weight_idx: BTreeMap<TensorId, u32> = BTreeMap::new();
    let mut weight_cursor = 0usize;
    if config.include_weights_section {
        for t in &graph.tensors {
            let Some(ref values) = t.const_data_f32 else {
                continue;
            };
            let packed = pack_weight_f32_to_dtype(values, t.dtype);
            let elem_count = u32::try_from(values.len()).map_err(|_| HwxError::BoundsExceeded {
                context: "weight.elem_count",
                value: values.len() as u64,
                limit: u64::from(u32::MAX),
            })?;
            let byte_offset = u32::try_from(weight_cursor).map_err(|_| HwxError::BoundsExceeded {
                context: "weight.byte_offset",
                value: weight_cursor as u64,
                limit: u64::from(u32::MAX),
            })?;
            let crc = crc32_ieee(&packed);
            let padded_len = checked_align_up(packed.len(), HWX_CMD_ALIGN).ok_or(
                HwxError::BoundsExceeded {
                    context: "weight.padded_len",
                    value: packed.len() as u64,
                    limit: usize::MAX as u64,
                },
            )?;
            weight_cursor = weight_cursor
                .checked_add(padded_len)
                .ok_or(HwxError::BoundsExceeded {
                    context: "weight_blob_total",
                    value: u64::MAX,
                    limit: HWX_MAX_BINARY_BYTES as u64,
                })?;

            let w_idx = weight_blobs.len() as u32;
            tensor_weight_idx.insert(t.id, w_idx);
            weight_blobs.push(HwxWeightBlob {
                tensor_id: t.id,
                dtype: t.dtype,
                elem_count,
                byte_offset,
                data: packed,
                crc32: crc,
            });
        }
    }
    let weights_section = if weight_blobs.is_empty() {
        None
    } else {
        let primary_dtype = weight_blobs[0].dtype;
        Some(HwxWeightsSection {
            primary_dtype,
            weights: weight_blobs,
        })
    };

    // 2. Build Section 1 (Generic) metadata & tensor directory.
    let mut tensor_records = Vec::with_capacity(graph.tensors.len());
    for t in &graph.tensors {
        if t.memory_space == MemorySpace::AgxGpuVram {
            return Err(HwxError::ForbiddenAgxGpuVram {
                bytes: t.sram_bytes().unwrap_or(1) as u64,
            });
        }
        let sram_bytes = t
            .sram_bytes()
            .ok_or(HwxError::BoundsExceeded {
                context: "tensor.sram_bytes",
                value: u64::MAX,
                limit: u64::from(u32::MAX),
            })?;
        let sram_bytes_u32 = u32::try_from(sram_bytes).map_err(|_| HwxError::BoundsExceeded {
            context: "tensor.sram_bytes",
            value: sram_bytes as u64,
            limit: u64::from(u32::MAX),
        })?;
        let host_bo_bytes = t.host_bo_bytes().ok_or(HwxError::BoundsExceeded {
            context: "tensor.host_bo_bytes",
            value: u64::MAX,
            limit: usize::MAX as u64,
        })? as u64;

        tensor_records.push(HwxTensorRecord {
            tensor_id: t.id,
            shape: t.shape,
            dtype: t.dtype,
            role: t.role,
            memory_space: t.memory_space,
            sram_bytes: sram_bytes_u32,
            host_bo_bytes,
            weight_index: tensor_weight_idx.get(&t.id).copied(),
        });
    }

    let mut opcode_mask = 0u32;
    for op in &summary.distinct_opcodes {
        opcode_mask |= 1u32 << (*op as u8);
    }

    let generic = HwxGenericSection {
        graph_name: graph.name.clone(),
        node_count: u32::try_from(graph.nodes.len()).map_err(|_| HwxError::BoundsExceeded {
            context: "graph.node_count",
            value: graph.nodes.len() as u64,
            limit: u64::from(u32::MAX),
        })?,
        total_flops: summary.total_flops,
        sram_budget_bytes: schedule.config.sram_budget_bytes as u32,
        host_bo_total_bytes: schedule.report.host_bo_total_bytes as u64,
        opcode_mask,
        tensors: tensor_records,
        inputs: graph.inputs.clone(),
        outputs: graph.outputs.clone(),
    };

    // 3. Lower every ScheduledTile x H14Node into chained 128 B H14TaskDescriptors + TileRecords.
    let (task_descriptors, tiles) = lower_schedule_to_tds(graph, schedule)?;

    // 4. Build Section 4 (TextProperties) dispatch & DART cost-model record.
    let mut property_flags = 0u32;
    if schedule.report.meets_island_floor {
        property_flags |= PROP_FLAG_MEETS_ISLAND_FLOOR;
    }
    if schedule.report.is_tiled {
        property_flags |= PROP_FLAG_IS_TILED;
    }
    if schedule.config.double_buffer_pingpong {
        property_flags |= PROP_FLAG_DOUBLE_BUFFER_PINGPONG;
    }
    if summary.covers_all_five_stencil_ops {
        property_flags |= PROP_FLAG_COVERS_ALL_FIVE_OPS;
    }
    match schedule.strategy {
        TileStrategy::Untiled => {}
        TileStrategy::FusedSpatial(TensorAxis::W) => {
            property_flags |= PROP_FLAG_IS_TILED | PROP_FLAG_STRATEGY_FUSED_W;
        }
        TileStrategy::FusedSpatial(TensorAxis::H) => {
            property_flags |= PROP_FLAG_IS_TILED | PROP_FLAG_STRATEGY_FUSED_H;
        }
        TileStrategy::FusedSpatial(_) | TileStrategy::PerOp3d => {
            property_flags |= PROP_FLAG_IS_TILED | PROP_FLAG_STRATEGY_PER_OP_3D;
        }
    }

    let text_properties = HwxTextProperties {
        default_priority: config.default_priority,
        default_timeout_ms: config.default_timeout_ms,
        sram_align_bytes: schedule.config.sram_align_bytes as u32,
        host_bo_align_bytes: schedule.config.host_bo_align_bytes as u32,
        estimated_compute_us: schedule.report.estimated_compute_us,
        estimated_dart_flush_us: schedule.report.estimated_dart_flush_us,
        island_min_us: H14_ISLAND_MIN_US,
        dart_max_ratio_pct: H14_DART_FLUSH_MAX_RATIO_PCT as u32,
        property_flags,
        sram_budget_bytes: schedule.config.sram_budget_bytes as u32,
        hard_sram_limit_bytes: H14_HARD_SRAM_LIMIT_BYTES as u32,
    };

    // 5. Build Section 6 (IoBinds) directly via validated `TileSchedule` ABI helpers.
    let exec_io = schedule.to_exec_io_descriptors(config.io_base_bo_handle)?;
    let generic_binds = schedule.to_generic_weight_binds(config.weight_base_bo_handle)?;

    // 6. Build Section 7 (SramPlan) from primary verified static SRAM allocations.
    let mut sram_records = Vec::with_capacity(schedule.allocations.len());
    for alloc in &schedule.allocations {
        sram_records.push(HwxSramAllocRecord {
            buffer_id: alloc.buffer_id,
            tensor_id: alloc.tensor_id,
            owner_node: alloc.owner_node,
            kind: alloc.kind,
            sram_offset: checked_u32(alloc.sram_offset, "sram_plan.sram_offset")?,
            raw_bytes: checked_u32(alloc.raw_bytes, "sram_plan.raw_bytes")?,
            aligned_bytes: checked_u32(alloc.aligned_bytes, "sram_plan.aligned_bytes")?,
            start_step: checked_u32(alloc.start_step, "sram_plan.start_step")?,
            end_step: checked_u32(alloc.end_step, "sram_plan.end_step")?,
            physical_slot_id: alloc.physical_slot_id,
            aliased_from: alloc.aliased_from,
        });
    }
    let sram_plan = HwxSramPlanSection {
        peak_sram_bytes: schedule.report.peak_sram_bytes as u32,
        sram_budget_bytes: schedule.config.sram_budget_bytes as u32,
        allocations: sram_records,
    };

    // 7. Assemble canonical HWX binary container bytes + self-verify via `decode_hwx`.
    let draft = DecodedHwx {
        header: HwxHeader {
            format_version: HWX_FORMAT_VERSION,
            header_size: HWX_HEADER_SIZE as u16,
            abi_version: DRM_ANE_ABI_V2,
            chip_family: DRM_ANE_CHIP_H14,
            section_count: if weights_section.is_some() { 7 } else { 6 },
            td_count: task_descriptors.len() as u32,
            td_size: HWX_TD_SIZE_BYTES as u32,
            flags: 0,
            peak_sram_bytes: schedule.report.peak_sram_bytes as u32,
            agx_gpu_vram_bytes: 0,
            io_bind_count: exec_io.len() as u32,
            generic_bind_count: generic_binds.len() as u32,
            total_size: 0,
            payload_crc32: 0,
            header_crc32: 0,
        },
        section_headers: Vec::new(),
        generic,
        task_descriptors,
        tiles,
        text_properties,
        weights: weights_section,
        exec_io,
        generic_binds,
        sram_plan,
    };

    let bytes = encode_decoded_hwx(&draft)?;
    let decoded = decode_hwx(&bytes)?;
    let uapi_plan = decoded.to_uapi_program_plan(config.program_bo_handle)?;

    Ok(HwxBinary {
        bytes,
        decoded,
        uapi_plan,
    })
}

fn lower_schedule_to_tds(
    graph: &H14Graph,
    schedule: &TileSchedule,
) -> Result<(Vec<H14TaskDescriptor>, Vec<HwxTileRecord>), HwxError> {
    if schedule.tiles.is_empty() {
        return Err(HwxError::InvalidSchedule(ScheduleError::InvalidConfig(
            "TileSchedule contains zero tiles".to_string(),
        )));
    }

    let mut tds: Vec<H14TaskDescriptor> = Vec::new();
    let mut tile_records: Vec<HwxTileRecord> = Vec::with_capacity(schedule.tiles.len());

    for (tile_pos, tile) in schedule.tiles.iter().enumerate() {
        if tile.op_start >= tile.op_end || tile.op_end > graph.nodes.len() {
            return Err(HwxError::InvalidSchedule(ScheduleError::InvalidConfig(
                format!(
                    "tile {} has invalid op range {}..{} (graph nodes={})",
                    tile.tile_index,
                    tile.op_start,
                    tile.op_end,
                    graph.nodes.len()
                ),
            )));
        }
        let first_td_index = tds.len() as u32;
        let ops_in_tile = tile.op_end - tile.op_start;

        for (local_idx, node) in graph.nodes[tile.op_start..tile.op_end].iter().enumerate() {
            let td_index = tds.len();
            if td_index >= HWX_MAX_TD_COUNT {
                return Err(HwxError::BoundsExceeded {
                    context: "td_count",
                    value: (td_index + 1) as u64,
                    limit: HWX_MAX_TD_COUNT as u64,
                });
            }
            let is_first_in_tile = local_idx == 0;
            let is_last_in_tile = local_idx + 1 == ops_in_tile;
            let td = lower_one_node_td(
                graph,
                schedule.strategy,
                tile,
                node,
                td_index as u32,
                tile_pos > 0 && is_first_in_tile,
                is_first_in_tile,
                is_last_in_tile,
            )?;
            tds.push(td);
        }

        tile_records.push(HwxTileRecord {
            tile_index: checked_u32(tile.tile_index, "tile.tile_index")?,
            op_start: checked_u32(tile.op_start, "tile.op_start")?,
            op_end: checked_u32(tile.op_end, "tile.op_end")?,
            m_start: checked_u32(tile.m_range.start, "tile.m_start")?,
            m_len: checked_u32(tile.m_range.len, "tile.m_len")?,
            n_start: checked_u32(tile.n_range.start, "tile.n_start")?,
            n_len: checked_u32(tile.n_range.len, "tile.n_len")?,
            k_start: checked_u32(tile.k_range.start, "tile.k_start")?,
            k_len: checked_u32(tile.k_range.len, "tile.k_len")?,
            accumulate_partial: tile.accumulate_partial,
            peak_sram_bytes: checked_u32(tile.peak_sram_bytes, "tile.peak_sram_bytes")?,
            dma_in_bytes: checked_u32(tile.dma_in_bytes, "tile.dma_in_bytes")?,
            dma_out_bytes: checked_u32(tile.dma_out_bytes, "tile.dma_out_bytes")?,
            first_td_index,
            td_count: checked_u32(ops_in_tile, "tile.td_count")?,
            sram_bank_base_offset: checked_u32(
                tile.sram_bank_base_offset,
                "tile.sram_bank_base_offset",
            )?,
        });
    }

    // Finalize strict TD chaining (`TD_FLAG_CHAIN_NEXT` / `next_td_offset` / `TD_FLAG_FINAL`).
    let total = tds.len();
    for (idx, td) in tds.iter_mut().enumerate() {
        if idx + 1 < total {
            td.td_flags |= TD_FLAG_CHAIN_NEXT;
            td.td_flags &= !TD_FLAG_FINAL;
            td.next_td_offset = checked_u32((idx + 1) * HWX_TD_SIZE_BYTES, "td.next_td_offset")?;
        } else {
            td.td_flags &= !TD_FLAG_CHAIN_NEXT;
            td.td_flags |= TD_FLAG_FINAL;
            td.next_td_offset = 0;
        }
        td.validate()?;
    }

    Ok((tds, tile_records))
}

fn checked_u32(value: usize, context: &'static str) -> Result<u32, HwxError> {
    u32::try_from(value).map_err(|_| HwxError::BoundsExceeded {
        context,
        value: value as u64,
        limit: u64::from(u32::MAX),
    })
}

fn checked_u16(value: usize, context: &'static str) -> Result<u16, HwxError> {
    u16::try_from(value).map_err(|_| HwxError::BoundsExceeded {
        context,
        value: value as u64,
        limit: u64::from(u16::MAX),
    })
}

fn find_sram_offset(
    tile: &ScheduledTile,
    strategy: TileStrategy,
    opcode: OpOpcode,
    slot: OperandSlot,
    tensor_id: TensorId,
    td_index: u32,
) -> Result<u32, HwxError> {
    let alloc = tile
        .allocation_for_operand(strategy, opcode, slot, tensor_id)
        .ok_or_else(|| HwxError::InvalidTaskDescriptor {
            td_index: td_index as usize,
            detail: format!(
                "tile {} missing exact static SRAM allocation for {:?} TensorId({})",
                tile.tile_index, slot, tensor_id.0
            ),
        })?;
    let phys = tile
        .physical_sram_offset(alloc.sram_offset)
        .ok_or(HwxError::BoundsExceeded {
            context: "td.physical_sram_offset",
            value: u64::MAX,
            limit: H14_HARD_SRAM_LIMIT_BYTES as u64,
        })?;
    checked_u32(phys, "td.sram_offset")
}

fn find_scratch_span(tile: &ScheduledTile, node_id: NodeId) -> Result<(u32, u32), HwxError> {
    let alloc = tile
        .sram_allocations
        .iter()
        .find(|a| a.kind == BufferKind::OpScratch && a.owner_node == Some(node_id))
        .or_else(|| {
            tile.sram_allocations
                .iter()
                .find(|a| a.kind == BufferKind::OpScratch && a.owner_node.is_none())
        });
    let Some(a) = alloc else {
        return Ok((0, 0));
    };
    if a.aligned_bytes == 0 {
        return Ok((0, 0));
    }
    let phys = tile
        .physical_sram_offset(a.sram_offset)
        .ok_or(HwxError::BoundsExceeded {
            context: "td.scratch_physical_offset",
            value: u64::MAX,
            limit: H14_HARD_SRAM_LIMIT_BYTES as u64,
        })?;
    Ok((
        checked_u32(phys, "td.scratch_sram_offset")?,
        checked_u32(a.aligned_bytes, "td.scratch_sram_bytes")?,
    ))
}

#[allow(clippy::too_many_arguments)]
fn lower_one_node_td(
    graph: &H14Graph,
    strategy: TileStrategy,
    tile: &ScheduledTile,
    node: &H14Node,
    td_index: u32,
    barrier_before: bool,
    is_first_in_tile: bool,
    is_last_in_tile: bool,
) -> Result<H14TaskDescriptor, HwxError> {
    let opcode = node.op.opcode();
    let out_id = node.op.output();
    let out_desc = graph.require_tensor(out_id)?;
    let dst_sram_offset =
        find_sram_offset(tile, strategy, opcode, OperandSlot::Dst, out_id, td_index)?;
    let (scratch_sram_offset, scratch_sram_bytes) = find_scratch_span(tile, node.id)?;

    let (
        src0_id,
        src1_opt,
        src2_opt,
        subop_flags,
        aux_k_or_stride,
        param0_bits,
        param1_bits,
    ) = match &node.op {
        H14Op::MatMulConv1x1(m) => {
            let dims = m.extract_dims(graph)?;
            let is_last_k = match strategy {
                TileStrategy::PerOp3d => tile.k_range.end() == dims.k,
                TileStrategy::Untiled | TileStrategy::FusedSpatial(_) => true,
            };
            let apply_bias = m.bias.is_some() && is_last_k;
            let mut flags = (m.form as u8) & 0x01;
            if m.transpose_rhs {
                flags |= 1 << 1;
            }
            if m.accumulate_fp32 {
                flags |= 1 << 2;
            }
            if apply_bias {
                flags |= 1 << 3;
            }
            if tile.accumulate_partial {
                flags |= 1 << 4;
            }
            (
                m.input,
                Some(m.weight),
                if apply_bias { m.bias } else { None },
                flags,
                checked_u32(dims.k, "td.matmul_k")?,
                m.weight_scale.to_bits(),
                0u32,
            )
        }
        H14Op::LayerNorm(ln) => {
            let inp_desc = graph.require_tensor(ln.input)?;
            let stride = checked_u32(
                inp_desc
                    .shape
                    .row_stride_bytes(inp_desc.dtype)
                    .unwrap_or(H14_SRAM_ALIGN_BYTES),
                "td.layernorm_stride",
            )?;
            let mut flags = (ln.axis as u8) & 0x03;
            if ln.rms_norm {
                flags |= 1 << 2;
            }
            if ln.gamma.is_some() {
                flags |= 1 << 3;
            }
            if ln.beta.is_some() {
                flags |= 1 << 4;
            }
            (
                ln.input,
                ln.gamma,
                ln.beta,
                flags,
                stride,
                ln.eps.to_bits(),
                0u32,
            )
        }
        H14Op::Activation(act) => {
            let inp_desc = graph.require_tensor(act.input)?;
            let stride = checked_u32(
                inp_desc
                    .shape
                    .row_stride_bytes(inp_desc.dtype)
                    .unwrap_or(H14_SRAM_ALIGN_BYTES),
                "td.activation_stride",
            )?;
            let src0_off = find_sram_offset(
                tile,
                strategy,
                OpOpcode::Activation,
                OperandSlot::Src0,
                act.input,
                td_index,
            )?;
            let kind_u8 = act.kind as u8;
            let mut flags = (kind_u8 & 0x03)
                | (((act.approx as u8) & 0x03) << 2)
                | (((kind_u8 >> 2) & 0x01) << 5);
            let out_aliased = tile
                .allocation_for_operand(strategy, OpOpcode::Activation, OperandSlot::Dst, out_id)
                .is_some_and(|a| a.aliased_from.is_some());
            if src0_off == dst_sram_offset && out_aliased && inp_desc.dtype == out_desc.dtype {
                flags |= 1 << 4;
            }
            (act.input, None, None, flags, stride, 0u32, 0u32)
        }
        H14Op::Softmax(sm) => {
            let inp_desc = graph.require_tensor(sm.input)?;
            let stride = checked_u32(
                inp_desc
                    .shape
                    .row_stride_bytes(inp_desc.dtype)
                    .unwrap_or(H14_SRAM_ALIGN_BYTES),
                "td.softmax_stride",
            )?;
            let mut flags = (sm.axis as u8) & 0x03;
            if sm.causal_mask {
                flags |= 1 << 2;
            }
            (
                sm.input,
                None,
                None,
                flags,
                stride,
                sm.scale.to_bits(),
                0u32,
            )
        }
        H14Op::ResidualAdd(add) => {
            let lhs_desc = graph.require_tensor(add.lhs)?;
            let stride = checked_u32(
                lhs_desc
                    .shape
                    .row_stride_bytes(lhs_desc.dtype)
                    .unwrap_or(H14_SRAM_ALIGN_BYTES),
                "td.residual_add_stride",
            )?;
            let src0_off = find_sram_offset(
                tile,
                strategy,
                OpOpcode::ResidualAdd,
                OperandSlot::Src0,
                add.lhs,
                td_index,
            )?;
            let mut flags = 0u8;
            if add.allow_inplace_lhs {
                flags |= 1 << 0;
            }
            let out_aliased = tile
                .allocation_for_operand(strategy, OpOpcode::ResidualAdd, OperandSlot::Dst, out_id)
                .is_some_and(|a| a.aliased_from.is_some());
            if src0_off == dst_sram_offset && out_aliased && lhs_desc.dtype == out_desc.dtype {
                flags |= 1 << 1;
            }
            (
                add.lhs,
                Some(add.rhs),
                None,
                flags,
                stride,
                add.alpha.to_bits(),
                add.beta.to_bits(),
            )
        }
        H14Op::DepthwiseConv1d(dw) => {
            let mut flags = 0u8;
            if dw.accumulate_fp32 {
                flags |= 1 << 0;
            }
            if dw.bias.is_some() {
                flags |= 1 << 1;
            }
            if dw.causal {
                flags |= 1 << 2;
            }
            let stride_u16 = checked_u16(dw.stride, "td.dw_stride")?;
            let pad_u16 = checked_u16(dw.padding, "td.dw_padding")?;
            let param0 = u32::from(stride_u16) | (u32::from(pad_u16) << 16);
            (
                dw.input,
                Some(dw.weight),
                dw.bias,
                flags,
                checked_u32(dw.kernel_size, "td.dw_kernel_size")?,
                param0,
                checked_u32(dw.dilation, "td.dw_dilation")?,
            )
        }
        H14Op::FlashAttention(fa) => {
            let q_desc = graph.require_tensor(fa.q)?;
            let k_desc = graph.require_tensor(fa.k)?;
            let h_q = q_desc.shape.c;
            let h_kv = k_desc.shape.c;
            let s_kv = k_desc.shape.h;
            let is_first_kv = match strategy {
                TileStrategy::PerOp3d => tile.k_range.start == 0,
                TileStrategy::Untiled | TileStrategy::FusedSpatial(_) => true,
            };
            let is_last_kv = match strategy {
                TileStrategy::PerOp3d => tile.k_range.end() == s_kv,
                TileStrategy::Untiled | TileStrategy::FusedSpatial(_) => true,
            };
            let mut flags = (fa.mask as u8) & 0x03;
            if fa.accumulate_fp32 {
                flags |= 1 << 2;
            }
            if is_first_kv {
                flags |= 1 << 3;
            }
            if is_last_kv {
                flags |= 1 << 4;
            }
            if h_q != h_kv {
                flags |= 1 << 5;
            }
            if fa.alibi_slopes {
                flags |= 1 << 6;
            }
            let h_kv_u16 = checked_u16(h_kv, "td.flash_attn.h_kv")?;
            let param1 = (u32::from(h_kv_u16) << 16) | u32::from(fa.window_or_chunk_size);
            (
                fa.q,
                Some(fa.k),
                Some(fa.v),
                flags,
                checked_u32(s_kv, "td.flash_attn.s_kv")?,
                fa.scale.to_bits(),
                param1,
            )
        }
        H14Op::QuantizedMatMul(qm) => {
            let dims = qm.extract_dims(graph)?;
            let wt_desc = graph.require_tensor(qm.weight_q4)?;
            let is_last_k = match strategy {
                TileStrategy::PerOp3d => tile.k_range.end() == dims.k,
                TileStrategy::Untiled | TileStrategy::FusedSpatial(_) => true,
            };
            let mut flags = (qm.form as u8) & 0x01;
            if qm.transpose_rhs {
                flags |= 1 << 1;
            }
            if wt_desc.dtype == DType::UInt4Asym {
                flags |= 1 << 2;
            }
            flags |= ((qm.group_size as u8) & 0x03) << 3;
            if qm.accumulate_fp32 {
                flags |= 1 << 5;
            }
            if tile.accumulate_partial {
                flags |= 1 << 6;
            }
            if is_last_k {
                flags |= 1 << 7;
            }
            (
                qm.input,
                Some(qm.weight_q4),
                Some(qm.scale_zero),
                flags,
                checked_u32(dims.k, "td.qmm.k")?,
                qm.act_scale.to_bits(),
                qm.weight_global_scale.to_bits(),
            )
        }
    };

    let src0_desc = graph.require_tensor(src0_id)?;
    let src0_sram_offset =
        find_sram_offset(tile, strategy, opcode, OperandSlot::Src0, src0_id, td_index)?;
    let (src1_tensor_id, src1_sram_offset) = match src1_opt {
        Some(id) => (
            id.0,
            find_sram_offset(tile, strategy, opcode, OperandSlot::Src1, id, td_index)?,
        ),
        None => (HWX_NO_ID, 0),
    };
    let (src2_tensor_id, src2_sram_offset) = match src2_opt {
        Some(id) => (
            id.0,
            find_sram_offset(tile, strategy, opcode, OperandSlot::Src2, id, td_index)?,
        ),
        None => (HWX_NO_ID, 0),
    };

    let mut td_flags = 0u8;
    if barrier_before {
        td_flags |= TD_FLAG_BARRIER_BEFORE;
    }
    if is_last_in_tile && tile.dma_out_bytes > 0 {
        td_flags |= TD_FLAG_BARRIER_AFTER | TD_FLAG_DMA_STORE_OUT;
    }
    if is_first_in_tile && tile.dma_in_bytes > 0 {
        td_flags |= TD_FLAG_DMA_LOAD_IN;
    }

    let dma_in_bytes = if is_first_in_tile {
        checked_u32(tile.dma_in_bytes, "td.dma_in_bytes")?
    } else {
        0
    };
    let dma_out_bytes = if is_last_in_tile {
        checked_u32(tile.dma_out_bytes, "td.dma_out_bytes")?
    } else {
        0
    };

    Ok(H14TaskDescriptor {
        td_index,
        node_id: node.id.0,
        tile_index: checked_u32(tile.tile_index, "td.tile_index")?,
        opcode: node.op.opcode(),
        subop_flags,
        input_dtype: src0_desc.dtype,
        output_dtype: out_desc.dtype,
        td_flags,
        next_td_offset: 0, // Populated in chaining pass.
        src0_tensor_id: src0_id.0,
        src1_tensor_id,
        src2_tensor_id,
        dst_tensor_id: out_id.0,
        src0_sram_offset,
        src1_sram_offset,
        src2_sram_offset,
        dst_sram_offset,
        scratch_sram_offset,
        scratch_sram_bytes,
        dim_n: checked_u32(out_desc.shape.n, "td.dim_n")?,
        dim_c: checked_u32(out_desc.shape.c, "td.dim_c")?,
        dim_h: checked_u32(out_desc.shape.h, "td.dim_h")?,
        dim_w: checked_u32(out_desc.shape.w, "td.dim_w")?,
        aux_k_or_stride,
        tile_m_start: checked_u32(tile.m_range.start, "td.tile_m_start")?,
        tile_m_len: checked_u32(tile.m_range.len, "td.tile_m_len")?,
        tile_n_start: checked_u32(tile.n_range.start, "td.tile_n_start")?,
        tile_n_len: checked_u32(tile.n_range.len, "td.tile_n_len")?,
        tile_k_start: checked_u32(tile.k_range.start, "td.tile_k_start")?,
        tile_k_len: checked_u32(tile.k_range.len, "td.tile_k_len")?,
        param0_bits,
        param1_bits,
        dma_in_bytes,
        dma_out_bytes,
    })
}

// ============================================================================
// Bit-Exact HWX Container Serializer (`encode_decoded_hwx`)
// ============================================================================

/// Serialize a [`DecodedHwx`] container into its canonical checksummed wire representation.
///
/// Guarantees bit-exact round-trip: `encode_decoded_hwx(&decode_hwx(bytes)?) == bytes`.
pub fn encode_decoded_hwx(decoded: &DecodedHwx) -> Result<Vec<u8>, HwxError> {
    if decoded.header.format_version != HWX_FORMAT_VERSION {
        return Err(HwxError::UnsupportedTarget {
            field: "hwx.format_version",
            value: u32::from(decoded.header.format_version),
            expected: u32::from(HWX_FORMAT_VERSION),
        });
    }
    if decoded.header.abi_version != DRM_ANE_ABI_V2 {
        return Err(HwxError::UnsupportedTarget {
            field: "hwx.abi_version",
            value: decoded.header.abi_version,
            expected: DRM_ANE_ABI_V2,
        });
    }
    if decoded.header.chip_family != DRM_ANE_CHIP_H14 {
        return Err(HwxError::UnsupportedTarget {
            field: "hwx.chip_family",
            value: decoded.header.chip_family,
            expected: DRM_ANE_CHIP_H14,
        });
    }
    if decoded.header.flags != 0 {
        return Err(HwxError::NonZeroReservedField("hwx.flags"));
    }
    if decoded.header.agx_gpu_vram_bytes != 0 {
        return Err(HwxError::ForbiddenAgxGpuVram {
            bytes: u64::from(decoded.header.agx_gpu_vram_bytes),
        });
    }
    if (decoded.header.peak_sram_bytes as usize) > H14_HARD_SRAM_LIMIT_BYTES {
        return Err(HwxError::SramLimitExceeded {
            required_bytes: u64::from(decoded.header.peak_sram_bytes),
            limit_bytes: H14_HARD_SRAM_LIMIT_BYTES as u64,
        });
    }

    // Build all section payloads in strictly ascending section ID order (1..=7).
    let mut section_payloads: Vec<(HwxSectionKind, u32, Vec<u8>)> = Vec::with_capacity(7);
    section_payloads.push((
        HwxSectionKind::Generic,
        decoded.generic.tensors.len() as u32,
        encode_generic_section(&decoded.generic)?,
    ));
    section_payloads.push((
        HwxSectionKind::Operation,
        decoded.task_descriptors.len() as u32,
        encode_td_stream(&decoded.task_descriptors)?,
    ));
    section_payloads.push((
        HwxSectionKind::Procedure,
        decoded.tiles.len() as u32,
        encode_procedure_section(&decoded.tiles)?,
    ));
    section_payloads.push((
        HwxSectionKind::TextProperties,
        1,
        encode_text_properties_section(&decoded.text_properties)?,
    ));
    if let Some(ref ws) = decoded.weights {
        section_payloads.push((
            HwxSectionKind::Weights,
            ws.weights.len() as u32,
            encode_weights_section(ws)?,
        ));
    }
    section_payloads.push((
        HwxSectionKind::IoBinds,
        (decoded.exec_io.len() + decoded.generic_binds.len()) as u32,
        encode_io_binds_section(&decoded.exec_io, &decoded.generic_binds)?,
    ));
    section_payloads.push((
        HwxSectionKind::SramPlan,
        decoded.sram_plan.allocations.len() as u32,
        encode_sram_plan_section(&decoded.sram_plan)?,
    ));

    let section_count = section_payloads.len();
    if section_count == 0 || section_count > HWX_MAX_SECTIONS {
        return Err(HwxError::BoundsExceeded {
            context: "hwx.section_count",
            value: section_count as u64,
            limit: HWX_MAX_SECTIONS as u64,
        });
    }

    // Compute exact 16 B-aligned non-overlapping file offsets for every section.
    let dir_end = HWX_HEADER_SIZE + section_count * HWX_SECTION_ENTRY_SIZE;
    let mut cursor = align_up(dir_end, HWX_CMD_ALIGN);
    let mut section_headers = Vec::with_capacity(section_count);
    for (kind, entry_count, payload) in &section_payloads {
        if payload.is_empty() {
            return Err(HwxError::InvalidSectionTable(format!(
                "section {:?} produced zero bytes",
                kind
            )));
        }
        let file_offset = cursor as u64;
        let size = payload.len() as u64;
        let section_crc32 = crc32_ieee(payload);
        section_headers.push(HwxSectionHeader {
            kind: *kind,
            align: HWX_CMD_ALIGN as u32,
            file_offset,
            size,
            entry_count: *entry_count,
            section_crc32,
        });
        cursor = checked_align_up(cursor.saturating_add(payload.len()), HWX_CMD_ALIGN).ok_or(
            HwxError::BoundsExceeded {
                context: "hwx.total_size",
                value: u64::MAX,
                limit: HWX_MAX_BINARY_BYTES as u64,
            },
        )?;
    }
    if cursor > HWX_MAX_BINARY_BYTES {
        return Err(HwxError::BoundsExceeded {
            context: "hwx.total_size",
            value: cursor as u64,
            limit: HWX_MAX_BINARY_BYTES as u64,
        });
    }

    let mut out = vec![0u8; cursor];

    // Write section directory table (offset 64..dir_end).
    for (i, sh) in section_headers.iter().enumerate() {
        let base = HWX_HEADER_SIZE + i * HWX_SECTION_ENTRY_SIZE;
        out[base..base + 4].copy_from_slice(&(sh.kind as u32).to_le_bytes());
        out[base + 4..base + 8].copy_from_slice(&sh.align.to_le_bytes());
        out[base + 8..base + 16].copy_from_slice(&sh.file_offset.to_le_bytes());
        out[base + 16..base + 24].copy_from_slice(&sh.size.to_le_bytes());
        out[base + 24..base + 28].copy_from_slice(&sh.entry_count.to_le_bytes());
        out[base + 28..base + 32].copy_from_slice(&sh.section_crc32.to_le_bytes());
    }

    // Copy each section payload at its exact aligned offset (inter-section padding stays zero).
    for (sh, (_, _, payload)) in section_headers.iter().zip(section_payloads.iter()) {
        let off = sh.file_offset as usize;
        out[off..off + payload.len()].copy_from_slice(payload);
    }

    let payload_crc32 = crc32_ieee(&out[HWX_HEADER_SIZE..]);
    let total_size = out.len() as u64;

    // Write 64 B HWX header + header CRC-32.
    out[0..4].copy_from_slice(&HWX_MAGIC);
    out[4..6].copy_from_slice(&HWX_FORMAT_VERSION.to_le_bytes());
    out[6..8].copy_from_slice(&(HWX_HEADER_SIZE as u16).to_le_bytes());
    out[8..12].copy_from_slice(&DRM_ANE_ABI_V2.to_le_bytes());
    out[12..16].copy_from_slice(&DRM_ANE_CHIP_H14.to_le_bytes());
    out[16..20].copy_from_slice(&(section_count as u32).to_le_bytes());
    out[20..24].copy_from_slice(&(decoded.task_descriptors.len() as u32).to_le_bytes());
    out[24..28].copy_from_slice(&(HWX_TD_SIZE_BYTES as u32).to_le_bytes());
    out[28..32].copy_from_slice(&0u32.to_le_bytes()); // flags = 0
    out[32..36].copy_from_slice(&decoded.header.peak_sram_bytes.to_le_bytes());
    out[36..40].copy_from_slice(&0u32.to_le_bytes()); // agx_gpu_vram_bytes = 0
    out[40..44].copy_from_slice(&(decoded.exec_io.len() as u32).to_le_bytes());
    out[44..48].copy_from_slice(&(decoded.generic_binds.len() as u32).to_le_bytes());
    out[48..56].copy_from_slice(&total_size.to_le_bytes());
    out[56..60].copy_from_slice(&payload_crc32.to_le_bytes());
    let header_crc32 = crc32_ieee(&out[0..60]);
    out[60..64].copy_from_slice(&header_crc32.to_le_bytes());

    Ok(out)
}

// ============================================================================
// Strict Bounds-Checked HWX Container Decoder (`decode_hwx`)
// ============================================================================

/// Parse and strictly validate an H14G HWX binary buffer with zero panics and zero `unsafe`.
pub fn decode_hwx(bytes: &[u8]) -> Result<DecodedHwx, HwxError> {
    if bytes.len() < HWX_HEADER_SIZE {
        return Err(HwxError::InvalidLength {
            context: "hwx.header",
            actual: bytes.len(),
            expected: HWX_HEADER_SIZE,
        });
    }
    if bytes.len() > HWX_MAX_BINARY_BYTES {
        return Err(HwxError::BoundsExceeded {
            context: "hwx.total_size",
            value: bytes.len() as u64,
            limit: HWX_MAX_BINARY_BYTES as u64,
        });
    }

    if bytes[0..4] != HWX_MAGIC {
        return Err(HwxError::InvalidMagic {
            context: "hwx.header",
            found: read_u32_le(bytes, 0),
            expected: u32::from_le_bytes(HWX_MAGIC),
        });
    }
    let header_crc32 = read_u32_le(bytes, 60);
    let computed_hdr_crc = crc32_ieee(&bytes[0..60]);
    if header_crc32 != computed_hdr_crc {
        return Err(HwxError::ChecksumMismatch {
            context: "hwx.header_crc32",
            expected: header_crc32,
            actual: computed_hdr_crc,
        });
    }

    let format_version = read_u16_le(bytes, 4);
    if format_version != HWX_FORMAT_VERSION {
        return Err(HwxError::UnsupportedTarget {
            field: "hwx.format_version",
            value: u32::from(format_version),
            expected: u32::from(HWX_FORMAT_VERSION),
        });
    }
    let header_size = read_u16_le(bytes, 6);
    if header_size as usize != HWX_HEADER_SIZE {
        return Err(HwxError::InvalidLength {
            context: "hwx.header_size",
            actual: header_size as usize,
            expected: HWX_HEADER_SIZE,
        });
    }
    let abi_version = read_u32_le(bytes, 8);
    if abi_version != DRM_ANE_ABI_V2 {
        return Err(HwxError::UnsupportedTarget {
            field: "hwx.abi_version",
            value: abi_version,
            expected: DRM_ANE_ABI_V2,
        });
    }
    let chip_family = read_u32_le(bytes, 12);
    if chip_family != DRM_ANE_CHIP_H14 {
        return Err(HwxError::UnsupportedTarget {
            field: "hwx.chip_family",
            value: chip_family,
            expected: DRM_ANE_CHIP_H14,
        });
    }

    let section_count = read_u32_le(bytes, 16);
    if section_count == 0 || section_count as usize > HWX_MAX_SECTIONS {
        return Err(HwxError::BoundsExceeded {
            context: "hwx.section_count",
            value: u64::from(section_count),
            limit: HWX_MAX_SECTIONS as u64,
        });
    }
    let td_count = read_u32_le(bytes, 20);
    if td_count == 0 || td_count as usize > HWX_MAX_TD_COUNT {
        return Err(HwxError::BoundsExceeded {
            context: "hwx.td_count",
            value: u64::from(td_count),
            limit: HWX_MAX_TD_COUNT as u64,
        });
    }
    let td_size = read_u32_le(bytes, 24);
    if td_size as usize != HWX_TD_SIZE_BYTES {
        return Err(HwxError::InvalidLength {
            context: "hwx.td_size",
            actual: td_size as usize,
            expected: HWX_TD_SIZE_BYTES,
        });
    }
    let flags = read_u32_le(bytes, 28);
    if flags != 0 {
        return Err(HwxError::NonZeroReservedField("hwx.flags"));
    }
    let peak_sram_bytes = read_u32_le(bytes, 32);
    if (peak_sram_bytes as usize) > H14_HARD_SRAM_LIMIT_BYTES {
        return Err(HwxError::SramLimitExceeded {
            required_bytes: u64::from(peak_sram_bytes),
            limit_bytes: H14_HARD_SRAM_LIMIT_BYTES as u64,
        });
    }
    let agx_gpu_vram_bytes = read_u32_le(bytes, 36);
    if agx_gpu_vram_bytes != 0 {
        return Err(HwxError::ForbiddenAgxGpuVram {
            bytes: u64::from(agx_gpu_vram_bytes),
        });
    }
    let io_bind_count = read_u32_le(bytes, 40);
    if io_bind_count == 0 || io_bind_count as usize > HWX_MAX_BINDS {
        return Err(HwxError::BoundsExceeded {
            context: "hwx.io_bind_count",
            value: u64::from(io_bind_count),
            limit: HWX_MAX_BINDS as u64,
        });
    }
    let generic_bind_count = read_u32_le(bytes, 44);
    if generic_bind_count as usize > HWX_MAX_BINDS {
        return Err(HwxError::BoundsExceeded {
            context: "hwx.generic_bind_count",
            value: u64::from(generic_bind_count),
            limit: HWX_MAX_BINDS as u64,
        });
    }
    let total_size = read_u64_le(bytes, 48);
    if total_size != bytes.len() as u64 {
        return Err(HwxError::InvalidLength {
            context: "hwx.total_size",
            actual: bytes.len(),
            expected: total_size as usize,
        });
    }
    let payload_crc32 = read_u32_le(bytes, 56);
    let computed_payload_crc = crc32_ieee(&bytes[HWX_HEADER_SIZE..]);
    if payload_crc32 != computed_payload_crc {
        return Err(HwxError::ChecksumMismatch {
            context: "hwx.payload_crc32",
            expected: payload_crc32,
            actual: computed_payload_crc,
        });
    }

    let header = HwxHeader {
        format_version,
        header_size,
        abi_version,
        chip_family,
        section_count,
        td_count,
        td_size,
        flags,
        peak_sram_bytes,
        agx_gpu_vram_bytes,
        io_bind_count,
        generic_bind_count,
        total_size,
        payload_crc32,
        header_crc32,
    };

    // Parse & strictly verify the Section Directory Table.
    let dir_bytes = (section_count as usize)
        .checked_mul(HWX_SECTION_ENTRY_SIZE)
        .ok_or(HwxError::BoundsExceeded {
            context: "hwx.section_dir",
            value: u64::MAX,
            limit: bytes.len() as u64,
        })?;
    let dir_end = HWX_HEADER_SIZE + dir_bytes;
    if dir_end > bytes.len() {
        return Err(HwxError::InvalidLength {
            context: "hwx.section_dir",
            actual: bytes.len(),
            expected: dir_end,
        });
    }

    let mut section_headers = Vec::with_capacity(section_count as usize);
    let mut prev_id = 0u32;
    let mut prev_end = dir_end;

    for i in 0..section_count as usize {
        let base = HWX_HEADER_SIZE + i * HWX_SECTION_ENTRY_SIZE;
        let raw_id = read_u32_le(bytes, base);
        let kind = HwxSectionKind::from_u32(raw_id).ok_or_else(|| {
            HwxError::InvalidSectionTable(format!("unknown section id={raw_id} (valid 1..=7)"))
        })?;
        if raw_id <= prev_id {
            return Err(HwxError::InvalidSectionTable(format!(
                "section IDs must be unique and strictly ascending (got {raw_id} after {prev_id})"
            )));
        }
        prev_id = raw_id;

        let align = read_u32_le(bytes, base + 4);
        if align < 4 || !align.is_power_of_two() || (align as usize) < HWX_CMD_ALIGN {
            return Err(HwxError::AlignmentViolation {
                context: "section.align",
                value: u64::from(align),
                align: HWX_CMD_ALIGN as u64,
            });
        }
        let file_offset = read_u64_le(bytes, base + 8);
        let size = read_u64_le(bytes, base + 16);
        let entry_count = read_u32_le(bytes, base + 24);
        let section_crc32 = read_u32_le(bytes, base + 28);

        if size == 0 {
            return Err(HwxError::InvalidSectionTable(format!(
                "section {:?} has zero size",
                kind
            )));
        }
        if !file_offset.is_multiple_of(u64::from(align)) {
            return Err(HwxError::AlignmentViolation {
                context: "section.file_offset",
                value: file_offset,
                align: u64::from(align),
            });
        }
        let start = usize::try_from(file_offset).map_err(|_| HwxError::BoundsExceeded {
            context: "section.file_offset",
            value: file_offset,
            limit: bytes.len() as u64,
        })?;
        let len = usize::try_from(size).map_err(|_| HwxError::BoundsExceeded {
            context: "section.size",
            value: size,
            limit: bytes.len() as u64,
        })?;
        let end = start.checked_add(len).ok_or(HwxError::BoundsExceeded {
            context: "section.end",
            value: u64::MAX,
            limit: bytes.len() as u64,
        })?;
        if end > bytes.len() {
            return Err(HwxError::BoundsExceeded {
                context: "section.end",
                value: end as u64,
                limit: bytes.len() as u64,
            });
        }
        let expected_start = checked_align_up(prev_end, align as usize).ok_or(
            HwxError::BoundsExceeded {
                context: "section.expected_start",
                value: u64::MAX,
                limit: bytes.len() as u64,
            },
        )?;
        if start < prev_end {
            return Err(HwxError::InvalidSectionTable(format!(
                "section {:?} offset {start} overlaps previous region ending at {prev_end}",
                kind
            )));
        }
        if start != expected_start {
            return Err(HwxError::InvalidSectionTable(format!(
                "section {:?} offset {start} != canonical aligned offset {expected_start}",
                kind
            )));
        }
        ensure_zero_padding(&bytes[prev_end..start], "hwx.inter_section_padding")?;
        let actual_sec_crc = crc32_ieee(&bytes[start..end]);
        if actual_sec_crc != section_crc32 {
            return Err(HwxError::ChecksumMismatch {
                context: kind.label(),
                expected: section_crc32,
                actual: actual_sec_crc,
            });
        }
        prev_end = end;

        section_headers.push(HwxSectionHeader {
            kind,
            align,
            file_offset,
            size,
            entry_count,
            section_crc32,
        });
    }

    let canonical_eof = checked_align_up(prev_end, HWX_CMD_ALIGN).ok_or(HwxError::BoundsExceeded {
        context: "hwx.eof",
        value: u64::MAX,
        limit: bytes.len() as u64,
    })?;
    if canonical_eof != bytes.len() {
        return Err(HwxError::InvalidLength {
            context: "hwx.trailing_bytes",
            actual: bytes.len(),
            expected: canonical_eof,
        });
    }
    ensure_zero_padding(&bytes[prev_end..bytes.len()], "hwx.trailing_padding")?;

    // Decode each individual section payload.
    let mut generic: Option<HwxGenericSection> = None;
    let mut task_descriptors: Option<Vec<H14TaskDescriptor>> = None;
    let mut tiles: Option<Vec<HwxTileRecord>> = None;
    let mut text_properties: Option<HwxTextProperties> = None;
    let mut weights: Option<HwxWeightsSection> = None;
    let mut io_binds: Option<(Vec<DrmAneExecIo>, Vec<DrmAneGenericBind>)> = None;
    let mut sram_plan: Option<HwxSramPlanSection> = None;

    for sh in &section_headers {
        let slice = &bytes[sh.file_offset as usize..(sh.file_offset + sh.size) as usize];
        match sh.kind {
            HwxSectionKind::Generic => {
                let parsed = decode_generic_section(slice)?;
                if parsed.tensors.len() as u32 != sh.entry_count {
                    return Err(HwxError::MalformedPayload {
                        section: "Generic",
                        detail: format!(
                            "entry_count={} != tensor_count={}",
                            sh.entry_count,
                            parsed.tensors.len()
                        ),
                    });
                }
                generic = Some(parsed);
            }
            HwxSectionKind::Operation => {
                let parsed = decode_td_stream(slice)?;
                if parsed.len() as u32 != header.td_count || parsed.len() as u32 != sh.entry_count {
                    return Err(HwxError::MalformedPayload {
                        section: "Operation",
                        detail: format!(
                            "TD count mismatch: decoded={}, header={}, section={}",
                            parsed.len(),
                            header.td_count,
                            sh.entry_count
                        ),
                    });
                }
                task_descriptors = Some(parsed);
            }
            HwxSectionKind::Procedure => {
                let parsed = decode_procedure_section(slice)?;
                if parsed.len() as u32 != sh.entry_count {
                    return Err(HwxError::MalformedPayload {
                        section: "Procedure",
                        detail: format!(
                            "tile count mismatch: decoded={}, section={}",
                            parsed.len(),
                            sh.entry_count
                        ),
                    });
                }
                tiles = Some(parsed);
            }
            HwxSectionKind::TextProperties => {
                if sh.entry_count != 1 {
                    return Err(HwxError::MalformedPayload {
                        section: "TextProperties",
                        detail: format!("entry_count must be 1, got {}", sh.entry_count),
                    });
                }
                text_properties = Some(decode_text_properties_section(slice)?);
            }
            HwxSectionKind::Weights => {
                let parsed = decode_weights_section(slice)?;
                if parsed.weights.len() as u32 != sh.entry_count {
                    return Err(HwxError::MalformedPayload {
                        section: "Weights",
                        detail: format!(
                            "weight count mismatch: decoded={}, section={}",
                            parsed.weights.len(),
                            sh.entry_count
                        ),
                    });
                }
                weights = Some(parsed);
            }
            HwxSectionKind::IoBinds => {
                let (exec_io, generic_binds) = decode_io_binds_section(slice)?;
                if exec_io.len() as u32 != header.io_bind_count
                    || generic_binds.len() as u32 != header.generic_bind_count
                    || (exec_io.len() + generic_binds.len()) as u32 != sh.entry_count
                {
                    return Err(HwxError::MalformedPayload {
                        section: "IoBinds",
                        detail: "bind counts disagree with HWX header / section entry_count"
                            .to_string(),
                    });
                }
                io_binds = Some((exec_io, generic_binds));
            }
            HwxSectionKind::SramPlan => {
                let parsed = decode_sram_plan_section(slice)?;
                if parsed.allocations.len() as u32 != sh.entry_count {
                    return Err(HwxError::MalformedPayload {
                        section: "SramPlan",
                        detail: format!(
                            "allocation count mismatch: decoded={}, section={}",
                            parsed.allocations.len(),
                            sh.entry_count
                        ),
                    });
                }
                if parsed.peak_sram_bytes != header.peak_sram_bytes {
                    return Err(HwxError::MalformedPayload {
                        section: "SramPlan",
                        detail: format!(
                            "peak_sram_bytes={} != header.peak_sram_bytes={}",
                            parsed.peak_sram_bytes, header.peak_sram_bytes
                        ),
                    });
                }
                sram_plan = Some(parsed);
            }
        }
    }

    let generic = generic.ok_or_else(|| {
        HwxError::InvalidSectionTable("missing required Section 1 (Generic)".to_string())
    })?;
    let task_descriptors = task_descriptors.ok_or_else(|| {
        HwxError::InvalidSectionTable("missing required Section 2 (Operation)".to_string())
    })?;
    let tiles = tiles.ok_or_else(|| {
        HwxError::InvalidSectionTable("missing required Section 3 (Procedure)".to_string())
    })?;
    let text_properties = text_properties.ok_or_else(|| {
        HwxError::InvalidSectionTable("missing required Section 4 (TextProperties)".to_string())
    })?;
    let (exec_io, generic_binds) = io_binds.ok_or_else(|| {
        HwxError::InvalidSectionTable("missing required Section 6 (IoBinds)".to_string())
    })?;
    let sram_plan = sram_plan.ok_or_else(|| {
        HwxError::InvalidSectionTable("missing required Section 7 (SramPlan)".to_string())
    })?;

    // Cross-section consistency checks (tiles cover exact TD stream; weights match tensor refs).
    let mut covered_tds = 0u32;
    for tile in &tiles {
        if tile.first_td_index != covered_tds || tile.td_count == 0 {
            return Err(HwxError::MalformedPayload {
                section: "Procedure",
                detail: format!(
                    "tile {} TD slice ({}..+{}) does not contiguously partition Operation stream",
                    tile.tile_index, tile.first_td_index, tile.td_count
                ),
            });
        }
        covered_tds = covered_tds
            .checked_add(tile.td_count)
            .ok_or(HwxError::BoundsExceeded {
                context: "procedure.td_count",
                value: u64::MAX,
                limit: HWX_MAX_TD_COUNT as u64,
            })?;
        if (tile.peak_sram_bytes as usize) > H14_HARD_SRAM_LIMIT_BYTES {
            return Err(HwxError::SramLimitExceeded {
                required_bytes: u64::from(tile.peak_sram_bytes),
                limit_bytes: H14_HARD_SRAM_LIMIT_BYTES as u64,
            });
        }
    }
    if covered_tds != header.td_count {
        return Err(HwxError::MalformedPayload {
            section: "Procedure",
            detail: format!(
                "tiles cover {covered_tds} TDs, but Operation section has {}",
                header.td_count
            ),
        });
    }

    let decoded = DecodedHwx {
        header,
        section_headers,
        generic,
        task_descriptors,
        tiles,
        text_properties,
        weights,
        exec_io,
        generic_binds,
        sram_plan,
    };

    // Verify every tile and decoded TD's metadata, tile extents, bank/budget containment,
    // and pairwise intra-TD SRAM non-overlap using O(log T) tensor lookups.
    if decoded.generic.sram_budget_bytes != decoded.text_properties.sram_budget_bytes
        || decoded.sram_plan.sram_budget_bytes != decoded.text_properties.sram_budget_bytes
    {
        return Err(HwxError::MalformedPayload {
            section: "TextProperties",
            detail: format!(
                "sram_budget_bytes mismatch across Generic ({}), TextProperties ({}), and SramPlan ({})",
                decoded.generic.sram_budget_bytes,
                decoded.text_properties.sram_budget_bytes,
                decoded.sram_plan.sram_budget_bytes
            ),
        });
    }

    let tensor_map: BTreeMap<TensorId, &HwxTensorRecord> = decoded
        .generic
        .tensors
        .iter()
        .map(|t| (t.tensor_id, t))
        .collect();

    let strategy = decoded.tile_strategy();
    let align_bytes = decoded.text_properties.sram_align_bytes as usize;
    let align_u64 = align_bytes as u64;
    let sram_budget = u64::from(decoded.text_properties.sram_budget_bytes);
    let pingpong =
        (decoded.text_properties.property_flags & PROP_FLAG_DOUBLE_BUFFER_PINGPONG) != 0;
    let per_tile_cap = if pingpong {
        ((sram_budget / 2) / align_u64) * align_u64
    } else {
        sram_budget
    };
    if per_tile_cap < align_u64 {
        return Err(HwxError::SramLimitExceeded {
            required_bytes: align_u64,
            limit_bytes: sram_budget,
        });
    }
    if u64::from(decoded.header.peak_sram_bytes) > sram_budget {
        return Err(HwxError::SramLimitExceeded {
            required_bytes: u64::from(decoded.header.peak_sram_bytes),
            limit_bytes: sram_budget,
        });
    }

    for (t_pos, tile) in decoded.tiles.iter().enumerate() {
        let bank_base = u64::from(tile.sram_bank_base_offset);
        if !bank_base.is_multiple_of(align_u64) {
            return Err(HwxError::AlignmentViolation {
                context: "procedure.tile.sram_bank_base_offset",
                value: bank_base,
                align: align_u64,
            });
        }
        if pingpong && decoded.tiles.len() >= 2 {
            if bank_base != 0 && bank_base != per_tile_cap {
                return Err(HwxError::MalformedPayload {
                    section: "Procedure",
                    detail: format!(
                        "tile {} has invalid PingPong bank base {bank_base:#x} (expected 0 or {per_tile_cap:#x})",
                        tile.tile_index
                    ),
                });
            }
        } else if bank_base != 0 {
            return Err(HwxError::MalformedPayload {
                section: "Procedure",
                detail: format!(
                    "tile {} has non-zero bank base {bank_base:#x} without dual-bank PingPong",
                    tile.tile_index
                ),
            });
        }
        if u64::from(tile.peak_sram_bytes) > per_tile_cap {
            return Err(HwxError::SramLimitExceeded {
                required_bytes: u64::from(tile.peak_sram_bytes),
                limit_bytes: per_tile_cap,
            });
        }
        let bank_end = bank_base
            .checked_add(per_tile_cap)
            .ok_or(HwxError::BoundsExceeded {
                context: "procedure.tile.bank_end",
                value: u64::MAX,
                limit: sram_budget,
            })?;
        if bank_end > sram_budget || bank_end > H14_HARD_SRAM_LIMIT_BYTES as u64 {
            return Err(HwxError::SramLimitExceeded {
                required_bytes: bank_end,
                limit_bytes: sram_budget.min(H14_HARD_SRAM_LIMIT_BYTES as u64),
            });
        }
        if strategy == TileStrategy::PerOp3d && tile.td_count != 1 {
            return Err(HwxError::MalformedPayload {
                section: "Procedure",
                detail: format!(
                    "PerOp3d tile {} must execute exactly 1 TD, got {}",
                    tile.tile_index, tile.td_count
                ),
            });
        }
        if tile.accumulate_partial {
            if t_pos == 0 {
                return Err(HwxError::MalformedPayload {
                    section: "Procedure",
                    detail: "tile 0 cannot set accumulate_partial=true".to_string(),
                });
            }
            let prev = &decoded.tiles[t_pos - 1];
            let prev_k_end = u64::from(prev.k_start).checked_add(u64::from(prev.k_len));
            if prev.op_start != tile.op_start
                || prev.op_end != tile.op_end
                || prev.m_start != tile.m_start
                || prev.m_len != tile.m_len
                || prev.n_start != tile.n_start
                || prev.n_len != tile.n_len
                || prev.sram_bank_base_offset != tile.sram_bank_base_offset
                || prev_k_end != Some(u64::from(tile.k_start))
            {
                return Err(HwxError::MalformedPayload {
                    section: "Procedure",
                    detail: format!(
                        "K-split tile {} does not contiguously continue tile {} on same (M,N) and bank",
                        tile.tile_index, prev.tile_index
                    ),
                });
            }
        }
        if let TileStrategy::FusedSpatial(axis) = strategy {
            let m_end = u64::from(tile.m_start)
                .checked_add(u64::from(tile.m_len))
                .ok_or(HwxError::BoundsExceeded {
                    context: "procedure.tile.m_end",
                    value: u64::MAX,
                    limit: u64::from(u32::MAX),
                })?;
            for tr in &decoded.generic.tensors {
                if tr.role != MemoryRole::Weight && m_end > tr.shape.dim(axis) as u64 {
                    return Err(HwxError::MalformedPayload {
                        section: "Procedure",
                        detail: format!(
                            "FusedSpatial tile {} range {}..{} exceeds TensorId({}) axis {:?}={}",
                            tile.tile_index,
                            tile.m_start,
                            m_end,
                            tr.tensor_id.0,
                            axis,
                            tr.shape.dim(axis)
                        ),
                    });
                }
            }
        }

        let td_start = tile.first_td_index as usize;
        let td_end = td_start + tile.td_count as usize;
        for td in &decoded.task_descriptors[td_start..td_end] {
            validate_decoded_td_against_tile(
                td,
                tile,
                &tensor_map,
                strategy,
                align_bytes,
                bank_base,
                bank_end,
                sram_budget,
            )?;
        }
    }

    Ok(decoded)
}

#[allow(clippy::too_many_arguments)]
fn validate_decoded_td_against_tile(
    td: &H14TaskDescriptor,
    tile: &HwxTileRecord,
    tensor_map: &BTreeMap<TensorId, &HwxTensorRecord>,
    strategy: TileStrategy,
    align_bytes: usize,
    bank_base: u64,
    bank_end: u64,
    sram_budget: u64,
) -> Result<(), HwxError> {
    let idx = td.td_index as usize;
    if td.tile_index != tile.tile_index {
        return Err(HwxError::InvalidTaskDescriptor {
            td_index: idx,
            detail: format!(
                "td.tile_index={} mismatches owning tile {}",
                td.tile_index, tile.tile_index
            ),
        });
    }
    if td.tile_m_start != tile.m_start
        || td.tile_m_len != tile.m_len
        || td.tile_n_start != tile.n_start
        || td.tile_n_len != tile.n_len
        || td.tile_k_start != tile.k_start
        || td.tile_k_len != tile.k_len
    {
        return Err(HwxError::InvalidTaskDescriptor {
            td_index: idx,
            detail: format!(
                "TD tile coordinates disagree with owning HwxTileRecord {}",
                tile.tile_index
            ),
        });
    }

    let lookup = |raw_id: u32| -> Result<&HwxTensorRecord, HwxError> {
        tensor_map
            .get(&TensorId(raw_id))
            .copied()
            .ok_or_else(|| HwxError::InvalidTaskDescriptor {
                td_index: idx,
                detail: format!("unknown TensorId({raw_id}) referenced by TD"),
            })
    };
    let src0_rec = lookup(td.src0_tensor_id)?;
    let dst_rec = lookup(td.dst_tensor_id)?;
    let src1_rec = if td.src1_tensor_id != HWX_NO_ID {
        Some(lookup(td.src1_tensor_id)?)
    } else {
        None
    };
    let src2_rec = if td.src2_tensor_id != HWX_NO_ID {
        Some(lookup(td.src2_tensor_id)?)
    } else {
        None
    };

    if td.dim_n as usize != dst_rec.shape.n
        || td.dim_c as usize != dst_rec.shape.c
        || td.dim_h as usize != dst_rec.shape.h
        || td.dim_w as usize != dst_rec.shape.w
    {
        return Err(HwxError::InvalidTaskDescriptor {
            td_index: idx,
            detail: format!(
                "TD dims [{}, {}, {}, {}] mismatch dst TensorId({}) shape {:?}",
                td.dim_n,
                td.dim_c,
                td.dim_h,
                td.dim_w,
                dst_rec.tensor_id.0,
                dst_rec.shape.dims()
            ),
        });
    }
    if td.input_dtype != src0_rec.dtype || td.output_dtype != dst_rec.dtype {
        return Err(HwxError::InvalidTaskDescriptor {
            td_index: idx,
            detail: format!(
                "TD dtypes ({:?} -> {:?}) mismatch Generic tensor dtypes ({:?} -> {:?})",
                td.input_dtype, td.output_dtype, src0_rec.dtype, dst_rec.dtype
            ),
        });
    }

    let check_range = |start: u32, len: u32, limit: usize, label: &'static str| -> Result<u64, HwxError> {
        let end = u64::from(start)
            .checked_add(u64::from(len))
            .ok_or(HwxError::BoundsExceeded {
                context: label,
                value: u64::MAX,
                limit: limit as u64,
            })?;
        if len == 0 || end > limit as u64 {
            return Err(HwxError::InvalidTaskDescriptor {
                td_index: idx,
                detail: format!("{label} range {start}..{end} exceeds extent {limit}"),
            });
        }
        Ok(end)
    };

    match td.opcode {
        OpOpcode::MatMulConv1x1 => {
            let wt_rec = src1_rec.ok_or_else(|| HwxError::InvalidTaskDescriptor {
                td_index: idx,
                detail: "MatMulConv1x1 missing src1 weight tensor".to_string(),
            })?;
            let is_conv1x1 = (td.subop_flags & 0x01) == 0;
            let transpose_rhs = (td.subop_flags & (1 << 1)) != 0;
            let (m_full, n_full, k_full) = if is_conv1x1 {
                if wt_rec.shape.c != src0_rec.shape.c
                    || wt_rec.shape.h != 1
                    || wt_rec.shape.w != 1
                    || dst_rec.shape
                        != TensorShape::nchw(
                            src0_rec.shape.n,
                            wt_rec.shape.n,
                            src0_rec.shape.h,
                            src0_rec.shape.w,
                        )
                {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "Conv1x1 tensor shapes inconsistent with Generic section"
                            .to_string(),
                    });
                }
                let m_full =
                    src0_rec
                        .shape
                        .h
                        .checked_mul(src0_rec.shape.w)
                        .ok_or(HwxError::BoundsExceeded {
                            context: "td.conv1x1.m_full",
                            value: u64::MAX,
                            limit: usize::MAX as u64,
                        })?;
                (m_full, wt_rec.shape.n, src0_rec.shape.c)
            } else {
                let (wt_k, n_full) = if transpose_rhs {
                    (wt_rec.shape.w, wt_rec.shape.h)
                } else {
                    (wt_rec.shape.h, wt_rec.shape.w)
                };
                if wt_k != src0_rec.shape.w
                    || (wt_rec.shape.n != 1 && wt_rec.shape.n != src0_rec.shape.n)
                    || (wt_rec.shape.c != 1 && wt_rec.shape.c != src0_rec.shape.c)
                    || dst_rec.shape
                        != TensorShape::nchw(
                            src0_rec.shape.n,
                            src0_rec.shape.c,
                            src0_rec.shape.h,
                            n_full,
                        )
                {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "MatMul tensor shapes inconsistent with Generic section"
                            .to_string(),
                    });
                }
                (src0_rec.shape.h, n_full, src0_rec.shape.w)
            };
            if td.aux_k_or_stride as usize != k_full {
                return Err(HwxError::InvalidTaskDescriptor {
                    td_index: idx,
                    detail: format!(
                        "MatMulConv1x1 aux_k_or_stride={} != tensor K={k_full}",
                        td.aux_k_or_stride
                    ),
                });
            }
            if let Some(bias_rec) = src2_rec
                && bias_rec.shape.numel() != Some(n_full)
            {
                return Err(HwxError::InvalidTaskDescriptor {
                    td_index: idx,
                    detail: format!(
                        "MatMulConv1x1 bias numel {:?} != N={n_full}",
                        bias_rec.shape.numel()
                    ),
                });
            }
            if strategy == TileStrategy::PerOp3d {
                check_range(td.tile_m_start, td.tile_m_len, m_full, "td.matmul.m")?;
                check_range(td.tile_n_start, td.tile_n_len, n_full, "td.matmul.n")?;
                let k_end = check_range(td.tile_k_start, td.tile_k_len, k_full, "td.matmul.k")?;
                let td_accum = (td.subop_flags & (1 << 4)) != 0;
                if td_accum != tile.accumulate_partial {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: format!(
                            "MatMulConv1x1 accumulate_partial={td_accum} mismatches tile {}",
                            tile.accumulate_partial
                        ),
                    });
                }
                if !td_accum && td.tile_k_start != 0 {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: format!(
                            "MatMulConv1x1 non-partial K-tile must start at 0, got {}",
                            td.tile_k_start
                        ),
                    });
                }
                if k_end < k_full as u64 && td.src2_tensor_id != HWX_NO_ID {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "MatMulConv1x1 non-last K-tile must not set bias src2".to_string(),
                    });
                }
            }
        }
        OpOpcode::DepthwiseConv1d => {
            let wt_rec = src1_rec.ok_or_else(|| HwxError::InvalidTaskDescriptor {
                td_index: idx,
                detail: "DepthwiseConv1d missing src1 weight tensor".to_string(),
            })?;
            let k_sz = td.aux_k_or_stride as usize;
            if src0_rec.shape.n != dst_rec.shape.n
                || src0_rec.shape.c != dst_rec.shape.c
                || src0_rec.shape.h != dst_rec.shape.h
                || wt_rec.shape != TensorShape::nchw(src0_rec.shape.c, 1, 1, k_sz)
            {
                return Err(HwxError::InvalidTaskDescriptor {
                    td_index: idx,
                    detail: "DepthwiseConv1d tensor shapes inconsistent with Generic section"
                        .to_string(),
                });
            }
            if let Some(bias_rec) = src2_rec
                && bias_rec.shape.numel() != Some(src0_rec.shape.c)
            {
                return Err(HwxError::InvalidTaskDescriptor {
                    td_index: idx,
                    detail: format!(
                        "DepthwiseConv1d bias numel {:?} != C={}",
                        bias_rec.shape.numel(),
                        src0_rec.shape.c
                    ),
                });
            }
            if strategy == TileStrategy::PerOp3d {
                check_range(td.tile_m_start, td.tile_m_len, dst_rec.shape.w, "td.dw.w")?;
                check_range(td.tile_n_start, td.tile_n_len, src0_rec.shape.c, "td.dw.c")?;
                check_range(td.tile_k_start, td.tile_k_len, k_sz, "td.dw.k")?;
            }
        }
        OpOpcode::LayerNorm => {
            let axis = TensorAxis::from_u8(td.subop_flags & 0x03).ok_or_else(|| {
                HwxError::InvalidTaskDescriptor {
                    td_index: idx,
                    detail: "invalid LayerNorm axis".to_string(),
                }
            })?;
            if src0_rec.shape != dst_rec.shape {
                return Err(HwxError::InvalidTaskDescriptor {
                    td_index: idx,
                    detail: "LayerNorm src0/dst shape mismatch".to_string(),
                });
            }
            let norm_dim = src0_rec.shape.dim(axis);
            if let Some(g) = src1_rec
                && g.shape.numel() != Some(norm_dim)
            {
                return Err(HwxError::InvalidTaskDescriptor {
                    td_index: idx,
                    detail: format!("LayerNorm gamma numel {:?} != {norm_dim}", g.shape.numel()),
                });
            }
            if let Some(b) = src2_rec
                && b.shape.numel() != Some(norm_dim)
            {
                return Err(HwxError::InvalidTaskDescriptor {
                    td_index: idx,
                    detail: format!("LayerNorm beta numel {:?} != {norm_dim}", b.shape.numel()),
                });
            }
            if strategy == TileStrategy::PerOp3d {
                let numel = src0_rec.shape.numel().ok_or(HwxError::BoundsExceeded {
                    context: "td.ln.numel",
                    value: u64::MAX,
                    limit: HWX_MAX_TENSOR_ELEMENTS as u64,
                })?;
                let total_slices = numel / norm_dim.max(1);
                check_range(td.tile_m_start, td.tile_m_len, total_slices, "td.ln.slices")?;
                if td.tile_n_start != 0
                    || td.tile_n_len as usize != norm_dim
                    || td.tile_k_start != 0
                    || td.tile_k_len as usize != norm_dim
                {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: format!(
                            "LayerNorm PerOp3d n/k range must match norm_dim={norm_dim}"
                        ),
                    });
                }
            }
        }
        OpOpcode::Softmax => {
            let axis = TensorAxis::from_u8(td.subop_flags & 0x03).ok_or_else(|| {
                HwxError::InvalidTaskDescriptor {
                    td_index: idx,
                    detail: "invalid Softmax axis".to_string(),
                }
            })?;
            if src0_rec.shape != dst_rec.shape {
                return Err(HwxError::InvalidTaskDescriptor {
                    td_index: idx,
                    detail: "Softmax src0/dst shape mismatch".to_string(),
                });
            }
            let sm_dim = src0_rec.shape.dim(axis);
            if strategy == TileStrategy::PerOp3d {
                let numel = src0_rec.shape.numel().ok_or(HwxError::BoundsExceeded {
                    context: "td.sm.numel",
                    value: u64::MAX,
                    limit: HWX_MAX_TENSOR_ELEMENTS as u64,
                })?;
                let total_slices = numel / sm_dim.max(1);
                check_range(td.tile_m_start, td.tile_m_len, total_slices, "td.sm.slices")?;
                if td.tile_n_start != 0
                    || td.tile_n_len as usize != sm_dim
                    || td.tile_k_start != 0
                    || td.tile_k_len as usize != sm_dim
                {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: format!("Softmax PerOp3d n/k range must match sm_dim={sm_dim}"),
                    });
                }
            }
        }
        OpOpcode::Activation => {
            if src0_rec.shape != dst_rec.shape {
                return Err(HwxError::InvalidTaskDescriptor {
                    td_index: idx,
                    detail: "Activation src0/dst shape mismatch".to_string(),
                });
            }
            if strategy == TileStrategy::PerOp3d {
                let total_elems = src0_rec.shape.numel().ok_or(HwxError::BoundsExceeded {
                    context: "td.act.numel",
                    value: u64::MAX,
                    limit: HWX_MAX_TENSOR_ELEMENTS as u64,
                })?;
                check_range(td.tile_m_start, td.tile_m_len, total_elems, "td.act.elems")?;
                if td.tile_n_start != 0
                    || td.tile_n_len != 1
                    || td.tile_k_start != 0
                    || td.tile_k_len != 1
                {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "Activation PerOp3d n/k range must be 0..1".to_string(),
                    });
                }
            }
        }
        OpOpcode::ResidualAdd => {
            let rhs_rec = src1_rec.ok_or_else(|| HwxError::InvalidTaskDescriptor {
                td_index: idx,
                detail: "ResidualAdd missing src1 rhs tensor".to_string(),
            })?;
            if src0_rec.shape != dst_rec.shape {
                return Err(HwxError::InvalidTaskDescriptor {
                    td_index: idx,
                    detail: "ResidualAdd lhs/dst shape mismatch".to_string(),
                });
            }
            let bcast_ok = (rhs_rec.shape.n == 1 || rhs_rec.shape.n == src0_rec.shape.n)
                && (rhs_rec.shape.c == 1 || rhs_rec.shape.c == src0_rec.shape.c)
                && (rhs_rec.shape.h == 1 || rhs_rec.shape.h == src0_rec.shape.h)
                && (rhs_rec.shape.w == 1 || rhs_rec.shape.w == src0_rec.shape.w);
            if !bcast_ok {
                return Err(HwxError::InvalidTaskDescriptor {
                    td_index: idx,
                    detail: "ResidualAdd rhs shape not broadcast-compatible with lhs".to_string(),
                });
            }
            if strategy == TileStrategy::PerOp3d {
                let total_elems = src0_rec.shape.numel().ok_or(HwxError::BoundsExceeded {
                    context: "td.add.numel",
                    value: u64::MAX,
                    limit: HWX_MAX_TENSOR_ELEMENTS as u64,
                })?;
                check_range(td.tile_m_start, td.tile_m_len, total_elems, "td.add.elems")?;
                if td.tile_n_start != 0
                    || td.tile_n_len != 1
                    || td.tile_k_start != 0
                    || td.tile_k_len != 1
                {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "ResidualAdd PerOp3d n/k range must be 0..1".to_string(),
                    });
                }
            }
        }
        OpOpcode::FlashAttention => {
            let k_rec = src1_rec.ok_or_else(|| HwxError::InvalidTaskDescriptor {
                td_index: idx,
                detail: "FlashAttention missing src1 K tensor".to_string(),
            })?;
            let v_rec = src2_rec.ok_or_else(|| HwxError::InvalidTaskDescriptor {
                td_index: idx,
                detail: "FlashAttention missing src2 V tensor".to_string(),
            })?;
            let (batch, h_q, s_q, d_head) = (
                src0_rec.shape.n,
                src0_rec.shape.c,
                src0_rec.shape.h,
                src0_rec.shape.w,
            );
            let h_kv = ((td.param1_bits >> 16) & 0xffff) as usize;
            let s_kv = td.aux_k_or_stride as usize;
            if dst_rec.shape != src0_rec.shape
                || k_rec.shape != TensorShape::nchw(batch, h_kv, s_kv, d_head)
                || v_rec.shape != k_rec.shape
                || k_rec.dtype != v_rec.dtype
            {
                return Err(HwxError::InvalidTaskDescriptor {
                    td_index: idx,
                    detail: "FlashAttention tensor shapes or KV dtypes inconsistent with Generic section".to_string(),
                });
            }
            let kv_dtype_ok = match src0_rec.dtype {
                DType::Fp16 => matches!(k_rec.dtype, DType::Fp16 | DType::Int8),
                DType::Fp32 => k_rec.dtype == DType::Fp32,
                _ => false,
            };
            if !kv_dtype_ok {
                return Err(HwxError::InvalidTaskDescriptor {
                    td_index: idx,
                    detail: format!(
                        "FlashAttention KV dtype {:?} incompatible with Q dtype {:?}",
                        k_rec.dtype, src0_rec.dtype
                    ),
                });
            }
            let gqa_ratio = h_q / h_kv;
            let is_first_kv = (td.subop_flags & (1 << 3)) != 0;
            let is_last_kv = (td.subop_flags & (1 << 4)) != 0;
            match strategy {
                TileStrategy::PerOp3d => {
                    check_range(td.tile_m_start, td.tile_m_len, s_q, "td.fa.q")?;
                    check_range(td.tile_n_start, td.tile_n_len, h_q, "td.fa.h")?;
                    let kv_end = check_range(td.tile_k_start, td.tile_k_len, s_kv, "td.fa.kv")?;
                    if !(td.tile_n_start as usize).is_multiple_of(gqa_ratio)
                        || !(td.tile_n_len as usize).is_multiple_of(gqa_ratio)
                    {
                        return Err(HwxError::InvalidTaskDescriptor {
                            td_index: idx,
                            detail: format!(
                                "FlashAttention head tile {}..+{} not aligned to gqa_ratio={gqa_ratio}",
                                td.tile_n_start, td.tile_n_len
                            ),
                        });
                    }
                    if is_first_kv != (td.tile_k_start == 0) {
                        return Err(HwxError::InvalidTaskDescriptor {
                            td_index: idx,
                            detail: "FlashAttention is_first_kv flag mismatches tile_k_start == 0"
                                .to_string(),
                        });
                    }
                    if is_last_kv != (kv_end == s_kv as u64) {
                        return Err(HwxError::InvalidTaskDescriptor {
                            td_index: idx,
                            detail: "FlashAttention is_last_kv flag mismatches tile_k_end == S_kv"
                                .to_string(),
                        });
                    }
                    if (!is_first_kv) != tile.accumulate_partial {
                        return Err(HwxError::InvalidTaskDescriptor {
                            td_index: idx,
                            detail: format!(
                                "FlashAttention !is_first_kv ({}) mismatches tile.accumulate_partial ({})",
                                !is_first_kv, tile.accumulate_partial
                            ),
                        });
                    }
                    let bh_g = batch.saturating_mul(td.tile_n_len as usize);
                    let req = flash_attention_scratch_layout(
                        bh_g,
                        td.tile_m_len as usize,
                        td.tile_k_len as usize,
                        d_head,
                    )
                    .ok_or(HwxError::BoundsExceeded {
                        context: "td.fa.scratch",
                        value: u64::MAX,
                        limit: H14_HARD_SRAM_LIMIT_BYTES as u64,
                    })?
                    .total_bytes;
                    if (td.scratch_sram_bytes as usize) < req {
                        return Err(HwxError::InvalidTaskDescriptor {
                            td_index: idx,
                            detail: format!(
                                "FlashAttention tile scratch {} B < required {req} B",
                                td.scratch_sram_bytes
                            ),
                        });
                    }
                }
                TileStrategy::Untiled => {
                    if !is_first_kv || !is_last_kv {
                        return Err(HwxError::InvalidTaskDescriptor {
                            td_index: idx,
                            detail: "Untiled FlashAttention must set both is_first_kv and is_last_kv"
                                .to_string(),
                        });
                    }
                    let bh = batch.saturating_mul(h_q);
                    let req = flash_attention_scratch_layout(bh, s_q, s_kv, d_head)
                        .ok_or(HwxError::BoundsExceeded {
                            context: "td.fa.untiled_scratch",
                            value: u64::MAX,
                            limit: H14_HARD_SRAM_LIMIT_BYTES as u64,
                        })?
                        .total_bytes;
                    if (td.scratch_sram_bytes as usize) < req {
                        return Err(HwxError::InvalidTaskDescriptor {
                            td_index: idx,
                            detail: format!(
                                "Untiled FlashAttention scratch {} B < required {req} B",
                                td.scratch_sram_bytes
                            ),
                        });
                    }
                }
                TileStrategy::FusedSpatial(_) => {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "FlashAttention does not support FusedSpatial tiling".to_string(),
                    });
                }
            }
        }
        OpOpcode::QuantizedMatMul => {
            let wt_rec = src1_rec.ok_or_else(|| HwxError::InvalidTaskDescriptor {
                td_index: idx,
                detail: "QuantizedMatMul missing src1 weight_q4 tensor".to_string(),
            })?;
            let sz_rec = src2_rec.ok_or_else(|| HwxError::InvalidTaskDescriptor {
                td_index: idx,
                detail: "QuantizedMatMul missing src2 scale_zero tensor".to_string(),
            })?;
            let is_conv1x1 = (td.subop_flags & 0x01) == 0;
            let transpose_rhs = (td.subop_flags & (1 << 1)) != 0;
            let asym = (td.subop_flags & (1 << 2)) != 0;
            let group_size = QuantGroupSize::from_u8((td.subop_flags >> 3) & 0x03).ok_or_else(
                || HwxError::InvalidTaskDescriptor {
                    td_index: idx,
                    detail: "invalid QuantizedMatMul QuantGroupSize".to_string(),
                },
            )?;
            let expected_q4 = if asym { DType::UInt4Asym } else { DType::Int4Sym };
            if wt_rec.dtype != expected_q4 || sz_rec.dtype != DType::Fp16 {
                return Err(HwxError::InvalidTaskDescriptor {
                    td_index: idx,
                    detail: format!(
                        "QuantizedMatMul dtypes mismatch: wt={:?} (exp {:?}), sz={:?} (exp Fp16)",
                        wt_rec.dtype, expected_q4, sz_rec.dtype
                    ),
                });
            }
            let (m_full, n_full, k_full) = if is_conv1x1 {
                if wt_rec.shape.c != src0_rec.shape.c
                    || wt_rec.shape.h != 1
                    || wt_rec.shape.w != 1
                    || dst_rec.shape
                        != TensorShape::nchw(
                            src0_rec.shape.n,
                            wt_rec.shape.n,
                            src0_rec.shape.h,
                            src0_rec.shape.w,
                        )
                {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "QuantizedConv1x1 tensor shapes inconsistent with Generic section"
                            .to_string(),
                    });
                }
                let m_full =
                    src0_rec
                        .shape
                        .h
                        .checked_mul(src0_rec.shape.w)
                        .ok_or(HwxError::BoundsExceeded {
                            context: "td.qconv1x1.m_full",
                            value: u64::MAX,
                            limit: usize::MAX as u64,
                        })?;
                (m_full, wt_rec.shape.n, src0_rec.shape.c)
            } else {
                let (wt_k, n_full) = if transpose_rhs {
                    (wt_rec.shape.w, wt_rec.shape.h)
                } else {
                    (wt_rec.shape.h, wt_rec.shape.w)
                };
                if wt_k != src0_rec.shape.w
                    || wt_rec.shape.n != 1
                    || wt_rec.shape.c != 1
                    || dst_rec.shape
                        != TensorShape::nchw(
                            src0_rec.shape.n,
                            src0_rec.shape.c,
                            src0_rec.shape.h,
                            n_full,
                        )
                {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "QuantizedMatMul tensor shapes inconsistent with Generic section"
                            .to_string(),
                    });
                }
                (src0_rec.shape.h, n_full, src0_rec.shape.w)
            };
            if td.aux_k_or_stride as usize != k_full {
                return Err(HwxError::InvalidTaskDescriptor {
                    td_index: idx,
                    detail: format!(
                        "QuantizedMatMul aux_k_or_stride={} != tensor K={k_full}",
                        td.aux_k_or_stride
                    ),
                });
            }
            let g = group_size.resolve(k_full);
            let sz_planes = if asym { 2 } else { 1 };
            let expected_sz = TensorShape::nchw(1, k_full / g, sz_planes, n_full);
            if sz_rec.shape != expected_sz {
                return Err(HwxError::InvalidTaskDescriptor {
                    td_index: idx,
                    detail: format!(
                        "QuantizedMatMul scale_zero shape {:?} != expected {:?}",
                        sz_rec.shape.dims(),
                        expected_sz.dims()
                    ),
                });
            }
            if strategy == TileStrategy::PerOp3d {
                check_range(td.tile_m_start, td.tile_m_len, m_full, "td.qmm.m")?;
                check_range(td.tile_n_start, td.tile_n_len, n_full, "td.qmm.n")?;
                let k_end = check_range(td.tile_k_start, td.tile_k_len, k_full, "td.qmm.k")?;
                let k_step = match group_size {
                    QuantGroupSize::PerChannel => 2,
                    _ => g,
                };
                if !(td.tile_k_start as usize).is_multiple_of(k_step)
                    || !(td.tile_k_len as usize).is_multiple_of(k_step)
                {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: format!(
                            "QuantizedMatMul K tile {}..+{} not aligned to group step {k_step}",
                            td.tile_k_start, td.tile_k_len
                        ),
                    });
                }
                let td_accum = (td.subop_flags & (1 << 6)) != 0;
                let td_last_k = (td.subop_flags & (1 << 7)) != 0;
                if td_accum != tile.accumulate_partial {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: format!(
                            "QuantizedMatMul accumulate_partial={td_accum} mismatches tile {}",
                            tile.accumulate_partial
                        ),
                    });
                }
                if td_last_k != (k_end == k_full as u64) {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: "QuantizedMatMul is_last_k mismatches tile_k_end == K".to_string(),
                    });
                }
                if !td_accum && td.tile_k_start != 0 {
                    return Err(HwxError::InvalidTaskDescriptor {
                        td_index: idx,
                        detail: format!(
                            "QuantizedMatMul non-partial K-tile must start at 0, got {}",
                            td.tile_k_start
                        ),
                    });
                }
            }
        }
    }

    // Compute exact operand spans and verify alignment + bank window + budget containment.
    let (src0_len, src1_len, src2_len, dst_len) =
        td_operand_sram_spans_with_map(td, tensor_map, strategy, align_bytes)?;
    let align_u64 = align_bytes as u64;
    let scratch_span = (td.scratch_sram_bytes > 0).then_some((
        u64::from(td.scratch_sram_offset),
        u64::from(td.scratch_sram_bytes),
    ));

    let check_span = |field: &'static str, off: u64, len: u64| -> Result<(), HwxError> {
        if !off.is_multiple_of(align_u64) {
            return Err(HwxError::AlignmentViolation {
                context: field,
                value: off,
                align: align_u64,
            });
        }
        if len == 0 || !len.is_multiple_of(align_u64) {
            return Err(HwxError::AlignmentViolation {
                context: field,
                value: len,
                align: align_u64,
            });
        }
        let end = off.checked_add(len).ok_or(HwxError::BoundsExceeded {
            context: field,
            value: u64::MAX,
            limit: sram_budget,
        })?;
        if off < bank_base || end > bank_end {
            return Err(HwxError::SramLimitExceeded {
                required_bytes: end.max(off),
                limit_bytes: bank_end,
            });
        }
        if end > sram_budget || end > H14_HARD_SRAM_LIMIT_BYTES as u64 {
            return Err(HwxError::SramLimitExceeded {
                required_bytes: end,
                limit_bytes: sram_budget.min(H14_HARD_SRAM_LIMIT_BYTES as u64),
            });
        }
        Ok(())
    };

    let src0_span = (u64::from(td.src0_sram_offset), src0_len);
    let dst_span = (u64::from(td.dst_sram_offset), dst_len);
    let src1_span = src1_len.map(|l| (u64::from(td.src1_sram_offset), l));
    let src2_span = src2_len.map(|l| (u64::from(td.src2_sram_offset), l));

    check_span("td.src0_sram_span", src0_span.0, src0_span.1)?;
    if let Some((o, l)) = src1_span {
        check_span("td.src1_sram_span", o, l)?;
    }
    if let Some((o, l)) = src2_span {
        check_span("td.src2_sram_span", o, l)?;
    }
    check_span("td.dst_sram_span", dst_span.0, dst_span.1)?;
    if let Some((o, l)) = scratch_span {
        check_span("td.scratch_sram_span", o, l)?;
    }

    // Enforce pairwise intra-TD SRAM non-overlap across (src0, src1, src2, dst, scratch).
    let spans_overlap =
        |a: (u64, u64), b: (u64, u64)| -> bool { a.0 < b.0 + b.1 && b.0 < a.0 + a.1 };
    let inplace_flagged = match td.opcode {
        OpOpcode::Activation => (td.subop_flags & (1 << 4)) != 0,
        OpOpcode::ResidualAdd => (td.subop_flags & (1 << 1)) != 0,
        _ => false,
    };
    let dst_aliases_src0 =
        inplace_flagged && src0_rec.dtype == dst_rec.dtype && dst_span == src0_span;

    if !dst_aliases_src0 && spans_overlap(dst_span, src0_span) {
        return Err(HwxError::InvalidTaskDescriptor {
            td_index: idx,
            detail: format!(
                "dst [{:#x}..{:#x}) illegally overlaps src0 [{:#x}..{:#x})",
                dst_span.0,
                dst_span.0 + dst_span.1,
                src0_span.0,
                src0_span.0 + src0_span.1
            ),
        });
    }
    if let Some(s1) = src1_span {
        let dst_s1_shared =
            dst_aliases_src0 && td.src1_tensor_id == td.src0_tensor_id && s1 == src0_span;
        if !dst_s1_shared && spans_overlap(dst_span, s1) {
            return Err(HwxError::InvalidTaskDescriptor {
                td_index: idx,
                detail: format!(
                    "dst [{:#x}..{:#x}) illegally overlaps src1 [{:#x}..{:#x})",
                    dst_span.0,
                    dst_span.0 + dst_span.1,
                    s1.0,
                    s1.0 + s1.1
                ),
            });
        }
        let src0_src1_shared = td.src0_tensor_id == td.src1_tensor_id
            && src0_span == s1
            && (strategy != TileStrategy::PerOp3d || td.opcode == OpOpcode::ResidualAdd);
        if !src0_src1_shared && spans_overlap(src0_span, s1) {
            return Err(HwxError::InvalidTaskDescriptor {
                td_index: idx,
                detail: format!(
                    "src0 [{:#x}..{:#x}) illegally overlaps src1 [{:#x}..{:#x})",
                    src0_span.0,
                    src0_span.0 + src0_span.1,
                    s1.0,
                    s1.0 + s1.1
                ),
            });
        }
    }
    if let Some(s2) = src2_span {
        if spans_overlap(dst_span, s2) {
            return Err(HwxError::InvalidTaskDescriptor {
                td_index: idx,
                detail: format!(
                    "dst [{:#x}..{:#x}) illegally overlaps src2 [{:#x}..{:#x})",
                    dst_span.0,
                    dst_span.0 + dst_span.1,
                    s2.0,
                    s2.0 + s2.1
                ),
            });
        }
        let src0_src2_shared = td.src0_tensor_id == td.src2_tensor_id
            && src0_span == s2
            && strategy != TileStrategy::PerOp3d;
        if !src0_src2_shared && spans_overlap(src0_span, s2) {
            return Err(HwxError::InvalidTaskDescriptor {
                td_index: idx,
                detail: format!(
                    "src0 [{:#x}..{:#x}) illegally overlaps src2 [{:#x}..{:#x})",
                    src0_span.0,
                    src0_span.0 + src0_span.1,
                    s2.0,
                    s2.0 + s2.1
                ),
            });
        }
        if let Some(s1) = src1_span {
            let src1_src2_shared = td.src1_tensor_id == td.src2_tensor_id
                && s1 == s2
                && td.opcode != OpOpcode::QuantizedMatMul
                && (strategy != TileStrategy::PerOp3d || td.opcode == OpOpcode::LayerNorm);
            if !src1_src2_shared && spans_overlap(s1, s2) {
                return Err(HwxError::InvalidTaskDescriptor {
                    td_index: idx,
                    detail: format!(
                        "src1 [{:#x}..{:#x}) illegally overlaps src2 [{:#x}..{:#x})",
                        s1.0,
                        s1.0 + s1.1,
                        s2.0,
                        s2.0 + s2.1
                    ),
                });
            }
        }
    }
    if let Some(sc) = scratch_span {
        for (name, op_span) in [
            ("src0", Some(src0_span)),
            ("src1", src1_span),
            ("src2", src2_span),
            ("dst", Some(dst_span)),
        ] {
            if let Some(s) = op_span
                && spans_overlap(sc, s)
            {
                return Err(HwxError::InvalidTaskDescriptor {
                    td_index: idx,
                    detail: format!(
                        "scratch [{:#x}..{:#x}) illegally overlaps {name} [{:#x}..{:#x})",
                        sc.0,
                        sc.0 + sc.1,
                        s.0,
                        s.0 + s.1
                    ),
                });
            }
        }
    }

    Ok(())
}

/// Compute the exact `align_bytes`-rounded `ane_padded_bytes` SRAM spans `(src0, src1, src2, dst)`
/// for `td` using the tensor directory in `generic` and the decoded `strategy`.
pub fn td_operand_sram_spans(
    td: &H14TaskDescriptor,
    generic: &HwxGenericSection,
    strategy: TileStrategy,
    align_bytes: usize,
) -> Result<(u64, Option<u64>, Option<u64>, u64), HwxError> {
    let tensor_map: BTreeMap<TensorId, &HwxTensorRecord> = generic
        .tensors
        .iter()
        .map(|t| (t.tensor_id, t))
        .collect();
    td_operand_sram_spans_with_map(td, &tensor_map, strategy, align_bytes)
}

/// O(log T) indexed variant of [`td_operand_sram_spans`] using a pre-built tensor directory map.
pub(crate) fn td_operand_sram_spans_with_map(
    td: &H14TaskDescriptor,
    tensor_map: &BTreeMap<TensorId, &HwxTensorRecord>,
    strategy: TileStrategy,
    align_bytes: usize,
) -> Result<(u64, Option<u64>, Option<u64>, u64), HwxError> {
    let find_tensor = |raw_id: u32| -> Result<&HwxTensorRecord, HwxError> {
        tensor_map
            .get(&TensorId(raw_id))
            .copied()
            .ok_or_else(|| HwxError::InvalidTaskDescriptor {
                td_index: td.td_index as usize,
                detail: format!("unknown TensorId({raw_id}) referenced by TD"),
            })
    };
    let padded_aligned = |shape: TensorShape, dtype: DType, ctx: &'static str| -> Result<u64, HwxError> {
        let raw = shape
            .ane_padded_bytes(dtype)
            .ok_or(HwxError::BoundsExceeded {
                context: ctx,
                value: u64::MAX,
                limit: H14_HARD_SRAM_LIMIT_BYTES as u64,
            })?;
        let aligned = checked_align_up(raw, align_bytes).ok_or(HwxError::BoundsExceeded {
            context: ctx,
            value: raw as u64,
            limit: H14_HARD_SRAM_LIMIT_BYTES as u64,
        })?;
        Ok(aligned as u64)
    };

    let src0_rec = find_tensor(td.src0_tensor_id)?;
    let dst_rec = find_tensor(td.dst_tensor_id)?;
    let src1_rec = if td.src1_tensor_id != HWX_NO_ID {
        Some(find_tensor(td.src1_tensor_id)?)
    } else {
        None
    };
    let src2_rec = if td.src2_tensor_id != HWX_NO_ID {
        Some(find_tensor(td.src2_tensor_id)?)
    } else {
        None
    };

    match strategy {
        TileStrategy::Untiled => {
            let s0 = padded_aligned(src0_rec.shape, src0_rec.dtype, "td.untiled.src0")?;
            let s1 = match src1_rec {
                Some(r) => Some(padded_aligned(r.shape, r.dtype, "td.untiled.src1")?),
                None => None,
            };
            let s2 = match src2_rec {
                Some(r) => Some(padded_aligned(r.shape, r.dtype, "td.untiled.src2")?),
                None => None,
            };
            let dst = padded_aligned(dst_rec.shape, dst_rec.dtype, "td.untiled.dst")?;
            Ok((s0, s1, s2, dst))
        }
        TileStrategy::FusedSpatial(axis) => {
            let tile_len = td.tile_m_len as usize;
            let shape_for = |r: &HwxTensorRecord| -> TensorShape {
                if r.role == MemoryRole::Weight {
                    r.shape
                } else {
                    r.shape.with_dim(axis, tile_len)
                }
            };
            let s0 = padded_aligned(shape_for(src0_rec), src0_rec.dtype, "td.fused.src0")?;
            let s1 = match src1_rec {
                Some(r) => Some(padded_aligned(shape_for(r), r.dtype, "td.fused.src1")?),
                None => None,
            };
            let s2 = match src2_rec {
                Some(r) => Some(padded_aligned(shape_for(r), r.dtype, "td.fused.src2")?),
                None => None,
            };
            let dst = padded_aligned(shape_for(dst_rec), dst_rec.dtype, "td.fused.dst")?;
            Ok((s0, s1, s2, dst))
        }
        TileStrategy::PerOp3d => {
            let tm = td.tile_m_len as usize;
            let tn = td.tile_n_len as usize;
            let tk = td.tile_k_len as usize;
            match td.opcode {
                OpOpcode::MatMulConv1x1 => {
                    let is_conv1x1 = (td.subop_flags & 0x01) == 0;
                    let batch = if is_conv1x1 {
                        dst_rec.shape.n
                    } else {
                        dst_rec.shape.n.saturating_mul(dst_rec.shape.c)
                    };
                    let s0 = padded_aligned(
                        TensorShape::nchw(batch, 1, tm, tk),
                        src0_rec.dtype,
                        "td.perop.mm.src0",
                    )?;
                    let s1 = match src1_rec {
                        Some(r) => Some(padded_aligned(
                            TensorShape::nchw(1, 1, tn, tk),
                            r.dtype,
                            "td.perop.mm.src1",
                        )?),
                        None => None,
                    };
                    let s2 = match src2_rec {
                        Some(r) => Some(padded_aligned(
                            TensorShape::channel_vec(tn),
                            r.dtype,
                            "td.perop.mm.src2",
                        )?),
                        None => None,
                    };
                    let dst = padded_aligned(
                        TensorShape::nchw(batch, 1, tm, tn),
                        dst_rec.dtype,
                        "td.perop.mm.dst",
                    )?;
                    Ok((s0, s1, s2, dst))
                }
                OpOpcode::DepthwiseConv1d => {
                    let s0 = padded_aligned(
                        TensorShape::nchw(src0_rec.shape.n, tn, src0_rec.shape.h, src0_rec.shape.w),
                        src0_rec.dtype,
                        "td.perop.dw.src0",
                    )?;
                    let s1 = match src1_rec {
                        Some(r) => Some(padded_aligned(
                            TensorShape::nchw(tn, 1, 1, tk),
                            r.dtype,
                            "td.perop.dw.src1",
                        )?),
                        None => None,
                    };
                    let s2 = match src2_rec {
                        Some(r) => Some(padded_aligned(
                            TensorShape::channel_vec(tn),
                            r.dtype,
                            "td.perop.dw.src2",
                        )?),
                        None => None,
                    };
                    let dst = padded_aligned(
                        TensorShape::nchw(dst_rec.shape.n, tn, dst_rec.shape.h, tm),
                        dst_rec.dtype,
                        "td.perop.dw.dst",
                    )?;
                    Ok((s0, s1, s2, dst))
                }
                OpOpcode::LayerNorm => {
                    let elems = tm.checked_mul(tn).ok_or(HwxError::BoundsExceeded {
                        context: "td.perop.ln.elems",
                        value: u64::MAX,
                        limit: usize::MAX as u64,
                    })?;
                    let slice = TensorShape::nchw(1, 1, 1, elems);
                    let s0 = padded_aligned(slice, src0_rec.dtype, "td.perop.ln.src0")?;
                    let s1 = match src1_rec {
                        Some(r) => Some(padded_aligned(
                            TensorShape::channel_vec(tn),
                            r.dtype,
                            "td.perop.ln.src1",
                        )?),
                        None => None,
                    };
                    let s2 = match src2_rec {
                        Some(r) => Some(padded_aligned(
                            TensorShape::channel_vec(tn),
                            r.dtype,
                            "td.perop.ln.src2",
                        )?),
                        None => None,
                    };
                    let dst = padded_aligned(slice, dst_rec.dtype, "td.perop.ln.dst")?;
                    Ok((s0, s1, s2, dst))
                }
                OpOpcode::Softmax | OpOpcode::Activation => {
                    let elems = tm.checked_mul(tn).ok_or(HwxError::BoundsExceeded {
                        context: "td.perop.slice.elems",
                        value: u64::MAX,
                        limit: usize::MAX as u64,
                    })?;
                    let slice = TensorShape::nchw(1, 1, 1, elems);
                    let s0 = padded_aligned(slice, src0_rec.dtype, "td.perop.slice.src0")?;
                    let dst = padded_aligned(slice, dst_rec.dtype, "td.perop.slice.dst")?;
                    Ok((s0, None, None, dst))
                }
                OpOpcode::ResidualAdd => {
                    let slice = TensorShape::nchw(1, 1, 1, tm);
                    let s0 = padded_aligned(slice, src0_rec.dtype, "td.perop.add.src0")?;
                    let s1 = match src1_rec {
                        Some(r) => {
                            let shape = if r.shape == src0_rec.shape {
                                slice
                            } else {
                                r.shape
                            };
                            Some(padded_aligned(shape, r.dtype, "td.perop.add.src1")?)
                        }
                        None => None,
                    };
                    let dst = padded_aligned(slice, dst_rec.dtype, "td.perop.add.dst")?;
                    Ok((s0, s1, None, dst))
                }
                OpOpcode::FlashAttention => {
                    let batch = dst_rec.shape.n;
                    let h_q = dst_rec.shape.c;
                    let d_head = dst_rec.shape.w;
                    let h_kv = (((td.param1_bits >> 16) & 0xffff) as usize).max(1);
                    let gqa_ratio = (h_q / h_kv).max(1);
                    let cur_hkv = (tn / gqa_ratio).max(1);
                    let s0 = padded_aligned(
                        TensorShape::nchw(batch, tn, tm, d_head),
                        src0_rec.dtype,
                        "td.perop.fa.src0",
                    )?;
                    let s1 = match src1_rec {
                        Some(r) => Some(padded_aligned(
                            TensorShape::nchw(batch, cur_hkv, tk, d_head),
                            r.dtype,
                            "td.perop.fa.src1",
                        )?),
                        None => None,
                    };
                    let s2 = match src2_rec {
                        Some(r) => Some(padded_aligned(
                            TensorShape::nchw(batch, cur_hkv, tk, d_head),
                            r.dtype,
                            "td.perop.fa.src2",
                        )?),
                        None => None,
                    };
                    let dst = padded_aligned(
                        TensorShape::nchw(batch, tn, tm, d_head),
                        dst_rec.dtype,
                        "td.perop.fa.dst",
                    )?;
                    Ok((s0, s1, s2, dst))
                }
                OpOpcode::QuantizedMatMul => {
                    let is_conv1x1 = (td.subop_flags & 0x01) == 0;
                    let asym = (td.subop_flags & (1 << 2)) != 0;
                    let sz_planes = if asym { 2 } else { 1 };
                    let group_size = QuantGroupSize::from_u8((td.subop_flags >> 3) & 0x03)
                        .unwrap_or(QuantGroupSize::G64);
                    let batch = if is_conv1x1 {
                        dst_rec.shape.n
                    } else {
                        dst_rec.shape.n.saturating_mul(dst_rec.shape.c)
                    };
                    let k_groups = match group_size {
                        QuantGroupSize::PerChannel => 1,
                        _ => (tk / group_size.resolve(td.aux_k_or_stride as usize).max(1)).max(1),
                    };
                    let s0 = padded_aligned(
                        TensorShape::nchw(batch, 1, tm, tk),
                        src0_rec.dtype,
                        "td.perop.qmm.src0",
                    )?;
                    let s1 = match src1_rec {
                        Some(r) => Some(padded_aligned(
                            TensorShape::nchw(1, 1, tn, tk),
                            r.dtype,
                            "td.perop.qmm.src1",
                        )?),
                        None => None,
                    };
                    let s2 = match src2_rec {
                        Some(r) => Some(padded_aligned(
                            TensorShape::nchw(1, k_groups, sz_planes, tn),
                            r.dtype,
                            "td.perop.qmm.src2",
                        )?),
                        None => None,
                    };
                    let dst = padded_aligned(
                        TensorShape::nchw(batch, 1, tm, tn),
                        dst_rec.dtype,
                        "td.perop.qmm.dst",
                    )?;
                    Ok((s0, s1, s2, dst))
                }
            }
        }
    }
}

/// Execute a verified [`DecodedHwx`] binary directly against `inputs` at `precision`.
///
/// Reconstructs the [`H14Graph`] (including serialized/decoded weights and TD parameters)
/// from the binary container and evaluates it via [`eval_graph`], enabling differential
/// verification of compiled HWX binaries against FP32 reference outputs.
pub fn execute_decoded_hwx(
    decoded: &DecodedHwx,
    inputs: &BTreeMap<TensorId, Vec<f32>>,
    precision: EvalPrecision,
) -> Result<BTreeMap<TensorId, Vec<f32>>, HwxError> {
    if !decoded.fits_within_32mib_zero_vram() {
        return Err(HwxError::SramLimitExceeded {
            required_bytes: u64::from(decoded.header.peak_sram_bytes),
            limit_bytes: H14_HARD_SRAM_LIMIT_BYTES as u64,
        });
    }
    let graph = decoded.reconstruct_graph()?;
    let outputs = eval_graph(&graph, inputs, precision)?;
    Ok(outputs)
}

// ============================================================================
// Deterministic Disassembler (`disassemble_hwx`, `disassemble_decoded`, `disassemble_td`)
// ============================================================================

/// Disassemble a single validated [`H14TaskDescriptor`] into one deterministic assembly line.
#[must_use]
pub fn disassemble_td(td: &H14TaskDescriptor) -> String {
    let mut flags_str = String::new();
    let flag_pairs = [
        (TD_FLAG_DMA_LOAD_IN, "DMA_IN"),
        (TD_FLAG_BARRIER_BEFORE, "BAR_PRE"),
        (TD_FLAG_BARRIER_AFTER, "BAR_POST"),
        (TD_FLAG_DMA_STORE_OUT, "DMA_OUT"),
        (TD_FLAG_CHAIN_NEXT, "CHAIN"),
        (TD_FLAG_FINAL, "FINAL"),
    ];
    for (bit, label) in flag_pairs {
        if (td.td_flags & bit) != 0 {
            if !flags_str.is_empty() {
                flags_str.push('|');
            }
            flags_str.push_str(label);
        }
    }
    if flags_str.is_empty() {
        flags_str.push_str("NONE");
    }

    let op_detail = match td.opcode {
        OpOpcode::MatMulConv1x1 => {
            let form = match MatMulForm::from_u8(td.subop_flags & 0x01) {
                Some(MatMulForm::Conv1x1) => "conv1x1",
                Some(MatMulForm::MatMul) => "matmul",
                None => "unknown",
            };
            let tr = (td.subop_flags & (1 << 1)) != 0;
            let fp32_acc = (td.subop_flags & (1 << 2)) != 0;
            let bias = (td.subop_flags & (1 << 3)) != 0;
            let partial = (td.subop_flags & (1 << 4)) != 0;
            let scale = f32::from_bits(td.param0_bits);
            format!(
                "form={form} k={} tr_rhs={tr} fp32_acc={fp32_acc} bias={bias} partial={partial} scale={scale:.6}",
                td.aux_k_or_stride
            )
        }
        OpOpcode::LayerNorm => {
            let axis = axis_name(td.subop_flags & 0x03);
            let rms = (td.subop_flags & (1 << 2)) != 0;
            let gamma = (td.subop_flags & (1 << 3)) != 0;
            let beta = (td.subop_flags & (1 << 4)) != 0;
            let eps = f32::from_bits(td.param0_bits);
            format!("axis={axis} rms={rms} gamma={gamma} beta={beta} eps={eps:.3e}")
        }
        OpOpcode::Activation => {
            let raw_kind = (td.subop_flags & 0x03) | (((td.subop_flags >> 5) & 0x01) << 2);
            let kind = match ActivationKind::from_u8(raw_kind) {
                Some(ActivationKind::GeluExact) => "gelu_exact",
                Some(ActivationKind::GeluTanh) => "gelu_tanh",
                Some(ActivationKind::Silu) => "silu",
                Some(ActivationKind::Relu) => "relu",
                Some(ActivationKind::Sigmoid) => "sigmoid",
                None => "unknown",
            };
            let approx = match ActivationApprox::from_u8((td.subop_flags >> 2) & 0x03) {
                Some(ActivationApprox::ExactFp32) => "exact_fp32",
                Some(ActivationApprox::PolyTanh) => "poly_tanh",
                Some(ActivationApprox::AneLut256) => "ane_lut256",
                None => "unknown",
            };
            let inplace = (td.subop_flags & (1 << 4)) != 0;
            format!("kind={kind} approx={approx} inplace={inplace}")
        }
        OpOpcode::Softmax => {
            let axis = axis_name(td.subop_flags & 0x03);
            let causal = (td.subop_flags & (1 << 2)) != 0;
            let scale = f32::from_bits(td.param0_bits);
            format!("axis={axis} causal={causal} scale={scale:.6}")
        }
        OpOpcode::ResidualAdd => {
            let allow_ip = (td.subop_flags & (1 << 0)) != 0;
            let active_ip = (td.subop_flags & (1 << 1)) != 0;
            let alpha = f32::from_bits(td.param0_bits);
            let beta = f32::from_bits(td.param1_bits);
            format!(
                "alpha={alpha:.6} beta={beta:.6} allow_inplace={allow_ip} inplace={active_ip}"
            )
        }
        OpOpcode::DepthwiseConv1d => {
            let fp32_acc = (td.subop_flags & (1 << 0)) != 0;
            let bias = (td.subop_flags & (1 << 1)) != 0;
            let causal = (td.subop_flags & (1 << 2)) != 0;
            let stride = td.param0_bits & 0xffff;
            let padding = (td.param0_bits >> 16) & 0xffff;
            let dilation = td.param1_bits;
            format!(
                "k={} stride={stride} pad={padding} dil={dilation} causal={causal} bias={bias} fp32_acc={fp32_acc}",
                td.aux_k_or_stride
            )
        }
        OpOpcode::FlashAttention => {
            let mask = match AttentionMaskKind::from_u8(td.subop_flags & 0x03) {
                Some(AttentionMaskKind::None) => "none",
                Some(AttentionMaskKind::Causal) => "causal",
                Some(AttentionMaskKind::SlidingWindow) => "sliding_window",
                Some(AttentionMaskKind::ChunkCausal) => "chunk_causal",
                None => "unknown",
            };
            let fp32_acc = (td.subop_flags & (1 << 2)) != 0;
            let first_kv = (td.subop_flags & (1 << 3)) != 0;
            let last_kv = (td.subop_flags & (1 << 4)) != 0;
            let gqa = (td.subop_flags & (1 << 5)) != 0;
            let alibi = (td.subop_flags & (1 << 6)) != 0;
            let scale = f32::from_bits(td.param0_bits);
            let h_kv = (td.param1_bits >> 16) & 0xffff;
            let win = td.param1_bits & 0xffff;
            format!(
                "mask={mask} s_kv={} h_kv={h_kv} win={win} scale={scale:.6} fp32_acc={fp32_acc} first_kv={first_kv} last_kv={last_kv} gqa={gqa} alibi={alibi}",
                td.aux_k_or_stride
            )
        }
        OpOpcode::QuantizedMatMul => {
            let form = match MatMulForm::from_u8(td.subop_flags & 0x01) {
                Some(MatMulForm::Conv1x1) => "conv1x1",
                Some(MatMulForm::MatMul) => "matmul",
                None => "unknown",
            };
            let tr = (td.subop_flags & (1 << 1)) != 0;
            let q4 = if (td.subop_flags & (1 << 2)) != 0 {
                "uint4_asym"
            } else {
                "int4_sym"
            };
            let grp = match QuantGroupSize::from_u8((td.subop_flags >> 3) & 0x03) {
                Some(QuantGroupSize::G32) => "g32",
                Some(QuantGroupSize::G64) => "g64",
                Some(QuantGroupSize::G128) => "g128",
                Some(QuantGroupSize::PerChannel) => "per_channel",
                None => "unknown",
            };
            let fp32_acc = (td.subop_flags & (1 << 5)) != 0;
            let partial = (td.subop_flags & (1 << 6)) != 0;
            let last_k = (td.subop_flags & (1 << 7)) != 0;
            let act_scale = f32::from_bits(td.param0_bits);
            let w_scale = f32::from_bits(td.param1_bits);
            format!(
                "form={form} k={} q4={q4} group={grp} tr_rhs={tr} fp32_acc={fp32_acc} partial={partial} last_k={last_k} act_scale={act_scale:.6} w_scale={w_scale:.6}",
                td.aux_k_or_stride
            )
        }
    };

    let src1 = fmt_opt_tensor(td.src1_tensor_id, td.src1_sram_offset);
    let src2 = fmt_opt_tensor(td.src2_tensor_id, td.src2_sram_offset);
    let crc = td.crc32().unwrap_or(0);

    format!(
        "TD[{:04}] {:<14} node={} tile={} out=[{},{},{},{}] tile_mnk=({}+{}, {}+{}, {}+{}) \
         src0=t{}@{:#x} src1={} src2={} dst=t{}@{:#x} scratch={:#x}+{}B \
         dtype={:?}->{:?} dma=({}B in, {}B out) next=+{:#x} flags=[{}] {} crc=0x{crc:08x}",
        td.td_index,
        td.opcode.mnemonic(),
        td.node_id,
        td.tile_index,
        td.dim_n,
        td.dim_c,
        td.dim_h,
        td.dim_w,
        td.tile_m_start,
        td.tile_m_len,
        td.tile_n_start,
        td.tile_n_len,
        td.tile_k_start,
        td.tile_k_len,
        td.src0_tensor_id,
        td.src0_sram_offset,
        src1,
        src2,
        td.dst_tensor_id,
        td.dst_sram_offset,
        td.scratch_sram_offset,
        td.scratch_sram_bytes,
        td.input_dtype,
        td.output_dtype,
        td.dma_in_bytes,
        td.dma_out_bytes,
        td.next_td_offset,
        flags_str,
        op_detail,
    )
}

/// Decode one `128 B` raw Task Descriptor slice and disassemble it.
pub fn disassemble_td_bytes(bytes: &[u8]) -> Result<String, HwxError> {
    let td = H14TaskDescriptor::decode(bytes)?;
    Ok(disassemble_td(&td))
}

/// Render a full deterministic disassembly of a [`DecodedHwx`] binary.
#[must_use]
pub fn disassemble_decoded(decoded: &DecodedHwx) -> String {
    let mut out = String::new();
    let h = &decoded.header;
    let _ = writeln!(
        out,
        "; Open-H14 Clean-Room IR Container (\"H14X\"/\"T41H\") Disassembly — graph=\"{}\" format=v{} abi=V{} chip=H{} total={} B",
        decoded.generic.graph_name,
        h.format_version,
        h.abi_version,
        h.chip_family,
        h.total_size,
    );
    let _ = writeln!(
        out,
        "; Memory: peak_sram={} B / {} B (budget={} B) host_bo={} B agx_gpu_vram={} B (0% GPU GEM)",
        h.peak_sram_bytes,
        H14_HARD_SRAM_LIMIT_BYTES,
        decoded.text_properties.sram_budget_bytes,
        decoded.generic.host_bo_total_bytes,
        h.agx_gpu_vram_bytes,
    );
    let _ = writeln!(
        out,
        "; Dispatch: tds={} ({} B/TD) tiles={} priority={} timeout_ms={} compute_us={} dart_flush_us={} header_crc=0x{:08x} payload_crc=0x{:08x}",
        h.td_count,
        h.td_size,
        decoded.tiles.len(),
        decoded.text_properties.default_priority,
        decoded.text_properties.default_timeout_ms,
        decoded.text_properties.estimated_compute_us,
        decoded.text_properties.estimated_dart_flush_us,
        h.header_crc32,
        h.payload_crc32,
    );

    let _ = writeln!(out, "\n[SECTIONS ({})]", decoded.section_headers.len());
    for sh in &decoded.section_headers {
        let _ = writeln!(
            out,
            "  sec[{}] {:<24} off={:#08x} size={:>8} B align={} entries={} crc=0x{:08x}",
            sh.kind as u32,
            sh.kind.label(),
            sh.file_offset,
            sh.size,
            sh.align,
            sh.entry_count,
            sh.section_crc32,
        );
    }

    let _ = writeln!(
        out,
        "\n[UAPI BINDS exec_io={} generic_binds={}]",
        decoded.exec_io.len(),
        decoded.generic_binds.len()
    );
    for io in &decoded.exec_io {
        let _ = writeln!(
            out,
            "  exec_io  buf_id={} bo_handle={} type={} size={} B flags={} reserved={}",
            io.buffer_id, io.bo_handle, io.buf_type, io.size, io.flags, io.reserved
        );
    }
    for bind in &decoded.generic_binds {
        let _ = writeln!(
            out,
            "  gen_bind buf_id={} bo_handle={} type={} size={} B pad={}",
            bind.buffer_id, bind.bo_handle, bind.buf_type, bind.size, bind.pad
        );
    }

    let _ = writeln!(
        out,
        "\n[SRAM PLAN peak={} B allocs={}]",
        decoded.sram_plan.peak_sram_bytes,
        decoded.sram_plan.allocations.len()
    );
    for a in &decoded.sram_plan.allocations {
        let owner = match (a.tensor_id, a.owner_node) {
            (Some(t), _) => format!("t{}", t.0),
            (None, Some(n)) => format!("scratch(n{})", n.0),
            (None, None) => "scratch".to_string(),
        };
        let _ = writeln!(
            out,
            "  buf[{:02}] {:<12} kind={:<11} sram=[{:#08x}..{:#08x}) ({} B) steps={}..={} slot={} alias={:?}",
            a.buffer_id,
            owner,
            format!("{:?}", a.kind),
            a.sram_offset,
            a.sram_offset.saturating_add(a.aligned_bytes),
            a.aligned_bytes,
            a.start_step,
            a.end_step,
            a.physical_slot_id,
            a.aliased_from,
        );
    }

    let _ = writeln!(out, "\n[PROCEDURE TILES ({})]", decoded.tiles.len());
    for tile in &decoded.tiles {
        let _ = writeln!(
            out,
            "  tile[{:03}] ops={}..{} tds={}..+{} M={}..+{} N={}..+{} K={}..+{} partial={} bank={:#x} peak_sram={} B dma=({}B in, {}B out)",
            tile.tile_index,
            tile.op_start,
            tile.op_end,
            tile.first_td_index,
            tile.td_count,
            tile.m_start,
            tile.m_len,
            tile.n_start,
            tile.n_len,
            tile.k_start,
            tile.k_len,
            tile.accumulate_partial,
            tile.sram_bank_base_offset,
            tile.peak_sram_bytes,
            tile.dma_in_bytes,
            tile.dma_out_bytes,
        );
    }

    let _ = writeln!(
        out,
        "\n[TASK DESCRIPTORS ({})]",
        decoded.task_descriptors.len()
    );
    for td in &decoded.task_descriptors {
        let _ = writeln!(out, "  {}", disassemble_td(td));
    }

    out
}

/// Decode, strictly verify, and disassemble a raw HWX binary byte slice.
pub fn disassemble_hwx(bytes: &[u8]) -> Result<String, HwxError> {
    let decoded = decode_hwx(bytes)?;
    Ok(disassemble_decoded(&decoded))
}

// ============================================================================
// Per-Section Binary Encoders & Decoders (100% Safe Rust, Explicit LE)
// ============================================================================

fn encode_generic_section(sec: &HwxGenericSection) -> Result<Vec<u8>, HwxError> {
    if sec.graph_name.len() > HWX_MAX_GRAPH_NAME_BYTES {
        return Err(HwxError::BoundsExceeded {
            context: "generic.graph_name",
            value: sec.graph_name.len() as u64,
            limit: HWX_MAX_GRAPH_NAME_BYTES as u64,
        });
    }
    let name_bytes = sec.graph_name.as_bytes();
    let name_padded = align_up(name_bytes.len(), 4);
    let raw_len = GENERIC_HEADER_SIZE
        + name_padded
        + sec.tensors.len() * TENSOR_RECORD_SIZE
        + sec.inputs.len() * 4
        + sec.outputs.len() * 4;
    let final_len = align_up(raw_len.max(DRM_ANE_H16_SECTION_MIN as usize), HWX_CMD_ALIGN);

    let mut out = Vec::with_capacity(final_len);
    // 48 B header
    out.extend_from_slice(&(name_bytes.len() as u32).to_le_bytes()); // 0
    out.extend_from_slice(&(sec.tensors.len() as u32).to_le_bytes()); // 4
    out.extend_from_slice(&sec.node_count.to_le_bytes()); // 8
    out.extend_from_slice(&(sec.inputs.len() as u32).to_le_bytes()); // 12
    out.extend_from_slice(&(sec.outputs.len() as u32).to_le_bytes()); // 16
    out.extend_from_slice(&sec.sram_budget_bytes.to_le_bytes()); // 20
    out.extend_from_slice(&sec.total_flops.to_le_bytes()); // 24
    out.extend_from_slice(&sec.host_bo_total_bytes.to_le_bytes()); // 32
    out.extend_from_slice(&sec.opcode_mask.to_le_bytes()); // 40
    out.extend_from_slice(&0u32.to_le_bytes()); // 44 (reserved = 0)
    debug_assert_eq!(out.len(), GENERIC_HEADER_SIZE);

    out.extend_from_slice(name_bytes);
    out.resize(GENERIC_HEADER_SIZE + name_padded, 0);

    for tr in &sec.tensors {
        if tr.memory_space == MemorySpace::AgxGpuVram {
            return Err(HwxError::ForbiddenAgxGpuVram {
                bytes: u64::from(tr.sram_bytes).max(1),
            });
        }
        out.extend_from_slice(&tr.tensor_id.0.to_le_bytes()); // 0
        out.extend_from_slice(&(tr.shape.n as u32).to_le_bytes()); // 4
        out.extend_from_slice(&(tr.shape.c as u32).to_le_bytes()); // 8
        out.extend_from_slice(&(tr.shape.h as u32).to_le_bytes()); // 12
        out.extend_from_slice(&(tr.shape.w as u32).to_le_bytes()); // 16
        out.push(tr.dtype as u8); // 20
        out.push(tr.role as u8); // 21
        out.push(tr.memory_space as u8); // 22
        out.push(0u8); // 23 (reserved = 0)
        out.extend_from_slice(&tr.sram_bytes.to_le_bytes()); // 24
        out.extend_from_slice(&tr.host_bo_bytes.to_le_bytes()); // 28
        out.extend_from_slice(&tr.weight_index.unwrap_or(HWX_NO_ID).to_le_bytes()); // 36
        out.extend_from_slice(&0u32.to_le_bytes()); // 40 (reserved = 0)
        out.extend_from_slice(&0u32.to_le_bytes()); // 44 (reserved = 0)
    }

    for inp in &sec.inputs {
        out.extend_from_slice(&inp.0.to_le_bytes());
    }
    for out_id in &sec.outputs {
        out.extend_from_slice(&out_id.0.to_le_bytes());
    }

    out.resize(final_len, 0);
    Ok(out)
}

fn decode_generic_section(bytes: &[u8]) -> Result<HwxGenericSection, HwxError> {
    if bytes.len() < GENERIC_HEADER_SIZE {
        return Err(HwxError::InvalidLength {
            context: "section.Generic",
            actual: bytes.len(),
            expected: GENERIC_HEADER_SIZE,
        });
    }
    let name_len = read_u32_le(bytes, 0) as usize;
    if name_len > HWX_MAX_GRAPH_NAME_BYTES {
        return Err(HwxError::BoundsExceeded {
            context: "generic.graph_name",
            value: name_len as u64,
            limit: HWX_MAX_GRAPH_NAME_BYTES as u64,
        });
    }
    let tensor_count = read_u32_le(bytes, 4) as usize;
    let node_count = read_u32_le(bytes, 8);
    let input_count = read_u32_le(bytes, 12) as usize;
    let output_count = read_u32_le(bytes, 16) as usize;
    let sram_budget_bytes = read_u32_le(bytes, 20);
    let total_flops = read_u64_le(bytes, 24);
    let host_bo_total_bytes = read_u64_le(bytes, 32);
    let opcode_mask = read_u32_le(bytes, 40);
    let reserved = read_u32_le(bytes, 44);
    if reserved != 0 {
        return Err(HwxError::NonZeroReservedField("generic.reserved"));
    }
    if tensor_count == 0 || tensor_count > HWX_MAX_TENSORS {
        return Err(HwxError::BoundsExceeded {
            context: "generic.tensor_count",
            value: tensor_count as u64,
            limit: HWX_MAX_TENSORS as u64,
        });
    }
    if output_count == 0
        || input_count > HWX_MAX_BINDS
        || output_count > HWX_MAX_BINDS
        || input_count.saturating_add(output_count) > HWX_MAX_BINDS
    {
        return Err(HwxError::BoundsExceeded {
            context: "generic.io_count",
            value: input_count.saturating_add(output_count) as u64,
            limit: HWX_MAX_BINDS as u64,
        });
    }
    if host_bo_total_bytes > HWX_MAX_TOTAL_HOST_BO_BYTES {
        return Err(HwxError::BoundsExceeded {
            context: "generic.host_bo_total_bytes",
            value: host_bo_total_bytes,
            limit: HWX_MAX_TOTAL_HOST_BO_BYTES,
        });
    }
    if node_count == 0 {
        return Err(HwxError::MalformedPayload {
            section: "Generic",
            detail: "node_count must be > 0".to_string(),
        });
    }
    if sram_budget_bytes == 0 || (sram_budget_bytes as usize) > H14_HARD_SRAM_LIMIT_BYTES {
        return Err(HwxError::SramLimitExceeded {
            required_bytes: u64::from(sram_budget_bytes),
            limit_bytes: H14_HARD_SRAM_LIMIT_BYTES as u64,
        });
    }

    let name_padded = align_up(name_len, 4);
    let tensors_bytes = tensor_count
        .checked_mul(TENSOR_RECORD_SIZE)
        .ok_or(HwxError::BoundsExceeded {
            context: "generic.tensors",
            value: u64::MAX,
            limit: bytes.len() as u64,
        })?;
    let io_ids_bytes = input_count
        .checked_add(output_count)
        .and_then(|c| c.checked_mul(4))
        .ok_or(HwxError::BoundsExceeded {
            context: "generic.io_ids",
            value: u64::MAX,
            limit: bytes.len() as u64,
        })?;
    let raw_len = GENERIC_HEADER_SIZE
        .checked_add(name_padded)
        .and_then(|n| n.checked_add(tensors_bytes))
        .and_then(|n| n.checked_add(io_ids_bytes))
        .ok_or(HwxError::BoundsExceeded {
            context: "generic.raw_len",
            value: u64::MAX,
            limit: bytes.len() as u64,
        })?;
    let expected_len = align_up(raw_len.max(DRM_ANE_H16_SECTION_MIN as usize), HWX_CMD_ALIGN);
    if bytes.len() != expected_len {
        return Err(HwxError::InvalidLength {
            context: "section.Generic",
            actual: bytes.len(),
            expected: expected_len,
        });
    }

    let name_start = GENERIC_HEADER_SIZE;
    let graph_name = core::str::from_utf8(&bytes[name_start..name_start + name_len])
        .map_err(|err| HwxError::MalformedPayload {
            section: "Generic",
            detail: format!("invalid UTF-8 graph_name: {err}"),
        })?
        .to_string();
    ensure_zero_padding(
        &bytes[name_start + name_len..name_start + name_padded],
        "generic.name_padding",
    )?;

    let mut pos = name_start + name_padded;
    let mut tensors = Vec::with_capacity(tensor_count);
    let mut seen_tensor_ids: BTreeSet<TensorId> = BTreeSet::new();
    let mut cumulative_host_bo_bytes = 0u64;
    for _ in 0..tensor_count {
        let tensor_id = TensorId(read_u32_le(bytes, pos));
        if !seen_tensor_ids.insert(tensor_id) {
            return Err(HwxError::MalformedPayload {
                section: "Generic",
                detail: format!("duplicate TensorId({}) in Generic section", tensor_id.0),
            });
        }
        let shape = TensorShape::nchw(
            read_u32_le(bytes, pos + 4) as usize,
            read_u32_le(bytes, pos + 8) as usize,
            read_u32_le(bytes, pos + 12) as usize,
            read_u32_le(bytes, pos + 16) as usize,
        );
        if !shape.is_valid() {
            return Err(HwxError::MalformedPayload {
                section: "Generic",
                detail: format!("tensor {} has zero shape {:?}", tensor_id.0, shape.dims()),
            });
        }
        let numel = shape.numel().ok_or(HwxError::BoundsExceeded {
            context: "generic.tensor.numel",
            value: u64::MAX,
            limit: HWX_MAX_TENSOR_ELEMENTS as u64,
        })?;
        if numel > HWX_MAX_TENSOR_ELEMENTS {
            return Err(HwxError::BoundsExceeded {
                context: "generic.tensor.numel",
                value: numel as u64,
                limit: HWX_MAX_TENSOR_ELEMENTS as u64,
            });
        }
        let dtype = DType::from_u8(bytes[pos + 20]).ok_or_else(|| HwxError::MalformedPayload {
            section: "Generic",
            detail: format!("invalid DType {}", bytes[pos + 20]),
        })?;
        let role = role_from_u8(bytes[pos + 21]).ok_or_else(|| HwxError::MalformedPayload {
            section: "Generic",
            detail: format!("invalid MemoryRole {}", bytes[pos + 21]),
        })?;
        let memory_space = memory_space_from_u8(bytes[pos + 22])?;
        if bytes[pos + 23] != 0 {
            return Err(HwxError::NonZeroReservedField("generic.tensor.reserved0"));
        }
        let sram_bytes = read_u32_le(bytes, pos + 24);
        let host_bo_bytes = read_u64_le(bytes, pos + 28);
        let expected_sram = shape
            .ane_padded_bytes(dtype)
            .ok_or(HwxError::BoundsExceeded {
                context: "generic.tensor.sram_bytes",
                value: u64::MAX,
                limit: HWX_MAX_TENSOR_HOST_BO_BYTES,
            })?;
        if u64::from(sram_bytes) != expected_sram as u64 {
            return Err(HwxError::MalformedPayload {
                section: "Generic",
                detail: format!(
                    "tensor {} sram_bytes={sram_bytes} != expected {expected_sram}",
                    tensor_id.0
                ),
            });
        }
        let expected_host_bo = shape
            .host_bo_bytes(dtype)
            .ok_or(HwxError::BoundsExceeded {
                context: "generic.tensor.host_bo_bytes",
                value: u64::MAX,
                limit: HWX_MAX_TENSOR_HOST_BO_BYTES,
            })? as u64;
        if host_bo_bytes != expected_host_bo {
            return Err(HwxError::MalformedPayload {
                section: "Generic",
                detail: format!(
                    "tensor {} host_bo_bytes={host_bo_bytes} != expected {expected_host_bo}",
                    tensor_id.0
                ),
            });
        }
        if host_bo_bytes > HWX_MAX_TENSOR_HOST_BO_BYTES {
            return Err(HwxError::BoundsExceeded {
                context: "generic.tensor.host_bo_bytes",
                value: host_bo_bytes,
                limit: HWX_MAX_TENSOR_HOST_BO_BYTES,
            });
        }
        cumulative_host_bo_bytes = cumulative_host_bo_bytes
            .checked_add(host_bo_bytes)
            .ok_or(HwxError::BoundsExceeded {
                context: "generic.cumulative_host_bo_bytes",
                value: u64::MAX,
                limit: HWX_MAX_TOTAL_HOST_BO_BYTES,
            })?;
        if cumulative_host_bo_bytes > HWX_MAX_TOTAL_HOST_BO_BYTES {
            return Err(HwxError::BoundsExceeded {
                context: "generic.cumulative_host_bo_bytes",
                value: cumulative_host_bo_bytes,
                limit: HWX_MAX_TOTAL_HOST_BO_BYTES,
            });
        }
        let raw_widx = read_u32_le(bytes, pos + 36);
        let weight_index = (raw_widx != HWX_NO_ID).then_some(raw_widx);
        if read_u32_le(bytes, pos + 40) != 0 || read_u32_le(bytes, pos + 44) != 0 {
            return Err(HwxError::NonZeroReservedField("generic.tensor.reserved"));
        }
        tensors.push(HwxTensorRecord {
            tensor_id,
            shape,
            dtype,
            role,
            memory_space,
            sram_bytes,
            host_bo_bytes,
            weight_index,
        });
        pos += TENSOR_RECORD_SIZE;
    }

    let mut inputs = Vec::with_capacity(input_count);
    for _ in 0..input_count {
        let tid = TensorId(read_u32_le(bytes, pos));
        if !seen_tensor_ids.contains(&tid) {
            return Err(HwxError::MalformedPayload {
                section: "Generic",
                detail: format!("graph input TensorId({}) missing from tensor directory", tid.0),
            });
        }
        inputs.push(tid);
        pos += 4;
    }
    let mut outputs = Vec::with_capacity(output_count);
    for _ in 0..output_count {
        let tid = TensorId(read_u32_le(bytes, pos));
        if !seen_tensor_ids.contains(&tid) {
            return Err(HwxError::MalformedPayload {
                section: "Generic",
                detail: format!("graph output TensorId({}) missing from tensor directory", tid.0),
            });
        }
        outputs.push(tid);
        pos += 4;
    }
    ensure_zero_padding(&bytes[pos..], "generic.trailing_padding")?;

    Ok(HwxGenericSection {
        graph_name,
        node_count,
        total_flops,
        sram_budget_bytes,
        host_bo_total_bytes,
        opcode_mask,
        tensors,
        inputs,
        outputs,
    })
}

fn encode_procedure_section(tiles: &[HwxTileRecord]) -> Result<Vec<u8>, HwxError> {
    if tiles.is_empty() {
        return Err(HwxError::MalformedPayload {
            section: "Procedure",
            detail: "tile list cannot be empty".to_string(),
        });
    }
    let total_len = PROCEDURE_HEADER_SIZE + tiles.len() * TILE_RECORD_SIZE;
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&(tiles.len() as u32).to_le_bytes());
    out.extend_from_slice(&(TILE_RECORD_SIZE as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    debug_assert_eq!(out.len(), PROCEDURE_HEADER_SIZE);

    for t in tiles {
        let flags = u32::from(t.accumulate_partial);
        out.extend_from_slice(&t.tile_index.to_le_bytes()); // 0
        out.extend_from_slice(&t.op_start.to_le_bytes()); // 4
        out.extend_from_slice(&t.op_end.to_le_bytes()); // 8
        out.extend_from_slice(&t.m_start.to_le_bytes()); // 12
        out.extend_from_slice(&t.m_len.to_le_bytes()); // 16
        out.extend_from_slice(&t.n_start.to_le_bytes()); // 20
        out.extend_from_slice(&t.n_len.to_le_bytes()); // 24
        out.extend_from_slice(&t.k_start.to_le_bytes()); // 28
        out.extend_from_slice(&t.k_len.to_le_bytes()); // 32
        out.extend_from_slice(&flags.to_le_bytes()); // 36
        out.extend_from_slice(&t.peak_sram_bytes.to_le_bytes()); // 40
        out.extend_from_slice(&t.dma_in_bytes.to_le_bytes()); // 44
        out.extend_from_slice(&t.dma_out_bytes.to_le_bytes()); // 48
        out.extend_from_slice(&t.first_td_index.to_le_bytes()); // 52
        out.extend_from_slice(&t.td_count.to_le_bytes()); // 56
        out.extend_from_slice(&t.sram_bank_base_offset.to_le_bytes()); // 60 (PingPong bank base)
    }
    debug_assert_eq!(out.len(), total_len);
    Ok(out)
}

fn decode_procedure_section(bytes: &[u8]) -> Result<Vec<HwxTileRecord>, HwxError> {
    if bytes.len() < PROCEDURE_HEADER_SIZE {
        return Err(HwxError::InvalidLength {
            context: "section.Procedure",
            actual: bytes.len(),
            expected: PROCEDURE_HEADER_SIZE,
        });
    }
    let tile_count = read_u32_le(bytes, 0) as usize;
    let rec_size = read_u32_le(bytes, 4) as usize;
    if read_u32_le(bytes, 8) != 0 || read_u32_le(bytes, 12) != 0 {
        return Err(HwxError::NonZeroReservedField("procedure.header.reserved"));
    }
    if tile_count == 0 || tile_count > HWX_MAX_TD_COUNT {
        return Err(HwxError::BoundsExceeded {
            context: "procedure.tile_count",
            value: tile_count as u64,
            limit: HWX_MAX_TD_COUNT as u64,
        });
    }
    if rec_size != TILE_RECORD_SIZE {
        return Err(HwxError::InvalidLength {
            context: "procedure.record_size",
            actual: rec_size,
            expected: TILE_RECORD_SIZE,
        });
    }
    let expected_len = PROCEDURE_HEADER_SIZE
        .checked_add(tile_count.saturating_mul(TILE_RECORD_SIZE))
        .ok_or(HwxError::BoundsExceeded {
            context: "section.Procedure",
            value: u64::MAX,
            limit: bytes.len() as u64,
        })?;
    if bytes.len() != expected_len {
        return Err(HwxError::InvalidLength {
            context: "section.Procedure",
            actual: bytes.len(),
            expected: expected_len,
        });
    }

    let mut tiles = Vec::with_capacity(tile_count);
    for i in 0..tile_count {
        let base = PROCEDURE_HEADER_SIZE + i * TILE_RECORD_SIZE;
        let tile_index = read_u32_le(bytes, base);
        let op_start = read_u32_le(bytes, base + 4);
        let op_end = read_u32_le(bytes, base + 8);
        let m_start = read_u32_le(bytes, base + 12);
        let m_len = read_u32_le(bytes, base + 16);
        let n_start = read_u32_le(bytes, base + 20);
        let n_len = read_u32_le(bytes, base + 24);
        let k_start = read_u32_le(bytes, base + 28);
        let k_len = read_u32_le(bytes, base + 32);
        let flags = read_u32_le(bytes, base + 36);
        let peak_sram_bytes = read_u32_le(bytes, base + 40);
        let dma_in_bytes = read_u32_le(bytes, base + 44);
        let dma_out_bytes = read_u32_le(bytes, base + 48);
        let first_td_index = read_u32_le(bytes, base + 52);
        let td_count = read_u32_le(bytes, base + 56);
        let sram_bank_base_offset = read_u32_le(bytes, base + 60);

        if (flags & !1u32) != 0 {
            return Err(HwxError::NonZeroReservedField("procedure.tile.flags"));
        }
        if !(sram_bank_base_offset as usize).is_multiple_of(H14_SRAM_ALIGN_BYTES) {
            return Err(HwxError::AlignmentViolation {
                context: "procedure.tile.sram_bank_base_offset",
                value: u64::from(sram_bank_base_offset),
                align: H14_SRAM_ALIGN_BYTES as u64,
            });
        }
        let phys_end = u64::from(sram_bank_base_offset)
            .checked_add(u64::from(peak_sram_bytes))
            .ok_or(HwxError::BoundsExceeded {
                context: "procedure.tile.phys_end",
                value: u64::MAX,
                limit: H14_HARD_SRAM_LIMIT_BYTES as u64,
            })?;
        if phys_end > H14_HARD_SRAM_LIMIT_BYTES as u64 {
            return Err(HwxError::SramLimitExceeded {
                required_bytes: phys_end,
                limit_bytes: H14_HARD_SRAM_LIMIT_BYTES as u64,
            });
        }
        if tile_index as usize != i || op_start >= op_end || m_len == 0 || n_len == 0 || k_len == 0
        {
            return Err(HwxError::MalformedPayload {
                section: "Procedure",
                detail: format!("invalid tile record #{i}"),
            });
        }
        tiles.push(HwxTileRecord {
            tile_index,
            op_start,
            op_end,
            m_start,
            m_len,
            n_start,
            n_len,
            k_start,
            k_len,
            accumulate_partial: (flags & 1) != 0,
            peak_sram_bytes,
            dma_in_bytes,
            dma_out_bytes,
            first_td_index,
            td_count,
            sram_bank_base_offset,
        });
    }
    Ok(tiles)
}

fn encode_text_properties_section(props: &HwxTextProperties) -> Result<Vec<u8>, HwxError> {
    validate_text_properties(props)?;
    let mut out = Vec::with_capacity(TEXT_PROPS_SIZE);
    out.extend_from_slice(&props.default_priority.to_le_bytes()); // 0
    out.extend_from_slice(&props.default_timeout_ms.to_le_bytes()); // 4
    out.extend_from_slice(&props.sram_align_bytes.to_le_bytes()); // 8
    out.extend_from_slice(&props.host_bo_align_bytes.to_le_bytes()); // 12
    out.extend_from_slice(&props.estimated_compute_us.to_le_bytes()); // 16
    out.extend_from_slice(&props.estimated_dart_flush_us.to_le_bytes()); // 24
    out.extend_from_slice(&props.island_min_us.to_le_bytes()); // 32
    out.extend_from_slice(&props.dart_max_ratio_pct.to_le_bytes()); // 40
    out.extend_from_slice(&props.property_flags.to_le_bytes()); // 44
    out.extend_from_slice(&props.sram_budget_bytes.to_le_bytes()); // 48
    out.extend_from_slice(&props.hard_sram_limit_bytes.to_le_bytes()); // 52
    out.extend_from_slice(&0u32.to_le_bytes()); // 56 (reserved = 0)
    out.extend_from_slice(&0u32.to_le_bytes()); // 60 (reserved = 0)
    debug_assert_eq!(out.len(), TEXT_PROPS_SIZE);
    Ok(out)
}

fn decode_text_properties_section(bytes: &[u8]) -> Result<HwxTextProperties, HwxError> {
    if bytes.len() != TEXT_PROPS_SIZE {
        return Err(HwxError::InvalidLength {
            context: "section.TextProperties",
            actual: bytes.len(),
            expected: TEXT_PROPS_SIZE,
        });
    }
    if read_u32_le(bytes, 56) != 0 || read_u32_le(bytes, 60) != 0 {
        return Err(HwxError::NonZeroReservedField("text_properties.reserved"));
    }
    let props = HwxTextProperties {
        default_priority: read_u32_le(bytes, 0),
        default_timeout_ms: read_u32_le(bytes, 4),
        sram_align_bytes: read_u32_le(bytes, 8),
        host_bo_align_bytes: read_u32_le(bytes, 12),
        estimated_compute_us: read_u64_le(bytes, 16),
        estimated_dart_flush_us: read_u64_le(bytes, 24),
        island_min_us: read_u64_le(bytes, 32),
        dart_max_ratio_pct: read_u32_le(bytes, 40),
        property_flags: read_u32_le(bytes, 44),
        sram_budget_bytes: read_u32_le(bytes, 48),
        hard_sram_limit_bytes: read_u32_le(bytes, 52),
    };
    validate_text_properties(&props)?;
    Ok(props)
}

fn validate_text_properties(props: &HwxTextProperties) -> Result<(), HwxError> {
    if !matches!(
        props.default_priority,
        DRM_ANE_EXEC_PRIORITY_MIN..=DRM_ANE_EXEC_PRIORITY_MAX
    ) {
        return Err(HwxError::InvalidAbi(AbiValidationError::OutOfRange {
            field: "text_properties.default_priority",
            value: u64::from(props.default_priority),
            min: u64::from(DRM_ANE_EXEC_PRIORITY_MIN),
            max: u64::from(DRM_ANE_EXEC_PRIORITY_MAX),
        }));
    }
    if props.default_timeout_ms > DRM_ANE_EXEC_TIMEOUT_MAX_MS {
        return Err(HwxError::InvalidAbi(AbiValidationError::OutOfRange {
            field: "text_properties.default_timeout_ms",
            value: u64::from(props.default_timeout_ms),
            min: 0,
            max: u64::from(DRM_ANE_EXEC_TIMEOUT_MAX_MS),
        }));
    }
    if !props.sram_align_bytes.is_power_of_two()
        || (props.sram_align_bytes as usize) < H14_SRAM_ALIGN_BYTES
    {
        return Err(HwxError::AlignmentViolation {
            context: "text_properties.sram_align_bytes",
            value: u64::from(props.sram_align_bytes),
            align: H14_SRAM_ALIGN_BYTES as u64,
        });
    }
    if !props.host_bo_align_bytes.is_power_of_two()
        || (props.host_bo_align_bytes as usize) < M2_PAGE_SIZE
    {
        return Err(HwxError::AlignmentViolation {
            context: "text_properties.host_bo_align_bytes",
            value: u64::from(props.host_bo_align_bytes),
            align: M2_PAGE_SIZE as u64,
        });
    }
    if (props.property_flags & !PROP_FLAGS_VALID_MASK) != 0 {
        return Err(HwxError::NonZeroReservedField(
            "text_properties.property_flags",
        ));
    }
    let strategy_bits = props.property_flags
        & (PROP_FLAG_STRATEGY_FUSED_W | PROP_FLAG_STRATEGY_FUSED_H | PROP_FLAG_STRATEGY_PER_OP_3D);
    if strategy_bits.count_ones() > 1
        || (strategy_bits != 0 && (props.property_flags & PROP_FLAG_IS_TILED) == 0)
    {
        return Err(HwxError::MalformedPayload {
            section: "TextProperties",
            detail: format!(
                "invalid strategy bits in property_flags=0x{:x}",
                props.property_flags
            ),
        });
    }
    if props.hard_sram_limit_bytes as usize != H14_HARD_SRAM_LIMIT_BYTES {
        return Err(HwxError::SramLimitExceeded {
            required_bytes: u64::from(props.hard_sram_limit_bytes),
            limit_bytes: H14_HARD_SRAM_LIMIT_BYTES as u64,
        });
    }
    if props.sram_budget_bytes == 0
        || (props.sram_budget_bytes as usize) > H14_HARD_SRAM_LIMIT_BYTES
    {
        return Err(HwxError::SramLimitExceeded {
            required_bytes: u64::from(props.sram_budget_bytes),
            limit_bytes: H14_HARD_SRAM_LIMIT_BYTES as u64,
        });
    }
    Ok(())
}

fn encode_weights_section(sec: &HwxWeightsSection) -> Result<Vec<u8>, HwxError> {
    if sec.weights.is_empty() {
        return Err(HwxError::MalformedPayload {
            section: "Weights",
            detail: "weights section cannot be empty".to_string(),
        });
    }

    let dir_end = WEIGHTS_HEADER_SIZE + sec.weights.len() * WEIGHT_ENTRY_SIZE;
    let blob_start = align_up(dir_end, HWX_CMD_ALIGN);

    // Compute canonical 16 B-aligned offsets inside the weight blob.
    let mut blob_bytes: Vec<u8> = Vec::new();
    let mut entries: Vec<(u32, u32, u32, u32, u32, u32)> = Vec::with_capacity(sec.weights.len());

    for w in &sec.weights {
        let expected_len = w
            .dtype
            .storage_bytes_for_elems(w.elem_count as usize)
            .ok_or(HwxError::BoundsExceeded {
                context: "weight.byte_len",
                value: u64::MAX,
                limit: HWX_MAX_BINARY_BYTES as u64,
            })?;
        if w.data.len() != expected_len {
            return Err(HwxError::InvalidLength {
                context: "weight.data",
                actual: w.data.len(),
                expected: expected_len,
            });
        }
        let off = blob_bytes.len() as u32;
        let crc = crc32_ieee(&w.data);
        entries.push((
            w.tensor_id.0,
            u32::from(w.dtype as u8),
            w.elem_count,
            off,
            w.data.len() as u32,
            crc,
        ));
        blob_bytes.extend_from_slice(&w.data);
        let next_aligned = align_up(blob_bytes.len(), HWX_CMD_ALIGN);
        blob_bytes.resize(next_aligned, 0);
    }

    let total_len = blob_start + blob_bytes.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&(sec.weights.len() as u32).to_le_bytes()); // 0
    out.extend_from_slice(&u32::from(sec.primary_dtype as u8).to_le_bytes()); // 4
    out.extend_from_slice(&(blob_bytes.len() as u32).to_le_bytes()); // 8
    out.extend_from_slice(&0u32.to_le_bytes()); // 12 (reserved = 0)
    debug_assert_eq!(out.len(), WEIGHTS_HEADER_SIZE);

    for (tid, dt, cnt, off, len, crc) in entries {
        out.extend_from_slice(&tid.to_le_bytes());
        out.extend_from_slice(&dt.to_le_bytes());
        out.extend_from_slice(&cnt.to_le_bytes());
        out.extend_from_slice(&off.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
    }
    out.resize(blob_start, 0);
    out.extend_from_slice(&blob_bytes);
    Ok(out)
}

fn decode_weights_section(bytes: &[u8]) -> Result<HwxWeightsSection, HwxError> {
    if bytes.len() < WEIGHTS_HEADER_SIZE {
        return Err(HwxError::InvalidLength {
            context: "section.Weights",
            actual: bytes.len(),
            expected: WEIGHTS_HEADER_SIZE,
        });
    }
    let weight_count = read_u32_le(bytes, 0) as usize;
    let raw_primary_dtype = read_u32_le(bytes, 4);
    let primary_dtype = u8::try_from(raw_primary_dtype)
        .ok()
        .and_then(DType::from_u8)
        .ok_or_else(|| HwxError::MalformedPayload {
            section: "Weights",
            detail: format!("invalid primary DType {raw_primary_dtype}"),
        })?;
    let total_blob_bytes = read_u32_le(bytes, 8) as usize;
    if read_u32_le(bytes, 12) != 0 {
        return Err(HwxError::NonZeroReservedField("weights.header.reserved"));
    }
    if weight_count == 0 || weight_count > HWX_MAX_TENSORS {
        return Err(HwxError::BoundsExceeded {
            context: "weights.weight_count",
            value: weight_count as u64,
            limit: HWX_MAX_TENSORS as u64,
        });
    }
    if !total_blob_bytes.is_multiple_of(HWX_CMD_ALIGN) {
        return Err(HwxError::AlignmentViolation {
            context: "weights.total_blob_bytes",
            value: total_blob_bytes as u64,
            align: HWX_CMD_ALIGN as u64,
        });
    }

    let dir_bytes = weight_count
        .checked_mul(WEIGHT_ENTRY_SIZE)
        .ok_or(HwxError::BoundsExceeded {
            context: "weights.dir",
            value: u64::MAX,
            limit: bytes.len() as u64,
        })?;
    let dir_end = WEIGHTS_HEADER_SIZE + dir_bytes;
    let blob_start = align_up(dir_end, HWX_CMD_ALIGN);
    let expected_len = blob_start
        .checked_add(total_blob_bytes)
        .ok_or(HwxError::BoundsExceeded {
            context: "section.Weights",
            value: u64::MAX,
            limit: bytes.len() as u64,
        })?;
    if bytes.len() != expected_len {
        return Err(HwxError::InvalidLength {
            context: "section.Weights",
            actual: bytes.len(),
            expected: expected_len,
        });
    }
    ensure_zero_padding(&bytes[dir_end..blob_start], "weights.dir_padding")?;

    let blob = &bytes[blob_start..];
    let mut weights = Vec::with_capacity(weight_count);
    let mut expected_off = 0usize;

    for i in 0..weight_count {
        let base = WEIGHTS_HEADER_SIZE + i * WEIGHT_ENTRY_SIZE;
        let tensor_id = TensorId(read_u32_le(bytes, base));
        let raw_dt = read_u32_le(bytes, base + 4);
        let dtype = u8::try_from(raw_dt)
            .ok()
            .and_then(DType::from_u8)
            .ok_or_else(|| HwxError::MalformedPayload {
                section: "Weights",
                detail: format!("invalid weight DType {raw_dt}"),
            })?;
        let elem_count = read_u32_le(bytes, base + 8);
        let byte_offset = read_u32_le(bytes, base + 12) as usize;
        let byte_len = read_u32_le(bytes, base + 16) as usize;
        let expected_crc = read_u32_le(bytes, base + 20);

        if byte_offset != expected_off || !byte_offset.is_multiple_of(HWX_CMD_ALIGN) {
            return Err(HwxError::AlignmentViolation {
                context: "weight.byte_offset",
                value: byte_offset as u64,
                align: HWX_CMD_ALIGN as u64,
            });
        }
        let expected_byte_len = dtype
            .storage_bytes_for_elems(elem_count as usize)
            .ok_or(HwxError::BoundsExceeded {
                context: "weight.byte_len",
                value: u64::MAX,
                limit: total_blob_bytes as u64,
            })?;
        if byte_len != expected_byte_len {
            return Err(HwxError::InvalidLength {
                context: "weight.byte_len",
                actual: byte_len,
                expected: expected_byte_len,
            });
        }
        let end = byte_offset
            .checked_add(byte_len)
            .ok_or(HwxError::BoundsExceeded {
                context: "weight.end",
                value: u64::MAX,
                limit: total_blob_bytes as u64,
            })?;
        let next_aligned = align_up(end, HWX_CMD_ALIGN);
        if next_aligned > blob.len() {
            return Err(HwxError::BoundsExceeded {
                context: "weight.end",
                value: next_aligned as u64,
                limit: blob.len() as u64,
            });
        }
        let data = &blob[byte_offset..end];
        let actual_crc = crc32_ieee(data);
        if actual_crc != expected_crc {
            return Err(HwxError::ChecksumMismatch {
                context: "weight.crc32",
                expected: expected_crc,
                actual: actual_crc,
            });
        }
        ensure_zero_padding(&blob[end..next_aligned], "weights.entry_padding")?;
        expected_off = next_aligned;

        weights.push(HwxWeightBlob {
            tensor_id,
            dtype,
            elem_count,
            byte_offset: byte_offset as u32,
            data: data.to_vec(),
            crc32: expected_crc,
        });
    }
    if expected_off != blob.len() {
        return Err(HwxError::InvalidLength {
            context: "weights.blob_tail",
            actual: blob.len(),
            expected: expected_off,
        });
    }

    Ok(HwxWeightsSection {
        primary_dtype,
        weights,
    })
}

fn encode_io_binds_section(
    exec_io: &[DrmAneExecIo],
    generic_binds: &[DrmAneGenericBind],
) -> Result<Vec<u8>, HwxError> {
    if exec_io.is_empty() || exec_io.len() > HWX_MAX_BINDS {
        return Err(HwxError::BoundsExceeded {
            context: "io_binds.exec_io",
            value: exec_io.len() as u64,
            limit: HWX_MAX_BINDS as u64,
        });
    }
    if generic_binds.len() > HWX_MAX_BINDS {
        return Err(HwxError::BoundsExceeded {
            context: "io_binds.generic_binds",
            value: generic_binds.len() as u64,
            limit: HWX_MAX_BINDS as u64,
        });
    }

    let raw_len = IO_BINDS_HEADER_SIZE + exec_io.len() * 32 + generic_binds.len() * 24;
    let final_len = align_up(raw_len, HWX_CMD_ALIGN);
    let mut out = Vec::with_capacity(final_len);

    out.extend_from_slice(&(exec_io.len() as u32).to_le_bytes());
    out.extend_from_slice(&(generic_binds.len() as u32).to_le_bytes());
    out.extend_from_slice(&(size_of::<DrmAneExecIo>() as u32).to_le_bytes());
    out.extend_from_slice(&(size_of::<DrmAneGenericBind>() as u32).to_le_bytes());

    for io in exec_io {
        out.extend_from_slice(&encode_drm_ane_exec_io(io)?);
    }
    for bind in generic_binds {
        out.extend_from_slice(&encode_drm_ane_generic_bind(bind)?);
    }
    out.resize(final_len, 0);
    Ok(out)
}

fn decode_io_binds_section(
    bytes: &[u8],
) -> Result<(Vec<DrmAneExecIo>, Vec<DrmAneGenericBind>), HwxError> {
    if bytes.len() < IO_BINDS_HEADER_SIZE {
        return Err(HwxError::InvalidLength {
            context: "section.IoBinds",
            actual: bytes.len(),
            expected: IO_BINDS_HEADER_SIZE,
        });
    }
    let io_count = read_u32_le(bytes, 0) as usize;
    let bind_count = read_u32_le(bytes, 4) as usize;
    let io_struct_size = read_u32_le(bytes, 8);
    let bind_struct_size = read_u32_le(bytes, 12);

    if io_struct_size != size_of::<DrmAneExecIo>() as u32 {
        return Err(HwxError::InvalidAbi(
            AbiValidationError::StructSizeMismatch {
                field: "drm_ane_exec_io",
                reported: io_struct_size,
                expected: size_of::<DrmAneExecIo>() as u32,
            },
        ));
    }
    if bind_struct_size != size_of::<DrmAneGenericBind>() as u32 {
        return Err(HwxError::InvalidAbi(
            AbiValidationError::StructSizeMismatch {
                field: "drm_ane_generic_bind",
                reported: bind_struct_size,
                expected: size_of::<DrmAneGenericBind>() as u32,
            },
        ));
    }
    if io_count == 0 || io_count > HWX_MAX_BINDS {
        return Err(HwxError::BoundsExceeded {
            context: "io_binds.exec_io",
            value: io_count as u64,
            limit: HWX_MAX_BINDS as u64,
        });
    }
    if bind_count > HWX_MAX_BINDS {
        return Err(HwxError::BoundsExceeded {
            context: "io_binds.generic_binds",
            value: bind_count as u64,
            limit: HWX_MAX_BINDS as u64,
        });
    }

    let raw_len = IO_BINDS_HEADER_SIZE + io_count * 32 + bind_count * 24;
    let expected_len = align_up(raw_len, HWX_CMD_ALIGN);
    if bytes.len() != expected_len {
        return Err(HwxError::InvalidLength {
            context: "section.IoBinds",
            actual: bytes.len(),
            expected: expected_len,
        });
    }

    let mut pos = IO_BINDS_HEADER_SIZE;
    let mut exec_io = Vec::with_capacity(io_count);
    for _ in 0..io_count {
        exec_io.push(decode_drm_ane_exec_io(&bytes[pos..pos + 32])?);
        pos += 32;
    }
    let mut generic_binds = Vec::with_capacity(bind_count);
    for _ in 0..bind_count {
        generic_binds.push(decode_drm_ane_generic_bind(&bytes[pos..pos + 24])?);
        pos += 24;
    }
    ensure_zero_padding(&bytes[pos..], "io_binds.trailing_padding")?;
    Ok((exec_io, generic_binds))
}

fn encode_sram_plan_section(plan: &HwxSramPlanSection) -> Result<Vec<u8>, HwxError> {
    if (plan.peak_sram_bytes as usize) > H14_HARD_SRAM_LIMIT_BYTES {
        return Err(HwxError::SramLimitExceeded {
            required_bytes: u64::from(plan.peak_sram_bytes),
            limit_bytes: H14_HARD_SRAM_LIMIT_BYTES as u64,
        });
    }
    let total_len = SRAM_PLAN_HEADER_SIZE + plan.allocations.len() * SRAM_ALLOC_RECORD_SIZE;
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&(plan.allocations.len() as u32).to_le_bytes()); // 0
    out.extend_from_slice(&plan.peak_sram_bytes.to_le_bytes()); // 4
    out.extend_from_slice(&plan.sram_budget_bytes.to_le_bytes()); // 8
    out.extend_from_slice(&0u32.to_le_bytes()); // 12 (reserved = 0)
    debug_assert_eq!(out.len(), SRAM_PLAN_HEADER_SIZE);

    for a in &plan.allocations {
        out.extend_from_slice(&a.buffer_id.to_le_bytes()); // 0
        out.extend_from_slice(&a.tensor_id.map_or(HWX_NO_ID, |t| t.0).to_le_bytes()); // 4
        out.extend_from_slice(&a.owner_node.map_or(HWX_NO_ID, |n| n.0).to_le_bytes()); // 8
        out.extend_from_slice(&buffer_kind_to_u32(a.kind).to_le_bytes()); // 12
        out.extend_from_slice(&a.sram_offset.to_le_bytes()); // 16
        out.extend_from_slice(&a.raw_bytes.to_le_bytes()); // 20
        out.extend_from_slice(&a.aligned_bytes.to_le_bytes()); // 24
        out.extend_from_slice(&a.start_step.to_le_bytes()); // 28
        out.extend_from_slice(&a.end_step.to_le_bytes()); // 32
        out.extend_from_slice(&a.physical_slot_id.to_le_bytes()); // 36
        out.extend_from_slice(&a.aliased_from.unwrap_or(HWX_NO_ID).to_le_bytes()); // 40
        out.extend_from_slice(&0u32.to_le_bytes()); // 44 (reserved = 0)
    }
    debug_assert_eq!(out.len(), total_len);
    Ok(out)
}

fn decode_sram_plan_section(bytes: &[u8]) -> Result<HwxSramPlanSection, HwxError> {
    if bytes.len() < SRAM_PLAN_HEADER_SIZE {
        return Err(HwxError::InvalidLength {
            context: "section.SramPlan",
            actual: bytes.len(),
            expected: SRAM_PLAN_HEADER_SIZE,
        });
    }
    let alloc_count = read_u32_le(bytes, 0) as usize;
    let peak_sram_bytes = read_u32_le(bytes, 4);
    let sram_budget_bytes = read_u32_le(bytes, 8);
    if read_u32_le(bytes, 12) != 0 {
        return Err(HwxError::NonZeroReservedField("sram_plan.header.reserved"));
    }
    if alloc_count > HWX_MAX_SRAM_ALLOCS {
        return Err(HwxError::BoundsExceeded {
            context: "sram_plan.alloc_count",
            value: alloc_count as u64,
            limit: HWX_MAX_SRAM_ALLOCS as u64,
        });
    }
    if (peak_sram_bytes as usize) > H14_HARD_SRAM_LIMIT_BYTES
        || (sram_budget_bytes as usize) > H14_HARD_SRAM_LIMIT_BYTES
        || peak_sram_bytes > sram_budget_bytes
    {
        return Err(HwxError::SramLimitExceeded {
            required_bytes: u64::from(peak_sram_bytes),
            limit_bytes: u64::from(sram_budget_bytes).min(H14_HARD_SRAM_LIMIT_BYTES as u64),
        });
    }

    let expected_len = SRAM_PLAN_HEADER_SIZE
        .checked_add(alloc_count.saturating_mul(SRAM_ALLOC_RECORD_SIZE))
        .ok_or(HwxError::BoundsExceeded {
            context: "section.SramPlan",
            value: u64::MAX,
            limit: bytes.len() as u64,
        })?;
    if bytes.len() != expected_len {
        return Err(HwxError::InvalidLength {
            context: "section.SramPlan",
            actual: bytes.len(),
            expected: expected_len,
        });
    }

    let mut allocations = Vec::with_capacity(alloc_count);
    for i in 0..alloc_count {
        let base = SRAM_PLAN_HEADER_SIZE + i * SRAM_ALLOC_RECORD_SIZE;
        let buffer_id = read_u32_le(bytes, base);
        let raw_tid = read_u32_le(bytes, base + 4);
        let raw_nid = read_u32_le(bytes, base + 8);
        let raw_kind = read_u32_le(bytes, base + 12);
        let kind = buffer_kind_from_u32(raw_kind).ok_or_else(|| HwxError::MalformedPayload {
            section: "SramPlan",
            detail: format!("invalid BufferKind {raw_kind}"),
        })?;
        let sram_offset = read_u32_le(bytes, base + 16);
        let raw_bytes = read_u32_le(bytes, base + 20);
        let aligned_bytes = read_u32_le(bytes, base + 24);
        let start_step = read_u32_le(bytes, base + 28);
        let end_step = read_u32_le(bytes, base + 32);
        let physical_slot_id = read_u32_le(bytes, base + 36);
        let raw_alias = read_u32_le(bytes, base + 40);
        if read_u32_le(bytes, base + 44) != 0 {
            return Err(HwxError::NonZeroReservedField("sram_plan.alloc.reserved"));
        }

        if aligned_bytes == 0 || aligned_bytes < raw_bytes {
            return Err(HwxError::MalformedPayload {
                section: "SramPlan",
                detail: format!(
                    "allocation {buffer_id} has invalid sizes raw_bytes={raw_bytes}, aligned_bytes={aligned_bytes}"
                ),
            });
        }
        if !(sram_offset as usize).is_multiple_of(H14_SRAM_ALIGN_BYTES) {
            return Err(HwxError::AlignmentViolation {
                context: "sram_plan.sram_offset",
                value: u64::from(sram_offset),
                align: H14_SRAM_ALIGN_BYTES as u64,
            });
        }
        if !(aligned_bytes as usize).is_multiple_of(H14_SRAM_ALIGN_BYTES) {
            return Err(HwxError::AlignmentViolation {
                context: "sram_plan.aligned_bytes",
                value: u64::from(aligned_bytes),
                align: H14_SRAM_ALIGN_BYTES as u64,
            });
        }
        let end_off = u64::from(sram_offset)
            .checked_add(u64::from(aligned_bytes))
            .ok_or(HwxError::BoundsExceeded {
                context: "sram_plan.end_off",
                value: u64::MAX,
                limit: u64::from(peak_sram_bytes),
            })?;
        if end_off > u64::from(peak_sram_bytes) || end_off > H14_HARD_SRAM_LIMIT_BYTES as u64 {
            return Err(HwxError::SramLimitExceeded {
                required_bytes: end_off,
                limit_bytes: u64::from(peak_sram_bytes),
            });
        }
        if start_step > end_step {
            return Err(HwxError::MalformedPayload {
                section: "SramPlan",
                detail: format!("allocation {buffer_id} has start_step={start_step} > end_step={end_step}"),
            });
        }

        allocations.push(HwxSramAllocRecord {
            buffer_id,
            tensor_id: (raw_tid != HWX_NO_ID).then_some(TensorId(raw_tid)),
            owner_node: (raw_nid != HWX_NO_ID).then_some(NodeId(raw_nid)),
            kind,
            sram_offset,
            raw_bytes,
            aligned_bytes,
            start_step,
            end_step,
            physical_slot_id,
            aliased_from: (raw_alias != HWX_NO_ID).then_some(raw_alias),
        });
    }

    // Run independent O(N log N) sweep-line verification with zero heap String allocations.
    let check_spans: Vec<SramSpanRecord> = allocations
        .iter()
        .map(|a| SramSpanRecord {
            buffer_id: a.buffer_id,
            sram_offset: a.sram_offset as usize,
            raw_bytes: a.raw_bytes as usize,
            aligned_bytes: a.aligned_bytes as usize,
            start_step: a.start_step as usize,
            end_step: a.end_step as usize,
            physical_slot_id: a.physical_slot_id,
            aliased_from: a.aliased_from,
        })
        .collect();
    verify_sram_span_records(
        &check_spans,
        peak_sram_bytes as usize,
        H14_SRAM_ALIGN_BYTES,
    )?;

    Ok(HwxSramPlanSection {
        peak_sram_bytes,
        sram_budget_bytes,
        allocations,
    })
}

// ============================================================================
// Internal Helpers
// ============================================================================

fn read_u16_le(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn read_u64_le(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
        bytes[offset + 4],
        bytes[offset + 5],
        bytes[offset + 6],
        bytes[offset + 7],
    ])
}

fn ensure_zero_padding(pad: &[u8], field: &'static str) -> Result<(), HwxError> {
    if pad.iter().any(|&b| b != 0) {
        return Err(HwxError::NonZeroReservedField(field));
    }
    Ok(())
}

const fn role_from_u8(raw: u8) -> Option<MemoryRole> {
    match raw {
        0 => Some(MemoryRole::GraphInput),
        1 => Some(MemoryRole::GraphOutput),
        2 => Some(MemoryRole::Activation),
        3 => Some(MemoryRole::Weight),
        4 => Some(MemoryRole::Scratch),
        _ => None,
    }
}

fn memory_space_from_u8(raw: u8) -> Result<MemorySpace, HwxError> {
    match raw {
        0 => Ok(MemorySpace::H14Sram),
        1 => Ok(MemorySpace::AneHostBo),
        2 => Err(HwxError::ForbiddenAgxGpuVram { bytes: 1 }),
        other => Err(HwxError::MalformedPayload {
            section: "Generic",
            detail: format!("invalid MemorySpace {other}"),
        }),
    }
}

const fn buffer_kind_to_u32(kind: BufferKind) -> u32 {
    match kind {
        BufferKind::GraphInput => 0,
        BufferKind::GraphOutput => 1,
        BufferKind::Activation => 2,
        BufferKind::Weight => 3,
        BufferKind::OpScratch => 4,
    }
}

const fn buffer_kind_from_u32(raw: u32) -> Option<BufferKind> {
    match raw {
        0 => Some(BufferKind::GraphInput),
        1 => Some(BufferKind::GraphOutput),
        2 => Some(BufferKind::Activation),
        3 => Some(BufferKind::Weight),
        4 => Some(BufferKind::OpScratch),
        _ => None,
    }
}

fn pack_weight_f32_to_dtype(values: &[f32], dtype: DType) -> Vec<u8> {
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
            .map(|&v| v.round().clamp(-128.0, 127.0) as i8 as u8)
            .collect(),
        DType::Int4Sym => pack_f32_slice_to_int4_le(values, false),
        DType::UInt4Asym => pack_f32_slice_to_int4_le(values, true),
    }
}

fn unpack_weight_blob_to_f32(blob: &HwxWeightBlob) -> Result<Vec<f32>, HwxError> {
    match blob.dtype {
        DType::Fp16 => Ok(unpack_f16_le_to_f32(&blob.data)?),
        DType::Fp32 => {
            if !blob.data.len().is_multiple_of(4) {
                return Err(HwxError::InvalidLength {
                    context: "weight.fp32",
                    actual: blob.data.len(),
                    expected: align_up(blob.data.len(), 4),
                });
            }
            let mut out = Vec::with_capacity(blob.data.len() / 4);
            for chunk in blob.data.as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(*chunk));
            }
            Ok(out)
        }
        DType::Int8 => Ok(blob.data.iter().map(|&b| f32::from(b as i8)).collect()),
        DType::Int4Sym => Ok(unpack_int4_le_to_f32(
            &blob.data,
            blob.elem_count as usize,
            false,
        )?),
        DType::UInt4Asym => Ok(unpack_int4_le_to_f32(
            &blob.data,
            blob.elem_count as usize,
            true,
        )?),
    }
}

const fn axis_name(raw: u8) -> &'static str {
    match raw {
        0 => "N",
        1 => "C",
        2 => "H",
        3 => "W",
        _ => "?",
    }
}

fn fmt_opt_tensor(id: u32, sram_offset: u32) -> String {
    if id == HWX_NO_ID {
        "none".to_string()
    } else {
        format!("t{id}@{sram_offset:#x}")
    }
}

// ============================================================================
// Unit Tests (Bit-Exact Round-Trip, UAPI Parity, Numerical Parity & Bounds)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::h14_ir::{
        H14GraphBuilder, build_stencil_ane_five_op_block, compare_tensors_f32,
        deterministic_weights_f32,
    };
    use crate::tile_scheduler::{SchedulerConfig, schedule_graph};

    fn sample_td(
        td_index: u32,
        opcode: OpOpcode,
        subop_flags: u8,
        src1_tensor_id: u32,
        src2_tensor_id: u32,
        params: [u32; 2],
        is_final: bool,
    ) -> H14TaskDescriptor {
        H14TaskDescriptor {
            td_index,
            node_id: td_index,
            tile_index: 0,
            opcode,
            subop_flags,
            input_dtype: DType::Fp16,
            output_dtype: DType::Fp16,
            td_flags: if is_final {
                TD_FLAG_FINAL | TD_FLAG_DMA_STORE_OUT
            } else {
                TD_FLAG_CHAIN_NEXT | TD_FLAG_DMA_LOAD_IN
            },
            next_td_offset: if is_final {
                0
            } else {
                (td_index + 1) * (HWX_TD_SIZE_BYTES as u32)
            },
            src0_tensor_id: 0,
            src1_tensor_id,
            src2_tensor_id,
            dst_tensor_id: td_index + 10,
            src0_sram_offset: 0x0000,
            src1_sram_offset: if src1_tensor_id == HWX_NO_ID { 0 } else { 0x1000 },
            src2_sram_offset: if src2_tensor_id == HWX_NO_ID { 0 } else { 0x2000 },
            dst_sram_offset: 0x3000,
            scratch_sram_offset: 0x4000,
            scratch_sram_bytes: 0x0400,
            dim_n: 1,
            dim_c: 64,
            dim_h: 1,
            dim_w: 32,
            aux_k_or_stride: 64,
            tile_m_start: 0,
            tile_m_len: 32,
            tile_n_start: 0,
            tile_n_len: 64,
            tile_k_start: 0,
            tile_k_len: 64,
            param0_bits: params[0],
            param1_bits: params[1],
            dma_in_bytes: 4096,
            dma_out_bytes: 4096,
        }
    }

    fn build_five_op_hwx() -> (H14Graph, TileSchedule, HwxBinary) {
        let graph = build_stencil_ane_five_op_block(
            16,
            32,
            64,
            ActivationKind::GeluTanh,
            ActivationApprox::AneLut256,
        )
        .expect("build 5-op StencilANE block");
        let schedule =
            schedule_graph(&graph, &SchedulerConfig::m2_h14_safe()).expect("schedule 5-op block");
        let hwx =
            compile_and_emit(&graph, &schedule, &EmitConfig::m2_h14_default()).expect("emit hwx");
        (graph, schedule, hwx)
    }

    #[test]
    fn crc32_matches_ieee_802_3_standard_vector() {
        assert_eq!(crc32_ieee(b"123456789"), 0xcbf4_3926);
        assert_eq!(crc32_ieee(b""), 0x0000_0000);
        // Single-bit flip must change CRC-32.
        assert_ne!(crc32_ieee(b"123456788"), 0xcbf4_3926);
    }

    #[test]
    fn uapi_wire_codecs_match_ane_abi_sizes_and_validate() {
        let sec = DrmAneSection::new(2, 7, 4096, 256);
        let raw_sec = encode_drm_ane_section(&sec).expect("encode section");
        assert_eq!(raw_sec.len(), size_of::<DrmAneSection>());
        assert_eq!(decode_drm_ane_section(&raw_sec).expect("decode section"), sec);

        // Invalid section id 0 and 10 must be rejected.
        assert!(encode_drm_ane_section(&DrmAneSection::new(0, 7, 64, 0)).is_err());
        assert!(encode_drm_ane_section(&DrmAneSection::new(10, 7, 64, 0)).is_err());
        assert!(decode_drm_ane_section(&raw_sec[..23]).is_err());

        let bind = DrmAneGenericBind::new(3, 100, 3, 65_536);
        let raw_bind = encode_drm_ane_generic_bind(&bind).expect("encode generic bind");
        assert_eq!(raw_bind.len(), size_of::<DrmAneGenericBind>());
        assert_eq!(
            decode_drm_ane_generic_bind(&raw_bind).expect("decode generic bind"),
            bind
        );
        // Non-zero pad byte in wire image must fail with -EINVAL AbiValidationError.
        let mut bad_bind = raw_bind;
        bad_bind[12] = 1;
        assert!(matches!(
            decode_drm_ane_generic_bind(&bad_bind),
            Err(HwxError::InvalidAbi(AbiValidationError::NonZeroReservedField(
                "drm_ane_generic_bind.pad"
            )))
        ));

        let io = DrmAneExecIo::new(0, 2, 1, 16_384);
        let raw_io = encode_drm_ane_exec_io(&io).expect("encode exec io");
        assert_eq!(raw_io.len(), size_of::<DrmAneExecIo>());
        assert_eq!(decode_drm_ane_exec_io(&raw_io).expect("decode exec io"), io);
        // Non-zero flags or reserved must fail.
        let mut bad_io = raw_io;
        bad_io[12] = 0x80;
        assert!(matches!(
            decode_drm_ane_exec_io(&bad_io),
            Err(HwxError::InvalidAbi(AbiValidationError::NonZeroReservedField(
                "drm_ane_exec_io.flags"
            )))
        ));
        let mut bad_io2 = raw_io;
        bad_io2[16] = 1;
        assert!(matches!(
            decode_drm_ane_exec_io(&bad_io2),
            Err(HwxError::InvalidAbi(AbiValidationError::NonZeroReservedField(
                "drm_ane_exec_io.reserved"
            )))
        ));
    }

    #[test]
    fn task_descriptor_bit_exact_round_trip_all_five_stencil_ops() {
        let tds = vec![
            // 0: MatMulConv1x1 (MatMul + transpose_rhs + fp32_acc + bias)
            sample_td(
                0,
                OpOpcode::MatMulConv1x1,
                0x01 | (1 << 1) | (1 << 2) | (1 << 3),
                1,
                2,
                [0.25f32.to_bits(), 0],
                false,
            ),
            // 1: LayerNorm (RMSNorm + axis=C + gamma only)
            sample_td(
                1,
                OpOpcode::LayerNorm,
                (TensorAxis::C as u8) | (1 << 2) | (1 << 3),
                3,
                HWX_NO_ID,
                [1e-5f32.to_bits(), 0],
                false,
            ),
            // 2: Activation (SiLU + AneLut256 + inplace)
            sample_td(
                2,
                OpOpcode::Activation,
                (ActivationKind::Silu as u8) | ((ActivationApprox::AneLut256 as u8) << 2) | (1 << 4),
                HWX_NO_ID,
                HWX_NO_ID,
                [0, 0],
                false,
            ),
            // 3: Softmax (axis=W + causal mask + scale=0.125)
            sample_td(
                3,
                OpOpcode::Softmax,
                (TensorAxis::W as u8) | (1 << 2),
                HWX_NO_ID,
                HWX_NO_ID,
                [0.125f32.to_bits(), 0],
                false,
            ),
            // 4: ResidualAdd (alpha=1.0, beta=0.5, allow_inplace + active)
            sample_td(
                4,
                OpOpcode::ResidualAdd,
                0x03,
                5,
                HWX_NO_ID,
                [1.0f32.to_bits(), 0.5f32.to_bits()],
                true,
            ),
        ];

        let stream = encode_td_stream(&tds).expect("encode 5-op TD stream");
        assert_eq!(stream.len(), 5 * HWX_TD_SIZE_BYTES);

        let decoded = decode_td_stream(&stream).expect("decode 5-op TD stream");
        assert_eq!(decoded, tds);

        // Bit-exact re-encode check.
        let re_encoded = encode_td_stream(&decoded).expect("re-encode TD stream");
        assert_eq!(re_encoded, stream);

        // Disassemble every individual TD from raw bytes and verify mnemonics + params.
        for (i, expected_mnemonic) in [
            "MATMUL_CONV1X1",
            "LAYERNORM",
            "ACTIVATION",
            "SOFTMAX",
            "RESIDUAL_ADD",
        ]
        .iter()
        .enumerate()
        {
            let slice = &stream[i * HWX_TD_SIZE_BYTES..(i + 1) * HWX_TD_SIZE_BYTES];
            let asm = disassemble_td_bytes(slice).expect("disassemble TD");
            assert!(asm.contains(expected_mnemonic), "missing {expected_mnemonic} in: {asm}");
        }
    }

    #[test]
    fn full_five_op_stencil_ane_hwx_bit_exact_round_trip_and_uapi_plans() {
        let (graph, schedule, hwx) = build_five_op_hwx();
        assert!(hwx.decoded().fits_within_32mib_zero_vram());
        assert_eq!(hwx.decoded().header.abi_version, DRM_ANE_ABI_V2);
        assert_eq!(hwx.decoded().header.chip_family, DRM_ANE_CHIP_H14);
        assert_eq!(hwx.decoded().header.agx_gpu_vram_bytes, 0);
        assert!(hwx.decoded().header.peak_sram_bytes as usize <= H14_SAFE_SRAM_CAP_BYTES);
        assert_eq!(hwx.decoded().section_headers.len(), 7);
        assert_eq!(hwx.decoded().task_descriptors.len(), graph.nodes.len());

        // Decode from raw bytes and verify bit-exact re-encoding.
        let decoded = decode_hwx(hwx.as_bytes()).expect("decode emitted HWX");
        assert_eq!(&decoded, hwx.decoded());
        let re_encoded = encode_decoded_hwx(&decoded).expect("re-encode decoded HWX");
        assert_eq!(re_encoded, hwx.as_bytes());

        // Verify live `ane_t6021` ABI V2 UAPI request builders.
        let plan = hwx.uapi_plan();
        plan.validate().expect("UAPI plan validates");
        let bo_req = plan.build_bo_init_request().expect("BO_INIT request");
        assert!(bo_req.is_m2_page_aligned());
        assert!(bo_req.size >= hwx.len() as u64);

        let prog_load = plan.build_prog_load_ioctl().expect("PROG_LOAD request");
        assert_eq!(prog_load.section_count, 7);
        assert_eq!(prog_load.pad, 0);
        let proc_create = UapiProgramPlan::build_proc_create_ioctl(42);
        assert_eq!(proc_create.prog_id, 42);
        let exec_req = plan.build_exec_ioctl(42, 7).expect("EXEC request");
        assert_eq!(exec_req.prog_id, 42);
        assert_eq!(exec_req.proc_id, 7);
        assert_eq!(exec_req.pad, 0);
        assert_eq!(exec_req.count, schedule.to_exec_io_descriptors(2).unwrap().len() as u32);

        // Verify ABI V3 (`DrmAneH16Section` x 4) and ABI V1 (`DrmAneSubmit`) projections.
        let v3_sections = hwx.build_h16_v3_sections().expect("H16 V3 projection");
        for (i, sec) in v3_sections.iter().enumerate() {
            assert_eq!(sec.kind, (i + 1) as u32);
            assert_eq!(sec.validate(), Ok(()));
        }
        let v1_submit = hwx
            .build_v1_submit_plan(10, 11, &[12, 13])
            .expect("V1 submit projection");
        assert_eq!(v1_submit.handles[0], 10);
        assert_eq!(v1_submit.handles[1], 0);
        assert_eq!(v1_submit.btsp_handle, 11);
        assert_eq!(v1_submit.pad, 0);
        assert_eq!(v1_submit.td_count, graph.nodes.len() as u32);
        assert_eq!(v1_submit.td_size, HWX_TD_SIZE_BYTES as u32);

        // Verify deterministic disassembly output.
        let asm1 = disassemble_hwx(hwx.as_bytes()).expect("disassemble HWX");
        let asm2 = hwx.disassemble();
        assert_eq!(asm1, asm2);
        for needle in [
            "abi=V2 chip=H14",
            "agx_gpu_vram=0 B",
            "__TEXT,__generic",
            "__TEXT,__operation",
            "__TEXT,__procedure",
            "__TEXT,__text_props",
            "__DATA_CONST,__weights",
            "__DATA,__io_binds",
            "__DATA,__sram_plan",
            "MATMUL_CONV1X1",
            "LAYERNORM",
            "ACTIVATION",
            "SOFTMAX",
            "RESIDUAL_ADD",
        ] {
            assert!(asm1.contains(needle), "disassembly missing `{needle}`");
        }
    }

    #[test]
    fn decoded_hwx_reconstructs_and_executes_with_numerical_parity() {
        let (graph, _schedule, hwx) = build_five_op_hwx();
        let decoded = decode_hwx(hwx.as_bytes()).expect("decode raw bytes");

        // Build deterministic input activation matching the block's input tensor shape.
        let in_id = graph.inputs[0];
        let in_shape = graph.require_tensor(in_id).unwrap().shape;
        let in_data = deterministic_weights_f32(0x51a7_cafe, in_shape.numel().unwrap(), 0.5);
        let mut inputs = BTreeMap::new();
        inputs.insert(in_id, in_data);

        let ref_outputs = eval_graph(&graph, &inputs, EvalPrecision::Fp32Reference)
            .expect("FP32 reference eval");
        let hwx_outputs = execute_decoded_hwx(&decoded, &inputs, EvalPrecision::H14Fp16AccumFp32)
            .expect("decoded HWX eval");

        let out_id = graph.outputs[0];
        let metrics = compare_tensors_f32(&hwx_outputs[&out_id], &ref_outputs[&out_id])
            .expect("compare outputs");
        assert!(metrics.all_finite);
        assert!(
            metrics.cosine_similarity > 0.9999,
            "cosine similarity too low: {}",
            metrics.cosine_similarity
        );
        assert!(
            metrics.max_abs_err < 2e-2,
            "max_abs_err too large: {}",
            metrics.max_abs_err
        );
    }

    #[test]
    fn tiled_and_pingpong_schedules_emit_and_round_trip_under_32mib() {
        // 1. Fused spatial tiling (seq=512, hidden=64, ffn=128 with 128 KiB PingPong budget -> 64 KiB/bank).
        let graph = build_stencil_ane_five_op_block(
            512,
            64,
            128,
            ActivationKind::Silu,
            ActivationApprox::PolyTanh,
        )
        .expect("build block");
        let mut tiled_cfg = SchedulerConfig::with_sram_budget(128 * 1024);
        tiled_cfg.double_buffer_pingpong = true;
        let sched = schedule_graph(&graph, &tiled_cfg).expect("schedule tiled PingPong");
        assert!(sched.report.is_tiled);
        assert!(sched.tiles.len() >= 2);
        assert!(sched.fits_within_32mib_zero_vram());

        let hwx = compile_and_emit(&graph, &sched, &EmitConfig::m2_h14_default())
            .expect("emit tiled PingPong HWX");
        let decoded = decode_hwx(hwx.as_bytes()).expect("decode tiled HWX");
        assert_eq!(decoded.tiles.len(), sched.tiles.len());
        assert_eq!(
            decoded.task_descriptors.len(),
            sched.tiles.len() * graph.nodes.len()
        );
        assert_ne!(
            decoded.text_properties.property_flags & PROP_FLAG_IS_TILED,
            0
        );
        assert_ne!(
            decoded.text_properties.property_flags & PROP_FLAG_DOUBLE_BUFFER_PINGPONG,
            0
        );
        assert_eq!(encode_decoded_hwx(&decoded).expect("re-encode"), hwx.as_bytes());
        // Multi-tile graph reconstruction must still succeed cleanly.
        let recon = decoded.reconstruct_graph().expect("reconstruct tiled graph");
        assert_eq!(recon.nodes.len(), graph.nodes.len());

        // 2. Per-op 3D (M, N, K) tiling where weight alone exceeds tight SRAM cap.
        let mut b = H14GraphBuilder::new("matmul_3d_tiled");
        let x = b.input("x", TensorShape::matrix2d(64, 128), DType::Fp16).unwrap();
        let w = b
            .weight("w", TensorShape::matrix2d(128, 64), DType::Fp16, None)
            .unwrap();
        let y = b
            .matmul("mm", x, w, None, false, 1.0, DType::Fp16)
            .unwrap();
        b.mark_output(y).unwrap();
        let mm_graph = b.build().unwrap();
        let mm_sched = schedule_graph(&mm_graph, &SchedulerConfig::with_sram_budget(16 * 1024))
            .expect("schedule 3D MNK matmul");
        assert!(mm_sched.tiles.len() > 1);
        assert!(mm_sched.tiles.iter().any(|t| t.accumulate_partial));

        let mm_hwx = compile_and_emit(&mm_graph, &mm_sched, &EmitConfig::m2_h14_default())
            .expect("emit 3D tiled HWX");
        let mm_decoded = decode_hwx(mm_hwx.as_bytes()).expect("decode 3D tiled HWX");
        assert!(mm_decoded.weights.is_none()); // Symbolic weights -> Section 5 cleanly omitted
        assert_eq!(mm_decoded.section_headers.len(), 6);
        assert!(mm_decoded.tiles.iter().any(|t| t.accumulate_partial));
        assert_eq!(
            encode_decoded_hwx(&mm_decoded).expect("re-encode 3D tiled"),
            mm_hwx.as_bytes()
        );
    }

    #[test]
    fn weights_packing_fp16_fp32_int8_round_trip() {
        let mut b = H14GraphBuilder::new("mixed_dtype_weights");
        let x = b
            .input("x", TensorShape::seq_channels(1, 16, 8), DType::Fp16)
            .unwrap();
        let w_f16 = b
            .weight(
                "w_f16",
                TensorShape::conv1x1_weight(16, 16),
                DType::Fp16,
                Some(deterministic_weights_f32(11, 256, 0.25)),
            )
            .unwrap();
        let h1 = b.conv1x1("c1", x, w_f16, None, DType::Fp16).unwrap();

        let gamma_f32 = b
            .weight(
                "gamma_f32",
                TensorShape::channel_vec(16),
                DType::Fp32,
                Some((0..16).map(|i| 0.5 + (i as f32) * 0.0625).collect()),
            )
            .unwrap();
        let h2 = b
            .layer_norm(
                "ln",
                h1,
                Some(gamma_f32),
                None,
                TensorAxis::C,
                1e-5,
                false,
                DType::Fp16,
            )
            .unwrap();

        let w_i8 = b
            .weight(
                "w_i8",
                TensorShape::conv1x1_weight(16, 16),
                DType::Int8,
                Some((0..256).map(|i| ((i % 17) - 8) as f32).collect()),
            )
            .unwrap();
        let y = b.conv1x1("c2", h2, w_i8, None, DType::Fp16).unwrap();
        b.mark_output(y).unwrap();
        let graph = b.build().unwrap();

        let sched = schedule_graph(&graph, &SchedulerConfig::m2_h14_safe()).unwrap();
        let hwx = compile_and_emit(&graph, &sched, &EmitConfig::m2_h14_default()).unwrap();
        let decoded = decode_hwx(hwx.as_bytes()).unwrap();
        let ws = decoded.weights.as_ref().expect("Section 5 present");
        assert_eq!(ws.weights.len(), 3);
        assert_eq!(ws.weights[0].dtype, DType::Fp16);
        assert_eq!(ws.weights[1].dtype, DType::Fp32);
        assert_eq!(ws.weights[2].dtype, DType::Int8);
        for w in &ws.weights {
            assert!((w.byte_offset as usize).is_multiple_of(HWX_CMD_ALIGN));
        }

        let recon = decoded.reconstruct_graph().expect("reconstruct mixed weights");
        assert_eq!(
            recon.require_tensor(gamma_f32).unwrap().const_data_f32,
            graph.require_tensor(gamma_f32).unwrap().const_data_f32
        );
        assert_eq!(
            recon.require_tensor(w_i8).unwrap().const_data_f32,
            graph.require_tensor(w_i8).unwrap().const_data_f32
        );
        assert_eq!(encode_decoded_hwx(&decoded).unwrap(), hwx.as_bytes());
    }

    #[test]
    fn bounds_and_tamper_rejection_suite() {
        let (_graph, _schedule, hwx) = build_five_op_hwx();
        let orig = hwx.as_bytes();

        // 1. Empty, truncated header, trailing garbage bytes.
        assert!(matches!(decode_hwx(&[]), Err(HwxError::InvalidLength { .. })));
        assert!(matches!(
            decode_hwx(&orig[..HWX_HEADER_SIZE - 1]),
            Err(HwxError::InvalidLength { .. })
        ));
        let mut with_tail = orig.to_vec();
        with_tail.push(0);
        assert!(matches!(
            decode_hwx(&with_tail),
            Err(HwxError::InvalidLength { .. })
        ));

        // 2. Bad magic.
        let mut bad_magic = orig.to_vec();
        bad_magic[0] = b'X';
        assert!(matches!(
            decode_hwx(&bad_magic),
            Err(HwxError::InvalidMagic { .. })
        ));

        // 3. Single-bit flip in header -> header CRC mismatch.
        let mut bad_hdr_crc = orig.to_vec();
        bad_hdr_crc[12] ^= 1;
        assert!(matches!(
            decode_hwx(&bad_hdr_crc),
            Err(HwxError::ChecksumMismatch {
                context: "hwx.header_crc32",
                ..
            })
        ));

        // 4. Single-bit flip in payload -> payload CRC mismatch.
        let mut bad_payload = orig.to_vec();
        let last = bad_payload.len() - 17;
        bad_payload[last] ^= 0x01;
        assert!(matches!(
            decode_hwx(&bad_payload),
            Err(HwxError::ChecksumMismatch {
                context: "hwx.payload_crc32",
                ..
            })
        ));

        // Helper to recompute header & payload CRCs after intentionally mutating a field.
        let resign = |buf: &mut [u8]| {
            let p_crc = crc32_ieee(&buf[HWX_HEADER_SIZE..]);
            buf[56..60].copy_from_slice(&p_crc.to_le_bytes());
            let h_crc = crc32_ieee(&buf[0..60]);
            buf[60..64].copy_from_slice(&h_crc.to_le_bytes());
        };

        // 5. Wrong ABI version (V3 instead of V2) and wrong chip family (H16 instead of H14).
        let mut bad_abi = orig.to_vec();
        bad_abi[8..12].copy_from_slice(&3u32.to_le_bytes());
        resign(&mut bad_abi);
        assert!(matches!(
            decode_hwx(&bad_abi),
            Err(HwxError::UnsupportedTarget {
                field: "hwx.abi_version",
                ..
            })
        ));

        let mut bad_chip = orig.to_vec();
        bad_chip[12..16].copy_from_slice(&16u32.to_le_bytes());
        resign(&mut bad_chip);
        assert!(matches!(
            decode_hwx(&bad_chip),
            Err(HwxError::UnsupportedTarget {
                field: "hwx.chip_family",
                ..
            })
        ));

        // 6. Non-zero header flags -> NonZeroReservedField.
        let mut bad_flags = orig.to_vec();
        bad_flags[28..32].copy_from_slice(&1u32.to_le_bytes());
        resign(&mut bad_flags);
        assert!(matches!(
            decode_hwx(&bad_flags),
            Err(HwxError::NonZeroReservedField("hwx.flags"))
        ));

        // 7. Peak SRAM > 32 MiB -> SramLimitExceeded.
        let mut bad_sram = orig.to_vec();
        let over_32mib = (H14_HARD_SRAM_LIMIT_BYTES + 64) as u32;
        bad_sram[32..36].copy_from_slice(&over_32mib.to_le_bytes());
        resign(&mut bad_sram);
        assert!(matches!(
            decode_hwx(&bad_sram),
            Err(HwxError::SramLimitExceeded { .. })
        ));

        // 8. Non-zero AGX GPU VRAM (even 1 B!) -> ForbiddenAgxGpuVram.
        let mut bad_vram = orig.to_vec();
        bad_vram[36..40].copy_from_slice(&1u32.to_le_bytes());
        resign(&mut bad_vram);
        assert!(matches!(
            decode_hwx(&bad_vram),
            Err(HwxError::ForbiddenAgxGpuVram { bytes: 1 })
        ));

        // 9. Section count out of DRM_ANE_MAX_SECTIONS (0 or 10).
        let mut bad_sec_cnt = orig.to_vec();
        bad_sec_cnt[16..20].copy_from_slice(&10u32.to_le_bytes());
        resign(&mut bad_sec_cnt);
        assert!(matches!(
            decode_hwx(&bad_sec_cnt),
            Err(HwxError::BoundsExceeded {
                context: "hwx.section_count",
                ..
            })
        ));

        // 10. Tampered TD inside Operation section with resigned payload/section CRC -> TD CRC mismatch.
        let op_sh = hwx
            .decoded()
            .section_headers
            .iter()
            .find(|s| s.kind == HwxSectionKind::Operation)
            .unwrap();
        let mut bad_td = orig.to_vec();
        let op_start = op_sh.file_offset as usize;
        let op_end = op_start + op_sh.size as usize;
        bad_td[op_start + 8] ^= 0x10;
        let new_op_crc = crc32_ieee(&bad_td[op_start..op_end]);
        // Operation is section index 1 -> dir entry offset 64 + 32 + 28 = 124.
        bad_td[HWX_HEADER_SIZE + HWX_SECTION_ENTRY_SIZE + 28..HWX_HEADER_SIZE + HWX_SECTION_ENTRY_SIZE + 32]
            .copy_from_slice(&new_op_crc.to_le_bytes());
        resign(&mut bad_td);
        assert!(matches!(
            decode_hwx(&bad_td),
            Err(HwxError::ChecksumMismatch {
                context: "H14TaskDescriptor",
                ..
            })
        ));

        // 11. Invalid EmitConfig priority / timeout / zero handle rejected cleanly.
        let mut cfg = EmitConfig::m2_h14_default();
        cfg.default_priority = 1;
        assert!(cfg.validate().is_err());
        cfg.default_priority = 8;
        assert!(cfg.validate().is_err());
        cfg.default_priority = 4;
        cfg.default_timeout_ms = 5001;
        assert!(cfg.validate().is_err());
        cfg.default_timeout_ms = 0;
        cfg.program_bo_handle = 0;
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn td_bounds_alignment_chaining_and_reserved_bits_rejected() {
        // Unaligned SRAM offset rejected.
        let mut bad_align = sample_td(0, OpOpcode::Activation, 0, HWX_NO_ID, HWX_NO_ID, [0, 0], true);
        bad_align.src0_sram_offset = 4;
        assert!(matches!(
            bad_align.encode(),
            Err(HwxError::AlignmentViolation {
                context: "td.src0_sram_offset",
                ..
            })
        ));

        // Out-of-bounds SRAM scratch (> 32 MiB) rejected.
        let mut bad_sram = sample_td(0, OpOpcode::Activation, 0, HWX_NO_ID, HWX_NO_ID, [0, 0], true);
        bad_sram.scratch_sram_offset = (H14_HARD_SRAM_LIMIT_BYTES - 64) as u32;
        bad_sram.scratch_sram_bytes = 128;
        assert!(matches!(
            bad_sram.encode(),
            Err(HwxError::SramLimitExceeded { .. })
        ));

        // Reserved td_flags bit rejected.
        let mut bad_flag = sample_td(0, OpOpcode::Activation, 0, HWX_NO_ID, HWX_NO_ID, [0, 0], true);
        bad_flag.td_flags |= 0x80;
        assert!(matches!(
            bad_flag.encode(),
            Err(HwxError::NonZeroReservedField("td.td_flags"))
        ));

        // Broken chain (non-final TD missing TD_FLAG_CHAIN_NEXT or wrong next_td_offset).
        let td0 = sample_td(0, OpOpcode::Activation, 0, HWX_NO_ID, HWX_NO_ID, [0, 0], true);
        let td1 = sample_td(1, OpOpcode::Activation, 0, HWX_NO_ID, HWX_NO_ID, [0, 0], true);
        assert!(matches!(
            encode_td_stream(&[td0, td1]),
            Err(HwxError::InvalidTaskDescriptor { td_index: 0, .. })
        ));

        // Non-multiple-of-128 stream length rejected.
        assert!(matches!(
            decode_td_stream(&[0u8; 64]),
            Err(HwxError::AlignmentViolation {
                context: "td_stream",
                ..
            })
        ));
    }

    #[test]
    fn section_table_ordering_overlap_padding_and_bind_tamper_rejected() {
        let (_graph, _schedule, hwx) = build_five_op_hwx();
        let orig = hwx.as_bytes();
        let resign = |buf: &mut [u8]| {
            let p_crc = crc32_ieee(&buf[HWX_HEADER_SIZE..]);
            buf[56..60].copy_from_slice(&p_crc.to_le_bytes());
            let h_crc = crc32_ieee(&buf[0..60]);
            buf[60..64].copy_from_slice(&h_crc.to_le_bytes());
        };

        // 1. Duplicate / non-ascending section ID in directory table -> InvalidSectionTable.
        let mut dup_id = orig.to_vec();
        let sec1_dir = HWX_HEADER_SIZE + HWX_SECTION_ENTRY_SIZE;
        dup_id[sec1_dir..sec1_dir + 4].copy_from_slice(&1u32.to_le_bytes());
        resign(&mut dup_id);
        assert!(matches!(
            decode_hwx(&dup_id),
            Err(HwxError::InvalidSectionTable(_))
        ));

        // 2. Overlapping section offset (set sec 1 offset to sec 0 offset) -> InvalidSectionTable.
        let mut overlap = orig.to_vec();
        let sec0_off = read_u64_le(&overlap, HWX_HEADER_SIZE + 8);
        overlap[sec1_dir + 8..sec1_dir + 16].copy_from_slice(&sec0_off.to_le_bytes());
        resign(&mut overlap);
        assert!(matches!(
            decode_hwx(&overlap),
            Err(HwxError::InvalidSectionTable(_))
        ));

        // 3. Misaligned section file_offset -> AlignmentViolation.
        let mut misalign = orig.to_vec();
        let bad_off = read_u64_le(&misalign, sec1_dir + 8) + 4;
        misalign[sec1_dir + 8..sec1_dir + 16].copy_from_slice(&bad_off.to_le_bytes());
        resign(&mut misalign);
        assert!(matches!(
            decode_hwx(&misalign),
            Err(HwxError::AlignmentViolation {
                context: "section.file_offset",
                ..
            })
        ));

        // 4. Non-zero DrmAneExecIo.flags inside Section 6 (with resigned section + container CRCs).
        let io_idx = hwx
            .decoded()
            .section_headers
            .iter()
            .position(|s| s.kind == HwxSectionKind::IoBinds)
            .unwrap();
        let io_sh = hwx.decoded().section_headers[io_idx];
        let mut bad_io_flag = orig.to_vec();
        let io_start = io_sh.file_offset as usize;
        let io_end = io_start + io_sh.size as usize;
        // First DrmAneExecIo starts at io_start + 16; `flags` is at +12 -> io_start + 28.
        bad_io_flag[io_start + 28] = 1;
        let new_io_crc = crc32_ieee(&bad_io_flag[io_start..io_end]);
        let io_dir = HWX_HEADER_SIZE + io_idx * HWX_SECTION_ENTRY_SIZE;
        bad_io_flag[io_dir + 28..io_dir + 32].copy_from_slice(&new_io_crc.to_le_bytes());
        resign(&mut bad_io_flag);
        assert!(matches!(
            decode_hwx(&bad_io_flag),
            Err(HwxError::InvalidAbi(AbiValidationError::NonZeroReservedField(
                "drm_ane_exec_io.flags"
            )))
        ));

        // 5. V1 submit plan rejects zero handles and excessive tile handles.
        assert!(hwx.build_v1_submit_plan(0, 11, &[12]).is_err());
        assert!(hwx.build_v1_submit_plan(10, 0, &[12]).is_err());
        assert!(hwx.build_v1_submit_plan(10, 11, &[0]).is_err());
        assert!(hwx.build_v1_submit_plan(10, 11, &[1; DRM_ANE_TILE_COUNT]).is_err());
    }

    #[test]
    fn per_op_3d_tds_never_alias_layernorm_residual_add_or_ksplit_biased_matmul() {
        // 1. PerOp3d LayerNorm with gamma & beta (axis=W, H=1 forces PerOp3d).
        {
            let mut b = H14GraphBuilder::new("per_op_ln_no_alias");
            let x = b
                .input("x", TensorShape::seq_channels(1, 32, 64), DType::Fp16)
                .unwrap();
            let gamma = b
                .weight(
                    "gamma",
                    TensorShape::channel_vec(64),
                    DType::Fp32,
                    Some(vec![1.0; 64]),
                )
                .unwrap();
            let beta = b
                .weight(
                    "beta",
                    TensorShape::channel_vec(64),
                    DType::Fp32,
                    Some(vec![0.1; 64]),
                )
                .unwrap();
            let y = b
                .layer_norm("ln", x, Some(gamma), Some(beta), TensorAxis::W, 1e-5, false, DType::Fp16)
                .unwrap();
            b.mark_output(y).unwrap();
            let g = b.build().unwrap();
            let sched = schedule_graph(&g, &SchedulerConfig::with_sram_budget(2048)).unwrap();
            assert_eq!(sched.strategy, TileStrategy::PerOp3d);
            let hwx = compile_and_emit(&g, &sched, &EmitConfig::m2_h14_default()).unwrap();
            for td in &hwx.decoded().task_descriptors {
                assert_eq!(td.src0_tensor_id, x.0);
                assert_eq!(td.src1_tensor_id, gamma.0);
                assert_eq!(td.src2_tensor_id, beta.0);
                assert_ne!(td.src0_sram_offset, td.src1_sram_offset);
                assert_ne!(td.src0_sram_offset, td.src2_sram_offset);
                assert_ne!(td.src1_sram_offset, td.src2_sram_offset);
                assert_ne!(td.dst_sram_offset, td.src0_sram_offset);
                assert_ne!(td.dst_sram_offset, td.src1_sram_offset);
                assert_ne!(td.dst_sram_offset, td.src2_sram_offset);
            }
        }

        // 2. PerOp3d ResidualAdd with same-shape rhs weight (positional bias forces PerOp3d).
        {
            let mut b = H14GraphBuilder::new("per_op_add_no_alias");
            let lhs = b
                .input("lhs", TensorShape::seq_channels(1, 32, 64), DType::Fp16)
                .unwrap();
            let rhs = b
                .weight(
                    "rhs",
                    TensorShape::seq_channels(1, 32, 64),
                    DType::Fp16,
                    Some(vec![0.25; 32 * 64]),
                )
                .unwrap();
            let out = b
                .residual_add("add", lhs, rhs, 1.0, 1.0, false, DType::Fp16)
                .unwrap();
            b.mark_output(out).unwrap();
            let g = b.build().unwrap();
            let sched = schedule_graph(&g, &SchedulerConfig::with_sram_budget(2048)).unwrap();
            assert_eq!(sched.strategy, TileStrategy::PerOp3d);
            let hwx = compile_and_emit(&g, &sched, &EmitConfig::m2_h14_default()).unwrap();
            for td in &hwx.decoded().task_descriptors {
                assert_eq!(td.src0_tensor_id, lhs.0);
                assert_eq!(td.src1_tensor_id, rhs.0);
                assert_ne!(td.src0_sram_offset, td.src1_sram_offset);
                assert_ne!(td.dst_sram_offset, td.src0_sram_offset);
                assert_ne!(td.dst_sram_offset, td.src1_sram_offset);
            }
        }

        // 3. PerOp3d K-split biased MatMul: bias ONLY on final K-tile, distinct from weight.
        {
            let mut b = H14GraphBuilder::new("per_op_ksplit_mm_bias");
            let a = b
                .input("a", TensorShape::matrix2d(4, 100), DType::Fp16)
                .unwrap();
            let w = b
                .weight(
                    "w",
                    TensorShape::matrix2d(64, 100),
                    DType::Fp16,
                    Some(deterministic_weights_f32(0x42, 64 * 100, 0.1)),
                )
                .unwrap();
            let bias = b
                .weight(
                    "bias",
                    TensorShape::channel_vec(64),
                    DType::Fp32,
                    Some(vec![0.5; 64]),
                )
                .unwrap();
            let y = b
                .matmul("mm", a, w, Some(bias), true, 1.0, DType::Fp16)
                .unwrap();
            b.mark_output(y).unwrap();
            let g = b.build().unwrap();

            let sched = schedule_graph(&g, &SchedulerConfig::with_sram_budget(6144)).unwrap();
            assert_eq!(sched.strategy, TileStrategy::PerOp3d);
            assert!(sched.tiles.iter().any(|t| t.accumulate_partial));
            let hwx = compile_and_emit(&g, &sched, &EmitConfig::m2_h14_default()).unwrap();
            let decoded = decode_hwx(hwx.as_bytes()).unwrap();

            let mut saw_non_last_k = false;
            let mut saw_last_k = false;
            for td in &decoded.task_descriptors {
                let is_last_k = td.tile_k_start + td.tile_k_len == 100;
                let has_bias_flag = (td.subop_flags & (1 << 3)) != 0;
                if is_last_k {
                    saw_last_k = true;
                    assert!(has_bias_flag);
                    assert_eq!(td.src2_tensor_id, bias.0);
                    assert_ne!(td.src2_sram_offset, td.src1_sram_offset);
                    assert_ne!(td.src2_sram_offset, td.src0_sram_offset);
                    assert_ne!(td.src2_sram_offset, td.dst_sram_offset);
                } else {
                    saw_non_last_k = true;
                    assert!(!has_bias_flag);
                    assert_eq!(td.src2_tensor_id, HWX_NO_ID);
                    assert_eq!(td.src2_sram_offset, 0);
                }
            }
            assert!(saw_non_last_k && saw_last_k);

            // Reconstructing the graph from K-split biased TDs must recover `bias == Some(bias)`.
            let recon = decoded.reconstruct_graph().expect("reconstruct k-split biased matmul");
            match &recon.nodes[0].op {
                H14Op::MatMulConv1x1(m) => assert_eq!(m.bias, Some(bias)),
                other => panic!("expected MatMulConv1x1, got {other:?}"),
            }
        }
    }

    #[test]
    fn td_validate_rejects_dst_span_overflow_zero_weight_scale_and_bad_causal_axis() {
        // 1. TD writing 4 KiB tensor ([1, 64, 1, 32] FP16) at 32 MiB - 64 must fail validate().
        let mut oob_td = sample_td(
            0,
            OpOpcode::MatMulConv1x1,
            0x01 | (1 << 2),
            1,
            HWX_NO_ID,
            [1.0f32.to_bits(), 0],
            true,
        );
        oob_td.dst_sram_offset = (H14_HARD_SRAM_LIMIT_BYTES - 64) as u32;
        assert!(matches!(
            oob_td.validate(),
            Err(HwxError::SramLimitExceeded { .. })
        ));

        // 2. MatMulConv1x1 with weight_scale == 0.0 must fail validate().
        let zero_scale = sample_td(
            0,
            OpOpcode::MatMulConv1x1,
            0x01,
            1,
            HWX_NO_ID,
            [0.0f32.to_bits(), 0],
            true,
        );
        assert!(matches!(
            zero_scale.validate(),
            Err(HwxError::InvalidTaskDescriptor { .. })
        ));

        // 3. Softmax with causal_mask && axis != W must fail validate().
        let bad_causal = sample_td(
            0,
            OpOpcode::Softmax,
            (TensorAxis::C as u8) | (1 << 2),
            HWX_NO_ID,
            HWX_NO_ID,
            [1.0f32.to_bits(), 0],
            true,
        );
        assert!(matches!(
            bad_causal.validate(),
            Err(HwxError::InvalidTaskDescriptor { .. })
        ));
    }

    #[test]
    fn decode_sram_plan_rejects_pairwise_overlap_and_zero_aligned_bytes() {
        let (_graph, _sched, hwx) = build_five_op_hwx();
        let mut bad_overlap = hwx.decoded().clone();
        assert!(bad_overlap.sram_plan.allocations.len() >= 2);
        // Force allocation 0 and 1 to both occupy offset 0 during the exact same step interval.
        bad_overlap.sram_plan.allocations[0].sram_offset = 0;
        let a0 = bad_overlap.sram_plan.allocations[0];
        let a1 = &mut bad_overlap.sram_plan.allocations[1];
        a1.sram_offset = 0;
        a1.start_step = a0.start_step;
        a1.end_step = a0.end_step;
        a1.physical_slot_id = a0.physical_slot_id.wrapping_add(55);
        a1.aliased_from = None;
        let bytes = encode_decoded_hwx(&bad_overlap).expect("raw encode tampered plan");
        assert!(matches!(
            decode_hwx(&bytes),
            Err(HwxError::InvalidSchedule(ScheduleError::OverlapDetected { .. }))
        ));

        let mut zero_aligned = hwx.decoded().clone();
        zero_aligned.sram_plan.allocations[0].raw_bytes = 0;
        zero_aligned.sram_plan.allocations[0].aligned_bytes = 0;
        let zbytes = encode_decoded_hwx(&zero_aligned).expect("raw encode zero aligned plan");
        assert!(matches!(
            decode_hwx(&zbytes),
            Err(HwxError::MalformedPayload {
                section: "SramPlan",
                ..
            })
        ));
    }

    #[test]
    fn pingpong_odd_tile_tds_carry_bank1_physical_sram_offsets() {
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
        let hwx = compile_and_emit(&graph, &sched, &EmitConfig::m2_h14_default()).unwrap();
        let decoded = hwx.decoded();
        let bank1 = cfg.per_tile_sram_budget() as u32;
        assert!(decoded.tiles.len() >= 2);
        assert_eq!(decoded.tiles[0].sram_bank_base_offset, 0);
        assert_eq!(decoded.tiles[1].sram_bank_base_offset, bank1);

        let tile0_td = &decoded.task_descriptors[decoded.tiles[0].first_td_index as usize];
        let tile1_td = &decoded.task_descriptors[decoded.tiles[1].first_td_index as usize];
        assert!(tile0_td.src0_sram_offset < bank1);
        assert!(tile1_td.src0_sram_offset >= bank1);
        assert!(tile1_td.dst_sram_offset >= bank1);
    }

    #[test]
    fn self_operand_per_op_3d_hwx_emits_distinct_src0_src1_and_decode_hwx_rejects_tampering() {
        // 1. Self-operand X @ X^T under 8 KiB budget (PerOp3d) emits distinct src0/src1 SRAM offsets.
        let mut b = H14GraphBuilder::new("self_matmul_hwx");
        let x = b
            .input("x", TensorShape::matrix2d(64, 64), DType::Fp16)
            .unwrap();
        let y = b.matmul("x_xt", x, x, None, true, 1.0, DType::Fp16).unwrap();
        b.mark_output(y).unwrap();
        let g = b.build().unwrap();
        let sched = schedule_graph(&g, &SchedulerConfig::with_sram_budget(8192)).unwrap();
        assert_eq!(sched.strategy, TileStrategy::PerOp3d);
        let hwx = compile_and_emit(&g, &sched, &EmitConfig::m2_h14_default()).unwrap();
        let decoded = decode_hwx(hwx.as_bytes()).unwrap();
        for td in &decoded.task_descriptors {
            assert_eq!(td.src0_tensor_id, x.0);
            assert_eq!(td.src1_tensor_id, x.0);
            assert_ne!(
                td.src0_sram_offset, td.src1_sram_offset,
                "PerOp3d self-operand X @ X^T must never alias src0 onto src1"
            );
            assert_ne!(td.dst_sram_offset, td.src0_sram_offset);
            assert_ne!(td.dst_sram_offset, td.src1_sram_offset);
        }

        // 2. CRC-signed intra-TD SRAM aliasing tampering MUST be rejected by decode_hwx.
        let mut alias_src0_src1 = decoded.clone();
        alias_src0_src1.task_descriptors[0].src1_sram_offset =
            alias_src0_src1.task_descriptors[0].src0_sram_offset;
        let bytes = encode_decoded_hwx(&alias_src0_src1).expect("re-sign aliased src0/src1");
        assert!(matches!(
            decode_hwx(&bytes),
            Err(HwxError::InvalidTaskDescriptor { td_index: 0, .. })
        ));

        let mut alias_dst_src0 = decoded.clone();
        alias_dst_src0.task_descriptors[0].dst_sram_offset =
            alias_dst_src0.task_descriptors[0].src0_sram_offset;
        let bytes = encode_decoded_hwx(&alias_dst_src0).expect("re-sign aliased dst/src0");
        assert!(matches!(
            decode_hwx(&bytes),
            Err(HwxError::InvalidTaskDescriptor { td_index: 0, .. })
        ));

        let mut alias_scratch = decoded.clone();
        alias_scratch.task_descriptors[0].scratch_sram_offset =
            alias_scratch.task_descriptors[0].dst_sram_offset;
        let bytes = encode_decoded_hwx(&alias_scratch).expect("re-sign aliased scratch");
        assert!(matches!(
            decode_hwx(&bytes),
            Err(HwxError::InvalidTaskDescriptor { td_index: 0, .. })
        ));

        // 3. CRC-signed TD exceeding sram_budget_bytes (while still < 32 MiB) MUST be rejected.
        let mut over_budget = decoded.clone();
        over_budget.task_descriptors[0].dst_sram_offset = 16 * 1024;
        let bytes = encode_decoded_hwx(&over_budget).expect("re-sign over-budget TD");
        assert!(matches!(
            decode_hwx(&bytes),
            Err(HwxError::SramLimitExceeded { .. })
        ));

        // 4. CRC-signed TD with out-of-range tile_k_start + tile_k_len > dims.k MUST be rejected.
        let mut oob_k = decoded.clone();
        oob_k.tiles[0].k_len = 128;
        oob_k.task_descriptors[0].tile_k_len = 128;
        let bytes = encode_decoded_hwx(&oob_k).expect("re-sign OOB tile_k TD");
        assert!(matches!(
            decode_hwx(&bytes),
            Err(HwxError::InvalidTaskDescriptor { td_index: 0, .. })
        ));

        // 5. CRC-signed duplicate TensorId in Generic section MUST be rejected.
        let mut dup_tid = decoded.clone();
        let dup = dup_tid.generic.tensors[0];
        dup_tid.generic.tensors.push(dup);
        let bytes = encode_decoded_hwx(&dup_tid).expect("re-sign duplicate tensor_id");
        assert!(matches!(
            decode_hwx(&bytes),
            Err(HwxError::MalformedPayload {
                section: "Generic",
                ..
            })
        ));

        // 6. Untrusted <1 KiB OOM bomb with huge tensor shape (1,1,1,0x7FFF_FFFF) MUST be rejected.
        let mut oom_bomb = decoded;
        oom_bomb.generic.tensors[0].shape = TensorShape::nchw(1, 1, 1, 0x7fff_ffff);
        let bytes = encode_decoded_hwx(&oom_bomb).expect("re-sign OOM bomb");
        assert!(matches!(
            decode_hwx(&bytes),
            Err(HwxError::BoundsExceeded {
                context: "generic.tensor.numel",
                ..
            })
        ));
    }

    #[test]
    fn min_operand_sram_spans_handles_fused_spatial_conv1x1_and_blocks_overflow_to_64b_bypass() {
        // 1. Valid Conv1x1 on [1, 1, 2, 3_145_728] FP16 tiled via FusedSpatial(W) (tm = 1_572_864)
        //    in Bank 1 (dst at 22 MiB, 6 MiB span -> 28 MiB <= 32 MiB) MUST pass td.validate().
        let mut fused_conv = sample_td(
            0,
            OpOpcode::MatMulConv1x1,
            0x00, // Conv1x1
            1,
            HWX_NO_ID,
            [1.0f32.to_bits(), 0],
            true,
        );
        fused_conv.dim_n = 1;
        fused_conv.dim_c = 1;
        fused_conv.dim_h = 2;
        fused_conv.dim_w = 3_145_728;
        fused_conv.aux_k_or_stride = 1;
        fused_conv.tile_m_start = 1_572_864;
        fused_conv.tile_m_len = 1_572_864;
        fused_conv.tile_n_len = 1;
        fused_conv.tile_k_len = 1;
        fused_conv.src0_sram_offset = 16 * 1024 * 1024;
        fused_conv.src1_sram_offset = 28 * 1024 * 1024;
        fused_conv.dst_sram_offset = 22 * 1024 * 1024;
        fused_conv.scratch_sram_offset = 0;
        fused_conv.scratch_sram_bytes = 0;
        assert_eq!(fused_conv.validate(), Ok(()));

        // 2. Crafted overflow-to-64B attack TD: src0_full overflows usize while src0_tile = 40 MB
        //    at src0_sram_offset = 32 MiB - 64 MUST be rejected by td.validate().
        let mut overflow_td = sample_td(
            0,
            OpOpcode::MatMulConv1x1,
            0x00, // Conv1x1
            1,
            HWX_NO_ID,
            [1.0f32.to_bits(), 0],
            true,
        );
        overflow_td.dim_n = 1;
        overflow_td.dim_c = 1;
        overflow_td.dim_h = 65_536;
        overflow_td.dim_w = 65_536;
        overflow_td.aux_k_or_stride = u32::MAX;
        overflow_td.tile_m_len = 1;
        overflow_td.tile_n_len = 1;
        overflow_td.tile_k_len = 20_000_000;
        overflow_td.src0_sram_offset = (H14_HARD_SRAM_LIMIT_BYTES - 64) as u32;
        overflow_td.src1_sram_offset = 0;
        overflow_td.dst_sram_offset = 0;
        overflow_td.scratch_sram_offset = 0;
        overflow_td.scratch_sram_bytes = 0;
        assert!(
            overflow_td.validate().is_err(),
            "overflowing src0_full must never fall back to 64 B and bypass 32 MiB limit"
        );
    }

    #[test]
    fn flash_attention_and_quantized_matmul_hwx_roundtrip_disasm_and_tamper_rejection() {
        use crate::h14_ir::quantize_weight_int4_grouped;

        // 1. Multi-tile PingPong FlashAttention-2 (4:1 GQA + Causal + ALiBi) bit-exact roundtrip.
        let mut fb = H14GraphBuilder::new("flash_attn_gqa_pingpong");
        let q = fb
            .input("q", TensorShape::nchw(1, 4, 24, 16), DType::Fp16)
            .unwrap();
        let k = fb
            .input("k", TensorShape::nchw(1, 2, 32, 16), DType::Fp16)
            .unwrap();
        let v = fb
            .input("v", TensorShape::nchw(1, 2, 32, 16), DType::Fp16)
            .unwrap();
        let o = fb
            .flash_attention(
                "fa_gqa",
                q,
                k,
                v,
                0.25,
                AttentionMaskKind::Causal,
                0,
                true,
                DType::Fp16,
            )
            .unwrap();
        fb.mark_output(o).unwrap();
        let fa_graph = fb.build().unwrap();

        let mut fa_cfg = SchedulerConfig::with_sram_budget(32 * 1024);
        fa_cfg.double_buffer_pingpong = true;
        let fa_sched = schedule_graph(&fa_graph, &fa_cfg).expect("schedule tiled GQA FlashAttn");
        assert_eq!(fa_sched.strategy, TileStrategy::PerOp3d);
        assert!(fa_sched.tiles.len() >= 2);

        let fa_hwx = compile_and_emit(&fa_graph, &fa_sched, &EmitConfig::m2_h14_default())
            .expect("emit FlashAttn HWX");
        let fa_dec = decode_hwx(fa_hwx.as_bytes()).expect("decode FlashAttn HWX");
        assert_eq!(encode_decoded_hwx(&fa_dec).unwrap(), fa_hwx.as_bytes());
        let fa_disasm = disassemble_hwx(fa_hwx.as_bytes()).unwrap();
        assert!(fa_disasm.contains("FLASH_ATTN"));
        assert!(fa_disasm.contains("mask=causal"));
        assert!(fa_disasm.contains("gqa=true"));
        assert!(fa_disasm.contains("alibi=true"));

        let fa_recon = fa_dec.reconstruct_graph().expect("reconstruct FlashAttn graph");
        assert_eq!(fa_recon.nodes.len(), 1);
        assert_eq!(fa_recon.nodes[0].op.opcode(), OpOpcode::FlashAttention);

        // Tamper: shrink scratch_sram_bytes on first FlashAttention TD -> decode MUST reject.
        let mut bad_fa = fa_dec.clone();
        bad_fa.task_descriptors[0].scratch_sram_bytes -= 64;
        assert!(encode_decoded_hwx(&bad_fa).is_err() || decode_hwx(&encode_decoded_hwx(&bad_fa).unwrap()).is_err());

        // 2. K-split W4A16 QuantizedMatMul (Int4Sym G=64) Section 5 nibble packing + roundtrip.
        let (m, n, k_dim) = (8usize, 64usize, 256usize);
        let raw_w = deterministic_weights_f32(0x5151, n * k_dim, 0.3);
        let (q4_w, sz_w) = quantize_weight_int4_grouped(&raw_w, n, k_dim, 64, false).unwrap();

        let mut qb = H14GraphBuilder::new("quant_matmul_w4a16_ksplit");
        let x = qb.input("x", TensorShape::matrix2d(m, k_dim), DType::Fp16).unwrap();
        let w = qb
            .weight("w_q4", TensorShape::matrix2d(n, k_dim), DType::Int4Sym, Some(q4_w))
            .unwrap();
        let sz = qb
            .weight("sz", TensorShape::nchw(1, k_dim / 64, 1, n), DType::Fp16, Some(sz_w))
            .unwrap();
        let y = qb
            .quantized_matmul(
                "qmm",
                x,
                w,
                sz,
                None,
                QuantGroupSize::G64,
                true,
                1.0,
                0.5,
                DType::Fp16,
            )
            .unwrap();
        qb.mark_output(y).unwrap();
        let q_graph = qb.build().unwrap();

        let mut q_cfg = SchedulerConfig::with_sram_budget(16 * 1024);
        q_cfg.double_buffer_pingpong = true;
        let q_sched = schedule_graph(&q_graph, &q_cfg).expect("schedule W4A16 K-split");
        assert_eq!(q_sched.strategy, TileStrategy::PerOp3d);
        assert!(q_sched.tiles.len() >= 2);

        let q_hwx = compile_and_emit(&q_graph, &q_sched, &EmitConfig::m2_h14_default())
            .expect("emit W4A16 HWX");
        let q_dec = decode_hwx(q_hwx.as_bytes()).expect("decode W4A16 HWX");
        assert_eq!(encode_decoded_hwx(&q_dec).unwrap(), q_hwx.as_bytes());
        // Verify Section 5 packed weight_q4 as exact 4-bit nibbles (n*k/2 = 4096 B, NOT 8192 B).
        let ws = q_dec.weights.as_ref().expect("Section 5 weights present");
        let q4_blob = ws.weights.iter().find(|b| b.tensor_id == w).unwrap();
        assert_eq!(q4_blob.dtype, DType::Int4Sym);
        assert_eq!(q4_blob.data.len(), n * k_dim / 2);

        let q_disasm = disassemble_hwx(q_hwx.as_bytes()).unwrap();
        assert!(q_disasm.contains("QUANT_MATMUL"));
        assert!(q_disasm.contains("q4=int4_sym"));
        assert!(q_disasm.contains("group=g64"));

        // Verify reconstructed execution matches original graph bit-exact.
        let mut q_inputs = BTreeMap::new();
        q_inputs.insert(x, deterministic_weights_f32(0x7007, m * k_dim, 0.8));
        let orig_out = eval_graph(&q_graph, &q_inputs, EvalPrecision::H14Fp16AccumFp32).unwrap();
        let hwx_out = execute_decoded_hwx(&q_dec, &q_inputs, EvalPrecision::H14Fp16AccumFp32).unwrap();
        let diff = compare_tensors_f32(&hwx_out[&y], &orig_out[&y]).unwrap();
        assert_eq!(diff.max_abs_err, 0.0);
        assert_eq!(diff.max_f16_ulp, 0);

        // Tamper: alias scale_zero (src2) onto weight_q4 (src1) -> decode_hwx MUST reject!
        let mut aliased_q = q_dec.clone();
        aliased_q.task_descriptors[0].src2_sram_offset =
            aliased_q.task_descriptors[0].src1_sram_offset;
        let bad_bytes = encode_decoded_hwx(&aliased_q).expect("raw encode succeeds");
        assert!(
            decode_hwx(&bad_bytes).is_err(),
            "decode_hwx must reject QuantizedMatMul src2 (scale_zero) aliasing src1 (weight_q4)"
        );
    }
}
