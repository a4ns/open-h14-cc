//! Zero-dependency `#![no_std]` ARM64 Linux `7.3` (`linux-aurora`) DRM ANE
//! (`uapi/drm/ane_accel.h`) and DMA-BUF/udmabuf UAPI definitions for Apple M2
//! (`J415` / `T8112` / H14G).
//!
//! # Live `linux-aurora 7.3` ANE Hardware & UAPI Invariants
//!
//! 1. **Synchronous-only `DRM_IOCTL_ANE_EXEC` (no `dma_fence` / `drm_syncobj`):**
//!    On H14 (`ane_t6021.ko`, [`DRM_ANE_ABI_V2`]), `DRM_IOCTL_ANE_EXEC` blocks in
//!    kernel space until firmware completion and queue idle (`call_poll_us` sleep
//!    loop) while running `__dma_sync_sg_for_cpu`. Userspace async overlap MUST be
//!    provided by a double-buffered PingPong worker thread (see `ane-bridge`).
//! 2. **Strict zero-padding / zero-flags contract:**
//!    Every `pad`, `reserved`, and undefined `flags` field MUST be zero; the
//!    driver rejects any non-zero value with `-EINVAL`. All constructors in this
//!    crate zero-initialize reserved fields and expose `validate*` checks.
//! 3. **Non-coherent DART flush tax on `apple,t8112-ane`:**
//!    `/proc/device-tree/soc/ane@26a000000` lacks `dma-coherent`, so each ANE
//!    boundary incurs `__dma_sync_sg_for_{device,cpu}` + 3x DART TLB flushes.
//!    Cost-model scheduling enforces the `>=10 ms` SRAM-resident island floor
//!    ([`H14_ISLAND_MIN_US`]) and `<=30 MiB` SRAM working set
//!    ([`H14_SAFE_SRAM_CAP_BYTES`]).
//! 4. **Zero-copy CPU/EL0-AMX BOs & `/dev/udmabuf` (`10:258`) Vulkan staging:**
//!    `DRM_IOCTL_ANE_BO_INIT` allocates `16 KiB`-aligned discontiguous pages
//!    counted against `bo_total_max_mb` (0% of Honeykrisp `gpu_mem_limit_pct`).
//!    Vulkan interop uses `/dev/udmabuf` (`UDMABUF_CREATE`) + `DMA_BUF_IOCTL_SYNC`.
//! 5. **ABI V1 / V2 / V3 coverage:**
//!    Covers all three ABI revisions present in live `uapi/drm/ane_accel.h`
//!    (H13 V1, H14 V2, and H16/H17 V3 including `DRM_IOW` on `H16_EXEC`).

#![no_std]
#![forbid(unsafe_code)]

use core::ffi::c_ulong;
use core::fmt;
use core::mem::{align_of, offset_of, size_of};

/// Linux `ioctl` request code type on 64-bit Linux (`unsigned long`).
pub type IoctlReq = c_ulong;

// ============================================================================
// Linux asm-generic/ioctl.h + DRM ioctl encoding (ARM64)
// ============================================================================

const IOC_NRBITS: u32 = 8;
const IOC_TYPEBITS: u32 = 8;
const IOC_SIZEBITS: u32 = 14;

const IOC_TYPESHIFT: u32 = IOC_NRBITS;
const IOC_SIZESHIFT: u32 = IOC_TYPESHIFT + IOC_TYPEBITS;
const IOC_DIRSHIFT: u32 = IOC_SIZESHIFT + IOC_SIZEBITS;
const IOC_SIZEMASK: usize = (1usize << IOC_SIZEBITS) - 1;

const IOC_NONE: u32 = 0;
const IOC_WRITE: u32 = 1;
const IOC_READ: u32 = 2;

/// DRM ioctl magic byte (`'d'` = `0x64`).
pub const DRM_IOCTL_BASE: u8 = b'd';
/// Start of device-specific DRM ioctl command numbers (`0x40`).
pub const DRM_COMMAND_BASE: u8 = 0x40;
/// Exclusive end of device-specific DRM ioctl command numbers (`0xa0`).
pub const DRM_COMMAND_END: u8 = 0xa0;

/// `/dev/udmabuf` ioctl magic byte (`'u'` = `0x75`).
pub const UDMABUF_IOCTL_BASE: u8 = b'u';
/// `dma-buf` ioctl magic byte (`'b'` = `0x62`).
pub const DMA_BUF_BASE: u8 = b'b';

/// Encode a Linux `asm-generic/ioctl.h` request number (`_IOC`).
#[must_use]
pub const fn ioc(dir: u32, ty: u8, nr: u8, size: usize) -> IoctlReq {
    assert!(size <= IOC_SIZEMASK, "ioctl argument exceeds 14-bit size");
    ((dir as IoctlReq) << IOC_DIRSHIFT)
        | ((size as IoctlReq) << IOC_SIZESHIFT)
        | ((ty as IoctlReq) << IOC_TYPESHIFT)
        | (nr as IoctlReq)
}

/// Encode `_IO(ty, nr)`.
#[must_use]
pub const fn io_none(ty: u8, nr: u8) -> IoctlReq {
    ioc(IOC_NONE, ty, nr, 0)
}

/// Encode `_IOR(ty, nr, T)`.
#[must_use]
pub const fn ior<T>(ty: u8, nr: u8) -> IoctlReq {
    ioc(IOC_READ, ty, nr, size_of::<T>())
}

/// Encode `_IOW(ty, nr, T)`.
#[must_use]
pub const fn iow<T>(ty: u8, nr: u8) -> IoctlReq {
    ioc(IOC_WRITE, ty, nr, size_of::<T>())
}

/// Encode `_IOWR(ty, nr, T)`.
#[must_use]
pub const fn iowr<T>(ty: u8, nr: u8) -> IoctlReq {
    ioc(IOC_READ | IOC_WRITE, ty, nr, size_of::<T>())
}

/// Encode `DRM_IO(nr)`.
#[must_use]
pub const fn drm_io(nr: u8) -> IoctlReq {
    io_none(DRM_IOCTL_BASE, nr)
}

/// Encode `DRM_IOR(nr, T)`.
#[must_use]
pub const fn drm_ior<T>(nr: u8) -> IoctlReq {
    ior::<T>(DRM_IOCTL_BASE, nr)
}

/// Encode `DRM_IOW(nr, T)`.
#[must_use]
pub const fn drm_iow<T>(nr: u8) -> IoctlReq {
    iow::<T>(DRM_IOCTL_BASE, nr)
}

/// Encode `DRM_IOWR(nr, T)`.
#[must_use]
pub const fn drm_iowr<T>(nr: u8) -> IoctlReq {
    iowr::<T>(DRM_IOCTL_BASE, nr)
}

/// Encode a device-specific `DRM_IOWR(DRM_COMMAND_BASE + cmd, T)`.
#[must_use]
pub const fn drm_cmd_iowr<T>(cmd: u8) -> IoctlReq {
    assert!(
        DRM_COMMAND_BASE.saturating_add(cmd) < DRM_COMMAND_END,
        "DRM device command number exceeds DRM_COMMAND_END"
    );
    drm_iowr::<T>(DRM_COMMAND_BASE + cmd)
}

/// Encode a device-specific `DRM_IOW(DRM_COMMAND_BASE + cmd, T)`.
#[must_use]
pub const fn drm_cmd_iow<T>(cmd: u8) -> IoctlReq {
    assert!(
        DRM_COMMAND_BASE.saturating_add(cmd) < DRM_COMMAND_END,
        "DRM device command number exceeds DRM_COMMAND_END"
    );
    drm_iow::<T>(DRM_COMMAND_BASE + cmd)
}

// ============================================================================
// `uapi/drm/ane_accel.h` constants (ABI V1, V2, V3)
// ============================================================================

/// ABI version 1: H13 (`ane.ko`: T8103, T6000, T6001, T6002).
pub const DRM_ANE_ABI_V1: u32 = 1;
/// ABI version 2: H14 (`ane_t6021.ko`: T6020, T6021, T6022, T8112).
pub const DRM_ANE_ABI_V2: u32 = 2;
/// ABI version 3: H16/H17 (`ane_t6021.ko`: T6041, T8140).
pub const DRM_ANE_ABI_V3: u32 = 3;

/// Chip family H13 (M1 generation).
pub const DRM_ANE_CHIP_H13: u32 = 13;
/// Chip family H14 (M2 generation, including `T8112` M2 Air J415).
pub const DRM_ANE_CHIP_H14: u32 = 14;
/// Chip family H16 (M4 / T6041 generation).
pub const DRM_ANE_CHIP_H16: u32 = 16;
/// Chip family H17 (T8140 generation).
pub const DRM_ANE_CHIP_H17: u32 = 17;

/// ABI V1: entries of `drm_ane_submit.handles`.
pub const DRM_ANE_TILE_COUNT: usize = 0x20;
/// ABI V1: network id of the queue that `SUBMIT` uses.
pub const DRM_ANE_FIFO_NID: u32 = 0x40;
/// ABI V1: weights start at `round_up(tsk_size, DRM_ANE_CMD_GRAN)`.
pub const DRM_ANE_CMD_GRAN: u32 = 0x10;

/// ABI V2: highest section id and maximum sections per `PROG_LOAD`.
pub const DRM_ANE_MAX_SECTIONS: u32 = 9;
/// ABI V2: maximum generic binds per `PROG_LOAD` and IO buffers per `EXEC`.
pub const DRM_ANE_MAX_BINDS: u32 = 64;

/// ABI V2: minimum accepted `drm_ane_exec.priority`.
pub const DRM_ANE_EXEC_PRIORITY_MIN: u32 = 2;
/// ABI V2: maximum accepted `drm_ane_exec.priority`.
pub const DRM_ANE_EXEC_PRIORITY_MAX: u32 = 7;
/// ABI V2: firmware completion timeout cap in milliseconds (`0` uses `5000 ms`).
pub const DRM_ANE_EXEC_TIMEOUT_MAX_MS: u32 = 5000;

/// Driver-relative DRM command offsets (`DRM_COMMAND_BASE + 0x00..=0x08`).
pub const DRM_ANE_GET_CAPS: u8 = 0x00;
pub const DRM_ANE_BO_INIT: u8 = 0x01;
pub const DRM_ANE_BO_FREE: u8 = 0x02;
pub const DRM_ANE_SUBMIT: u8 = 0x03;
pub const DRM_ANE_PROG_LOAD: u8 = 0x04;
pub const DRM_ANE_PROC_CREATE: u8 = 0x05;
pub const DRM_ANE_EXEC: u8 = 0x06;
pub const DRM_ANE_H16_LOAD: u8 = 0x07;
pub const DRM_ANE_H16_EXEC: u8 = 0x08;

/// ABI V3: host-built program section kinds.
pub const DRM_ANE_H16_SECTION_GENERIC: u32 = 1;
pub const DRM_ANE_H16_SECTION_OPERATION: u32 = 2;
pub const DRM_ANE_H16_SECTION_PROCEDURE: u32 = 3;
pub const DRM_ANE_H16_SECTION_TEXT_PROPERTIES: u32 = 4;
/// ABI V3: exact number of host-built sections per `H16_LOAD`.
pub const DRM_ANE_H16_SECTIONS: u32 = 4;
/// ABI V3: smallest host-built section in bytes (`0x28` = `40 B`).
pub const DRM_ANE_H16_SECTION_MIN: u32 = 0x28;
/// ABI V3: largest host-built section in bytes (`0x10000` = `64 KiB`).
pub const DRM_ANE_H16_SECTION_MAX: u32 = 0x10000;

/// ABI V3: firmware resource indices assigned to LOAD slots.
pub const DRM_ANE_H16_RESOURCE_GENERIC: u32 = 1002;
pub const DRM_ANE_H16_RESOURCE_OPERATION: u32 = 1003;
pub const DRM_ANE_H16_RESOURCE_PROCEDURE: u32 = 1004;
pub const DRM_ANE_H16_RESOURCE_TEXT_PROPERTIES: u32 = 1005;
pub const DRM_ANE_H16_RESOURCE_TEXT: u32 = 1006;
pub const DRM_ANE_H16_RESOURCE_KERNEL: u32 = 1007;

/// ABI V3: maximum surfaces of one program (`4`).
pub const DRM_ANE_H16_SURFACES: usize = 4;
/// ABI V3: `surface_direction` value for an input surface.
pub const DRM_ANE_H16_SURFACE_DIR_INPUT: u32 = 1;
/// ABI V3: `surface_direction` value for the output surface.
pub const DRM_ANE_H16_SURFACE_DIR_OUTPUT: u32 = 2;
/// ABI V3: run on mapped surfaces in place (`1 << 0`; `buffers_ptr == 0`).
pub const DRM_ANE_H16_EXEC_IN_PLACE: u32 = 1;

/// Compute the `mmap()` offset for ABI V3 surface `i` (`DRM_ANE_H16_MMAP_OFFSET(i)`).
#[must_use]
pub const fn drm_ane_h16_mmap_offset(surface_index: u32) -> u64 {
    ((surface_index as u64) + 1) << 32
}

// ============================================================================
// `uapi/linux/udmabuf.h` & `uapi/linux/dma-buf.h` constants
// ============================================================================

/// `UDMABUF_FLAGS_CLOEXEC`: set `FD_CLOEXEC` on the created dma-buf fd.
pub const UDMABUF_FLAGS_CLOEXEC: u32 = 0x01;

/// `DMA_BUF_SYNC_*` flags for `DMA_BUF_IOCTL_SYNC` (`(1 << 0)`, `(2 << 0)`, `(0 << 2)`, `(1 << 2)`).
pub const DMA_BUF_SYNC_READ: u64 = 1;
pub const DMA_BUF_SYNC_WRITE: u64 = 2;
pub const DMA_BUF_SYNC_RW: u64 = DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE;
pub const DMA_BUF_SYNC_START: u64 = 0;
pub const DMA_BUF_SYNC_END: u64 = 1 << 2;
pub const DMA_BUF_SYNC_VALID_FLAGS_MASK: u64 = DMA_BUF_SYNC_RW | DMA_BUF_SYNC_END;

// ============================================================================
// Apple M2 (`T8112` / H14G) operational guardrails
// ============================================================================

/// Stock `linux-aurora 7.3` host page size (`16 KiB`).
pub const M2_PAGE_SIZE: usize = 16 * 1024;
/// Log2 of [`M2_PAGE_SIZE`].
pub const M2_PAGE_SHIFT: u32 = 14;
/// Apple H14G ANE on-chip SRAM capacity (`32 MiB`).
pub const H14_SRAM_BYTES: usize = 32 * 1024 * 1024;
/// Conservative ping-pong SRAM working-set cap (`30 MiB`).
pub const H14_SAFE_SRAM_CAP_BYTES: usize = 30 * 1024 * 1024;
/// Minimum ANE island execution floor (`10 ms`) to amortize non-coherent DART flush tax.
pub const H14_ISLAND_MIN_US: u64 = 10_000;
/// Maximum allowed DART flush overhead as a percentage of ANE island execution time (`10%`).
pub const H14_DART_FLUSH_MAX_RATIO_PCT: u64 = 10;
/// Recommended safe `bo_total_max_mb` cap on `7.32 GiB` M2 Air (`512 MiB`, 0% GPU GEM).
pub const H14_SAFE_BO_TOTAL_MAX_MB: u32 = 512;
/// Hard per-session cap on `hung_stop=1` PMGR cold-resets to avoid `s2idle`/SoC lockup.
pub const H14_MAX_HUNG_RESETS_PER_SESSION: u32 = 10;
/// Expected Device Tree compatible string for M2 Air H14G ANE.
pub const H14_DT_COMPATIBLE: &str = "apple,t8112-ane";
/// Expected firmware path advertised by `modinfo ane_t6021` for H14G.
pub const H14_FIRMWARE_PATH: &str = "apple/ane/h14_ane_fw_bia_j4xx.macho";
/// Expected Linux device major number for `/dev/udmabuf` (`10:258`).
pub const UDMABUF_DEV_MAJOR: u32 = 10;
/// Expected Linux device minor number for `/dev/udmabuf` (`10:258`).
pub const UDMABUF_DEV_MINOR: u32 = 258;

// ============================================================================
// Typed ABI enums & validation errors
// ============================================================================

/// Validated DRM ANE UAPI version.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum AneAbiVersion {
    V1 = DRM_ANE_ABI_V1,
    V2 = DRM_ANE_ABI_V2,
    V3 = DRM_ANE_ABI_V3,
}

impl TryFrom<u32> for AneAbiVersion {
    type Error = AbiValidationError;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        match value {
            DRM_ANE_ABI_V1 => Ok(Self::V1),
            DRM_ANE_ABI_V2 => Ok(Self::V2),
            DRM_ANE_ABI_V3 => Ok(Self::V3),
            other => Err(AbiValidationError::UnsupportedAbiVersion(other)),
        }
    }
}

/// Validated Apple Neural Engine chip family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum AneChipFamily {
    H13 = DRM_ANE_CHIP_H13,
    H14 = DRM_ANE_CHIP_H14,
    H16 = DRM_ANE_CHIP_H16,
    H17 = DRM_ANE_CHIP_H17,
}

impl TryFrom<u32> for AneChipFamily {
    type Error = AbiValidationError;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        match value {
            DRM_ANE_CHIP_H13 => Ok(Self::H13),
            DRM_ANE_CHIP_H14 => Ok(Self::H14),
            DRM_ANE_CHIP_H16 => Ok(Self::H16),
            DRM_ANE_CHIP_H17 => Ok(Self::H17),
            other => Err(AbiValidationError::UnsupportedChipFamily(other)),
        }
    }
}

/// Validation errors for DRM ANE UAPI requests and capability responses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AbiValidationError {
    /// A `pad`, `reserved`, or undefined `flags` field was non-zero (`-EINVAL`).
    NonZeroReservedField(&'static str),
    /// Buffer or transfer size was zero or out of range.
    InvalidSize { field: &'static str, value: u64 },
    /// Required pointer field was null (`0`) or unexpectedly non-null.
    InvalidPointer(&'static str),
    /// Count or identifier outside the UAPI bounds.
    OutOfRange {
        field: &'static str,
        value: u64,
        min: u64,
        max: u64,
    },
    /// Unrecognized `abi_version` reported by `DRM_IOCTL_ANE_GET_CAPS`.
    UnsupportedAbiVersion(u32),
    /// Unrecognized `chip_family` reported by `DRM_IOCTL_ANE_GET_CAPS`.
    UnsupportedChipFamily(u32),
    /// Driver-reported struct size did not match compiled `ane-abi` layout.
    StructSizeMismatch {
        field: &'static str,
        reported: u32,
        expected: u32,
    },
    /// Alignment requirement violated (e.g., H16 section size not multiple of 4).
    Misaligned {
        field: &'static str,
        value: u64,
        align: u64,
    },
}

impl fmt::Display for AbiValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonZeroReservedField(field) => {
                write!(f, "UAPI field `{field}` must be zero (-EINVAL)")
            }
            Self::InvalidSize { field, value } => {
                write!(f, "invalid size for `{field}`: {value}")
            }
            Self::InvalidPointer(field) => write!(f, "invalid pointer in `{field}`"),
            Self::OutOfRange {
                field,
                value,
                min,
                max,
            } => write!(f, "`{field}`={value} outside valid range {min}..={max}"),
            Self::UnsupportedAbiVersion(v) => write!(f, "unsupported ANE ABI version {v}"),
            Self::UnsupportedChipFamily(c) => write!(f, "unsupported ANE chip family {c}"),
            Self::StructSizeMismatch {
                field,
                reported,
                expected,
            } => write!(
                f,
                "capability `{field}` mismatch: driver={reported}, ane-abi={expected}"
            ),
            Self::Misaligned {
                field,
                value,
                align,
            } => write!(f, "`{field}`={value} is not aligned to {align} bytes"),
        }
    }
}

// ============================================================================
// Exact `#[repr(C)]` structs matching `uapi/drm/drm.h` & `uapi/drm/ane_accel.h`
// ============================================================================

/// Exact `#[repr(C)]` match for `struct drm_version` (`64 B` on 64-bit Linux).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DrmVersion {
    pub version_major: i32,
    pub version_minor: i32,
    pub version_patchlevel: i32,
    pub name_len: usize,
    pub name: usize,
    pub date_len: usize,
    pub date: usize,
    pub desc_len: usize,
    pub desc: usize,
}

/// Exact `#[repr(C)]` match for `struct drm_ane_get_caps` (`32 B`, align `4`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DrmAneGetCaps {
    pub flags: u32,
    pub size: u32,
    pub abi_version: u32,
    pub chip_family: u32,
    pub section_size: u32,
    pub bind_size: u32,
    pub exec_io_size: u32,
    pub pad: u32,
}

impl DrmAneGetCaps {
    /// Construct a zeroed `DRM_IOCTL_ANE_GET_CAPS` request.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            flags: 0,
            size: 0,
            abi_version: 0,
            chip_family: 0,
            section_size: 0,
            bind_size: 0,
            exec_io_size: 0,
            pad: 0,
        }
    }

    /// Validate that outgoing request reserved fields are zero.
    pub const fn validate_request(&self) -> Result<(), AbiValidationError> {
        if self.flags != 0 {
            return Err(AbiValidationError::NonZeroReservedField(
                "drm_ane_get_caps.flags",
            ));
        }
        if self.pad != 0 {
            return Err(AbiValidationError::NonZeroReservedField(
                "drm_ane_get_caps.pad",
            ));
        }
        Ok(())
    }

    /// Validate a driver response against the M2 H14G (`DRM_ANE_ABI_V2`) contract.
    pub const fn validate_h14_v2_response(&self) -> Result<(), AbiValidationError> {
        if let Err(err) = self.validate_request() {
            return Err(err);
        }
        let expected_caps = size_of::<Self>() as u32;
        if self.size < expected_caps {
            return Err(AbiValidationError::StructSizeMismatch {
                field: "drm_ane_get_caps.size",
                reported: self.size,
                expected: expected_caps,
            });
        }
        if self.abi_version != DRM_ANE_ABI_V2 {
            return Err(AbiValidationError::UnsupportedAbiVersion(self.abi_version));
        }
        if self.chip_family != DRM_ANE_CHIP_H14 {
            return Err(AbiValidationError::UnsupportedChipFamily(self.chip_family));
        }
        let expected_section = size_of::<DrmAneSection>() as u32;
        if self.section_size != expected_section {
            return Err(AbiValidationError::StructSizeMismatch {
                field: "drm_ane_get_caps.section_size",
                reported: self.section_size,
                expected: expected_section,
            });
        }
        let expected_bind = size_of::<DrmAneGenericBind>() as u32;
        if self.bind_size != expected_bind {
            return Err(AbiValidationError::StructSizeMismatch {
                field: "drm_ane_get_caps.bind_size",
                reported: self.bind_size,
                expected: expected_bind,
            });
        }
        let expected_exec_io = size_of::<DrmAneExecIo>() as u32;
        if self.exec_io_size != expected_exec_io {
            return Err(AbiValidationError::StructSizeMismatch {
                field: "drm_ane_get_caps.exec_io_size",
                reported: self.exec_io_size,
                expected: expected_exec_io,
            });
        }
        Ok(())
    }
}

/// Exact `#[repr(C)]` match for `struct drm_ane_bo_init` (`24 B`, align `8`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DrmAneBoInit {
    pub handle: u32,
    pub pad: u32,
    pub size: u64,
    pub offset: u64,
}

impl DrmAneBoInit {
    /// Construct a `DRM_IOCTL_ANE_BO_INIT` request for `size` bytes.
    #[must_use]
    pub const fn new(size: u64) -> Self {
        Self {
            handle: 0,
            pad: 0,
            size,
            offset: 0,
        }
    }

    /// Returns `true` iff `size` is non-zero and aligned to Apple M2's `16 KiB` page size.
    #[must_use]
    pub const fn is_m2_page_aligned(&self) -> bool {
        let mask = (M2_PAGE_SIZE as u64) - 1;
        self.size > 0 && (self.size & mask) == 0
    }

    /// Validate `DRM_IOCTL_ANE_BO_INIT` request invariants.
    pub const fn validate_request(&self) -> Result<(), AbiValidationError> {
        if self.pad != 0 {
            return Err(AbiValidationError::NonZeroReservedField(
                "drm_ane_bo_init.pad",
            ));
        }
        if self.size == 0 {
            return Err(AbiValidationError::InvalidSize {
                field: "drm_ane_bo_init.size",
                value: 0,
            });
        }
        Ok(())
    }
}

/// Exact `#[repr(C)]` match for `struct drm_ane_bo_free` (`8 B`, align `4`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DrmAneBoFree {
    pub handle: u32,
    pub pad: u32,
}

impl DrmAneBoFree {
    /// Construct a `DRM_IOCTL_ANE_BO_FREE` request for `handle`.
    #[must_use]
    pub const fn new(handle: u32) -> Self {
        Self { handle, pad: 0 }
    }

    /// Validate `DRM_IOCTL_ANE_BO_FREE` request invariants.
    pub const fn validate_request(&self) -> Result<(), AbiValidationError> {
        if self.pad != 0 {
            return Err(AbiValidationError::NonZeroReservedField(
                "drm_ane_bo_free.pad",
            ));
        }
        if self.handle == 0 {
            return Err(AbiValidationError::OutOfRange {
                field: "drm_ane_bo_free.handle",
                value: 0,
                min: 1,
                max: u32::MAX as u64,
            });
        }
        Ok(())
    }
}

/// Exact `#[repr(C)]` match for `struct drm_ane_submit` (`152 B`, align `8`, ABI V1).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DrmAneSubmit {
    pub tsk_size: u64,
    pub td_count: u32,
    pub td_size: u32,
    pub handles: [u32; DRM_ANE_TILE_COUNT],
    pub btsp_handle: u32,
    pub pad: u32,
}

/// Exact `#[repr(C)]` match for `struct drm_ane_section` (`24 B`, align `8`, ABI V2).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DrmAneSection {
    pub id: u32,
    pub bo_handle: u32,
    pub size: u64,
    pub offset: u64,
}

impl DrmAneSection {
    /// Construct one ABI V2 firmware program section descriptor.
    #[must_use]
    pub const fn new(id: u32, bo_handle: u32, size: u64, offset: u64) -> Self {
        Self {
            id,
            bo_handle,
            size,
            offset,
        }
    }

    /// Validate section id (`1..=DRM_ANE_MAX_SECTIONS`) and non-zero handle/size.
    pub const fn validate(&self) -> Result<(), AbiValidationError> {
        if !matches!(self.id, 1..=DRM_ANE_MAX_SECTIONS) {
            return Err(AbiValidationError::OutOfRange {
                field: "drm_ane_section.id",
                value: self.id as u64,
                min: 1,
                max: DRM_ANE_MAX_SECTIONS as u64,
            });
        }
        if self.bo_handle == 0 {
            return Err(AbiValidationError::OutOfRange {
                field: "drm_ane_section.bo_handle",
                value: 0,
                min: 1,
                max: u32::MAX as u64,
            });
        }
        if self.size == 0 {
            return Err(AbiValidationError::InvalidSize {
                field: "drm_ane_section.size",
                value: 0,
            });
        }
        Ok(())
    }
}

/// Exact `#[repr(C)]` match for `struct drm_ane_generic_bind` (`24 B`, align `8`, ABI V2).
///
/// Note: C field `type` is exposed as `buf_type` in Rust.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DrmAneGenericBind {
    pub buffer_id: u32,
    pub bo_handle: u32,
    /// C field `type`: firmware buffer type.
    pub buf_type: u32,
    pub pad: u32,
    pub size: u64,
}

impl DrmAneGenericBind {
    /// Construct a zero-padded `DrmAneGenericBind`.
    #[must_use]
    pub const fn new(buffer_id: u32, bo_handle: u32, buf_type: u32, size: u64) -> Self {
        Self {
            buffer_id,
            bo_handle,
            buf_type,
            pad: 0,
            size,
        }
    }

    /// Validate zero-pad invariant checked by `ane_t6021.ko`.
    pub const fn validate(&self) -> Result<(), AbiValidationError> {
        if self.pad != 0 {
            return Err(AbiValidationError::NonZeroReservedField(
                "drm_ane_generic_bind.pad",
            ));
        }
        Ok(())
    }
}

/// Exact `#[repr(C)]` match for `struct drm_ane_prog_load` (`32 B`, align `8`, ABI V2).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DrmAneProgLoad {
    pub sections_ptr: u64,
    pub generic_ptr: u64,
    pub section_count: u32,
    pub generic_count: u32,
    pub prog_id_out: u32,
    pub pad: u32,
}

impl DrmAneProgLoad {
    /// Construct a `DRM_IOCTL_ANE_PROG_LOAD` request from raw section/bind pointers.
    #[must_use]
    pub const fn new(
        sections_ptr: u64,
        section_count: u32,
        generic_ptr: u64,
        generic_count: u32,
    ) -> Self {
        Self {
            sections_ptr,
            generic_ptr,
            section_count,
            generic_count,
            prog_id_out: 0,
            pad: 0,
        }
    }

    /// Construct a `DrmAneProgLoad` directly from Rust slices.
    #[must_use]
    pub fn from_slices(sections: &[DrmAneSection], generics: &[DrmAneGenericBind]) -> Self {
        let sections_ptr = if sections.is_empty() {
            0
        } else {
            sections.as_ptr().addr() as u64
        };
        let generic_ptr = if generics.is_empty() {
            0
        } else {
            generics.as_ptr().addr() as u64
        };
        Self::new(
            sections_ptr,
            sections.len() as u32,
            generic_ptr,
            generics.len() as u32,
        )
    }

    /// Validate `DRM_IOCTL_ANE_PROG_LOAD` request invariants.
    pub const fn validate_request(&self) -> Result<(), AbiValidationError> {
        if self.pad != 0 {
            return Err(AbiValidationError::NonZeroReservedField(
                "drm_ane_prog_load.pad",
            ));
        }
        if !matches!(self.section_count, 1..=DRM_ANE_MAX_SECTIONS) {
            return Err(AbiValidationError::OutOfRange {
                field: "drm_ane_prog_load.section_count",
                value: self.section_count as u64,
                min: 1,
                max: DRM_ANE_MAX_SECTIONS as u64,
            });
        }
        if self.sections_ptr == 0 {
            return Err(AbiValidationError::InvalidPointer(
                "drm_ane_prog_load.sections_ptr",
            ));
        }
        if self.generic_count > DRM_ANE_MAX_BINDS {
            return Err(AbiValidationError::OutOfRange {
                field: "drm_ane_prog_load.generic_count",
                value: self.generic_count as u64,
                min: 0,
                max: DRM_ANE_MAX_BINDS as u64,
            });
        }
        if self.generic_count > 0 && self.generic_ptr == 0 {
            return Err(AbiValidationError::InvalidPointer(
                "drm_ane_prog_load.generic_ptr",
            ));
        }
        Ok(())
    }
}

/// Exact `#[repr(C)]` match for `struct drm_ane_proc_create` (`8 B`, align `4`, ABI V2).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DrmAneProcCreate {
    pub prog_id: u32,
    pub proc_id_out: u32,
}

impl DrmAneProcCreate {
    /// Construct a `DRM_IOCTL_ANE_PROC_CREATE` request for `prog_id`.
    #[must_use]
    pub const fn new(prog_id: u32) -> Self {
        Self {
            prog_id,
            proc_id_out: 0,
        }
    }
}

/// Exact `#[repr(C)]` match for `struct drm_ane_exec_io` (`32 B`, align `8`, ABI V2).
///
/// Note: C field `type` is exposed as `buf_type` in Rust.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DrmAneExecIo {
    pub buffer_id: u32,
    pub bo_handle: u32,
    /// C field `type`: firmware buffer type.
    pub buf_type: u32,
    pub flags: u32,
    pub reserved: u64,
    pub size: u64,
}

impl DrmAneExecIo {
    /// Construct a zero-flagged, zero-reserved `DrmAneExecIo` buffer binding.
    #[must_use]
    pub const fn new(buffer_id: u32, bo_handle: u32, buf_type: u32, size: u64) -> Self {
        Self {
            buffer_id,
            bo_handle,
            buf_type,
            flags: 0,
            reserved: 0,
            size,
        }
    }

    /// Validate `DrmAneExecIo` zero-reserved and non-zero size invariants.
    pub const fn validate(&self) -> Result<(), AbiValidationError> {
        if self.flags != 0 {
            return Err(AbiValidationError::NonZeroReservedField(
                "drm_ane_exec_io.flags",
            ));
        }
        if self.reserved != 0 {
            return Err(AbiValidationError::NonZeroReservedField(
                "drm_ane_exec_io.reserved",
            ));
        }
        if self.bo_handle == 0 {
            return Err(AbiValidationError::OutOfRange {
                field: "drm_ane_exec_io.bo_handle",
                value: 0,
                min: 1,
                max: u32::MAX as u64,
            });
        }
        if self.size == 0 {
            return Err(AbiValidationError::InvalidSize {
                field: "drm_ane_exec_io.size",
                value: 0,
            });
        }
        Ok(())
    }
}

/// Exact `#[repr(C)]` match for `struct drm_ane_exec` (`32 B`, align `8`, ABI V2).
///
/// Synchronous-only execution request: `DRM_IOCTL_ANE_EXEC` blocks until firmware
/// completion and task queue idle, making output buffers CPU-visible.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DrmAneExec {
    pub prog_id: u32,
    pub proc_id: u32,
    pub priority: u32,
    pub timeout_ms: u32,
    pub count: u32,
    pub pad: u32,
    pub io_ptr: u64,
}

impl DrmAneExec {
    /// Construct a zero-padded `DrmAneExec` request.
    #[must_use]
    pub const fn new(
        prog_id: u32,
        proc_id: u32,
        priority: u32,
        timeout_ms: u32,
        count: u32,
        io_ptr: u64,
    ) -> Self {
        Self {
            prog_id,
            proc_id,
            priority,
            timeout_ms,
            count,
            pad: 0,
            io_ptr,
        }
    }

    /// Construct a `DrmAneExec` pointing at an in-memory slice of `DrmAneExecIo`.
    #[must_use]
    pub fn from_io_slice(
        prog_id: u32,
        proc_id: u32,
        priority: u32,
        timeout_ms: u32,
        io: &[DrmAneExecIo],
    ) -> Self {
        let io_ptr = if io.is_empty() {
            0
        } else {
            io.as_ptr().addr() as u64
        };
        Self::new(
            prog_id,
            proc_id,
            priority,
            timeout_ms,
            io.len() as u32,
            io_ptr,
        )
    }

    /// Return the effective firmware timeout in milliseconds (`0` defaults to `5000 ms`).
    #[must_use]
    pub const fn effective_timeout_ms(&self) -> u32 {
        if self.timeout_ms == 0 || self.timeout_ms > DRM_ANE_EXEC_TIMEOUT_MAX_MS {
            DRM_ANE_EXEC_TIMEOUT_MAX_MS
        } else {
            self.timeout_ms
        }
    }

    /// Validate `DRM_IOCTL_ANE_EXEC` invariants prior to issuing the blocking ioctl.
    pub const fn validate_request(&self) -> Result<(), AbiValidationError> {
        if self.pad != 0 {
            return Err(AbiValidationError::NonZeroReservedField("drm_ane_exec.pad"));
        }
        if !matches!(
            self.priority,
            DRM_ANE_EXEC_PRIORITY_MIN..=DRM_ANE_EXEC_PRIORITY_MAX
        ) {
            return Err(AbiValidationError::OutOfRange {
                field: "drm_ane_exec.priority",
                value: self.priority as u64,
                min: DRM_ANE_EXEC_PRIORITY_MIN as u64,
                max: DRM_ANE_EXEC_PRIORITY_MAX as u64,
            });
        }
        if self.timeout_ms > DRM_ANE_EXEC_TIMEOUT_MAX_MS {
            return Err(AbiValidationError::OutOfRange {
                field: "drm_ane_exec.timeout_ms",
                value: self.timeout_ms as u64,
                min: 0,
                max: DRM_ANE_EXEC_TIMEOUT_MAX_MS as u64,
            });
        }
        if !matches!(self.count, 1..=DRM_ANE_MAX_BINDS) {
            return Err(AbiValidationError::OutOfRange {
                field: "drm_ane_exec.count",
                value: self.count as u64,
                min: 1,
                max: DRM_ANE_MAX_BINDS as u64,
            });
        }
        if self.io_ptr == 0 {
            return Err(AbiValidationError::InvalidPointer("drm_ane_exec.io_ptr"));
        }
        Ok(())
    }
}

/// Exact `#[repr(C)]` match for `struct drm_ane_h16_section` (`16 B`, align `8`, ABI V3).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DrmAneH16Section {
    pub kind: u32,
    pub size: u32,
    pub data_ptr: u64,
}

impl DrmAneH16Section {
    /// Construct an ABI V3 host-built section descriptor.
    #[must_use]
    pub const fn new(kind: u32, size: u32, data_ptr: u64) -> Self {
        Self {
            kind,
            size,
            data_ptr,
        }
    }

    /// Validate section kind, 4-byte alignment, size bounds, and non-null pointer.
    pub const fn validate(&self) -> Result<(), AbiValidationError> {
        if !matches!(
            self.kind,
            DRM_ANE_H16_SECTION_GENERIC..=DRM_ANE_H16_SECTION_TEXT_PROPERTIES
        ) {
            return Err(AbiValidationError::OutOfRange {
                field: "drm_ane_h16_section.kind",
                value: self.kind as u64,
                min: DRM_ANE_H16_SECTION_GENERIC as u64,
                max: DRM_ANE_H16_SECTION_TEXT_PROPERTIES as u64,
            });
        }
        if !matches!(self.size, DRM_ANE_H16_SECTION_MIN..=DRM_ANE_H16_SECTION_MAX) {
            return Err(AbiValidationError::OutOfRange {
                field: "drm_ane_h16_section.size",
                value: self.size as u64,
                min: DRM_ANE_H16_SECTION_MIN as u64,
                max: DRM_ANE_H16_SECTION_MAX as u64,
            });
        }
        if (self.size & 3) != 0 {
            return Err(AbiValidationError::Misaligned {
                field: "drm_ane_h16_section.size",
                value: self.size as u64,
                align: 4,
            });
        }
        if self.data_ptr == 0 {
            return Err(AbiValidationError::InvalidPointer(
                "drm_ane_h16_section.data_ptr",
            ));
        }
        Ok(())
    }
}

/// Exact `#[repr(C)]` match for `struct drm_ane_h16_load` (`88 B`, align `8`, ABI V3).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DrmAneH16Load {
    pub hwx_ptr: u64,
    pub hwx_size: u64,
    pub sections_ptr: u64,
    pub section_count: u32,
    pub flags: u32,
    pub surface_count: u32,
    pub pad: u32,
    pub surface_size: [u64; DRM_ANE_H16_SURFACES],
    pub surface_direction: [u32; DRM_ANE_H16_SURFACES],
}

impl DrmAneH16Load {
    /// Validate `DRM_IOCTL_ANE_H16_LOAD` request invariants.
    pub const fn validate_request(&self) -> Result<(), AbiValidationError> {
        if self.flags != 0 {
            return Err(AbiValidationError::NonZeroReservedField(
                "drm_ane_h16_load.flags",
            ));
        }
        if self.pad != 0 {
            return Err(AbiValidationError::NonZeroReservedField(
                "drm_ane_h16_load.pad",
            ));
        }
        if self.hwx_ptr == 0 {
            return Err(AbiValidationError::InvalidPointer(
                "drm_ane_h16_load.hwx_ptr",
            ));
        }
        if self.hwx_size == 0 {
            return Err(AbiValidationError::InvalidSize {
                field: "drm_ane_h16_load.hwx_size",
                value: 0,
            });
        }
        if self.sections_ptr == 0 {
            return Err(AbiValidationError::InvalidPointer(
                "drm_ane_h16_load.sections_ptr",
            ));
        }
        if self.section_count != DRM_ANE_H16_SECTIONS {
            return Err(AbiValidationError::OutOfRange {
                field: "drm_ane_h16_load.section_count",
                value: self.section_count as u64,
                min: DRM_ANE_H16_SECTIONS as u64,
                max: DRM_ANE_H16_SECTIONS as u64,
            });
        }
        Ok(())
    }
}

/// Exact `#[repr(C)]` match for `struct drm_ane_h16_buffer` (`16 B`, align `8`, ABI V3).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DrmAneH16Buffer {
    pub ptr: u64,
    pub size: u64,
}

/// Exact `#[repr(C)]` match for `struct drm_ane_h16_exec` (`16 B`, align `8`, ABI V3).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DrmAneH16Exec {
    pub buffers_ptr: u64,
    pub count: u32,
    pub flags: u32,
}

impl DrmAneH16Exec {
    /// Validate `DRM_IOCTL_ANE_H16_EXEC` request invariants.
    pub const fn validate_request(&self) -> Result<(), AbiValidationError> {
        if (self.flags & !DRM_ANE_H16_EXEC_IN_PLACE) != 0 {
            return Err(AbiValidationError::NonZeroReservedField(
                "drm_ane_h16_exec.flags",
            ));
        }
        if !matches!(self.count as usize, 1..=DRM_ANE_H16_SURFACES) {
            return Err(AbiValidationError::OutOfRange {
                field: "drm_ane_h16_exec.count",
                value: self.count as u64,
                min: 1,
                max: DRM_ANE_H16_SURFACES as u64,
            });
        }
        let in_place = (self.flags & DRM_ANE_H16_EXEC_IN_PLACE) != 0;
        if in_place && self.buffers_ptr != 0 {
            return Err(AbiValidationError::InvalidPointer(
                "drm_ane_h16_exec.buffers_ptr (must be 0 with EXEC_IN_PLACE)",
            ));
        }
        if !in_place && self.buffers_ptr == 0 {
            return Err(AbiValidationError::InvalidPointer(
                "drm_ane_h16_exec.buffers_ptr",
            ));
        }
        Ok(())
    }
}

// ============================================================================
// Exact `#[repr(C)]` structs for `/dev/udmabuf` & `dma-buf` Vulkan interop
// ============================================================================

/// Exact `#[repr(C)]` match for `struct udmabuf_create` (`24 B`, align `8`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct UdmabufCreate {
    pub memfd: u32,
    pub flags: u32,
    pub offset: u64,
    pub size: u64,
}

/// Exact `#[repr(C)]` match for `struct udmabuf_create_item` (`24 B`, align `8`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct UdmabufCreateItem {
    pub memfd: u32,
    pub pad: u32,
    pub offset: u64,
    pub size: u64,
}

/// Exact `#[repr(C, align(8))]` header match for `struct udmabuf_create_list` (`8 B`, align `8`).
///
/// Matches the C flexible-array struct whose trailing `struct udmabuf_create_item list[]`
/// imposes 8-byte alignment with `sizeof(struct udmabuf_create_list) == 8`.
#[repr(C, align(8))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct UdmabufCreateListHeader {
    pub flags: u32,
    pub count: u32,
}

/// Exact `#[repr(C)]` match for `struct dma_buf_sync` (`8 B`, align `8`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DmaBufSync {
    pub flags: u64,
}

impl DmaBufSync {
    /// Construct a `DMA_BUF_IOCTL_SYNC` start/end read-write coherency bracket.
    #[must_use]
    pub const fn new(flags: u64) -> Self {
        Self { flags }
    }

    /// Validate that only bits in [`DMA_BUF_SYNC_VALID_FLAGS_MASK`] are set.
    pub const fn validate(&self) -> Result<(), AbiValidationError> {
        if (self.flags & !DMA_BUF_SYNC_VALID_FLAGS_MASK) != 0 {
            return Err(AbiValidationError::NonZeroReservedField(
                "dma_buf_sync.flags",
            ));
        }
        Ok(())
    }
}

// ============================================================================
// Exact ARM64 DRM ANE, udmabuf & dma-buf ioctl request numbers
// ============================================================================

/// `DRM_IOCTL_VERSION` (`0xc040_6400`).
pub const DRM_IOCTL_VERSION: IoctlReq = drm_iowr::<DrmVersion>(0x00);

/// `DRM_IOCTL_ANE_GET_CAPS` (`0xc020_6440`).
pub const DRM_IOCTL_ANE_GET_CAPS: IoctlReq = drm_cmd_iowr::<DrmAneGetCaps>(DRM_ANE_GET_CAPS);
/// `DRM_IOCTL_ANE_BO_INIT` (`0xc018_6441`).
pub const DRM_IOCTL_ANE_BO_INIT: IoctlReq = drm_cmd_iowr::<DrmAneBoInit>(DRM_ANE_BO_INIT);
/// `DRM_IOCTL_ANE_BO_FREE` (`0xc008_6442`).
pub const DRM_IOCTL_ANE_BO_FREE: IoctlReq = drm_cmd_iowr::<DrmAneBoFree>(DRM_ANE_BO_FREE);
/// `DRM_IOCTL_ANE_SUBMIT` (`0xc098_6443`, ABI V1).
pub const DRM_IOCTL_ANE_SUBMIT: IoctlReq = drm_cmd_iowr::<DrmAneSubmit>(DRM_ANE_SUBMIT);
/// `DRM_IOCTL_ANE_PROG_LOAD` (`0xc020_6444`, ABI V2).
pub const DRM_IOCTL_ANE_PROG_LOAD: IoctlReq = drm_cmd_iowr::<DrmAneProgLoad>(DRM_ANE_PROG_LOAD);
/// `DRM_IOCTL_ANE_PROC_CREATE` (`0xc008_6445`, ABI V2).
pub const DRM_IOCTL_ANE_PROC_CREATE: IoctlReq =
    drm_cmd_iowr::<DrmAneProcCreate>(DRM_ANE_PROC_CREATE);
/// `DRM_IOCTL_ANE_EXEC` (`0xc020_6446`, ABI V2, synchronous-only).
pub const DRM_IOCTL_ANE_EXEC: IoctlReq = drm_cmd_iowr::<DrmAneExec>(DRM_ANE_EXEC);
/// `DRM_IOCTL_ANE_H16_LOAD` (`0xc058_6447`, ABI V3).
pub const DRM_IOCTL_ANE_H16_LOAD: IoctlReq = drm_cmd_iowr::<DrmAneH16Load>(DRM_ANE_H16_LOAD);
/// `DRM_IOCTL_ANE_H16_EXEC` (`0x4010_6448`, ABI V3, note `DRM_IOW` write-only).
pub const DRM_IOCTL_ANE_H16_EXEC: IoctlReq = drm_cmd_iow::<DrmAneH16Exec>(DRM_ANE_H16_EXEC);

/// `UDMABUF_CREATE` (`0x4018_7542`).
pub const UDMABUF_CREATE: IoctlReq = iow::<UdmabufCreate>(UDMABUF_IOCTL_BASE, 0x42);
/// `UDMABUF_CREATE_LIST` (`0x4008_7543`).
pub const UDMABUF_CREATE_LIST: IoctlReq = iow::<UdmabufCreateListHeader>(UDMABUF_IOCTL_BASE, 0x43);
/// `DMA_BUF_IOCTL_SYNC` (`0x4008_6200`).
pub const DMA_BUF_IOCTL_SYNC: IoctlReq = iow::<DmaBufSync>(DMA_BUF_BASE, 0x00);

// ============================================================================
// Compile-time ABI layout & ioctl guards
// ============================================================================

const _: () = {
    // Struct sizes & alignments
    assert!(size_of::<DrmVersion>() == 64 && align_of::<DrmVersion>() == 8);
    assert!(size_of::<DrmAneGetCaps>() == 32 && align_of::<DrmAneGetCaps>() == 4);
    assert!(size_of::<DrmAneBoInit>() == 24 && align_of::<DrmAneBoInit>() == 8);
    assert!(size_of::<DrmAneBoFree>() == 8 && align_of::<DrmAneBoFree>() == 4);
    assert!(size_of::<DrmAneSubmit>() == 152 && align_of::<DrmAneSubmit>() == 8);
    assert!(size_of::<DrmAneSection>() == 24 && align_of::<DrmAneSection>() == 8);
    assert!(size_of::<DrmAneGenericBind>() == 24 && align_of::<DrmAneGenericBind>() == 8);
    assert!(size_of::<DrmAneProgLoad>() == 32 && align_of::<DrmAneProgLoad>() == 8);
    assert!(size_of::<DrmAneProcCreate>() == 8 && align_of::<DrmAneProcCreate>() == 4);
    assert!(size_of::<DrmAneExecIo>() == 32 && align_of::<DrmAneExecIo>() == 8);
    assert!(size_of::<DrmAneExec>() == 32 && align_of::<DrmAneExec>() == 8);
    assert!(size_of::<DrmAneH16Section>() == 16 && align_of::<DrmAneH16Section>() == 8);
    assert!(size_of::<DrmAneH16Load>() == 88 && align_of::<DrmAneH16Load>() == 8);
    assert!(size_of::<DrmAneH16Buffer>() == 16 && align_of::<DrmAneH16Buffer>() == 8);
    assert!(size_of::<DrmAneH16Exec>() == 16 && align_of::<DrmAneH16Exec>() == 8);
    assert!(size_of::<UdmabufCreate>() == 24 && align_of::<UdmabufCreate>() == 8);
    assert!(size_of::<UdmabufCreateItem>() == 24 && align_of::<UdmabufCreateItem>() == 8);
    assert!(
        size_of::<UdmabufCreateListHeader>() == 8 && align_of::<UdmabufCreateListHeader>() == 8
    );
    assert!(size_of::<DmaBufSync>() == 8 && align_of::<DmaBufSync>() == 8);

    // Key field offsets
    assert!(offset_of!(DrmVersion, name_len) == 16);
    assert!(offset_of!(DrmVersion, desc) == 56);
    assert!(offset_of!(DrmAneGetCaps, exec_io_size) == 24);
    assert!(offset_of!(DrmAneBoInit, offset) == 16);
    assert!(offset_of!(DrmAneSubmit, handles) == 16);
    assert!(offset_of!(DrmAneSubmit, btsp_handle) == 144);
    assert!(offset_of!(DrmAneGenericBind, size) == 16);
    assert!(offset_of!(DrmAneProgLoad, prog_id_out) == 24);
    assert!(offset_of!(DrmAneExecIo, reserved) == 16);
    assert!(offset_of!(DrmAneExecIo, size) == 24);
    assert!(offset_of!(DrmAneExec, io_ptr) == 24);
    assert!(offset_of!(DrmAneH16Load, surface_size) == 40);
    assert!(offset_of!(DrmAneH16Load, surface_direction) == 72);

    // Exact ioctl request numbers
    assert!(DRM_IOCTL_VERSION == 0xc040_6400);
    assert!(DRM_IOCTL_ANE_GET_CAPS == 0xc020_6440);
    assert!(DRM_IOCTL_ANE_BO_INIT == 0xc018_6441);
    assert!(DRM_IOCTL_ANE_BO_FREE == 0xc008_6442);
    assert!(DRM_IOCTL_ANE_SUBMIT == 0xc098_6443);
    assert!(DRM_IOCTL_ANE_PROG_LOAD == 0xc020_6444);
    assert!(DRM_IOCTL_ANE_PROC_CREATE == 0xc008_6445);
    assert!(DRM_IOCTL_ANE_EXEC == 0xc020_6446);
    assert!(DRM_IOCTL_ANE_H16_LOAD == 0xc058_6447);
    assert!(DRM_IOCTL_ANE_H16_EXEC == 0x4010_6448);
    assert!(UDMABUF_CREATE == 0x4018_7542);
    assert!(UDMABUF_CREATE_LIST == 0x4008_7543);
    assert!(DMA_BUF_IOCTL_SYNC == 0x4008_6200);
};

// ============================================================================
// Unit tests (zero std dependency)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_ioctl_numbers_match_live_linux_7_3_headers() {
        assert_eq!(DRM_IOCTL_VERSION, 0xc040_6400);
        assert_eq!(DRM_IOCTL_ANE_GET_CAPS, 0xc020_6440);
        assert_eq!(DRM_IOCTL_ANE_BO_INIT, 0xc018_6441);
        assert_eq!(DRM_IOCTL_ANE_BO_FREE, 0xc008_6442);
        assert_eq!(DRM_IOCTL_ANE_SUBMIT, 0xc098_6443);
        assert_eq!(DRM_IOCTL_ANE_PROG_LOAD, 0xc020_6444);
        assert_eq!(DRM_IOCTL_ANE_PROC_CREATE, 0xc008_6445);
        assert_eq!(DRM_IOCTL_ANE_EXEC, 0xc020_6446);
        assert_eq!(DRM_IOCTL_ANE_H16_LOAD, 0xc058_6447);
        assert_eq!(DRM_IOCTL_ANE_H16_EXEC, 0x4010_6448);
        assert_eq!(UDMABUF_CREATE, 0x4018_7542);
        assert_eq!(UDMABUF_CREATE_LIST, 0x4008_7543);
        assert_eq!(DMA_BUF_IOCTL_SYNC, 0x4008_6200);
    }

    #[test]
    fn exact_struct_offsets_match_ane_accel_h() {
        assert_eq!(offset_of!(DrmAneGetCaps, flags), 0);
        assert_eq!(offset_of!(DrmAneGetCaps, size), 4);
        assert_eq!(offset_of!(DrmAneGetCaps, abi_version), 8);
        assert_eq!(offset_of!(DrmAneGetCaps, chip_family), 12);
        assert_eq!(offset_of!(DrmAneGetCaps, section_size), 16);
        assert_eq!(offset_of!(DrmAneGetCaps, bind_size), 20);
        assert_eq!(offset_of!(DrmAneGetCaps, exec_io_size), 24);
        assert_eq!(offset_of!(DrmAneGetCaps, pad), 28);

        assert_eq!(offset_of!(DrmAneBoInit, handle), 0);
        assert_eq!(offset_of!(DrmAneBoInit, pad), 4);
        assert_eq!(offset_of!(DrmAneBoInit, size), 8);
        assert_eq!(offset_of!(DrmAneBoInit, offset), 16);

        assert_eq!(offset_of!(DrmAneBoFree, handle), 0);
        assert_eq!(offset_of!(DrmAneBoFree, pad), 4);

        assert_eq!(offset_of!(DrmAneSubmit, tsk_size), 0);
        assert_eq!(offset_of!(DrmAneSubmit, td_count), 8);
        assert_eq!(offset_of!(DrmAneSubmit, td_size), 12);
        assert_eq!(offset_of!(DrmAneSubmit, handles), 16);
        assert_eq!(offset_of!(DrmAneSubmit, btsp_handle), 144);
        assert_eq!(offset_of!(DrmAneSubmit, pad), 148);

        assert_eq!(offset_of!(DrmAneSection, id), 0);
        assert_eq!(offset_of!(DrmAneSection, bo_handle), 4);
        assert_eq!(offset_of!(DrmAneSection, size), 8);
        assert_eq!(offset_of!(DrmAneSection, offset), 16);

        assert_eq!(offset_of!(DrmAneGenericBind, buffer_id), 0);
        assert_eq!(offset_of!(DrmAneGenericBind, bo_handle), 4);
        assert_eq!(offset_of!(DrmAneGenericBind, buf_type), 8);
        assert_eq!(offset_of!(DrmAneGenericBind, pad), 12);
        assert_eq!(offset_of!(DrmAneGenericBind, size), 16);

        assert_eq!(offset_of!(DrmAneProgLoad, sections_ptr), 0);
        assert_eq!(offset_of!(DrmAneProgLoad, generic_ptr), 8);
        assert_eq!(offset_of!(DrmAneProgLoad, section_count), 16);
        assert_eq!(offset_of!(DrmAneProgLoad, generic_count), 20);
        assert_eq!(offset_of!(DrmAneProgLoad, prog_id_out), 24);
        assert_eq!(offset_of!(DrmAneProgLoad, pad), 28);

        assert_eq!(offset_of!(DrmAneProcCreate, prog_id), 0);
        assert_eq!(offset_of!(DrmAneProcCreate, proc_id_out), 4);

        assert_eq!(offset_of!(DrmAneExecIo, buffer_id), 0);
        assert_eq!(offset_of!(DrmAneExecIo, bo_handle), 4);
        assert_eq!(offset_of!(DrmAneExecIo, buf_type), 8);
        assert_eq!(offset_of!(DrmAneExecIo, flags), 12);
        assert_eq!(offset_of!(DrmAneExecIo, reserved), 16);
        assert_eq!(offset_of!(DrmAneExecIo, size), 24);

        assert_eq!(offset_of!(DrmAneExec, prog_id), 0);
        assert_eq!(offset_of!(DrmAneExec, proc_id), 4);
        assert_eq!(offset_of!(DrmAneExec, priority), 8);
        assert_eq!(offset_of!(DrmAneExec, timeout_ms), 12);
        assert_eq!(offset_of!(DrmAneExec, count), 16);
        assert_eq!(offset_of!(DrmAneExec, pad), 20);
        assert_eq!(offset_of!(DrmAneExec, io_ptr), 24);

        assert_eq!(offset_of!(DrmAneH16Section, kind), 0);
        assert_eq!(offset_of!(DrmAneH16Section, size), 4);
        assert_eq!(offset_of!(DrmAneH16Section, data_ptr), 8);

        assert_eq!(offset_of!(DrmAneH16Load, hwx_ptr), 0);
        assert_eq!(offset_of!(DrmAneH16Load, hwx_size), 8);
        assert_eq!(offset_of!(DrmAneH16Load, sections_ptr), 16);
        assert_eq!(offset_of!(DrmAneH16Load, section_count), 24);
        assert_eq!(offset_of!(DrmAneH16Load, flags), 28);
        assert_eq!(offset_of!(DrmAneH16Load, surface_count), 32);
        assert_eq!(offset_of!(DrmAneH16Load, pad), 36);
        assert_eq!(offset_of!(DrmAneH16Load, surface_size), 40);
        assert_eq!(offset_of!(DrmAneH16Load, surface_direction), 72);

        assert_eq!(offset_of!(DrmAneH16Buffer, ptr), 0);
        assert_eq!(offset_of!(DrmAneH16Buffer, size), 8);

        assert_eq!(offset_of!(DrmAneH16Exec, buffers_ptr), 0);
        assert_eq!(offset_of!(DrmAneH16Exec, count), 8);
        assert_eq!(offset_of!(DrmAneH16Exec, flags), 12);
    }

    #[test]
    fn validators_enforce_zero_padding_and_v2_bounds() {
        let caps = DrmAneGetCaps {
            flags: 0,
            size: size_of::<DrmAneGetCaps>() as u32,
            abi_version: DRM_ANE_ABI_V2,
            chip_family: DRM_ANE_CHIP_H14,
            section_size: size_of::<DrmAneSection>() as u32,
            bind_size: size_of::<DrmAneGenericBind>() as u32,
            exec_io_size: size_of::<DrmAneExecIo>() as u32,
            pad: 0,
        };
        assert_eq!(caps.validate_h14_v2_response(), Ok(()));

        let mut bad_caps = caps;
        bad_caps.pad = 1;
        assert_eq!(
            bad_caps.validate_h14_v2_response(),
            Err(AbiValidationError::NonZeroReservedField(
                "drm_ane_get_caps.pad"
            ))
        );

        let bo = DrmAneBoInit::new(M2_PAGE_SIZE as u64 * 4);
        assert!(bo.is_m2_page_aligned());
        assert_eq!(bo.validate_request(), Ok(()));
        assert!(DrmAneBoInit::new(0).validate_request().is_err());
        assert!(!DrmAneBoInit::new(4096).is_m2_page_aligned());

        let sections = [DrmAneSection::new(1, 7, 4096, 0)];
        assert_eq!(sections[0].validate(), Ok(()));
        assert!(DrmAneSection::new(0, 7, 4096, 0).validate().is_err());
        assert!(DrmAneSection::new(10, 7, 4096, 0).validate().is_err());

        let prog = DrmAneProgLoad::from_slices(&sections, &[]);
        assert_eq!(prog.validate_request(), Ok(()));

        // Empty sections slice must produce a null sections_ptr (never a dangling non-null pointer).
        let empty_prog = DrmAneProgLoad::from_slices(&[], &[]);
        assert_eq!(empty_prog.sections_ptr, 0);
        assert_eq!(empty_prog.generic_ptr, 0);
        assert_eq!(empty_prog.section_count, 0);
        assert!(empty_prog.validate_request().is_err());

        let io = [DrmAneExecIo::new(0, 11, 1, 65_536)];
        assert_eq!(io[0].validate(), Ok(()));

        let exec = DrmAneExec::from_io_slice(1, 2, 4, 2500, &io);
        assert_eq!(exec.validate_request(), Ok(()));
        assert_eq!(exec.effective_timeout_ms(), 2500);

        let default_timeout = DrmAneExec::from_io_slice(1, 2, 2, 0, &io);
        assert_eq!(default_timeout.validate_request(), Ok(()));
        assert_eq!(
            default_timeout.effective_timeout_ms(),
            DRM_ANE_EXEC_TIMEOUT_MAX_MS
        );

        assert!(
            DrmAneExec::from_io_slice(1, 2, 1, 1000, &io)
                .validate_request()
                .is_err()
        );
        assert!(
            DrmAneExec::from_io_slice(1, 2, 8, 1000, &io)
                .validate_request()
                .is_err()
        );
        assert!(
            DrmAneExec::from_io_slice(1, 2, 4, 5001, &io)
                .validate_request()
                .is_err()
        );
        assert!(
            DrmAneExec::from_io_slice(1, 2, 4, 1000, &[])
                .validate_request()
                .is_err()
        );

        // ABI V3 mmap offset & in-place exec validation
        assert_eq!(drm_ane_h16_mmap_offset(0), 1u64 << 32);
        assert_eq!(drm_ane_h16_mmap_offset(3), 4u64 << 32);
        let h16_in_place = DrmAneH16Exec {
            buffers_ptr: 0,
            count: 2,
            flags: DRM_ANE_H16_EXEC_IN_PLACE,
        };
        assert_eq!(h16_in_place.validate_request(), Ok(()));
        assert!(
            DrmAneH16Exec {
                buffers_ptr: 0x1000,
                count: 2,
                flags: DRM_ANE_H16_EXEC_IN_PLACE,
            }
            .validate_request()
            .is_err()
        );

        // Enums & dma-buf sync
        assert_eq!(AneAbiVersion::try_from(DRM_ANE_ABI_V2), Ok(AneAbiVersion::V2));
        assert_eq!(AneChipFamily::try_from(DRM_ANE_CHIP_H14), Ok(AneChipFamily::H14));
        assert_eq!(
            DmaBufSync::new(DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW).validate(),
            Ok(())
        );
        assert!(DmaBufSync::new(1 << 8).validate().is_err());
    }
}
