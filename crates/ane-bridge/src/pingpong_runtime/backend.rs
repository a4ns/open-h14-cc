//! Pluggable [`Backend`] abstraction for the E-core PingPong runtime, with both:
//!
//! - [`LiveDrmBackend`]: wraps a caller-owned `/dev/accel/accelN` fd using exact
//!   `DRM_ANE_ABI_V2` ioctls (`BO_INIT`, `BO_FREE`, `PROG_LOAD`, `PROC_CREATE`,
//!   `EXEC`, `GET_CAPS`) + `DMA_BUF_IOCTL_SYNC`. **NEVER loads or unblacklists
//!   `ane_t6021`.**
//! - [`LoopbackBackend`]: zero-hardware offline mock/loopback execution backend
//!   with per-BO fine-grained locking (true zero-contention Slot0/Slot1 overlap),
//!   pluggable [`LoopbackKernel`] callbacks (for Week-4 StencilANE HWX execution),
//!   deterministic fault injection (`ENODEV`/`EIO` `hung_stop=1` testing), and
//!   strict `0% gpu_mem_limit_pct` accounting via [`MemoryLedger`].

use core::ffi::{c_int, c_ulong};
use core::fmt;
use std::collections::{HashMap, VecDeque};
use std::io;
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread;
use std::time::{Duration, Instant};

use ane_abi::{
    AbiValidationError, AneAbiVersion, DRM_IOCTL_ANE_BO_FREE, DRM_IOCTL_ANE_BO_INIT,
    DRM_IOCTL_ANE_EXEC, DRM_IOCTL_ANE_GET_CAPS, DRM_IOCTL_ANE_PROC_CREATE,
    DRM_IOCTL_ANE_PROG_LOAD, DmaBufSync, DrmAneBoFree, DrmAneBoInit, DrmAneExec, DrmAneExecIo,
    DrmAneGenericBind, DrmAneGetCaps, DrmAneProcCreate, DrmAneProgLoad, DrmAneSection, IoctlReq,
};

use super::handoff::{
    BufferKind, MemoryLedger, MemoryPolicy, MemoryPolicyError, MemorySnapshot, dma_buf_sync_fd,
};
use crate::SlotId;

pub const EIO: i32 = 5;
pub const ENODEV: i32 = 19;
pub const EINVAL: i32 = 22;
pub const ETIMEDOUT: i32 = 110;

unsafe extern "C" {
    fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
}

fn ioctl_raw<T>(fd: RawFd, req: IoctlReq, data: &mut T) -> io::Result<()> {
    // SAFETY: Caller supplies a valid open Linux fd and a properly aligned
    // `#[repr(C)]` struct matching `req`.
    let rc = unsafe { ioctl(fd, req, data as *mut T) };
    if rc < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

// ============================================================================
// Backend request/handle/error types
// ============================================================================

/// Specification for allocating a zero-AGX-VRAM buffer object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferSpec {
    pub kind: BufferKind,
    /// Caller's logical tensor/payload size in bytes.
    pub logical_size: u64,
    /// If `true`, reject sizes not already aligned to Apple M2's `16 KiB` page size;
    /// if `false`, round the underlying BO allocation up to a `16 KiB` multiple.
    pub strict_page_aligned: bool,
}

impl BufferSpec {
    /// Allocate a `DRM_IOCTL_ANE_BO_INIT` buffer (automatically rounded to `16 KiB` M2 pages).
    #[must_use]
    pub const fn ane_bo(logical_size: u64) -> Self {
        Self {
            kind: BufferKind::AneBo,
            logical_size,
            strict_page_aligned: false,
        }
    }

    /// Allocate a strictly `16 KiB`-aligned `DRM_IOCTL_ANE_BO_INIT` buffer.
    #[must_use]
    pub const fn strict_ane_bo(aligned_size: u64) -> Self {
        Self {
            kind: BufferKind::AneBo,
            logical_size: aligned_size,
            strict_page_aligned: true,
        }
    }

    /// Allocate a host `memfd` + `/dev/udmabuf` staging buffer (`0 B` AGX VRAM).
    #[must_use]
    pub const fn udmabuf_staging(logical_size: u64) -> Self {
        Self {
            kind: BufferKind::UdmabufStaging,
            logical_size,
            strict_page_aligned: false,
        }
    }

    /// Explicitly request the forbidden AGX GPU VRAM domain (always rejected; for tests).
    #[must_use]
    pub const fn agx_gpu_vram_forbidden(size: u64) -> Self {
        Self {
            kind: BufferKind::AgxGpuVram,
            logical_size: size,
            strict_page_aligned: false,
        }
    }
}

/// Handle to an allocated BO or `/dev/udmabuf` staging buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferHandle {
    pub bo_handle: u32,
    pub kind: BufferKind,
    pub logical_size: u64,
    pub aligned_size: u64,
    pub mmap_offset: u64,
}

impl BufferHandle {
    /// Build a zero-padded `DrmAneExecIo` binding targeting this buffer's logical size.
    #[must_use]
    pub const fn exec_io(self, buffer_id: u32, buf_type: u32) -> DrmAneExecIo {
        DrmAneExecIo::new(buffer_id, self.bo_handle, buf_type, self.logical_size)
    }

    /// Build a zero-padded `DrmAneExecIo` binding with an explicit byte length.
    #[must_use]
    pub const fn exec_io_sized(self, buffer_id: u32, buf_type: u32, size: u64) -> DrmAneExecIo {
        DrmAneExecIo::new(buffer_id, self.bo_handle, buf_type, size)
    }
}

/// Wire format classification of a compiled ANE program image.
///
/// Explicitly distinguishes `open-h14-cc`'s clean-room `"H14X"` / `"T41H"` offline IR container
/// from Apple's proprietary Mach-O (`MH_MAGIC_64`) HWX firmware binaries consumed directly by
/// `ane_t6021.ko`. [`LiveDrmBackend`] rejects [`Self::OpenH14IrContainer`] by default unless
/// targeting a compatible simulator shim via [`LiveDrmBackend::with_synthetic_h14x_shim`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProgramFormat {
    /// Clean-room Open-H14 (`"H14X"` / `"T41H"`) IR & Task-Descriptor container.
    OpenH14IrContainer,
    /// Native Apple Mach-O (`MH_MAGIC_64`) HWX firmware binary for `ane_t6021.ko`.
    AppleMachOHwx,
}

impl ProgramFormat {
    /// Classify a raw program payload slice by magic bytes (`MH_MAGIC_64` LE = `0xfeed_facf`).
    #[must_use]
    pub fn detect_payload(payload: &[u8]) -> Self {
        if payload.len() >= 4 && payload[..4] == [0xcf, 0xfa, 0xed, 0xfe] {
            Self::AppleMachOHwx
        } else {
            Self::OpenH14IrContainer
        }
    }
}

/// Compiled H14G ANE program image ready for `DRM_IOCTL_ANE_PROG_LOAD` + `PROC_CREATE`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProgramImage {
    pub label: String,
    pub format: ProgramFormat,
    pub sections: Vec<DrmAneSection>,
    pub generics: Vec<DrmAneGenericBind>,
    /// Optional serialized clean-room `"H14X"` IR container or Mach-O HWX payload
    /// (consumed by loopback/stencil kernels or format guards).
    pub hwx_payload: Vec<u8>,
    /// Peak on-chip H14G SRAM working set declared by the tile scheduler (`<= 32 MiB`).
    pub sram_working_set_bytes: usize,
}

impl ProgramImage {
    /// Construct a minimal valid program image with sections and optional binary payload.
    ///
    /// Automatically classifies `format` from `hwx_payload`'s magic bytes (override with
    /// [`Self::with_format`] when the Mach-O HWX payload resides purely inside a section BO).
    #[must_use]
    pub fn new(
        label: impl Into<String>,
        sections: Vec<DrmAneSection>,
        generics: Vec<DrmAneGenericBind>,
        hwx_payload: Vec<u8>,
        sram_working_set_bytes: usize,
    ) -> Self {
        let format = ProgramFormat::detect_payload(&hwx_payload);
        Self {
            label: label.into(),
            format,
            sections,
            generics,
            hwx_payload,
            sram_working_set_bytes,
        }
    }

    /// Construct a single-section program image backed by `section_bo`.
    #[must_use]
    pub fn single_section(
        label: impl Into<String>,
        section_bo: BufferHandle,
        hwx_payload: Vec<u8>,
        sram_working_set_bytes: usize,
    ) -> Self {
        let format = ProgramFormat::detect_payload(&hwx_payload);
        let sec_size = if hwx_payload.is_empty() {
            section_bo.logical_size
        } else {
            hwx_payload.len() as u64
        };
        Self {
            label: label.into(),
            format,
            sections: vec![DrmAneSection::new(1, section_bo.bo_handle, sec_size, 0)],
            generics: Vec::new(),
            hwx_payload,
            sram_working_set_bytes,
        }
    }

    /// Explicitly override the wire format marker on this program image.
    #[must_use]
    pub const fn with_format(mut self, format: ProgramFormat) -> Self {
        self.format = format;
        self
    }

    /// Validate all ABI V2 section & generic bind invariants prior to `PROG_LOAD`.
    pub fn validate(&self) -> Result<(), AbiValidationError> {
        for sec in &self.sections {
            sec.validate()?;
        }
        for bind in &self.generics {
            bind.validate()?;
        }
        let prog = DrmAneProgLoad::from_slices(&self.sections, &self.generics);
        prog.validate_request()
    }
}

/// Loaded program & process handle pair returned by `PROG_LOAD` + `PROC_CREATE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProgramHandle {
    pub prog_id: u32,
    pub proc_id: u32,
    pub generation: u64,
}

/// Synchronous execution request dispatched by the E-core worker into [`Backend::exec`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecRequest {
    pub slot: SlotId,
    pub submission_id: u64,
    pub program: ProgramHandle,
    pub priority: u32,
    pub timeout_ms: u32,
    pub io: Vec<DrmAneExecIo>,
    pub sram_working_set_bytes: usize,
}

impl ExecRequest {
    /// Materialize the exact `#[repr(C)]` `DrmAneExec` struct pointing at `self.io`.
    #[must_use]
    pub fn to_drm_ane_exec(&self) -> DrmAneExec {
        DrmAneExec::from_io_slice(
            self.program.prog_id,
            self.program.proc_id,
            self.priority,
            self.timeout_ms,
            &self.io,
        )
    }

    /// Validate all `DRM_ANE_ABI_V2` request and per-IO buffer invariants.
    pub fn validate(&self) -> Result<(), AbiValidationError> {
        self.to_drm_ane_exec().validate_request()?;
        for entry in &self.io {
            entry.validate()?;
        }
        Ok(())
    }
}

/// Result metrics returned by a single synchronous [`Backend::exec`] call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExecOutcome {
    pub exec_duration: Duration,
    pub bytes_touched: u64,
}

/// Error type returned by [`Backend`] implementations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BackendError {
    InvalidAbi(AbiValidationError),
    MemoryPolicy(MemoryPolicyError),
    UnknownBuffer(u32),
    UnknownProgram {
        prog_id: u32,
        proc_id: u32,
    },
    OutOfBounds {
        handle: u32,
        offset: usize,
        len: usize,
        capacity: usize,
    },
    /// Raw positive Linux `errno` (e.g., `19` = `ENODEV`, `5` = `EIO`).
    KernelErrno(i32),
    Unsupported(&'static str),
    Io(String),
}

impl BackendError {
    /// Returns `true` for `-ENODEV` / `-EIO` errors that trigger `hung_stop=1` recovery.
    #[must_use]
    pub const fn is_hung_stop_errno(&self) -> bool {
        matches!(self, Self::KernelErrno(ENODEV | EIO))
    }

    /// Extract a raw positive Linux errno if present.
    #[must_use]
    pub const fn as_errno(&self) -> Option<i32> {
        match self {
            Self::KernelErrno(e) => Some(*e),
            _ => None,
        }
    }
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidAbi(err) => write!(f, "backend ABI violation: {err}"),
            Self::MemoryPolicy(err) => write!(f, "backend memory policy violation: {err}"),
            Self::UnknownBuffer(h) => write!(f, "unknown BO handle {h}"),
            Self::UnknownProgram { prog_id, proc_id } => {
                write!(f, "unknown program handle (prog_id={prog_id}, proc_id={proc_id})")
            }
            Self::OutOfBounds {
                handle,
                offset,
                len,
                capacity,
            } => write!(
                f,
                "BO {handle} access out of bounds: offset={offset} + len={len} > cap={capacity}"
            ),
            Self::KernelErrno(errno) => write!(f, "ANE ioctl failed with errno={errno}"),
            Self::Unsupported(msg) => write!(f, "unsupported backend operation: {msg}"),
            Self::Io(msg) => write!(f, "backend I/O error: {msg}"),
        }
    }
}

impl std::error::Error for BackendError {}

impl From<AbiValidationError> for BackendError {
    fn from(err: AbiValidationError) -> Self {
        Self::InvalidAbi(err)
    }
}

impl From<MemoryPolicyError> for BackendError {
    fn from(err: MemoryPolicyError) -> Self {
        Self::MemoryPolicy(err)
    }
}

// ============================================================================
// Pluggable `Backend` Trait
// ============================================================================

/// Pluggable execution & memory backend for [`super::PingPongRuntime`].
///
/// Implementations MUST be `Send + Sync + 'static` so P-core staging on `Slot[1]`
/// can read/write/sync buffers concurrently while the E-core worker thread blocks
/// inside [`Self::exec`] on `Slot[0]`.
pub trait Backend: Send + Sync + 'static {
    /// Human-readable backend identifier (e.g., `"live-drm-ane-v2"`, `"loopback-h14"`).
    fn name(&self) -> &'static str;

    /// DRM ANE ABI version implemented by this backend.
    fn abi_version(&self) -> AneAbiVersion {
        AneAbiVersion::V2
    }

    /// Allocate a buffer object while enforcing `0% gpu_mem_limit_pct` (`0 B` AGX VRAM).
    fn allocate_bo(&self, spec: BufferSpec) -> Result<BufferHandle, BackendError>;

    /// Free a previously allocated buffer object.
    fn free_bo(&self, handle: BufferHandle) -> Result<(), BackendError>;

    /// Issue a `DMA_BUF_IOCTL_SYNC` coherency bracket (`START`/`END` + `READ`/`WRITE`/`RW`).
    fn dma_buf_sync(&self, handle: BufferHandle, flags: u64) -> Result<(), BackendError>;

    /// Write bytes into a host-accessible buffer object at `offset`.
    fn write_bo(&self, handle: BufferHandle, offset: usize, data: &[u8]) -> Result<(), BackendError>;

    /// Read bytes from a host-accessible buffer object at `offset`.
    fn read_bo(
        &self,
        handle: BufferHandle,
        offset: usize,
        out: &mut [u8],
    ) -> Result<(), BackendError>;

    /// Load a compiled H14G program (`DRM_IOCTL_ANE_PROG_LOAD` + `DRM_IOCTL_ANE_PROC_CREATE`).
    fn load_program(&self, image: &ProgramImage) -> Result<ProgramHandle, BackendError>;

    /// Optional program teardown hook.
    fn unload_program(&self, _program: ProgramHandle) -> Result<(), BackendError> {
        Ok(())
    }

    /// Execute one synchronous `DRM_IOCTL_ANE_EXEC` job on the E-core worker thread.
    fn exec(&self, req: &ExecRequest) -> Result<ExecOutcome, BackendError>;

    /// Reload program/process handles after a `hung_stop=1` (`-ENODEV`/`-EIO`) cold reset.
    fn reload_program(
        &self,
        program: ProgramHandle,
        generation: u64,
    ) -> Result<ProgramHandle, BackendError>;

    /// Return the current memory accounting snapshot (`gpu_mem_limit_pct() == 0.0`).
    fn memory_snapshot(&self) -> MemorySnapshot;
}

// ============================================================================
// Live DRM ANE V2 Backend (caller-owned fd ONLY; never loads `ane_t6021`)
// ============================================================================

/// Live `DRM_ANE_ABI_V2` backend bound to a caller-supplied `/dev/accel/accelN` fd.
///
/// **Safety guardrail:** This struct NEVER unblacklists, opens, or `modprobe`s
/// `ane_t6021`. It operates strictly on file descriptors provided by the caller.
pub struct LiveDrmBackend {
    accel_fd: OwnedFd,
    ledger: MemoryLedger,
    allow_synthetic_h14x_shim: bool,
    dmabuf_fds: RwLock<HashMap<u32, RawFd>>,
    programs: RwLock<HashMap<(u32, u32), ProgramImage>>,
}

impl fmt::Debug for LiveDrmBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LiveDrmBackend")
            .field("accel_fd", &self.accel_fd.as_raw_fd())
            .field("allow_synthetic_h14x_shim", &self.allow_synthetic_h14x_shim)
            .field("memory", &self.ledger.snapshot())
            .finish()
    }
}

impl LiveDrmBackend {
    /// Wrap an already-opened `/dev/accel/accelN` file descriptor with `policy`.
    ///
    /// By default rejects clean-room `"H14X"` IR containers ([`ProgramFormat::OpenH14IrContainer`])
    /// so synthetic offline IR payloads cannot be submitted to `ane_t6021.ko` by mistake.
    #[must_use]
    pub fn from_owned_fd(accel_fd: OwnedFd, policy: MemoryPolicy) -> Self {
        Self {
            accel_fd,
            ledger: MemoryLedger::new(policy),
            allow_synthetic_h14x_shim: false,
            dmabuf_fds: RwLock::new(HashMap::new()),
            programs: RwLock::new(HashMap::new()),
        }
    }

    /// Opt-in to allowing synthetic clean-room `"H14X"` IR containers when targeting a
    /// compatible kernel/simulator shim (NEVER Apple's stock `ane_t6021.ko` firmware loader).
    #[must_use]
    pub fn with_synthetic_h14x_shim(mut self, allow: bool) -> Self {
        self.allow_synthetic_h14x_shim = allow;
        self
    }

    /// Number of retained loaded program entries currently tracked for reload/unload.
    #[must_use]
    pub fn loaded_program_count(&self) -> usize {
        self.programs
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    /// Borrow the underlying accel raw fd.
    #[must_use]
    pub fn as_raw_fd(&self) -> RawFd {
        self.accel_fd.as_raw_fd()
    }

    /// Associate a caller-owned `dma-buf` fd (e.g., from `/dev/udmabuf`) with `bo_handle`
    /// so [`Self::dma_buf_sync`] issues live `DMA_BUF_IOCTL_SYNC` ioctls on it.
    pub fn register_dmabuf_fd(&self, bo_handle: u32, dmabuf_fd: RawFd) {
        let mut map = self.dmabuf_fds.write().unwrap_or_else(|e| e.into_inner());
        map.insert(bo_handle, dmabuf_fd);
    }

    /// Query `DRM_IOCTL_ANE_GET_CAPS` and validate the H14G `DRM_ANE_ABI_V2` response.
    pub fn get_caps(&self) -> Result<DrmAneGetCaps, BackendError> {
        let mut caps = DrmAneGetCaps::new();
        ioctl_raw(self.accel_fd.as_raw_fd(), DRM_IOCTL_ANE_GET_CAPS, &mut caps)
            .map_err(|err| BackendError::KernelErrno(err.raw_os_error().unwrap_or(EIO)))?;
        caps.validate_h14_v2_response()?;
        Ok(caps)
    }
}

impl Backend for LiveDrmBackend {
    fn name(&self) -> &'static str {
        "live-drm-ane-v2"
    }

    fn allocate_bo(&self, spec: BufferSpec) -> Result<BufferHandle, BackendError> {
        let aligned =
            self.ledger
                .reserve(spec.kind, spec.logical_size, spec.strict_page_aligned)?;
        if spec.kind == BufferKind::UdmabufStaging {
            self.ledger.release(spec.kind, aligned);
            return Err(BackendError::Unsupported(
                "register externally created /dev/udmabuf fds via register_dmabuf_fd",
            ));
        }

        let mut req = DrmAneBoInit::new(aligned);
        if let Err(err) = req.validate_request() {
            self.ledger.release(spec.kind, aligned);
            return Err(BackendError::InvalidAbi(err));
        }
        if let Err(io_err) = ioctl_raw(self.accel_fd.as_raw_fd(), DRM_IOCTL_ANE_BO_INIT, &mut req) {
            self.ledger.release(spec.kind, aligned);
            return Err(BackendError::KernelErrno(
                io_err.raw_os_error().unwrap_or(EIO),
            ));
        }
        Ok(BufferHandle {
            bo_handle: req.handle,
            kind: spec.kind,
            logical_size: spec.logical_size,
            aligned_size: aligned,
            mmap_offset: req.offset,
        })
    }

    fn free_bo(&self, handle: BufferHandle) -> Result<(), BackendError> {
        let mut req = DrmAneBoFree::new(handle.bo_handle);
        req.validate_request()?;
        ioctl_raw(self.accel_fd.as_raw_fd(), DRM_IOCTL_ANE_BO_FREE, &mut req)
            .map_err(|err| BackendError::KernelErrno(err.raw_os_error().unwrap_or(EIO)))?;
        self.ledger.release(handle.kind, handle.aligned_size);
        let mut map = self.dmabuf_fds.write().unwrap_or_else(|e| e.into_inner());
        map.remove(&handle.bo_handle);
        Ok(())
    }

    fn dma_buf_sync(&self, handle: BufferHandle, flags: u64) -> Result<(), BackendError> {
        DmaBufSync::new(flags).validate()?;
        let fd_opt = {
            let map = self.dmabuf_fds.read().unwrap_or_else(|e| e.into_inner());
            map.get(&handle.bo_handle).copied()
        };
        if let Some(dmabuf_fd) = fd_opt {
            dma_buf_sync_fd(dmabuf_fd, flags)
                .map_err(|err| BackendError::KernelErrno(err.raw_os_error().unwrap_or(EIO)))?;
        }
        Ok(())
    }

    fn write_bo(
        &self,
        _handle: BufferHandle,
        _offset: usize,
        _data: &[u8],
    ) -> Result<(), BackendError> {
        Err(BackendError::Unsupported(
            "LiveDrmBackend expects caller-owned mmap on handle.mmap_offset",
        ))
    }

    fn read_bo(
        &self,
        _handle: BufferHandle,
        _offset: usize,
        _out: &mut [u8],
    ) -> Result<(), BackendError> {
        Err(BackendError::Unsupported(
            "LiveDrmBackend expects caller-owned mmap on handle.mmap_offset",
        ))
    }

    fn load_program(&self, image: &ProgramImage) -> Result<ProgramHandle, BackendError> {
        image.validate()?;
        if !self.allow_synthetic_h14x_shim
            && (image.format == ProgramFormat::OpenH14IrContainer
                || image.hwx_payload.starts_with(b"H14X"))
        {
            return Err(BackendError::Unsupported(
                "LiveDrmBackend rejects clean-room \"H14X\" IR containers; Apple Mach-O HWX firmware is required unless targeting a simulator shim via with_synthetic_h14x_shim(true)",
            ));
        }
        self.ledger
            .record_sram_working_set(image.sram_working_set_bytes)?;

        let mut load_req = DrmAneProgLoad::from_slices(&image.sections, &image.generics);
        load_req.validate_request()?;
        ioctl_raw(
            self.accel_fd.as_raw_fd(),
            DRM_IOCTL_ANE_PROG_LOAD,
            &mut load_req,
        )
        .map_err(|err| BackendError::KernelErrno(err.raw_os_error().unwrap_or(EIO)))?;

        let mut proc_req = DrmAneProcCreate::new(load_req.prog_id_out);
        ioctl_raw(
            self.accel_fd.as_raw_fd(),
            DRM_IOCTL_ANE_PROC_CREATE,
            &mut proc_req,
        )
        .map_err(|err| BackendError::KernelErrno(err.raw_os_error().unwrap_or(EIO)))?;

        let handle = ProgramHandle {
            prog_id: load_req.prog_id_out,
            proc_id: proc_req.proc_id_out,
            generation: 1,
        };
        let mut progs = self.programs.write().unwrap_or_else(|e| e.into_inner());
        progs.insert((handle.prog_id, handle.proc_id), image.clone());
        Ok(handle)
    }

    fn unload_program(&self, program: ProgramHandle) -> Result<(), BackendError> {
        let removed = {
            let mut progs = self.programs.write().unwrap_or_else(|e| e.into_inner());
            progs.remove(&(program.prog_id, program.proc_id))
        };
        if removed.is_none() {
            return Err(BackendError::UnknownProgram {
                prog_id: program.prog_id,
                proc_id: program.proc_id,
            });
        }
        Ok(())
    }

    fn exec(&self, req: &ExecRequest) -> Result<ExecOutcome, BackendError> {
        req.validate()?;
        self.ledger
            .record_sram_working_set(req.sram_working_set_bytes)?;
        let mut cmd = req.to_drm_ane_exec();
        let start = Instant::now();
        ioctl_raw(self.accel_fd.as_raw_fd(), DRM_IOCTL_ANE_EXEC, &mut cmd)
            .map_err(|err| BackendError::KernelErrno(err.raw_os_error().unwrap_or(EIO)))?;
        let bytes_touched = req.io.iter().map(|entry| entry.size).sum();
        Ok(ExecOutcome {
            exec_duration: start.elapsed(),
            bytes_touched,
        })
    }

    fn reload_program(
        &self,
        program: ProgramHandle,
        generation: u64,
    ) -> Result<ProgramHandle, BackendError> {
        let image = {
            let progs = self.programs.read().unwrap_or_else(|e| e.into_inner());
            progs
                .get(&(program.prog_id, program.proc_id))
                .cloned()
                .ok_or(BackendError::UnknownProgram {
                    prog_id: program.prog_id,
                    proc_id: program.proc_id,
                })?
        };
        let mut reloaded = self.load_program(&image)?;
        reloaded.generation = generation;
        if (reloaded.prog_id, reloaded.proc_id) != (program.prog_id, program.proc_id) {
            let mut progs = self.programs.write().unwrap_or_else(|e| e.into_inner());
            progs.remove(&(program.prog_id, program.proc_id));
        }
        Ok(reloaded)
    }

    fn memory_snapshot(&self) -> MemorySnapshot {
        self.ledger.snapshot()
    }
}

// ============================================================================
// Offline Loopback / Mock Execution Backend (zero ANE hardware)
// ============================================================================

/// Execution context handed to custom [`LoopbackKernel`] callbacks (e.g., Week-4 StencilANE).
pub struct LoopbackExecContext<'a> {
    req: &'a ExecRequest,
    cmd: DrmAneExec,
    program_label: &'a str,
    program_hwx: &'a [u8],
    io_bos: &'a [Arc<LoopbackBo>],
    backend: &'a LoopbackBackend,
}

impl<'a> LoopbackExecContext<'a> {
    /// Original [`ExecRequest`] dispatched by the E-core worker.
    #[must_use]
    pub const fn request(&self) -> &ExecRequest {
        self.req
    }

    /// Validated `DRM_IOCTL_ANE_EXEC` ABI V2 command struct.
    #[must_use]
    pub const fn drm_cmd(&self) -> DrmAneExec {
        self.cmd
    }

    /// Program label registered during [`Backend::load_program`].
    #[must_use]
    pub const fn program_label(&self) -> &str {
        self.program_label
    }

    /// Raw HWX / Task Descriptor binary bytes registered during [`Backend::load_program`].
    #[must_use]
    pub const fn program_hwx(&self) -> &[u8] {
        self.program_hwx
    }

    /// Number of IO bindings in `drm_ane_exec.io_ptr`.
    #[must_use]
    pub const fn io_count(&self) -> usize {
        self.req.io.len()
    }

    /// Inspect `DrmAneExecIo` entry `index`.
    #[must_use]
    pub fn io_entry(&self, index: usize) -> Option<&DrmAneExecIo> {
        self.req.io.get(index)
    }

    /// Read the exact byte slice (`entry.size`) backing IO binding `index`.
    pub fn read_io(&self, index: usize) -> Result<Vec<u8>, i32> {
        let entry = self.req.io.get(index).ok_or(EINVAL)?;
        let bo = self.io_bos.get(index).ok_or(EINVAL)?;
        let len = usize::try_from(entry.size).map_err(|_| EINVAL)?;
        let data = bo.data.lock().unwrap_or_else(|e| e.into_inner());
        if len > data.len() {
            return Err(EINVAL);
        }
        Ok(data[..len].to_vec())
    }

    /// Write `bytes` into the start of IO binding `index` (must fit within `entry.size`).
    pub fn write_io(&self, index: usize, bytes: &[u8]) -> Result<(), i32> {
        let entry = self.req.io.get(index).ok_or(EINVAL)?;
        let bo = self.io_bos.get(index).ok_or(EINVAL)?;
        let limit = usize::try_from(entry.size).map_err(|_| EINVAL)?;
        if bytes.len() > limit {
            return Err(EINVAL);
        }
        let mut data = bo.data.lock().unwrap_or_else(|e| e.into_inner());
        if bytes.len() > data.len() {
            return Err(EINVAL);
        }
        data[..bytes.len()].copy_from_slice(bytes);
        Ok(())
    }

    /// Read arbitrary bytes from any allocated loopback BO handle (e.g., weight sections).
    pub fn read_bo(&self, bo_handle: u32, offset: usize, len: usize) -> Result<Vec<u8>, i32> {
        let bo = self.backend.lookup_bo(bo_handle).map_err(|_| EINVAL)?;
        let data = bo.data.lock().unwrap_or_else(|e| e.into_inner());
        let end = offset.checked_add(len).ok_or(EINVAL)?;
        if end > data.len() {
            return Err(EINVAL);
        }
        Ok(data[offset..end].to_vec())
    }

    /// Write arbitrary bytes into any allocated loopback BO handle.
    pub fn write_bo(&self, bo_handle: u32, offset: usize, bytes: &[u8]) -> Result<(), i32> {
        let bo = self.backend.lookup_bo(bo_handle).map_err(|_| EINVAL)?;
        let mut data = bo.data.lock().unwrap_or_else(|e| e.into_inner());
        let end = offset.checked_add(bytes.len()).ok_or(EINVAL)?;
        if end > data.len() {
            return Err(EINVAL);
        }
        data[offset..end].copy_from_slice(bytes);
        Ok(())
    }
}

/// Pluggable kernel callback for [`LoopbackBackend`].
pub type LoopbackKernel =
    dyn Fn(&LoopbackExecContext<'_>) -> Result<(), i32> + Send + Sync + 'static;

/// Optional hook invoked right before kernel execution (useful for concurrency barrier tests).
pub type ExecProbeHook = dyn Fn(&ExecRequest) + Send + Sync + 'static;

/// Default execution mode when no per-program kernel override is registered.
#[derive(Clone)]
pub enum LoopbackMode {
    /// Copy `io[0]` into `io[last]` (when `io.len() >= 2`; no-op on single in-place buffer).
    CopyFirstToLast,
    /// Transform every byte of `io[0]` by `byte ^ key` and write into `io[last]`.
    XorTransform(u8),
    /// Invoke a caller-supplied [`LoopbackKernel`] (e.g., compiled H14G HWX/IR evaluator).
    Custom(Arc<LoopbackKernel>),
}

impl fmt::Debug for LoopbackMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CopyFirstToLast => f.write_str("CopyFirstToLast"),
            Self::XorTransform(k) => f.debug_tuple("XorTransform").field(k).finish(),
            Self::Custom(_) => f.write_str("Custom(<kernel>)"),
        }
    }
}

/// Deterministic fault injection step queued on [`LoopbackBackend`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaultStep {
    /// Let this `exec` attempt succeed normally.
    Pass,
    /// Fail this `exec` attempt with raw positive Linux `errno` (e.g., `ENODEV = 19`, `EIO = 5`).
    ExecErrno(i32),
    /// Inject a per-attempt execution delay before running the kernel.
    Delay(Duration),
}

/// Configuration for [`LoopbackBackend`].
#[derive(Clone)]
pub struct LoopbackConfig {
    pub memory_policy: MemoryPolicy,
    pub simulated_latency: Duration,
    pub mode: LoopbackMode,
    /// Require program handles to have been registered via `load_program` (default `true`).
    pub require_loaded_program: bool,
}

impl Default for LoopbackConfig {
    fn default() -> Self {
        Self {
            memory_policy: MemoryPolicy::default(),
            simulated_latency: Duration::ZERO,
            mode: LoopbackMode::CopyFirstToLast,
            require_loaded_program: true,
        }
    }
}

impl fmt::Debug for LoopbackConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoopbackConfig")
            .field("memory_policy", &self.memory_policy)
            .field("simulated_latency", &self.simulated_latency)
            .field("mode", &self.mode)
            .field("require_loaded_program", &self.require_loaded_program)
            .finish()
    }
}

/// Recorded execution trace entry from [`LoopbackBackend`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopbackExecTrace {
    pub slot: SlotId,
    pub submission_id: u64,
    pub prog_id: u32,
    pub proc_id: u32,
    pub io_count: usize,
    pub sram_working_set_bytes: usize,
    pub worker_thread_name: String,
}

struct LoopbackBo {
    handle: BufferHandle,
    data: Mutex<Vec<u8>>,
    sync_count: AtomicU64,
}

struct StoredProgram {
    image: ProgramImage,
}

/// Zero-hardware, thread-safe offline loopback execution backend for Apple M2 H14G.
///
/// Uses per-BO `Mutex<Vec<u8>>` locks behind a short-lived registry `RwLock` so that
/// P-core staging on `Slot1` never contends with a blocking `exec` on `Slot0`.
pub struct LoopbackBackend {
    config: LoopbackConfig,
    ledger: MemoryLedger,
    next_bo_handle: AtomicU32,
    next_prog_id: AtomicU32,
    next_proc_id: AtomicU32,
    bos: RwLock<HashMap<u32, Arc<LoopbackBo>>>,
    programs: RwLock<HashMap<(u32, u32), Arc<StoredProgram>>>,
    program_kernels: RwLock<HashMap<u32, Arc<LoopbackKernel>>>,
    exec_faults: Mutex<VecDeque<FaultStep>>,
    reload_faults: Mutex<VecDeque<Option<i32>>>,
    sync_faults: Mutex<VecDeque<Option<i32>>>,
    on_exec_hook: RwLock<Option<Arc<ExecProbeHook>>>,
    exec_trace: Mutex<Vec<LoopbackExecTrace>>,
    reload_trace: Mutex<Vec<(ProgramHandle, ProgramHandle)>>,
    sync_trace: Mutex<Vec<(u32, u64)>>,
}

impl fmt::Debug for LoopbackBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoopbackBackend")
            .field("config", &self.config)
            .field("memory", &self.ledger.snapshot())
            .finish()
    }
}

impl LoopbackBackend {
    /// Construct a new offline loopback backend with `config`.
    #[must_use]
    pub fn new(config: LoopbackConfig) -> Self {
        Self {
            ledger: MemoryLedger::new(config.memory_policy),
            config,
            next_bo_handle: AtomicU32::new(1),
            next_prog_id: AtomicU32::new(1),
            next_proc_id: AtomicU32::new(100),
            bos: RwLock::new(HashMap::new()),
            programs: RwLock::new(HashMap::new()),
            program_kernels: RwLock::new(HashMap::new()),
            exec_faults: Mutex::new(VecDeque::new()),
            reload_faults: Mutex::new(VecDeque::new()),
            sync_faults: Mutex::new(VecDeque::new()),
            on_exec_hook: RwLock::new(None),
            exec_trace: Mutex::new(Vec::new()),
            reload_trace: Mutex::new(Vec::new()),
            sync_trace: Mutex::new(Vec::new()),
        }
    }

    /// Construct a loopback backend using a custom [`LoopbackKernel`] callback.
    #[must_use]
    pub fn with_custom_kernel<F>(kernel: F) -> Self
    where
        F: Fn(&LoopbackExecContext<'_>) -> Result<(), i32> + Send + Sync + 'static,
    {
        Self::new(LoopbackConfig {
            mode: LoopbackMode::Custom(Arc::new(kernel)),
            ..LoopbackConfig::default()
        })
    }

    /// Register a kernel override for a specific `prog_id` (survives `reload_program`).
    pub fn register_program_kernel<F>(&self, prog_id: u32, kernel: F)
    where
        F: Fn(&LoopbackExecContext<'_>) -> Result<(), i32> + Send + Sync + 'static,
    {
        let mut map = self
            .program_kernels
            .write()
            .unwrap_or_else(|e| e.into_inner());
        map.insert(prog_id, Arc::new(kernel));
    }

    /// Queue deterministic [`FaultStep`] outcomes consumed on successive `exec` calls.
    pub fn enqueue_exec_faults(&self, steps: impl IntoIterator<Item = FaultStep>) {
        let mut q = self.exec_faults.lock().unwrap_or_else(|e| e.into_inner());
        q.extend(steps);
    }

    /// Queue deterministic `reload_program` outcomes (`Some(errno)` fails, `None` succeeds).
    pub fn enqueue_reload_faults(&self, steps: impl IntoIterator<Item = Option<i32>>) {
        let mut q = self.reload_faults.lock().unwrap_or_else(|e| e.into_inner());
        q.extend(steps);
    }

    /// Queue deterministic `dma_buf_sync` outcomes (`Some(errno)` fails, `None` succeeds).
    pub fn enqueue_sync_faults(&self, steps: impl IntoIterator<Item = Option<i32>>) {
        let mut q = self.sync_faults.lock().unwrap_or_else(|e| e.into_inner());
        q.extend(steps);
    }

    /// Install an optional hook executed inside `Backend::exec` on the E-core worker thread.
    pub fn set_on_exec_hook(&self, hook: Option<Arc<ExecProbeHook>>) {
        let mut guard = self.on_exec_hook.write().unwrap_or_else(|e| e.into_inner());
        *guard = hook;
    }

    /// Snapshot all completed execution traces recorded so far.
    #[must_use]
    pub fn exec_log(&self) -> Vec<LoopbackExecTrace> {
        self.exec_trace
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Snapshot all `(old_handle, new_handle)` reload pairs recorded so far.
    #[must_use]
    pub fn reload_log(&self) -> Vec<(ProgramHandle, ProgramHandle)> {
        self.reload_trace
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Snapshot all `(bo_handle, dma_buf_sync_flags)` calls recorded so far.
    #[must_use]
    pub fn dma_buf_sync_log(&self) -> Vec<(u32, u64)> {
        self.sync_trace
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Query how many `DMA_BUF_IOCTL_SYNC` calls were issued on `bo_handle`.
    #[must_use]
    pub fn bo_sync_count(&self, bo_handle: u32) -> u64 {
        self.lookup_bo(bo_handle)
            .map(|bo| bo.sync_count.load(Ordering::Acquire))
            .unwrap_or(0)
    }

    fn lookup_bo(&self, bo_handle: u32) -> Result<Arc<LoopbackBo>, BackendError> {
        let map = self.bos.read().unwrap_or_else(|e| e.into_inner());
        map.get(&bo_handle)
            .cloned()
            .ok_or(BackendError::UnknownBuffer(bo_handle))
    }

    fn run_default_mode(
        &self,
        ctx: &LoopbackExecContext<'_>,
        mode: &LoopbackMode,
    ) -> Result<(), i32> {
        match mode {
            LoopbackMode::CopyFirstToLast => {
                if ctx.io_count() >= 2 {
                    let src = ctx.read_io(0)?;
                    let dst_len = ctx.io_entry(ctx.io_count() - 1).ok_or(EINVAL)?.size as usize;
                    let n = src.len().min(dst_len);
                    ctx.write_io(ctx.io_count() - 1, &src[..n])?;
                }
                Ok(())
            }
            LoopbackMode::XorTransform(key) => {
                if ctx.io_count() >= 2 {
                    let mut buf = ctx.read_io(0)?;
                    for byte in &mut buf {
                        *byte ^= *key;
                    }
                    let dst_len = ctx.io_entry(ctx.io_count() - 1).ok_or(EINVAL)?.size as usize;
                    let n = buf.len().min(dst_len);
                    ctx.write_io(ctx.io_count() - 1, &buf[..n])?;
                } else if ctx.io_count() == 1 {
                    let mut buf = ctx.read_io(0)?;
                    for byte in &mut buf {
                        *byte ^= *key;
                    }
                    ctx.write_io(0, &buf)?;
                }
                Ok(())
            }
            LoopbackMode::Custom(kernel) => kernel(ctx),
        }
    }
}

impl Default for LoopbackBackend {
    fn default() -> Self {
        Self::new(LoopbackConfig::default())
    }
}

impl Backend for LoopbackBackend {
    fn name(&self) -> &'static str {
        "loopback-h14"
    }

    fn allocate_bo(&self, spec: BufferSpec) -> Result<BufferHandle, BackendError> {
        let aligned =
            self.ledger
                .reserve(spec.kind, spec.logical_size, spec.strict_page_aligned)?;
        let cap = usize::try_from(aligned).map_err(|_| {
            self.ledger.release(spec.kind, aligned);
            BackendError::KernelErrno(12) // ENOMEM
        })?;

        let bo_handle = self.next_bo_handle.fetch_add(1, Ordering::Relaxed);
        let mmap_offset = u64::from(bo_handle) << 32;
        let handle = BufferHandle {
            bo_handle,
            kind: spec.kind,
            logical_size: spec.logical_size,
            aligned_size: aligned,
            mmap_offset,
        };
        let bo = Arc::new(LoopbackBo {
            handle,
            data: Mutex::new(vec![0u8; cap]),
            sync_count: AtomicU64::new(0),
        });
        let mut map = self.bos.write().unwrap_or_else(|e| e.into_inner());
        map.insert(bo_handle, bo);
        Ok(handle)
    }

    fn free_bo(&self, handle: BufferHandle) -> Result<(), BackendError> {
        let removed = {
            let mut map = self.bos.write().unwrap_or_else(|e| e.into_inner());
            map.remove(&handle.bo_handle)
        };
        let Some(bo) = removed else {
            return Err(BackendError::UnknownBuffer(handle.bo_handle));
        };
        self.ledger.release(bo.handle.kind, bo.handle.aligned_size);
        Ok(())
    }

    fn dma_buf_sync(&self, handle: BufferHandle, flags: u64) -> Result<(), BackendError> {
        DmaBufSync::new(flags).validate()?;
        if let Some(Some(errno)) = self
            .sync_faults
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop_front()
        {
            return Err(BackendError::KernelErrno(errno));
        }
        let bo = self.lookup_bo(handle.bo_handle)?;
        bo.sync_count.fetch_add(1, Ordering::AcqRel);
        let mut trace = self.sync_trace.lock().unwrap_or_else(|e| e.into_inner());
        trace.push((handle.bo_handle, flags));
        Ok(())
    }

    fn write_bo(
        &self,
        handle: BufferHandle,
        offset: usize,
        data: &[u8],
    ) -> Result<(), BackendError> {
        let bo = self.lookup_bo(handle.bo_handle)?;
        let mut buf = bo.data.lock().unwrap_or_else(|e| e.into_inner());
        let cap = buf.len();
        let end = offset
            .checked_add(data.len())
            .ok_or(BackendError::OutOfBounds {
                handle: handle.bo_handle,
                offset,
                len: data.len(),
                capacity: cap,
            })?;
        if end > cap {
            return Err(BackendError::OutOfBounds {
                handle: handle.bo_handle,
                offset,
                len: data.len(),
                capacity: cap,
            });
        }
        buf[offset..end].copy_from_slice(data);
        Ok(())
    }

    fn read_bo(
        &self,
        handle: BufferHandle,
        offset: usize,
        out: &mut [u8],
    ) -> Result<(), BackendError> {
        let bo = self.lookup_bo(handle.bo_handle)?;
        let buf = bo.data.lock().unwrap_or_else(|e| e.into_inner());
        let cap = buf.len();
        let end = offset
            .checked_add(out.len())
            .ok_or(BackendError::OutOfBounds {
                handle: handle.bo_handle,
                offset,
                len: out.len(),
                capacity: cap,
            })?;
        if end > cap {
            return Err(BackendError::OutOfBounds {
                handle: handle.bo_handle,
                offset,
                len: out.len(),
                capacity: cap,
            });
        }
        out.copy_from_slice(&buf[offset..end]);
        Ok(())
    }

    fn load_program(&self, image: &ProgramImage) -> Result<ProgramHandle, BackendError> {
        image.validate()?;
        self.ledger
            .record_sram_working_set(image.sram_working_set_bytes)?;

        // Verify referenced section BO handles exist in the loopback registry.
        {
            let map = self.bos.read().unwrap_or_else(|e| e.into_inner());
            for sec in &image.sections {
                if !map.contains_key(&sec.bo_handle) {
                    return Err(BackendError::UnknownBuffer(sec.bo_handle));
                }
            }
            for bind in &image.generics {
                if !map.contains_key(&bind.bo_handle) {
                    return Err(BackendError::UnknownBuffer(bind.bo_handle));
                }
            }
        }

        let prog_id = self.next_prog_id.fetch_add(1, Ordering::Relaxed);
        let proc_id = self.next_proc_id.fetch_add(1, Ordering::Relaxed);
        let handle = ProgramHandle {
            prog_id,
            proc_id,
            generation: 1,
        };
        let mut progs = self.programs.write().unwrap_or_else(|e| e.into_inner());
        progs.insert(
            (prog_id, proc_id),
            Arc::new(StoredProgram {
                image: image.clone(),
            }),
        );
        Ok(handle)
    }

    fn unload_program(&self, program: ProgramHandle) -> Result<(), BackendError> {
        let mut progs = self.programs.write().unwrap_or_else(|e| e.into_inner());
        progs.remove(&(program.prog_id, program.proc_id));
        Ok(())
    }

    fn exec(&self, req: &ExecRequest) -> Result<ExecOutcome, BackendError> {
        req.validate()?;
        self.ledger
            .record_sram_working_set(req.sram_working_set_bytes)?;
        let cmd = req.to_drm_ane_exec();

        let stored_prog = {
            let progs = self.programs.read().unwrap_or_else(|e| e.into_inner());
            progs.get(&(req.program.prog_id, req.program.proc_id)).cloned()
        };
        if self.config.require_loaded_program && stored_prog.is_none() {
            return Err(BackendError::UnknownProgram {
                prog_id: req.program.prog_id,
                proc_id: req.program.proc_id,
            });
        }

        // Snapshot Arc<LoopbackBo> refs briefly, then drop the registry RwLock so
        // the opposite PingPong slot can allocate/stage/write concurrently!
        let io_bos: Vec<Arc<LoopbackBo>> = {
            let map = self.bos.read().unwrap_or_else(|e| e.into_inner());
            let mut resolved = Vec::with_capacity(req.io.len());
            for entry in &req.io {
                let bo = map
                    .get(&entry.bo_handle)
                    .cloned()
                    .ok_or(BackendError::UnknownBuffer(entry.bo_handle))?;
                resolved.push(bo);
            }
            resolved
        };

        let start = Instant::now();
        if !self.config.simulated_latency.is_zero() {
            thread::sleep(self.config.simulated_latency);
        }

        if let Some(hook) = self
            .on_exec_hook
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
        {
            hook(req);
        }

        let step = {
            let mut q = self.exec_faults.lock().unwrap_or_else(|e| e.into_inner());
            q.pop_front()
        };
        match step {
            Some(FaultStep::ExecErrno(errno)) => return Err(BackendError::KernelErrno(errno)),
            Some(FaultStep::Delay(dur)) => thread::sleep(dur),
            Some(FaultStep::Pass) | None => {}
        }

        let (label, hwx): (&str, &[u8]) = match stored_prog.as_deref() {
            Some(prog) => (&prog.image.label, &prog.image.hwx_payload),
            None => ("unregistered", &[]),
        };
        let ctx = LoopbackExecContext {
            req,
            cmd,
            program_label: label,
            program_hwx: hwx,
            io_bos: &io_bos,
            backend: self,
        };

        let prog_kernel = {
            let kernels = self
                .program_kernels
                .read()
                .unwrap_or_else(|e| e.into_inner());
            kernels.get(&req.program.prog_id).cloned()
        };
        let run_res = match prog_kernel {
            Some(kernel) => kernel(&ctx),
            None => self.run_default_mode(&ctx, &self.config.mode),
        };
        run_res.map_err(BackendError::KernelErrno)?;

        let bytes_touched = req.io.iter().map(|entry| entry.size).sum();
        let worker_thread_name = thread::current()
            .name()
            .unwrap_or("unnamed")
            .to_string();
        {
            let mut trace = self.exec_trace.lock().unwrap_or_else(|e| e.into_inner());
            trace.push(LoopbackExecTrace {
                slot: req.slot,
                submission_id: req.submission_id,
                prog_id: req.program.prog_id,
                proc_id: req.program.proc_id,
                io_count: req.io.len(),
                sram_working_set_bytes: req.sram_working_set_bytes,
                worker_thread_name,
            });
        }

        Ok(ExecOutcome {
            exec_duration: start.elapsed(),
            bytes_touched,
        })
    }

    fn reload_program(
        &self,
        program: ProgramHandle,
        generation: u64,
    ) -> Result<ProgramHandle, BackendError> {
        let injected = {
            let mut q = self.reload_faults.lock().unwrap_or_else(|e| e.into_inner());
            q.pop_front()
        };
        if let Some(Some(errno)) = injected {
            return Err(BackendError::KernelErrno(errno));
        }

        let old_image = {
            let progs = self.programs.read().unwrap_or_else(|e| e.into_inner());
            progs
                .get(&(program.prog_id, program.proc_id))
                .map(|stored| stored.image.clone())
        };
        let new_prog_id = self.next_prog_id.fetch_add(1, Ordering::Relaxed);
        let new_proc_id = self.next_proc_id.fetch_add(1, Ordering::Relaxed);
        let reloaded = ProgramHandle {
            prog_id: new_prog_id,
            proc_id: new_proc_id,
            generation,
        };

        if let Some(image) = old_image {
            let mut progs = self.programs.write().unwrap_or_else(|e| e.into_inner());
            progs.insert(
                (reloaded.prog_id, reloaded.proc_id),
                Arc::new(StoredProgram { image }),
            );
        }
        // Carry over any per-program custom kernel to the newly reloaded prog_id.
        {
            let mut kernels = self
                .program_kernels
                .write()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(kernel) = kernels.get(&program.prog_id).cloned() {
                kernels.insert(reloaded.prog_id, kernel);
            }
        }
        {
            let mut trace = self.reload_trace.lock().unwrap_or_else(|e| e.into_inner());
            trace.push((program, reloaded));
        }
        Ok(reloaded)
    }

    fn memory_snapshot(&self) -> MemorySnapshot {
        self.ledger.snapshot()
    }
}
