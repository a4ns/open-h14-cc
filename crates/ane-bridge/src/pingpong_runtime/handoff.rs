//! Exact Linux `dma-buf` / `sync_file` UAPI, per-slot handoff state machine,
//! and strict `0% gpu_mem_limit_pct` memory ledger for Apple M2 (`T8112` / H14G).
//!
//! # Key Hardware & Driver Invariants
//!
//! 1. **Zero AGX GPU VRAM (`0% gpu_mem_limit_pct`):**
//!    All ANE buffers use `DRM_IOCTL_ANE_BO_INIT` (counted only against
//!    `bo_total_max_mb`) or host `memfd` + `/dev/udmabuf` (`10:258`) staging.
//!    Any attempt to allocate [`BufferKind::AgxGpuVram`] is rejected with
//!    [`MemoryPolicyError::AgxVramForbidden`].
//! 2. **Explicit `DMA_BUF_IOCTL_SYNC` Coherency Brackets:**
//!    Because `apple,t8112-ane` lacks `dma-coherent`, CPU/AMX writes MUST be
//!    bracketed with `DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE` ..
//!    `DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE` before submitting to the E-core
//!    worker, and CPU/AMX readback MUST be bracketed with `DMA_BUF_SYNC_START |
//!    DMA_BUF_SYNC_READ` .. `DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ`.
//! 3. **Userspace `sync_file` Bridge for Synchronous `DRM_IOCTL_ANE_EXEC`:**
//!    `ane_t6021.ko` exposes no native `dma_fence` / `drm_syncobj`. Incoming
//!    Vulkan/AGX fences are waited via [`SyncFence`] (`poll(POLLIN)` on Linux
//!    `sync_file` fds or lock-free-status [`SoftwareSyncFence`]), and completion
//!    signaling produces a signaled [`SyncFence`] matching `linux/sync_file.h`
//!    semantics (`0 = active`, `1 = signaled`, `< 0 = -errno`).

use core::ffi::{c_int, c_short, c_ulong};
use core::fmt;
use core::mem::{align_of, offset_of, size_of};
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::{Duration, Instant};

use ane_abi::{
    DMA_BUF_BASE, DMA_BUF_IOCTL_SYNC, DMA_BUF_SYNC_END, DMA_BUF_SYNC_READ, DMA_BUF_SYNC_RW,
    DMA_BUF_SYNC_START, DMA_BUF_SYNC_VALID_FLAGS_MASK, DMA_BUF_SYNC_WRITE, DmaBufSync,
    H14_SAFE_BO_TOTAL_MAX_MB, H14_SAFE_SRAM_CAP_BYTES, H14_SRAM_BYTES, IoctlReq, M2_PAGE_SIZE, iow,
    iowr,
};

use crate::SlotId;

const EINTR: i32 = 4;
const EIO: i32 = 5;
const POLLIN: c_short = 0x0001;
const POLLERR: c_short = 0x0008;
const POLLNVAL: c_short = 0x0020;

/// Linux `sync_file.h` ioctl magic byte (`'>'` = `0x3e`).
pub const SYNC_IOC_MAGIC: u8 = b'>';

/// `DMA_BUF_IOCTL_EXPORT_SYNC_FILE` (`0xc008_6202` on ARM64 Linux 7.3).
pub const DMA_BUF_IOCTL_EXPORT_SYNC_FILE: IoctlReq =
    iowr::<DmaBufExportSyncFile>(DMA_BUF_BASE, 0x02);

/// `DMA_BUF_IOCTL_IMPORT_SYNC_FILE` (`0x4008_6203` on ARM64 Linux 7.3).
pub const DMA_BUF_IOCTL_IMPORT_SYNC_FILE: IoctlReq =
    iow::<DmaBufImportSyncFile>(DMA_BUF_BASE, 0x03);

/// `SYNC_IOC_MERGE` (`0xc030_3e03` on ARM64 Linux 7.3).
pub const SYNC_IOC_MERGE: IoctlReq = iowr::<SyncMergeData>(SYNC_IOC_MAGIC, 3);

/// `SYNC_IOC_FILE_INFO` (`0xc038_3e04` on ARM64 Linux 7.3).
pub const SYNC_IOC_FILE_INFO: IoctlReq = iowr::<SyncFileInfo>(SYNC_IOC_MAGIC, 4);

/// `SYNC_IOC_SET_DEADLINE` (`0x4010_3e05` on ARM64 Linux 7.3).
pub const SYNC_IOC_SET_DEADLINE: IoctlReq = iow::<SyncSetDeadline>(SYNC_IOC_MAGIC, 5);

#[repr(C)]
#[derive(Clone, Copy)]
struct PollFd {
    fd: c_int,
    events: c_short,
    revents: c_short,
}

unsafe extern "C" {
    fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
    fn poll(fds: *mut PollFd, nfds: c_ulong, timeout: c_int) -> c_int;
}

// ============================================================================
// Exact Linux 7.3 ARM64 `dma-buf.h` & `sync_file.h` UAPI structs
// ============================================================================

/// Exact `#[repr(C)]` match for `struct dma_buf_export_sync_file` (`8 B`, align `4`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DmaBufExportSyncFile {
    pub flags: u32,
    pub fd: i32,
}

impl DmaBufExportSyncFile {
    /// Construct a `DMA_BUF_IOCTL_EXPORT_SYNC_FILE` request with `DMA_BUF_SYNC_{READ,WRITE,RW}`.
    #[must_use]
    pub const fn new(flags: u32) -> Self {
        Self { flags, fd: -1 }
    }

    /// Validate that `flags` is a non-zero subset of `DMA_BUF_SYNC_RW`.
    pub const fn validate(&self) -> Result<(), HandoffError> {
        let rw = DMA_BUF_SYNC_RW as u32;
        if self.flags == 0 || (self.flags & !rw) != 0 {
            return Err(HandoffError::InvalidSyncFlags(self.flags as u64));
        }
        Ok(())
    }
}

/// Exact `#[repr(C)]` match for `struct dma_buf_import_sync_file` (`8 B`, align `4`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DmaBufImportSyncFile {
    pub flags: u32,
    pub fd: i32,
}

impl DmaBufImportSyncFile {
    /// Construct a `DMA_BUF_IOCTL_IMPORT_SYNC_FILE` request.
    #[must_use]
    pub const fn new(flags: u32, fd: RawFd) -> Self {
        Self { flags, fd }
    }

    /// Validate read/write flags and non-negative sync_file fd.
    pub const fn validate(&self) -> Result<(), HandoffError> {
        let rw = DMA_BUF_SYNC_RW as u32;
        if self.flags == 0 || (self.flags & !rw) != 0 {
            return Err(HandoffError::InvalidSyncFlags(self.flags as u64));
        }
        if self.fd < 0 {
            return Err(HandoffError::InvalidSyncFlags(self.flags as u64));
        }
        Ok(())
    }
}

/// Exact `#[repr(C)]` match for `struct sync_merge_data` (`48 B`, align `4`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SyncMergeData {
    pub name: [u8; 32],
    pub fd2: i32,
    pub fence: i32,
    pub flags: u32,
    pub pad: u32,
}

impl SyncMergeData {
    /// Construct a zero-padded `SYNC_IOC_MERGE` request with a NUL-terminated label.
    #[must_use]
    pub fn new(name: &str, fd2: RawFd) -> Self {
        let mut buf = [0u8; 32];
        let bytes = name.as_bytes();
        let copy_len = bytes.len().min(31);
        buf[..copy_len].copy_from_slice(&bytes[..copy_len]);
        Self {
            name: buf,
            fd2,
            fence: -1,
            flags: 0,
            pad: 0,
        }
    }
}

/// Exact `#[repr(C)]` match for `struct sync_fence_info` (`80 B`, align `8`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SyncFenceInfo {
    pub obj_name: [u8; 32],
    pub driver_name: [u8; 32],
    pub status: i32,
    pub flags: u32,
    pub timestamp_ns: u64,
}

/// Exact `#[repr(C)]` match for `struct sync_file_info` (`56 B`, align `8`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SyncFileInfo {
    pub name: [u8; 32],
    pub status: i32,
    pub flags: u32,
    pub num_fences: u32,
    pub pad: u32,
    pub sync_fence_info: u64,
}

/// Exact `#[repr(C)]` match for `struct sync_set_deadline` (`16 B`, align `8`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SyncSetDeadline {
    pub deadline_ns: u64,
    pub pad: u64,
}

impl SyncSetDeadline {
    /// Construct a zero-padded `SYNC_IOC_SET_DEADLINE` request (`CLOCK_MONOTONIC` ns).
    #[must_use]
    pub const fn new(deadline_ns: u64) -> Self {
        Self {
            deadline_ns,
            pad: 0,
        }
    }
}

const _: () = {
    assert!(size_of::<DmaBufExportSyncFile>() == 8 && align_of::<DmaBufExportSyncFile>() == 4);
    assert!(size_of::<DmaBufImportSyncFile>() == 8 && align_of::<DmaBufImportSyncFile>() == 4);
    assert!(size_of::<SyncMergeData>() == 48 && align_of::<SyncMergeData>() == 4);
    assert!(size_of::<SyncFenceInfo>() == 80 && align_of::<SyncFenceInfo>() == 8);
    assert!(size_of::<SyncFileInfo>() == 56 && align_of::<SyncFileInfo>() == 8);
    assert!(size_of::<SyncSetDeadline>() == 16 && align_of::<SyncSetDeadline>() == 8);
    assert!(size_of::<PollFd>() == 8 && align_of::<PollFd>() == 4);

    assert!(offset_of!(DmaBufExportSyncFile, fd) == 4);
    assert!(offset_of!(DmaBufImportSyncFile, fd) == 4);
    assert!(offset_of!(SyncMergeData, fd2) == 32);
    assert!(offset_of!(SyncMergeData, fence) == 36);
    assert!(offset_of!(SyncMergeData, pad) == 44);
    assert!(offset_of!(SyncFenceInfo, driver_name) == 32);
    assert!(offset_of!(SyncFenceInfo, status) == 64);
    assert!(offset_of!(SyncFenceInfo, timestamp_ns) == 72);
    assert!(offset_of!(SyncFileInfo, status) == 32);
    assert!(offset_of!(SyncFileInfo, num_fences) == 40);
    assert!(offset_of!(SyncFileInfo, sync_fence_info) == 48);
    assert!(offset_of!(SyncSetDeadline, pad) == 8);

    assert!(DMA_BUF_IOCTL_EXPORT_SYNC_FILE == 0xc008_6202);
    assert!(DMA_BUF_IOCTL_IMPORT_SYNC_FILE == 0x4008_6203);
    assert!(SYNC_IOC_MERGE == 0xc030_3e03);
    assert!(SYNC_IOC_FILE_INFO == 0xc038_3e04);
    assert!(SYNC_IOC_SET_DEADLINE == 0x4010_3e05);
};

// ============================================================================
// Safe kernel ioctl wrappers for live `dma-buf` and `sync_file` fds
// ============================================================================

fn ioctl_mut<T>(fd: RawFd, req: IoctlReq, arg: &mut T) -> io::Result<()> {
    // SAFETY: Caller provides a valid open Linux fd and a properly aligned
    // `#[repr(C)]` UAPI struct matching `req`.
    let rc = unsafe { ioctl(fd, req, arg as *mut T) };
    if rc < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

/// Issue `DMA_BUF_IOCTL_SYNC` on a caller-owned `dma-buf` fd after strict flag validation.
pub fn dma_buf_sync_fd(dmabuf_fd: RawFd, flags: u64) -> io::Result<()> {
    let mut sync = DmaBufSync::new(flags);
    sync.validate()
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidInput, err.to_string()))?;
    ioctl_mut(dmabuf_fd, DMA_BUF_IOCTL_SYNC, &mut sync)
}

/// Export a snapshot `sync_file` from a caller-owned `dma-buf` fd via
/// `DMA_BUF_IOCTL_EXPORT_SYNC_FILE`.
pub fn dma_buf_export_sync_file(dmabuf_fd: RawFd, flags: u32) -> io::Result<KernelSyncFile> {
    let mut req = DmaBufExportSyncFile::new(flags);
    req.validate()
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidInput, err.to_string()))?;
    ioctl_mut(dmabuf_fd, DMA_BUF_IOCTL_EXPORT_SYNC_FILE, &mut req)?;
    if req.fd < 0 {
        return Err(io::Error::other(
            "DMA_BUF_IOCTL_EXPORT_SYNC_FILE returned negative fd",
        ));
    }
    // SAFETY: Kernel returned a fresh owned sync_file descriptor in `req.fd`.
    let owned = unsafe { OwnedFd::from_raw_fd(req.fd) };
    Ok(KernelSyncFile::from_owned_fd(owned))
}

/// Import a `sync_file` fence into a caller-owned `dma-buf` fd via
/// `DMA_BUF_IOCTL_IMPORT_SYNC_FILE`.
pub fn dma_buf_import_sync_file(
    dmabuf_fd: RawFd,
    flags: u32,
    sync_file: &KernelSyncFile,
) -> io::Result<()> {
    let mut req = DmaBufImportSyncFile::new(flags, sync_file.as_raw_fd());
    req.validate()
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidInput, err.to_string()))?;
    ioctl_mut(dmabuf_fd, DMA_BUF_IOCTL_IMPORT_SYNC_FILE, &mut req)
}

// ============================================================================
// SyncFence abstraction (`SoftwareSyncFence` + live `KernelSyncFile`)
// ============================================================================

/// Linux `sync_file` / `dma_fence` status (`0` active, `1` signaled, `< 0` error).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FenceStatus {
    /// Fence is still unsignaled (`status == 0`).
    Active,
    /// Fence completed cleanly (`status == 1`).
    Signaled,
    /// Fence completed with a negative Linux `-errno` error (`status < 0`).
    Error(i32),
}

impl FenceStatus {
    /// Decode raw Linux `sync_file_info.status` into [`FenceStatus`].
    #[must_use]
    pub const fn from_raw(raw: i32) -> Self {
        if raw > 0 {
            Self::Signaled
        } else if raw == 0 {
            Self::Active
        } else {
            Self::Error(raw)
        }
    }

    /// Encode back to Linux `sync_file_info.status` convention (`0`, `1`, `< 0`).
    #[must_use]
    pub const fn to_raw(self) -> i32 {
        match self {
            Self::Active => 0,
            Self::Signaled => 1,
            Self::Error(err) => err,
        }
    }

    /// Returns `true` iff the fence is no longer active (`Signaled` or `Error`).
    #[must_use]
    pub const fn is_terminal(self) -> bool {
        !matches!(self, Self::Active)
    }
}

/// Snapshot metadata mirroring `struct sync_file_info`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FenceSnapshot {
    pub name: String,
    pub status: FenceStatus,
    pub num_fences: u32,
    pub deadline_ns: Option<u64>,
    pub signaled_elapsed_ns: Option<u64>,
}

struct SwFenceInner {
    deadline_ns: Option<u64>,
    signaled_elapsed_ns: Option<u64>,
    children: Vec<Arc<SoftwareSyncFence>>,
    parents: Vec<Weak<SoftwareSyncFence>>,
}

/// Zero-dependency in-process `sync_file` / `dma_fence` with exact `SYNC_IOC_MERGE`
/// and negative `-errno` propagation semantics for offline testing and userspace
/// PingPong coordination.
pub struct SoftwareSyncFence {
    name: String,
    created_at: Instant,
    status_raw: AtomicI32,
    inner: Mutex<SwFenceInner>,
    cvar: Condvar,
}

impl fmt::Debug for SoftwareSyncFence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SoftwareSyncFence")
            .field("name", &self.name)
            .field("status", &self.status())
            .finish()
    }
}

impl SoftwareSyncFence {
    /// Create a new unsignaled (`Active`) software sync fence.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Arc<Self> {
        Arc::new(Self {
            name: name.into(),
            created_at: Instant::now(),
            status_raw: AtomicI32::new(FenceStatus::Active.to_raw()),
            inner: Mutex::new(SwFenceInner {
                deadline_ns: None,
                signaled_elapsed_ns: None,
                children: Vec::new(),
                parents: Vec::new(),
            }),
            cvar: Condvar::new(),
        })
    }

    /// Create an already-signaled software sync fence.
    #[must_use]
    pub fn signaled(name: impl Into<String>) -> Arc<Self> {
        let fence = Self::new(name);
        let _ = fence.signal_ok();
        fence
    }

    /// Human-readable fence name (mirrors `sync_file_info.name`).
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Lock-free read of the current [`FenceStatus`].
    #[must_use]
    pub fn status(&self) -> FenceStatus {
        FenceStatus::from_raw(self.status_raw.load(Ordering::Acquire))
    }

    /// Signal the fence cleanly (`Active -> Signaled`) and wake all waiters/merged parents.
    ///
    /// Returns `true` if this call transitioned the fence, `false` if already terminal.
    pub fn signal_ok(&self) -> bool {
        self.transition_terminal(FenceStatus::Signaled)
    }

    /// Signal the fence with an error (`Active -> Error(-errno)`), mirroring `dma_fence_set_error`.
    ///
    /// Positive `errno` values (e.g., `5` for `EIO`, `19` for `ENODEV`) are normalized
    /// to negative Linux status codes (`-5`, `-19`). Passing `0` maps to `-EIO`.
    pub fn signal_error(&self, errno: i32) -> bool {
        let neg = if errno < 0 {
            errno
        } else if errno == 0 {
            -EIO
        } else {
            -errno
        };
        self.transition_terminal(FenceStatus::Error(neg))
    }

    /// Record a `CLOCK_MONOTONIC` deadline hint (mirrors `SYNC_IOC_SET_DEADLINE`).
    pub fn set_deadline_ns(&self, deadline_ns: u64) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.deadline_ns = Some(deadline_ns);
    }

    /// Capture a [`FenceSnapshot`] mirroring `SYNC_IOC_FILE_INFO`.
    #[must_use]
    pub fn snapshot(&self) -> FenceSnapshot {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let num_fences = if guard.children.is_empty() {
            1
        } else {
            guard.children.len() as u32
        };
        FenceSnapshot {
            name: self.name.clone(),
            status: self.status(),
            num_fences,
            deadline_ns: guard.deadline_ns,
            signaled_elapsed_ns: guard.signaled_elapsed_ns,
        }
    }

    /// Block until this fence transitions to `Signaled`, fails with `Error`, or times out.
    pub fn wait(&self, timeout: Option<Duration>) -> Result<(), HandoffError> {
        match self.status() {
            FenceStatus::Signaled => return Ok(()),
            FenceStatus::Error(status) => {
                return Err(HandoffError::FenceSignaledError {
                    name: self.name.clone(),
                    status,
                });
            }
            FenceStatus::Active => {}
        }

        let deadline = timeout.map(|d| Instant::now() + d);
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            match self.status() {
                FenceStatus::Signaled => return Ok(()),
                FenceStatus::Error(status) => {
                    return Err(HandoffError::FenceSignaledError {
                        name: self.name.clone(),
                        status,
                    });
                }
                FenceStatus::Active => match deadline {
                    None => {
                        guard = self.cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
                    }
                    Some(end) => {
                        let now = Instant::now();
                        if now >= end {
                            return Err(HandoffError::FenceTimeout {
                                name: self.name.clone(),
                            });
                        }
                        let (next_guard, _) = self
                            .cvar
                            .wait_timeout(guard, end.saturating_duration_since(now))
                            .unwrap_or_else(|e| e.into_inner());
                        guard = next_guard;
                    }
                },
            }
        }
    }

    /// Merge two software fences with exact Linux `SYNC_IOC_MERGE` semantics:
    ///
    /// - Signals `Signaled` once **both** inputs are `Signaled`.
    /// - Immediately signals `Error(status)` if **either** input signals an error.
    /// - Zero background threads; uses lock-free child status inspection.
    #[must_use]
    pub fn merge(a: &Arc<Self>, b: &Arc<Self>, name: impl Into<String>) -> Arc<Self> {
        let merged = Arc::new(Self {
            name: name.into(),
            created_at: Instant::now(),
            status_raw: AtomicI32::new(FenceStatus::Active.to_raw()),
            inner: Mutex::new(SwFenceInner {
                deadline_ns: None,
                signaled_elapsed_ns: None,
                children: vec![Arc::clone(a), Arc::clone(b)],
                parents: Vec::new(),
            }),
            cvar: Condvar::new(),
        });

        let weak = Arc::downgrade(&merged);
        {
            let mut ga = a.inner.lock().unwrap_or_else(|e| e.into_inner());
            ga.parents.push(Weak::clone(&weak));
        }
        {
            let mut gb = b.inner.lock().unwrap_or_else(|e| e.into_inner());
            gb.parents.push(weak);
        }

        // Re-evaluate immediately after registering parent links to close any race
        // with concurrent child signaling.
        merged.recompute_from_children();
        merged
    }

    fn transition_terminal(&self, target: FenceStatus) -> bool {
        let parents = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if self
                .status_raw
                .compare_exchange(
                    FenceStatus::Active.to_raw(),
                    target.to_raw(),
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_err()
            {
                return false;
            }
            guard.signaled_elapsed_ns = Some(self.created_at.elapsed().as_nanos() as u64);
            self.cvar.notify_all();
            let mut live = Vec::new();
            guard.parents.retain(|weak| {
                if let Some(p) = weak.upgrade() {
                    live.push(p);
                    true
                } else {
                    false
                }
            });
            live
        };

        // Notify merged parents AFTER releasing `self.inner` to guarantee zero lock cycles.
        for parent in parents {
            parent.recompute_from_children();
        }
        true
    }

    fn recompute_from_children(&self) {
        if self.status().is_terminal() {
            return;
        }
        let children: Vec<Arc<Self>> = {
            let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.children.clone()
        };
        if children.is_empty() {
            return;
        }
        let mut all_signaled = true;
        for child in &children {
            match child.status() {
                FenceStatus::Error(err) => {
                    let _ = self.transition_terminal(FenceStatus::Error(err));
                    return;
                }
                FenceStatus::Active => {
                    all_signaled = false;
                }
                FenceStatus::Signaled => {}
            }
        }
        if all_signaled {
            let _ = self.transition_terminal(FenceStatus::Signaled);
        }
    }
}

/// Safe RAII wrapper around a caller-owned Linux `sync_file` file descriptor.
#[derive(Debug)]
pub struct KernelSyncFile {
    fd: OwnedFd,
}

impl KernelSyncFile {
    /// Wrap an already-opened Linux `sync_file` fd.
    #[must_use]
    pub fn from_owned_fd(fd: OwnedFd) -> Self {
        Self { fd }
    }

    /// Borrow the underlying raw fd.
    #[must_use]
    pub fn as_raw_fd(&self) -> RawFd {
        self.fd.as_raw_fd()
    }

    /// Query `SYNC_IOC_FILE_INFO` without fetching individual fence info entries.
    pub fn file_info(&self) -> io::Result<SyncFileInfo> {
        let mut info = SyncFileInfo::default();
        ioctl_mut(self.fd.as_raw_fd(), SYNC_IOC_FILE_INFO, &mut info)?;
        Ok(info)
    }

    /// Query current [`FenceStatus`] via `SYNC_IOC_FILE_INFO`.
    pub fn status(&self) -> io::Result<FenceStatus> {
        Ok(FenceStatus::from_raw(self.file_info()?.status))
    }

    /// Apply a `CLOCK_MONOTONIC` deadline hint via `SYNC_IOC_SET_DEADLINE`.
    pub fn set_deadline_ns(&self, deadline_ns: u64) -> io::Result<()> {
        let mut req = SyncSetDeadline::new(deadline_ns);
        ioctl_mut(self.fd.as_raw_fd(), SYNC_IOC_SET_DEADLINE, &mut req)
    }

    /// Merge this `sync_file` with `other` via `SYNC_IOC_MERGE`, returning a fresh fd.
    pub fn merge(&self, other: &Self, name: &str) -> io::Result<Self> {
        let mut req = SyncMergeData::new(name, other.as_raw_fd());
        ioctl_mut(self.fd.as_raw_fd(), SYNC_IOC_MERGE, &mut req)?;
        if req.fence < 0 {
            return Err(io::Error::other("SYNC_IOC_MERGE returned negative fence fd"));
        }
        // SAFETY: Kernel returned a newly allocated owned sync_file fd in `req.fence`.
        let owned = unsafe { OwnedFd::from_raw_fd(req.fence) };
        Ok(Self::from_owned_fd(owned))
    }

    /// Block via POSIX `poll(POLLIN)` until the `sync_file` signals or `timeout` elapses.
    pub fn wait(&self, timeout: Option<Duration>) -> Result<(), HandoffError> {
        let deadline = timeout.map(|d| Instant::now() + d);
        loop {
            let timeout_ms: c_int = match deadline {
                None => -1,
                Some(end) => {
                    let now = Instant::now();
                    if now >= end {
                        return Err(HandoffError::FenceTimeout {
                            name: format!("sync_file(fd={})", self.fd.as_raw_fd()),
                        });
                    }
                    let rem_ms = end.saturating_duration_since(now).as_millis();
                    rem_ms.min(c_int::MAX as u128) as c_int
                }
            };

            let mut pfd = PollFd {
                fd: self.fd.as_raw_fd(),
                events: POLLIN,
                revents: 0,
            };
            // SAFETY: `pfd` is a valid initialized `pollfd` array of length 1.
            let rc = unsafe { poll(&mut pfd, 1, timeout_ms) };
            if rc < 0 {
                let err = io::Error::last_os_error();
                if err.raw_os_error() == Some(EINTR) {
                    continue;
                }
                return Err(HandoffError::KernelSyncIo(err.to_string()));
            }
            if rc == 0 {
                return Err(HandoffError::FenceTimeout {
                    name: format!("sync_file(fd={})", self.fd.as_raw_fd()),
                });
            }
            if (pfd.revents & POLLNVAL) != 0 {
                return Err(HandoffError::KernelSyncIo(
                    "sync_file fd invalid (POLLNVAL)".to_string(),
                ));
            }
            if (pfd.revents & POLLERR) != 0 {
                let status = self
                    .file_info()
                    .map(|info| info.status)
                    .unwrap_or(-EIO);
                let err_status = if status < 0 { status } else { -EIO };
                return Err(HandoffError::FenceSignaledError {
                    name: format!("sync_file(fd={})", self.fd.as_raw_fd()),
                    status: err_status,
                });
            }
            if (pfd.revents & POLLIN) != 0 {
                if let Ok(info) = self.file_info()
                    && info.status < 0
                {
                    return Err(HandoffError::FenceSignaledError {
                        name: format!("sync_file(fd={})", self.fd.as_raw_fd()),
                        status: info.status,
                    });
                }
                return Ok(());
            }
        }
    }
}

/// Unified sync fence bridging offline [`SoftwareSyncFence`] and live Linux [`KernelSyncFile`].
#[derive(Debug, Clone)]
pub enum SyncFence {
    Software(Arc<SoftwareSyncFence>),
    Kernel(Arc<KernelSyncFile>),
}

impl SyncFence {
    /// Wrap a [`SoftwareSyncFence`].
    #[must_use]
    pub fn software(fence: Arc<SoftwareSyncFence>) -> Self {
        Self::Software(fence)
    }

    /// Wrap a live Linux [`KernelSyncFile`].
    #[must_use]
    pub fn kernel(sync_file: Arc<KernelSyncFile>) -> Self {
        Self::Kernel(sync_file)
    }

    /// Query current [`FenceStatus`].
    pub fn status(&self) -> Result<FenceStatus, HandoffError> {
        match self {
            Self::Software(f) => Ok(f.status()),
            Self::Kernel(k) => k
                .status()
                .map_err(|err| HandoffError::KernelSyncIo(err.to_string())),
        }
    }

    /// Wait until the fence signals cleanly, errors, or `timeout` expires.
    pub fn wait(&self, timeout: Option<Duration>) -> Result<(), HandoffError> {
        match self {
            Self::Software(f) => f.wait(timeout),
            Self::Kernel(k) => k.wait(timeout),
        }
    }

    /// Apply a `CLOCK_MONOTONIC` deadline hint.
    pub fn set_deadline_ns(&self, deadline_ns: u64) -> Result<(), HandoffError> {
        match self {
            Self::Software(f) => {
                f.set_deadline_ns(deadline_ns);
                Ok(())
            }
            Self::Kernel(k) => k
                .set_deadline_ns(deadline_ns)
                .map_err(|err| HandoffError::KernelSyncIo(err.to_string())),
        }
    }

    /// Merge two homogeneous sync fences (`Software + Software` or `Kernel + Kernel`).
    pub fn merge(&self, other: &Self, name: &str) -> Result<Self, HandoffError> {
        match (self, other) {
            (Self::Software(a), Self::Software(b)) => {
                Ok(Self::Software(SoftwareSyncFence::merge(a, b, name)))
            }
            (Self::Kernel(a), Self::Kernel(b)) => a
                .merge(b, name)
                .map(|merged| Self::Kernel(Arc::new(merged)))
                .map_err(|err| HandoffError::KernelSyncIo(err.to_string())),
            _ => Err(HandoffError::IncompatibleFenceMerge),
        }
    }
}

// ============================================================================
// Exact Per-Slot DMA-BUF / `sync_file` Handoff State Machine
// ============================================================================

/// Exact lifecycle phase of one PingPong slot in the DMA-BUF / `sync_file` handoff protocol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HandoffPhase {
    /// Slot is free; zero CPU sync brackets open; zero ANE execution in flight.
    Idle,
    /// Producer acquired the slot and may open `DMA_BUF_SYNC_START | WRITE` to stage inputs.
    CpuStaging,
    /// Producer closed `DMA_BUF_SYNC_END | WRITE` (or confirmed no CPU write needed); ready for ANE.
    ReadyToSubmit,
    /// Slot handed off to the E-core worker queue; CPU access is strictly forbidden.
    DeviceQueued,
    /// E-core worker is waiting on incoming `sync_file` / timeline / AMX prep latch.
    WaitingFence,
    /// E-core worker is inside blocking `DRM_IOCTL_ANE_EXEC` (DART-owned memory).
    ExecutingAne,
    /// `DRM_IOCTL_ANE_EXEC` returned (`__dma_sync_sg_for_cpu` done); signaling outgoing fences.
    SignalingHandoff,
    /// Consumer owns readback; must bracket output reads with `DMA_BUF_SYNC_{START,END} | READ`.
    CpuReadback,
}

/// Active `DMA_BUF_IOCTL_SYNC` CPU coherency bracket on a PingPong slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CpuSyncBracket {
    /// No CPU sync bracket open (required before `DeviceQueued` / `ExecutingAne` / `Idle`).
    Closed,
    /// `DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ` currently open.
    ReadActive,
    /// `DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE` currently open.
    WriteActive,
    /// `DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW` currently open.
    ReadWriteActive,
}

impl CpuSyncBracket {
    const fn expected_rw_mask(self) -> u64 {
        match self {
            Self::Closed => 0,
            Self::ReadActive => DMA_BUF_SYNC_READ,
            Self::WriteActive => DMA_BUF_SYNC_WRITE,
            Self::ReadWriteActive => DMA_BUF_SYNC_RW,
        }
    }
}

/// Auditable state transition recorded by [`SlotHandoffMachine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HandoffTransition {
    AcquireForStaging { submission_id: u64 },
    DmaBufSyncStart { flags: u64 },
    DmaBufSyncEnd { flags: u64 },
    MarkReadyNoWrite,
    EnqueueToWorker { has_wait_fence: bool },
    BeginFenceWait,
    EnterAneExec,
    ExitAneExec { retried_after_reset: bool },
    SignalOutputHandoff { status: i32 },
    ReleaseToIdle,
    AbortToIdle { errno: i32 },
}

/// Complete audit trail of one PingPong slot submission's DMA-BUF + `sync_file` lifecycle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HandoffAuditRecord {
    pub slot: SlotId,
    pub submission_id: u64,
    pub transitions: Vec<HandoffTransition>,
    pub dma_buf_sync_starts: u32,
    pub dma_buf_sync_ends: u32,
    pub input_fence_waited: bool,
    pub output_fence_signaled: bool,
    pub completed_cleanly: bool,
}

impl HandoffAuditRecord {
    /// Returns `true` iff every `DMA_BUF_SYNC_START` had a matching `DMA_BUF_SYNC_END`.
    #[must_use]
    pub const fn sync_brackets_balanced(&self) -> bool {
        self.dma_buf_sync_starts == self.dma_buf_sync_ends
    }
}

/// Errors produced by illegal DMA-BUF / `sync_file` transitions or fence waits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HandoffError {
    InvalidTransition {
        slot: SlotId,
        from: HandoffPhase,
        action: &'static str,
    },
    UnclosedCpuSyncBracket {
        slot: SlotId,
        active: CpuSyncBracket,
    },
    MismatchedSyncEnd {
        slot: SlotId,
        active: CpuSyncBracket,
        got_flags: u64,
    },
    InvalidSyncFlags(u64),
    FenceTimeout {
        name: String,
    },
    FenceSignaledError {
        name: String,
        status: i32,
    },
    KernelSyncIo(String),
    IncompatibleFenceMerge,
    MemoryPolicy(MemoryPolicyError),
}

impl fmt::Display for HandoffError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTransition { slot, from, action } => write!(
                f,
                "illegal handoff transition on {slot:?}: cannot `{action}` from phase {from:?}"
            ),
            Self::UnclosedCpuSyncBracket { slot, active } => write!(
                f,
                "unclosed DMA_BUF_IOCTL_SYNC bracket {active:?} on {slot:?}"
            ),
            Self::MismatchedSyncEnd {
                slot,
                active,
                got_flags,
            } => write!(
                f,
                "mismatched DMA_BUF_SYNC_END flags 0x{got_flags:x} on {slot:?} while {active:?} is open"
            ),
            Self::InvalidSyncFlags(flags) => {
                write!(f, "invalid DMA_BUF_SYNC flags: 0x{flags:x}")
            }
            Self::FenceTimeout { name } => write!(f, "timed out waiting on sync fence `{name}`"),
            Self::FenceSignaledError { name, status } => {
                write!(f, "sync fence `{name}` signaled error status {status}")
            }
            Self::KernelSyncIo(msg) => write!(f, "kernel sync_file io error: {msg}"),
            Self::IncompatibleFenceMerge => {
                write!(f, "cannot merge heterogeneous Software and Kernel sync fences")
            }
            Self::MemoryPolicy(err) => write!(f, "memory policy violation: {err}"),
        }
    }
}

impl std::error::Error for HandoffError {}

impl From<MemoryPolicyError> for HandoffError {
    fn from(err: MemoryPolicyError) -> Self {
        Self::MemoryPolicy(err)
    }
}

/// Strict per-slot DMA-BUF + `sync_file` state machine enforcing non-coherent M2 H14G
/// cache coherency and ownership discipline.
#[derive(Debug, Clone)]
pub struct SlotHandoffMachine {
    slot: SlotId,
    phase: HandoffPhase,
    sync_bracket: CpuSyncBracket,
    submission_id: u64,
    transitions: Vec<HandoffTransition>,
    dma_buf_sync_starts: u32,
    dma_buf_sync_ends: u32,
    input_fence_waited: bool,
    output_fence_signaled: bool,
}

impl SlotHandoffMachine {
    /// Construct a fresh slot state machine in [`HandoffPhase::Idle`].
    #[must_use]
    pub fn new(slot: SlotId) -> Self {
        Self {
            slot,
            phase: HandoffPhase::Idle,
            sync_bracket: CpuSyncBracket::Closed,
            submission_id: 0,
            transitions: Vec::with_capacity(12),
            dma_buf_sync_starts: 0,
            dma_buf_sync_ends: 0,
            input_fence_waited: false,
            output_fence_signaled: false,
        }
    }

    /// Slot controlled by this state machine.
    #[must_use]
    pub const fn slot(&self) -> SlotId {
        self.slot
    }

    /// Current handoff phase.
    #[must_use]
    pub const fn phase(&self) -> HandoffPhase {
        self.phase
    }

    /// Current `DMA_BUF_IOCTL_SYNC` CPU bracket state.
    #[must_use]
    pub const fn sync_bracket(&self) -> CpuSyncBracket {
        self.sync_bracket
    }

    /// Active submission identifier (`0` while `Idle`).
    #[must_use]
    pub const fn submission_id(&self) -> u64 {
        self.submission_id
    }

    /// Returns `true` iff CPU writes are currently legal on this slot.
    #[must_use]
    pub const fn is_cpu_write_allowed(&self) -> bool {
        matches!(self.phase, HandoffPhase::CpuStaging)
            && matches!(
                self.sync_bracket,
                CpuSyncBracket::WriteActive | CpuSyncBracket::ReadWriteActive
            )
    }

    /// Returns `true` iff CPU reads are currently legal on this slot.
    #[must_use]
    pub const fn is_cpu_read_allowed(&self) -> bool {
        matches!(self.phase, HandoffPhase::CpuReadback)
            && matches!(
                self.sync_bracket,
                CpuSyncBracket::ReadActive | CpuSyncBracket::ReadWriteActive
            )
    }

    /// Returns `true` iff blocking `DRM_IOCTL_ANE_EXEC` is currently legal on this slot.
    #[must_use]
    pub const fn is_device_exec_allowed(&self) -> bool {
        matches!(self.phase, HandoffPhase::ExecutingAne)
            && matches!(self.sync_bracket, CpuSyncBracket::Closed)
    }

    /// `Idle -> CpuStaging`: acquire this slot for producer staging.
    pub fn acquire_for_staging(&mut self, submission_id: u64) -> Result<(), HandoffError> {
        if self.phase != HandoffPhase::Idle {
            return Err(HandoffError::InvalidTransition {
                slot: self.slot,
                from: self.phase,
                action: "acquire_for_staging",
            });
        }
        if self.sync_bracket != CpuSyncBracket::Closed {
            return Err(HandoffError::UnclosedCpuSyncBracket {
                slot: self.slot,
                active: self.sync_bracket,
            });
        }
        self.phase = HandoffPhase::CpuStaging;
        self.submission_id = submission_id;
        self.transitions.clear();
        self.dma_buf_sync_starts = 0;
        self.dma_buf_sync_ends = 0;
        self.input_fence_waited = false;
        self.output_fence_signaled = false;
        self.transitions
            .push(HandoffTransition::AcquireForStaging { submission_id });
        Ok(())
    }

    /// Open a `DMA_BUF_SYNC_START | {READ,WRITE,RW}` CPU coherency bracket.
    pub fn begin_dma_buf_sync(&mut self, flags: u64) -> Result<(), HandoffError> {
        if (flags & !DMA_BUF_SYNC_VALID_FLAGS_MASK) != 0 {
            return Err(HandoffError::InvalidSyncFlags(flags));
        }
        if (flags & DMA_BUF_SYNC_END) != 0 {
            return Err(HandoffError::InvalidSyncFlags(flags));
        }
        let rw = flags & DMA_BUF_SYNC_RW;
        if rw == 0 {
            return Err(HandoffError::InvalidSyncFlags(flags));
        }
        if self.sync_bracket != CpuSyncBracket::Closed {
            return Err(HandoffError::UnclosedCpuSyncBracket {
                slot: self.slot,
                active: self.sync_bracket,
            });
        }

        let next_bracket = match (self.phase, rw) {
            (HandoffPhase::CpuStaging, DMA_BUF_SYNC_WRITE) => CpuSyncBracket::WriteActive,
            (HandoffPhase::CpuStaging, DMA_BUF_SYNC_RW) => CpuSyncBracket::ReadWriteActive,
            (HandoffPhase::CpuReadback, DMA_BUF_SYNC_READ) => CpuSyncBracket::ReadActive,
            (HandoffPhase::CpuReadback, DMA_BUF_SYNC_RW) => CpuSyncBracket::ReadWriteActive,
            _ => {
                return Err(HandoffError::InvalidTransition {
                    slot: self.slot,
                    from: self.phase,
                    action: "begin_dma_buf_sync",
                });
            }
        };

        self.sync_bracket = next_bracket;
        self.dma_buf_sync_starts = self.dma_buf_sync_starts.saturating_add(1);
        self.transitions
            .push(HandoffTransition::DmaBufSyncStart { flags: flags | DMA_BUF_SYNC_START });
        Ok(())
    }

    /// Close the active `DMA_BUF_SYNC_END | {READ,WRITE,RW}` CPU coherency bracket.
    ///
    /// In `CpuStaging`, closing the write bracket advances the slot to `ReadyToSubmit`.
    pub fn end_dma_buf_sync(&mut self, flags: u64) -> Result<(), HandoffError> {
        if (flags & !DMA_BUF_SYNC_VALID_FLAGS_MASK) != 0 {
            return Err(HandoffError::InvalidSyncFlags(flags));
        }
        if (flags & DMA_BUF_SYNC_END) == 0 {
            return Err(HandoffError::InvalidSyncFlags(flags));
        }
        if self.sync_bracket == CpuSyncBracket::Closed {
            return Err(HandoffError::InvalidTransition {
                slot: self.slot,
                from: self.phase,
                action: "end_dma_buf_sync (no open bracket)",
            });
        }
        let rw = flags & DMA_BUF_SYNC_RW;
        if rw != self.sync_bracket.expected_rw_mask() {
            return Err(HandoffError::MismatchedSyncEnd {
                slot: self.slot,
                active: self.sync_bracket,
                got_flags: flags,
            });
        }

        self.sync_bracket = CpuSyncBracket::Closed;
        self.dma_buf_sync_ends = self.dma_buf_sync_ends.saturating_add(1);
        self.transitions
            .push(HandoffTransition::DmaBufSyncEnd { flags });
        if self.phase == HandoffPhase::CpuStaging {
            self.phase = HandoffPhase::ReadyToSubmit;
        }
        Ok(())
    }

    /// `CpuStaging -> ReadyToSubmit` when reusing already-resident input BOs without CPU writes.
    pub fn mark_ready_without_cpu_write(&mut self) -> Result<(), HandoffError> {
        if self.phase != HandoffPhase::CpuStaging {
            return Err(HandoffError::InvalidTransition {
                slot: self.slot,
                from: self.phase,
                action: "mark_ready_without_cpu_write",
            });
        }
        if self.sync_bracket != CpuSyncBracket::Closed {
            return Err(HandoffError::UnclosedCpuSyncBracket {
                slot: self.slot,
                active: self.sync_bracket,
            });
        }
        self.phase = HandoffPhase::ReadyToSubmit;
        self.transitions.push(HandoffTransition::MarkReadyNoWrite);
        Ok(())
    }

    /// `ReadyToSubmit -> DeviceQueued`: hand slot ownership to the E-core worker.
    pub fn enqueue_to_worker(&mut self, has_wait_fence: bool) -> Result<(), HandoffError> {
        if self.sync_bracket != CpuSyncBracket::Closed {
            return Err(HandoffError::UnclosedCpuSyncBracket {
                slot: self.slot,
                active: self.sync_bracket,
            });
        }
        if self.phase != HandoffPhase::ReadyToSubmit {
            return Err(HandoffError::InvalidTransition {
                slot: self.slot,
                from: self.phase,
                action: "enqueue_to_worker",
            });
        }
        self.phase = HandoffPhase::DeviceQueued;
        self.transitions
            .push(HandoffTransition::EnqueueToWorker { has_wait_fence });
        Ok(())
    }

    /// `DeviceQueued -> WaitingFence`: E-core worker awaits incoming `sync_file`/timeline/AMX latch.
    pub fn begin_fence_wait(&mut self) -> Result<(), HandoffError> {
        if self.phase != HandoffPhase::DeviceQueued {
            return Err(HandoffError::InvalidTransition {
                slot: self.slot,
                from: self.phase,
                action: "begin_fence_wait",
            });
        }
        self.phase = HandoffPhase::WaitingFence;
        self.input_fence_waited = true;
        self.transitions.push(HandoffTransition::BeginFenceWait);
        Ok(())
    }

    /// `DeviceQueued | WaitingFence -> ExecutingAne`: enter synchronous `DRM_IOCTL_ANE_EXEC`.
    pub fn enter_ane_exec(&mut self) -> Result<(), HandoffError> {
        if self.sync_bracket != CpuSyncBracket::Closed {
            return Err(HandoffError::UnclosedCpuSyncBracket {
                slot: self.slot,
                active: self.sync_bracket,
            });
        }
        if !matches!(
            self.phase,
            HandoffPhase::DeviceQueued | HandoffPhase::WaitingFence
        ) {
            return Err(HandoffError::InvalidTransition {
                slot: self.slot,
                from: self.phase,
                action: "enter_ane_exec",
            });
        }
        self.phase = HandoffPhase::ExecutingAne;
        self.transitions.push(HandoffTransition::EnterAneExec);
        Ok(())
    }

    /// `ExecutingAne -> SignalingHandoff`: `DRM_IOCTL_ANE_EXEC` completed (`__dma_sync_sg_for_cpu` done).
    pub fn exit_ane_exec(&mut self, retried_after_reset: bool) -> Result<(), HandoffError> {
        if self.phase != HandoffPhase::ExecutingAne {
            return Err(HandoffError::InvalidTransition {
                slot: self.slot,
                from: self.phase,
                action: "exit_ane_exec",
            });
        }
        self.phase = HandoffPhase::SignalingHandoff;
        self.transitions.push(HandoffTransition::ExitAneExec {
            retried_after_reset,
        });
        Ok(())
    }

    /// `SignalingHandoff -> CpuReadback`: record completion fence signaling and transfer to consumer.
    pub fn signal_output_handoff(&mut self, status: i32) -> Result<(), HandoffError> {
        if self.phase != HandoffPhase::SignalingHandoff {
            return Err(HandoffError::InvalidTransition {
                slot: self.slot,
                from: self.phase,
                action: "signal_output_handoff",
            });
        }
        self.phase = HandoffPhase::CpuReadback;
        self.output_fence_signaled = true;
        self.transitions
            .push(HandoffTransition::SignalOutputHandoff { status });
        Ok(())
    }

    /// `CpuReadback -> Idle`: release slot cleanly after all CPU read brackets are closed.
    pub fn release_to_idle(&mut self) -> Result<HandoffAuditRecord, HandoffError> {
        if self.phase != HandoffPhase::CpuReadback {
            return Err(HandoffError::InvalidTransition {
                slot: self.slot,
                from: self.phase,
                action: "release_to_idle",
            });
        }
        if self.sync_bracket != CpuSyncBracket::Closed {
            return Err(HandoffError::UnclosedCpuSyncBracket {
                slot: self.slot,
                active: self.sync_bracket,
            });
        }
        self.transitions.push(HandoffTransition::ReleaseToIdle);
        let record = HandoffAuditRecord {
            slot: self.slot,
            submission_id: self.submission_id,
            transitions: core::mem::take(&mut self.transitions),
            dma_buf_sync_starts: self.dma_buf_sync_starts,
            dma_buf_sync_ends: self.dma_buf_sync_ends,
            input_fence_waited: self.input_fence_waited,
            output_fence_signaled: self.output_fence_signaled,
            completed_cleanly: true,
        };
        self.phase = HandoffPhase::Idle;
        self.submission_id = 0;
        self.dma_buf_sync_starts = 0;
        self.dma_buf_sync_ends = 0;
        self.input_fence_waited = false;
        self.output_fence_signaled = false;
        Ok(record)
    }

    /// Fault rollback from any phase back to `Idle`, closing any open bracket cleanly.
    pub fn abort_to_idle(&mut self, errno: i32) -> HandoffAuditRecord {
        self.transitions
            .push(HandoffTransition::AbortToIdle { errno });
        let record = HandoffAuditRecord {
            slot: self.slot,
            submission_id: self.submission_id,
            transitions: core::mem::take(&mut self.transitions),
            dma_buf_sync_starts: self.dma_buf_sync_starts,
            dma_buf_sync_ends: self.dma_buf_sync_ends,
            input_fence_waited: self.input_fence_waited,
            output_fence_signaled: self.output_fence_signaled,
            completed_cleanly: false,
        };
        self.phase = HandoffPhase::Idle;
        self.sync_bracket = CpuSyncBracket::Closed;
        self.submission_id = 0;
        self.dma_buf_sync_starts = 0;
        self.dma_buf_sync_ends = 0;
        self.input_fence_waited = false;
        self.output_fence_signaled = false;
        record
    }
}

// ============================================================================
// Strict `0% gpu_mem_limit_pct` Memory Accounting (`MemoryLedger`)
// ============================================================================

/// Allocation domain for buffers managed by the PingPong runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BufferKind {
    /// `DRM_IOCTL_ANE_BO_INIT` discontiguous `16 KiB` pages (`0 B` AGX GPU VRAM).
    AneBo,
    /// Host `memfd` wrapped via `/dev/udmabuf` (`10:258`) for zero-copy Vulkan staging (`0 B` AGX VRAM).
    UdmabufStaging,
    /// Honeykrisp AGX GPU GEM VRAM — **STRICTLY FORBIDDEN** (`0% gpu_mem_limit_pct` invariant).
    AgxGpuVram,
}

/// Memory budget policy enforced by [`MemoryLedger`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryPolicy {
    /// Maximum live ANE BO bytes (mirrors `ane_t6021` `bo_total_max_mb`, default `512 MiB`).
    pub bo_total_max_bytes: u64,
    /// Maximum live `/dev/udmabuf` host staging bytes (default `256 MiB`).
    pub udmabuf_max_bytes: u64,
    /// Hard H14G on-chip SRAM ceiling (`32 MiB`).
    pub sram_hard_cap_bytes: usize,
    /// Conservative ping-pong SRAM target (`30 MiB`).
    pub sram_safe_cap_bytes: usize,
}

impl Default for MemoryPolicy {
    fn default() -> Self {
        Self {
            bo_total_max_bytes: u64::from(H14_SAFE_BO_TOTAL_MAX_MB) * 1024 * 1024,
            udmabuf_max_bytes: 256 * 1024 * 1024,
            sram_hard_cap_bytes: H14_SRAM_BYTES,
            sram_safe_cap_bytes: H14_SAFE_SRAM_CAP_BYTES,
        }
    }
}

/// Errors enforcing Apple M2 (`7.32 GiB` RAM, `32 MiB` SRAM, `0% gpu_mem_limit_pct`) bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryPolicyError {
    /// Caller attempted to allocate Honeykrisp AGX GPU VRAM (violates `0% gpu_mem_limit_pct`).
    AgxVramForbidden { requested_bytes: u64 },
    /// Buffer size was zero.
    ZeroSizedBuffer,
    /// Buffer size was not aligned to Apple M2's `16 KiB` page size when strict alignment was requested.
    MisalignedM2Page { requested_bytes: u64, page_size: u64 },
    /// Allocation would exceed `bo_total_max_mb` or `udmabuf_max_bytes`.
    BudgetExceeded {
        kind: BufferKind,
        live_bytes: u64,
        requested_bytes: u64,
        cap_bytes: u64,
    },
    /// Program working set exceeds H14G `32 MiB` on-chip SRAM capacity.
    SramCapExceeded {
        working_set_bytes: usize,
        cap_bytes: usize,
    },
}

impl fmt::Display for MemoryPolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AgxVramForbidden { requested_bytes } => write!(
                f,
                "AGX GPU VRAM allocation of {requested_bytes} B forbidden (0% gpu_mem_limit_pct invariant)"
            ),
            Self::ZeroSizedBuffer => write!(f, "buffer allocation size must be non-zero"),
            Self::MisalignedM2Page {
                requested_bytes,
                page_size,
            } => write!(
                f,
                "buffer size {requested_bytes} B is not aligned to M2 {page_size} B page size"
            ),
            Self::BudgetExceeded {
                kind,
                live_bytes,
                requested_bytes,
                cap_bytes,
            } => write!(
                f,
                "{kind:?} budget exceeded: live={live_bytes} + req={requested_bytes} > cap={cap_bytes}"
            ),
            Self::SramCapExceeded {
                working_set_bytes,
                cap_bytes,
            } => write!(
                f,
                "H14G SRAM working set {working_set_bytes} B exceeds cap {cap_bytes} B"
            ),
        }
    }
}

impl std::error::Error for MemoryPolicyError {}

/// Round `size` up to Apple M2's `16 KiB` (`M2_PAGE_SIZE`) host page granularity.
#[must_use]
pub const fn round_up_m2_page(size: u64) -> u64 {
    let page = M2_PAGE_SIZE as u64;
    let rem = size % page;
    if rem == 0 {
        size
    } else {
        size.saturating_add(page - rem)
    }
}

/// Point-in-time memory accounting snapshot proving `0 B` AGX VRAM (`0.0% gpu_mem_limit_pct`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemorySnapshot {
    pub ane_bo_bytes_live: u64,
    pub ane_bo_bytes_peak: u64,
    pub udmabuf_bytes_live: u64,
    pub udmabuf_bytes_peak: u64,
    pub sram_working_set_peak_bytes: usize,
    pub agx_vram_bytes_live: u64,
    pub agx_vram_bytes_peak: u64,
    pub agx_vram_rejected_attempts: u64,
    pub active_bo_count: usize,
    pub total_allocations: u64,
    pub total_frees: u64,
    pub bo_total_max_bytes: u64,
    pub sram_hard_cap_bytes: usize,
}

impl MemorySnapshot {
    /// Percentage of Honeykrisp `gpu_mem_limit_pct` consumed (`0.0` invariant).
    #[must_use]
    pub fn gpu_mem_limit_pct(&self) -> f64 {
        if self.agx_vram_bytes_peak == 0 && self.agx_vram_bytes_live == 0 {
            0.0
        } else {
            // Unreachable under MemoryLedger enforcement; non-zero sentinel if constructed manually.
            100.0
        }
    }

    /// Assert the hard `0 B` AGX VRAM (`0% gpu_mem_limit_pct`) invariant.
    pub const fn assert_zero_agx_vram(&self) -> Result<(), MemoryPolicyError> {
        if self.agx_vram_bytes_live != 0 {
            return Err(MemoryPolicyError::AgxVramForbidden {
                requested_bytes: self.agx_vram_bytes_live,
            });
        }
        if self.agx_vram_bytes_peak != 0 {
            return Err(MemoryPolicyError::AgxVramForbidden {
                requested_bytes: self.agx_vram_bytes_peak,
            });
        }
        Ok(())
    }

    /// Assert that peak observed SRAM working set stayed within the `32 MiB` H14G ceiling.
    pub const fn assert_within_sram_cap(&self) -> Result<(), MemoryPolicyError> {
        if self.sram_working_set_peak_bytes > self.sram_hard_cap_bytes {
            return Err(MemoryPolicyError::SramCapExceeded {
                working_set_bytes: self.sram_working_set_peak_bytes,
                cap_bytes: self.sram_hard_cap_bytes,
            });
        }
        Ok(())
    }
}

#[derive(Debug, Default)]
struct LedgerState {
    ane_bo_live: u64,
    ane_bo_peak: u64,
    udmabuf_live: u64,
    udmabuf_peak: u64,
    sram_peak: usize,
    active_bos: usize,
    total_allocs: u64,
    total_frees: u64,
}

/// Thread-safe memory accounting ledger enforcing `0% gpu_mem_limit_pct`, `bo_total_max_mb`,
/// and `<= 32 MiB` H14G on-chip SRAM limits across all backends.
#[derive(Debug)]
pub struct MemoryLedger {
    policy: MemoryPolicy,
    state: Mutex<LedgerState>,
    agx_rejected: AtomicU64,
}

impl MemoryLedger {
    /// Construct a ledger with the given [`MemoryPolicy`].
    #[must_use]
    pub fn new(policy: MemoryPolicy) -> Self {
        Self {
            policy,
            state: Mutex::new(LedgerState::default()),
            agx_rejected: AtomicU64::new(0),
        }
    }

    /// Active memory policy.
    #[must_use]
    pub const fn policy(&self) -> MemoryPolicy {
        self.policy
    }

    /// Reserve `logical_size` bytes in `kind`, returning the `16 KiB`-aligned byte count.
    ///
    /// Strictly rejects [`BufferKind::AgxGpuVram`] to preserve `0% gpu_mem_limit_pct`.
    pub fn reserve(
        &self,
        kind: BufferKind,
        logical_size: u64,
        strict_page_aligned: bool,
    ) -> Result<u64, MemoryPolicyError> {
        if matches!(kind, BufferKind::AgxGpuVram) {
            self.agx_rejected.fetch_add(1, Ordering::Relaxed);
            return Err(MemoryPolicyError::AgxVramForbidden {
                requested_bytes: logical_size,
            });
        }
        if logical_size == 0 {
            return Err(MemoryPolicyError::ZeroSizedBuffer);
        }
        let page = M2_PAGE_SIZE as u64;
        if strict_page_aligned && (logical_size & (page - 1)) != 0 {
            return Err(MemoryPolicyError::MisalignedM2Page {
                requested_bytes: logical_size,
                page_size: page,
            });
        }
        let aligned = round_up_m2_page(logical_size);

        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        match kind {
            BufferKind::AneBo => {
                let next = guard.ane_bo_live.saturating_add(aligned);
                if next > self.policy.bo_total_max_bytes {
                    return Err(MemoryPolicyError::BudgetExceeded {
                        kind,
                        live_bytes: guard.ane_bo_live,
                        requested_bytes: aligned,
                        cap_bytes: self.policy.bo_total_max_bytes,
                    });
                }
                guard.ane_bo_live = next;
                if next > guard.ane_bo_peak {
                    guard.ane_bo_peak = next;
                }
            }
            BufferKind::UdmabufStaging => {
                let next = guard.udmabuf_live.saturating_add(aligned);
                if next > self.policy.udmabuf_max_bytes {
                    return Err(MemoryPolicyError::BudgetExceeded {
                        kind,
                        live_bytes: guard.udmabuf_live,
                        requested_bytes: aligned,
                        cap_bytes: self.policy.udmabuf_max_bytes,
                    });
                }
                guard.udmabuf_live = next;
                if next > guard.udmabuf_peak {
                    guard.udmabuf_peak = next;
                }
            }
            BufferKind::AgxGpuVram => unreachable!("rejected above"),
        }
        guard.active_bos = guard.active_bos.saturating_add(1);
        guard.total_allocs = guard.total_allocs.saturating_add(1);
        Ok(aligned)
    }

    /// Release a previously reserved `aligned_size` allocation.
    pub fn release(&self, kind: BufferKind, aligned_size: u64) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        match kind {
            BufferKind::AneBo => {
                guard.ane_bo_live = guard.ane_bo_live.saturating_sub(aligned_size);
            }
            BufferKind::UdmabufStaging => {
                guard.udmabuf_live = guard.udmabuf_live.saturating_sub(aligned_size);
            }
            BufferKind::AgxGpuVram => return,
        }
        guard.active_bos = guard.active_bos.saturating_sub(1);
        guard.total_frees = guard.total_frees.saturating_add(1);
    }

    /// Validate and record a program/execution's H14G SRAM working set (`<= 32 MiB`).
    pub fn record_sram_working_set(&self, working_set_bytes: usize) -> Result<(), MemoryPolicyError> {
        if working_set_bytes > self.policy.sram_hard_cap_bytes {
            return Err(MemoryPolicyError::SramCapExceeded {
                working_set_bytes,
                cap_bytes: self.policy.sram_hard_cap_bytes,
            });
        }
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if working_set_bytes > guard.sram_peak {
            guard.sram_peak = working_set_bytes;
        }
        Ok(())
    }

    /// Take an atomic accounting snapshot (`agx_vram_bytes_*` is strictly `0`).
    #[must_use]
    pub fn snapshot(&self) -> MemorySnapshot {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        MemorySnapshot {
            ane_bo_bytes_live: guard.ane_bo_live,
            ane_bo_bytes_peak: guard.ane_bo_peak,
            udmabuf_bytes_live: guard.udmabuf_live,
            udmabuf_bytes_peak: guard.udmabuf_peak,
            sram_working_set_peak_bytes: guard.sram_peak,
            agx_vram_bytes_live: 0,
            agx_vram_bytes_peak: 0,
            agx_vram_rejected_attempts: self.agx_rejected.load(Ordering::Relaxed),
            active_bo_count: guard.active_bos,
            total_allocations: guard.total_allocs,
            total_frees: guard.total_frees,
            bo_total_max_bytes: self.policy.bo_total_max_bytes,
            sram_hard_cap_bytes: self.policy.sram_hard_cap_bytes,
        }
    }
}

impl Default for MemoryLedger {
    fn default() -> Self {
        Self::new(MemoryPolicy::default())
    }
}
