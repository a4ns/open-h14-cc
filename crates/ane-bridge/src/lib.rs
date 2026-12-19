//! Double-buffered PingPong E-core async bridge for synchronous
//! `DRM_IOCTL_ANE_EXEC` on Apple M2 (`T8112` / H14G, `linux-aurora 7.3`).
//!
//! # Why This Bridge Exists
//!
//! In live `linux-aurora 7.3` (`uapi/drm/ane_accel.h`), `DRM_IOCTL_ANE_EXEC` is
//! strictly synchronous: it blocks in kernel space until the firmware reports
//! completion and the task queue is idle while executing `__dma_sync_sg_for_cpu`,
//! with zero `dma_fence` or `drm_syncobj` support.
//!
//! `PingPongBridge` hides this blocking ioctl behind non-blocking [`ExecFuture`]s
//! and a dedicated worker thread (`"ane-exec-worker"`) pinned to Apple M2's
//! efficiency cores (CPUs `0..=3`, `cpu_capacity=522`):
//!
//! - `Slot[0]` runs blocking `DRM_IOCTL_ANE_EXEC` on the E-core worker while
//!   `Slot[1]` runs EL0 AMX prep and `<=3 ms` Honeykrisp Vulkan slices.
//! - Producer sync (`wait_timeline` / [`AmxReadyLatch`]) and consumer wakeups
//!   (`signal_timeline` / [`EventFd`]) decouple ANE, AMX, and Vulkan.
//! - Automatic `hung_stop=1` recovery detects `-ENODEV` / `-EIO`, increments the
//!   atomic `fw_generation` epoch (bounded by [`H14_MAX_HUNG_RESETS_PER_SESSION`]),
//!   invokes [`AneExecutor::reload_program`], and retries once.
//!
//! **Safety guardrail:** This crate NEVER unblacklists or `modprobe`s `ane_t6021`.
//! [`LiveDrmAneExecutor`] only operates on an already-opened caller-owned fd.

pub mod audio_dsp;
pub mod h14_ir;
pub mod hwx_emit;
pub mod pingpong_runtime;
pub mod sim;
pub mod smt_export;
pub mod stencil_gate;
pub mod tile_scheduler;

use core::ffi::{c_int, c_long, c_uint, c_ulong, c_void};
use core::fmt;
use core::future::Future;
use core::pin::Pin;
use core::task::{Context, Poll, Waker};
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::task::Wake;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use ane_abi::{
    AbiValidationError, AneAbiVersion, DRM_ANE_EXEC_PRIORITY_MIN, DRM_IOCTL_ANE_BO_FREE,
    DRM_IOCTL_ANE_BO_INIT, DRM_IOCTL_ANE_EXEC, DRM_IOCTL_ANE_GET_CAPS, DRM_IOCTL_ANE_PROC_CREATE,
    DRM_IOCTL_ANE_PROG_LOAD, DrmAneBoFree, DrmAneBoInit, DrmAneExec, DrmAneExecIo,
    DrmAneGenericBind, DrmAneGetCaps, DrmAneProcCreate, DrmAneProgLoad, DrmAneSection,
    H14_DART_FLUSH_MAX_RATIO_PCT, H14_ISLAND_MIN_US, H14_MAX_HUNG_RESETS_PER_SESSION,
    H14_SAFE_SRAM_CAP_BYTES, IoctlReq,
};

const EIO: i32 = 5;
const EAGAIN: i32 = 11;
const ENODEV: i32 = 19;

const EFD_NONBLOCK: c_int = 0o4000;
const EFD_CLOEXEC: c_int = 0o200_0000;
const SC_PAGESIZE: c_int = 30;

const SLOT_IDLE: u8 = 0;
const SLOT_IN_FLIGHT: u8 = 1;

#[repr(C)]
#[derive(Clone, Copy)]
struct CpuSet {
    bits: [usize; 16],
}

impl CpuSet {
    const BITS_PER_WORD: usize = usize::BITS as usize;

    const fn empty() -> Self {
        Self { bits: [0; 16] }
    }

    fn set(&mut self, cpu: usize) -> bool {
        let word = cpu / Self::BITS_PER_WORD;
        if word >= self.bits.len() {
            return false;
        }
        self.bits[word] |= 1usize << (cpu % Self::BITS_PER_WORD);
        true
    }
}

unsafe extern "C" {
    fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
    fn eventfd(initval: c_uint, flags: c_int) -> c_int;
    fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
    fn write(fd: c_int, buf: *const c_void, count: usize) -> isize;
    fn sched_setaffinity(pid: c_int, cpusetsize: usize, mask: *const CpuSet) -> c_int;
    fn sysconf(name: c_int) -> c_long;
}

// ============================================================================
// Platform helpers: page size, sysmacros, E-core discovery & thread pinning
// ============================================================================

/// Query the live OS page size via `sysconf(_SC_PAGESIZE)` (`16384` on M2 Linux 7.3).
#[must_use]
pub fn host_page_size() -> usize {
    // SAFETY: `sysconf(_SC_PAGESIZE)` is thread-safe and has no pointer preconditions.
    let val = unsafe { sysconf(SC_PAGESIZE) };
    if val > 0 { val as usize } else { 4096 }
}

/// Extract Linux device major number from `st_rdev` (matches `<bits/sysmacros.h>`).
#[must_use]
pub const fn dev_major(dev: u64) -> u32 {
    (((dev & 0x0000_0000_000f_ff00) >> 8) | ((dev & 0xffff_f000_0000_0000) >> 32)) as u32
}

/// Extract Linux device minor number from `st_rdev` (matches `<bits/sysmacros.h>`).
#[must_use]
pub const fn dev_minor(dev: u64) -> u32 {
    ((dev & 0x0000_0000_0000_00ff) | ((dev & 0x0000_0fff_fff0_0000) >> 12)) as u32
}

/// Encode `(major, minor)` into a Linux `dev_t` (matches `<bits/sysmacros.h>`).
#[must_use]
pub const fn make_dev(major: u32, minor: u32) -> u64 {
    (((major & 0x0000_0fff) as u64) << 8)
        | (((major & 0xffff_f000) as u64) << 32)
        | ((minor & 0x0000_00ff) as u64)
        | (((minor & 0xffff_ff00) as u64) << 12)
}

/// Discovered CPU cluster topology from `/sys/devices/system/cpu/cpu*/cpu_capacity`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuTopology {
    /// Efficiency cores (lowest `cpu_capacity`, e.g. CPUs `0..=3` @ `522` on M2 Air).
    pub efficiency_cores: Vec<usize>,
    /// Performance cores (higher `cpu_capacity`, e.g. CPUs `4..=7` @ `1024` on M2 Air).
    pub performance_cores: Vec<usize>,
    /// Minimum observed `cpu_capacity` value, if sysfs exposed capacities.
    pub min_capacity: Option<u32>,
    /// Maximum observed `cpu_capacity` value, if sysfs exposed capacities.
    pub max_capacity: Option<u32>,
}

/// Discover Apple Silicon / heterogeneous ARM64 E-core vs P-core sets (read-only).
#[must_use]
pub fn discover_cpu_topology() -> CpuTopology {
    let mut entries: Vec<(usize, u32)> = Vec::new();
    if let Ok(dir) = fs::read_dir("/sys/devices/system/cpu") {
        for entry in dir.flatten() {
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else {
                continue;
            };
            let Some(rest) = name_str.strip_prefix("cpu") else {
                continue;
            };
            let Ok(cpu_id) = rest.parse::<usize>() else {
                continue;
            };
            let cap_path = entry.path().join("cpu_capacity");
            let Ok(text) = fs::read_to_string(cap_path) else {
                continue;
            };
            let Ok(cap) = text.trim().parse::<u32>() else {
                continue;
            };
            entries.push((cpu_id, cap));
        }
    }
    entries.sort_unstable_by_key(|&(cpu, _)| cpu);

    if entries.is_empty() {
        return CpuTopology {
            efficiency_cores: vec![0],
            performance_cores: Vec::new(),
            min_capacity: None,
            max_capacity: None,
        };
    }

    let min_cap = entries.iter().map(|&(_, c)| c).min().unwrap_or(0);
    let max_cap = entries.iter().map(|&(_, c)| c).max().unwrap_or(min_cap);

    let mut efficiency_cores = Vec::new();
    let mut performance_cores = Vec::new();
    for (cpu, cap) in entries {
        if cap == min_cap {
            efficiency_cores.push(cpu);
        } else {
            performance_cores.push(cpu);
        }
    }

    CpuTopology {
        efficiency_cores,
        performance_cores,
        min_capacity: Some(min_cap),
        max_capacity: Some(max_cap),
    }
}

/// Return the efficiency-core CPU indices suitable for pinning `ane-exec-worker`.
#[must_use]
pub fn discover_efficiency_cores() -> Vec<usize> {
    discover_cpu_topology().efficiency_cores
}

/// Pin the calling thread to `cpus` using Linux `sched_setaffinity(0, ...)`.
pub fn pin_current_thread_to_cpus(cpus: &[usize]) -> io::Result<()> {
    if cpus.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "cannot pin thread to empty CPU mask",
        ));
    }
    let mut mask = CpuSet::empty();
    let mut count = 0usize;
    for &cpu in cpus {
        if mask.set(cpu) {
            count += 1;
        }
    }
    if count == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "all requested CPU indices exceed CPU_SETSIZE (1024)",
        ));
    }
    // SAFETY: `mask` is a valid initialized `CpuSet` with size `size_of::<CpuSet>()`;
    // `pid = 0` targets the calling thread.
    let rc = unsafe { sched_setaffinity(0, core::mem::size_of::<CpuSet>(), &mask) };
    if rc < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

// ============================================================================
// Non-coherent DART flush cost-model island gate (Section 6.2.2 Catch #3)
// ============================================================================

/// Routing decision produced by [`IslandGate::evaluate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IslandDecision {
    /// Meets SRAM cap, `>=10 ms` island floor, and `<=10%` DART flush overhead.
    RouteToAne,
    /// Rejected because the working set exceeds safe on-chip SRAM (`<=30 MiB`).
    ExceedsSramCap {
        working_set_bytes: usize,
        cap_bytes: usize,
    },
    /// Rejected because island runtime is below the `10 ms` DART amortization floor.
    BelowIslandFloor {
        estimated_us: u64,
        min_island_us: u64,
    },
    /// Rejected because non-coherent DART flush tax exceeds the allowed budget (`>10%`).
    DartFlushTaxTooHigh {
        dart_flush_us: u64,
        estimated_us: u64,
        max_ratio_pct: u64,
    },
}

/// Cost-model partitioner gate enforcing H14G SRAM & DART flush amortization rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IslandGate {
    pub min_island_us: u64,
    pub max_flush_ratio_pct: u64,
    pub sram_cap_bytes: usize,
}

impl IslandGate {
    /// Default Apple M2 (`T8112` / H14G) gate: `>=10 ms`, `<=10%` DART tax, `<=30 MiB` SRAM.
    #[must_use]
    pub const fn m2_h14_default() -> Self {
        Self {
            min_island_us: H14_ISLAND_MIN_US,
            max_flush_ratio_pct: H14_DART_FLUSH_MAX_RATIO_PCT,
            sram_cap_bytes: H14_SAFE_SRAM_CAP_BYTES,
        }
    }

    /// Evaluate whether a candidate subgraph should execute on H14G ANE or stay on AMX/AGX.
    #[must_use]
    pub const fn evaluate(
        &self,
        estimated_us: u64,
        dart_flush_us: u64,
        working_set_bytes: usize,
    ) -> IslandDecision {
        if working_set_bytes > self.sram_cap_bytes {
            return IslandDecision::ExceedsSramCap {
                working_set_bytes,
                cap_bytes: self.sram_cap_bytes,
            };
        }
        if estimated_us < self.min_island_us {
            return IslandDecision::BelowIslandFloor {
                estimated_us,
                min_island_us: self.min_island_us,
            };
        }
        if dart_flush_us.saturating_mul(100)
            > estimated_us.saturating_mul(self.max_flush_ratio_pct)
        {
            return IslandDecision::DartFlushTaxTooHigh {
                dart_flush_us,
                estimated_us,
                max_ratio_pct: self.max_flush_ratio_pct,
            };
        }
        IslandDecision::RouteToAne
    }
}

impl Default for IslandGate {
    fn default() -> Self {
        Self::m2_h14_default()
    }
}

// ============================================================================
// Linux `eventfd` wakeup primitive (zero external crates)
// ============================================================================

/// Safe RAII wrapper around a non-blocking, close-on-exec Linux `eventfd`.
///
/// Used by `ane-exec-worker` to wake P-core AMX consumers or `epoll` loops the
/// moment a blocking `DRM_IOCTL_ANE_EXEC` returns.
#[derive(Debug)]
pub struct EventFd {
    fd: OwnedFd,
}

impl EventFd {
    /// Create a new `EFD_CLOEXEC | EFD_NONBLOCK` eventfd initialized to `0`.
    pub fn new() -> io::Result<Self> {
        // SAFETY: `eventfd` takes scalar arguments and returns a new fd or `-1`.
        let raw = unsafe { eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK) };
        if raw < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `raw` is a valid newly allocated file descriptor owned by this struct.
        let fd = unsafe { OwnedFd::from_raw_fd(raw) };
        Ok(Self { fd })
    }

    /// Increment the eventfd counter by `value` (typically `1`).
    pub fn signal(&self, value: u64) -> io::Result<()> {
        let bytes = value.to_ne_bytes();
        // SAFETY: `self.fd` is a valid open eventfd and `bytes` is an 8-byte buffer.
        let written = unsafe {
            write(
                self.fd.as_raw_fd(),
                bytes.as_ptr().cast::<c_void>(),
                bytes.len(),
            )
        };
        if written == bytes.len() as isize {
            Ok(())
        } else if written < 0 {
            Err(io::Error::last_os_error())
        } else {
            Err(io::Error::other("short write to eventfd"))
        }
    }

    /// Drain the accumulated counter without blocking; returns `Ok(0)` when empty.
    pub fn try_drain(&self) -> io::Result<u64> {
        let mut bytes = [0u8; 8];
        // SAFETY: `self.fd` is a valid open eventfd and `bytes` is a writable 8-byte buffer.
        let n = unsafe {
            read(
                self.fd.as_raw_fd(),
                bytes.as_mut_ptr().cast::<c_void>(),
                bytes.len(),
            )
        };
        if n == bytes.len() as isize {
            Ok(u64::from_ne_bytes(bytes))
        } else if n < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(EAGAIN) {
                Ok(0)
            } else {
                Err(err)
            }
        } else {
            Err(io::Error::other("short read from eventfd"))
        }
    }

    /// Borrow the underlying raw file descriptor for `poll`/`epoll` registration.
    #[must_use]
    pub fn as_raw_fd(&self) -> RawFd {
        self.fd.as_raw_fd()
    }
}

// ============================================================================
// Host timeline semaphore & EL0 AMX prep latch abstractions
// ============================================================================

/// Error type for [`PingPongBridge`] submissions, synchronization, and recovery.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BridgeError {
    /// Outgoing ABI payload failed pre-ioctl validation.
    InvalidAbi(AbiValidationError),
    /// Requested PingPong slot is still in flight; caller can use `slot.flip()`.
    SlotBusy(SlotId),
    /// Bridge worker has shut down and accepts no further jobs.
    Shutdown,
    /// Waiting on a Vulkan producer timeline timed out before `DRM_IOCTL_ANE_EXEC`.
    TimelineTimeout { target: u64, current: u64 },
    /// Waiting on the EL0 AMX prep latch timed out or was aborted.
    AmxPrepFailed(&'static str),
    /// Blocking `DRM_IOCTL_ANE_EXEC` failed with raw positive Linux `errno`.
    ExecErrno { errno: i32, generation: u64 },
    /// `hung_stop=1` recovery reload failed with raw positive Linux `errno`.
    ReloadErrno { errno: i32, generation: u64 },
    /// Per-session `hung_stop=1` reset cap reached (protects M2 `s2idle`/PMGR).
    HungResetCapExceeded { resets: u32, cap: u32 },
    /// Signaling the output `eventfd` or timeline failed.
    SignalFailed(String),
    /// Future/wait handle was polled or waited after its completion was already taken.
    AlreadyConsumed,
    /// `wait_timeout` elapsed before the E-core worker completed `DRM_IOCTL_ANE_EXEC`.
    WaitTimeout(SlotId),
}

impl fmt::Display for BridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidAbi(err) => write!(f, "invalid ANE UAPI job: {err}"),
            Self::SlotBusy(slot) => write!(f, "PingPong slot {slot:?} is already in flight"),
            Self::Shutdown => write!(f, "ANE PingPongBridge worker has shut down"),
            Self::TimelineTimeout { target, current } => {
                write!(f, "timeline wait timed out (target={target}, current={current})")
            }
            Self::AmxPrepFailed(reason) => write!(f, "AMX prep latch failed: {reason}"),
            Self::ExecErrno { errno, generation } => {
                write!(f, "DRM_IOCTL_ANE_EXEC failed (errno={errno}, gen={generation})")
            }
            Self::ReloadErrno { errno, generation } => {
                write!(f, "ANE program reload failed (errno={errno}, gen={generation})")
            }
            Self::HungResetCapExceeded { resets, cap } => write!(
                f,
                "hung_stop reset safety cap exceeded ({resets}/{cap} resets this session)"
            ),
            Self::SignalFailed(msg) => write!(f, "post-exec signal failed: {msg}"),
            Self::AlreadyConsumed => write!(f, "ExecFuture result already consumed"),
            Self::WaitTimeout(slot) => write!(f, "timed out waiting on PingPong slot {slot:?}"),
        }
    }
}

impl std::error::Error for BridgeError {}

impl From<AbiValidationError> for BridgeError {
    fn from(err: AbiValidationError) -> Self {
        Self::InvalidAbi(err)
    }
}

/// Host-side timeline semaphore bridge (`VK_KHR_timeline_semaphore` abstraction).
pub trait TimelineSync: Send + Sync {
    /// Read the current monotonic counter value.
    fn current(&self) -> u64;

    /// Block until the timeline counter reaches at least `target`.
    fn wait_until(&self, target: u64, timeout: Option<Duration>) -> Result<(), BridgeError>;

    /// Monotonically advance the timeline counter to `value` and wake waiters.
    fn signal(&self, value: u64) -> Result<(), BridgeError>;
}

/// Zero-dependency in-process timeline semaphore for host/Vulkan bridge & tests.
#[derive(Debug)]
pub struct SoftwareTimeline {
    value: Mutex<u64>,
    cvar: Condvar,
}

impl SoftwareTimeline {
    /// Construct a software timeline starting at `initial`.
    #[must_use]
    pub fn new(initial: u64) -> Self {
        Self {
            value: Mutex::new(initial),
            cvar: Condvar::new(),
        }
    }
}

impl Default for SoftwareTimeline {
    fn default() -> Self {
        Self::new(0)
    }
}

impl TimelineSync for SoftwareTimeline {
    fn current(&self) -> u64 {
        let guard = self.value.lock().unwrap_or_else(|e| e.into_inner());
        *guard
    }

    fn wait_until(&self, target: u64, timeout: Option<Duration>) -> Result<(), BridgeError> {
        let mut guard = self.value.lock().unwrap_or_else(|e| e.into_inner());
        if *guard >= target {
            return Ok(());
        }
        match timeout {
            None => {
                while *guard < target {
                    guard = self.cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
                }
                Ok(())
            }
            Some(limit) => {
                let deadline = Instant::now() + limit;
                while *guard < target {
                    let now = Instant::now();
                    if now >= deadline {
                        return Err(BridgeError::TimelineTimeout {
                            target,
                            current: *guard,
                        });
                    }
                    let remaining = deadline.saturating_duration_since(now);
                    let (next_guard, _) = self
                        .cvar
                        .wait_timeout(guard, remaining)
                        .unwrap_or_else(|e| e.into_inner());
                    guard = next_guard;
                }
                Ok(())
            }
        }
    }

    fn signal(&self, value: u64) -> Result<(), BridgeError> {
        let mut guard = self.value.lock().unwrap_or_else(|e| e.into_inner());
        if value > *guard {
            *guard = value;
            self.cvar.notify_all();
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LatchState {
    Pending,
    Ready,
    Aborted,
}

/// One-shot synchronization latch signaling that P-core EL0 AMX finished preparing
/// `va_in[slot]` before `ane-exec-worker` enters blocking `DRM_IOCTL_ANE_EXEC`.
#[derive(Debug)]
pub struct AmxReadyLatch {
    state: Mutex<LatchState>,
    cvar: Condvar,
}

impl AmxReadyLatch {
    /// Construct a latch in the pending state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Mutex::new(LatchState::Pending),
            cvar: Condvar::new(),
        }
    }

    /// Mark input buffer preparation complete and wake `ane-exec-worker`.
    pub fn mark_ready(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if *guard == LatchState::Pending {
            *guard = LatchState::Ready;
            self.cvar.notify_all();
        }
    }

    /// Abort waiting if the producer fails before preparing the input slot.
    pub fn abort(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if *guard == LatchState::Pending {
            *guard = LatchState::Aborted;
            self.cvar.notify_all();
        }
    }

    /// Returns `true` iff [`Self::mark_ready`] has been called.
    #[must_use]
    pub fn is_ready(&self) -> bool {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        *guard == LatchState::Ready
    }

    /// Block until ready, aborted, or `timeout` elapses.
    pub fn wait(&self, timeout: Option<Duration>) -> Result<(), BridgeError> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let deadline = timeout.map(|d| Instant::now() + d);
        loop {
            match *guard {
                LatchState::Ready => return Ok(()),
                LatchState::Aborted => {
                    return Err(BridgeError::AmxPrepFailed("producer aborted slot prep"));
                }
                LatchState::Pending => match deadline {
                    None => {
                        guard = self.cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
                    }
                    Some(end) => {
                        let now = Instant::now();
                        if now >= end {
                            return Err(BridgeError::AmxPrepFailed("timed out waiting for AMX prep"));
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
}

impl Default for AmxReadyLatch {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// ANE Backend / Executor trait (H14 ABI V2 live fd + CI mock backend)
// ============================================================================

/// Backend abstraction separating blocking ANE execution & `hung_stop=1` reload
/// from the async PingPong scheduler (allows plugging H16/H17 ABI V3 later).
pub trait AneExecutor: Send + 'static {
    /// ABI version implemented by this backend.
    fn abi_version(&self) -> AneAbiVersion {
        AneAbiVersion::V2
    }

    /// Execute a single synchronous ANE job.
    ///
    /// Returns `Ok(())` on completion, or `Err(positive_errno)` (e.g. `19` for
    /// `ENODEV`, `5` for `EIO` after a `hung_stop=1` firmware reset).
    fn exec(&mut self, cmd: &DrmAneExec, io: &[DrmAneExecIo]) -> Result<(), i32>;

    /// Reload program & process handles after a `hung_stop=1` device reset.
    ///
    /// Returns the refreshed `(prog_id, proc_id)` pair for `generation`.
    fn reload_program(
        &mut self,
        prog_id: u32,
        proc_id: u32,
        generation: u64,
    ) -> Result<(u32, u32), i32> {
        let _ = generation;
        Ok((prog_id, proc_id))
    }
}

fn ioctl_ptr<T>(fd: RawFd, req: IoctlReq, data: *mut T) -> io::Result<()> {
    // SAFETY: Caller supplies a valid open DRM accel fd and a properly aligned
    // `#[repr(C)]` struct matching the kernel UAPI request `req`.
    let rc = unsafe { ioctl(fd, req, data) };
    if rc < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct RetainedDrmProgram {
    sections: Vec<DrmAneSection>,
    generics: Vec<DrmAneGenericBind>,
}

/// Live `DRM_ANE_ABI_V2` ioctl driver bound to a caller-opened `/dev/accel/accelN` fd.
///
/// This type NEVER loads or unblacklists `ane_t6021`; callers must explicitly
/// supply an already-opened accel file descriptor (e.g., on an `ANE-Lab` boot).
/// Retains loaded `(sections, generics)` descriptors so [`AneExecutor::reload_program`]
/// can re-issue `DRM_IOCTL_ANE_PROG_LOAD` + `DRM_IOCTL_ANE_PROC_CREATE` after a
/// `hung_stop=1` firmware reset.
#[derive(Debug)]
pub struct LiveDrmAneExecutor {
    fd: OwnedFd,
    allow_synthetic_h14x_shim: bool,
    programs_by_prog: Mutex<HashMap<u32, RetainedDrmProgram>>,
    procs_to_prog: Mutex<HashMap<(u32, u32), u32>>,
}

impl LiveDrmAneExecutor {
    /// Wrap an already-opened `/dev/accel/accelN` file descriptor.
    #[must_use]
    pub fn from_owned_fd(fd: OwnedFd) -> Self {
        Self {
            fd,
            allow_synthetic_h14x_shim: false,
            programs_by_prog: Mutex::new(HashMap::new()),
            procs_to_prog: Mutex::new(HashMap::new()),
        }
    }

    /// Opt-in to allowing synthetic clean-room `"H14X"` IR containers when targeting a
    /// compatible kernel/simulator shim (default `false`: rejects synthetic `"H14X"`).
    #[must_use]
    pub fn with_synthetic_h14x_shim(mut self, allow: bool) -> Self {
        self.allow_synthetic_h14x_shim = allow;
        self
    }

    /// Borrow the underlying accel raw fd.
    #[must_use]
    pub fn as_raw_fd(&self) -> RawFd {
        self.fd.as_raw_fd()
    }

    /// Query `DRM_IOCTL_ANE_GET_CAPS` and validate the H14G `DRM_ANE_ABI_V2` layout.
    pub fn get_caps(&self) -> io::Result<DrmAneGetCaps> {
        let mut caps = DrmAneGetCaps::new();
        ioctl_ptr(self.fd.as_raw_fd(), DRM_IOCTL_ANE_GET_CAPS, &mut caps)?;
        caps.validate_h14_v2_response()
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err.to_string()))?;
        Ok(caps)
    }

    /// Allocate a zero-copy `BO_INIT` buffer (`0%` Honeykrisp GPU GEM).
    pub fn bo_init(&self, size: u64) -> io::Result<DrmAneBoInit> {
        let mut req = DrmAneBoInit::new(size);
        req.validate_request()
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidInput, err.to_string()))?;
        ioctl_ptr(self.fd.as_raw_fd(), DRM_IOCTL_ANE_BO_INIT, &mut req)?;
        Ok(req)
    }

    /// Free a previously allocated BO handle via `DRM_IOCTL_ANE_BO_FREE`.
    pub fn bo_free(&self, handle: u32) -> io::Result<()> {
        let mut req = DrmAneBoFree::new(handle);
        req.validate_request()
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidInput, err.to_string()))?;
        ioctl_ptr(self.fd.as_raw_fd(), DRM_IOCTL_ANE_BO_FREE, &mut req)
    }

    /// Load `1..=9` firmware program sections via `DRM_IOCTL_ANE_PROG_LOAD`, rejecting
    /// clean-room `"H14X"` containers unless [`Self::with_synthetic_h14x_shim`] was enabled.
    pub fn prog_load_with_format(
        &self,
        format: pingpong_runtime::ProgramFormat,
        sections: &[DrmAneSection],
        generics: &[DrmAneGenericBind],
    ) -> io::Result<u32> {
        if !self.allow_synthetic_h14x_shim
            && format == pingpong_runtime::ProgramFormat::OpenH14IrContainer
        {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "LiveDrmAneExecutor rejects clean-room \"H14X\" IR containers; Apple Mach-O HWX firmware is required unless targeting a simulator shim",
            ));
        }
        self.prog_load(sections, generics)
    }

    /// Load `1..=9` firmware program sections via `DRM_IOCTL_ANE_PROG_LOAD`, retaining
    /// the descriptor slices for `hung_stop=1` reload recovery.
    pub fn prog_load(
        &self,
        sections: &[DrmAneSection],
        generics: &[DrmAneGenericBind],
    ) -> io::Result<u32> {
        for sec in sections {
            sec.validate()
                .map_err(|err| io::Error::new(io::ErrorKind::InvalidInput, err.to_string()))?;
        }
        for bind in generics {
            bind.validate()
                .map_err(|err| io::Error::new(io::ErrorKind::InvalidInput, err.to_string()))?;
        }
        let mut req = DrmAneProgLoad::from_slices(sections, generics);
        req.validate_request()
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidInput, err.to_string()))?;
        ioctl_ptr(self.fd.as_raw_fd(), DRM_IOCTL_ANE_PROG_LOAD, &mut req)?;
        let mut progs = self
            .programs_by_prog
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        progs.insert(
            req.prog_id_out,
            RetainedDrmProgram {
                sections: sections.to_vec(),
                generics: generics.to_vec(),
            },
        );
        Ok(req.prog_id_out)
    }

    /// Create an ANE process handle from a loaded `prog_id` via `DRM_IOCTL_ANE_PROC_CREATE`.
    pub fn proc_create(&self, prog_id: u32) -> io::Result<u32> {
        let mut req = DrmAneProcCreate::new(prog_id);
        ioctl_ptr(self.fd.as_raw_fd(), DRM_IOCTL_ANE_PROC_CREATE, &mut req)?;
        let mut procs = self
            .procs_to_prog
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        procs.insert((prog_id, req.proc_id_out), prog_id);
        Ok(req.proc_id_out)
    }

    /// Drop retained reload metadata for `(prog_id, proc_id)` once unloaded.
    pub fn unload_program(&self, prog_id: u32, proc_id: u32) -> bool {
        let mut procs = self
            .procs_to_prog
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let removed = procs.remove(&(prog_id, proc_id)).is_some();
        let still_referenced = procs.values().any(|&p| p == prog_id);
        drop(procs);
        if removed && !still_referenced {
            let mut progs = self
                .programs_by_prog
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            progs.remove(&prog_id);
        }
        removed
    }
}

impl AneExecutor for LiveDrmAneExecutor {
    fn exec(&mut self, cmd: &DrmAneExec, io: &[DrmAneExecIo]) -> Result<(), i32> {
        let mut live_cmd = DrmAneExec::from_io_slice(
            cmd.prog_id,
            cmd.proc_id,
            cmd.priority,
            cmd.timeout_ms,
            io,
        );
        if live_cmd.validate_request().is_err() {
            return Err(22); // EINVAL
        }
        for entry in io {
            if entry.validate().is_err() {
                return Err(22);
            }
        }
        ioctl_ptr(self.fd.as_raw_fd(), DRM_IOCTL_ANE_EXEC, &mut live_cmd)
            .map_err(|err| err.raw_os_error().unwrap_or(EIO))
    }

    fn reload_program(
        &mut self,
        prog_id: u32,
        proc_id: u32,
        _generation: u64,
    ) -> Result<(u32, u32), i32> {
        let lookup_prog_id = {
            let procs = self
                .procs_to_prog
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            procs.get(&(prog_id, proc_id)).copied().unwrap_or(prog_id)
        };
        let retained = {
            let progs = self
                .programs_by_prog
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            progs.get(&lookup_prog_id).cloned().ok_or(22)? // EINVAL: unknown program
        };
        let new_prog_id = self
            .prog_load(&retained.sections, &retained.generics)
            .map_err(|err| err.raw_os_error().unwrap_or(EIO))?;
        let new_proc_id = self
            .proc_create(new_prog_id)
            .map_err(|err| err.raw_os_error().unwrap_or(EIO))?;
        if (new_prog_id, new_proc_id) != (prog_id, proc_id) {
            self.unload_program(prog_id, proc_id);
        }
        Ok((new_prog_id, new_proc_id))
    }
}

/// Deterministic mock executor for offline/KVM CI & unit tests (zero ANE hardware).
#[derive(Debug)]
pub struct MockAneExecutor {
    simulated_latency: Duration,
    injected_outcomes: VecDeque<Option<i32>>,
    executed: Arc<Mutex<Vec<(u32, u32, usize)>>>,
    reloads: Arc<Mutex<Vec<(u32, u32, u64)>>>,
}

impl MockAneExecutor {
    /// Construct a mock executor with fixed per-call latency.
    #[must_use]
    pub fn new(simulated_latency: Duration) -> Self {
        Self {
            simulated_latency,
            injected_outcomes: VecDeque::new(),
            executed: Arc::new(Mutex::new(Vec::new())),
            reloads: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Queue per-call outcomes: `Some(positive_errno)` fails that `exec` attempt
    /// (e.g. `19` = `ENODEV`, `5` = `EIO`), while `None` lets that attempt succeed.
    #[must_use]
    pub fn with_injected_outcomes(
        mut self,
        outcomes: impl IntoIterator<Item = Option<i32>>,
    ) -> Self {
        self.injected_outcomes.extend(outcomes);
        self
    }

    /// Shared handle to observe `(prog_id, proc_id, io_len)` calls that succeeded.
    #[must_use]
    pub fn executed_log(&self) -> Arc<Mutex<Vec<(u32, u32, usize)>>> {
        Arc::clone(&self.executed)
    }

    /// Shared handle to observe `(old_prog, old_proc, generation)` reload calls.
    #[must_use]
    pub fn reload_log(&self) -> Arc<Mutex<Vec<(u32, u32, u64)>>> {
        Arc::clone(&self.reloads)
    }
}

impl AneExecutor for MockAneExecutor {
    fn exec(&mut self, cmd: &DrmAneExec, io: &[DrmAneExecIo]) -> Result<(), i32> {
        if !self.simulated_latency.is_zero() {
            thread::sleep(self.simulated_latency);
        }
        if let Some(Some(errno)) = self.injected_outcomes.pop_front() {
            return Err(errno);
        }
        let mut log = self.executed.lock().unwrap_or_else(|e| e.into_inner());
        log.push((cmd.prog_id, cmd.proc_id, io.len()));
        Ok(())
    }

    fn reload_program(
        &mut self,
        prog_id: u32,
        proc_id: u32,
        generation: u64,
    ) -> Result<(u32, u32), i32> {
        let mut log = self.reloads.lock().unwrap_or_else(|e| e.into_inner());
        log.push((prog_id, proc_id, generation));
        let gen_u32 = generation as u32;
        Ok((prog_id.wrapping_add(100 * gen_u32), proc_id.wrapping_add(gen_u32)))
    }
}

// ============================================================================
// Double-buffered PingPong slots, ExecJob, ExecFuture & E-core worker bridge
// ============================================================================

/// Double-buffered slot identifier (`PingPongSlot[0..2]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum SlotId {
    Slot0 = 0,
    Slot1 = 1,
}

impl SlotId {
    /// Array index (`0` or `1`).
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Return the opposite ping-pong slot (`Slot0 <-> Slot1`).
    #[must_use]
    pub const fn flip(self) -> Self {
        match self {
            Self::Slot0 => Self::Slot1,
            Self::Slot1 => Self::Slot0,
        }
    }
}

/// One ANE execution request targeting a [`SlotId`] with optional AMX/Vulkan sync hooks.
pub struct ExecJob {
    pub slot: SlotId,
    pub prog_id: u32,
    pub proc_id: u32,
    pub priority: u32,
    pub timeout_ms: u32,
    pub io: Vec<DrmAneExecIo>,
    pub wait_timeline: Option<(Arc<dyn TimelineSync>, u64)>,
    pub amx_ready: Option<Arc<AmxReadyLatch>>,
    pub signal_timeline: Option<(Arc<dyn TimelineSync>, u64)>,
    pub wakeup_eventfd: Option<Arc<EventFd>>,
}

impl ExecJob {
    /// Construct a valid default-priority (`4`), default-timeout (`0` -> `5000 ms`) job.
    #[must_use]
    pub fn new(slot: SlotId, prog_id: u32, proc_id: u32, io: Vec<DrmAneExecIo>) -> Self {
        Self {
            slot,
            prog_id,
            proc_id,
            priority: DRM_ANE_EXEC_PRIORITY_MIN + 2,
            timeout_ms: 0,
            io,
            wait_timeline: None,
            amx_ready: None,
            signal_timeline: None,
            wakeup_eventfd: None,
        }
    }

    /// Override `drm_ane_exec.priority` (`2..=7`).
    #[must_use]
    pub fn with_priority(mut self, priority: u32) -> Self {
        self.priority = priority;
        self
    }

    /// Override `drm_ane_exec.timeout_ms` (`0..=5000`; `0` uses `5000 ms`).
    #[must_use]
    pub fn with_timeout_ms(mut self, timeout_ms: u32) -> Self {
        self.timeout_ms = timeout_ms;
        self
    }

    /// Attach a Vulkan producer timeline (`sem_agx_to_ane`) value to wait for before `EXEC`.
    #[must_use]
    pub fn with_wait_timeline(mut self, timeline: Arc<dyn TimelineSync>, value: u64) -> Self {
        self.wait_timeline = Some((timeline, value));
        self
    }

    /// Attach an EL0 AMX input-preparation latch to wait for before `EXEC`.
    #[must_use]
    pub fn with_amx_ready(mut self, latch: Arc<AmxReadyLatch>) -> Self {
        self.amx_ready = Some(latch);
        self
    }

    /// Attach a Vulkan consumer timeline (`sem_ane_to_agx`) value to signal after `EXEC`.
    #[must_use]
    pub fn with_signal_timeline(mut self, timeline: Arc<dyn TimelineSync>, value: u64) -> Self {
        self.signal_timeline = Some((timeline, value));
        self
    }

    /// Attach a Linux [`EventFd`] to wake P-core AMX / `epoll` consumers after `EXEC`.
    #[must_use]
    pub fn with_wakeup_eventfd(mut self, efd: Arc<EventFd>) -> Self {
        self.wakeup_eventfd = Some(efd);
        self
    }

    /// Validate all `DRM_ANE_ABI_V2` constraints before submitting to the worker queue.
    pub fn validate(&self) -> Result<(), AbiValidationError> {
        let cmd = DrmAneExec::from_io_slice(
            self.prog_id,
            self.proc_id,
            self.priority,
            self.timeout_ms,
            &self.io,
        );
        cmd.validate_request()?;
        for entry in &self.io {
            entry.validate()?;
        }
        Ok(())
    }
}

/// Completion receipt returned by [`ExecFuture`] once `DRM_IOCTL_ANE_EXEC` finishes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecReceipt {
    pub slot: SlotId,
    pub prog_id: u32,
    pub proc_id: u32,
    pub fw_generation: u64,
    pub retried_after_reset: bool,
    pub exec_duration: Duration,
}

enum CompletionSlot {
    Pending,
    Ready(Result<ExecReceipt, BridgeError>),
    Consumed,
}

struct CompletionInner {
    slot: CompletionSlot,
    waker: Option<Waker>,
}

struct SlotCompletion {
    inner: Mutex<CompletionInner>,
    cvar: Condvar,
}

impl SlotCompletion {
    fn new() -> Self {
        Self {
            inner: Mutex::new(CompletionInner {
                slot: CompletionSlot::Pending,
                waker: None,
            }),
            cvar: Condvar::new(),
        }
    }

    fn complete(&self, result: Result<ExecReceipt, BridgeError>) {
        let waker = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.slot = CompletionSlot::Ready(result);
            self.cvar.notify_all();
            guard.waker.take()
        };
        if let Some(w) = waker {
            w.wake();
        }
    }
}

/// Non-blocking completion handle & Rust [`Future`] for one in-flight PingPong slot.
pub struct ExecFuture {
    slot: SlotId,
    completion: Arc<SlotCompletion>,
}

impl ExecFuture {
    /// Return the [`SlotId`] occupied by this execution.
    #[must_use]
    pub const fn slot(&self) -> SlotId {
        self.slot
    }

    /// Non-blocking readiness check.
    #[must_use]
    pub fn is_ready(&self) -> bool {
        let guard = self.completion.inner.lock().unwrap_or_else(|e| e.into_inner());
        matches!(guard.slot, CompletionSlot::Ready(_))
    }

    /// Non-blocking channel-style receive; returns `None` while still in flight.
    pub fn try_recv(&mut self) -> Option<Result<ExecReceipt, BridgeError>> {
        let mut guard = self.completion.inner.lock().unwrap_or_else(|e| e.into_inner());
        match core::mem::replace(&mut guard.slot, CompletionSlot::Pending) {
            CompletionSlot::Pending => None,
            CompletionSlot::Ready(res) => {
                guard.slot = CompletionSlot::Consumed;
                Some(res)
            }
            CompletionSlot::Consumed => {
                guard.slot = CompletionSlot::Consumed;
                Some(Err(BridgeError::AlreadyConsumed))
            }
        }
    }

    /// Block the current thread until the E-core worker finishes this job.
    pub fn wait(self) -> Result<ExecReceipt, BridgeError> {
        let mut guard = self.completion.inner.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            match core::mem::replace(&mut guard.slot, CompletionSlot::Pending) {
                CompletionSlot::Pending => {
                    guard = self
                        .completion
                        .cvar
                        .wait(guard)
                        .unwrap_or_else(|e| e.into_inner());
                }
                CompletionSlot::Ready(res) => {
                    guard.slot = CompletionSlot::Consumed;
                    return res;
                }
                CompletionSlot::Consumed => {
                    guard.slot = CompletionSlot::Consumed;
                    return Err(BridgeError::AlreadyConsumed);
                }
            }
        }
    }

    /// Block up to `timeout` waiting for the E-core worker to finish this job.
    pub fn wait_timeout(self, timeout: Duration) -> Result<ExecReceipt, BridgeError> {
        let deadline = Instant::now() + timeout;
        let mut guard = self.completion.inner.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            match core::mem::replace(&mut guard.slot, CompletionSlot::Pending) {
                CompletionSlot::Pending => {
                    let now = Instant::now();
                    if now >= deadline {
                        return Err(BridgeError::WaitTimeout(self.slot));
                    }
                    let (next_guard, _) = self
                        .completion
                        .cvar
                        .wait_timeout(guard, deadline.saturating_duration_since(now))
                        .unwrap_or_else(|e| e.into_inner());
                    guard = next_guard;
                }
                CompletionSlot::Ready(res) => {
                    guard.slot = CompletionSlot::Consumed;
                    return res;
                }
                CompletionSlot::Consumed => {
                    guard.slot = CompletionSlot::Consumed;
                    return Err(BridgeError::AlreadyConsumed);
                }
            }
        }
    }
}

impl Future for ExecFuture {
    type Output = Result<ExecReceipt, BridgeError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut guard = self.completion.inner.lock().unwrap_or_else(|e| e.into_inner());
        match core::mem::replace(&mut guard.slot, CompletionSlot::Pending) {
            CompletionSlot::Pending => {
                guard.waker = Some(cx.waker().clone());
                Poll::Pending
            }
            CompletionSlot::Ready(res) => {
                guard.slot = CompletionSlot::Consumed;
                Poll::Ready(res)
            }
            CompletionSlot::Consumed => {
                guard.slot = CompletionSlot::Consumed;
                Poll::Ready(Err(BridgeError::AlreadyConsumed))
            }
        }
    }
}

/// Configuration for [`PingPongBridge`].
#[derive(Debug, Clone)]
pub struct BridgeConfig {
    /// Pin the `ane-exec-worker` thread to discovered M2 E-cores (`cpu_capacity` min).
    pub pin_to_ecores: bool,
    /// Per-session `hung_stop=1` recovery cap (default: `10`).
    pub max_hung_resets: u32,
    /// Maximum time the worker waits on producer timeline / AMX prep latches.
    pub producer_wait_timeout: Option<Duration>,
}

impl Default for BridgeConfig {
    fn default() -> Self {
        Self {
            pin_to_ecores: true,
            max_hung_resets: H14_MAX_HUNG_RESETS_PER_SESSION,
            producer_wait_timeout: Some(Duration::from_millis(5000)),
        }
    }
}

struct WorkItem {
    job: ExecJob,
    completion: Arc<SlotCompletion>,
}

struct QueueState {
    items: VecDeque<WorkItem>,
    shutdown: bool,
}

struct BridgeShared {
    queue: Mutex<QueueState>,
    queue_cvar: Condvar,
    slot_states: [AtomicU8; 2],
    next_slot_cursor: AtomicU8,
    fw_generation: AtomicU64,
    hung_resets: AtomicU32,
    completed_jobs: AtomicU64,
    shutting_down: AtomicBool,
    max_hung_resets: u32,
    producer_wait_timeout: Option<Duration>,
}

/// Double-buffered PingPong E-core worker-thread bridge for synchronous ANE execution.
pub struct PingPongBridge {
    shared: Arc<BridgeShared>,
    abi_version: AneAbiVersion,
    pinned_cpus: Vec<usize>,
    worker: Option<JoinHandle<()>>,
}

impl PingPongBridge {
    /// Spawn `"ane-exec-worker"` on the efficiency cores and return a ready bridge.
    pub fn spawn<E: AneExecutor>(executor: E, config: BridgeConfig) -> io::Result<Self> {
        let abi_version = executor.abi_version();
        let target_ecores = if config.pin_to_ecores {
            discover_efficiency_cores()
        } else {
            Vec::new()
        };

        let shared = Arc::new(BridgeShared {
            queue: Mutex::new(QueueState {
                items: VecDeque::with_capacity(2),
                shutdown: false,
            }),
            queue_cvar: Condvar::new(),
            slot_states: [AtomicU8::new(SLOT_IDLE), AtomicU8::new(SLOT_IDLE)],
            next_slot_cursor: AtomicU8::new(0),
            fw_generation: AtomicU64::new(1),
            hung_resets: AtomicU32::new(0),
            completed_jobs: AtomicU64::new(0),
            shutting_down: AtomicBool::new(false),
            max_hung_resets: config.max_hung_resets,
            producer_wait_timeout: config.producer_wait_timeout,
        });

        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<Vec<usize>>(1);
        let worker_shared = Arc::clone(&shared);

        let handle = thread::Builder::new()
            .name("ane-exec-worker".to_string())
            .spawn(move || {
                let pinned = if !target_ecores.is_empty()
                    && pin_current_thread_to_cpus(&target_ecores).is_ok()
                {
                    target_ecores
                } else {
                    Vec::new()
                };
                let _ = ready_tx.send(pinned);
                worker_loop(executor, worker_shared);
            })?;

        let pinned_cpus = ready_rx.recv().unwrap_or_default();

        Ok(Self {
            shared,
            abi_version,
            pinned_cpus,
            worker: Some(handle),
        })
    }

    /// Submit `job` non-blockingly onto its target [`SlotId`] (`Slot0` or `Slot1`).
    ///
    /// Fails immediately with [`BridgeError::SlotBusy`] if that slot is still in flight,
    /// or [`BridgeError::InvalidAbi`] if any UAPI field violates `DRM_ANE_ABI_V2`.
    pub fn submit(&self, job: ExecJob) -> Result<ExecFuture, BridgeError> {
        job.validate()?;
        if self.shared.shutting_down.load(Ordering::Acquire) {
            return Err(BridgeError::Shutdown);
        }

        let slot = job.slot;
        let idx = slot.index();
        self.shared.slot_states[idx]
            .compare_exchange(SLOT_IDLE, SLOT_IN_FLIGHT, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| BridgeError::SlotBusy(slot))?;

        let completion = Arc::new(SlotCompletion::new());
        {
            let mut guard = self.shared.queue.lock().unwrap_or_else(|e| e.into_inner());
            if guard.shutdown {
                self.shared.slot_states[idx].store(SLOT_IDLE, Ordering::Release);
                return Err(BridgeError::Shutdown);
            }
            guard.items.push_back(WorkItem {
                job,
                completion: Arc::clone(&completion),
            });
            self.shared.queue_cvar.notify_one();
        }

        self.shared
            .next_slot_cursor
            .store(slot.flip().index() as u8, Ordering::Release);

        Ok(ExecFuture { slot, completion })
    }

    /// Pick the next idle ping-pong slot without blocking (`None` if both are in flight).
    #[must_use]
    pub fn next_idle_slot(&self) -> Option<SlotId> {
        let preferred = if self.shared.next_slot_cursor.load(Ordering::Acquire) == 0 {
            SlotId::Slot0
        } else {
            SlotId::Slot1
        };
        if !self.slot_busy(preferred) {
            Some(preferred)
        } else if !self.slot_busy(preferred.flip()) {
            Some(preferred.flip())
        } else {
            None
        }
    }

    /// Returns `true` iff `slot` currently has an in-flight execution.
    #[must_use]
    pub fn slot_busy(&self, slot: SlotId) -> bool {
        self.shared.slot_states[slot.index()].load(Ordering::Acquire) != SLOT_IDLE
    }

    /// Current firmware generation epoch (starts at `1`, increments on `hung_stop=1` recovery).
    #[must_use]
    pub fn fw_generation(&self) -> u64 {
        self.shared.fw_generation.load(Ordering::Acquire)
    }

    /// Total `hung_stop=1` recoveries triggered during this bridge session.
    #[must_use]
    pub fn hung_reset_count(&self) -> u32 {
        self.shared.hung_resets.load(Ordering::Acquire)
    }

    /// Total successfully completed ANE jobs.
    #[must_use]
    pub fn completed_jobs(&self) -> u64 {
        self.shared.completed_jobs.load(Ordering::Acquire)
    }

    /// CPU indices the `ane-exec-worker` thread was successfully pinned to.
    #[must_use]
    pub fn pinned_cpus(&self) -> &[usize] {
        &self.pinned_cpus
    }

    /// ABI version reported by the underlying [`AneExecutor`].
    #[must_use]
    pub const fn abi_version(&self) -> AneAbiVersion {
        self.abi_version
    }
}

impl Drop for PingPongBridge {
    fn drop(&mut self) {
        self.shared.shutting_down.store(true, Ordering::Release);
        {
            let mut guard = self.shared.queue.lock().unwrap_or_else(|e| e.into_inner());
            guard.shutdown = true;
            self.shared.queue_cvar.notify_all();
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

fn worker_loop<E: AneExecutor>(mut executor: E, shared: Arc<BridgeShared>) {
    loop {
        let item = {
            let mut guard = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(next) = guard.items.pop_front() {
                    break Some(next);
                }
                if guard.shutdown {
                    break None;
                }
                guard = shared
                    .queue_cvar
                    .wait(guard)
                    .unwrap_or_else(|e| e.into_inner());
            }
        };

        let Some(WorkItem { job, completion }) = item else {
            break;
        };

        let slot = job.slot;
        let result = execute_one_job(&mut executor, &shared, job);

        // Release the PingPong slot BEFORE waking the caller so immediate resubmission
        // onto the completed slot never observes a spurious SlotBusy race.
        shared.slot_states[slot.index()].store(SLOT_IDLE, Ordering::Release);
        completion.complete(result);
    }
}

fn execute_one_job<E: AneExecutor>(
    executor: &mut E,
    shared: &BridgeShared,
    mut job: ExecJob,
) -> Result<ExecReceipt, BridgeError> {
    if let Some((ref timeline, target)) = job.wait_timeline {
        timeline.wait_until(target, shared.producer_wait_timeout)?;
    }
    if let Some(ref latch) = job.amx_ready {
        latch.wait(shared.producer_wait_timeout)?;
    }

    let start = Instant::now();
    let mut cmd = DrmAneExec::from_io_slice(
        job.prog_id,
        job.proc_id,
        job.priority,
        job.timeout_ms,
        &job.io,
    );

    let mut retried_after_reset = false;
    match executor.exec(&cmd, &job.io) {
        Ok(()) => {}
        Err(errno) if errno == ENODEV || errno == EIO => {
            let prev_resets = shared.hung_resets.fetch_add(1, Ordering::AcqRel);
            let next_resets = prev_resets.saturating_add(1);
            if next_resets > shared.max_hung_resets {
                shared.hung_resets.store(shared.max_hung_resets, Ordering::Release);
                return Err(BridgeError::HungResetCapExceeded {
                    resets: prev_resets,
                    cap: shared.max_hung_resets,
                });
            }
            let new_gen = shared.fw_generation.fetch_add(1, Ordering::AcqRel) + 1;
            let (new_prog, new_proc) = executor
                .reload_program(job.prog_id, job.proc_id, new_gen)
                .map_err(|reload_err| BridgeError::ReloadErrno {
                    errno: reload_err,
                    generation: new_gen,
                })?;
            job.prog_id = new_prog;
            job.proc_id = new_proc;
            cmd = DrmAneExec::from_io_slice(
                job.prog_id,
                job.proc_id,
                job.priority,
                job.timeout_ms,
                &job.io,
            );
            executor
                .exec(&cmd, &job.io)
                .map_err(|retry_err| BridgeError::ExecErrno {
                    errno: retry_err,
                    generation: new_gen,
                })?;
            retried_after_reset = true;
        }
        Err(errno) => {
            return Err(BridgeError::ExecErrno {
                errno,
                generation: shared.fw_generation.load(Ordering::Acquire),
            });
        }
    }

    let exec_duration = start.elapsed();
    let fw_generation = shared.fw_generation.load(Ordering::Acquire);
    shared.completed_jobs.fetch_add(1, Ordering::AcqRel);

    if let Some((ref timeline, value)) = job.signal_timeline {
        timeline.signal(value)?;
    }
    if let Some(ref efd) = job.wakeup_eventfd {
        efd.signal(1)
            .map_err(|err| BridgeError::SignalFailed(format!("eventfd: {err}")))?;
    }

    Ok(ExecReceipt {
        slot: job.slot,
        prog_id: job.prog_id,
        proc_id: job.proc_id,
        fw_generation,
        retried_after_reset,
        exec_duration,
    })
}

// ============================================================================
// Zero-dependency single-future executor (`block_on`)
// ============================================================================

struct ThreadWaker {
    thread: thread::Thread,
}

impl Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.thread.unpark();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.thread.unpark();
    }
}

/// Drive any Rust [`Future`] to completion on the current thread with zero crates.
pub fn block_on<F: Future>(future: F) -> F::Output {
    let waker = Waker::from(Arc::new(ThreadWaker {
        thread: thread::current(),
    }));
    let mut cx = Context::from_waker(&waker);
    let mut future = core::pin::pin!(future);
    loop {
        match future.as_mut().poll(&mut cx) {
            Poll::Ready(output) => return output,
            Poll::Pending => thread::park(),
        }
    }
}

// ============================================================================
// Unit tests (100% read-only / mock; never loads or touches `ane_t6021`)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use ane_abi::{UDMABUF_DEV_MAJOR, UDMABUF_DEV_MINOR};

    fn sample_io(handle: u32) -> Vec<DrmAneExecIo> {
        vec![
            DrmAneExecIo::new(0, handle, 1, 65_536),
            DrmAneExecIo::new(1, handle + 1, 2, 65_536),
        ]
    }

    #[test]
    fn ping_pong_overlaps_two_slots_and_completes_via_future() {
        let mock = MockAneExecutor::new(Duration::from_millis(2));
        let log = mock.executed_log();
        let bridge = PingPongBridge::spawn(mock, BridgeConfig::default()).expect("spawn bridge");
        assert_eq!(bridge.abi_version(), AneAbiVersion::V2);
        assert_eq!(bridge.next_idle_slot(), Some(SlotId::Slot0));

        // Gate Slot 0 on a deterministic AMX latch so slot occupancy checks never race.
        let gate0 = Arc::new(AmxReadyLatch::new());
        let f0 = bridge
            .submit(
                ExecJob::new(SlotId::Slot0, 10, 20, sample_io(1))
                    .with_amx_ready(Arc::clone(&gate0)),
            )
            .expect("submit slot 0");
        assert!(bridge.slot_busy(SlotId::Slot0));
        assert_eq!(bridge.next_idle_slot(), Some(SlotId::Slot1));

        // Duplicate submission to occupied Slot 0 must fail non-blockingly.
        let dup = bridge.submit(ExecJob::new(SlotId::Slot0, 10, 20, sample_io(1)));
        assert!(matches!(dup, Err(BridgeError::SlotBusy(SlotId::Slot0))));

        let f1 = bridge
            .submit(ExecJob::new(SlotId::Slot1, 11, 21, sample_io(3)))
            .expect("submit slot 1");
        assert_eq!(bridge.next_idle_slot(), None);

        // Release Slot 0 latch and drive Slot 0 via real Future::poll + Waker (`block_on`).
        gate0.mark_ready();
        let r0 = block_on(f0).expect("slot 0 future");
        assert_eq!(r0.slot, SlotId::Slot0);
        assert_eq!(r0.prog_id, 10);
        assert_eq!(r0.fw_generation, 1);
        assert!(!r0.retried_after_reset);

        // Slot 0 was released BEFORE wake, so immediate resubmission succeeds!
        let f0_again = bridge
            .submit(ExecJob::new(SlotId::Slot0, 12, 22, sample_io(5)))
            .expect("resubmit slot 0");

        let r1 = f1.wait().expect("slot 1 wait");
        let r2 = block_on(f0_again).expect("slot 0 second future");

        assert_eq!(r1.slot, SlotId::Slot1);
        assert_eq!(r2.prog_id, 12);
        assert_eq!(bridge.completed_jobs(), 3);
        assert_eq!(log.lock().unwrap().len(), 3);
    }

    #[test]
    fn timeline_amx_latch_and_eventfd_bridge_end_to_end() {
        let mock = MockAneExecutor::new(Duration::from_millis(2));
        let bridge = PingPongBridge::spawn(mock, BridgeConfig::default()).expect("spawn bridge");

        let agx_to_ane = Arc::new(SoftwareTimeline::new(0));
        let ane_to_agx = Arc::new(SoftwareTimeline::new(0));
        let amx_latch = Arc::new(AmxReadyLatch::new());
        let wakeup_efd = Arc::new(EventFd::new().expect("create eventfd"));

        let job = ExecJob::new(SlotId::Slot0, 7, 9, sample_io(10))
            .with_wait_timeline(Arc::clone(&agx_to_ane) as Arc<dyn TimelineSync>, 42)
            .with_amx_ready(Arc::clone(&amx_latch))
            .with_signal_timeline(Arc::clone(&ane_to_agx) as Arc<dyn TimelineSync>, 43)
            .with_wakeup_eventfd(Arc::clone(&wakeup_efd));

        let mut fut = bridge.submit(job).expect("submit gated job");
        assert!(fut.try_recv().is_none());
        assert_eq!(ane_to_agx.current(), 0);
        assert_eq!(wakeup_efd.try_drain().expect("drain empty efd"), 0);

        // Release Vulkan producer timeline + EL0 AMX prep latch.
        agx_to_ane.signal(42).expect("signal agx_to_ane");
        amx_latch.mark_ready();

        let receipt = block_on(fut).expect("gated job completed");
        assert_eq!(receipt.slot, SlotId::Slot0);
        assert_eq!(ane_to_agx.current(), 43);
        assert_eq!(wakeup_efd.try_drain().expect("drain signaled efd"), 1);
    }

    #[test]
    fn hung_stop_recovery_bumps_generation_and_enforces_reset_cap() {
        // Per-attempt outcomes:
        //   job 1: ENODEV -> reload (gen 2) -> Ok
        //   job 2: EIO    -> reload (gen 3) -> Ok
        //   job 3: ENODEV -> trips max_hung_resets cap (2/2)!
        let mock = MockAneExecutor::new(Duration::ZERO).with_injected_outcomes([
            Some(ENODEV),
            None,
            Some(EIO),
            None,
            Some(ENODEV),
        ]);
        let reloads = mock.reload_log();
        let cfg = BridgeConfig {
            max_hung_resets: 2,
            ..BridgeConfig::default()
        };
        let bridge = PingPongBridge::spawn(mock, cfg).expect("spawn bridge");

        let r1 = bridge
            .submit(ExecJob::new(SlotId::Slot0, 1, 2, sample_io(1)))
            .expect("submit 1")
            .wait()
            .expect("recover from ENODEV");
        assert!(r1.retried_after_reset);
        assert_eq!(r1.fw_generation, 2);
        assert_eq!(r1.prog_id, 201);
        assert_eq!(r1.proc_id, 4);

        let r2 = bridge
            .submit(ExecJob::new(SlotId::Slot1, 5, 6, sample_io(3)))
            .expect("submit 2")
            .wait()
            .expect("recover from EIO");
        assert!(r2.retried_after_reset);
        assert_eq!(r2.fw_generation, 3);
        assert_eq!(bridge.hung_reset_count(), 2);
        assert_eq!(reloads.lock().unwrap().len(), 2);

        // Third reset must trip the safety cap instead of resetting PMGR endlessly!
        let r3 = bridge
            .submit(ExecJob::new(SlotId::Slot0, 5, 6, sample_io(3)))
            .expect("submit 3")
            .wait();
        assert_eq!(
            r3,
            Err(BridgeError::HungResetCapExceeded { resets: 2, cap: 2 })
        );
    }

    #[test]
    fn rejects_invalid_abi_jobs_before_occupying_slot() {
        let mock = MockAneExecutor::new(Duration::ZERO);
        let bridge = PingPongBridge::spawn(mock, BridgeConfig::default()).expect("spawn bridge");

        // Invalid priority (1 < 2)
        let bad_prio = ExecJob::new(SlotId::Slot0, 1, 1, sample_io(1)).with_priority(1);
        assert!(matches!(
            bridge.submit(bad_prio),
            Err(BridgeError::InvalidAbi(_))
        ));
        assert!(!bridge.slot_busy(SlotId::Slot0));

        // Empty IO slice
        let empty_io = ExecJob::new(SlotId::Slot0, 1, 1, Vec::new());
        assert!(matches!(
            bridge.submit(empty_io),
            Err(BridgeError::InvalidAbi(_))
        ));

        // Nonzero reserved flag on exec_io
        let mut dirty_io = DrmAneExecIo::new(0, 1, 1, 4096);
        dirty_io.flags = 1;
        assert!(matches!(
            bridge.submit(ExecJob::new(SlotId::Slot0, 1, 1, vec![dirty_io])),
            Err(BridgeError::InvalidAbi(_))
        ));
        assert!(!bridge.slot_busy(SlotId::Slot0));
    }

    #[test]
    fn island_cost_model_gate_enforces_dart_flush_and_sram_cap() {
        let gate = IslandGate::m2_h14_default();
        assert_eq!(
            gate.evaluate(15_000, 1_000, 16 * 1024 * 1024),
            IslandDecision::RouteToAne
        );
        assert!(matches!(
            gate.evaluate(5_000, 300, 8 * 1024 * 1024),
            IslandDecision::BelowIslandFloor { .. }
        ));
        assert!(matches!(
            gate.evaluate(12_000, 1_500, 8 * 1024 * 1024),
            IslandDecision::DartFlushTaxTooHigh { .. }
        ));
        assert!(matches!(
            gate.evaluate(20_000, 1_000, 31 * 1024 * 1024),
            IslandDecision::ExceedsSramCap { .. }
        ));
    }

    #[test]
    fn ecore_discovery_and_sysmacros_match_host() {
        let dev = make_dev(UDMABUF_DEV_MAJOR, UDMABUF_DEV_MINOR);
        assert_eq!(dev_major(dev), 10);
        assert_eq!(dev_minor(dev), 258);

        let topo = discover_cpu_topology();
        assert!(!topo.efficiency_cores.is_empty());
        assert!(host_page_size() >= 4096);
    }

    #[test]
    fn live_drm_executor_rejects_synthetic_h14x_and_unknown_reload() {
        let dev_null = fs::File::open("/dev/null").expect("open /dev/null");
        let mut exec = LiveDrmAneExecutor::from_owned_fd(dev_null.into());
        let sec = [DrmAneSection::new(1, 1, 4096, 0)];

        // Clean-room H14X container must be rejected by default without issuing any ioctl.
        let err = exec
            .prog_load_with_format(
                pingpong_runtime::ProgramFormat::OpenH14IrContainer,
                &sec,
                &[],
            )
            .expect_err("must reject synthetic H14X container");
        assert_eq!(err.kind(), io::ErrorKind::Unsupported);

        // Reloading an unknown (prog_id, proc_id) must fail with EINVAL (22) instead of
        // silently returning stale invalidated handles.
        assert_eq!(exec.reload_program(99, 100, 2), Err(22));
        assert!(!exec.unload_program(99, 100));
    }
}
