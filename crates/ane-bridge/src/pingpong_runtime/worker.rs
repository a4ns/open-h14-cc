//! Double-buffered E-core PingPong async worker bridge (`PingPongRuntime<B>`)
//! wrapping synchronous `DRM_IOCTL_ANE_EXEC` behind a pluggable [`Backend`],
//! exact DMA-BUF / `sync_file` handoff state machines, and RAII slot leases.

use core::fmt;
use core::future::Future;
use core::pin::Pin;
use core::task::{Context, Poll, Waker};
use std::collections::VecDeque;
use std::io;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use ane_abi::{
    AbiValidationError, AneAbiVersion, DMA_BUF_SYNC_END, DMA_BUF_SYNC_READ, DMA_BUF_SYNC_START,
    DMA_BUF_SYNC_WRITE, DRM_ANE_EXEC_PRIORITY_MIN, DrmAneExecIo, H14_MAX_HUNG_RESETS_PER_SESSION,
    H14_SRAM_BYTES,
};

use super::backend::{
    Backend, BackendError, BufferHandle, BufferSpec, EIO, ETIMEDOUT, ExecRequest, ProgramHandle,
    ProgramImage,
};
use super::handoff::{
    HandoffAuditRecord, HandoffError, HandoffPhase, MemoryPolicyError, MemorySnapshot,
    SlotHandoffMachine, SoftwareSyncFence, SyncFence,
};
use crate::{
    AmxReadyLatch, BridgeError, EventFd, IslandDecision, IslandGate, SlotId, TimelineSync,
    discover_efficiency_cores, pin_current_thread_to_cpus,
};

/// Controls whether a PingPong slot auto-releases after `DRM_IOCTL_ANE_EXEC` or
/// remains locked in `CpuReadback` until the consumer finishes reading output BOs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadbackMode {
    /// Worker completes `DMA_BUF_SYNC_{START,END} | READ` and releases the slot to `Idle`
    /// BEFORE waking the caller/future, preventing spurious `SlotBusy` races on immediate reuse.
    AutoRelease,
    /// Worker opens `DMA_BUF_SYNC_START | READ` and returns a [`ReadbackGuard`] inside
    /// [`RuntimeReceipt`] keeping the slot exclusively in `CpuReadback` until `.finish()` / `Drop`.
    ExplicitReadback,
}

/// Configuration for [`PingPongRuntime`].
#[derive(Debug, Clone)]
pub struct RuntimeConfig {
    /// OS thread name for the dedicated E-core worker (truncated to 15 bytes by Linux).
    pub worker_name: String,
    /// Pin the worker thread to Apple M2 efficiency cores (`cpu_capacity` min, CPUs `0..=3`).
    pub pin_to_ecores: bool,
    /// Hard per-session cap on `hung_stop=1` PMGR cold-reset recoveries (default `10`).
    pub max_hung_resets: u32,
    /// Maximum duration the E-core worker waits on incoming `SyncFence` / timeline / AMX latch.
    pub producer_wait_timeout: Option<Duration>,
    /// Enforce [`IslandGate`] (`>=10 ms` island floor, `<=10%` DART flush ratio, `<=30 MiB` SRAM).
    pub enforce_island_gate: bool,
    /// Cost-model island gate parameters used when `enforce_island_gate == true`.
    pub island_gate: IslandGate,
    /// Hard ceiling on per-job H14G SRAM working set (default `32 MiB`).
    pub max_sram_working_set_bytes: usize,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            worker_name: "ane-pingpong-rt".to_string(),
            pin_to_ecores: true,
            max_hung_resets: H14_MAX_HUNG_RESETS_PER_SESSION,
            producer_wait_timeout: Some(Duration::from_millis(5000)),
            enforce_island_gate: false,
            island_gate: IslandGate::m2_h14_default(),
            max_sram_working_set_bytes: H14_SRAM_BYTES,
        }
    }
}

/// Error type for [`PingPongRuntime`] operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RuntimeError {
    InvalidAbi(AbiValidationError),
    Backend(BackendError),
    Handoff(HandoffError),
    MemoryPolicy(MemoryPolicyError),
    IslandRejected(IslandDecision),
    SlotBusy(SlotId),
    AcquireTimeout,
    Shutdown,
    TimelineTimeout { target: u64, current: u64 },
    AmxPrepFailed(&'static str),
    HungResetCapExceeded { resets: u32, cap: u32 },
    ReloadFailed { errno: i32, generation: u64 },
    ExecFailed { errno: i32, generation: u64 },
    SignalFailed(String),
    AlreadyConsumed,
    WaitTimeout(SlotId),
}

impl RuntimeError {
    fn to_fence_errno(&self) -> i32 {
        match self {
            Self::ExecFailed { errno, .. } | Self::ReloadFailed { errno, .. } => *errno,
            Self::Backend(BackendError::KernelErrno(e)) => *e,
            Self::TimelineTimeout { .. }
            | Self::WaitTimeout(_)
            | Self::AcquireTimeout
            | Self::Handoff(HandoffError::FenceTimeout { .. }) => ETIMEDOUT,
            Self::Handoff(HandoffError::FenceSignaledError { status, .. }) => status.abs().max(1),
            _ => EIO,
        }
    }
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidAbi(err) => write!(f, "invalid ANE ABI payload: {err}"),
            Self::Backend(err) => write!(f, "ANE backend error: {err}"),
            Self::Handoff(err) => write!(f, "DMA-BUF/sync_file handoff error: {err}"),
            Self::MemoryPolicy(err) => write!(f, "memory policy error: {err}"),
            Self::IslandRejected(decision) => write!(f, "island cost-model rejected job: {decision:?}"),
            Self::SlotBusy(slot) => write!(f, "PingPong slot {slot:?} is busy"),
            Self::AcquireTimeout => write!(f, "timed out waiting for an idle PingPong slot"),
            Self::Shutdown => write!(f, "PingPongRuntime has shut down"),
            Self::TimelineTimeout { target, current } => {
                write!(f, "timeline wait timed out (target={target}, current={current})")
            }
            Self::AmxPrepFailed(reason) => write!(f, "AMX prep latch failed: {reason}"),
            Self::HungResetCapExceeded { resets, cap } => {
                write!(f, "hung_stop reset safety cap exceeded ({resets}/{cap})")
            }
            Self::ReloadFailed { errno, generation } => {
                write!(f, "program reload failed (errno={errno}, gen={generation})")
            }
            Self::ExecFailed { errno, generation } => {
                write!(f, "DRM_IOCTL_ANE_EXEC failed (errno={errno}, gen={generation})")
            }
            Self::SignalFailed(msg) => write!(f, "post-exec handoff signal failed: {msg}"),
            Self::AlreadyConsumed => write!(f, "RuntimeFuture receipt already consumed"),
            Self::WaitTimeout(slot) => write!(f, "timed out waiting for PingPong {slot:?}"),
        }
    }
}

impl std::error::Error for RuntimeError {}

impl From<AbiValidationError> for RuntimeError {
    fn from(err: AbiValidationError) -> Self {
        Self::InvalidAbi(err)
    }
}

impl From<BackendError> for RuntimeError {
    fn from(err: BackendError) -> Self {
        Self::Backend(err)
    }
}

impl From<HandoffError> for RuntimeError {
    fn from(err: HandoffError) -> Self {
        Self::Handoff(err)
    }
}

impl From<MemoryPolicyError> for RuntimeError {
    fn from(err: MemoryPolicyError) -> Self {
        Self::MemoryPolicy(err)
    }
}

impl From<BridgeError> for RuntimeError {
    fn from(err: BridgeError) -> Self {
        match err {
            BridgeError::InvalidAbi(e) => Self::InvalidAbi(e),
            BridgeError::SlotBusy(s) => Self::SlotBusy(s),
            BridgeError::Shutdown => Self::Shutdown,
            BridgeError::TimelineTimeout { target, current } => {
                Self::TimelineTimeout { target, current }
            }
            BridgeError::AmxPrepFailed(reason) => Self::AmxPrepFailed(reason),
            BridgeError::ExecErrno { errno, generation } => Self::ExecFailed { errno, generation },
            BridgeError::ReloadErrno { errno, generation } => {
                Self::ReloadFailed { errno, generation }
            }
            BridgeError::HungResetCapExceeded { resets, cap } => {
                Self::HungResetCapExceeded { resets, cap }
            }
            BridgeError::SignalFailed(msg) => Self::SignalFailed(msg),
            BridgeError::AlreadyConsumed => Self::AlreadyConsumed,
            BridgeError::WaitTimeout(slot) => Self::WaitTimeout(slot),
        }
    }
}

/// Complete ANE execution descriptor submitted on an acquired [`SlotLease`].
pub struct RuntimeSubmission {
    pub program: ProgramHandle,
    pub priority: u32,
    pub timeout_ms: u32,
    pub io: Vec<DrmAneExecIo>,
    /// Input BO handles synchronized on auto-staged submissions.
    pub input_bos: Vec<BufferHandle>,
    /// Output BO handles bracketed with `DMA_BUF_SYNC_{START,END} | READ` after `EXEC`.
    pub output_bos: Vec<BufferHandle>,
    /// H14G SRAM working set in bytes (`<= 32 MiB`).
    pub sram_working_set_bytes: usize,
    /// Optional estimated island runtime in microseconds (checked when `enforce_island_gate`).
    pub estimated_island_us: Option<u64>,
    /// Optional estimated DART flush cost in microseconds (checked when `enforce_island_gate`).
    pub estimated_dart_flush_us: Option<u64>,
    /// Optional incoming `sync_file` / software fence to wait on before `DRM_IOCTL_ANE_EXEC`.
    pub wait_fence: Option<SyncFence>,
    /// Optional Vulkan producer timeline (`sem_agx_to_ane`) to wait on before `EXEC`.
    pub wait_timeline: Option<(Arc<dyn TimelineSync>, u64)>,
    /// Optional EL0 AMX input-preparation latch to wait on before `EXEC`.
    pub amx_ready: Option<Arc<AmxReadyLatch>>,
    /// Optional caller-created completion fence; if `None`, runtime creates one automatically.
    pub signal_fence: Option<Arc<SoftwareSyncFence>>,
    /// Optional Vulkan consumer timeline (`sem_ane_to_agx`) to signal after `EXEC`.
    pub signal_timeline: Option<(Arc<dyn TimelineSync>, u64)>,
    /// Optional Linux [`EventFd`] to wake P-core AMX / `epoll` consumers after `EXEC`.
    pub wakeup_eventfd: Option<Arc<EventFd>>,
    /// Controls auto-release vs explicit [`ReadbackGuard`] ownership.
    pub readback_mode: ReadbackMode,
}

impl RuntimeSubmission {
    /// Construct a valid default-priority (`4`), default-timeout (`0` -> `5000 ms`) submission.
    #[must_use]
    pub fn new(program: ProgramHandle, io: Vec<DrmAneExecIo>) -> Self {
        Self {
            program,
            priority: DRM_ANE_EXEC_PRIORITY_MIN + 2,
            timeout_ms: 0,
            io,
            input_bos: Vec::new(),
            output_bos: Vec::new(),
            sram_working_set_bytes: 0,
            estimated_island_us: None,
            estimated_dart_flush_us: None,
            wait_fence: None,
            wait_timeline: None,
            amx_ready: None,
            signal_fence: None,
            signal_timeline: None,
            wakeup_eventfd: None,
            readback_mode: ReadbackMode::AutoRelease,
        }
    }

    #[must_use]
    pub fn with_priority(mut self, priority: u32) -> Self {
        self.priority = priority;
        self
    }

    #[must_use]
    pub fn with_timeout_ms(mut self, timeout_ms: u32) -> Self {
        self.timeout_ms = timeout_ms;
        self
    }

    #[must_use]
    pub fn with_input_bos(mut self, bos: Vec<BufferHandle>) -> Self {
        self.input_bos = bos;
        self
    }

    #[must_use]
    pub fn with_output_bos(mut self, bos: Vec<BufferHandle>) -> Self {
        self.output_bos = bos;
        self
    }

    #[must_use]
    pub fn with_sram_working_set_bytes(mut self, bytes: usize) -> Self {
        self.sram_working_set_bytes = bytes;
        self
    }

    #[must_use]
    pub fn with_island_estimates(mut self, estimated_us: u64, dart_flush_us: u64) -> Self {
        self.estimated_island_us = Some(estimated_us);
        self.estimated_dart_flush_us = Some(dart_flush_us);
        self
    }

    #[must_use]
    pub fn with_wait_fence(mut self, fence: SyncFence) -> Self {
        self.wait_fence = Some(fence);
        self
    }

    #[must_use]
    pub fn with_wait_timeline(mut self, timeline: Arc<dyn TimelineSync>, value: u64) -> Self {
        self.wait_timeline = Some((timeline, value));
        self
    }

    #[must_use]
    pub fn with_amx_ready(mut self, latch: Arc<AmxReadyLatch>) -> Self {
        self.amx_ready = Some(latch);
        self
    }

    #[must_use]
    pub fn with_signal_fence(mut self, fence: Arc<SoftwareSyncFence>) -> Self {
        self.signal_fence = Some(fence);
        self
    }

    #[must_use]
    pub fn with_signal_timeline(mut self, timeline: Arc<dyn TimelineSync>, value: u64) -> Self {
        self.signal_timeline = Some((timeline, value));
        self
    }

    #[must_use]
    pub fn with_wakeup_eventfd(mut self, efd: Arc<EventFd>) -> Self {
        self.wakeup_eventfd = Some(efd);
        self
    }

    #[must_use]
    pub fn with_readback_mode(mut self, mode: ReadbackMode) -> Self {
        self.readback_mode = mode;
        self
    }

    fn has_wait_gate(&self) -> bool {
        self.wait_fence.is_some() || self.wait_timeline.is_some() || self.amx_ready.is_some()
    }
}

/// RAII consumer guard keeping a PingPong slot exclusively in [`HandoffPhase::CpuReadback`]
/// until all output reads finish and `DMA_BUF_SYNC_END | READ` closes cleanly.
pub struct ReadbackGuard<B: Backend> {
    shared: Arc<RuntimeShared<B>>,
    slot: SlotId,
    output_bos: Vec<BufferHandle>,
    released: bool,
}

impl<B: Backend> fmt::Debug for ReadbackGuard<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReadbackGuard")
            .field("slot", &self.slot)
            .field("output_bo_count", &self.output_bos.len())
            .field("released", &self.released)
            .finish()
    }
}

impl<B: Backend> ReadbackGuard<B> {
    /// Slot locked for CPU readback.
    #[must_use]
    pub const fn slot(&self) -> SlotId {
        self.slot
    }

    /// Read bytes from an output BO while the `DMA_BUF_SYNC_START | READ` bracket is active.
    pub fn read_bo(
        &self,
        handle: BufferHandle,
        offset: usize,
        out: &mut [u8],
    ) -> Result<(), RuntimeError> {
        {
            let slots = self.shared.slots.lock().unwrap_or_else(|e| e.into_inner());
            let entry = &slots[self.slot.index()];
            if !entry.machine.is_cpu_read_allowed() {
                return Err(RuntimeError::Handoff(HandoffError::InvalidTransition {
                    slot: self.slot,
                    from: entry.machine.phase(),
                    action: "read_bo (read sync bracket not active)",
                }));
            }
        }
        self.shared.backend.read_bo(handle, offset, out)?;
        Ok(())
    }

    /// Close `DMA_BUF_SYNC_END | READ`, release the slot back to `Idle`, and return the audit trail.
    ///
    /// Leaves `self.released == false` until after `entry.busy = false` and `slot_cvar`
    /// notification succeed (aborting and releasing the slot cleanly on any sync or handoff
    /// error), preventing permanent PingPong slot deadlock.
    pub fn finish(mut self) -> Result<HandoffAuditRecord, RuntimeError> {
        let sync_flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ;
        let mut first_sync_err: Option<RuntimeError> = None;
        for bo in &self.output_bos {
            if let Err(err) = self.shared.backend.dma_buf_sync(*bo, sync_flags)
                && first_sync_err.is_none()
            {
                first_sync_err = Some(RuntimeError::Backend(err));
            }
        }
        if let Some(err) = first_sync_err {
            let errno = err.to_fence_errno();
            let mut slots = self.shared.slots.lock().unwrap_or_else(|e| e.into_inner());
            let entry = &mut slots[self.slot.index()];
            let _ = entry.machine.abort_to_idle(errno);
            entry.busy = false;
            self.released = true;
            self.shared.slot_cvar.notify_all();
            return Err(err);
        }
        let mut slots = self.shared.slots.lock().unwrap_or_else(|e| e.into_inner());
        let entry = &mut slots[self.slot.index()];
        match entry
            .machine
            .end_dma_buf_sync(sync_flags)
            .and_then(|()| entry.machine.release_to_idle())
        {
            Ok(audit) => {
                entry.busy = false;
                self.released = true;
                self.shared.slot_cvar.notify_all();
                Ok(audit)
            }
            Err(handoff_err) => {
                let err = RuntimeError::Handoff(handoff_err);
                let _ = entry.machine.abort_to_idle(err.to_fence_errno());
                entry.busy = false;
                self.released = true;
                self.shared.slot_cvar.notify_all();
                Err(err)
            }
        }
    }
}

impl<B: Backend> Drop for ReadbackGuard<B> {
    fn drop(&mut self) {
        if self.released {
            return;
        }
        let sync_flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ;
        for bo in &self.output_bos {
            let _ = self.shared.backend.dma_buf_sync(*bo, sync_flags);
        }
        let mut slots = self.shared.slots.lock().unwrap_or_else(|e| e.into_inner());
        let entry = &mut slots[self.slot.index()];
        if entry.machine.end_dma_buf_sync(sync_flags).is_ok() {
            let _ = entry.machine.release_to_idle();
        } else {
            let _ = entry.machine.abort_to_idle(0);
        }
        entry.busy = false;
        self.shared.slot_cvar.notify_all();
    }
}

/// Completion receipt returned by [`RuntimeFuture`] once `DRM_IOCTL_ANE_EXEC` finishes.
pub struct RuntimeReceipt<B: Backend> {
    pub slot: SlotId,
    pub submission_id: u64,
    pub program: ProgramHandle,
    pub fw_generation: u64,
    pub retried_after_reset: bool,
    pub queue_wait_duration: Duration,
    pub fence_wait_duration: Duration,
    pub exec_duration: Duration,
    pub bytes_touched: u64,
    /// Completion fence already transitioned to [`super::handoff::FenceStatus::Signaled`].
    pub completion_fence: Arc<SoftwareSyncFence>,
    /// Complete DMA-BUF / `sync_file` audit trail (`Some` for `AutoRelease`; for `ExplicitReadback`,
    /// obtain the final audit record from [`ReadbackGuard::finish`]).
    pub handoff_audit: Option<HandoffAuditRecord>,
    /// Memory accounting snapshot at completion (`gpu_mem_limit_pct() == 0.0`, `0 B` AGX VRAM).
    pub memory_snapshot: MemorySnapshot,
    /// Present iff submitted with [`ReadbackMode::ExplicitReadback`].
    pub readback_guard: Option<ReadbackGuard<B>>,
}

impl<B: Backend> fmt::Debug for RuntimeReceipt<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RuntimeReceipt")
            .field("slot", &self.slot)
            .field("submission_id", &self.submission_id)
            .field("program", &self.program)
            .field("fw_generation", &self.fw_generation)
            .field("retried_after_reset", &self.retried_after_reset)
            .field("exec_duration", &self.exec_duration)
            .field("bytes_touched", &self.bytes_touched)
            .field("memory_snapshot", &self.memory_snapshot)
            .field("has_readback_guard", &self.readback_guard.is_some())
            .finish()
    }
}

/// Runtime observability metrics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeStats {
    pub submitted_jobs: u64,
    pub completed_jobs: u64,
    pub failed_jobs: u64,
    pub hung_resets: u32,
    pub fw_generation: u64,
    pub slot0_executions: u64,
    pub slot1_executions: u64,
    pub memory: MemorySnapshot,
    pub pinned_cpus: Vec<usize>,
}

// ============================================================================
// Completion future plumbing (zero external async runtime required)
// ============================================================================

enum CompletionState<B: Backend> {
    Pending,
    Ready(Box<Result<RuntimeReceipt<B>, RuntimeError>>),
    Consumed,
}

struct CompletionInner<B: Backend> {
    state: CompletionState<B>,
    waker: Option<Waker>,
}

struct SlotCompletion<B: Backend> {
    inner: Mutex<CompletionInner<B>>,
    cvar: Condvar,
}

impl<B: Backend> SlotCompletion<B> {
    fn new() -> Self {
        Self {
            inner: Mutex::new(CompletionInner {
                state: CompletionState::Pending,
                waker: None,
            }),
            cvar: Condvar::new(),
        }
    }

    fn complete(&self, result: Result<RuntimeReceipt<B>, RuntimeError>) {
        let waker = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.state = CompletionState::Ready(Box::new(result));
            self.cvar.notify_all();
            guard.waker.take()
        };
        if let Some(w) = waker {
            w.wake();
        }
    }
}

/// Non-blocking completion handle & Rust [`Future`] for one in-flight PingPong submission.
pub struct RuntimeFuture<B: Backend> {
    slot: SlotId,
    submission_id: u64,
    completion: Arc<SlotCompletion<B>>,
}

impl<B: Backend> RuntimeFuture<B> {
    /// Target [`SlotId`] occupied by this submission.
    #[must_use]
    pub const fn slot(&self) -> SlotId {
        self.slot
    }

    /// Monotonic submission ID assigned when the slot was leased.
    #[must_use]
    pub const fn submission_id(&self) -> u64 {
        self.submission_id
    }

    /// Non-blocking readiness check.
    #[must_use]
    pub fn is_ready(&self) -> bool {
        let guard = self.completion.inner.lock().unwrap_or_else(|e| e.into_inner());
        matches!(guard.state, CompletionState::Ready(_))
    }

    /// Non-blocking poll/receive; returns `None` while still in flight.
    pub fn try_recv(&mut self) -> Option<Result<RuntimeReceipt<B>, RuntimeError>> {
        let mut guard = self.completion.inner.lock().unwrap_or_else(|e| e.into_inner());
        match core::mem::replace(&mut guard.state, CompletionState::Pending) {
            CompletionState::Pending => None,
            CompletionState::Ready(res) => {
                guard.state = CompletionState::Consumed;
                Some(*res)
            }
            CompletionState::Consumed => {
                guard.state = CompletionState::Consumed;
                Some(Err(RuntimeError::AlreadyConsumed))
            }
        }
    }

    /// Block the current thread until the E-core worker completes this submission.
    pub fn wait(self) -> Result<RuntimeReceipt<B>, RuntimeError> {
        let mut guard = self.completion.inner.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            match core::mem::replace(&mut guard.state, CompletionState::Pending) {
                CompletionState::Pending => {
                    guard = self
                        .completion
                        .cvar
                        .wait(guard)
                        .unwrap_or_else(|e| e.into_inner());
                }
                CompletionState::Ready(res) => {
                    guard.state = CompletionState::Consumed;
                    return *res;
                }
                CompletionState::Consumed => {
                    guard.state = CompletionState::Consumed;
                    return Err(RuntimeError::AlreadyConsumed);
                }
            }
        }
    }

    /// Block up to `timeout` waiting for the E-core worker to finish this submission.
    pub fn wait_timeout(self, timeout: Duration) -> Result<RuntimeReceipt<B>, RuntimeError> {
        let deadline = Instant::now() + timeout;
        let mut guard = self.completion.inner.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            match core::mem::replace(&mut guard.state, CompletionState::Pending) {
                CompletionState::Pending => {
                    let now = Instant::now();
                    if now >= deadline {
                        return Err(RuntimeError::WaitTimeout(self.slot));
                    }
                    let (next_guard, _) = self
                        .completion
                        .cvar
                        .wait_timeout(guard, deadline.saturating_duration_since(now))
                        .unwrap_or_else(|e| e.into_inner());
                    guard = next_guard;
                }
                CompletionState::Ready(res) => {
                    guard.state = CompletionState::Consumed;
                    return *res;
                }
                CompletionState::Consumed => {
                    guard.state = CompletionState::Consumed;
                    return Err(RuntimeError::AlreadyConsumed);
                }
            }
        }
    }
}

impl<B: Backend> Future for RuntimeFuture<B> {
    type Output = Result<RuntimeReceipt<B>, RuntimeError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut guard = self.completion.inner.lock().unwrap_or_else(|e| e.into_inner());
        match core::mem::replace(&mut guard.state, CompletionState::Pending) {
            CompletionState::Pending => {
                guard.waker = Some(cx.waker().clone());
                Poll::Pending
            }
            CompletionState::Ready(res) => {
                guard.state = CompletionState::Consumed;
                Poll::Ready(*res)
            }
            CompletionState::Consumed => {
                guard.state = CompletionState::Consumed;
                Poll::Ready(Err(RuntimeError::AlreadyConsumed))
            }
        }
    }
}

// ============================================================================
// Shared internal state & RAII `SlotLease`
// ============================================================================

struct SlotEntry {
    busy: bool,
    machine: SlotHandoffMachine,
}

struct WorkItem<B: Backend> {
    slot: SlotId,
    submission_id: u64,
    enqueued_at: Instant,
    submission: RuntimeSubmission,
    completion: Arc<SlotCompletion<B>>,
}

struct QueueState<B: Backend> {
    items: VecDeque<WorkItem<B>>,
    shutdown: bool,
}

struct RuntimeShared<B: Backend> {
    backend: Arc<B>,
    config: RuntimeConfig,
    slots: Mutex<[SlotEntry; 2]>,
    slot_cvar: Condvar,
    queue: Mutex<QueueState<B>>,
    queue_cvar: Condvar,
    next_slot_cursor: AtomicU8,
    next_submission_id: AtomicU64,
    fw_generation: AtomicU64,
    hung_resets: AtomicU32,
    submitted_jobs: AtomicU64,
    completed_jobs: AtomicU64,
    failed_jobs: AtomicU64,
    slot_exec_counts: [AtomicU64; 2],
    shutting_down: AtomicBool,
}

impl<B: Backend> RuntimeShared<B> {
    fn abort_and_release_slot(&self, slot: SlotId, errno: i32) {
        let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let entry = &mut slots[slot.index()];
        let _ = entry.machine.abort_to_idle(errno);
        entry.busy = false;
        self.slot_cvar.notify_all();
    }
}

/// RAII staging handle for one PingPong slot in [`HandoffPhase::CpuStaging`].
///
/// Enforces exact `DMA_BUF_SYNC_START | WRITE` .. `DMA_BUF_SYNC_END | WRITE` bracketing
/// prior to submission. If dropped without calling [`Self::submit`], the slot cleanly
/// rolls back to [`HandoffPhase::Idle`] so slots can never leak.
pub struct SlotLease<B: Backend> {
    shared: Arc<RuntimeShared<B>>,
    slot: SlotId,
    submission_id: u64,
    submitted: bool,
}

impl<B: Backend> fmt::Debug for SlotLease<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SlotLease")
            .field("slot", &self.slot)
            .field("submission_id", &self.submission_id)
            .field("submitted", &self.submitted)
            .finish()
    }
}

impl<B: Backend> SlotLease<B> {
    /// Slot owned by this lease.
    #[must_use]
    pub const fn slot(&self) -> SlotId {
        self.slot
    }

    /// Monotonic submission ID assigned to this lease.
    #[must_use]
    pub const fn submission_id(&self) -> u64 {
        self.submission_id
    }

    /// Current handoff phase of the leased slot.
    #[must_use]
    pub fn phase(&self) -> HandoffPhase {
        let slots = self.shared.slots.lock().unwrap_or_else(|e| e.into_inner());
        slots[self.slot.index()].machine.phase()
    }

    /// Open `DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE` on `buffers` for CPU/AMX staging.
    pub fn begin_cpu_write(&mut self, buffers: &[BufferHandle]) -> Result<(), RuntimeError> {
        let flags = DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE;
        {
            let mut slots = self.shared.slots.lock().unwrap_or_else(|e| e.into_inner());
            slots[self.slot.index()]
                .machine
                .begin_dma_buf_sync(flags)?;
        }
        for bo in buffers {
            if let Err(err) = self.shared.backend.dma_buf_sync(*bo, flags) {
                let mut slots = self.shared.slots.lock().unwrap_or_else(|e| e.into_inner());
                let _ = slots[self.slot.index()]
                    .machine
                    .end_dma_buf_sync(DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
                return Err(RuntimeError::Backend(err));
            }
        }
        Ok(())
    }

    /// Write input payload bytes while `DMA_BUF_SYNC_START | WRITE` is open on this slot.
    pub fn write_bo(
        &self,
        handle: BufferHandle,
        offset: usize,
        data: &[u8],
    ) -> Result<(), RuntimeError> {
        {
            let slots = self.shared.slots.lock().unwrap_or_else(|e| e.into_inner());
            let entry = &slots[self.slot.index()];
            if !entry.machine.is_cpu_write_allowed() {
                return Err(RuntimeError::Handoff(HandoffError::InvalidTransition {
                    slot: self.slot,
                    from: entry.machine.phase(),
                    action: "write_bo (DMA_BUF_SYNC_START | WRITE not open)",
                }));
            }
        }
        self.shared.backend.write_bo(handle, offset, data)?;
        Ok(())
    }

    /// Close `DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE` on `buffers`, advancing to `ReadyToSubmit`.
    pub fn end_cpu_write(&mut self, buffers: &[BufferHandle]) -> Result<(), RuntimeError> {
        let flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE;
        for bo in buffers {
            self.shared.backend.dma_buf_sync(*bo, flags)?;
        }
        let mut slots = self.shared.slots.lock().unwrap_or_else(|e| e.into_inner());
        slots[self.slot.index()].machine.end_dma_buf_sync(flags)?;
        Ok(())
    }

    /// Convenience atomic write bracket: `begin_cpu_write` -> `write_bo` -> `end_cpu_write`.
    pub fn stage_write_bo(
        &mut self,
        handle: BufferHandle,
        offset: usize,
        data: &[u8],
    ) -> Result<(), RuntimeError> {
        self.begin_cpu_write(&[handle])?;
        if let Err(err) = self.write_bo(handle, offset, data) {
            let _ = self.end_cpu_write(&[handle]);
            return Err(err);
        }
        self.end_cpu_write(&[handle])
    }

    /// Transition `CpuStaging -> ReadyToSubmit` when no CPU input write was required.
    pub fn mark_ready_no_write(&mut self) -> Result<(), RuntimeError> {
        let mut slots = self.shared.slots.lock().unwrap_or_else(|e| e.into_inner());
        slots[self.slot.index()]
            .machine
            .mark_ready_without_cpu_write()?;
        Ok(())
    }

    /// Hand the staged slot off to the E-core worker thread non-blockingly.
    ///
    /// Fails with [`RuntimeError::Handoff`] if `DMA_BUF_SYNC_END | WRITE` was not closed,
    /// [`RuntimeError::InvalidAbi`] if any `DRM_ANE_ABI_V2` invariant fails, or
    /// [`RuntimeError::MemoryPolicy`] if SRAM > `32 MiB` or AGX VRAM != `0 B`.
    pub fn submit(mut self, submission: RuntimeSubmission) -> Result<RuntimeFuture<B>, RuntimeError> {
        if self.shared.shutting_down.load(Ordering::Acquire) {
            return Err(RuntimeError::Shutdown);
        }

        // 1. Validate ABI V2 contract before entering worker queue.
        let req = ExecRequest {
            slot: self.slot,
            submission_id: self.submission_id,
            program: submission.program,
            priority: submission.priority,
            timeout_ms: submission.timeout_ms,
            io: submission.io.clone(),
            sram_working_set_bytes: submission.sram_working_set_bytes,
        };
        req.validate()?;

        // 2. Enforce H14G 32 MiB SRAM cap + 0% gpu_mem_limit_pct invariant.
        if submission.sram_working_set_bytes > self.shared.config.max_sram_working_set_bytes {
            return Err(RuntimeError::MemoryPolicy(
                MemoryPolicyError::SramCapExceeded {
                    working_set_bytes: submission.sram_working_set_bytes,
                    cap_bytes: self.shared.config.max_sram_working_set_bytes,
                },
            ));
        }
        self.shared.backend.memory_snapshot().assert_zero_agx_vram()?;

        // 3. Optional IslandGate cost-model check (>=10ms floor, <=10% DART tax, <=30 MiB SRAM).
        if self.shared.config.enforce_island_gate {
            let est_us = submission.estimated_island_us.unwrap_or(0);
            let flush_us = submission.estimated_dart_flush_us.unwrap_or(0);
            let decision = self.shared.config.island_gate.evaluate(
                est_us,
                flush_us,
                submission.sram_working_set_bytes,
            );
            if decision != IslandDecision::RouteToAne {
                return Err(RuntimeError::IslandRejected(decision));
            }
        }

        // 4. Advance handoff machine `ReadyToSubmit -> DeviceQueued`.
        {
            let mut slots = self.shared.slots.lock().unwrap_or_else(|e| e.into_inner());
            slots[self.slot.index()]
                .machine
                .enqueue_to_worker(submission.has_wait_gate())?;
        }

        // 5. Enqueue work item onto the E-core worker queue.
        let completion = Arc::new(SlotCompletion::new());
        {
            let mut queue = self.shared.queue.lock().unwrap_or_else(|e| e.into_inner());
            if queue.shutdown {
                drop(queue);
                self.shared.abort_and_release_slot(self.slot, 0);
                self.submitted = true;
                return Err(RuntimeError::Shutdown);
            }
            queue.items.push_back(WorkItem {
                slot: self.slot,
                submission_id: self.submission_id,
                enqueued_at: Instant::now(),
                submission,
                completion: Arc::clone(&completion),
            });
            self.shared.queue_cvar.notify_one();
        }

        self.submitted = true;
        self.shared
            .next_slot_cursor
            .store(self.slot.flip().index() as u8, Ordering::Release);
        self.shared.submitted_jobs.fetch_add(1, Ordering::Relaxed);

        Ok(RuntimeFuture {
            slot: self.slot,
            submission_id: self.submission_id,
            completion,
        })
    }
}

impl<B: Backend> Drop for SlotLease<B> {
    fn drop(&mut self) {
        if !self.submitted {
            self.shared.abort_and_release_slot(self.slot, 0);
        }
    }
}

// ============================================================================
// Double-Buffered E-Core `PingPongRuntime<B>`
// ============================================================================

/// Double-buffered E-core PingPong async worker bridge wrapping synchronous
/// `DRM_IOCTL_ANE_EXEC` with a pluggable [`Backend`] and exact DMA-BUF / `sync_file`
/// handoff state machines.
pub struct PingPongRuntime<B: Backend> {
    shared: Arc<RuntimeShared<B>>,
    abi_version: AneAbiVersion,
    pinned_cpus: Vec<usize>,
    worker: Option<JoinHandle<()>>,
}

impl<B: Backend> PingPongRuntime<B> {
    /// Spawn the E-core PingPong worker thread owning `backend`.
    pub fn spawn(backend: B, config: RuntimeConfig) -> io::Result<Self> {
        Self::spawn_shared(Arc::new(backend), config)
    }

    /// Spawn the E-core PingPong worker thread sharing `Arc<B>` so callers can inspect backend telemetry.
    pub fn spawn_shared(backend: Arc<B>, config: RuntimeConfig) -> io::Result<Self> {
        let abi_version = backend.abi_version();
        let target_ecores = if config.pin_to_ecores {
            discover_efficiency_cores()
        } else {
            Vec::new()
        };
        let thread_name = config.worker_name.clone();

        let shared = Arc::new(RuntimeShared {
            backend,
            config,
            slots: Mutex::new([
                SlotEntry {
                    busy: false,
                    machine: SlotHandoffMachine::new(SlotId::Slot0),
                },
                SlotEntry {
                    busy: false,
                    machine: SlotHandoffMachine::new(SlotId::Slot1),
                },
            ]),
            slot_cvar: Condvar::new(),
            queue: Mutex::new(QueueState {
                items: VecDeque::with_capacity(4),
                shutdown: false,
            }),
            queue_cvar: Condvar::new(),
            next_slot_cursor: AtomicU8::new(0),
            next_submission_id: AtomicU64::new(1),
            fw_generation: AtomicU64::new(1),
            hung_resets: AtomicU32::new(0),
            submitted_jobs: AtomicU64::new(0),
            completed_jobs: AtomicU64::new(0),
            failed_jobs: AtomicU64::new(0),
            slot_exec_counts: [AtomicU64::new(0), AtomicU64::new(0)],
            shutting_down: AtomicBool::new(false),
        });

        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<Vec<usize>>(1);
        let worker_shared = Arc::clone(&shared);

        let handle = thread::Builder::new()
            .name(thread_name)
            .spawn(move || {
                let pinned = if !target_ecores.is_empty()
                    && pin_current_thread_to_cpus(&target_ecores).is_ok()
                {
                    target_ecores
                } else {
                    Vec::new()
                };
                let _ = ready_tx.send(pinned);
                worker_loop(worker_shared);
            })?;

        let pinned_cpus = ready_rx.recv().unwrap_or_default();

        Ok(Self {
            shared,
            abi_version,
            pinned_cpus,
            worker: Some(handle),
        })
    }

    /// Borrow the underlying [`Backend`].
    #[must_use]
    pub fn backend(&self) -> &B {
        &self.shared.backend
    }

    /// Clone an `Arc<B>` handle to the underlying backend.
    #[must_use]
    pub fn backend_arc(&self) -> Arc<B> {
        Arc::clone(&self.shared.backend)
    }

    /// Allocate a zero-AGX-VRAM BO through the active backend.
    pub fn allocate_bo(&self, spec: BufferSpec) -> Result<BufferHandle, RuntimeError> {
        Ok(self.shared.backend.allocate_bo(spec)?)
    }

    /// Free a previously allocated BO through the active backend.
    pub fn free_bo(&self, handle: BufferHandle) -> Result<(), RuntimeError> {
        Ok(self.shared.backend.free_bo(handle)?)
    }

    /// Load a compiled H14G program (`PROG_LOAD` + `PROC_CREATE`) through the active backend.
    pub fn load_program(&self, image: &ProgramImage) -> Result<ProgramHandle, RuntimeError> {
        Ok(self.shared.backend.load_program(image)?)
    }

    /// Unload a previously loaded program through the active backend, releasing retained state.
    pub fn unload_program(&self, program: ProgramHandle) -> Result<(), RuntimeError> {
        Ok(self.shared.backend.unload_program(program)?)
    }

    /// Read bytes from a host-accessible BO (for offline/loopback consumers after completion).
    pub fn read_bo(
        &self,
        handle: BufferHandle,
        offset: usize,
        out: &mut [u8],
    ) -> Result<(), RuntimeError> {
        Ok(self.shared.backend.read_bo(handle, offset, out)?)
    }

    /// Write bytes directly to a host-accessible BO (for static weights/pre-populated inputs).
    pub fn write_bo(
        &self,
        handle: BufferHandle,
        offset: usize,
        data: &[u8],
    ) -> Result<(), RuntimeError> {
        Ok(self.shared.backend.write_bo(handle, offset, data)?)
    }

    /// Non-blockingly lease a specific PingPong slot (`Slot0` or `Slot1`) for CPU staging.
    pub fn try_acquire_slot(&self, slot: SlotId) -> Result<SlotLease<B>, RuntimeError> {
        if self.shared.shutting_down.load(Ordering::Acquire) {
            return Err(RuntimeError::Shutdown);
        }
        let mut slots = self.shared.slots.lock().unwrap_or_else(|e| e.into_inner());
        let entry = &mut slots[slot.index()];
        if entry.busy || entry.machine.phase() != HandoffPhase::Idle {
            return Err(RuntimeError::SlotBusy(slot));
        }
        let submission_id = self
            .shared
            .next_submission_id
            .fetch_add(1, Ordering::Relaxed);
        entry.machine.acquire_for_staging(submission_id)?;
        entry.busy = true;
        Ok(SlotLease {
            shared: Arc::clone(&self.shared),
            slot,
            submission_id,
            submitted: false,
        })
    }

    /// Non-blockingly lease the next idle PingPong slot (alternating `Slot0 <-> Slot1`).
    pub fn acquire_next_slot(&self) -> Result<SlotLease<B>, RuntimeError> {
        if self.shared.shutting_down.load(Ordering::Acquire) {
            return Err(RuntimeError::Shutdown);
        }
        let preferred = if self.shared.next_slot_cursor.load(Ordering::Acquire) == 0 {
            SlotId::Slot0
        } else {
            SlotId::Slot1
        };
        let mut slots = self.shared.slots.lock().unwrap_or_else(|e| e.into_inner());
        let chosen = if !slots[preferred.index()].busy
            && slots[preferred.index()].machine.phase() == HandoffPhase::Idle
        {
            preferred
        } else if !slots[preferred.flip().index()].busy
            && slots[preferred.flip().index()].machine.phase() == HandoffPhase::Idle
        {
            preferred.flip()
        } else {
            return Err(RuntimeError::SlotBusy(preferred));
        };
        let submission_id = self
            .shared
            .next_submission_id
            .fetch_add(1, Ordering::Relaxed);
        let entry = &mut slots[chosen.index()];
        entry.machine.acquire_for_staging(submission_id)?;
        entry.busy = true;
        Ok(SlotLease {
            shared: Arc::clone(&self.shared),
            slot: chosen,
            submission_id,
            submitted: false,
        })
    }

    /// Block until either `Slot0` or `Slot1` becomes `Idle` (or `timeout` / shutdown occurs).
    pub fn acquire_slot_blocking(
        &self,
        timeout: Option<Duration>,
    ) -> Result<SlotLease<B>, RuntimeError> {
        let deadline = timeout.map(|d| Instant::now() + d);
        let mut slots = self.shared.slots.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if self.shared.shutting_down.load(Ordering::Acquire) {
                return Err(RuntimeError::Shutdown);
            }
            let preferred = if self.shared.next_slot_cursor.load(Ordering::Acquire) == 0 {
                SlotId::Slot0
            } else {
                SlotId::Slot1
            };
            let chosen = if !slots[preferred.index()].busy
                && slots[preferred.index()].machine.phase() == HandoffPhase::Idle
            {
                Some(preferred)
            } else if !slots[preferred.flip().index()].busy
                && slots[preferred.flip().index()].machine.phase() == HandoffPhase::Idle
            {
                Some(preferred.flip())
            } else {
                None
            };
            if let Some(slot) = chosen {
                let submission_id = self
                    .shared
                    .next_submission_id
                    .fetch_add(1, Ordering::Relaxed);
                let entry = &mut slots[slot.index()];
                entry.machine.acquire_for_staging(submission_id)?;
                entry.busy = true;
                return Ok(SlotLease {
                    shared: Arc::clone(&self.shared),
                    slot,
                    submission_id,
                    submitted: false,
                });
            }
            match deadline {
                None => {
                    slots = self
                        .shared
                        .slot_cvar
                        .wait(slots)
                        .unwrap_or_else(|e| e.into_inner());
                }
                Some(end) => {
                    let now = Instant::now();
                    if now >= end {
                        return Err(RuntimeError::AcquireTimeout);
                    }
                    let (next_slots, _) = self
                        .shared
                        .slot_cvar
                        .wait_timeout(slots, end.saturating_duration_since(now))
                        .unwrap_or_else(|e| e.into_inner());
                    slots = next_slots;
                }
            }
        }
    }

    /// Convenience non-blocking submit onto an explicit `slot` (runs `DMA_BUF_SYNC` on `input_bos`).
    pub fn submit_on_slot(
        &self,
        slot: SlotId,
        submission: RuntimeSubmission,
    ) -> Result<RuntimeFuture<B>, RuntimeError> {
        let mut lease = self.try_acquire_slot(slot)?;
        if submission.input_bos.is_empty() {
            lease.mark_ready_no_write()?;
        } else {
            let input_bos = submission.input_bos.clone();
            lease.begin_cpu_write(&input_bos)?;
            lease.end_cpu_write(&input_bos)?;
        }
        lease.submit(submission)
    }

    /// Convenience non-blocking submit onto the next idle PingPong slot (`Slot0 <-> Slot1`).
    pub fn submit_next_idle(
        &self,
        submission: RuntimeSubmission,
    ) -> Result<RuntimeFuture<B>, RuntimeError> {
        let mut lease = self.acquire_next_slot()?;
        if submission.input_bos.is_empty() {
            lease.mark_ready_no_write()?;
        } else {
            let input_bos = submission.input_bos.clone();
            lease.begin_cpu_write(&input_bos)?;
            lease.end_cpu_write(&input_bos)?;
        }
        lease.submit(submission)
    }

    /// Convenience blocking-acquire submit for multi-threaded producer pipelines.
    pub fn submit_blocking(
        &self,
        submission: RuntimeSubmission,
        acquire_timeout: Option<Duration>,
    ) -> Result<RuntimeFuture<B>, RuntimeError> {
        let mut lease = self.acquire_slot_blocking(acquire_timeout)?;
        if submission.input_bos.is_empty() {
            lease.mark_ready_no_write()?;
        } else {
            let input_bos = submission.input_bos.clone();
            lease.begin_cpu_write(&input_bos)?;
            lease.end_cpu_write(&input_bos)?;
        }
        lease.submit(submission)
    }

    /// Current handoff phase of `slot`.
    #[must_use]
    pub fn slot_phase(&self, slot: SlotId) -> HandoffPhase {
        let slots = self.shared.slots.lock().unwrap_or_else(|e| e.into_inner());
        slots[slot.index()].machine.phase()
    }

    /// Returns `true` iff `slot` is currently occupied (staging, queued, executing, or readback).
    #[must_use]
    pub fn slot_busy(&self, slot: SlotId) -> bool {
        let slots = self.shared.slots.lock().unwrap_or_else(|e| e.into_inner());
        slots[slot.index()].busy
    }

    /// Current memory accounting snapshot (`gpu_mem_limit_pct() == 0.0`).
    #[must_use]
    pub fn memory_snapshot(&self) -> MemorySnapshot {
        self.shared.backend.memory_snapshot()
    }

    /// Snapshot runtime counters, firmware generation, and pinned E-core CPUs.
    #[must_use]
    pub fn stats(&self) -> RuntimeStats {
        RuntimeStats {
            submitted_jobs: self.shared.submitted_jobs.load(Ordering::Acquire),
            completed_jobs: self.shared.completed_jobs.load(Ordering::Acquire),
            failed_jobs: self.shared.failed_jobs.load(Ordering::Acquire),
            hung_resets: self.shared.hung_resets.load(Ordering::Acquire),
            fw_generation: self.shared.fw_generation.load(Ordering::Acquire),
            slot0_executions: self.shared.slot_exec_counts[0].load(Ordering::Acquire),
            slot1_executions: self.shared.slot_exec_counts[1].load(Ordering::Acquire),
            memory: self.shared.backend.memory_snapshot(),
            pinned_cpus: self.pinned_cpus.clone(),
        }
    }

    /// CPU indices the E-core worker thread was pinned to.
    #[must_use]
    pub fn pinned_cpus(&self) -> &[usize] {
        &self.pinned_cpus
    }

    /// ABI version reported by the underlying [`Backend`].
    #[must_use]
    pub const fn abi_version(&self) -> AneAbiVersion {
        self.abi_version
    }

    /// Initiate graceful shutdown (idempotent): rejects new submissions, wakes blocked
    /// slot acquirers, and lets already-queued work drain cleanly.
    pub fn shutdown(&self) {
        self.shared.shutting_down.store(true, Ordering::Release);
        {
            let _slots = self.shared.slots.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.slot_cvar.notify_all();
        }
        {
            let mut queue = self.shared.queue.lock().unwrap_or_else(|e| e.into_inner());
            queue.shutdown = true;
            self.shared.queue_cvar.notify_all();
        }
    }

    /// Shut down gracefully and wait for the E-core worker thread to exit.
    pub fn shutdown_and_join(mut self) {
        self.shutdown();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl<B: Backend> Drop for PingPongRuntime<B> {
    fn drop(&mut self) {
        self.shutdown();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

// ============================================================================
// E-core worker loop & per-job DMA-BUF / `sync_file` execution engine
// ============================================================================

fn worker_loop<B: Backend>(shared: Arc<RuntimeShared<B>>) {
    loop {
        let item = {
            let mut queue = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(next) = queue.items.pop_front() {
                    break Some(next);
                }
                if queue.shutdown {
                    break None;
                }
                queue = shared
                    .queue_cvar
                    .wait(queue)
                    .unwrap_or_else(|e| e.into_inner());
            }
        };

        let Some(item) = item else {
            break;
        };

        execute_work_item(&shared, item);
    }
}

fn execute_work_item<B: Backend>(shared: &Arc<RuntimeShared<B>>, item: WorkItem<B>) {
    let WorkItem {
        slot,
        submission_id,
        enqueued_at,
        submission,
        completion,
    } = item;

    let queue_wait_duration = enqueued_at.elapsed();
    let completion_fence = submission
        .signal_fence
        .clone()
        .unwrap_or_else(|| SoftwareSyncFence::new(format!("ane-slot{}-sub{submission_id}", slot.index())));

    let mut slot_released = false;
    let result = run_slot_pipeline(
        shared,
        slot,
        submission_id,
        queue_wait_duration,
        submission,
        Arc::clone(&completion_fence),
        &mut slot_released,
    );

    match result {
        Ok(receipt) => {
            shared.completed_jobs.fetch_add(1, Ordering::AcqRel);
            shared.slot_exec_counts[slot.index()].fetch_add(1, Ordering::Relaxed);
            completion.complete(Ok(receipt));
        }
        Err(err) => {
            let errno = err.to_fence_errno();
            let _ = completion_fence.signal_error(errno);
            shared.failed_jobs.fetch_add(1, Ordering::AcqRel);
            if !slot_released {
                shared.abort_and_release_slot(slot, errno);
            }
            completion.complete(Err(err));
        }
    }
}

fn run_slot_pipeline<B: Backend>(
    shared: &Arc<RuntimeShared<B>>,
    slot: SlotId,
    submission_id: u64,
    queue_wait_duration: Duration,
    mut submission: RuntimeSubmission,
    completion_fence: Arc<SoftwareSyncFence>,
    slot_released: &mut bool,
) -> Result<RuntimeReceipt<B>, RuntimeError> {
    // 1. Wait on incoming producer `sync_file` / timeline / AMX prep latch.
    let fence_wait_start = Instant::now();
    if submission.has_wait_gate() {
        {
            let mut slots = shared.slots.lock().unwrap_or_else(|e| e.into_inner());
            slots[slot.index()].machine.begin_fence_wait()?;
        }
        if let Some(ref fence) = submission.wait_fence {
            fence.wait(shared.config.producer_wait_timeout)?;
        }
        if let Some((ref timeline, target)) = submission.wait_timeline {
            timeline.wait_until(target, shared.config.producer_wait_timeout)?;
        }
        if let Some(ref latch) = submission.amx_ready {
            latch.wait(shared.config.producer_wait_timeout)?;
        }
    }
    let fence_wait_duration = fence_wait_start.elapsed();

    // 2. Enter `ExecutingAne` (enforces closed CPU sync brackets).
    {
        let mut slots = shared.slots.lock().unwrap_or_else(|e| e.into_inner());
        slots[slot.index()].machine.enter_ane_exec()?;
    }

    // 3. Execute synchronous `DRM_IOCTL_ANE_EXEC` with automatic `hung_stop=1` recovery.
    let mut req = ExecRequest {
        slot,
        submission_id,
        program: submission.program,
        priority: submission.priority,
        timeout_ms: submission.timeout_ms,
        io: submission.io,
        sram_working_set_bytes: submission.sram_working_set_bytes,
    };

    let mut retried_after_reset = false;
    let outcome = match shared.backend.exec(&req) {
        Ok(out) => out,
        Err(err) if err.is_hung_stop_errno() => {
            let prev_resets = shared.hung_resets.fetch_add(1, Ordering::AcqRel);
            let next_resets = prev_resets.saturating_add(1);
            if next_resets > shared.config.max_hung_resets {
                shared
                    .hung_resets
                    .store(shared.config.max_hung_resets, Ordering::Release);
                return Err(RuntimeError::HungResetCapExceeded {
                    resets: prev_resets,
                    cap: shared.config.max_hung_resets,
                });
            }
            let new_gen = shared.fw_generation.fetch_add(1, Ordering::AcqRel) + 1;
            let reloaded = shared
                .backend
                .reload_program(req.program, new_gen)
                .map_err(|reload_err| RuntimeError::ReloadFailed {
                    errno: reload_err.as_errno().unwrap_or(EIO),
                    generation: new_gen,
                })?;
            req.program = reloaded;
            submission.program = reloaded;
            retried_after_reset = true;
            shared.backend.exec(&req).map_err(|retry_err| {
                RuntimeError::ExecFailed {
                    errno: retry_err.as_errno().unwrap_or(EIO),
                    generation: new_gen,
                }
            })?
        }
        Err(err) => {
            return match err {
                BackendError::KernelErrno(errno) => Err(RuntimeError::ExecFailed {
                    errno,
                    generation: shared.fw_generation.load(Ordering::Acquire),
                }),
                other => Err(RuntimeError::Backend(other)),
            };
        }
    };

    // 4. Exit `ExecutingAne -> SignalingHandoff` and verify zero AGX GPU VRAM BEFORE signaling.
    {
        let mut slots = shared.slots.lock().unwrap_or_else(|e| e.into_inner());
        slots[slot.index()]
            .machine
            .exit_ane_exec(retried_after_reset)?;
    }

    let memory_snapshot = shared.backend.memory_snapshot();
    memory_snapshot.assert_zero_agx_vram()?;
    let fw_generation = shared.fw_generation.load(Ordering::Acquire);

    // 5. Perform DMA-BUF CPU read coherency sync (and for `AutoRelease`, complete slot release)
    //    STRICTLY BEFORE signaling `timeline`, `wakeup_eventfd`, and `completion_fence` so woken
    //    consumers always observe coherent output BOs and any sync error cleanly faults the fence.
    let start_read = DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ;
    let end_read = DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ;

    match submission.readback_mode {
        ReadbackMode::AutoRelease => {
            let mut started_count = 0usize;
            for bo in &submission.output_bos {
                if let Err(err) = shared.backend.dma_buf_sync(*bo, start_read) {
                    for prev in &submission.output_bos[..started_count] {
                        let _ = shared.backend.dma_buf_sync(*prev, end_read);
                    }
                    return Err(RuntimeError::Backend(err));
                }
                started_count += 1;
            }
            for bo in &submission.output_bos {
                shared.backend.dma_buf_sync(*bo, end_read)?;
            }
            let audit = {
                let mut slots = shared.slots.lock().unwrap_or_else(|e| e.into_inner());
                let entry = &mut slots[slot.index()];
                entry.machine.signal_output_handoff(1)?;
                entry.machine.begin_dma_buf_sync(start_read)?;
                entry.machine.end_dma_buf_sync(end_read)?;
                let audit = entry.machine.release_to_idle()?;
                // Release slot BEFORE waking consumers so immediate resubmission never races.
                entry.busy = false;
                *slot_released = true;
                shared.slot_cvar.notify_all();
                audit
            };

            if let Some((ref timeline, value)) = submission.signal_timeline {
                timeline.signal(value)?;
            }
            if let Some(ref efd) = submission.wakeup_eventfd {
                efd.signal(1)
                    .map_err(|err| RuntimeError::SignalFailed(format!("eventfd: {err}")))?;
            }
            let _ = completion_fence.signal_ok();

            Ok(RuntimeReceipt {
                slot,
                submission_id,
                program: submission.program,
                fw_generation,
                retried_after_reset,
                queue_wait_duration,
                fence_wait_duration,
                exec_duration: outcome.exec_duration,
                bytes_touched: outcome.bytes_touched,
                completion_fence,
                handoff_audit: Some(audit),
                memory_snapshot,
                readback_guard: None,
            })
        }
        ReadbackMode::ExplicitReadback => {
            let mut started_count = 0usize;
            for bo in &submission.output_bos {
                if let Err(err) = shared.backend.dma_buf_sync(*bo, start_read) {
                    for prev in &submission.output_bos[..started_count] {
                        let _ = shared.backend.dma_buf_sync(*prev, end_read);
                    }
                    return Err(RuntimeError::Backend(err));
                }
                started_count += 1;
            }
            let state_res = {
                let mut slots = shared.slots.lock().unwrap_or_else(|e| e.into_inner());
                let entry = &mut slots[slot.index()];
                entry
                    .machine
                    .signal_output_handoff(1)
                    .and_then(|()| entry.machine.begin_dma_buf_sync(start_read))
            };
            if let Err(handoff_err) = state_res {
                for bo in &submission.output_bos {
                    let _ = shared.backend.dma_buf_sync(*bo, end_read);
                }
                return Err(RuntimeError::Handoff(handoff_err));
            }

            if let Some((ref timeline, value)) = submission.signal_timeline
                && let Err(err) = timeline.signal(value)
            {
                for bo in &submission.output_bos {
                    let _ = shared.backend.dma_buf_sync(*bo, end_read);
                }
                return Err(RuntimeError::from(err));
            }
            if let Some(ref efd) = submission.wakeup_eventfd
                && let Err(err) = efd.signal(1)
            {
                for bo in &submission.output_bos {
                    let _ = shared.backend.dma_buf_sync(*bo, end_read);
                }
                return Err(RuntimeError::SignalFailed(format!("eventfd: {err}")));
            }
            let _ = completion_fence.signal_ok();

            let guard = ReadbackGuard {
                shared: Arc::clone(shared),
                slot,
                output_bos: submission.output_bos,
                released: false,
            };
            Ok(RuntimeReceipt {
                slot,
                submission_id,
                program: submission.program,
                fw_generation,
                retried_after_reset,
                queue_wait_duration,
                fence_wait_duration,
                exec_duration: outcome.exec_duration,
                bytes_touched: outcome.bytes_touched,
                completion_fence,
                handoff_audit: None,
                memory_snapshot,
                readback_guard: Some(guard),
            })
        }
    }
}
