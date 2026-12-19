//! Double-buffered E-core PingPong async worker runtime (`Open-H14-TriSilicon v0.2`).
//!
//! Wraps Apple M2 (`T8112` / H14G, `linux-aurora 7.3`) synchronous-only
//! `DRM_IOCTL_ANE_EXEC` behind:
//!
//! - [`Backend`]: pluggable execution & BO backend trait ([`LiveDrmBackend`] for
//!   caller-owned `/dev/accel/accelN` fds + [`LoopbackBackend`] for zero-hardware
//!   offline testing and Week-4 StencilANE HWX execution).
//! - [`SlotHandoffMachine`], [`SyncFence`], [`SoftwareSyncFence`], [`KernelSyncFile`]:
//!   exact Linux `dma-buf` (`DMA_BUF_IOCTL_SYNC`, `EXPORT_SYNC_FILE`, `IMPORT_SYNC_FILE`)
//!   and `sync_file` (`SYNC_IOC_MERGE`, `FILE_INFO`, `SET_DEADLINE`) handoff state machine.
//! - [`MemoryLedger`] / [`MemorySnapshot`]: strict `0% gpu_mem_limit_pct` (`0 B` AGX
//!   GPU VRAM), `<= 32 MiB` H14G SRAM, and `<= 512 MiB` `bo_total_max_mb` enforcement.
//! - [`PingPongRuntime`]: dedicated efficiency-core worker thread managing two strictly
//!   exclusive double-buffered slots (`Slot0` / `Slot1`) with RAII [`SlotLease`] staging,
//!   [`ReadbackGuard`] readback, non-blocking [`RuntimeFuture`] (`core::future::Future`),
//!   and capped `hung_stop=1` (`-ENODEV`/`-EIO`) firmware generation recovery.
//!
//! **CRITICAL SAFETY GUARDRAIL:** This module NEVER loads, probes, or unblacklists
//! `ane_t6021.ko`.

pub mod backend;
pub mod handoff;
pub mod worker;

#[cfg(test)]
mod tests;

pub use backend::{
    Backend, BackendError, BufferHandle, BufferSpec, EIO, EINVAL, ENODEV, ETIMEDOUT, ExecOutcome,
    ExecProbeHook, ExecRequest, FaultStep, LiveDrmBackend, LoopbackBackend, LoopbackConfig,
    LoopbackExecContext, LoopbackExecTrace, LoopbackKernel, LoopbackMode, ProgramFormat,
    ProgramHandle, ProgramImage,
};
pub use handoff::{
    BufferKind, CpuSyncBracket, DMA_BUF_IOCTL_EXPORT_SYNC_FILE, DMA_BUF_IOCTL_IMPORT_SYNC_FILE,
    DmaBufExportSyncFile, DmaBufImportSyncFile, FenceSnapshot, FenceStatus, HandoffAuditRecord,
    HandoffError, HandoffPhase, HandoffTransition, KernelSyncFile, MemoryLedger, MemoryPolicy,
    MemoryPolicyError, MemorySnapshot, SYNC_IOC_FILE_INFO, SYNC_IOC_MAGIC, SYNC_IOC_MERGE,
    SYNC_IOC_SET_DEADLINE, SlotHandoffMachine, SoftwareSyncFence, SyncFence, SyncFenceInfo,
    SyncFileInfo, SyncMergeData, SyncSetDeadline, dma_buf_export_sync_file,
    dma_buf_import_sync_file, dma_buf_sync_fd, round_up_m2_page,
};
pub use worker::{
    PingPongRuntime, ReadbackGuard, ReadbackMode, RuntimeConfig, RuntimeError, RuntimeFuture,
    RuntimeReceipt, RuntimeStats, RuntimeSubmission, SlotLease,
};
