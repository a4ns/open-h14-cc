use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::thread;
use std::time::Duration;

use ane_abi::{
    DMA_BUF_SYNC_END, DMA_BUF_SYNC_READ, DMA_BUF_SYNC_RW, DMA_BUF_SYNC_START, DMA_BUF_SYNC_WRITE,
    H14_SAFE_SRAM_CAP_BYTES, H14_SRAM_BYTES, M2_PAGE_SIZE,
};

use super::*;
use crate::{AmxReadyLatch, EventFd, IslandDecision, SlotId, SoftwareTimeline, TimelineSync, block_on};

fn setup_loopback_program(
    rt: &PingPongRuntime<LoopbackBackend>,
    hwx_payload: Vec<u8>,
    sram_bytes: usize,
) -> (BufferHandle, ProgramHandle) {
    let sec_len = hwx_payload.len().max(4096) as u64;
    let sec_bo = rt
        .allocate_bo(BufferSpec::ane_bo(sec_len))
        .expect("alloc section BO");
    if !hwx_payload.is_empty() {
        rt.write_bo(sec_bo, 0, &hwx_payload)
            .expect("write section payload");
    }
    let image = ProgramImage::single_section("test-h14-prog", sec_bo, hwx_payload, sram_bytes);
    let prog = rt.load_program(&image).expect("load program");
    (sec_bo, prog)
}

#[test]
fn uapi_dmabuf_and_sync_file_ioctls_match_linux_7_3_arm64() {
    assert_eq!(DMA_BUF_IOCTL_EXPORT_SYNC_FILE, 0xc008_6202);
    assert_eq!(DMA_BUF_IOCTL_IMPORT_SYNC_FILE, 0x4008_6203);
    assert_eq!(SYNC_IOC_MERGE, 0xc030_3e03);
    assert_eq!(SYNC_IOC_FILE_INFO, 0xc038_3e04);
    assert_eq!(SYNC_IOC_SET_DEADLINE, 0x4010_3e05);

    assert!(DmaBufExportSyncFile::new(DMA_BUF_SYNC_READ as u32).validate().is_ok());
    assert!(DmaBufExportSyncFile::new(DMA_BUF_SYNC_RW as u32).validate().is_ok());
    assert!(DmaBufExportSyncFile::new(0).validate().is_err());
    assert!(DmaBufExportSyncFile::new(0x10).validate().is_err());

    assert!(DmaBufImportSyncFile::new(DMA_BUF_SYNC_WRITE as u32, 3).validate().is_ok());
    assert!(DmaBufImportSyncFile::new(DMA_BUF_SYNC_WRITE as u32, -1).validate().is_err());

    let merge = SyncMergeData::new("agx-to-ane-slot0", 7);
    assert_eq!(&merge.name[..16], b"agx-to-ane-slot0");
    assert_eq!(merge.name[16], 0);
    assert_eq!(merge.fd2, 7);
    assert_eq!(merge.pad, 0);
}

#[test]
fn handoff_state_machine_enforces_exact_dmabuf_sync_and_rejects_illegal_transitions() {
    let mut sm = SlotHandoffMachine::new(SlotId::Slot0);
    assert_eq!(sm.phase(), HandoffPhase::Idle);
    assert!(!sm.is_cpu_write_allowed());
    assert!(!sm.is_cpu_read_allowed());
    assert!(!sm.is_device_exec_allowed());

    // Cannot begin DMA_BUF sync or exec while Idle.
    assert!(matches!(
        sm.begin_dma_buf_sync(DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE),
        Err(HandoffError::InvalidTransition {
            from: HandoffPhase::Idle,
            ..
        })
    ));
    assert!(matches!(
        sm.enter_ane_exec(),
        Err(HandoffError::InvalidTransition {
            from: HandoffPhase::Idle,
            ..
        })
    ));

    // Acquire -> CpuStaging.
    sm.acquire_for_staging(1).expect("acquire");
    assert_eq!(sm.phase(), HandoffPhase::CpuStaging);
    assert!(!sm.is_cpu_write_allowed());

    // Cannot enqueue before closing write bracket or marking ready.
    assert!(matches!(
        sm.enqueue_to_worker(false),
        Err(HandoffError::InvalidTransition {
            from: HandoffPhase::CpuStaging,
            ..
        })
    ));

    // Invalid flags (missing RW or passing END to begin) rejected.
    assert!(matches!(
        sm.begin_dma_buf_sync(DMA_BUF_SYNC_START),
        Err(HandoffError::InvalidSyncFlags(_))
    ));
    assert!(matches!(
        sm.begin_dma_buf_sync(DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE),
        Err(HandoffError::InvalidSyncFlags(_))
    ));
    assert!(matches!(
        sm.begin_dma_buf_sync(DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ),
        Err(HandoffError::InvalidTransition { .. })
    ));

    // Open WRITE bracket.
    sm.begin_dma_buf_sync(DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE)
        .expect("start write sync");
    assert!(sm.is_cpu_write_allowed());
    assert_eq!(sm.sync_bracket(), CpuSyncBracket::WriteActive);

    // Double START rejected; enqueue with open bracket rejected; mismatched END rejected.
    assert!(matches!(
        sm.begin_dma_buf_sync(DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE),
        Err(HandoffError::UnclosedCpuSyncBracket { .. })
    ));
    assert!(matches!(
        sm.enqueue_to_worker(false),
        Err(HandoffError::UnclosedCpuSyncBracket { .. })
    ));
    assert!(matches!(
        sm.end_dma_buf_sync(DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ),
        Err(HandoffError::MismatchedSyncEnd { .. })
    ));

    // Close WRITE bracket -> ReadyToSubmit.
    sm.end_dma_buf_sync(DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE)
        .expect("end write sync");
    assert_eq!(sm.phase(), HandoffPhase::ReadyToSubmit);
    assert_eq!(sm.sync_bracket(), CpuSyncBracket::Closed);
    assert!(!sm.is_cpu_write_allowed());

    // DeviceQueued -> WaitingFence -> ExecutingAne -> SignalingHandoff -> CpuReadback -> Idle.
    sm.enqueue_to_worker(true).expect("enqueue");
    assert!(sm.begin_dma_buf_sync(DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ).is_err());
    sm.begin_fence_wait().expect("begin fence wait");
    sm.enter_ane_exec().expect("enter exec");
    assert!(sm.is_device_exec_allowed());
    assert!(sm.release_to_idle().is_err());
    sm.exit_ane_exec(false).expect("exit exec");
    sm.signal_output_handoff(1).expect("signal handoff");
    assert_eq!(sm.phase(), HandoffPhase::CpuReadback);

    // Open READ bracket, verify read allowed, reject release while open, close & release.
    sm.begin_dma_buf_sync(DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ)
        .expect("start read sync");
    assert!(sm.is_cpu_read_allowed());
    assert!(matches!(
        sm.release_to_idle(),
        Err(HandoffError::UnclosedCpuSyncBracket { .. })
    ));
    sm.end_dma_buf_sync(DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ)
        .expect("end read sync");
    let audit = sm.release_to_idle().expect("release to idle");
    assert_eq!(sm.phase(), HandoffPhase::Idle);
    assert!(audit.completed_cleanly);
    assert!(audit.sync_brackets_balanced());
    assert_eq!(audit.dma_buf_sync_starts, 2);
    assert_eq!(audit.dma_buf_sync_ends, 2);
    assert!(audit.input_fence_waited);
    assert!(audit.output_fence_signaled);
}

#[test]
fn software_sync_fence_merge_error_propagation_and_timeout() {
    let f_a = SoftwareSyncFence::new("agx-slice-0");
    let f_b = SoftwareSyncFence::new("amx-prep-0");
    let merged = SoftwareSyncFence::merge(&f_a, &f_b, "ane-in-merged");
    merged.set_deadline_ns(123_456_789);
    assert_eq!(merged.status(), FenceStatus::Active);
    assert_eq!(merged.snapshot().num_fences, 2);
    assert_eq!(merged.snapshot().deadline_ns, Some(123_456_789));

    // Timeout while unsignaled.
    assert!(matches!(
        merged.wait(Some(Duration::from_millis(2))),
        Err(HandoffError::FenceTimeout { .. })
    ));

    // Signaling only one input leaves merged Active.
    assert!(f_a.signal_ok());
    assert!(!f_a.signal_ok()); // idempotent
    assert_eq!(merged.status(), FenceStatus::Active);

    // Signaling second input transitions merged -> Signaled.
    assert!(f_b.signal_ok());
    assert_eq!(merged.status(), FenceStatus::Signaled);
    assert!(merged.wait(Some(Duration::from_millis(50))).is_ok());

    // Error propagation on merge: error on one leaf immediately errors merged fence.
    let e_a = SoftwareSyncFence::new("producer-ok");
    let e_b = SoftwareSyncFence::new("producer-fault");
    let e_merged = SoftwareSyncFence::merge(&e_a, &e_b, "merged-fault");
    assert!(e_b.signal_error(ENODEV));
    assert_eq!(e_merged.status(), FenceStatus::Error(-ENODEV));
    assert!(matches!(
        e_merged.wait(Some(Duration::from_millis(50))),
        Err(HandoffError::FenceSignaledError { status, .. }) if status == -ENODEV
    ));
}

#[test]
fn memory_ledger_enforces_zero_agx_vram_m2_page_alignment_and_sram_cap() {
    let policy = MemoryPolicy {
        bo_total_max_bytes: 64 * 1024, // 4 M2 pages (64 KiB)
        udmabuf_max_bytes: 32 * 1024,  // 2 M2 pages (32 KiB)
        sram_hard_cap_bytes: H14_SRAM_BYTES,
        sram_safe_cap_bytes: H14_SAFE_SRAM_CAP_BYTES,
    };
    let backend = LoopbackBackend::new(LoopbackConfig {
        memory_policy: policy,
        ..LoopbackConfig::default()
    });

    // AGX GPU VRAM is strictly forbidden (0% gpu_mem_limit_pct).
    let vram_err = backend.allocate_bo(BufferSpec::agx_gpu_vram_forbidden(16_384));
    assert_eq!(
        vram_err,
        Err(BackendError::MemoryPolicy(
            MemoryPolicyError::AgxVramForbidden {
                requested_bytes: 16_384
            }
        ))
    );

    // Strict alignment rejects non-16 KiB size; auto-aligned rounds up to 16 KiB.
    assert!(matches!(
        backend.allocate_bo(BufferSpec::strict_ane_bo(4096)),
        Err(BackendError::MemoryPolicy(
            MemoryPolicyError::MisalignedM2Page { .. }
        ))
    ));
    let bo1 = backend
        .allocate_bo(BufferSpec::ane_bo(1024))
        .expect("alloc logical 1 KiB -> 16 KiB aligned");
    assert_eq!(bo1.logical_size, 1024);
    assert_eq!(bo1.aligned_size, M2_PAGE_SIZE as u64);

    let udma = backend
        .allocate_bo(BufferSpec::udmabuf_staging(32_768))
        .expect("alloc 32 KiB udmabuf staging");
    assert_eq!(udma.aligned_size, 32_768);

    // Exceeding bo_total_max_bytes fails cleanly.
    assert!(matches!(
        backend.allocate_bo(BufferSpec::ane_bo(64 * 1024)),
        Err(BackendError::MemoryPolicy(
            MemoryPolicyError::BudgetExceeded {
                kind: BufferKind::AneBo,
                ..
            }
        ))
    ));

    // Exceeding 32 MiB SRAM cap fails cleanly during program load.
    let bad_prog = ProgramImage::single_section("too-big-sram", bo1, vec![0u8; 64], H14_SRAM_BYTES + 1);
    assert!(matches!(
        backend.load_program(&bad_prog),
        Err(BackendError::MemoryPolicy(
            MemoryPolicyError::SramCapExceeded { .. }
        ))
    ));

    let snap = backend.memory_snapshot();
    assert_eq!(snap.agx_vram_bytes_live, 0);
    assert_eq!(snap.agx_vram_bytes_peak, 0);
    assert_eq!(snap.agx_vram_rejected_attempts, 1);
    assert_eq!(snap.gpu_mem_limit_pct(), 0.0);
    assert_eq!(snap.assert_zero_agx_vram(), Ok(()));
    assert_eq!(snap.assert_within_sram_cap(), Ok(()));
    assert_eq!(snap.ane_bo_bytes_live, M2_PAGE_SIZE as u64);
    assert_eq!(snap.udmabuf_bytes_live, 32_768);

    backend.free_bo(bo1).expect("free bo1");
    backend.free_bo(udma).expect("free udma");
    let snap_after = backend.memory_snapshot();
    assert_eq!(snap_after.ane_bo_bytes_live, 0);
    assert_eq!(snap_after.udmabuf_bytes_live, 0);
    assert_eq!(snap_after.active_bo_count, 0);
    assert_eq!(snap_after.gpu_mem_limit_pct(), 0.0);
}

#[test]
fn double_buffered_ping_pong_true_parallel_slot_overlap_zero_contention() {
    let backend = Arc::new(LoopbackBackend::new(LoopbackConfig {
        mode: LoopbackMode::XorTransform(0x5A),
        ..LoopbackConfig::default()
    }));

    // Gate Slot0 inside `Backend::exec` using a barrier so we deterministically prove
    // Slot1 can stage (`begin_cpu_write`, `write_bo`, `end_cpu_write`) and enqueue
    // WHILE Slot0 is actively blocked inside synchronous `DRM_IOCTL_ANE_EXEC`!
    let slot0_entered = Arc::new(Barrier::new(2));
    let slot0_release = Arc::new(Barrier::new(2));
    let entered_clone = Arc::clone(&slot0_entered);
    let release_clone = Arc::clone(&slot0_release);
    backend.set_on_exec_hook(Some(Arc::new(move |req: &ExecRequest| {
        if req.slot == SlotId::Slot0 {
            entered_clone.wait();
            release_clone.wait();
        }
    })));

    let rt = PingPongRuntime::spawn_shared(Arc::clone(&backend), RuntimeConfig::default())
        .expect("spawn runtime");
    let (_sec, prog) = setup_loopback_program(&rt, b"H14G_HWX_V2".to_vec(), 4 * 1024 * 1024);

    let s0_in = rt.allocate_bo(BufferSpec::ane_bo(4096)).expect("s0_in");
    let s0_out = rt.allocate_bo(BufferSpec::ane_bo(4096)).expect("s0_out");
    let s1_in = rt
        .allocate_bo(BufferSpec::udmabuf_staging(4096))
        .expect("s1_in");
    let s1_out = rt
        .allocate_bo(BufferSpec::udmabuf_staging(4096))
        .expect("s1_out");

    // Stage and submit Slot0.
    let mut lease0 = rt.try_acquire_slot(SlotId::Slot0).expect("acquire slot 0");
    // Unsynced write must be rejected!
    assert!(lease0.write_bo(s0_in, 0, &[1, 2, 3, 4]).is_err());
    lease0
        .stage_write_bo(s0_in, 0, &[0x10, 0x20, 0x30, 0x40])
        .expect("stage slot 0 write");
    let fut0 = lease0
        .submit(
            RuntimeSubmission::new(prog, vec![s0_in.exec_io(0, 1), s0_out.exec_io(1, 2)])
                .with_output_bos(vec![s0_out])
                .with_sram_working_set_bytes(4 * 1024 * 1024),
        )
        .expect("submit slot 0");

    // Wait until E-core worker is INSIDE blocking `Backend::exec` for Slot0.
    slot0_entered.wait();
    assert_eq!(rt.slot_phase(SlotId::Slot0), HandoffPhase::ExecutingAne);
    assert!(matches!(
        rt.try_acquire_slot(SlotId::Slot0),
        Err(RuntimeError::SlotBusy(SlotId::Slot0))
    ));

    // CONCURRENTLY stage and enqueue Slot1 while Slot0 is blocked inside `exec`!
    let mut lease1 = rt.try_acquire_slot(SlotId::Slot1).expect("acquire slot 1");
    lease1
        .stage_write_bo(s1_in, 0, &[0xAA, 0xBB, 0xCC, 0xDD])
        .expect("stage slot 1 concurrently");
    let fut1 = lease1
        .submit(
            RuntimeSubmission::new(prog, vec![s1_in.exec_io(0, 1), s1_out.exec_io(1, 2)])
                .with_output_bos(vec![s1_out])
                .with_sram_working_set_bytes(4 * 1024 * 1024),
        )
        .expect("submit slot 1 while slot 0 blocked");
    assert_eq!(rt.slot_phase(SlotId::Slot1), HandoffPhase::DeviceQueued);

    // Release Slot0 from `exec` and collect both completions via `Future::poll` (`block_on`).
    slot0_release.wait();
    let r0 = block_on(fut0).expect("slot 0 receipt");
    let r1 = block_on(fut1).expect("slot 1 receipt");

    assert_eq!(r0.slot, SlotId::Slot0);
    assert_eq!(r1.slot, SlotId::Slot1);
    assert_eq!(r0.completion_fence.status(), FenceStatus::Signaled);
    assert_eq!(r1.completion_fence.status(), FenceStatus::Signaled);
    assert!(r0.handoff_audit.as_ref().unwrap().sync_brackets_balanced());
    assert!(r1.handoff_audit.as_ref().unwrap().sync_brackets_balanced());
    assert_eq!(r0.memory_snapshot.gpu_mem_limit_pct(), 0.0);
    assert_eq!(r1.memory_snapshot.gpu_mem_limit_pct(), 0.0);

    let mut out0 = [0u8; 4];
    let mut out1 = [0u8; 4];
    rt.read_bo(s0_out, 0, &mut out0).expect("read s0_out");
    rt.read_bo(s1_out, 0, &mut out1).expect("read s1_out");
    assert_eq!(out0, [0x10 ^ 0x5A, 0x20 ^ 0x5A, 0x30 ^ 0x5A, 0x40 ^ 0x5A]);
    assert_eq!(out1, [0xAA ^ 0x5A, 0xBB ^ 0x5A, 0xCC ^ 0x5A, 0xDD ^ 0x5A]);

    let traces = backend.exec_log();
    assert_eq!(traces.len(), 2);
    assert_eq!(traces[0].worker_thread_name, "ane-pingpong-rt");
}

#[test]
fn explicit_readback_guard_locks_slot_until_finish_and_drop_rolls_back_cleanly() {
    let backend = Arc::new(LoopbackBackend::new(LoopbackConfig {
        mode: LoopbackMode::CopyFirstToLast,
        ..LoopbackConfig::default()
    }));
    let rt = PingPongRuntime::spawn_shared(Arc::clone(&backend), RuntimeConfig::default())
        .expect("spawn runtime");
    let (_sec, prog) = setup_loopback_program(&rt, vec![1, 2, 3, 4], 1024 * 1024);

    let in_bo = rt.allocate_bo(BufferSpec::ane_bo(256)).expect("in_bo");
    let out_bo = rt.allocate_bo(BufferSpec::ane_bo(256)).expect("out_bo");

    // 1. Test `SlotLease` drop without submit releases slot cleanly back to Idle.
    {
        let mut lease = rt.try_acquire_slot(SlotId::Slot0).expect("acquire");
        lease.begin_cpu_write(&[in_bo]).expect("open write");
        assert!(rt.slot_busy(SlotId::Slot0));
        // Dropped here without submit!
    }
    assert!(!rt.slot_busy(SlotId::Slot0));
    assert_eq!(rt.slot_phase(SlotId::Slot0), HandoffPhase::Idle);

    // 2. Test `ExplicitReadback`: slot remains locked in `CpuReadback` until `guard.finish()`.
    let payload = b"open-h14-explicit-readback-check";
    let mut lease = rt.try_acquire_slot(SlotId::Slot0).expect("re-acquire");
    lease
        .stage_write_bo(in_bo, 0, payload)
        .expect("stage payload");
    let fut = lease
        .submit(
            RuntimeSubmission::new(prog, vec![in_bo.exec_io(0, 1), out_bo.exec_io(1, 2)])
                .with_output_bos(vec![out_bo])
                .with_readback_mode(ReadbackMode::ExplicitReadback),
        )
        .expect("submit explicit readback");

    let receipt = fut.wait().expect("wait explicit readback");
    assert_eq!(rt.slot_phase(SlotId::Slot0), HandoffPhase::CpuReadback);
    assert!(rt.slot_busy(SlotId::Slot0));
    // Premature reuse MUST fail with SlotBusy until consumer finishes readback!
    assert!(matches!(
        rt.try_acquire_slot(SlotId::Slot0),
        Err(RuntimeError::SlotBusy(SlotId::Slot0))
    ));

    let guard = receipt.readback_guard.expect("readback guard present");
    let mut read_back = vec![0u8; payload.len()];
    guard
        .read_bo(out_bo, 0, &mut read_back)
        .expect("read inside guard");
    assert_eq!(read_back, payload);

    let audit = guard.finish().expect("finish readback");
    assert!(audit.completed_cleanly);
    assert!(audit.sync_brackets_balanced());
    assert_eq!(rt.slot_phase(SlotId::Slot0), HandoffPhase::Idle);
    assert!(!rt.slot_busy(SlotId::Slot0));

    // 3. Verify dropping `RuntimeFuture` with `ExplicitReadback` still releases the slot cleanly.
    let mut lease2 = rt.try_acquire_slot(SlotId::Slot0).expect("acquire again");
    lease2.mark_ready_no_write().expect("ready");
    let fut2 = lease2
        .submit(
            RuntimeSubmission::new(prog, vec![in_bo.exec_io(0, 1), out_bo.exec_io(1, 2)])
                .with_output_bos(vec![out_bo])
                .with_readback_mode(ReadbackMode::ExplicitReadback),
        )
        .expect("submit dropped future");
    let done_fence = SoftwareSyncFence::new("wait-drop");
    drop(fut2);
    // Spin briefly via a fresh submission wait to ensure worker drained & dropped ReadbackGuard.
    let _ = done_fence;
    let lease_after = rt
        .acquire_slot_blocking(Some(Duration::from_secs(2)))
        .expect("slot released after dropped future");
    drop(lease_after);
}

#[test]
fn pluggable_loopback_kernel_executes_numerical_hwx_payload_through_pingpong() {
    // Demonstrates exact Week-4 StencilANE integration pattern:
    // HWX payload encodes 8 bytes `[scale: f32 LE, bias: f32 LE]`; custom kernel reads
    // f32 input tensor from IO[0], evaluates `y = scale * x + bias`, writes to IO[1].
    let backend = LoopbackBackend::with_custom_kernel(|ctx| {
        let hwx = ctx.program_hwx();
        if hwx.len() < 8 {
            return Err(EINVAL);
        }
        let scale = f32::from_le_bytes(hwx[0..4].try_into().map_err(|_| EINVAL)?);
        let bias = f32::from_le_bytes(hwx[4..8].try_into().map_err(|_| EINVAL)?);
        let in_bytes = ctx.read_io(0)?;
        if in_bytes.len() % 4 != 0 {
            return Err(EINVAL);
        }
        let mut out_bytes = Vec::with_capacity(in_bytes.len());
        for chunk in in_bytes.as_chunks::<4>().0 {
            let x = f32::from_le_bytes(*chunk);
            let y = x * scale + bias;
            out_bytes.extend_from_slice(&y.to_le_bytes());
        }
        ctx.write_io(1, &out_bytes)
    });

    let rt = PingPongRuntime::spawn(backend, RuntimeConfig::default()).expect("spawn");
    let mut hwx = Vec::with_capacity(8);
    hwx.extend_from_slice(&2.5f32.to_le_bytes());
    hwx.extend_from_slice(&(-1.25f32).to_le_bytes());
    let (_sec, prog) = setup_loopback_program(&rt, hwx, 8 * 1024 * 1024);

    let input_vals = [-2.0f32, -0.5, 0.0, 1.0, 3.5, 7.25, 16.0, 42.0];
    let byte_len = (input_vals.len() * 4) as u64;
    let in_bo = rt.allocate_bo(BufferSpec::ane_bo(byte_len)).expect("in");
    let out_bo = rt.allocate_bo(BufferSpec::ane_bo(byte_len)).expect("out");

    let mut in_bytes = Vec::with_capacity(byte_len as usize);
    for &x in &input_vals {
        in_bytes.extend_from_slice(&x.to_le_bytes());
    }

    let in_fence = SoftwareSyncFence::new("agx-producer");
    let out_timeline = Arc::new(SoftwareTimeline::new(0));
    let amx_latch = Arc::new(AmxReadyLatch::new());
    let wakeup_efd = Arc::new(EventFd::new().expect("eventfd"));

    let mut lease = rt.acquire_next_slot().expect("acquire slot");
    lease
        .stage_write_bo(in_bo, 0, &in_bytes)
        .expect("stage tensor");
    let fut = lease
        .submit(
            RuntimeSubmission::new(prog, vec![in_bo.exec_io(0, 1), out_bo.exec_io(1, 2)])
                .with_output_bos(vec![out_bo])
                .with_sram_working_set_bytes(8 * 1024 * 1024)
                .with_wait_fence(SyncFence::software(Arc::clone(&in_fence)))
                .with_amx_ready(Arc::clone(&amx_latch))
                .with_signal_timeline(Arc::clone(&out_timeline) as Arc<dyn TimelineSync>, 99)
                .with_wakeup_eventfd(Arc::clone(&wakeup_efd)),
        )
        .expect("submit numerical job");

    assert!(!fut.is_ready());
    in_fence.signal_ok();
    amx_latch.mark_ready();

    let receipt = block_on(fut).expect("numerical job complete");
    assert_eq!(out_timeline.current(), 99);
    assert_eq!(wakeup_efd.try_drain().expect("drain efd"), 1);
    assert_eq!(receipt.memory_snapshot.gpu_mem_limit_pct(), 0.0);
    assert!(receipt.memory_snapshot.sram_working_set_peak_bytes <= H14_SRAM_BYTES);

    let mut out_bytes = vec![0u8; byte_len as usize];
    rt.read_bo(out_bo, 0, &mut out_bytes).expect("read output");
    for (idx, chunk) in out_bytes.as_chunks::<4>().0.iter().enumerate() {
        let got = f32::from_le_bytes(*chunk);
        let expected = input_vals[idx] * 2.5 - 1.25;
        assert_eq!(got.to_bits(), expected.to_bits(), "mismatch at idx {idx}");
    }
}

#[test]
fn hung_stop_recovery_bumps_generation_enforces_cap_and_signals_error_fence() {
    let backend = Arc::new(LoopbackBackend::default());
    backend.enqueue_exec_faults([
        FaultStep::ExecErrno(ENODEV),
        FaultStep::Pass,
        FaultStep::ExecErrno(EIO),
        FaultStep::Pass,
        FaultStep::ExecErrno(ENODEV),
    ]);

    let cfg = RuntimeConfig {
        max_hung_resets: 2,
        ..RuntimeConfig::default()
    };
    let rt = PingPongRuntime::spawn_shared(Arc::clone(&backend), cfg).expect("spawn");
    let (_sec, prog) = setup_loopback_program(&rt, vec![0xDE, 0xAD], 1024 * 1024);
    let in_bo = rt.allocate_bo(BufferSpec::ane_bo(64)).expect("in");
    let out_bo = rt.allocate_bo(BufferSpec::ane_bo(64)).expect("out");
    let io = vec![in_bo.exec_io(0, 1), out_bo.exec_io(1, 2)];

    let r1 = rt
        .submit_on_slot(SlotId::Slot0, RuntimeSubmission::new(prog, io.clone()))
        .expect("submit 1")
        .wait()
        .expect("recover ENODEV");
    assert!(r1.retried_after_reset);
    assert_eq!(r1.fw_generation, 2);
    assert_ne!(r1.program.prog_id, prog.prog_id);

    let r2 = rt
        .submit_on_slot(SlotId::Slot1, RuntimeSubmission::new(r1.program, io.clone()))
        .expect("submit 2")
        .wait()
        .expect("recover EIO");
    assert!(r2.retried_after_reset);
    assert_eq!(r2.fw_generation, 3);
    assert_eq!(backend.reload_log().len(), 2);

    // Third hung_stop trips cap (2/2) and signals completion fence with negative error status!
    let err_fence = SoftwareSyncFence::new("cap-trip-fence");
    let r3 = rt
        .submit_on_slot(
            SlotId::Slot0,
            RuntimeSubmission::new(r2.program, io)
                .with_signal_fence(Arc::clone(&err_fence)),
        )
        .expect("submit 3")
        .wait();
    assert!(matches!(
        r3,
        Err(RuntimeError::HungResetCapExceeded { resets: 2, cap: 2 })
    ));
    assert!(matches!(err_fence.status(), FenceStatus::Error(s) if s < 0));
    assert!(!rt.slot_busy(SlotId::Slot0));
    assert_eq!(rt.slot_phase(SlotId::Slot0), HandoffPhase::Idle);
}

#[test]
fn island_gate_and_sram_cap_reject_invalid_submissions_without_leaking_slots() {
    let cfg = RuntimeConfig {
        enforce_island_gate: true,
        ..RuntimeConfig::default()
    };
    let rt = PingPongRuntime::spawn(LoopbackBackend::default(), cfg).expect("spawn");
    let (_sec, prog) = setup_loopback_program(&rt, vec![1, 2, 3, 4], 4 * 1024 * 1024);
    let bo = rt.allocate_bo(BufferSpec::ane_bo(64)).expect("bo");

    // Below 10 ms island floor -> rejected, slot released cleanly via Drop.
    let mut lease = rt.try_acquire_slot(SlotId::Slot0).expect("acquire");
    lease.mark_ready_no_write().expect("ready");
    let err = lease.submit(
        RuntimeSubmission::new(prog, vec![bo.exec_io(0, 1)])
            .with_sram_working_set_bytes(8 * 1024 * 1024)
            .with_island_estimates(4_000, 200),
    );
    assert!(matches!(
        err,
        Err(RuntimeError::IslandRejected(
            IslandDecision::BelowIslandFloor { .. }
        ))
    ));
    assert!(!rt.slot_busy(SlotId::Slot0));

    // Exceeding 32 MiB SRAM -> rejected, slot released cleanly.
    let mut lease2 = rt.try_acquire_slot(SlotId::Slot0).expect("acquire 2");
    lease2.mark_ready_no_write().expect("ready 2");
    let err2 = lease2.submit(
        RuntimeSubmission::new(prog, vec![bo.exec_io(0, 1)])
            .with_sram_working_set_bytes(H14_SRAM_BYTES + 1)
            .with_island_estimates(15_000, 500),
    );
    assert!(matches!(
        err2,
        Err(RuntimeError::MemoryPolicy(
            MemoryPolicyError::SramCapExceeded { .. }
        ))
    ));
    assert!(!rt.slot_busy(SlotId::Slot0));

    // Valid island (>=10ms, <=10% DART flush, <=30 MiB SRAM) succeeds.
    let receipt = rt
        .submit_on_slot(
            SlotId::Slot0,
            RuntimeSubmission::new(prog, vec![bo.exec_io(0, 1)])
                .with_sram_working_set_bytes(16 * 1024 * 1024)
                .with_island_estimates(15_000, 1_000),
        )
        .expect("valid island submit")
        .wait()
        .expect("valid island exec");
    assert_eq!(receipt.memory_snapshot.gpu_mem_limit_pct(), 0.0);
}

#[test]
fn stress_concurrent_multithreaded_pingpong_1200_submissions_integrity_and_zero_vram() {
    const THREADS: usize = 8;
    const ITERS_PER_THREAD: usize = 150; // 1,200 overlapped submissions
    const XOR_KEY: u8 = 0xA5;

    let backend = Arc::new(LoopbackBackend::new(LoopbackConfig {
        mode: LoopbackMode::XorTransform(XOR_KEY),
        ..LoopbackConfig::default()
    }));
    let rt = Arc::new(
        PingPongRuntime::spawn_shared(Arc::clone(&backend), RuntimeConfig::default())
            .expect("spawn stress runtime"),
    );
    let (_sec, prog) = setup_loopback_program(&rt, vec![0x48, 0x31, 0x34, 0x47], 12 * 1024 * 1024);

    // Pre-allocate dedicated per-slot IO BO pairs (Slot0 and Slot1) — mirrors real
    // double-buffered PingPong hardware rings without cross-slot data aliasing!
    let slot_bos: [(BufferHandle, BufferHandle); 2] = [
        (
            rt.allocate_bo(BufferSpec::ane_bo(256)).expect("s0_in"),
            rt.allocate_bo(BufferSpec::ane_bo(256)).expect("s0_out"),
        ),
        (
            rt.allocate_bo(BufferSpec::udmabuf_staging(256))
                .expect("s1_in"),
            rt.allocate_bo(BufferSpec::udmabuf_staging(256))
                .expect("s1_out"),
        ),
    ];

    let start_barrier = Arc::new(Barrier::new(THREADS));
    let completed = Arc::new(AtomicUsize::new(0));
    let mut handles = Vec::with_capacity(THREADS);

    for tid in 0..THREADS {
        let rt_c = Arc::clone(&rt);
        let barrier_c = Arc::clone(&start_barrier);
        let completed_c = Arc::clone(&completed);

        handles.push(thread::spawn(move || {
            let efd = Arc::new(EventFd::new().expect("thread eventfd"));
            let timeline = Arc::new(SoftwareTimeline::new(0));
            barrier_c.wait();

            for iter in 0..ITERS_PER_THREAD {
                let mut lease = rt_c
                    .acquire_slot_blocking(Some(Duration::from_secs(10)))
                    .expect("acquire slot under contention");
                let slot = lease.slot();
                let (in_bo, out_bo) = slot_bos[slot.index()];

                // Deterministic unique 64-byte payload per (tid, iter).
                let mut payload = [0u8; 64];
                for (i, byte) in payload.iter_mut().enumerate() {
                    *byte = ((tid as u8).wrapping_mul(31))
                        ^ ((iter as u8).wrapping_mul(17))
                        ^ (i as u8);
                }

                lease
                    .stage_write_bo(in_bo, 0, &payload)
                    .expect("stage write");

                // Alternate AutoRelease & ExplicitReadback across iterations under load.
                let use_explicit = (tid + iter) % 2 == 0;
                let mode = if use_explicit {
                    ReadbackMode::ExplicitReadback
                } else {
                    ReadbackMode::AutoRelease
                };

                let in_fence = SoftwareSyncFence::signaled("stress-in-fence");
                let tl_val = (iter as u64) + 1;
                let mut sub = RuntimeSubmission::new(
                    prog,
                    vec![in_bo.exec_io_sized(0, 1, 64), out_bo.exec_io_sized(1, 2, 64)],
                )
                .with_output_bos(vec![out_bo])
                .with_sram_working_set_bytes(12 * 1024 * 1024)
                .with_wait_fence(SyncFence::software(in_fence))
                .with_signal_timeline(Arc::clone(&timeline) as Arc<dyn TimelineSync>, tl_val)
                .with_wakeup_eventfd(Arc::clone(&efd))
                .with_readback_mode(mode);

                if iter % 5 == 0 {
                    let latch = Arc::new(AmxReadyLatch::new());
                    latch.mark_ready();
                    sub = sub.with_amx_ready(latch);
                }

                let fut = lease.submit(sub).expect("submit under stress");
                let receipt = if iter % 3 == 0 {
                    block_on(fut).expect("block_on completion")
                } else {
                    fut.wait_timeout(Duration::from_secs(10))
                        .expect("wait_timeout completion")
                };

                assert_eq!(receipt.completion_fence.status(), FenceStatus::Signaled);
                assert_eq!(receipt.memory_snapshot.gpu_mem_limit_pct(), 0.0);
                assert_eq!(receipt.memory_snapshot.agx_vram_bytes_peak, 0);
                assert_eq!(timeline.current(), tl_val);
                assert!(efd.try_drain().expect("drain efd") >= 1);

                // Verify exact payload integrity under ExplicitReadback (where slot is
                // exclusively held until `finish()`) so no concurrent writer can overwrite `out_bo`!
                if let Some(guard) = receipt.readback_guard {
                    let mut got = [0u8; 64];
                    guard.read_bo(out_bo, 0, &mut got).expect("guarded read");
                    for i in 0..64 {
                        assert_eq!(
                            got[i],
                            payload[i] ^ XOR_KEY,
                            "checksum mismatch tid={tid} iter={iter} byte={i}"
                        );
                    }
                    let audit = guard.finish().expect("finish explicit readback");
                    assert!(audit.completed_cleanly);
                    assert!(audit.sync_brackets_balanced());
                } else {
                    let audit = receipt.handoff_audit.expect("auto-release audit");
                    assert!(audit.completed_cleanly);
                    assert!(audit.sync_brackets_balanced());
                }

                completed_c.fetch_add(1, Ordering::Relaxed);
            }
        }));
    }

    for h in handles {
        h.join().expect("stress worker thread clean");
    }

    let total = THREADS * ITERS_PER_THREAD;
    assert_eq!(completed.load(Ordering::Acquire), total);

    let stats = rt.stats();
    assert_eq!(stats.submitted_jobs, total as u64);
    assert_eq!(stats.completed_jobs, total as u64);
    assert_eq!(stats.failed_jobs, 0);
    assert!(stats.slot0_executions > 0, "Slot0 must be exercised");
    assert!(stats.slot1_executions > 0, "Slot1 must be exercised");
    assert_eq!(
        stats.slot0_executions + stats.slot1_executions,
        total as u64
    );
    assert_eq!(stats.memory.gpu_mem_limit_pct(), 0.0);
    assert_eq!(stats.memory.agx_vram_bytes_live, 0);
    assert_eq!(stats.memory.agx_vram_bytes_peak, 0);
    assert!(stats.memory.sram_working_set_peak_bytes <= H14_SRAM_BYTES);
    assert!(!rt.slot_busy(SlotId::Slot0));
    assert!(!rt.slot_busy(SlotId::Slot1));

    // Free slot BOs and verify zero leaked bytes.
    for (i_bo, o_bo) in slot_bos {
        rt.free_bo(i_bo).expect("free in");
        rt.free_bo(o_bo).expect("free out");
    }
    assert_eq!(rt.memory_snapshot().udmabuf_bytes_live, 0);
    assert_eq!(rt.memory_snapshot().gpu_mem_limit_pct(), 0.0);
}

#[test]
fn stress_hung_recovery_and_graceful_shutdown_under_contention() {
    let backend = Arc::new(LoopbackBackend::default());
    // Inject periodic recoverable hung_stop faults amid normal traffic.
    let mut faults = Vec::new();
    for i in 0..40 {
        if i % 10 == 3 {
            faults.push(FaultStep::ExecErrno(ENODEV));
            faults.push(FaultStep::Pass);
        } else if i % 10 == 7 {
            faults.push(FaultStep::ExecErrno(EIO));
            faults.push(FaultStep::Pass);
        } else {
            faults.push(FaultStep::Pass);
        }
    }
    backend.enqueue_exec_faults(faults);

    let cfg = RuntimeConfig {
        max_hung_resets: 10,
        ..RuntimeConfig::default()
    };
    let rt = Arc::new(PingPongRuntime::spawn_shared(Arc::clone(&backend), cfg).expect("spawn"));
    let (_sec, prog) = setup_loopback_program(&rt, vec![0xAA; 16], 2 * 1024 * 1024);
    let prog_shared = Arc::new(Mutex::new(prog));
    let bo = rt.allocate_bo(BufferSpec::ane_bo(128)).expect("bo");

    let mut threads = Vec::new();
    for _ in 0..4 {
        let rt_c = Arc::clone(&rt);
        let prog_c = Arc::clone(&prog_shared);
        threads.push(thread::spawn(move || {
            for _ in 0..10 {
                let p = *prog_c.lock().unwrap();
                match rt_c.submit_blocking(
                    RuntimeSubmission::new(p, vec![bo.exec_io(0, 1)]),
                    Some(Duration::from_secs(5)),
                ) {
                    Ok(fut) => {
                        if let Ok(receipt) = fut.wait()
                            && receipt.retried_after_reset
                        {
                            *prog_c.lock().unwrap() = receipt.program;
                        }
                    }
                    Err(RuntimeError::Shutdown) => break,
                    Err(other) => panic!("unexpected stress error: {other}"),
                }
            }
        }));
    }

    for t in threads {
        t.join().expect("recovery thread clean");
    }

    let stats = rt.stats();
    assert_eq!(stats.completed_jobs, 40);
    assert_eq!(stats.failed_jobs, 0);
    assert_eq!(stats.hung_resets, 8);
    assert_eq!(stats.fw_generation, 9);
    assert_eq!(stats.memory.gpu_mem_limit_pct(), 0.0);

    // Test racing shutdown while threads are blocked acquiring or submitting.
    let lease0 = rt.try_acquire_slot(SlotId::Slot0).expect("hold slot 0");
    let lease1 = rt.try_acquire_slot(SlotId::Slot1).expect("hold slot 1");

    let rt_waiter = Arc::clone(&rt);
    let waiter = thread::spawn(move || rt_waiter.acquire_slot_blocking(Some(Duration::from_secs(5))));
    thread::sleep(Duration::from_millis(5));
    rt.shutdown();

    assert!(matches!(waiter.join().expect("waiter join"), Err(RuntimeError::Shutdown)));
    drop(lease0);
    drop(lease1);

    // Submissions after shutdown fail immediately with RuntimeError::Shutdown.
    assert!(matches!(
        rt.try_acquire_slot(SlotId::Slot0),
        Err(RuntimeError::Shutdown)
    ));
}

#[test]
fn unclosed_dmabuf_write_bracket_blocks_submit_and_auto_rolls_back_slot() {
    let rt = PingPongRuntime::spawn(LoopbackBackend::default(), RuntimeConfig::default())
        .expect("spawn");
    let (_sec, prog) = setup_loopback_program(&rt, vec![1, 2, 3, 4], 1024 * 1024);
    let in_bo = rt.allocate_bo(BufferSpec::ane_bo(64)).expect("in");
    let out_bo = rt.allocate_bo(BufferSpec::ane_bo(64)).expect("out");

    // Open DMA_BUF_SYNC_START | WRITE and intentionally omit end_cpu_write before submit!
    let mut lease = rt.try_acquire_slot(SlotId::Slot0).expect("acquire");
    lease.begin_cpu_write(&[in_bo]).expect("begin write");
    lease.write_bo(in_bo, 0, &[7, 8, 9, 10]).expect("write");

    let err = lease.submit(RuntimeSubmission::new(
        prog,
        vec![in_bo.exec_io(0, 1), out_bo.exec_io(1, 2)],
    ));
    assert!(matches!(
        err,
        Err(RuntimeError::Handoff(HandoffError::UnclosedCpuSyncBracket {
            slot: SlotId::Slot0,
            active: CpuSyncBracket::WriteActive,
        }))
    ));
    // Lease drop rolled slot cleanly back to Idle!
    assert!(!rt.slot_busy(SlotId::Slot0));
    assert_eq!(rt.slot_phase(SlotId::Slot0), HandoffPhase::Idle);
}

#[test]
fn chained_merged_sync_fence_pipeline_orders_stage_a_before_stage_b_and_pins_ecores() {
    let backend = Arc::new(LoopbackBackend::new(LoopbackConfig {
        mode: LoopbackMode::XorTransform(0x33),
        ..LoopbackConfig::default()
    }));
    let rt = PingPongRuntime::spawn_shared(Arc::clone(&backend), RuntimeConfig::default())
        .expect("spawn");
    // On Apple M2 Air (and any Linux host exposing cpu_capacity), worker pins to E-cores.
    assert!(!rt.pinned_cpus().is_empty());

    let (_sec, prog) = setup_loopback_program(&rt, vec![0x01, 0x02], 2 * 1024 * 1024);
    let a_in = rt.allocate_bo(BufferSpec::ane_bo(64)).expect("a_in");
    let mid = rt.allocate_bo(BufferSpec::ane_bo(64)).expect("mid");
    let b_out = rt.allocate_bo(BufferSpec::ane_bo(64)).expect("b_out");

    let stage_a_gate = SoftwareSyncFence::new("stage-a-producer");
    let stage_a_done = SoftwareSyncFence::new("stage-a-done");
    let aux_ready = SoftwareSyncFence::new("aux-weight-ready");
    let stage_b_wait = SoftwareSyncFence::merge(&stage_a_done, &aux_ready, "stage-b-wait");

    // Stage A: a_in -> mid (XOR 0x33).
    let mut lease_a = rt.try_acquire_slot(SlotId::Slot0).expect("slot 0");
    lease_a
        .stage_write_bo(a_in, 0, &[0x11, 0x22, 0x33, 0x44])
        .expect("stage a_in");
    let fut_a = lease_a
        .submit(
            RuntimeSubmission::new(prog, vec![a_in.exec_io(0, 1), mid.exec_io(1, 2)])
                .with_output_bos(vec![mid])
                .with_wait_fence(SyncFence::software(Arc::clone(&stage_a_gate)))
                .with_signal_fence(Arc::clone(&stage_a_done)),
        )
        .expect("submit stage A");

    // Stage B: mid -> b_out (XOR 0x33 again -> restores original bytes!), waiting on merged fence.
    let mut lease_b = rt.try_acquire_slot(SlotId::Slot1).expect("slot 1");
    lease_b.mark_ready_no_write().expect("ready b");
    let fut_b = lease_b
        .submit(
            RuntimeSubmission::new(prog, vec![mid.exec_io(0, 1), b_out.exec_io(1, 2)])
                .with_output_bos(vec![b_out])
                .with_wait_fence(SyncFence::software(stage_b_wait)),
        )
        .expect("submit stage B");

    // Release Stage A first; Stage B must still wait on `aux_ready`.
    stage_a_gate.signal_ok();
    let rec_a = fut_a.wait().expect("stage A complete");
    assert_eq!(rec_a.completion_fence.status(), FenceStatus::Signaled);
    assert!(!fut_b.is_ready());

    // Release `aux_ready` so merged fence signals and Stage B executes!
    aux_ready.signal_ok();
    let rec_b = block_on(fut_b).expect("stage B complete");
    assert_eq!(rec_b.completion_fence.status(), FenceStatus::Signaled);

    let mut final_bytes = [0u8; 4];
    rt.read_bo(b_out, 0, &mut final_bytes).expect("read b_out");
    assert_eq!(final_bytes, [0x11, 0x22, 0x33, 0x44]);

    // Invalid DMA_BUF_SYNC flags rejected locally before issuing ioctl.
    assert!(dma_buf_sync_fd(-1, 1 << 9).is_err());
}

#[test]
fn readback_guard_finish_sync_error_releases_slot_and_avoids_deadlock() {
    let backend = Arc::new(LoopbackBackend::new(LoopbackConfig {
        mode: LoopbackMode::CopyFirstToLast,
        ..LoopbackConfig::default()
    }));
    let rt = PingPongRuntime::spawn_shared(Arc::clone(&backend), RuntimeConfig::default())
        .expect("spawn");
    let (_sec, prog) = setup_loopback_program(&rt, vec![1, 2, 3, 4], 1024 * 1024);
    let in_bo = rt.allocate_bo(BufferSpec::ane_bo(128)).expect("in");
    let out_bo = rt.allocate_bo(BufferSpec::ane_bo(128)).expect("out");

    let mut lease = rt.try_acquire_slot(SlotId::Slot0).expect("acquire");
    lease.stage_write_bo(in_bo, 0, b"hello-h14").expect("stage");
    let fut = lease
        .submit(
            RuntimeSubmission::new(prog, vec![in_bo.exec_io(0, 1), out_bo.exec_io(1, 2)])
                .with_output_bos(vec![out_bo])
                .with_readback_mode(ReadbackMode::ExplicitReadback),
        )
        .expect("submit");
    let receipt = fut.wait().expect("wait");
    let guard = receipt.readback_guard.expect("readback guard");

    // Inject a DMA_BUF_IOCTL_SYNC error during `ReadbackGuard::finish()`.
    backend.enqueue_sync_faults([Some(EIO)]);
    let finish_err = guard
        .finish()
        .expect_err("injected sync error must surface from finish()");
    assert!(matches!(
        finish_err,
        RuntimeError::Backend(BackendError::KernelErrno(EIO))
    ));

    // Slot0 MUST have returned to Idle and MUST NOT deadlock subsequent submissions!
    assert!(!rt.slot_busy(SlotId::Slot0));
    assert_eq!(rt.slot_phase(SlotId::Slot0), HandoffPhase::Idle);

    // Hold Slot1 so `acquire_slot_blocking` MUST re-acquire Slot0 specifically.
    let hold_slot1 = rt.try_acquire_slot(SlotId::Slot1).expect("hold slot1");
    let mut lease2 = rt
        .acquire_slot_blocking(Some(Duration::from_secs(2)))
        .expect("re-acquire slot0 without deadlock");
    assert_eq!(lease2.slot(), SlotId::Slot0);
    drop(hold_slot1);
    lease2
        .stage_write_bo(in_bo, 0, b"recovered")
        .expect("stage2");
    let rec2 = lease2
        .submit(
            RuntimeSubmission::new(prog, vec![in_bo.exec_io(0, 1), out_bo.exec_io(1, 2)])
                .with_output_bos(vec![out_bo]),
        )
        .expect("submit2")
        .wait()
        .expect("wait2");
    assert_eq!(rec2.completion_fence.status(), FenceStatus::Signaled);
    let mut got = [0u8; 9];
    rt.read_bo(out_bo, 0, &mut got).expect("read2");
    assert_eq!(&got, b"recovered");
}

#[test]
fn run_slot_pipeline_sync_error_faults_completion_fence_instead_of_premature_signal() {
    let backend = Arc::new(LoopbackBackend::new(LoopbackConfig {
        mode: LoopbackMode::CopyFirstToLast,
        ..LoopbackConfig::default()
    }));
    let rt = PingPongRuntime::spawn_shared(Arc::clone(&backend), RuntimeConfig::default())
        .expect("spawn");
    let (_sec, prog) = setup_loopback_program(&rt, vec![1, 2, 3, 4], 1024 * 1024);
    let in_bo = rt.allocate_bo(BufferSpec::ane_bo(128)).expect("in");
    let out_bo = rt.allocate_bo(BufferSpec::ane_bo(128)).expect("out");

    let fence = SoftwareSyncFence::new("sync-fail-fence");
    let timeline = Arc::new(SoftwareTimeline::new(0));

    let mut lease = rt.try_acquire_slot(SlotId::Slot0).expect("acquire");
    lease.stage_write_bo(in_bo, 0, b"payload").expect("stage");

    // Inject a DMA_BUF_SYNC_START | READ error right after exec completes!
    backend.enqueue_sync_faults([Some(EIO)]);

    let fut = lease
        .submit(
            RuntimeSubmission::new(prog, vec![in_bo.exec_io(0, 1), out_bo.exec_io(1, 2)])
                .with_output_bos(vec![out_bo])
                .with_signal_fence(Arc::clone(&fence))
                .with_signal_timeline(Arc::clone(&timeline) as Arc<dyn TimelineSync>, 42),
        )
        .expect("submit");

    let err = fut
        .wait()
        .expect_err("DMA_BUF_SYNC error must fail pipeline");
    assert!(matches!(
        err,
        RuntimeError::Backend(BackendError::KernelErrno(EIO))
    ));
    // Fence MUST be Error(-EIO) (not prematurely Signaled!) and timeline MUST NOT have advanced.
    assert_eq!(fence.status(), FenceStatus::Error(-EIO));
    assert_eq!(timeline.current(), 0);
    // Slot0 MUST be cleanly released back to Idle.
    assert!(!rt.slot_busy(SlotId::Slot0));
    assert_eq!(rt.slot_phase(SlotId::Slot0), HandoffPhase::Idle);
}

#[test]
fn live_drm_backend_rejects_synthetic_h14x_and_tracks_program_unload() {
    let dev_null = std::fs::File::open("/dev/null").expect("open /dev/null");
    let backend = LiveDrmBackend::from_owned_fd(dev_null.into(), MemoryPolicy::default());
    let dummy_bo = BufferHandle {
        bo_handle: 1,
        kind: BufferKind::AneBo,
        logical_size: 4096,
        aligned_size: 16_384,
        mmap_offset: 0,
    };

    // Synthetic clean-room "H14X" IR container MUST be rejected before issuing any DRM ioctl.
    let h14x_img = ProgramImage::single_section("clean-room-h14x", dummy_bo, b"H14X\x02\x00".to_vec(), 4096);
    assert_eq!(h14x_img.format, ProgramFormat::OpenH14IrContainer);
    assert!(matches!(
        backend.load_program(&h14x_img),
        Err(BackendError::Unsupported(_))
    ));

    // Mach-O MH_MAGIC_64 payload is auto-classified as AppleMachOHwx.
    let macho_img = ProgramImage::single_section(
        "apple-macho-hwx",
        dummy_bo,
        vec![0xcf, 0xfa, 0xed, 0xfe, 0, 0, 0, 0],
        4096,
    );
    assert_eq!(macho_img.format, ProgramFormat::AppleMachOHwx);

    // Unloading an unknown program returns UnknownProgram cleanly.
    assert_eq!(backend.loaded_program_count(), 0);
    assert!(matches!(
        backend.unload_program(ProgramHandle {
            prog_id: 7,
            proc_id: 8,
            generation: 1
        }),
        Err(BackendError::UnknownProgram {
            prog_id: 7,
            proc_id: 8
        })
    ));
}
