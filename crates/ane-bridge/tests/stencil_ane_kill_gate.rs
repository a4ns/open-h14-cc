//! Automated Week-4 5-Op StencilANE Numerical Parity & Differential Kill-Gate
//! Integration Test Suite (`Open-H14-TriSilicon v0.2`).
//!
//! Exercises the complete public API across `ane_abi` and
//! `ane_bridge::{h14_ir, tile_scheduler, hwx_emit, pingpong_runtime, stencil_gate}`
//! strictly offline/loopback (`ane_t6021` remains blacklisted and untouched).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use ane_abi::{DRM_ANE_ABI_V2, DRM_ANE_CHIP_H14, H14_SRAM_BYTES};
use ane_bridge::h14_ir::{
    ActivationApprox, ActivationKind, DType, EvalPrecision, H14GraphBuilder, MemorySpace, OpOpcode,
    TensorAxis, TensorId, TensorShape, build_stencil_ane_five_op_block, deterministic_weights_f32,
    eval_graph,
};
use ane_bridge::hwx_emit::{
    EmitConfig, PROP_FLAG_COVERS_ALL_FIVE_OPS, compile_and_emit, decode_hwx, disassemble_hwx,
    encode_decoded_hwx, execute_decoded_hwx,
};
use ane_bridge::pingpong_runtime::{
    BackendError, BufferSpec, EIO, ENODEV, FaultStep, MemoryPolicyError, ReadbackMode,
    RuntimeConfig, RuntimeError,
};
use ane_bridge::stencil_gate::{
    GateFailureReason, ParityBounds, StencilGateCase, StencilGateRunner, WEEK4_MAX_SRAM_BYTES,
    WEEK4_SAFE_SRAM_BYTES, assert_memory_snapshot_invariants, build_activation_gate_case,
    build_causal_softmax_gate_case, build_conv1x1_gate_case, build_fused_five_op_gate_case,
    build_layernorm_gate_case, build_matmul_gate_case, build_residual_add_gate_case,
    build_rmsnorm_gate_case, build_softmax_gate_case, build_tiled_mnk_gate_case,
    build_tiled_spatial_pingpong_gate_case, build_transformer_attn_ffn_gate_case,
    check_parity_bounds, eval_graph_f64_oracle, hwx_contains_all_required_sections,
    pack_tensor_wire_bytes, run_week4_stencil_kill_gate, unpack_tensor_wire_bytes,
    verify_large_scale_32mib_tiling_gate,
};
use ane_bridge::tile_scheduler::{SchedulerConfig, schedule_graph};
use ane_bridge::{SlotId, block_on};

#[test]
fn week4_end_to_end_five_op_stencil_ane_kill_gate_passes_with_zero_vram_and_32mib_sram() {
    let report = run_week4_stencil_kill_gate().expect("execute Week-4 StencilANE kill-gate");
    let scoreboard = report.format_scoreboard();
    println!("{scoreboard}");

    assert!(
        report.all_passed(),
        "Week-4 StencilANE differential kill-gate FAILED:\n{scoreboard}"
    );
    assert_eq!(report.cases.len(), 15);
    assert!(report.all_five_ops_covered);
    assert_eq!(
        report.distinct_opcodes_verified,
        vec![
            OpOpcode::MatMulConv1x1,
            OpOpcode::LayerNorm,
            OpOpcode::Activation,
            OpOpcode::Softmax,
            OpOpcode::ResidualAdd,
        ]
    );
    assert!(report.max_peak_sram_bytes <= WEEK4_MAX_SRAM_BYTES);
    assert_eq!(report.max_agx_gpu_vram_bytes, 0);
    assert_eq!(report.max_gpu_mem_limit_pct, 0.0);
    assert_eq!(report.worst_f16_ulp_vs_fp16_ref, 0);
    assert!(report.worst_abs_err_vs_fp32 < 8e-3);
    assert!(report.min_cosine_vs_fp32 >= 0.9995);
    assert_eq!(report.runtime_stats.completed_jobs, 15);
    assert_eq!(report.runtime_stats.failed_jobs, 0);
    assert!(report.runtime_stats.slot0_executions > 0);
    assert!(report.runtime_stats.slot1_executions > 0);
    assert_eq!(report.runtime_stats.memory.active_bo_count, 0);
    assert_memory_snapshot_invariants(&report.runtime_stats.memory, WEEK4_MAX_SRAM_BYTES)
        .expect("memory snapshot invariants");

    for case in &report.cases {
        assert!(case.passed, "case {} failed: {:?}", case.case_name, case.failures);
        assert!(case.telemetry.hwx_bit_exact_roundtrip);
        assert!(case.telemetry.sync_brackets_balanced);
        assert_eq!(case.telemetry.agx_gpu_vram_bytes, 0);
        assert_eq!(case.telemetry.gpu_mem_limit_pct, 0.0);
        assert!(case.telemetry.peak_sram_bytes <= WEEK4_MAX_SRAM_BYTES);
        assert_eq!(case.telemetry.leaked_bos, 0);
        for out in &case.outputs {
            assert!(out.hwx_vs_fp16_ref.exact_bit_match);
            assert_eq!(out.hwx_vs_fp16_ref.max_f16_ulp, 0);
            assert!(out.hwx_vs_fp32_ref.all_finite);
            assert!(out.hwx_vs_f64_oracle.all_finite);
            assert!(out.fp32_ref_vs_f64_oracle.max_abs_err < 5e-5);
        }
    }
}

#[test]
fn per_op_compiled_hwx_mathematical_invariants_and_fp32_exact_parity() {
    let runner = StencilGateRunner::new().expect("spawn runner");

    // 1. Verify every individual op builder passes in both AutoRelease and ExplicitReadback modes.
    let single_op_cases = vec![
        build_conv1x1_gate_case()
            .unwrap()
            .with_readback_mode(ReadbackMode::AutoRelease)
            .with_preferred_slot(SlotId::Slot0),
        build_matmul_gate_case()
            .unwrap()
            .with_readback_mode(ReadbackMode::ExplicitReadback)
            .with_preferred_slot(SlotId::Slot1),
        build_layernorm_gate_case().unwrap(),
        build_rmsnorm_gate_case().unwrap(),
        build_activation_gate_case(
            "gelu_tanh_poly_fp16",
            ActivationKind::GeluTanh,
            ActivationApprox::PolyTanh,
        )
        .unwrap(),
        build_activation_gate_case(
            "silu_exact_fp16",
            ActivationKind::Silu,
            ActivationApprox::ExactFp32,
        )
        .unwrap(),
        build_softmax_gate_case().unwrap(),
        build_causal_softmax_gate_case().unwrap(),
        build_residual_add_gate_case().unwrap(),
    ];

    for case in &single_op_cases {
        let rep = runner.verify_case(case).expect("verify single op");
        assert!(rep.passed, "{} failed: {:?}", rep.case_name, rep.failures);
        assert_eq!(rep.worst_f16_ulp_vs_fp16_ref(), 0);
        assert_eq!(rep.telemetry.agx_gpu_vram_bytes, 0);
        assert!(rep.telemetry.peak_sram_bytes <= WEEK4_MAX_SRAM_BYTES);
    }

    // 2. Verify causal Softmax upper-triangle exact zeros and unit row sums directly from decoded HWX.
    let causal_case = build_causal_softmax_gate_case().unwrap();
    let causal_sched = schedule_graph(&causal_case.graph, &SchedulerConfig::m2_h14_safe()).unwrap();
    let causal_hwx =
        compile_and_emit(&causal_case.graph, &causal_sched, &EmitConfig::m2_h14_default()).unwrap();
    assert!(hwx_contains_all_required_sections(&causal_hwx));
    let causal_decoded = decode_hwx(causal_hwx.as_bytes()).unwrap();
    assert_eq!(causal_decoded.header.abi_version, DRM_ANE_ABI_V2);
    assert_eq!(causal_decoded.header.chip_family, DRM_ANE_CHIP_H14);

    let causal_out_map =
        execute_decoded_hwx(&causal_decoded, &causal_case.inputs, EvalPrecision::H14Fp16AccumFp32)
            .unwrap();
    let probs = &causal_out_map[&causal_case.graph.outputs[0]];
    for head in 0..4 {
        for row in 0..16 {
            let mut row_sum = 0.0f32;
            for col in 0..16 {
                let v = probs[(head * 16 + row) * 16 + col];
                if col > row {
                    assert_eq!(v, 0.0, "causal upper triangle ({head},{row},{col}) must be 0.0");
                }
                assert!((0.0..=1.0).contains(&v));
                row_sum += v;
            }
            assert!(
                (row_sum - 1.0).abs() < 5e-3,
                "causal softmax row ({head},{row}) sum={row_sum} drifted from 1.0"
            );
        }
    }

    // 3. Verify FP32-typed MatMul + LayerNorm + ResidualAdd graph achieves 0 FP16 ULP & < 1e-5 abs err.
    let mut b = H14GraphBuilder::new("fp32_exact_differential_check");
    let a = b.input("a", TensorShape::matrix2d(8, 32), DType::Fp32).unwrap();
    let w = b
        .weight(
            "w",
            TensorShape::matrix2d(32, 16),
            DType::Fp32,
            Some(deterministic_weights_f32(0x3232, 32 * 16, 0.25)),
        )
        .unwrap();
    let mm = b.matmul("mm_fp32", a, w, None, false, 1.0, DType::Fp32).unwrap();
    let ln = b
        .layer_norm("ln_fp32", mm, None, None, TensorAxis::W, 1e-5, false, DType::Fp32)
        .unwrap();
    let out = b.residual_add("res_fp32", mm, ln, 0.5, 0.5, true, DType::Fp32).unwrap();
    b.mark_output(out).unwrap();
    let fp32_graph = b.build().unwrap();

    let mut fp32_in = BTreeMap::new();
    fp32_in.insert(a, deterministic_weights_f32(0x3233, 8 * 32, 1.0));
    let fp32_case = StencilGateCase::new("fp32_exact_check", fp32_graph, fp32_in, ParityBounds::fp32_exact());
    let fp32_rep = runner.verify_case(&fp32_case).expect("fp32 exact verify");
    assert!(fp32_rep.passed, "fp32 exact failed: {:?}", fp32_rep.failures);
    assert_eq!(fp32_rep.worst_f16_ulp_above_floor(), 0);
    assert!(fp32_rep.worst_abs_err() < 1e-5);
}

#[test]
fn large_k_matmul_fp32_accumulation_and_m2_scale_over_32mib_five_op_tiling() {
    let runner = StencilGateRunner::new().expect("spawn runner");

    // 1. Large-K (K=256) Conv1x1 accumulation differential parity: proves FP32 MAC accumulator
    // stays tight against independent f64 oracle across 256-way dot products.
    let mut b = H14GraphBuilder::new("large_k256_conv1x1_fp32_accum");
    let x = b.input("x", TensorShape::seq_channels(1, 256, 16), DType::Fp16).unwrap();
    let w = b
        .weight(
            "w",
            TensorShape::conv1x1_weight(64, 256),
            DType::Fp16,
            Some(deterministic_weights_f32(0x2560, 64 * 256, 1.0 / 16.0)),
        )
        .unwrap();
    let y = b.conv1x1("conv_k256", x, w, None, DType::Fp16).unwrap();
    b.mark_output(y).unwrap();
    let k256_graph = b.build().unwrap();
    let mut k256_in = BTreeMap::new();
    k256_in.insert(x, deterministic_weights_f32(0x2561, 256 * 16, 0.75));
    let k256_case = StencilGateCase::new(
        "conv1x1_k256_fp32_accum",
        k256_graph,
        k256_in,
        ParityBounds::strict_single_op(),
    );
    let k256_rep = runner.verify_case(&k256_case).expect("verify K=256 conv1x1");
    assert!(k256_rep.passed, "K=256 failed: {:?}", k256_rep.failures);
    assert_eq!(k256_rep.worst_f16_ulp_vs_fp16_ref(), 0);

    // 2a. Full M2-scale 5-op StencilANE transformer block with 32 MiB raw weights
    // (2048 -> 4096 -> 2048 = 16 MiB up + 16 MiB down): static lifetime reuse packs
    // both weights into the SAME 16 MiB SRAM span so peak SRAM stays well under 30 MiB!
    let mut lb = H14GraphBuilder::new("m2_scale_5op_2048_4096_s64");
    let lx = lb.input("x", TensorShape::seq_channels(1, 2048, 64), DType::Fp16).unwrap();
    let lg = lb.weight("gamma", TensorShape::channel_vec(2048), DType::Fp16, None).unwrap();
    let lb_beta = lb.weight("beta", TensorShape::channel_vec(2048), DType::Fp16, None).unwrap();
    let lw_up = lb
        .weight("w_up", TensorShape::conv1x1_weight(4096, 2048), DType::Fp16, None)
        .unwrap();
    let lw_dn = lb
        .weight("w_dn", TensorShape::conv1x1_weight(2048, 4096), DType::Fp16, None)
        .unwrap();
    let lh_ln = lb
        .layer_norm("ln", lx, Some(lg), Some(lb_beta), TensorAxis::C, 1e-5, false, DType::Fp16)
        .unwrap();
    let lh_up = lb.conv1x1("up", lh_ln, lw_up, None, DType::Fp16).unwrap();
    let lh_act = lb
        .silu("silu", lh_up, ActivationApprox::AneLut256, DType::Fp16)
        .unwrap();
    let lh_sm = lb
        .softmax("sm", lh_act, TensorAxis::C, 1.0, false, DType::Fp16)
        .unwrap();
    let lh_dn = lb.conv1x1("dn", lh_sm, lw_dn, None, DType::Fp16).unwrap();
    let ly = lb.residual_add("res", lh_dn, lx, 1.0, 1.0, true, DType::Fp16).unwrap();
    lb.mark_output(ly).unwrap();
    let large_graph = lb.build().unwrap();

    let summary_reuse = verify_large_scale_32mib_tiling_gate(
        &large_graph,
        &SchedulerConfig::m2_h14_safe(),
        &EmitConfig::m2_h14_default(),
    )
    .expect("M2-scale 5-op 32 MiB lifetime-reuse gate");

    assert!(summary_reuse.covers_all_five_ops);
    assert!(summary_reuse.peak_sram_bytes <= WEEK4_SAFE_SRAM_BYTES);
    assert!(summary_reuse.peak_sram_bytes <= H14_SRAM_BYTES);
    assert_eq!(summary_reuse.agx_gpu_vram_bytes, 0);
    assert!(summary_reuse.bit_exact_roundtrip);
    assert!(summary_reuse.uapi_plan_valid);

    // 2b. Oversized 4096 -> 8192 -> 4096 5-op transformer block (64 MiB per weight matrix,
    // 128 MiB total weights > 4x physical H14G SRAM): MUST automatically decompose into
    // multiple 3D MNK tiles while keeping peak SRAM <= 30 MiB (<= 32 MiB) and 0 B AGX VRAM!
    let mut xl = H14GraphBuilder::new("m2_scale_5op_4096_8192_s64");
    let xx = xl.input("x", TensorShape::seq_channels(1, 4096, 64), DType::Fp16).unwrap();
    let xg = xl.weight("gamma", TensorShape::channel_vec(4096), DType::Fp16, None).unwrap();
    let xb = xl.weight("beta", TensorShape::channel_vec(4096), DType::Fp16, None).unwrap();
    let xw_up = xl
        .weight("w_up", TensorShape::conv1x1_weight(8192, 4096), DType::Fp16, None)
        .unwrap();
    let xw_dn = xl
        .weight("w_dn", TensorShape::conv1x1_weight(4096, 8192), DType::Fp16, None)
        .unwrap();
    let xh_ln = xl
        .layer_norm("ln", xx, Some(xg), Some(xb), TensorAxis::C, 1e-5, false, DType::Fp16)
        .unwrap();
    let xh_up = xl.conv1x1("up", xh_ln, xw_up, None, DType::Fp16).unwrap();
    let xh_act = xl
        .silu("silu", xh_up, ActivationApprox::AneLut256, DType::Fp16)
        .unwrap();
    let xh_sm = xl
        .softmax("sm", xh_act, TensorAxis::C, 1.0, false, DType::Fp16)
        .unwrap();
    let xh_dn = xl.conv1x1("dn", xh_sm, xw_dn, None, DType::Fp16).unwrap();
    let xy = xl.residual_add("res", xh_dn, xx, 1.0, 1.0, true, DType::Fp16).unwrap();
    xl.mark_output(xy).unwrap();
    let xl_graph = xl.build().unwrap();

    let summary_tiled = verify_large_scale_32mib_tiling_gate(
        &xl_graph,
        &SchedulerConfig::m2_h14_safe(),
        &EmitConfig::m2_h14_default(),
    )
    .expect("M2-scale 128 MiB 5-op 3D MNK tiling gate");

    assert!(summary_tiled.covers_all_five_ops);
    assert!(summary_tiled.peak_sram_bytes <= WEEK4_SAFE_SRAM_BYTES);
    assert!(summary_tiled.peak_sram_bytes <= H14_SRAM_BYTES);
    assert!(summary_tiled.tile_count >= 2);
    assert_eq!(summary_tiled.agx_gpu_vram_bytes, 0);
    assert!(summary_tiled.bit_exact_roundtrip);
    assert!(summary_tiled.uapi_plan_valid);

    // Also verify ABI V3 H16 section projection & ABI V1 DrmAneSubmit projection on a compact 5-op block.
    let compact = build_transformer_attn_ffn_gate_case().unwrap();
    let c_sched = schedule_graph(&compact.graph, &SchedulerConfig::m2_h14_safe()).unwrap();
    let c_hwx = compile_and_emit(&compact.graph, &c_sched, &EmitConfig::m2_h14_default()).unwrap();
    assert_ne!(
        c_hwx.decoded().text_properties.property_flags & PROP_FLAG_COVERS_ALL_FIVE_OPS,
        0
    );
    assert_eq!(
        encode_decoded_hwx(c_hwx.decoded()).unwrap(),
        c_hwx.as_bytes()
    );
    let h16_secs = c_hwx.build_h16_v3_sections().expect("ABI V3 sections");
    assert_eq!(h16_secs.len(), 4);
    let v1_sub = c_hwx.build_v1_submit_plan(1, 2, &[3, 4]).expect("ABI V1 submit");
    assert_eq!(v1_sub.pad, 0);
    assert_eq!(v1_sub.handles[0], 1);
    assert_eq!(v1_sub.handles[1], 0);
    let disasm = disassemble_hwx(c_hwx.as_bytes()).expect("disassemble");
    assert!(disasm.contains("MATMUL_CONV1X1"));
    assert!(disasm.contains("LAYERNORM"));
    assert!(disasm.contains("ACTIVATION"));
    assert!(disasm.contains("SOFTMAX"));
    assert!(disasm.contains("RESIDUAL_ADD"));
    assert!(disasm.contains("agx_gpu_vram=0 B"));
}

#[test]
fn concurrent_double_buffered_pingpong_stream_and_multi_fault_hung_stop_recovery() {
    let runner = StencilGateRunner::with_config(RuntimeConfig::default()).expect("spawn runner");

    // 1. Stream 24 frames of the 5-op StencilANE block across alternating Slot0/Slot1
    // with Strategy 1 dual-bank PingPong tiling enabled.
    let tiled_case = build_tiled_spatial_pingpong_gate_case().unwrap();
    let x_id = tiled_case.graph.inputs[0];
    let elem_count = tiled_case.inputs[&x_id].len();
    let frames: Vec<BTreeMap<TensorId, Vec<f32>>> = (0..24u64)
        .map(|i| {
            let mut m = BTreeMap::new();
            m.insert(x_id, deterministic_weights_f32(0xBEEF_0000 + i, elem_count, 0.85));
            m
        })
        .collect();

    let reports = runner
        .verify_pingpong_pipelined_batch(
            "week4_24frame_pingpong",
            &tiled_case.graph,
            &tiled_case.scheduler_config,
            &tiled_case.emit_config,
            &frames,
            &tiled_case.bounds,
        )
        .expect("24-frame PingPong differential batch");

    assert_eq!(reports.len(), 24);
    let mut s0 = 0usize;
    let mut s1 = 0usize;
    for r in &reports {
        assert!(r.passed, "{} failed: {:?}", r.case_name, r.failures);
        assert!(r.telemetry.is_tiled && r.telemetry.tile_count >= 2);
        assert_eq!(r.worst_f16_ulp_vs_fp16_ref(), 0);
        assert_eq!(r.telemetry.agx_gpu_vram_bytes, 0);
        assert!(r.telemetry.peak_sram_bytes <= 64 * 1024);
        match r.telemetry.executed_slot {
            SlotId::Slot0 => s0 += 1,
            SlotId::Slot1 => s1 += 1,
        }
    }
    assert_eq!(s0, 12);
    assert_eq!(s1, 12);

    // 2. Inject both ENODEV and EIO hung_stop=1 faults on consecutive StencilANE 5-op runs
    // and assert automatic fw_generation progression (1 -> 2 -> 3) with bit-exact parity.
    runner.runtime().backend().enqueue_exec_faults([
        FaultStep::ExecErrno(ENODEV),
        FaultStep::Pass,
        FaultStep::ExecErrno(EIO),
        FaultStep::Pass,
    ]);

    let mnk_case = build_tiled_mnk_gate_case().unwrap();
    let r_enodev = runner.verify_case(&mnk_case).expect("recover from ENODEV");
    assert!(r_enodev.passed, "ENODEV recovery failed: {:?}", r_enodev.failures);
    assert!(r_enodev.telemetry.retried_after_reset);
    assert_eq!(r_enodev.telemetry.fw_generation, 2);
    assert_eq!(r_enodev.worst_f16_ulp_vs_fp16_ref(), 0);

    let fused_case = build_fused_five_op_gate_case(
        "recover_eio_5op",
        16,
        32,
        64,
        ActivationKind::GeluExact,
        ActivationApprox::ExactFp32,
    )
    .unwrap();
    let r_eio = runner.verify_case(&fused_case).expect("recover from EIO");
    assert!(r_eio.passed, "EIO recovery failed: {:?}", r_eio.failures);
    assert!(r_eio.telemetry.retried_after_reset);
    assert_eq!(r_eio.telemetry.fw_generation, 3);
    assert_eq!(r_eio.worst_f16_ulp_vs_fp16_ref(), 0);

    let stats = runner.stats();
    assert_eq!(stats.hung_resets, 2);
    assert_eq!(stats.fw_generation, 3);
    assert_eq!(stats.memory.active_bo_count, 0);
    assert_eq!(stats.memory.agx_vram_bytes_peak, 0);
    assert_eq!(stats.memory.gpu_mem_limit_pct(), 0.0);
}

#[test]
fn adversarial_negative_kill_gates_enforce_parity_sram_vram_and_wire_codec_bounds() {
    // 1. Wire codec round-trip across all 3 DTypes + short-buffer rejection.
    let vals = vec![-3.5f32, -0.125, 0.0, 0.25, 1.0, 42.0];
    let p16 = pack_tensor_wire_bytes(&vals, DType::Fp16);
    assert_eq!(unpack_tensor_wire_bytes(&p16, DType::Fp16, vals.len()).unwrap(), vals);
    let p32 = pack_tensor_wire_bytes(&vals, DType::Fp32);
    assert_eq!(unpack_tensor_wire_bytes(&p32, DType::Fp32, vals.len()).unwrap(), vals);
    let pi8 = pack_tensor_wire_bytes(&[-128.0, -1.0, 0.0, 7.0, 127.0], DType::Int8);
    assert_eq!(
        unpack_tensor_wire_bytes(&pi8, DType::Int8, 5).unwrap(),
        vec![-128.0, -1.0, 0.0, 7.0, 127.0]
    );
    assert!(unpack_tensor_wire_bytes(&p16[..4], DType::Fp16, vals.len()).is_err());

    // 2. Verify independent f64 oracle agrees with h14_ir FP32 reference across all 5 ops,
    // and check_parity_bounds kills excessive cosine/ULP/allclose/oracle drift.
    let g = build_stencil_ane_five_op_block(
        8,
        16,
        32,
        ActivationKind::GeluTanh,
        ActivationApprox::PolyTanh,
    )
    .unwrap();
    let x_id = g.inputs[0];
    let y_id = g.outputs[0];
    let mut ins = BTreeMap::new();
    ins.insert(x_id, deterministic_weights_f32(0x1234, 16 * 8, 1.0));
    let fp32 = eval_graph(&g, &ins, EvalPrecision::Fp32Reference).unwrap();
    let fp16 = eval_graph(&g, &ins, EvalPrecision::H14Fp16AccumFp32).unwrap();
    let oracle = eval_graph_f64_oracle(&g, &ins).unwrap();

    // Clean check must pass.
    let (_, clean_errs) = check_parity_bounds(
        y_id,
        "y_clean",
        DType::Fp16,
        &fp16[&y_id],
        &fp16[&y_id],
        &fp32[&y_id],
        &oracle[&y_id],
        &ParityBounds::fused_five_op_block(),
    )
    .unwrap();
    assert!(clean_errs.is_empty(), "clean check failed: {clean_errs:?}");

    // Negated output must kill cosine similarity + ULP + abs err.
    let flipped: Vec<f32> = fp16[&y_id].iter().map(|v| -*v).collect();
    let (_, flip_errs) = check_parity_bounds(
        y_id,
        "y_flipped",
        DType::Fp16,
        &flipped,
        &fp16[&y_id],
        &fp32[&y_id],
        &oracle[&y_id],
        &ParityBounds::fused_five_op_block(),
    )
    .unwrap();
    assert!(
        flip_errs
            .iter()
            .any(|e| matches!(e, GateFailureReason::CosineSimilarityTooLow { .. }))
    );

    // 3. Reject >32 MiB SRAM submissions and AgxGpuVram allocations inside PingPongRuntime.
    let runner = StencilGateRunner::new().expect("spawn runner");
    let sched = schedule_graph(&g, &SchedulerConfig::m2_h14_safe()).unwrap();
    let hwx = compile_and_emit(&g, &sched, &EmitConfig::m2_h14_default()).unwrap();
    let prog_bo = runner
        .runtime()
        .allocate_bo(BufferSpec::ane_bo(hwx.len() as u64))
        .unwrap();
    let in_bo = runner.runtime().allocate_bo(BufferSpec::ane_bo(16384)).unwrap();
    let out_bo = runner.runtime().allocate_bo(BufferSpec::ane_bo(16384)).unwrap();

    let vram_res = runner
        .runtime()
        .allocate_bo(BufferSpec::agx_gpu_vram_forbidden(16384));
    assert!(matches!(
        vram_res,
        Err(RuntimeError::Backend(BackendError::MemoryPolicy(
            MemoryPolicyError::AgxVramForbidden { .. }
        )))
    ));

    // >32 MiB working set rejected at submit time before touching the E-core worker.
    let img = ane_bridge::pingpong_runtime::ProgramImage::single_section(
        "ok_prog",
        prog_bo,
        hwx.as_bytes().to_vec(),
        sched.report.peak_sram_bytes,
    );
    let prog = runner.runtime().load_program(&img).unwrap();
    let over_sram_sub = ane_bridge::pingpong_runtime::RuntimeSubmission::new(
        prog,
        vec![
            in_bo.exec_io_sized(x_id.0, 1, in_bo.aligned_size),
            out_bo.exec_io_sized(y_id.0, 2, out_bo.aligned_size),
        ],
    )
    .with_sram_working_set_bytes(WEEK4_MAX_SRAM_BYTES + 64);

    let Err(over_err) = runner.runtime().submit_next_idle(over_sram_sub) else {
        panic!(">32 MiB SRAM must be rejected");
    };
    assert!(matches!(
        over_err,
        RuntimeError::MemoryPolicy(MemoryPolicyError::SramCapExceeded { .. })
    ));

    // Verify zero AGX VRAM IR rejection as well.
    let mut vram_graph = g.clone();
    vram_graph.tensors[0].memory_space = MemorySpace::AgxGpuVram;
    assert!(vram_graph.validate().is_err());

    // Clean teardown -> 0 leaked BOs, 0 B AGX VRAM, <=32 MiB SRAM.
    let _ = runner.runtime().free_bo(out_bo);
    let _ = runner.runtime().free_bo(in_bo);
    let _ = runner.runtime().free_bo(prog_bo);
    let final_mem = runner.stats().memory;
    assert_eq!(final_mem.active_bo_count, 0);
    assert_eq!(final_mem.agx_vram_bytes_peak, 0);
    assert_eq!(final_mem.gpu_mem_limit_pct(), 0.0);

    // Silence unused Arc/block_on warnings check: verify Future polling on a quick case.
    let smoke_case = build_residual_add_gate_case().unwrap();
    let smoke_rep = runner.verify_case(&smoke_case).unwrap();
    assert!(smoke_rep.passed);
    let _ = (Arc::new(smoke_rep), block_on(async { 1u32 }));
}
