//! Real Zero-LLM Practical 16 kHz Voice-Enhancement & Neural VAD Audio-DSP Micro-Block
//! for Apple M2 H14G (`T8112`) — matching `Soz` 16 kHz / 20 ms streaming audio frames.
//!
//! # Why Audio-DSP (Zero Local LLMs / Zero OCR)
//!
//! On a `7.32 GiB` fanless M2 Air running `Soz` real-time voice capture (`16 kHz`, `20 ms`
//! hop = `320` PCM samples / frame, `50` frames/sec), an always-on neural speech-enhancement
//! ideal ratio mask (IRM) + Voice Activity Detector (VAD) fits comfortably inside `< 256 KiB`
//! of H14G's `32 MiB` on-chip SRAM (`< 1%` SRAM, `0 B` AGX GPU VRAM) and draws milliwatt-scale
//! continuous average power.
//!
//! # Compiled Micro-Block Topology (All Native H14G Ops)
//!
//! ```text
//! mel_spec [1, 64, 1, 16] (FP16: 64 ERB/Mel bands x 16 x 20ms frames = 320ms window)
//!   ├─> Conv1x1(64 -> 128) + bias            [spectral stem projection]
//!   │     ├─> ReLU                           [zero-cost gating]
//!   │     ├─> DepthwiseConv1d(C=128, K=5, causal=true, pad=4) + bias
//!   │     │                                  [100ms causal temporal harmonic filter]
//!   │     ├─> ReLU
//!   │     └─> Conv1x1(128 -> 128) + bias     [cross-band harmonic/noise mixing]
//!   └─> ResidualAdd(proj_mix, proj_in)       [in-place SRAM residual skip]
//!         └─> Conv1x1(128 -> 64) + bias      [spectral gain head]
//!               └─> Sigmoid(AneLut256)       [speech enhancement mask in (0, 1) & VAD]
//! ```
//!
//! **Safety guardrail:** `#![forbid(unsafe_code)]`, zero external crates, strictly offline.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::h14_ir::{
    ActivationApprox, DType, EvalPrecision, H14Graph, H14GraphBuilder, IrError, OpOpcode,
    TensorShape, deterministic_weights_f32, eval_graph,
};
use crate::hwx_emit::{
    EmitConfig, HwxBinary, compile_and_emit, decode_hwx, encode_decoded_hwx,
};
use crate::sim::{
    H14_MAX_ACTIVE_POWER_W, H14_SIM_SRAM_BYTES, SimError, SimMetrics, simulate_scheduled_graph,
};
use crate::stencil_gate::{
    DifferentialMetrics, compute_differential_metrics, eval_graph_f64_oracle,
};
use crate::tile_scheduler::{SchedulerConfig, TileSchedule, schedule_graph};

// ============================================================================
// Configuration & Synthetic 16 kHz Spectral Frame Generator
// ============================================================================

/// Architectural parameters for the `Soz` 16 kHz / 20 ms voice-enhancement & neural VAD block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioDspConfig {
    /// Audio sample rate in Hz (`16_000` matching `Soz` voice pipeline).
    pub sample_rate_hz: u32,
    /// Hop / frame duration in milliseconds (`20 ms` = `320` samples @ 16 kHz).
    pub frame_ms: u32,
    /// Spectral filterbank bands (ERB / log-Mel bins per 20 ms frame).
    pub mel_bins: usize,
    /// Hidden spectral-temporal feature channels.
    pub hidden_channels: usize,
    /// Sliding causal context length in frames (`16` x `20 ms` = `320 ms` window).
    pub context_frames: usize,
    /// Causal 1D depthwise temporal kernel length (`5` frames = `100 ms` receptive field).
    pub dw_kernel_size: usize,
    /// Causal left-only padding (zero future lookahead for live streaming).
    pub causal: bool,
    /// Hardware sigmoid mode (`AneLut256` matches H14G 256-segment LUT).
    pub sigmoid_approx: ActivationApprox,
}

impl AudioDspConfig {
    /// Default `Soz` 16 kHz / 20 ms ultra-low-power voice-enhancement & VAD micro-block.
    #[must_use]
    pub const fn soz_16khz_20ms() -> Self {
        Self {
            sample_rate_hz: 16_000,
            frame_ms: 20,
            mel_bins: 64,
            hidden_channels: 128,
            context_frames: 16,
            dw_kernel_size: 5,
            causal: true,
            sigmoid_approx: ActivationApprox::AneLut256,
        }
    }

    /// PCM samples per hop (`320` for 16 kHz / 20 ms).
    #[must_use]
    pub const fn samples_per_frame(&self) -> u32 {
        (self.sample_rate_hz / 1000) * self.frame_ms
    }

    /// Total temporal context window in milliseconds (`320 ms` default).
    #[must_use]
    pub const fn window_ms(&self) -> u32 {
        self.frame_ms * (self.context_frames as u32)
    }
}

impl Default for AudioDspConfig {
    fn default() -> Self {
        Self::soz_16khz_20ms()
    }
}

/// Build the validated H14G SSA [`H14Graph`] for the `Soz` 16 kHz voice-enhancement micro-block.
///
/// Exercises: `Conv1x1` -> `ReLU` -> `DepthwiseConv1d` -> `ReLU` -> `Conv1x1` ->
/// `ResidualAdd` -> `Conv1x1` -> `Sigmoid`.
pub fn build_soz_audio_dsp_graph(cfg: &AudioDspConfig) -> Result<H14Graph, IrError> {
    let c_in = cfg.mel_bins;
    let c_hid = cfg.hidden_channels;
    let t_len = cfg.context_frames;
    let k = cfg.dw_kernel_size;
    let pad = if cfg.causal {
        k.saturating_sub(1)
    } else {
        k / 2
    };

    let mut b = H14GraphBuilder::new(format!(
        "soz_vad_denoise_{}hz_{}ms_m{}_h{}_t{}",
        cfg.sample_rate_hz, cfg.frame_ms, c_in, c_hid, t_len
    ));

    let mel_in = b.input("mel_spec", TensorShape::seq_channels(1, c_in, t_len), DType::Fp16)?;

    // Stage 1: Spectral projection Conv1x1 (mel_bins -> hidden_channels)
    let stem_scale = 0.75 / (c_in as f32).sqrt();
    let w_stem = b.weight(
        "w_stem_conv1x1",
        TensorShape::conv1x1_weight(c_hid, c_in),
        DType::Fp16,
        Some(deterministic_weights_f32(0x5020_0001, c_hid * c_in, stem_scale)),
    )?;
    let b_stem = b.weight(
        "b_stem",
        TensorShape::channel_vec(c_hid),
        DType::Fp16,
        Some(deterministic_weights_f32(0x5020_0002, c_hid, 0.05)),
    )?;

    // Stage 2: Causal temporal DepthwiseConv1d (C=hidden, K=5)
    let dw_scale = 0.65 / (k as f32).sqrt();
    let mut dw_weights = deterministic_weights_f32(0x5020_0003, c_hid * k, dw_scale);
    // Emphasize the most recent tap (causal tap k-1) so temporal filter behaves like a smooth IIR/FIR tracker.
    for c in 0..c_hid {
        dw_weights[c * k + (k - 1)] = dw_weights[c * k + (k - 1)].abs() + 0.35;
    }
    let w_dw = b.weight(
        "w_temporal_dwconv1d",
        TensorShape::nchw(c_hid, 1, 1, k),
        DType::Fp16,
        Some(dw_weights),
    )?;
    let b_dw = b.weight(
        "b_temporal_dw",
        TensorShape::channel_vec(c_hid),
        DType::Fp16,
        Some(deterministic_weights_f32(0x5020_0004, c_hid, 0.03)),
    )?;

    // Stage 3: Pointwise cross-band mixing Conv1x1 (hidden -> hidden)
    let mix_scale = 0.6 / (c_hid as f32).sqrt();
    let w_mix = b.weight(
        "w_mix_conv1x1",
        TensorShape::conv1x1_weight(c_hid, c_hid),
        DType::Fp16,
        Some(deterministic_weights_f32(0x5020_0005, c_hid * c_hid, mix_scale)),
    )?;
    let b_mix = b.weight(
        "b_mix",
        TensorShape::channel_vec(c_hid),
        DType::Fp16,
        Some(deterministic_weights_f32(0x5020_0006, c_hid, 0.02)),
    )?;

    // Stage 4: Spectral Ideal-Ratio-Mask (IRM) / VAD head Conv1x1 (hidden -> mel_bins)
    let head_scale = 0.8 / (c_hid as f32).sqrt();
    let w_head = b.weight(
        "w_mask_head_conv1x1",
        TensorShape::conv1x1_weight(c_in, c_hid),
        DType::Fp16,
        Some(deterministic_weights_f32(0x5020_0007, c_in * c_hid, head_scale)),
    )?;
    let b_head = b.weight(
        "b_mask_head",
        TensorShape::channel_vec(c_in),
        DType::Fp16,
        Some(deterministic_weights_f32(0x5020_0008, c_in, 0.15)),
    )?;

    // Wire graph: Conv1x1 -> ReLU -> DepthwiseConv1d -> ReLU -> Conv1x1 -> ResidualAdd -> Conv1x1 -> Sigmoid
    let h_stem = b.conv1x1("stem_conv1x1", mel_in, w_stem, Some(b_stem), DType::Fp16)?;
    let h_relu1 = b.relu("stem_relu", h_stem, DType::Fp16)?;
    let h_dw = b.depthwise_conv1d(
        "temporal_dwconv1d",
        h_relu1,
        w_dw,
        Some(b_dw),
        1,
        pad,
        1,
        cfg.causal,
        DType::Fp16,
    )?;
    let h_relu2 = b.relu("temporal_relu", h_dw, DType::Fp16)?;
    let h_mix = b.conv1x1("mix_conv1x1", h_relu2, w_mix, Some(b_mix), DType::Fp16)?;
    let h_res = b.residual_add("res_skip", h_mix, h_stem, 1.0, 1.0, true, DType::Fp16)?;
    let h_logits = b.conv1x1("mask_head_conv1x1", h_res, w_head, Some(b_head), DType::Fp16)?;
    let mask = b.sigmoid("speech_mask_sigmoid", h_logits, cfg.sigmoid_approx, DType::Fp16)?;

    b.mark_output(mask)?;
    b.build()
}

/// Generate a deterministic synthetic 16 kHz / 20 ms log-Mel spectrogram containing
/// stationary background noise frames (`0..4`, `12..16`) and voiced speech formants
/// (`4..12`, F1/F2/F3 vocal harmonics) in NCHW `[1, mel_bins, 1, context_frames]` layout.
#[must_use]
pub fn generate_soz_16khz_test_spectrogram(cfg: &AudioDspConfig) -> Vec<f32> {
    let c = cfg.mel_bins;
    let t = cfg.context_frames;
    let noise = deterministic_weights_f32(0x5020_CAFE, c * t, 0.12);
    let mut spec = vec![0.0f32; c * t];

    let speech_start = t / 4;
    let speech_end = (t * 3) / 4;

    for bin in 0..c {
        // Pink-ish noise floor tilted toward lower bins.
        let pink_floor = -0.35 + 0.15 * (1.0 - (bin as f32) / (c as f32));
        // Synthetic vocal formants F1 (~bin 10), F2 (~bin 24), F3 (~bin 38).
        let b_f = bin as f32;
        let f1 = (-((b_f - 10.0) / 4.0).powi(2)).exp();
        let f2 = 0.75 * (-((b_f - 24.0) / 5.0).powi(2)).exp();
        let f3 = 0.45 * (-((b_f - 38.0) / 4.5).powi(2)).exp();
        let speech_profile = 1.4 * (f1 + f2 + f3);

        for frame in 0..t {
            let idx = bin * t + frame;
            let voiced = if frame >= speech_start && frame < speech_end {
                // Gentle syllabic amplitude envelope across voiced frames.
                let phase = ((frame - speech_start) as f32 + 0.5)
                    / ((speech_end - speech_start).max(1) as f32);
                let env = (core::f32::consts::PI * phase).sin().max(0.25);
                speech_profile * env
            } else {
                0.0
            };
            spec[idx] = pink_floor + voiced + noise[idx];
        }
    }

    spec
}

// ============================================================================
// End-to-End Compile -> Schedule -> HWX -> Bit-Accurate Sim Pipeline
// ============================================================================

/// Complete compiler, HWX, simulator, roofline, and accuracy report for the `Soz` audio-DSP block.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioDspCompilationReport {
    pub config: AudioDspConfig,
    pub graph_name: String,
    pub node_count: usize,
    pub opcodes: Vec<OpOpcode>,
    pub hwx_bytes: usize,
    pub hwx_section_count: usize,
    pub hwx_td_count: usize,
    pub hwx_bit_exact_roundtrip: bool,
    pub hwx_header_crc32: u32,
    pub hwx_payload_crc32: u32,
    pub schedule_peak_sram_bytes: usize,
    pub sram_reuse_ratio: f32,
    pub host_bo_total_bytes: usize,
    pub sim_metrics: SimMetrics,
    pub sim_vs_fp16_ref: DifferentialMetrics,
    pub sim_vs_fp32_ref: DifferentialMetrics,
    pub sim_vs_f64_oracle: DifferentialMetrics,
    pub frame_vad_scores: Vec<f32>,
    pub mask_min: f32,
    pub mask_max: f32,
    pub realtime_factor_per_20ms_hop: f64,
    pub continuous_20ms_avg_power_mw: f64,
    pub passed: bool,
}

impl AudioDspCompilationReport {
    /// Render a crisp human-readable report suitable for CLI output and markdown logs.
    #[must_use]
    pub fn format_summary(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "=== Open-H14 Audio-DSP Compilation & Bit-Accurate Simulation ({}) ===",
            if self.passed { "PASS" } else { "FAIL" }
        );
        let _ = writeln!(
            out,
            "Workload:  {} ({} Hz, {} ms hop = {} samples, {} mel bins x {} frames = {} ms window, DW k={}, causal={})",
            self.graph_name,
            self.config.sample_rate_hz,
            self.config.frame_ms,
            self.config.samples_per_frame(),
            self.config.mel_bins,
            self.config.context_frames,
            self.config.window_ms(),
            self.config.dw_kernel_size,
            self.config.causal,
        );
        let op_names: Vec<&str> = self.opcodes.iter().map(|o| o.mnemonic()).collect();
        let _ = writeln!(
            out,
            "Graph/HWX: nodes={} opcodes={:?} hwx_bytes={} B sections={} tds={} roundtrip_exact={} hdr_crc=0x{:08x} payload_crc=0x{:08x}",
            self.node_count,
            op_names,
            self.hwx_bytes,
            self.hwx_section_count,
            self.hwx_td_count,
            self.hwx_bit_exact_roundtrip,
            self.hwx_header_crc32,
            self.hwx_payload_crc32,
        );
        let _ = writeln!(
            out,
            "Memory:    peak_sram={} B ({:.2} KiB / 32.00 MiB, {:.3}%) reuse={:.2}x host_bo={} B agx_gpu_vram={} B (0% GPU)",
            self.sim_metrics.peak_sram_bytes,
            (self.sim_metrics.peak_sram_bytes as f64) / 1024.0,
            self.sim_metrics.sram_utilization_pct,
            self.sram_reuse_ratio,
            self.host_bo_total_bytes,
            self.sim_metrics.agx_gpu_vram_bytes,
        );
        let r = &self.sim_metrics.roofline;
        let _ = writeln!(
            out,
            "Sim/Ops:   tiles={} dma_total={} B (in={} B, out={} B) fp16_macs={} int8_macs={} elemwise_ops={} total_flops={}",
            self.sim_metrics.tile_count,
            self.sim_metrics.total_dma_bytes,
            self.sim_metrics.total_dma_in_bytes,
            self.sim_metrics.total_dma_out_bytes,
            self.sim_metrics.fp16_mac_ops,
            self.sim_metrics.int8_mac_ops,
            self.sim_metrics.elementwise_ops,
            self.sim_metrics.total_flops,
        );
        let _ = writeln!(
            out,
            "Roofline:  total_latency={:.2} us (compute={:.2} us, dma={:.2} us, dart_flush={:.2} us) bottleneck={} RTF(20ms)={:.5}",
            r.total_latency_us,
            r.compute_us,
            r.dma_transfer_us,
            r.dart_flush_us,
            r.bottleneck.as_str(),
            self.realtime_factor_per_20ms_hop,
        );
        let _ = writeln!(
            out,
            "Power:     active={:.3} W (<= {:.1} W cap) energy={:.2} uJ/run continuous_avg(50Hz)={:.3} mW",
            r.estimated_active_power_w,
            H14_MAX_ACTIVE_POWER_W,
            r.energy_per_run_uj,
            self.continuous_20ms_avg_power_mw,
        );
        let _ = writeln!(
            out,
            "Accuracy:  sim_vs_fp16_ref={} ULP (exact={}) | sim_vs_fp32_ref: max_abs={:.3e} rmse={:.3e} max_f16_ulp(>=0.05)={} cosine={:.6} | mask_range=[{:.4}, {:.4}]",
            self.sim_vs_fp16_ref.max_f16_ulp,
            self.sim_vs_fp16_ref.exact_bit_match,
            self.sim_vs_fp32_ref.max_abs_err,
            self.sim_vs_fp32_ref.rmse,
            self.sim_vs_fp32_ref.max_f16_ulp_above_floor,
            self.sim_vs_fp32_ref.cosine_similarity,
            self.mask_min,
            self.mask_max,
        );
        out
    }

    /// Serialize this report to deterministic JSON with zero external dependencies.
    #[must_use]
    pub fn to_json(&self) -> String {
        let r = &self.sim_metrics.roofline;
        let ops_json: Vec<String> = self
            .opcodes
            .iter()
            .map(|o| format!("\"{}\"", o.mnemonic()))
            .collect();
        let vad_json: Vec<String> = self
            .frame_vad_scores
            .iter()
            .map(|v| format!("{v:.5}"))
            .collect();

        format!(
            concat!(
                "{{\n",
                "  \"passed\": {},\n",
                "  \"graph_name\": \"{}\",\n",
                "  \"audio_config\": {{\n",
                "    \"sample_rate_hz\": {},\n",
                "    \"frame_ms\": {},\n",
                "    \"samples_per_frame\": {},\n",
                "    \"mel_bins\": {},\n",
                "    \"hidden_channels\": {},\n",
                "    \"context_frames\": {},\n",
                "    \"window_ms\": {},\n",
                "    \"dw_kernel_size\": {},\n",
                "    \"causal\": {}\n",
                "  }},\n",
                "  \"hwx\": {{\n",
                "    \"node_count\": {},\n",
                "    \"opcodes\": [{}],\n",
                "    \"hwx_bytes\": {},\n",
                "    \"section_count\": {},\n",
                "    \"td_count\": {},\n",
                "    \"bit_exact_roundtrip\": {},\n",
                "    \"header_crc32\": \"0x{:08x}\",\n",
                "    \"payload_crc32\": \"0x{:08x}\"\n",
                "  }},\n",
                "  \"memory\": {{\n",
                "    \"peak_sram_bytes\": {},\n",
                "    \"sram_capacity_bytes\": {},\n",
                "    \"sram_utilization_pct\": {:.4},\n",
                "    \"sram_reuse_ratio\": {:.3},\n",
                "    \"host_bo_total_bytes\": {},\n",
                "    \"agx_gpu_vram_bytes\": {}\n",
                "  }},\n",
                "  \"simulation\": {{\n",
                "    \"tile_count\": {},\n",
                "    \"dma_in_bytes\": {},\n",
                "    \"dma_out_bytes\": {},\n",
                "    \"total_dma_bytes\": {},\n",
                "    \"fp16_mac_ops\": {},\n",
                "    \"int8_mac_ops\": {},\n",
                "    \"elementwise_ops\": {},\n",
                "    \"total_flops\": {},\n",
                "    \"compute_us\": {:.3},\n",
                "    \"dma_transfer_us\": {:.3},\n",
                "    \"dart_flush_us\": {:.3},\n",
                "    \"total_latency_us\": {:.3},\n",
                "    \"operational_intensity\": {:.3},\n",
                "    \"bottleneck\": \"{}\",\n",
                "    \"estimated_active_power_w\": {:.4},\n",
                "    \"energy_per_run_uj\": {:.3},\n",
                "    \"realtime_factor_per_20ms_hop\": {:.6},\n",
                "    \"continuous_20ms_avg_power_mw\": {:.4}\n",
                "  }},\n",
                "  \"accuracy\": {{\n",
                "    \"sim_vs_fp16_ref_ulp\": {},\n",
                "    \"sim_vs_fp16_ref_exact_bits\": {},\n",
                "    \"sim_vs_fp32_ref_max_abs_err\": {:.6e},\n",
                "    \"sim_vs_fp32_ref_rmse\": {:.6e},\n",
                "    \"sim_vs_fp32_ref_max_f16_ulp\": {},\n",
                "    \"sim_vs_fp32_ref_max_f16_ulp_above_floor\": {},\n",
                "    \"sim_vs_fp32_ref_cosine_similarity\": {:.8},\n",
                "    \"sim_vs_f64_oracle_max_abs_err\": {:.6e},\n",
                "    \"mask_min\": {:.6},\n",
                "    \"mask_max\": {:.6},\n",
                "    \"frame_vad_scores\": [{}]\n",
                "  }}\n",
                "}}"
            ),
            self.passed,
            self.graph_name,
            self.config.sample_rate_hz,
            self.config.frame_ms,
            self.config.samples_per_frame(),
            self.config.mel_bins,
            self.config.hidden_channels,
            self.config.context_frames,
            self.config.window_ms(),
            self.config.dw_kernel_size,
            self.config.causal,
            self.node_count,
            ops_json.join(", "),
            self.hwx_bytes,
            self.hwx_section_count,
            self.hwx_td_count,
            self.hwx_bit_exact_roundtrip,
            self.hwx_header_crc32,
            self.hwx_payload_crc32,
            self.sim_metrics.peak_sram_bytes,
            self.sim_metrics.sram_capacity_bytes,
            self.sim_metrics.sram_utilization_pct,
            self.sram_reuse_ratio,
            self.host_bo_total_bytes,
            self.sim_metrics.agx_gpu_vram_bytes,
            self.sim_metrics.tile_count,
            self.sim_metrics.total_dma_in_bytes,
            self.sim_metrics.total_dma_out_bytes,
            self.sim_metrics.total_dma_bytes,
            self.sim_metrics.fp16_mac_ops,
            self.sim_metrics.int8_mac_ops,
            self.sim_metrics.elementwise_ops,
            self.sim_metrics.total_flops,
            r.compute_us,
            r.dma_transfer_us,
            r.dart_flush_us,
            r.total_latency_us,
            r.operational_intensity_ops_per_byte,
            r.bottleneck.as_str(),
            r.estimated_active_power_w,
            r.energy_per_run_uj,
            self.realtime_factor_per_20ms_hop,
            self.continuous_20ms_avg_power_mw,
            self.sim_vs_fp16_ref.max_f16_ulp,
            self.sim_vs_fp16_ref.exact_bit_match,
            self.sim_vs_fp32_ref.max_abs_err,
            self.sim_vs_fp32_ref.rmse,
            self.sim_vs_fp32_ref.max_f16_ulp,
            self.sim_vs_fp32_ref.max_f16_ulp_above_floor,
            self.sim_vs_fp32_ref.cosine_similarity,
            self.sim_vs_f64_oracle.max_abs_err,
            self.mask_min,
            self.mask_max,
            vad_json.join(", "),
        )
    }
}

/// Compile the `Soz` 16 kHz audio-DSP graph through `h14_ir` -> `tile_scheduler` -> `hwx_emit`,
/// execute it on the bit-accurate `32 MiB` SRAM simulator (`sim.rs`), and return full artifacts.
pub fn compile_and_simulate_audio_dsp_artifacts(
    cfg: &AudioDspConfig,
    sched_cfg: &SchedulerConfig,
) -> Result<(H14Graph, TileSchedule, HwxBinary, AudioDspCompilationReport), SimError> {
    let graph = build_soz_audio_dsp_graph(cfg)?;
    let schedule = schedule_graph(&graph, sched_cfg)?;
    let hwx = compile_and_emit(&graph, &schedule, &EmitConfig::m2_h14_default())?;
    let decoded = decode_hwx(hwx.as_bytes())?;
    let reencoded = encode_decoded_hwx(&decoded)?;
    let hwx_bit_exact_roundtrip = reencoded == hwx.as_bytes();

    let mut inputs = BTreeMap::new();
    let in_id = graph.inputs[0];
    inputs.insert(in_id, generate_soz_16khz_test_spectrogram(cfg));

    let sim_res = simulate_scheduled_graph(&graph, &schedule, &inputs)?;
    let fp16_ref = eval_graph(&graph, &inputs, EvalPrecision::H14Fp16AccumFp32)?;
    let fp32_ref = eval_graph(&graph, &inputs, EvalPrecision::Fp32Reference)?;
    let f64_oracle = eval_graph_f64_oracle(&graph, &inputs)
        .map_err(|e| SimError::ShapeMismatch(e.to_string()))?;

    let out_id = graph.outputs[0];
    let sim_out = &sim_res.outputs[&out_id];

    let sim_vs_fp16_ref =
        compute_differential_metrics(sim_out, &fp16_ref[&out_id], 0.0, 0.05, 0.0, 0.0)
            .map_err(|e| SimError::ShapeMismatch(e.to_string()))?;
    let sim_vs_fp32_ref =
        compute_differential_metrics(sim_out, &fp32_ref[&out_id], 0.05, 0.05, 5e-3, 1.5e-2)
            .map_err(|e| SimError::ShapeMismatch(e.to_string()))?;
    let sim_vs_f64_oracle =
        compute_differential_metrics(sim_out, &f64_oracle[&out_id], 0.05, 0.05, 5e-3, 1.5e-2)
            .map_err(|e| SimError::ShapeMismatch(e.to_string()))?;

    // Compute per-frame VAD probability (mean spectral mask across Mel bands per 20 ms frame).
    let mut frame_vad_scores = vec![0.0f32; cfg.context_frames];
    for (t, slot) in frame_vad_scores.iter_mut().enumerate() {
        let mut sum = 0.0f32;
        for bin in 0..cfg.mel_bins {
            sum += sim_out[bin * cfg.context_frames + t];
        }
        *slot = sum / (cfg.mel_bins as f32);
    }

    let mask_min = sim_out.iter().copied().fold(f32::INFINITY, f32::min);
    let mask_max = sim_out.iter().copied().fold(f32::NEG_INFINITY, f32::max);

    let hop_us = (cfg.frame_ms as f64) * 1_000.0;
    let realtime_factor_per_20ms_hop = sim_res.metrics.roofline.total_latency_us / hop_us;
    // uJ per 20 ms hop / 20 ms = mW continuous average power!
    let continuous_20ms_avg_power_mw =
        sim_res.metrics.roofline.energy_per_run_uj / (cfg.frame_ms as f64);

    let passed = sim_res.metrics.meets_h14_guardrails()
        && sim_res.metrics.peak_sram_bytes <= H14_SIM_SRAM_BYTES
        && sim_res.metrics.agx_gpu_vram_bytes == 0
        && hwx_bit_exact_roundtrip
        && sim_vs_fp16_ref.exact_bit_match
        && sim_vs_fp16_ref.max_f16_ulp == 0
        && sim_vs_fp32_ref.all_finite
        && sim_vs_fp32_ref.max_abs_err < 5e-3
        && sim_vs_fp32_ref.cosine_similarity > 0.9999
        && mask_min >= 0.0
        && mask_max <= 1.0;

    let report = AudioDspCompilationReport {
        config: *cfg,
        graph_name: graph.name.clone(),
        node_count: graph.nodes.len(),
        opcodes: graph.used_opcodes(),
        hwx_bytes: hwx.len(),
        hwx_section_count: decoded.section_headers.len(),
        hwx_td_count: decoded.task_descriptors.len(),
        hwx_bit_exact_roundtrip,
        hwx_header_crc32: decoded.header.header_crc32,
        hwx_payload_crc32: decoded.header.payload_crc32,
        schedule_peak_sram_bytes: schedule.report.peak_sram_bytes,
        sram_reuse_ratio: schedule.report.sram_reuse_ratio,
        host_bo_total_bytes: schedule.report.host_bo_total_bytes,
        sim_metrics: sim_res.metrics,
        sim_vs_fp16_ref,
        sim_vs_fp32_ref,
        sim_vs_f64_oracle,
        frame_vad_scores,
        mask_min,
        mask_max,
        realtime_factor_per_20ms_hop,
        continuous_20ms_avg_power_mw,
        passed,
    };

    Ok((graph, schedule, hwx, report))
}

/// Compile and simulate the default `Soz` 16 kHz / 20 ms voice-enhancement micro-block.
pub fn compile_and_simulate_soz_audio_dsp() -> Result<AudioDspCompilationReport, SimError> {
    let (_, _, _, report) = compile_and_simulate_audio_dsp_artifacts(
        &AudioDspConfig::soz_16khz_20ms(),
        &SchedulerConfig::m2_h14_safe(),
    )?;
    Ok(report)
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn soz_16khz_audio_dsp_compiles_simulates_and_matches_fp32_reference() {
        let report = compile_and_simulate_soz_audio_dsp().expect("compile & simulate audio dsp");
        assert!(report.passed, "Audio-DSP failed:\n{}", report.format_summary());
        assert!(report.hwx_bit_exact_roundtrip);
        assert_eq!(report.sim_metrics.agx_gpu_vram_bytes, 0);
        assert!(report.sim_metrics.peak_sram_bytes <= H14_SIM_SRAM_BYTES);
        assert!(report.sim_metrics.roofline.estimated_active_power_w <= H14_MAX_ACTIVE_POWER_W);
        assert_eq!(report.sim_vs_fp16_ref.max_f16_ulp, 0);
        assert!(report.sim_vs_fp16_ref.exact_bit_match);
        assert!(report.sim_vs_fp32_ref.max_abs_err < 5e-3);
        assert!(report.sim_vs_fp32_ref.cosine_similarity > 0.9999);
        assert!(report.mask_min >= 0.0 && report.mask_max <= 1.0);
        assert!(report.realtime_factor_per_20ms_hop < 0.05);
        assert!(report.continuous_20ms_avg_power_mw < 50.0);
        assert!(report.opcodes.contains(&OpOpcode::MatMulConv1x1));
        assert!(report.opcodes.contains(&OpOpcode::Activation));
        assert!(report.opcodes.contains(&OpOpcode::DepthwiseConv1d));
        assert!(report.opcodes.contains(&OpOpcode::ResidualAdd));
        // JSON serialization smoke test.
        let json = report.to_json();
        assert!(json.starts_with('{') && json.ends_with('}'));
        assert!(json.contains("\"agx_gpu_vram_bytes\": 0"));
        assert!(json.contains("\"DEPTHWISE_CONV1D\""));
    }

    #[test]
    fn constrained_sram_tiled_audio_dsp_matches_untiled_bit_exact() {
        let cfg = AudioDspConfig::soz_16khz_20ms();
        let (_, _, _, untiled) =
            compile_and_simulate_audio_dsp_artifacts(&cfg, &SchedulerConfig::m2_h14_safe())
                .expect("untiled audio dsp");
        let tight_sched = SchedulerConfig::with_sram_budget(24 * 1024);
        let (_, sched, _, tiled) =
            compile_and_simulate_audio_dsp_artifacts(&cfg, &tight_sched).expect("tiled audio dsp");

        assert!(sched.report.is_tiled && sched.tiles.len() >= 2);
        assert!(tiled.passed, "Tiled Audio-DSP failed:\n{}", tiled.format_summary());
        assert!(tiled.sim_metrics.peak_sram_bytes <= 24 * 1024);
        assert_eq!(tiled.sim_vs_fp16_ref.max_f16_ulp, 0);
        assert_eq!(tiled.frame_vad_scores, untiled.frame_vad_scores);
    }
}
