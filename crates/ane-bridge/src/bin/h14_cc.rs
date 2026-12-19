//! `h14-cc` — Safe Offline Apple M2 H14G (`T8112`) Compiler, Bit-Accurate Simulator,
//! Audio-DSP Workload Runner & `QF_BV` SMT-LIB2 SRAM Safety Exporter.
//!
//! **FORMAT BOUNDARY:**
//! `h14-cc` emits `open-h14-cc`'s clean-room `"H14X"` / `"T41H"` IR & Task-Descriptor
//! container paired with live-verified `ane_t6021` `DRM_ANE_ABI_V2` UAPI struct layouts.
//! It does **NOT** emit Apple's proprietary Mach-O (`MH_MAGIC_64`) HWX firmware binaries.
//!
//! **STRICT SAFETY GUARDRAIL:**
//! - `#![forbid(unsafe_code)]`
//! - SAFE OFFLINE ONLY: NEVER loads, `modprobe`s, or unblacklists `ane_t6021`.
//! - Zero AGX / Honeykrisp GPU VRAM (`0 B`).
//! - Hard `<= 32 MiB` H14G SRAM scratchpad invariant.
//!
//! # Subcommands
//! - `h14-cc status [--json]`
//! - `h14-cc compile-audio-dsp [--json]`
//! - `h14-cc kill-gate [--json]`
//! - `h14-cc emit-smt <out-dir>`

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use ane_abi::{
    DRM_ANE_ABI_V2, DRM_ANE_CHIP_H14, H14_DT_COMPATIBLE, H14_ISLAND_MIN_US,
    H14_SAFE_SRAM_CAP_BYTES, H14_SRAM_BYTES, M2_PAGE_SIZE,
};
use ane_bridge::audio_dsp::compile_and_simulate_soz_audio_dsp;
use ane_bridge::h14_ir::{H14_PEAK_FP16_TFLOPS, H14_SRAM_ALIGN_BYTES};
use ane_bridge::sim::{
    H14_ANE_DMA_BW_GBPS, H14_MAX_ACTIVE_POWER_W, H14_PEAK_INT8_TOPS, H14_SRAM_BW_GBPS,
    run_core_ops_simulator_verification,
};
use ane_bridge::smt_export::emit_standard_smt_suite;
use ane_bridge::stencil_gate::run_week4_stencil_kill_gate;
use ane_bridge::{discover_cpu_topology, host_page_size};

fn usage() -> &'static str {
    concat!(
        "h14-cc — Safe Offline Open-H14 Compiler, Audio-DSP Workload & Bit-Accurate Simulator\n",
        "         (Emits clean-room \"H14X\"/\"T41H\" IR containers, NOT Apple Mach-O HWX firmware)\n",
        "\n",
        "USAGE:\n",
        "  h14-cc status [--json]              Verify ane_t6021 safely blacklisted/unloaded & show H14 specs\n",
        "  h14-cc compile-audio-dsp [--json]   Compile & simulate Soz 16 kHz / 20 ms voice-enhancement block\n",
        "  h14-cc kill-gate [--json]           Run 5-op StencilANE differential gate + H14 tile simulator suite\n",
        "  h14-cc emit-smt <out-dir>           Emit QF_BV SMT-LIB2 SRAM safety & negative soundness witnesses\n",
        "  h14-cc --version                    Print compiler version\n",
        "  h14-cc --help                       Show this help\n",
    )
}

fn line_blacklists_module(line: &str, module: &str) -> bool {
    let trimmed = line.split('#').next().unwrap_or("").trim();
    let mut parts = trimmed.split_whitespace();
    match (parts.next(), parts.next()) {
        (Some("blacklist" | "install"), Some(name)) => name == module,
        _ => false,
    }
}

fn find_blacklist_entries(module: &str) -> Vec<String> {
    let mut hits = Vec::new();
    for dir in ["/etc/modprobe.d", "/usr/lib/modprobe.d"] {
        let Ok(entries) = fs::read_dir(dir) else {
            continue;
        };
        let mut paths: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_file())
            .collect();
        paths.sort();
        for path in paths {
            let Ok(content) = fs::read_to_string(&path) else {
                continue;
            };
            for (idx, line) in content.lines().enumerate() {
                if line_blacklists_module(line, module) {
                    hits.push(format!("{}:{}: {}", path.display(), idx + 1, line.trim()));
                }
            }
        }
    }
    hits
}

fn is_module_loaded(module: &str) -> bool {
    fs::read_to_string("/proc/modules")
        .map(|s| {
            s.lines()
                .any(|line| line.split_whitespace().next() == Some(module))
        })
        .unwrap_or(false)
}

fn inspect_accel_nodes() -> Vec<String> {
    let Ok(entries) = fs::read_dir("/dev/accel") else {
        return Vec::new();
    };
    let mut out: Vec<String> = entries
        .flatten()
        .map(|e| e.path().display().to_string())
        .collect();
    out.sort();
    out
}

fn read_dt_ane_status() -> (bool, Vec<String>, bool) {
    let dt_node = Path::new("/proc/device-tree/soc/ane@26a000000");
    if !dt_node.is_dir() {
        return (false, Vec::new(), false);
    }
    let compat = fs::read(dt_node.join("compatible"))
        .map(|bytes| {
            bytes
                .split(|&b| b == 0)
                .filter(|s| !s.is_empty())
                .map(|s| String::from_utf8_lossy(s).into_owned())
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let dma_coherent = dt_node.join("dma-coherent").exists();
    (true, compat, dma_coherent)
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn cmd_status(json: bool) -> ExitCode {
    let release = fs::read_to_string("/proc/sys/kernel/osrelease")
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "unknown".to_string());
    let page_size = host_page_size();
    let topo = discover_cpu_topology();
    let blacklist_hits = find_blacklist_entries("ane_t6021");
    let blacklisted = !blacklist_hits.is_empty();
    let loaded = is_module_loaded("ane_t6021");
    let accel_nodes = inspect_accel_nodes();
    let (dt_present, dt_compat, dt_dma_coherent) = read_dt_ane_status();
    let safe_offline = !loaded && accel_nodes.is_empty();

    if json {
        let bl_json: Vec<String> = blacklist_hits
            .iter()
            .map(|h| format!("\"{}\"", json_escape(h)))
            .collect();
        let compat_json: Vec<String> = dt_compat
            .iter()
            .map(|c| format!("\"{}\"", json_escape(c)))
            .collect();
        let accel_json: Vec<String> = accel_nodes
            .iter()
            .map(|a| format!("\"{}\"", json_escape(a)))
            .collect();
        println!(
            concat!(
                "{{\n",
                "  \"mode\": \"SAFE_OFFLINE_SIM\",\n",
                "  \"safe_offline_verified\": {},\n",
                "  \"host\": {{\n",
                "    \"kernel_release\": \"{}\",\n",
                "    \"host_page_size\": {},\n",
                "    \"expected_m2_page_size\": {},\n",
                "    \"e_cores\": {:?},\n",
                "    \"p_cores\": {:?}\n",
                "  }},\n",
                "  \"ane_t6021\": {{\n",
                "    \"blacklisted\": {},\n",
                "    \"loaded\": {},\n",
                "    \"blacklist_rules\": [{}],\n",
                "    \"dev_accel_nodes\": [{}],\n",
                "    \"dt_node_present\": {},\n",
                "    \"dt_compatible\": [{}],\n",
                "    \"dt_dma_coherent\": {}\n",
                "  }},\n",
                "  \"h14_target_specs\": {{\n",
                "    \"chip_family\": \"H{}\",\n",
                "    \"abi_version\": {},\n",
                "    \"dt_compatible\": \"{}\",\n",
                "    \"sram_bytes\": {},\n",
                "    \"safe_sram_cap_bytes\": {},\n",
                "    \"sram_align_bytes\": {},\n",
                "    \"peak_fp16_tflops\": {:.1},\n",
                "    \"peak_int8_tops\": {:.1},\n",
                "    \"sram_bw_gbps\": {:.1},\n",
                "    \"dma_bw_gbps\": {:.1},\n",
                "    \"max_active_power_w\": {:.1},\n",
                "    \"island_min_us\": {},\n",
                "    \"agx_gpu_vram_bytes\": 0\n",
                "  }}\n",
                "}}"
            ),
            safe_offline,
            json_escape(&release),
            page_size,
            M2_PAGE_SIZE,
            topo.efficiency_cores,
            topo.performance_cores,
            blacklisted,
            loaded,
            bl_json.join(", "),
            accel_json.join(", "),
            dt_present,
            compat_json.join(", "),
            dt_dma_coherent,
            DRM_ANE_CHIP_H14,
            DRM_ANE_ABI_V2,
            H14_DT_COMPATIBLE,
            H14_SRAM_BYTES,
            H14_SAFE_SRAM_CAP_BYTES,
            H14_SRAM_ALIGN_BYTES,
            H14_PEAK_FP16_TFLOPS,
            H14_PEAK_INT8_TOPS,
            H14_SRAM_BW_GBPS,
            H14_ANE_DMA_BW_GBPS,
            H14_MAX_ACTIVE_POWER_W,
            H14_ISLAND_MIN_US,
        );
    } else {
        println!("=== open-h14-cc v{} — SAFE OFFLINE MODE ===", env!("CARGO_PKG_VERSION"));
        println!(
            "Host:      kernel={} page_size={} B (M2 expected={} B) e_cores={:?} p_cores={:?}",
            release, page_size, M2_PAGE_SIZE, topo.efficiency_cores, topo.performance_cores
        );
        println!(
            "Driver:    ane_t6021 blacklisted={} loaded={} dev_accel={:?}",
            blacklisted, loaded, accel_nodes
        );
        for rule in &blacklist_hits {
            println!("           rule: {rule}");
        }
        if dt_present {
            println!(
                "DevTree:   /proc/device-tree/soc/ane@26a000000 compatible={:?} dma_coherent={}",
                dt_compat, dt_dma_coherent
            );
        } else {
            println!("DevTree:   /proc/device-tree/soc/ane@26a000000 absent (non-M2 host; offline simulator active)");
        }
        println!(
            "H14 Specs: chip=H{DRM_ANE_CHIP_H14} ({H14_DT_COMPATIBLE}) abi=V{DRM_ANE_ABI_V2} SRAM={} MiB (safe={} MiB, align={} B)",
            H14_SRAM_BYTES / (1024 * 1024),
            H14_SAFE_SRAM_CAP_BYTES / (1024 * 1024),
            H14_SRAM_ALIGN_BYTES
        );
        println!(
            "Roofline:  peak={H14_PEAK_FP16_TFLOPS:.1} TFLOPS FP16 / {H14_PEAK_INT8_TOPS:.1} TOPS INT8 | SRAM={H14_SRAM_BW_GBPS:.0} GB/s | DMA={H14_ANE_DMA_BW_GBPS:.0} GB/s | power<={H14_MAX_ACTIVE_POWER_W:.1} W | AGX VRAM=0 B"
        );
        println!(
            "Safety:    {}",
            if safe_offline {
                "VERIFIED OFFLINE (ane_t6021 unloaded, 0 B wired / 0 mW live ANE, offline compiler+simulator ready)"
            } else {
                "WARNING: ane_t6021 or /dev/accel active on host!"
            }
        );
    }

    if safe_offline {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn cmd_compile_audio_dsp(json: bool) -> ExitCode {
    match compile_and_simulate_soz_audio_dsp() {
        Ok(report) => {
            if json {
                println!("{}", report.to_json());
            } else {
                print!("{}", report.format_summary());
            }
            if report.passed {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Err(err) => {
            eprintln!("h14-cc compile-audio-dsp error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_kill_gate(json: bool) -> ExitCode {
    let stencil_report = match run_week4_stencil_kill_gate() {
        Ok(r) => r,
        Err(err) => {
            eprintln!("h14-cc kill-gate stencil error: {err}");
            return ExitCode::FAILURE;
        }
    };
    let sim_report = match run_core_ops_simulator_verification() {
        Ok(r) => r,
        Err(err) => {
            eprintln!("h14-cc kill-gate simulator error: {err}");
            return ExitCode::FAILURE;
        }
    };
    let audio_report = match compile_and_simulate_soz_audio_dsp() {
        Ok(r) => r,
        Err(err) => {
            eprintln!("h14-cc kill-gate audio-dsp error: {err}");
            return ExitCode::FAILURE;
        }
    };

    let all_passed = stencil_report.all_passed() && sim_report.all_passed && audio_report.passed;

    if json {
        let rows_json: Vec<String> = sim_report
            .rows
            .iter()
            .map(|r| {
                format!(
                    "{{\"name\": \"{}\", \"passed\": {}, \"tiles\": {}, \"peak_sram_bytes\": {}, \"dma_bytes\": {}, \"fp16_macs\": {}, \"int8_macs\": {}, \"latency_us\": {:.3}, \"power_w\": {:.4}, \"vs_fp16_ulp\": {}, \"vs_fp32_ulp_floor\": {}, \"vs_fp32_max_abs\": {:.6e}, \"cosine\": {:.8}, \"agx_gpu_vram_bytes\": {}}}",
                    r.name,
                    r.passed,
                    r.tile_count,
                    r.peak_sram_bytes,
                    r.total_dma_bytes,
                    r.fp16_mac_ops,
                    r.int8_mac_ops,
                    r.latency_us,
                    r.power_w,
                    r.sim_vs_fp16_ref_ulp,
                    r.sim_vs_fp32_ref.max_f16_ulp_above_floor,
                    r.sim_vs_fp32_ref.max_abs_err,
                    r.sim_vs_fp32_ref.cosine_similarity,
                    r.agx_gpu_vram_bytes,
                )
            })
            .collect();
        println!(
            concat!(
                "{{\n",
                "  \"all_passed\": {},\n",
                "  \"stencil_kill_gate\": {{\n",
                "    \"passed\": {},\n",
                "    \"cases_total\": {},\n",
                "    \"cases_passed\": {},\n",
                "    \"all_five_ops_covered\": {},\n",
                "    \"max_peak_sram_bytes\": {},\n",
                "    \"max_agx_gpu_vram_bytes\": {},\n",
                "    \"worst_hwx_vs_fp16_ulp\": {},\n",
                "    \"worst_hwx_vs_fp32_ulp_floor\": {},\n",
                "    \"worst_abs_err_vs_fp32\": {:.6e},\n",
                "    \"min_cosine_vs_fp32\": {:.8}\n",
                "  }},\n",
                "  \"tile_simulator_gate\": {{\n",
                "    \"passed\": {},\n",
                "    \"cases_total\": {},\n",
                "    \"max_peak_sram_bytes\": {},\n",
                "    \"max_power_w\": {:.4},\n",
                "    \"max_agx_gpu_vram_bytes\": {},\n",
                "    \"worst_sim_vs_fp16_ulp\": {},\n",
                "    \"worst_f16_ulp_vs_fp32_above_floor\": {},\n",
                "    \"worst_abs_err_vs_fp32\": {:.6e},\n",
                "    \"rows\": [{}]\n",
                "  }},\n",
                "  \"audio_dsp_passed\": {}\n",
                "}}"
            ),
            all_passed,
            stencil_report.all_passed(),
            stencil_report.cases.len(),
            stencil_report.cases.iter().filter(|c| c.passed).count(),
            stencil_report.all_five_ops_covered,
            stencil_report.max_peak_sram_bytes,
            stencil_report.max_agx_gpu_vram_bytes,
            stencil_report.worst_f16_ulp_vs_fp16_ref,
            stencil_report.worst_f16_ulp_above_floor,
            stencil_report.worst_abs_err_vs_fp32,
            stencil_report.min_cosine_vs_fp32,
            sim_report.all_passed,
            sim_report.rows.len(),
            sim_report.max_peak_sram_bytes,
            sim_report.max_power_w,
            sim_report.max_agx_gpu_vram_bytes,
            sim_report.worst_sim_vs_fp16_ulp,
            sim_report.worst_f16_ulp_vs_fp32_above_floor,
            sim_report.worst_abs_err_vs_fp32,
            rows_json.join(", "),
            audio_report.passed,
        );
    } else {
        print!("{}", stencil_report.format_scoreboard());
        println!();
        println!(
            "=== Bit-Accurate H14 Tile Simulator Gate ({}/{} PASS | max_sram={} B | max_power={:.3} W <= {:.1} W | AGX VRAM={} B) ===",
            sim_report.rows.iter().filter(|r| r.passed).count(),
            sim_report.rows.len(),
            sim_report.max_peak_sram_bytes,
            sim_report.max_power_w,
            H14_MAX_ACTIVE_POWER_W,
            sim_report.max_agx_gpu_vram_bytes,
        );
        println!(
            "{:<28} {:<5} {:>5} {:>9} {:>9} {:>10} {:>8} {:>7} {:>5} {:>9}",
            "SIM_CASE",
            "STAT",
            "TILES",
            "SRAM_B",
            "DMA_B",
            "MACS",
            "LAT_US",
            "PWR_W",
            "ULP",
            "MAX_ABS"
        );
        for row in &sim_report.rows {
            let macs = row.fp16_mac_ops + row.int8_mac_ops;
            println!(
                "{:<28} {:<5} {:>5} {:>9} {:>9} {:>10} {:>8.2} {:>7.3} {:>5} {:>9.2e}",
                row.name,
                if row.passed { "PASS" } else { "FAIL" },
                row.tile_count,
                row.peak_sram_bytes,
                row.total_dma_bytes,
                macs,
                row.latency_us,
                row.power_w,
                row.sim_vs_fp32_ref.max_f16_ulp_above_floor,
                row.sim_vs_fp32_ref.max_abs_err,
            );
        }
        println!();
        print!("{}", audio_report.format_summary());
        println!(
            "\nh14-cc kill-gate: {}",
            if all_passed { "ALL PASS" } else { "FAILED" }
        );
    }

    if all_passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn cmd_emit_smt(out_dir: &str) -> ExitCode {
    let dir = Path::new(out_dir);
    match emit_standard_smt_suite(dir) {
        Ok(files) => {
            println!(
                "=== Open-H14 QF_BV SMT-LIB2 SRAM Safety Obligations Emitted to {} ===",
                dir.display()
            );
            println!(
                "{:<34} {:<8} {:>6} {:>7} {:>8} {:>5} {:>9}",
                "FILE", "EXPECT", "TILES", "ALLOCS", "PAIRS", "TDS", "BYTES"
            );
            for f in &files {
                println!(
                    "{:<34} {:<8} {:>6} {:>7} {:>8} {:>5} {:>9}",
                    f.filename,
                    f.expected_verdict.as_str(),
                    f.tile_count,
                    f.total_allocations,
                    f.overlap_pairs_checked,
                    f.td_count_checked,
                    f.bytes,
                );
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("h14-cc emit-smt error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        eprint!("{}", usage());
        return ExitCode::FAILURE;
    }

    match args[0].as_str() {
        "-h" | "--help" | "help" => {
            print!("{}", usage());
            ExitCode::SUCCESS
        }
        "-V" | "--version" => {
            println!("h14-cc {} (open-h14-cc safe offline compiler & H14 simulator)", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        "status" => {
            let json = args.iter().skip(1).any(|a| a == "--json");
            cmd_status(json)
        }
        "compile-audio-dsp" => {
            let json = args.iter().skip(1).any(|a| a == "--json");
            cmd_compile_audio_dsp(json)
        }
        "kill-gate" => {
            let json = args.iter().skip(1).any(|a| a == "--json");
            cmd_kill_gate(json)
        }
        "emit-smt" => {
            let Some(out_dir) = args.get(1) else {
                eprintln!("error: `h14-cc emit-smt` requires <out-dir>\n\n{}", usage());
                return ExitCode::FAILURE;
            };
            cmd_emit_smt(out_dir)
        }
        other => {
            eprintln!("error: unknown subcommand `{other}`\n\n{}", usage());
            ExitCode::FAILURE
        }
    }
}
