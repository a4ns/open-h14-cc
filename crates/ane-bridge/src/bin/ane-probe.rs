//! Strictly read-only Apple M2 (`T8112` / H14G) ANE & `/dev/udmabuf` probe.
//!
//! **CRITICAL SAFETY RULE:** This binary NEVER unblacklists, loads, or mutates
//! `ane_t6021`, `/etc/modprobe.d/*`, or `/sys`. It only performs read-only
//! inspections of:
//! - Live kernel release, `16 KiB` page size, M2 E-core topology, and
//!   `/lib/modules/<release>/build/include/uapi/drm/ane_accel.h`
//! - Device Tree `/proc/device-tree/soc/ane@26a000000` (`apple,t8112-ane` &
//!   absence of `dma-coherent`)
//! - `modinfo ane_t6021` (PKCS#7 signature, `of:N*T*Capple,t8112-ane` alias,
//!   firmware path `apple/ane/h14_ane_fw_bia_j4xx.macho`, key parameters)
//! - Modprobe blacklist status & `/proc/modules` load state
//! - `/dev/accel/*` device nodes (expected absent while blacklisted)
//! - `/dev/udmabuf` (`10:258`) existence, device numbers, and RW access for
//!   zero-copy Vulkan DMA-BUF staging (`VK_EXT_external_memory_dma_buf`)

use core::ffi::{c_char, c_int};
use std::fs;
use std::io;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use ane_abi::{
    DMA_BUF_IOCTL_SYNC, DRM_IOCTL_ANE_BO_FREE, DRM_IOCTL_ANE_BO_INIT, DRM_IOCTL_ANE_EXEC,
    DRM_IOCTL_ANE_GET_CAPS, DRM_IOCTL_ANE_H16_EXEC, DRM_IOCTL_ANE_H16_LOAD,
    DRM_IOCTL_ANE_PROC_CREATE, DRM_IOCTL_ANE_PROG_LOAD, H14_DT_COMPATIBLE, H14_FIRMWARE_PATH,
    M2_PAGE_SIZE, UDMABUF_CREATE, UDMABUF_DEV_MAJOR, UDMABUF_DEV_MINOR,
};
use ane_bridge::{dev_major, dev_minor, discover_cpu_topology, host_page_size};

const R_OK: c_int = 4;
const W_OK: c_int = 2;

unsafe extern "C" {
    fn access(pathname: *const c_char, mode: c_int) -> c_int;
}

#[derive(Debug, Default, PartialEq, Eq)]
struct ModinfoSummary {
    filename: Option<String>,
    intree: Option<String>,
    vermagic: Option<String>,
    sig_id: Option<String>,
    sig_hashalgo: Option<String>,
    depends: Option<String>,
    firmwares: Vec<String>,
    has_t8112_alias: bool,
    key_params: Vec<String>,
}

fn parse_modinfo(stdout: &str) -> ModinfoSummary {
    const INTERESTING_PARMS: &[&str] = &[
        "bo_total_max_mb",
        "call_poll_us",
        "hung_stop",
        "hung_settle_ms",
        "stats",
        "legacy_only",
        "fw_start_rtb_mode",
        "hello_wait_ms",
    ];

    let mut summary = ModinfoSummary::default();
    for line in stdout.lines() {
        let Some((key, raw_val)) = line.split_once(':') else {
            continue;
        };
        let val = raw_val.trim();
        match key.trim() {
            "filename" => summary.filename = Some(val.to_string()),
            "intree" => summary.intree = Some(val.to_string()),
            "vermagic" => summary.vermagic = Some(val.to_string()),
            "sig_id" => summary.sig_id = Some(val.to_string()),
            "sig_hashalgo" => summary.sig_hashalgo = Some(val.to_string()),
            "depends" => summary.depends = Some(val.to_string()),
            "firmware" => summary.firmwares.push(val.to_string()),
            "alias" => {
                if val.contains(H14_DT_COMPATIBLE) {
                    summary.has_t8112_alias = true;
                }
            }
            "parm" => {
                if let Some((pname, _)) = val.split_once(':')
                    && INTERESTING_PARMS.contains(&pname)
                {
                    summary.key_params.push(pname.to_string());
                }
            }
            _ => {}
        }
    }
    summary
}

fn run_modinfo_readonly(module: &str) -> io::Result<String> {
    let candidates = ["modinfo", "/usr/bin/modinfo", "/usr/sbin/modinfo"];
    let mut last_err = None;
    for bin in candidates {
        match Command::new(bin).arg(module).output() {
            Ok(out) => {
                if out.status.success() {
                    return Ok(String::from_utf8_lossy(&out.stdout).into_owned());
                }
                let stderr = String::from_utf8_lossy(&out.stderr);
                return Err(io::Error::other(format!(
                    "{bin} {module} exited {}: {}",
                    out.status,
                    stderr.trim()
                )));
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                last_err = Some(err);
            }
            Err(err) => return Err(err),
        }
    }
    Err(last_err.unwrap_or_else(|| io::Error::new(io::ErrorKind::NotFound, "modinfo not found")))
}

fn line_blacklists_module(line: &str, module: &str) -> bool {
    let trimmed = line.split('#').next().unwrap_or("").trim();
    let mut parts = trimmed.split_whitespace();
    match (parts.next(), parts.next()) {
        (Some("blacklist" | "install"), Some(name)) => name == module,
        _ => false,
    }
}

fn find_blacklist_entries(module: &str) -> Vec<(PathBuf, usize, String)> {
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
                    hits.push((path.clone(), idx + 1, line.trim().to_string()));
                }
            }
        }
    }
    hits
}

fn is_module_loaded(module: &str) -> io::Result<bool> {
    let modules = fs::read_to_string("/proc/modules")?;
    Ok(modules
        .lines()
        .any(|line| line.split_whitespace().next() == Some(module)))
}

fn read_dt_strings(path: &Path) -> io::Result<Vec<String>> {
    let bytes = fs::read(path)?;
    Ok(bytes
        .split(|&b| b == 0)
        .filter(|s| !s.is_empty())
        .map(|s| String::from_utf8_lossy(s).into_owned())
        .collect())
}

fn inspect_accel_nodes() -> Vec<String> {
    let accel_dir = Path::new("/dev/accel");
    let Ok(entries) = fs::read_dir(accel_dir) else {
        return Vec::new();
    };
    let mut nodes = Vec::new();
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for path in paths {
        let Ok(meta) = fs::metadata(&path) else {
            continue;
        };
        let rdev = meta.rdev();
        let maj = dev_major(rdev);
        let min = dev_minor(rdev);
        let mode = meta.mode() & 0o7777;
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("unknown");
        let driver = fs::read_to_string(format!("/sys/class/accel/{name}/device/uevent"))
            .ok()
            .and_then(|txt| {
                txt.lines()
                    .find_map(|l| l.strip_prefix("DRIVER=").map(str::to_string))
            })
            .unwrap_or_else(|| "unknown".to_string());
        nodes.push(format!(
            "{} ({maj}:{min}, mode={mode:04o}, driver={driver})",
            path.display()
        ));
    }
    nodes
}

fn check_rw_access_udmabuf() -> bool {
    // SAFETY: Static NUL-terminated C string literal passed to POSIX `access()`.
    unsafe { access(c"/dev/udmabuf".as_ptr(), R_OK | W_OK) == 0 }
}

fn run_probe() -> ExitCode {
    let mut hard_failures = 0u32;

    // 1. Kernel release, page size, E-core topology, live ane_accel.h
    let release = fs::read_to_string("/proc/sys/kernel/osrelease")
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "unknown".to_string());
    let page_size = host_page_size();
    let topo = discover_cpu_topology();
    println!(
        "kernel_release={release} host_page_size={page_size} (expected {M2_PAGE_SIZE}) e_cores={:?} p_cores={:?}",
        topo.efficiency_cores, topo.performance_cores
    );

    let header_path = format!("/lib/modules/{release}/build/include/uapi/drm/ane_accel.h");
    match fs::read_to_string(&header_path) {
        Ok(hdr) => {
            let has_v2 = hdr.contains("DRM_ANE_ABI_V2");
            let has_h14 = hdr.contains("DRM_ANE_CHIP_H14");
            let has_exec = hdr.contains("DRM_IOCTL_ANE_EXEC");
            println!(
                "uapi_header={header_path} present=true abi_v2={has_v2} chip_h14={has_h14} ioctl_exec={has_exec}"
            );
            if !(has_v2 && has_h14 && has_exec) {
                eprintln!("FAIL live ane_accel.h missing required ABI V2 symbols");
                hard_failures += 1;
            }
        }
        Err(err) => {
            println!("uapi_header={header_path} present=false ({err})");
        }
    }

    // 2. Device Tree ANE node (read-only)
    let dt_node = Path::new("/proc/device-tree/soc/ane@26a000000");
    if dt_node.is_dir() {
        let compat = read_dt_strings(&dt_node.join("compatible")).unwrap_or_default();
        let dma_coherent = dt_node.join("dma-coherent").exists();
        println!(
            "dt_ane={} compatible={:?} dma_coherent={dma_coherent} (non-coherent DART flush tax -> >=10ms island floor)",
            dt_node.display(),
            compat
        );
    } else {
        println!("dt_ane=absent");
    }

    // 3. `modinfo ane_t6021` (read-only)
    match run_modinfo_readonly("ane_t6021") {
        Ok(stdout) => {
            let info = parse_modinfo(&stdout);
            let fw_target_listed = info.firmwares.iter().any(|f| f == H14_FIRMWARE_PATH);
            let fw_installed = Path::new("/lib/firmware").join(H14_FIRMWARE_PATH).exists()
                || Path::new("/usr/lib/firmware")
                    .join(H14_FIRMWARE_PATH)
                    .exists();
            println!(
                "modinfo_ane_t6021=OK filename={} intree={} sig_id={} sig_hashalgo={} t8112_alias={} h14_fw_declared={} h14_fw_present={fw_installed}",
                info.filename.as_deref().unwrap_or("none"),
                info.intree.as_deref().unwrap_or("unknown"),
                info.sig_id.as_deref().unwrap_or("none"),
                info.sig_hashalgo.as_deref().unwrap_or("none"),
                info.has_t8112_alias,
                fw_target_listed,
            );
            println!(
                "modinfo_vermagic={} modinfo_depends={} key_params={:?}",
                info.vermagic.as_deref().unwrap_or("none"),
                info.depends.as_deref().unwrap_or("none"),
                info.key_params
            );
            if !info.has_t8112_alias {
                eprintln!("FAIL ane_t6021 missing {H14_DT_COMPATIBLE} OF alias");
                hard_failures += 1;
            }
        }
        Err(err) => {
            eprintln!("FAIL modinfo ane_t6021: {err}");
            hard_failures += 1;
        }
    }

    // 4. Blacklist & loaded status (read-only)
    let blacklist_hits = find_blacklist_entries("ane_t6021");
    let loaded = is_module_loaded("ane_t6021").unwrap_or(false);
    if blacklist_hits.is_empty() {
        println!("ane_t6021_blacklisted=false ane_t6021_loaded={loaded}");
    } else {
        for (path, line_no, text) in &blacklist_hits {
            println!(
                "ane_t6021_blacklisted=true source={}:{line_no} rule={text:?} ane_t6021_loaded={loaded}",
                path.display()
            );
        }
    }

    // 5. `/dev/accel/*` (read-only; absent is expected when blacklisted)
    let accel_nodes = inspect_accel_nodes();
    if accel_nodes.is_empty() {
        println!(
            "dev_accel=none (expected while ane_t6021 is blacklisted on daily-driver UKI; 0 B wired / 0 mW)"
        );
    } else {
        println!("dev_accel={accel_nodes:?}");
    }

    // 6. `/dev/udmabuf` (`10:258`) check (read-only)
    match fs::metadata("/dev/udmabuf") {
        Ok(meta) => {
            let rdev = meta.rdev();
            let maj = dev_major(rdev);
            let min = dev_minor(rdev);
            let mode = meta.mode() & 0o7777;
            let rw_ok = check_rw_access_udmabuf();
            let dev_match = maj == UDMABUF_DEV_MAJOR && min == UDMABUF_DEV_MINOR;
            println!(
                "dev_udmabuf=/dev/udmabuf rdev={maj}:{min} expected={UDMABUF_DEV_MAJOR}:{UDMABUF_DEV_MINOR} match={dev_match} mode={mode:04o} rw_access={rw_ok}"
            );
            if !dev_match {
                eprintln!(
                    "FAIL /dev/udmabuf device number {maj}:{min} != {UDMABUF_DEV_MAJOR}:{UDMABUF_DEV_MINOR}"
                );
                hard_failures += 1;
            }
        }
        Err(err) => {
            eprintln!("FAIL /dev/udmabuf unavailable: {err}");
            hard_failures += 1;
        }
    }

    // 7. Exact `ane-abi` ioctl table summary
    println!(
        "ane_abi_ioctls: GET_CAPS=0x{DRM_IOCTL_ANE_GET_CAPS:08x} BO_INIT=0x{DRM_IOCTL_ANE_BO_INIT:08x} BO_FREE=0x{DRM_IOCTL_ANE_BO_FREE:08x} PROG_LOAD=0x{DRM_IOCTL_ANE_PROG_LOAD:08x} PROC_CREATE=0x{DRM_IOCTL_ANE_PROC_CREATE:08x} EXEC=0x{DRM_IOCTL_ANE_EXEC:08x} H16_LOAD=0x{DRM_IOCTL_ANE_H16_LOAD:08x} H16_EXEC=0x{DRM_IOCTL_ANE_H16_EXEC:08x} UDMABUF_CREATE=0x{UDMABUF_CREATE:08x} DMA_BUF_SYNC=0x{DMA_BUF_IOCTL_SYNC:08x}"
    );

    if hard_failures == 0 {
        println!("ane-probe: PASS (read-only; ane_t6021 untouched)");
        ExitCode::SUCCESS
    } else {
        eprintln!("ane-probe: FAIL ({hard_failures} check(s) failed)");
        ExitCode::FAILURE
    }
}

fn main() -> ExitCode {
    run_probe()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_modinfo_and_blacklist_lines() {
        let sample = "\
filename:       /lib/modules/7.3.0-11-1-ARCH/kernel/drivers/accel/ane/ane_t6021.ko
firmware:       apple/ane/h14_ane_fw_bia_j4xx.macho
intree:         Y
depends:        ane_h16_program,ane_fw_pages
alias:          of:N*T*Capple,t8112-ane
vermagic:       7.3.0-11-1-ARCH SMP preempt mod_unload aarch64
sig_id:         PKCS#7
sig_hashalgo:   sha512
parm:           bo_total_max_mb:Cap on the BO bytes (uint)
parm:           hung_stop:Power off after hung job (uint)
";
        let info = parse_modinfo(sample);
        assert_eq!(info.intree.as_deref(), Some("Y"));
        assert_eq!(info.sig_id.as_deref(), Some("PKCS#7"));
        assert_eq!(
            info.vermagic.as_deref(),
            Some("7.3.0-11-1-ARCH SMP preempt mod_unload aarch64")
        );
        assert!(info.has_t8112_alias);
        assert!(info.firmwares.iter().any(|f| f == H14_FIRMWARE_PATH));
        assert_eq!(info.key_params, vec!["bo_total_max_mb", "hung_stop"]);

        assert!(line_blacklists_module("blacklist ane_t6021", "ane_t6021"));
        assert!(line_blacklists_module(
            "  blacklist ane_t6021 # Wave 3",
            "ane_t6021"
        ));
        assert!(!line_blacklists_module("# blacklist ane_t6021", "ane_t6021"));
        assert!(!line_blacklists_module("blacklist joydev", "ane_t6021"));
    }
}
