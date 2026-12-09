//! What a loom-fun repository's `info.json` says about a package — its
//! features, and per device the test gates it passed, the memory it needs, the
//! speeds measured and the preset to start with — and which of its device
//! records describes this machine's GPU.
//!
//! loom-fun names a device record after a product (`strix-halo`,
//! `radeon-r9700`) or a gfx target with a memory size (`gfx1201-16gb`); the
//! kernel names the GPU only by its gfx target. [`NAMED`] bridges the two.

use std::path::Path;
use std::sync::OnceLock;

use serde_json::Value;

/// The GPU found in the kernel's KFD topology.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalGpu {
    /// `gfx1151`.
    pub gfx: String,
    /// Memory the GPU addresses as its own.
    pub memory_bytes: u64,
}

/// Device records named after a product: the record, the gfx target it covers,
/// and the least memory a GPU of that target needs to be that product.
const NAMED: &[(&str, &str, u64)] = &[
    ("strix-halo", "gfx1151", 0),
    ("radeon-r9700", "gfx1201", 24 << 30),
    ("gfx1201-16gb", "gfx1201", 0),
];

const KFD_NODES: &str = "/sys/class/kfd/kfd/topology/nodes";

/// This machine's first GPU, read once.
pub fn local_gpu() -> Option<&'static LocalGpu> {
    static GPU: OnceLock<Option<LocalGpu>> = OnceLock::new();
    GPU.get_or_init(|| read_local_gpu(Path::new(KFD_NODES))).as_ref()
}

/// The first KFD node with compute units (node 0 is the CPU).
fn read_local_gpu(nodes: &Path) -> Option<LocalGpu> {
    let mut dirs: Vec<_> = std::fs::read_dir(nodes).ok()?.filter_map(Result::ok).collect();
    dirs.sort_by_key(|dir| dir.file_name().to_string_lossy().parse::<u32>().unwrap_or(u32::MAX));
    dirs.into_iter().find_map(|dir| {
        let properties = std::fs::read_to_string(dir.path().join("properties")).ok()?;
        if property(&properties, "simd_count")? == 0 {
            return None;
        }
        let gfx = gfx_name(property(&properties, "gfx_target_version")?)?;
        let banks = std::fs::read_dir(dir.path().join("mem_banks")).ok();
        let memory_bytes = banks
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .filter_map(|bank| std::fs::read_to_string(bank.path().join("properties")).ok())
            .filter_map(|text| property(&text, "size_in_bytes"))
            .sum();
        Some(LocalGpu { gfx, memory_bytes })
    })
}

fn property(text: &str, key: &str) -> Option<u64> {
    text.lines().find_map(|line| line.strip_prefix(key)?.strip_prefix(' ')?.trim().parse().ok())
}

/// `110501` → `gfx1151`: major in decimal, minor and stepping in hex.
fn gfx_name(version: u64) -> Option<String> {
    let (major, minor, step) = (version / 10_000, version / 100 % 100, version % 100);
    (major > 0 && minor < 16 && step < 16).then(|| format!("gfx{major}{minor:x}{step:x}"))
}

/// The device records that describe `gpu`, best match first.
pub fn device_keys(gpu: &LocalGpu) -> Vec<String> {
    let mut keys: Vec<String> = NAMED
        .iter()
        .filter(|(_, gfx, least)| *gfx == gpu.gfx && gpu.memory_bytes >= *least)
        .map(|(key, _, _)| key.to_string())
        .collect();
    keys.push(gpu.gfx.clone());
    keys
}

/// What `info.json` says about one device.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DeviceReport {
    pub key: String,
    /// Whether the record carries test gates at all. One without is a
    /// placeholder its `state` explains.
    pub gated: bool,
    /// `not_measured`, `not_a_target`, `unsupported`, `supported`; absent on a
    /// measured record.
    pub state: Option<String>,
    /// Why a device is `not_a_target`, in the publisher's words.
    pub reason: Option<String>,
    /// What an `unsupported` device lacks: the memory the package needs.
    pub required_bytes: Option<u64>,
    pub passed: usize,
    /// The gates that failed, by name.
    pub failed: Vec<String>,
    pub memory_bytes: Option<u64>,
    /// The preset its quick start serves.
    pub preset: Option<String>,
    /// Tokens per second from the latest session that measured each.
    pub decode: Option<f64>,
    pub prefill: Option<f64>,
}

/// The first of `keys` that `info` has a record for.
pub fn device_report(info: &Value, keys: &[String]) -> Option<DeviceReport> {
    let devices = info.get("devices")?.as_object()?;
    let (key, device) = keys.iter().find_map(|key| Some((key, devices.get(key)?)))?;
    let text = |name: &str| device.get(name).and_then(Value::as_str).map(str::to_string);
    let gates = device.get("gates").and_then(Value::as_object).filter(|gates| !gates.is_empty());
    let mut report = DeviceReport {
        key: key.clone(),
        gated: gates.is_some(),
        state: text("state"),
        reason: text("reason"),
        required_bytes: device.get("required_bytes").and_then(Value::as_u64),
        ..DeviceReport::default()
    };
    for (name, gate) in gates.into_iter().flatten() {
        match gate.get("status").and_then(Value::as_str) {
            Some("pass") => report.passed += 1,
            Some(_) => report.failed.push(name.clone()),
            None => {}
        }
    }
    report.memory_bytes = device.get("memory_bytes").and_then(Value::as_u64);
    report.preset =
        device.pointer("/quick_start/preset").and_then(Value::as_str).map(str::to_string);
    // Sessions interleave partial measurements (some only of speculative
    // acceptance), so each figure comes from the newest session that has it.
    let sessions = device.pointer("/performance/sessions").and_then(Value::as_array);
    report.decode = latest_rate(sessions, &["decode"]);
    report.prefill = latest_rate(sessions, &["prefill_2k", "prefill_1k"]);
    Some(report)
}

/// `262144` → `256k`, `1048576` → `1M`: context sizes as models advertise them.
pub fn token_count(tokens: u64) -> String {
    const MEBI: u64 = 1 << 20;
    if tokens >= MEBI && tokens.is_multiple_of(MEBI) {
        format!("{}M", tokens / MEBI)
    } else {
        format!("{}k", tokens.div_ceil(1024))
    }
}

/// Loom's figure from the newest of `sessions` that measured any of `names`,
/// taking the first of them that session has.
fn latest_rate(sessions: Option<&Vec<Value>>, names: &[&str]) -> Option<f64> {
    sessions?
        .iter()
        .rev()
        .find_map(|session| names.iter().find_map(|name| loom_rate(session.get("metrics"), name)))
}

/// Loom's own figure for one measured metric.
fn loom_rate(metrics: Option<&Value>, name: &str) -> Option<f64> {
    metrics?.pointer(&format!("/{name}/loom"))?.as_f64()
}

/// The devices `info` has test gates for; placeholder records do not count.
pub fn tested_devices(info: &Value) -> Vec<String> {
    let has_gates = |device: &Value| {
        device.get("gates").and_then(Value::as_object).is_some_and(|gates| !gates.is_empty())
    };
    info.get("devices")
        .and_then(Value::as_object)
        .map(|devices| {
            devices.iter().filter(|(_, device)| has_gates(device)).map(|(k, _)| k.clone()).collect()
        })
        .unwrap_or_default()
}

/// The card's features worth a glance, as short tags; per-device values (the
/// drafting depth) as `device`'s record gets them.
pub fn features(info: &Value, device: Option<&str>) -> Vec<String> {
    let Some(features) = info.pointer("/card/features").and_then(Value::as_object) else {
        return Vec::new();
    };
    let present = |name: &str| {
        features
            .get(name)
            .filter(|feature| feature.get("status").and_then(Value::as_str) == Some("yes"))
            .map(|feature| feature.get("value").unwrap_or(&Value::Null))
    };
    let mut tags = Vec::new();
    if let Some(tokens) = present("context").and_then(|v| v.get("tokens")).and_then(Value::as_u64) {
        tags.push(format!("{} context", token_count(tokens)));
    }
    for (name, tag) in [
        ("image_input", "images"),
        ("audio", "audio"),
        ("tool_calling", "tools"),
        ("thinking", "thinking"),
    ] {
        if present(name).is_some() {
            tags.push(tag.into());
        }
    }
    if let Some(spec) = present("speculative_decoding") {
        let method = spec.get("method").and_then(Value::as_str).unwrap_or("speculative");
        let for_device = device.and_then(|key| spec.get("depth_by_gpu")?.get(key));
        let depth = for_device.or_else(|| spec.get("depth"));
        tags.push(match depth.and_then(Value::as_u64) {
            Some(depth) => format!("{} ×{depth}", method.to_uppercase()),
            None => method.to_uppercase(),
        });
    }
    tags
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_gfx_target_is_named_the_way_the_hub_names_it() {
        assert_eq!(gfx_name(110501).as_deref(), Some("gfx1151"));
        assert_eq!(gfx_name(120001).as_deref(), Some("gfx1201"));
        assert_eq!(gfx_name(90010).as_deref(), Some("gfx90a"));
        assert_eq!(gfx_name(0), None);
    }

    #[test]
    fn a_gpu_maps_to_its_named_records_before_its_gfx_target() {
        let gpu = |gfx: &str, gb: u64| LocalGpu { gfx: gfx.into(), memory_bytes: gb << 30 };
        assert_eq!(device_keys(&gpu("gfx1151", 124)), ["strix-halo", "gfx1151"]);
        assert_eq!(device_keys(&gpu("gfx1201", 32)), ["radeon-r9700", "gfx1201-16gb", "gfx1201"]);
        assert_eq!(device_keys(&gpu("gfx1201", 16)), ["gfx1201-16gb", "gfx1201"]);
        assert_eq!(device_keys(&gpu("gfx1150", 16)), ["gfx1150"]);
    }

    #[test]
    fn the_local_gpu_is_read_from_the_kfd_topology() {
        let nodes = std::env::temp_dir().join(format!("llmctl-kfd-{}", std::process::id()));
        let node = |n: &str, properties: &str, bank: Option<&str>| {
            let dir = nodes.join(n);
            std::fs::create_dir_all(dir.join("mem_banks/0")).unwrap();
            std::fs::write(dir.join("properties"), properties).unwrap();
            if let Some(bank) = bank {
                std::fs::write(dir.join("mem_banks/0/properties"), bank).unwrap();
            }
        };
        node("0", "simd_count 0\ngfx_target_version 0\n", None);
        node("1", "simd_count 80\ngfx_target_version 110501\n", Some("size_in_bytes 1024\n"));
        let gpu = read_local_gpu(&nodes);
        std::fs::remove_dir_all(&nodes).unwrap();
        assert_eq!(gpu, Some(LocalGpu { gfx: "gfx1151".into(), memory_bytes: 1024 }));
    }

    fn info() -> Value {
        serde_json::json!({
            "card": {"features": {
                "context": {"status": "yes", "value": {"tokens": 262144}},
                "image_input": {"status": "yes", "value": {}},
                "audio": {"status": "unknown", "value": null},
                "tool_calling": {"status": "yes", "value": null},
                "speculative_decoding": {"status": "yes",
                    "value": {"method": "mtp", "depth": 2, "depth_by_gpu": {"radeon-r9700": 3}}}
            }},
            "devices": {
                "radeon-r9700": {"gates": {"golden": {"status": "pass"}}},
                "gfx1201-16gb": {"state": "not_measured"},
                "gfx1150": {"state": "not_a_target", "reason": "no kernels"},
                "strix-halo": {
                    "gates": {
                        "golden": {"status": "pass"},
                        "agent": {"status": "fail"},
                        "compare": {"status": "pass"}
                    },
                    "memory_bytes": 45000000000u64,
                    "quick_start": {"preset": "chat"},
                    "performance": {"sessions": [
                        {"metrics": {"decode": {"loom": 1.0}, "prefill_2k": {"loom": 2.0}}},
                        {"metrics": {"decode": {"loom": 75.6}, "prefill_1k": {"loom": 3069.8}}},
                        {"metrics": {"spec_acceptance": {"loom": 0.69}}}
                    ]}
                }
            }
        })
    }

    #[test]
    fn a_device_report_comes_from_the_first_matching_record() {
        let keys = ["strix-halo".to_string(), "gfx1151".to_string()];
        let report = device_report(&info(), &keys).unwrap();
        assert_eq!(report.key, "strix-halo");
        assert_eq!(
            (report.passed, report.failed.as_slice()),
            (2, ["agent".to_string()].as_slice())
        );
        assert_eq!(report.memory_bytes, Some(45_000_000_000));
        assert_eq!(report.preset.as_deref(), Some("chat"));
        assert!(report.gated);
        assert_eq!(
            (report.decode, report.prefill),
            (Some(75.6), Some(3069.8)),
            "the newest session that measured them, past a partial one, even where an \
             older one has the preferred prefill length"
        );
        assert!(device_report(&info(), &["gfx1151".to_string()]).is_none());

        let placeholder = device_report(&info(), &["gfx1201-16gb".to_string()]).unwrap();
        assert!(!placeholder.gated);
        assert_eq!((placeholder.passed, placeholder.state.as_deref()), (0, Some("not_measured")));
        let excluded = device_report(&info(), &["gfx1150".to_string()]).unwrap();
        assert_eq!(excluded.reason.as_deref(), Some("no kernels"));
    }

    #[test]
    fn context_sizes_read_as_models_advertise_them() {
        assert_eq!(token_count(262_144), "256k");
        assert_eq!(token_count(1_048_576), "1M");
        assert_eq!(token_count(40_960), "40k");
        assert_eq!(token_count(110_592), "108k");
    }

    #[test]
    fn only_present_features_are_listed() {
        assert_eq!(features(&info(), None), ["256k context", "images", "tools", "MTP ×2"]);
        assert_eq!(features(&info(), Some("radeon-r9700"))[3], "MTP ×3", "this GPU's depth");
        assert_eq!(features(&info(), Some("strix-halo"))[3], "MTP ×2");
        assert_eq!(
            tested_devices(&info()),
            ["radeon-r9700", "strix-halo"],
            "placeholder records were never tested"
        );
    }
}
