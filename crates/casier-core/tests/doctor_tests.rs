use std::path::{Path, PathBuf};

use casier_core::Database;
use casier_core::desktop::thunar::ThunarInspectStatus;
use casier_core::doctor::{
    CORE_CPU_MODEL_IDS, DoctorEnv, EXPECTED_SCHEMA_VERSION, MockDoctorEnv, NvmlDoctorState,
    OPTIONAL_CLI_TOOLS, REQUIRED_CLI_TOOLS, RealDoctorEnv, SqliteDoctorState, UdsDoctorState,
    run_doctor,
};
use casier_protocol::api::{DoctorStatus, ModelKind, ModelStatusEntry};
use casier_protocol::config::{CasierConfig, expand_path_with_lookup};
use tempfile::tempdir;

fn healthy_fixture() -> (CasierConfig, PathBuf, MockDoctorEnv) {
    let config = CasierConfig::default();
    let config_path = PathBuf::from("/home/tester/.config/casier/config.toml");
    let mut env = MockDoctorEnv::default();

    env.env_vars
        .insert("HOME".to_owned(), "/home/tester".to_owned());
    env.env_vars.insert(
        "XDG_CONFIG_HOME".to_owned(),
        "/home/tester/.config".to_owned(),
    );
    env.env_vars
        .insert("XDG_RUNTIME_DIR".to_owned(), "/run/user/1000".to_owned());
    env.env_vars.insert(
        "ORT_DYLIB_PATH".to_owned(),
        "/opt/ort/libonnxruntime.so".to_owned(),
    );
    env.env_vars.insert(
        "DBUS_SESSION_BUS_ADDRESS".to_owned(),
        "unix:path=/run/user/1000/bus".to_owned(),
    );

    let lookup = |k: &str| env.env_vars.get(k).cloned();
    for raw in [
        &config.paths.library_dir,
        &config.paths.downloads_dir,
        &config.paths.recent_symlinks_dir,
        &config.paths.quarantine_dir,
        &config.paths.notes_mirror_dir,
        &config.paths.events_ics_dir,
        &config.paths.cache_dir,
        &config.paths.models_dir,
    ] {
        let expanded = expand_path_with_lookup(raw, lookup).unwrap();
        env.dirs.insert(expanded, 0o700);
    }
    let db_expanded = expand_path_with_lookup(&config.paths.db_path, lookup).unwrap();
    env.dirs
        .insert(db_expanded.parent().unwrap().to_path_buf(), 0o700);
    env.dirs
        .insert(config_path.parent().unwrap().to_path_buf(), 0o700);
    env.dirs.insert(PathBuf::from("/run/user/1000"), 0o700);

    env.files
        .insert(config_path.clone(), config.to_toml_string().unwrap());
    env.files
        .insert(PathBuf::from("/opt/ort/libonnxruntime.so"), String::new());

    let llama_bin = expand_path_with_lookup(&config.ai_gpu.llama_server_bin, lookup).unwrap();
    env.executables.insert(llama_bin);

    env.sqlite = SqliteDoctorState::Healthy {
        schema_version: EXPECTED_SCHEMA_VERSION,
        quick_check: "ok".to_owned(),
    };
    env.models = CORE_CPU_MODEL_IDS
        .iter()
        .map(|id| ModelStatusEntry {
            id: (*id).to_owned(),
            kind: ModelKind::Text,
            filename: format!("{id}.onnx"),
            path: PathBuf::from(format!("/models/{id}.onnx")),
            revision: "deadbeef".to_owned(),
            expected_sha256: None,
            installed: true,
            verified: false,
            size_bytes: Some(1024),
            size_hint_mib: Some(1),
        })
        .collect();
    env.nvml = NvmlDoctorState::Available {
        summary: "VRAM 6500/8192 MiB free, util 5%".to_owned(),
    };
    for &tool in REQUIRED_CLI_TOOLS.iter().chain(OPTIONAL_CLI_TOOLS.iter()) {
        env.path_bins
            .insert(tool.to_owned(), PathBuf::from(format!("/usr/bin/{tool}")));
    }
    env.tesseract_langs = Ok(vec!["eng".to_owned(), "por".to_owned()]);
    env.thunar = ThunarInspectStatus::Installed { count: 3 };
    env.uds = UdsDoctorState::Live;

    (config, config_path, env)
}

fn find_check<'a>(
    report: &'a casier_protocol::api::DoctorReport,
    name: &str,
) -> &'a casier_protocol::api::DoctorCheck {
    report
        .checks
        .iter()
        .find(|c| c.name == name)
        .unwrap_or_else(|| panic!("missing doctor check `{name}`"))
}

#[test]
fn doctor_reports_all_ok_with_exit_code_zero() {
    let (config, config_path, env) = healthy_fixture();
    let report = run_doctor(&config, &config_path, &env);

    assert_eq!(report.checks.len(), 11);
    assert_eq!(report.ok_count, 11);
    assert_eq!(report.warn_count, 0);
    assert_eq!(report.fail_count, 0);
    assert_eq!(report.exit_code, 0);
}

#[test]
fn doctor_warns_with_exit_code_two_for_optional_tools_and_stopped_daemon() {
    let (config, config_path, mut env) = healthy_fixture();
    env.uds = UdsDoctorState::Missing;
    env.path_bins.remove("yt-dlp");
    env.nvml = NvmlDoctorState::Unavailable {
        reason: "headless".to_owned(),
    };
    env.thunar = ThunarInspectStatus::Partial {
        count: 1,
        expected: 3,
    };

    let report = run_doctor(&config, &config_path, &env);
    assert_eq!(report.fail_count, 0);
    assert_eq!(report.warn_count, 4);
    assert_eq!(report.exit_code, 2);
    assert_eq!(
        find_check(&report, "casierd_uds").status,
        DoctorStatus::Warn
    );
    assert_eq!(
        find_check(&report, "external_tools").status,
        DoctorStatus::Warn
    );
    assert_eq!(find_check(&report, "nvml").status, DoctorStatus::Warn);
    assert_eq!(find_check(&report, "thunar_uca").status, DoctorStatus::Warn);
}

#[test]
fn doctor_warns_when_tesseract_misses_por_or_socket_is_stale() {
    let (config, config_path, mut env) = healthy_fixture();
    env.tesseract_langs = Ok(vec!["eng".to_owned()]);
    env.uds = UdsDoctorState::Stale {
        reason: "Connection refused".to_owned(),
    };

    let report = run_doctor(&config, &config_path, &env);
    assert_eq!(report.fail_count, 0);
    assert_eq!(report.exit_code, 2);

    let tools = find_check(&report, "external_tools");
    assert_eq!(tools.status, DoctorStatus::Warn);
    assert!(
        tools.detail.contains("por"),
        "unexpected detail: {}",
        tools.detail
    );

    let uds = find_check(&report, "casierd_uds");
    assert_eq!(uds.status, DoctorStatus::Warn);
    assert!(
        uds.detail.contains("stale"),
        "unexpected detail: {}",
        uds.detail
    );
}

#[test]
fn doctor_fails_with_exit_code_one_on_corrupt_db_bad_config_or_bad_ort() {
    let (config, config_path, mut env) = healthy_fixture();
    env.sqlite = SqliteDoctorState::Corrupt {
        detail: "file is not a database".to_owned(),
    };
    env.files
        .insert(config_path.clone(), "not = [valid toml".to_owned());
    env.env_vars.insert(
        "ORT_DYLIB_PATH".to_owned(),
        "/nonexistent/libonnxruntime.so".to_owned(),
    );

    let report = run_doctor(&config, &config_path, &env);
    assert_eq!(report.fail_count, 3);
    assert_eq!(report.exit_code, 1);
    assert_eq!(find_check(&report, "sqlite").status, DoctorStatus::Fail);
    assert_eq!(find_check(&report, "config").status, DoctorStatus::Fail);
    assert_eq!(find_check(&report, "ort_dylib").status, DoctorStatus::Fail);
}

#[test]
fn doctor_warns_on_missing_ort_models_dbus_and_permissive_runtime_dir() {
    let (config, config_path, mut env) = healthy_fixture();
    env.env_vars.remove("ORT_DYLIB_PATH");
    env.env_vars.remove("DBUS_SESSION_BUS_ADDRESS");
    env.models.clear();
    env.dirs.insert(PathBuf::from("/run/user/1000"), 0o755);

    let report = run_doctor(&config, &config_path, &env);
    assert_eq!(report.fail_count, 0);
    assert_eq!(report.exit_code, 2);
    assert_eq!(find_check(&report, "xdg_dirs").status, DoctorStatus::Warn);
    assert_eq!(find_check(&report, "ort_dylib").status, DoctorStatus::Warn);
    assert_eq!(find_check(&report, "models").status, DoctorStatus::Warn);
    assert_eq!(find_check(&report, "dbus").status, DoctorStatus::Warn);
}

#[test]
fn real_doctor_env_validates_tempdir_sqlite_and_corrupt_file() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("casier.db");
    let db = Database::open(&db_path).unwrap();
    assert_eq!(db.quick_check().unwrap(), "ok");
    drop(db);

    let env = RealDoctorEnv;
    assert_eq!(
        env.check_sqlite(&db_path),
        SqliteDoctorState::Healthy {
            schema_version: EXPECTED_SCHEMA_VERSION,
            quick_check: "ok".to_owned(),
        }
    );

    let missing_path = dir.path().join("does_not_exist.db");
    assert_eq!(env.check_sqlite(&missing_path), SqliteDoctorState::Missing);

    let corrupt_path = dir.path().join("corrupt.db");
    std::fs::write(&corrupt_path, b"not a real sqlite database payload").unwrap();
    assert!(matches!(
        env.check_sqlite(&corrupt_path),
        SqliteDoctorState::Corrupt { .. }
    ));

    let mut cfg = CasierConfig::default();
    cfg.paths.db_path = db_path;
    cfg.paths.cache_dir = dir.path().join("cache");
    cfg.paths.models_dir = dir.path().join("models");
    let config_path = dir.path().join("config.toml");
    std::fs::write(&config_path, cfg.to_toml_string().unwrap()).unwrap();

    let report = run_doctor(&cfg, &config_path, &env);
    assert_eq!(report.checks.len(), 11);
    assert_eq!(find_check(&report, "sqlite").status, DoctorStatus::Ok);
    assert_eq!(find_check(&report, "config").status, DoctorStatus::Ok);
    assert!(Path::new(&cfg.paths.db_path).is_file());
}
