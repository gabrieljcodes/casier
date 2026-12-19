use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use casier_core::CoreError;
use casier_core::models::{
    DEFAULT_MODEL_ARTIFACTS, ModelArtifact, PullStatus, list_model_status,
    pull_artifacts_with_base_url, sha256_file_hex, validate_safe_rel_path,
};
use casier_protocol::api::ModelKind;
use casier_protocol::config::CasierConfig;
use sha2::{Digest, Sha256};
use tempfile::tempdir;

fn sha256_static_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn spawn_mock_http_server(
    expected_path: &'static str,
    body: Vec<u8>,
    max_requests: usize,
) -> (String, Arc<AtomicUsize>, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
    let addr = listener.local_addr().expect("local_addr");
    let counter = Arc::new(AtomicUsize::new(0));
    let counter_clone = Arc::clone(&counter);

    let handle = thread::spawn(move || {
        for _ in 0..max_requests {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            let mut req_buf = [0_u8; 2048];
            let n = stream.read(&mut req_buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&req_buf[..n]);
            counter_clone.fetch_add(1, Ordering::SeqCst);

            let first_line = req.lines().next().unwrap_or("");
            let matches = first_line.contains(expected_path);
            if matches {
                let header = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(header.as_bytes());
                let _ = stream.write_all(&body);
            } else {
                let _ = stream.write_all(
                    b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                );
            }
            let _ = stream.flush();
        }
    });

    (format!("http://{addr}"), counter, handle)
}

#[test]
fn default_manifest_uses_safe_paths_and_real_pinned_digests() {
    assert_ne!(DEFAULT_MODEL_ARTIFACTS, []);
    for artifact in DEFAULT_MODEL_ARTIFACTS {
        assert!(validate_safe_rel_path(artifact.local_rel_path).is_ok());
        assert_eq!(artifact.revision.len(), 40);
        assert!(artifact.revision.bytes().all(|b| b.is_ascii_hexdigit()));
        let sha = artifact
            .expected_sha256
            .expect("live-verified HF artifact must pin SHA256");
        assert_eq!(sha.len(), 64);
        assert!(sha.bytes().all(|b| b.is_ascii_hexdigit()));
    }
}

#[test]
fn unsafe_manifest_paths_are_rejected() {
    for bad in [
        "",
        "../escape.onnx",
        "dir/../../escape.onnx",
        "/abs/model.onnx",
        "./model.onnx",
        "dir\\model.onnx",
        "bad\0name.onnx",
    ] {
        assert!(
            matches!(
                validate_safe_rel_path(bad),
                Err(CoreError::SecurityViolation(_))
            ),
            "expected SecurityViolation for {bad:?}"
        );
    }

    let dir = tempdir().unwrap();
    let artifact = ModelArtifact {
        id: "evil",
        artifact_id: "evil/model",
        kind: ModelKind::Text,
        repo_id: "test/repo",
        revision: "0000000000000000000000000000000000000000",
        remote_path: "model.onnx",
        local_rel_path: "../escape.onnx",
        expected_sha256: None,
        size_bytes: None,
        size_hint_mib: None,
    };
    assert!(matches!(
        pull_artifacts_with_base_url(dir.path(), &[artifact], "http://127.0.0.1:1", false, |_| {}),
        Err(CoreError::SecurityViolation(_))
    ));
}

#[test]
fn pull_downloads_atomically_verifies_sha256_and_skips_valid_existing() {
    let payload = b"casier mock onnx model bytes 12345".to_vec();
    let digest = sha256_static_hex(&payload);
    let digest_static: &'static str = Box::leak(digest.clone().into_boxed_str());

    let (base_url, hits, server) =
        spawn_mock_http_server("/test/repo/resolve/deadbeef/model.onnx", payload.clone(), 2);
    let dir = tempdir().unwrap();
    let artifact = ModelArtifact {
        id: "mock-model",
        artifact_id: "mock-model/onnx",
        kind: ModelKind::Text,
        repo_id: "test/repo",
        revision: "deadbeef",
        remote_path: "model.onnx",
        local_rel_path: "mock-model/model.onnx",
        expected_sha256: Some(digest_static),
        size_bytes: u64::try_from(payload.len()).ok(),
        size_hint_mib: Some(1),
    };

    let mut statuses = Vec::new();
    let outcomes = pull_artifacts_with_base_url(dir.path(), &[artifact], &base_url, true, |p| {
        statuses.push(p.status);
    })
    .unwrap();
    assert_eq!(outcomes.len(), 1);
    assert!(!outcomes[0].skipped);
    assert!(outcomes[0].verified);
    assert_eq!(hits.load(Ordering::SeqCst), 1);
    assert!(statuses.contains(&PullStatus::Verifying));
    assert_eq!(statuses.last().copied(), Some(PullStatus::Done));
    assert_eq!(std::fs::read(&outcomes[0].path).unwrap(), payload);
    assert!(!outcomes[0].path.with_file_name("model.onnx.part").exists());

    // Calling again with verify_existing=true skips without hitting HTTP server.
    let outcomes2 =
        pull_artifacts_with_base_url(dir.path(), &[artifact], &base_url, true, |_| {}).unwrap();
    assert!(outcomes2[0].skipped);
    assert!(outcomes2[0].verified);
    assert_eq!(hits.load(Ordering::SeqCst), 1);

    // Corrupting the file triggers clean re-download on verify_existing=true.
    std::fs::write(&outcomes[0].path, b"corrupted").unwrap();
    let outcomes3 =
        pull_artifacts_with_base_url(dir.path(), &[artifact], &base_url, true, |_| {}).unwrap();
    assert!(!outcomes3[0].skipped);
    assert!(outcomes3[0].verified);
    assert_eq!(hits.load(Ordering::SeqCst), 2);
    assert_eq!(sha256_file_hex(&outcomes3[0].path).unwrap(), digest);

    server.join().unwrap();
}

#[test]
fn pull_rejects_sha256_mismatch_and_cleans_part_file() {
    let payload = b"unexpected tampered bytes".to_vec();
    let (base_url, _hits, server) =
        spawn_mock_http_server("/test/repo/resolve/abc/model.onnx", payload, 1);
    let dir = tempdir().unwrap();
    let artifact = ModelArtifact {
        id: "tampered",
        artifact_id: "tampered/onnx",
        kind: ModelKind::Visual,
        repo_id: "test/repo",
        revision: "abc",
        remote_path: "model.onnx",
        local_rel_path: "tampered/model.onnx",
        expected_sha256: Some("0000000000000000000000000000000000000000000000000000000000000000"),
        size_bytes: None,
        size_hint_mib: Some(1),
    };

    let err = pull_artifacts_with_base_url(dir.path(), &[artifact], &base_url, true, |_| {});
    assert!(matches!(err, Err(CoreError::Validation(_))));
    assert!(!dir.path().join("tampered/model.onnx").exists());
    assert!(!dir.path().join("tampered/model.onnx.part").exists());

    server.join().unwrap();
}

#[test]
fn list_model_status_honors_local_profile_overrides() {
    let dir = tempdir().unwrap();
    let custom_model = dir.path().join("custom-qwen3.gguf");
    let custom_mmproj = dir.path().join("custom-mmproj.gguf");
    std::fs::write(&custom_model, b"gguf weights").unwrap();
    std::fs::write(&custom_mmproj, b"mmproj weights").unwrap();

    let mut cfg = CasierConfig::default();
    cfg.paths.models_dir = dir.path().join("models");
    let fast = cfg.ai_gpu.profiles.get_mut("fast").expect("fast profile");
    fast.model_path_override = Some(custom_model.clone());
    fast.mmproj_path_override = Some(custom_mmproj.clone());

    let statuses = list_model_status(&cfg, false);
    let fast_model = statuses
        .iter()
        .find(|e| e.id == "qwen3-vl-4b" && e.kind == ModelKind::Vlm)
        .unwrap();
    assert_eq!(fast_model.path, custom_model);
    assert!(fast_model.installed);
    assert!(!fast_model.verified);
    assert_eq!(fast_model.size_bytes, Some(12));

    let fast_mmproj = statuses
        .iter()
        .find(|e| e.id == "qwen3-vl-4b" && e.kind == ModelKind::Mmproj)
        .unwrap();
    assert_eq!(fast_mmproj.path, custom_mmproj);
    assert!(fast_mmproj.installed);
}
