use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::Command;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "inky-fleet-serve-test-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn fleet_serve_records_only_when_opted_in_and_fails_on_chmod_error() {
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let src_script = repo_root.join("scripts/inky-fleet-serve.sh");

    // 1. Verify .gitignore ignores /logs/cards/*.jsonl.
    let git_ignore = Command::new("git")
        .args(["check-ignore", "-q", "logs/cards/cards-20261125.jsonl"])
        .current_dir(&repo_root)
        .status()
        .expect("git check-ignore");
    assert!(git_ignore.success(), "/logs/ must be ignored by .gitignore");

    // Copy wrapper into an isolated fake repo root so tests never touch repo_root/logs.
    let sandbox = TempDir::new("optin");
    let scripts_dir = sandbox.0.join("scripts");
    fs::create_dir_all(&scripts_dir).unwrap();
    let script = scripts_dir.join("inky-fleet-serve.sh");
    fs::copy(&src_script, &script).unwrap();
    fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();

    let fake_inky = sandbox.0.join("fake-inky");
    fs::write(&fake_inky, "#!/usr/bin/env bash\nprintf '%s\\n' \"$@\"\n").unwrap();
    fs::set_permissions(&fake_inky, fs::Permissions::from_mode(0o755)).unwrap();

    // 2. Default run: enables best-default --kv4, --sparse-topk 128 --sparse-anchors 16 --sparse-min-ctx 65536,
    //    --kv-stitch, -c 131072 (or 32768 on <32 GiB), --effort low, no --record-dir, and no logs/ created.
    let out_default = Command::new("bash")
        .arg(&script)
        .env_clear()
        .env("PATH", std::env::var("PATH").unwrap_or_default())
        .env("HOME", &sandbox.0)
        .env("INKY_BIN", &fake_inky)
        .env("INKY_MODEL", "/fake/model.gguf")
        .env("INKY_BIND", "127.0.0.1:18096")
        .env("INKY_SERVE_KEY", "unit-test-secret")
        .output()
        .expect("run default fleet-serve");
    assert!(out_default.status.success(), "stderr: {}", String::from_utf8_lossy(&out_default.stderr));
    let args_default: Vec<String> = String::from_utf8_lossy(&out_default.stdout)
        .lines()
        .map(str::to_owned)
        .collect();
    assert!(!args_default.iter().any(|a| a == "--record-dir"), "default must not enable --record-dir: {args_default:?}");
    let flag_val = |flag: &str| -> Option<&str> {
        args_default
            .windows(2)
            .find(|w| w[0] == flag)
            .map(|w| w[1].as_str())
    };
    assert!(matches!(flag_val("-c"), Some("131072") | Some("32768")), "default context must be 131072 (or 32768 on <32 GiB): {args_default:?}");
    assert_eq!(flag_val("--lanes"), Some("64"), "default lanes must match M5 Max sweep knee (64)");
    assert_eq!(flag_val("--queue"), Some("128"), "default queue must match docs/LANE-SWEEP.md (128)");
    assert_eq!(flag_val("--effort"), Some("low"), "default effort must match docs/LANE-SWEEP.md (low)");
    assert!(args_default.iter().any(|a| a == "--kv4"), "default invocation must pass --kv4: {args_default:?}");
    assert!(!args_default.iter().any(|a| a == "--kv8"), "default invocation must not pass --kv8: {args_default:?}");
    assert_eq!(flag_val("--sparse-topk"), Some("128"), "default invocation must pass --sparse-topk 128: {args_default:?}");
    assert_eq!(flag_val("--sparse-anchors"), Some("16"), "default invocation must pass --sparse-anchors 16: {args_default:?}");
    assert_eq!(flag_val("--sparse-min-ctx"), Some("65536"), "default invocation must pass --sparse-min-ctx 65536: {args_default:?}");
    assert!(args_default.iter().any(|a| a == "--kv-stitch"), "default invocation must pass --kv-stitch: {args_default:?}");
    assert!(!sandbox.0.join("logs").exists(), "default must not create <repo>/logs");

    // 2b. INKY_KV4=0 alone (the old 16-bit cache with tensor-core prefill, a third mode) is refused with a pointer to
    //     INKY_EXACT=1, as is INKY_KV_MODE=fp16; INKY_EXACT=1 (with or without INKY_KV4=0) serves --exact.
    let out_fp16 = Command::new("bash")
        .arg(&script)
        .env_clear()
        .env("PATH", std::env::var("PATH").unwrap_or_default())
        .env("HOME", &sandbox.0)
        .env("INKY_BIN", &fake_inky)
        .env("INKY_MODEL", "/fake/model.gguf")
        .env("INKY_BIND", "127.0.0.1:18096")
        .env("INKY_SERVE_KEY", "unit-test-secret")
        .env("INKY_KV4", "0")
        .output()
        .expect("run INKY_KV4=0");
    assert_eq!(out_fp16.status.code(), Some(2), "INKY_KV4=0 alone must be refused");
    assert!(out_fp16.stdout.is_empty(), "inky must not be exec'd for INKY_KV4=0 alone");
    assert!(
        String::from_utf8_lossy(&out_fp16.stderr).contains("set INKY_EXACT=1"),
        "unexpected stderr: {}",
        String::from_utf8_lossy(&out_fp16.stderr)
    );
    let out_mode_fp16 = Command::new("bash")
        .arg(&script)
        .env_clear()
        .env("PATH", std::env::var("PATH").unwrap_or_default())
        .env("HOME", &sandbox.0)
        .env("INKY_BIN", &fake_inky)
        .env("INKY_MODEL", "/fake/model.gguf")
        .env("INKY_BIND", "127.0.0.1:18096")
        .env("INKY_SERVE_KEY", "unit-test-secret")
        .env("INKY_KV_MODE", "fp16")
        .output()
        .expect("run INKY_KV_MODE=fp16");
    assert_eq!(out_mode_fp16.status.code(), Some(2), "INKY_KV_MODE=fp16 alone must be refused");
    assert!(String::from_utf8_lossy(&out_mode_fp16.stderr).contains("set INKY_EXACT=1"));
    let out_exact_kv4_off = Command::new("bash")
        .arg(&script)
        .env_clear()
        .env("PATH", std::env::var("PATH").unwrap_or_default())
        .env("HOME", &sandbox.0)
        .env("INKY_BIN", &fake_inky)
        .env("INKY_MODEL", "/fake/model.gguf")
        .env("INKY_BIND", "127.0.0.1:18096")
        .env("INKY_SERVE_KEY", "unit-test-secret")
        .env("INKY_EXACT", "1")
        .env("INKY_KV4", "0")
        .output()
        .expect("run INKY_EXACT=1 INKY_KV4=0");
    assert!(out_exact_kv4_off.status.success(), "stderr: {}", String::from_utf8_lossy(&out_exact_kv4_off.stderr));
    let args_exact_kv4_off: Vec<String> =
        String::from_utf8_lossy(&out_exact_kv4_off.stdout).lines().map(str::to_owned).collect();
    assert!(args_exact_kv4_off.iter().any(|a| a == "--exact"), "{args_exact_kv4_off:?}");
    assert!(!args_exact_kv4_off.iter().any(|a| a == "--fp16" || a == "--kv4"), "{args_exact_kv4_off:?}");

    let out_exact = Command::new("bash")
        .arg(&script)
        .env_clear()
        .env("PATH", std::env::var("PATH").unwrap_or_default())
        .env("HOME", &sandbox.0)
        .env("INKY_BIN", &fake_inky)
        .env("INKY_MODEL", "/fake/model.gguf")
        .env("INKY_BIND", "127.0.0.1:18096")
        .env("INKY_SERVE_KEY", "unit-test-secret")
        .env("INKY_EXACT", "1")
        .output()
        .expect("run INKY_EXACT=1");
    assert!(out_exact.status.success(), "stderr: {}", String::from_utf8_lossy(&out_exact.stderr));
    let args_exact: Vec<String> = String::from_utf8_lossy(&out_exact.stdout).lines().map(str::to_owned).collect();
    assert!(args_exact.iter().any(|a| a == "--exact"), "INKY_EXACT=1 must pass --exact: {args_exact:?}");
    assert!(
        !args_exact.iter().any(|a| a == "--kv4" || a == "--sparse-topk" || a == "--kv-stitch"),
        "INKY_EXACT=1 must omit --kv4, --sparse-topk, and --kv-stitch: {args_exact:?}"
    );

    // 2c. Invalid INKY_KV8=2 exits with code 2 and diagnostic message, while INKY_KV8=1 overrides default --kv4.
    let out_kv8 = Command::new("bash")
        .arg(&script)
        .env_clear()
        .env("PATH", std::env::var("PATH").unwrap_or_default())
        .env("HOME", &sandbox.0)
        .env("INKY_BIN", &fake_inky)
        .env("INKY_MODEL", "/fake/model.gguf")
        .env("INKY_BIND", "127.0.0.1:18096")
        .env("INKY_SERVE_KEY", "unit-test-secret")
        .env("INKY_KV8", "1")
        .output()
        .expect("run INKY_KV8=1");
    assert!(out_kv8.status.success(), "stderr: {}", String::from_utf8_lossy(&out_kv8.stderr));
    let args_kv8: Vec<String> = String::from_utf8_lossy(&out_kv8.stdout).lines().map(str::to_owned).collect();
    assert!(args_kv8.iter().any(|a| a == "--kv8") && !args_kv8.iter().any(|a| a == "--kv4"), "{args_kv8:?}");
    let out_bad_kv8 = Command::new("bash")
        .arg(&script)
        .env_clear()
        .env("PATH", std::env::var("PATH").unwrap_or_default())
        .env("HOME", &sandbox.0)
        .env("INKY_BIN", &fake_inky)
        .env("INKY_MODEL", "/fake/model.gguf")
        .env("INKY_BIND", "127.0.0.1:18096")
        .env("INKY_SERVE_KEY", "unit-test-secret")
        .env("INKY_KV8", "2")
        .output()
        .expect("run INKY_KV8=2");
    assert_eq!(out_bad_kv8.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&out_bad_kv8.stderr).contains("[fleet-serve] INKY_KV8 must be 0 or 1"),
        "unexpected stderr: {}",
        String::from_utf8_lossy(&out_bad_kv8.stderr)
    );
    assert!(out_bad_kv8.stdout.is_empty(), "inky must not be exec'd on invalid INKY_KV8");

    // 2d. INKY_KV4=1 passes --kv4 cleanly (overriding the default INKY_KV8=1 when INKY_KV8 is unset),
    //     while explicit INKY_KV4=1 + INKY_KV8=1 fails with exit code 2.
    let out_kv4 = Command::new("bash")
        .arg(&script)
        .env_clear()
        .env("PATH", std::env::var("PATH").unwrap_or_default())
        .env("HOME", &sandbox.0)
        .env("INKY_BIN", &fake_inky)
        .env("INKY_MODEL", "/fake/model.gguf")
        .env("INKY_BIND", "127.0.0.1:18096")
        .env("INKY_SERVE_KEY", "unit-test-secret")
        .env("INKY_KV4", "1")
        .output()
        .expect("run INKY_KV4=1");
    assert!(out_kv4.status.success(), "stderr: {}", String::from_utf8_lossy(&out_kv4.stderr));
    let args_kv4: Vec<String> = String::from_utf8_lossy(&out_kv4.stdout).lines().map(str::to_owned).collect();
    assert!(args_kv4.iter().any(|a| a == "--kv4"), "INKY_KV4=1 must pass --kv4: {args_kv4:?}");
    assert!(!args_kv4.iter().any(|a| a == "--kv8"), "INKY_KV4=1 must not pass --kv8: {args_kv4:?}");

    let out_conflict = Command::new("bash")
        .arg(&script)
        .env_clear()
        .env("PATH", std::env::var("PATH").unwrap_or_default())
        .env("HOME", &sandbox.0)
        .env("INKY_BIN", &fake_inky)
        .env("INKY_MODEL", "/fake/model.gguf")
        .env("INKY_BIND", "127.0.0.1:18096")
        .env("INKY_SERVE_KEY", "unit-test-secret")
        .env("INKY_KV4", "1")
        .env("INKY_KV8", "1")
        .output()
        .expect("run INKY_KV4=1 INKY_KV8=1");
    assert_eq!(out_conflict.status.code(), Some(2));
    assert!(out_conflict.stdout.is_empty());

    // 2e. INKY_KV_MODE=kv4 works cleanly, while invalid INKY_KV4/INKY_KV8 or conflicting INKY_KV_MODE + INKY_KV4/INKY_KV8
    //     are rejected with exit code 2 even when INKY_KV_MODE is set.
    let out_mode_kv4 = Command::new("bash")
        .arg(&script)
        .env_clear()
        .env("PATH", std::env::var("PATH").unwrap_or_default())
        .env("HOME", &sandbox.0)
        .env("INKY_BIN", &fake_inky)
        .env("INKY_MODEL", "/fake/model.gguf")
        .env("INKY_BIND", "127.0.0.1:18096")
        .env("INKY_SERVE_KEY", "unit-test-secret")
        .env("INKY_KV_MODE", "kv4")
        .output()
        .expect("run INKY_KV_MODE=kv4");
    assert!(out_mode_kv4.status.success(), "stderr: {}", String::from_utf8_lossy(&out_mode_kv4.stderr));
    let args_mode_kv4: Vec<String> = String::from_utf8_lossy(&out_mode_kv4.stdout).lines().map(str::to_owned).collect();
    assert!(args_mode_kv4.iter().any(|a| a == "--kv4"), "INKY_KV_MODE=kv4 must pass --kv4: {args_mode_kv4:?}");
    assert!(!args_mode_kv4.iter().any(|a| a == "--kv8"), "INKY_KV_MODE=kv4 must not pass --kv8: {args_mode_kv4:?}");

    for bad_envs in [
        vec![("INKY_KV_MODE", "kv8"), ("INKY_KV4", "1")],
        vec![("INKY_KV_MODE", "kv4"), ("INKY_KV8", "1")],
        vec![("INKY_KV_MODE", "fp16"), ("INKY_KV4", "1")],
        vec![("INKY_KV_MODE", "fp16"), ("INKY_KV8", "1")],
        vec![("INKY_KV_MODE", "kv4"), ("INKY_KV4", "bad")],
        vec![("INKY_KV_MODE", "kv8"), ("INKY_KV8", "bad")],
    ] {
        let mut cmd = Command::new("bash");
        cmd.arg(&script)
            .env_clear()
            .env("PATH", std::env::var("PATH").unwrap_or_default())
            .env("HOME", &sandbox.0)
            .env("INKY_BIN", &fake_inky)
            .env("INKY_MODEL", "/fake/model.gguf")
            .env("INKY_BIND", "127.0.0.1:18096")
            .env("INKY_SERVE_KEY", "unit-test-secret");
        for (k, v) in &bad_envs {
            cmd.env(k, v);
        }
        let out_bad = cmd.output().expect("run conflicting KV env");
        assert_eq!(out_bad.status.code(), Some(2), "expected exit 2 for {bad_envs:?}");
        assert!(out_bad.stdout.is_empty(), "inky must not be exec'd for {bad_envs:?}");
    }

    // 3. Opt-in via INKY_RECORD_CARDS=1: creates <repo>/logs/cards with mode 0700 and passes --record-dir.
    let out_optin = Command::new("bash")
        .arg(&script)
        .env_clear()
        .env("PATH", std::env::var("PATH").unwrap_or_default())
        .env("HOME", &sandbox.0)
        .env("INKY_BIN", &fake_inky)
        .env("INKY_MODEL", "/fake/model.gguf")
        .env("INKY_BIND", "127.0.0.1:18096")
        .env("INKY_SERVE_KEY", "unit-test-secret")
        .env("INKY_RECORD_CARDS", "1")
        .output()
        .expect("run INKY_RECORD_CARDS=1");
    assert!(out_optin.status.success(), "stderr: {}", String::from_utf8_lossy(&out_optin.stderr));
    let default_rec = sandbox.0.join("logs/cards");
    assert!(default_rec.is_dir());
    assert_eq!(fs::metadata(&default_rec).unwrap().permissions().mode() & 0o777, 0o700);
    let out_optin_str = String::from_utf8_lossy(&out_optin.stdout);
    assert!(out_optin_str.contains("--record-dir\n"), "expected --record-dir in {out_optin_str}");
    assert!(out_optin_str.contains(default_rec.to_str().unwrap()));

    // 4. Opt-in via explicit INKY_RECORD_DIR: creates custom dir with mode 0700.
    let custom_rec = sandbox.0.join("custom-records");
    let out_custom = Command::new("bash")
        .arg(&script)
        .env_clear()
        .env("PATH", std::env::var("PATH").unwrap_or_default())
        .env("HOME", &sandbox.0)
        .env("INKY_BIN", &fake_inky)
        .env("INKY_MODEL", "/fake/model.gguf")
        .env("INKY_BIND", "127.0.0.1:18096")
        .env("INKY_SERVE_KEY", "unit-test-secret")
        .env("INKY_RECORD_DIR", &custom_rec)
        .output()
        .expect("run INKY_RECORD_DIR");
    assert!(out_custom.status.success());
    assert_eq!(fs::metadata(&custom_rec).unwrap().permissions().mode() & 0o777, 0o700);

    // 5. Invalid INKY_RECORD_CARDS value fails with usage exit 2.
    let out_bad_flag = Command::new("bash")
        .arg(&script)
        .env_clear()
        .env("PATH", std::env::var("PATH").unwrap_or_default())
        .env("HOME", &sandbox.0)
        .env("INKY_BIN", &fake_inky)
        .env("INKY_MODEL", "/fake/model.gguf")
        .env("INKY_BIND", "127.0.0.1:18096")
        .env("INKY_SERVE_KEY", "unit-test-secret")
        .env("INKY_RECORD_CARDS", "yes")
        .output()
        .expect("run bad INKY_RECORD_CARDS");
    assert_eq!(out_bad_flag.status.code(), Some(2));

    // 6. Failing chmod is NOT masked: wrapper exits non-zero and never execs inky.
    let fake_bin_dir = sandbox.0.join("fake-bin");
    fs::create_dir_all(&fake_bin_dir).unwrap();
    let failing_chmod = fake_bin_dir.join("chmod");
    fs::write(&failing_chmod, "#!/usr/bin/env bash\necho 'injected chmod failure' >&2\nexit 1\n").unwrap();
    fs::set_permissions(&failing_chmod, fs::Permissions::from_mode(0o755)).unwrap();
    let path_with_bad_chmod = format!("{}:{}", fake_bin_dir.display(), std::env::var("PATH").unwrap_or_default());

    let out_chmod_fail = Command::new("bash")
        .arg(&script)
        .env_clear()
        .env("PATH", path_with_bad_chmod)
        .env("HOME", &sandbox.0)
        .env("INKY_BIN", &fake_inky)
        .env("INKY_MODEL", "/fake/model.gguf")
        .env("INKY_BIND", "127.0.0.1:18096")
        .env("INKY_SERVE_KEY", "unit-test-secret")
        .env("INKY_RECORD_DIR", sandbox.0.join("chmod-fail-dir"))
        .output()
        .expect("run failing chmod");
    assert!(!out_chmod_fail.status.success(), "failing chmod must abort startup");
    assert!(out_chmod_fail.stdout.is_empty(), "inky must not be exec'd when chmod fails");
}
