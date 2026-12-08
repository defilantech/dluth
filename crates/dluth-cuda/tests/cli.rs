//! Checks `dluth-cuda` command-line flags that do not need a GPU.

use std::process::Command;

#[test]
fn version_and_help_print_and_succeed() {
    let commit = dluth_serve::cli::build_commit();
    assert!(!commit.is_empty());
    let expected = format!("dluth-cuda {} ({commit})", env!("CARGO_PKG_VERSION"));
    for flag in ["--version", "-V"] {
        let out = Command::new(env!("CARGO_BIN_EXE_dluth-cuda")).arg(flag).output().expect("run dluth-cuda");
        assert_eq!(out.status.code(), Some(0), "stderr: {}", String::from_utf8_lossy(&out.stderr));
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), expected);
    }
    let help = Command::new(env!("CARGO_BIN_EXE_dluth-cuda")).arg("--help").output().expect("run dluth-cuda");
    assert_eq!(help.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&help.stdout).starts_with("usage: dluth-cuda serve"));
}
