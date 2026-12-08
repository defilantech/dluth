//! Captures the git commit SHA at build time for `--version` output.
//!
//! Container builds exclude `.git/` via `.dockerignore` and pass `DLUTH_GIT_SHA` instead.
//! Local builds fall back to `git rev-parse --short=12 HEAD`, and finally `"unknown"`.

use std::path::Path;
use std::process::Command;

fn sanitize(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let clean: String = trimmed.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '-').take(12).collect();
    if clean.is_empty() {
        None
    } else {
        Some(clean)
    }
}

fn watch_git_head() {
    let git_dir = Path::new("../../.git");
    let head = git_dir.join("HEAD");
    if !head.is_file() {
        return;
    }
    println!("cargo:rerun-if-changed={}", head.display());
    if let Ok(contents) = std::fs::read_to_string(&head) {
        if let Some(ref_path) = contents.trim().strip_prefix("ref: ") {
            let target = git_dir.join(ref_path.trim());
            if target.exists() {
                println!("cargo:rerun-if-changed={}", target.display());
            }
        }
    }
}

fn main() {
    println!("cargo:rerun-if-env-changed=DLUTH_GIT_SHA");
    watch_git_head();

    let commit = std::env::var("DLUTH_GIT_SHA")
        .ok()
        .and_then(|v| sanitize(&v))
        .or_else(|| {
            Command::new("git")
                .args(["rev-parse", "--short=12", "HEAD"])
                .output()
                .ok()
                .filter(|o| o.status.success())
                .and_then(|o| sanitize(&String::from_utf8_lossy(&o.stdout)))
        })
        .unwrap_or_else(|| "unknown".into());

    println!("cargo:rustc-env=DLUTH_BUILD_COMMIT={commit}");
}
