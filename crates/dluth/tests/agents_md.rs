//! AGENTS.md is the file an agent reads first; a stale reference there sends it
//! down a dead end. This test keeps the file honest: every repo path and link
//! resolves, every `-p <crate>` names a workspace member, the toolchain and MSRV
//! claims match their manifests, every gate command in `ci.yml` is quoted, and
//! every required check is named.

use std::path::{Path, PathBuf};

const AGENTS: &str = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../AGENTS.md"));

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn read(rel: &str) -> String {
    std::fs::read_to_string(repo_root().join(rel)).unwrap_or_else(|e| panic!("read {rel}: {e}"))
}

/// The contents of every code span, in order. Commands and paths in AGENTS.md are
/// written as single-backtick spans.
fn spans(doc: &str) -> Vec<&str> {
    doc.split('`').skip(1).step_by(2).collect()
}

const TOP_LEVEL: &[&str] = &["crates", "docs", "tools", "tests", "deploy", ".github"];

const ROOT_FILES: &[&str] = &[
    "Cargo.toml",
    "Cargo.lock",
    "rust-toolchain.toml",
    "rustfmt.toml",
    "README.md",
    "AGENTS.md",
    "LICENSE",
    ".gitignore",
    ".dockerignore",
];

fn is_repo_path(token: &str) -> bool {
    if token.contains('<') || token.starts_with("http") {
        return false;
    }
    let first = token.split('/').next().unwrap_or(token);
    TOP_LEVEL.contains(&first) || ROOT_FILES.contains(&token)
}

/// Paths that are build output or generated, so they may not exist on a fresh
/// clone or in CI.
fn is_generated(token: &str) -> bool {
    let token = token.trim_start_matches("./");
    token == "target"
        || token.starts_with("target/")
        || token == ".claude"
        || token.starts_with(".claude/")
        || token == ".venv"
        || token.starts_with(".venv/")
        || token.contains("/.venv")
        || token.ends_with(".cubin")
        || token.ends_with(".hsaco")
}

fn strip_line_suffix(token: &str) -> &str {
    if let Some((path, rest)) = token.rsplit_once(':') {
        if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit() || c == '-' || c == ',') {
            return path;
        }
    }
    token
}

fn path_exists(root: &Path, token: &str) -> bool {
    let token = strip_line_suffix(token);
    if let Some((head, _)) = token.split_once('*') {
        let head = head.trim_end_matches('/');
        return head.is_empty() || root.join(head).exists();
    }
    root.join(token).exists()
}

#[test]
fn repo_paths_resolve() {
    let root = repo_root();
    let mut failures = Vec::new();
    for span in spans(AGENTS) {
        let token = span.trim().trim_end_matches([',', '.']);
        // Only a token whose first segment is a real top-level entry is a repo
        // path; commands, labels, ports and versions are not.
        if !is_repo_path(token) || is_generated(token) {
            continue;
        }
        if !path_exists(&root, token) {
            failures.push(token.to_string());
        }
    }
    assert!(failures.is_empty(), "AGENTS.md references missing paths: {failures:?}");
}

#[test]
fn markdown_links_resolve() {
    let root = repo_root();
    let mut rest = AGENTS;
    let mut failures = Vec::new();
    while let Some(open) = rest.find("](") {
        rest = &rest[open + 2..];
        let Some(end) = rest.find(')') else { break };
        let target = &rest[..end];
        rest = &rest[end + 1..];
        if target.is_empty() || target.starts_with("http") || target.starts_with('#') {
            continue;
        }
        let path = target.split('#').next().unwrap_or(target);
        if !root.join(path).exists() {
            failures.push(target.to_string());
        }
    }
    assert!(failures.is_empty(), "AGENTS.md links do not resolve: {failures:?}");
}

fn workspace_members(manifest: &str) -> Vec<String> {
    let mut members = Vec::new();
    let mut inside = false;
    for line in manifest.lines() {
        let line = line.trim();
        if line.starts_with("members = [") {
            inside = true;
        }
        if inside {
            if let Some(start) = line.find('"') {
                if let Some(len) = line[start + 1..].find('"') {
                    let path = &line[start + 1..start + 1 + len];
                    if let Some(name) = path.rsplit('/').next() {
                        members.push(name.to_string());
                    }
                }
            }
            if line.contains(']') {
                inside = false;
            }
        }
    }
    members
}

#[test]
fn cargo_package_flags_name_workspace_members() {
    let members = workspace_members(&read("Cargo.toml"));
    let mut failures = Vec::new();
    for span in spans(AGENTS) {
        if !span.contains("cargo ") {
            continue;
        }
        let mut words = span.split_whitespace();
        while let Some(word) = words.next() {
            if word != "-p" {
                continue;
            }
            let Some(name) = words.next() else { continue };
            if name.contains('<') {
                continue;
            }
            let name = name.trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '_');
            if name.is_empty() {
                continue;
            }
            if !members.iter().any(|m| m == name) {
                failures.push(name.to_string());
            }
        }
    }
    assert!(failures.is_empty(), "AGENTS.md names crates that are not workspace members: {failures:?}");
}

fn value_of(text: &str, key: &str) -> Option<String> {
    for line in text.lines() {
        let line = line.trim();
        let Some(rest) = line.strip_prefix(key) else { continue };
        let Some(rest) = rest.trim_start().strip_prefix('=') else { continue };
        let rest = rest.trim();
        let Some(rest) = rest.strip_prefix('"') else { continue };
        if let Some(end) = rest.find('"') {
            return Some(rest[..end].to_string());
        }
    }
    None
}

#[test]
fn toolchain_and_msrv_claims_match_the_manifests() {
    let toolchain = value_of(&read("rust-toolchain.toml"), "channel").expect("channel in rust-toolchain.toml");
    let msrv = value_of(&read("Cargo.toml"), "rust-version").expect("rust-version in Cargo.toml");
    for version in [toolchain, msrv] {
        let claim = format!("`{version}`");
        assert!(AGENTS.contains(claim.as_str()), "AGENTS.md does not claim {claim}");
    }
}

#[test]
fn ci_commands_are_quoted() {
    let ci = read(".github/workflows/ci.yml");
    let mut checked = Vec::new();
    let mut failures = Vec::new();
    for line in ci.lines() {
        let Some(command) = line.trim().strip_prefix("- run: ") else { continue };
        let command = command.trim();
        if !(command.starts_with("cargo ") || command.starts_with("bash tools/")) {
            continue;
        }
        checked.push(command.to_string());
        if !AGENTS.contains(command) {
            failures.push(command.to_string());
        }
    }
    assert!(!checked.is_empty(), "no cargo or bash tools/ commands found in ci.yml");
    assert!(failures.is_empty(), "AGENTS.md does not quote CI commands: {failures:?}");
}

#[test]
fn required_check_names_are_named() {
    let rules = read(".github/rulesets/main.json");
    let mut checked = Vec::new();
    for line in rules.lines() {
        let Some(rest) = line.trim().strip_prefix("\"context\":") else { continue };
        let Some(rest) = rest.trim().strip_prefix('"') else { continue };
        let Some(end) = rest.find('"') else { continue };
        let name = &rest[..end];
        checked.push(name.to_string());
        assert!(AGENTS.contains(name), "AGENTS.md does not name required check {name:?}");
    }
    assert!(!checked.is_empty(), "no required check contexts found in the ruleset");
}
