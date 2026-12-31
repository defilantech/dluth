//! Runs the built `dluth` binary and checks how it reports misuse: one line on stderr,
//! exit status 2, never a panic.

use std::process::{Command, Output};

fn dluth(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_dluth")).args(args).output().expect("run dluth")
}

/// Asserts a refusal: status 2, nothing on stdout, exactly one stderr line containing `needle`.
fn assert_refused(out: &Output, needle: &str) {
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "stderr: {stderr}");
    assert!(out.stdout.is_empty(), "stdout: {}", String::from_utf8_lossy(&out.stdout));
    assert_eq!(stderr.trim_end().lines().count(), 1, "stderr: {stderr}");
    assert!(stderr.contains(needle), "expected {needle:?} in: {stderr}");
    assert!(!stderr.contains("panicked"), "stderr: {stderr}");
}

#[test]
fn no_arguments_prints_usage() {
    assert_refused(&dluth(&[]), "usage: dluth generate");
}

#[test]
fn unknown_command_is_named() {
    assert_refused(&dluth(&["serve"]), "serve");
}

#[test]
fn unknown_flag_is_named() {
    assert_refused(&dluth(&["generate", "--model", "x", "--prompt", "hi", "--frobnicate"]), "--frobnicate");
}

#[test]
fn missing_required_flag_is_named() {
    assert_refused(&dluth(&["generate", "--prompt", "hi"]), "--model");
    assert_refused(&dluth(&["generate", "--model", "x"]), "--prompt");
}

#[test]
fn flag_without_a_value_is_named() {
    assert_refused(&dluth(&["generate", "--model"]), "--model");
}

#[test]
fn non_numeric_count_is_named() {
    assert_refused(&dluth(&["generate", "--model", "x", "--prompt", "hi", "--max-new", "many"]), "--max-new");
}

#[test]
fn model_directory_without_config_names_the_file() {
    let dir = std::env::temp_dir().join(format!("dluth-cli-empty-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let out = dluth(&["generate", "--model", dir.to_str().unwrap(), "--prompt", "hi"]);
    std::fs::remove_dir_all(&dir).unwrap();
    assert_refused(&out, "config.json");
}

#[test]
fn a_path_containing_a_newline_still_gives_one_line() {
    let out = dluth(&["generate", "--model", "no-such-dir\nsecond line", "--prompt", "hi"]);
    assert_refused(&out, "config.json");
}

#[test]
fn help_flag_prints_usage_and_succeeds() {
    for flag in ["--help", "-h"] {
        let out = dluth(&[flag]);
        assert_eq!(out.status.code(), Some(0));
        assert!(String::from_utf8_lossy(&out.stdout).starts_with("usage: dluth generate"));
    }
}

#[test]
fn version_flag_prints_the_version() {
    let commit = dluth_serve::cli::build_commit();
    assert!(!commit.is_empty() && commit != "unknown", "expected git commit in build_commit: {commit:?}");
    let expected = format!("dluth {} ({commit})", env!("CARGO_PKG_VERSION"));
    for flag in ["--version", "-V"] {
        let out = dluth(&[flag]);
        assert_eq!(out.status.code(), Some(0));
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), expected);
    }
}

fn tiny_model_dir() -> String {
    format!("{}/../../tests/fixtures/tiny-qwen3", env!("CARGO_MANIFEST_DIR"))
}

#[test]
fn generates_from_the_tiny_model_end_to_end() {
    let run =
        || dluth(&["generate", "--model", &tiny_model_dir(), "--prompt", "hi", "--max-new", "6", "--max-seq", "64"]);
    let out = run();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "stderr: {stderr}");
    // "hi" in the chat format is 5 chat tokens plus 22 single-byte tokens.
    assert!(stderr.contains("prompt: 27 tokens") && stderr.contains("generated: 6 tokens"), "stderr: {stderr}");
    assert!(out.stdout.ends_with(b"\n"));
    assert_eq!(run().stdout, out.stdout, "greedy generation must be repeatable");
}

#[test]
fn request_larger_than_the_cache_is_refused_before_generating() {
    let out =
        dluth(&["generate", "--model", &tiny_model_dir(), "--prompt", "hi", "--max-new", "40", "--max-seq", "64"]);
    assert_refused(&out, "exceeds the cache of 64");
}

#[test]
fn cache_larger_than_the_model_allows_is_refused() {
    let out = dluth(&["generate", "--model", &tiny_model_dir(), "--prompt", "hi", "--max-seq", "65"]);
    assert_refused(&out, "65");
}

fn tiny_inkling_dir() -> String {
    format!("{}/../../tests/fixtures/tiny-inkling", env!("CARGO_MANIFEST_DIR"))
}

#[test]
fn generates_from_the_tiny_inkling_model_end_to_end() {
    let run = |effort: &[&str]| {
        let dir = tiny_inkling_dir();
        let mut args = vec!["generate", "--model", &dir, "--prompt", "hi", "--max-new", "6", "--max-seq", "64"];
        args.extend_from_slice(effort);
        dluth(&args)
    };
    let out = run(&[]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "stderr: {stderr}");
    // The model kind is read from the directory. The prompt is a system message giving the
    // effort level (6 special tokens, "Thinking effort level: 0.9" and "hi" as single bytes).
    assert!(stderr.contains("prompt: 34 tokens") && stderr.contains("generated: 6 tokens"), "stderr: {stderr}");
    assert_eq!(run(&[]).stdout, out.stdout, "greedy generation must be repeatable");

    // A lower effort is a shorter number in the prompt, and a different prompt.
    let low = run(&["--effort", "none"]);
    let stderr = String::from_utf8_lossy(&low.stderr);
    assert_eq!(low.status.code(), Some(0), "stderr: {stderr}");
    assert!(stderr.contains("prompt: 32 tokens"), "stderr: {stderr}");
}

#[test]
fn an_unknown_effort_is_named() {
    let out = dluth(&["generate", "--model", &tiny_inkling_dir(), "--prompt", "hi", "--effort", "extreme"]);
    assert_refused(&out, "extreme");
}

#[test]
fn effort_is_refused_for_a_model_without_it() {
    let out = dluth(&["generate", "--model", &tiny_model_dir(), "--prompt", "hi", "--effort", "low"]);
    assert_refused(&out, "--effort");
}

fn tiny_qwen4_dir() -> String {
    format!("{}/../../tests/fixtures/tiny-qwen4", env!("CARGO_MANIFEST_DIR"))
}

#[test]
fn generates_from_the_tiny_qwen4_model_end_to_end() {
    let run =
        || dluth(&["generate", "--model", &tiny_qwen4_dir(), "--prompt", "hi", "--max-new", "6", "--max-seq", "128"]);
    let out = run();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "stderr: {stderr}");
    assert!(stderr.contains("prompt:") && stderr.contains("generated: 6 tokens"), "stderr: {stderr}");
    assert!(out.stdout.ends_with(b"\n"));
    assert_eq!(run().stdout, out.stdout, "greedy generation must be repeatable");
}

#[test]
fn qwen4_effort_selects_the_prompt() {
    let count = |effort: Option<&str>| {
        let dir = tiny_qwen4_dir();
        let mut args = vec!["generate", "--model", &dir, "--prompt", "hi", "--max-new", "1", "--max-seq", "128"];
        if let Some(level) = effort {
            args.extend_from_slice(&["--effort", level]);
        }
        let out = dluth(&args);
        let stderr = String::from_utf8_lossy(&out.stderr).to_string();
        assert_eq!(out.status.code(), Some(0), "stderr: {stderr}");
        stderr
            .split("prompt: ")
            .nth(1)
            .and_then(|rest| rest.split(' ').next())
            .and_then(|n| n.parse::<usize>().ok())
            .expect("a prompt token count")
    };
    // The effort line carries the level name, so "low" costs one byte fewer than "high".
    assert_eq!(count(Some("high")), count(None), "high is the default");
    assert_eq!(count(Some("low")) + 1, count(None), "the effort level reaches the prompt");
}

#[test]
fn serve_refuses_context_above_qwen4_limit() {
    let out = dluth(&["serve", "--model", &tiny_qwen4_dir(), "--context", "129"]);
    assert_refused(&out, "128");
}

#[test]
fn an_unknown_model_type_is_named() {
    let dir = std::env::temp_dir().join(format!("dluth-cli-kind-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), r#"{"model_type": "llama"}"#).unwrap();
    let out = dluth(&["generate", "--model", dir.to_str().unwrap(), "--prompt", "hi"]);
    std::fs::remove_dir_all(&dir).unwrap();
    assert_refused(&out, "llama");
}

fn tiny_qwen4_multimodal_dir() -> String {
    format!("{}/../../tests/fixtures/tiny-qwen4-multimodal", env!("CARGO_MANIFEST_DIR"))
}

fn write_test_bmp(path: &std::path::Path, width: u32, height: u32, seed: u8) {
    let row_stride = (width * 3).div_ceil(4) * 4;
    let pixel_bytes = row_stride * height;
    let file_size = 54 + pixel_bytes;
    let mut buf = Vec::with_capacity(file_size as usize);
    buf.extend_from_slice(b"BM");
    buf.extend_from_slice(&file_size.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&54u32.to_le_bytes());
    buf.extend_from_slice(&40u32.to_le_bytes());
    buf.extend_from_slice(&(width as i32).to_le_bytes());
    buf.extend_from_slice(&(height as i32).to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&24u16.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&pixel_bytes.to_le_bytes());
    buf.extend_from_slice(&[0u8; 16]);
    for y in 0..height {
        for x in 0..width {
            buf.push(seed.wrapping_add((x * 13) as u8));
            buf.push(seed.wrapping_add((y * 17) as u8));
            buf.push(seed.wrapping_add(((x + y) * 7) as u8));
        }
        buf.resize(buf.len() + (row_stride - width * 3) as usize, 0);
    }
    std::fs::write(path, &buf).unwrap();
}

#[test]
fn generates_from_the_tiny_qwen4_multimodal_model_with_image() {
    let img_path = std::env::temp_dir().join(format!("dluth-cli-mm-{}.bmp", std::process::id()));
    write_test_bmp(&img_path, 16, 16, 42);

    let text_only = dluth(&[
        "generate",
        "--model",
        &tiny_qwen4_multimodal_dir(),
        "--prompt",
        "hi",
        "--max-new",
        "4",
        "--max-seq",
        "128",
    ]);
    let with_img = || {
        dluth(&[
            "generate",
            "--model",
            &tiny_qwen4_multimodal_dir(),
            "--image",
            img_path.to_str().unwrap(),
            "--max-image-pixels",
            "256",
            "--prompt",
            "hi",
            "--max-new",
            "4",
            "--max-seq",
            "128",
        ])
    };
    let out = with_img();
    let out2 = with_img();
    let _ = std::fs::remove_file(&img_path);

    let stderr_img = String::from_utf8_lossy(&out.stderr);
    let stderr_txt = String::from_utf8_lossy(&text_only.stderr);
    assert_eq!(out.status.code(), Some(0), "stderr: {stderr_img}");
    assert_eq!(text_only.status.code(), Some(0), "stderr: {stderr_txt}");
    assert!(stderr_img.contains("generated: 4 tokens"), "stderr: {stderr_img}");
    // 16x16 image with patch=4, merge=2 -> 4 visual tokens + vision_start + vision_end = +6 prompt tokens.
    let parse_prompt = |s: &str| {
        s.split("prompt: ")
            .nth(1)
            .and_then(|r| r.split(' ').next())
            .and_then(|n| n.parse::<usize>().ok())
            .expect("prompt token count")
    };
    assert_eq!(parse_prompt(&stderr_img), parse_prompt(&stderr_txt) + 6);
    assert_eq!(out2.stdout, out.stdout, "multimodal greedy generation must be repeatable");
}

#[test]
fn image_flag_is_refused_for_models_without_vision() {
    let img_path = std::env::temp_dir().join(format!("dluth-cli-refuse-{}.bmp", std::process::id()));
    write_test_bmp(&img_path, 8, 8, 1);
    let p = img_path.to_str().unwrap();

    assert_refused(&dluth(&["generate", "--model", &tiny_model_dir(), "--image", p, "--prompt", "hi"]), "--image");
    assert_refused(&dluth(&["generate", "--model", &tiny_inkling_dir(), "--image", p, "--prompt", "hi"]), "--image");
    assert_refused(
        &dluth(&["generate", "--model", &tiny_qwen4_dir(), "--image", p, "--prompt", "hi"]),
        "vision encoder",
    );
    assert_refused(
        &dluth(&["generate", "--model", &tiny_qwen4_multimodal_dir(), "--max-image-pixels", "256", "--prompt", "hi"]),
        "--max-image-pixels",
    );
    let _ = std::fs::remove_file(&img_path);
}

#[test]
fn generates_from_the_tiny_qwen4_multimodal_model_with_video_frame_dir() {
    let frame_dir = std::env::temp_dir().join(format!("dluth-cli-video-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&frame_dir);
    std::fs::create_dir_all(&frame_dir).unwrap();
    for i in 0..4u8 {
        write_test_bmp(&frame_dir.join(format!("frame_{i:03}.bmp")), 8, 8, 20 + i * 30);
    }

    let text_only = dluth(&[
        "generate",
        "--model",
        &tiny_qwen4_multimodal_dir(),
        "--prompt",
        "hi",
        "--max-new",
        "4",
        "--max-seq",
        "128",
    ]);
    let with_video = || {
        dluth(&[
            "generate",
            "--model",
            &tiny_qwen4_multimodal_dir(),
            "--video",
            frame_dir.to_str().unwrap(),
            "--max-video-frames",
            "4",
            "--prompt",
            "hi",
            "--max-new",
            "4",
            "--max-seq",
            "128",
        ])
    };
    let out = with_video();
    let out2 = with_video();
    let _ = std::fs::remove_dir_all(&frame_dir);

    let stderr_vid = String::from_utf8_lossy(&out.stderr);
    let stderr_txt = String::from_utf8_lossy(&text_only.stderr);
    assert_eq!(out.status.code(), Some(0), "stderr: {stderr_vid}");
    assert_eq!(text_only.status.code(), Some(0), "stderr: {stderr_txt}");
    assert!(stderr_vid.contains("generated: 4 tokens"), "stderr: {stderr_vid}");
    let parse_prompt = |s: &str| {
        s.split("prompt: ")
            .nth(1)
            .and_then(|r| r.split(' ').next())
            .and_then(|n| n.parse::<usize>().ok())
            .expect("prompt token count")
    };
    assert!(
        parse_prompt(&stderr_vid) > parse_prompt(&stderr_txt),
        "video prompt must add timestamped visual tokens: {stderr_vid} vs {stderr_txt}"
    );
    assert_eq!(out2.stdout, out.stdout, "video greedy generation must be repeatable");
}

#[test]
fn video_flag_is_refused_for_models_without_vision() {
    let frame_dir = std::env::temp_dir().join(format!("dluth-cli-vrefuse-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&frame_dir);
    std::fs::create_dir_all(&frame_dir).unwrap();
    write_test_bmp(&frame_dir.join("000.bmp"), 8, 8, 1);
    let p = frame_dir.to_str().unwrap();

    assert_refused(&dluth(&["generate", "--model", &tiny_model_dir(), "--video", p, "--prompt", "hi"]), "--video");
    assert_refused(&dluth(&["generate", "--model", &tiny_inkling_dir(), "--video", p, "--prompt", "hi"]), "--video");
    assert_refused(
        &dluth(&["generate", "--model", &tiny_qwen4_dir(), "--video", p, "--prompt", "hi"]),
        "vision encoder",
    );
    assert_refused(
        &dluth(&["generate", "--model", &tiny_qwen4_multimodal_dir(), "--max-video-frames", "4", "--prompt", "hi"]),
        "--max-video-frames",
    );
    let _ = std::fs::remove_dir_all(&frame_dir);
}

#[test]
fn generates_from_the_tiny_deepseek_v41_model_end_to_end() {
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-deepseek-v41")
        .to_str()
        .unwrap()
        .to_string();
    let out =
        dluth(&["generate", "--model", &dir, "--prompt", "hi", "--effort", "off", "--max-new", "4", "--max-seq", "64"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "stderr: {stderr}");
    assert!(stderr.contains("generated: 4 tokens"), "stderr: {stderr}");
}

#[test]
fn generates_from_the_tiny_muse_glimmer_model_end_to_end() {
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-muse-glimmer")
        .to_str()
        .unwrap()
        .to_string();
    let out = dluth(&[
        "generate",
        "--model",
        &dir,
        "--prompt",
        "hi",
        "--effort",
        "low",
        "--max-new",
        "4",
        "--max-seq",
        "1024",
    ]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "stderr: {stderr}");
    assert!(stderr.contains("generated: 4 tokens"), "stderr: {stderr}");
}

#[test]
fn generates_from_the_tiny_nemochonk_model_end_to_end() {
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-nemochonk")
        .to_str()
        .unwrap()
        .to_string();
    let run = || {
        dluth(&["generate", "--model", &dir, "--prompt", "hi", "--effort", "low", "--max-new", "4", "--max-seq", "64"])
    };
    let out = run();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "stderr: {stderr}");
    assert!(stderr.contains("generated: 4 tokens"), "stderr: {stderr}");
    assert_eq!(run().stdout, out.stdout, "greedy generation must be repeatable");
}

#[test]
fn generates_from_the_tiny_nemochonk_multimodal_model_with_image() {
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-nemochonk")
        .to_str()
        .unwrap()
        .to_string();
    let img_path = std::env::temp_dir().join(format!("dluth-cli-nemochonk-img-{}.bmp", std::process::id()));
    write_test_bmp(&img_path, 16, 16, 1);
    let img_s = img_path.to_str().unwrap();

    let out_txt =
        dluth(&["generate", "--model", &dir, "--prompt", "hi", "--effort", "low", "--max-new", "4", "--max-seq", "64"]);
    let out_img = dluth(&[
        "generate",
        "--model",
        &dir,
        "--image",
        img_s,
        "--prompt",
        "hi",
        "--effort",
        "low",
        "--max-new",
        "4",
        "--max-seq",
        "64",
    ]);
    let _ = std::fs::remove_file(&img_path);

    let stderr_txt = String::from_utf8_lossy(&out_txt.stderr);
    let stderr_img = String::from_utf8_lossy(&out_img.stderr);
    assert_eq!(out_img.status.code(), Some(0), "stderr: {stderr_img}");
    assert!(stderr_img.contains("generated: 4 tokens"), "stderr: {stderr_img}");
    let parse_prompt = |s: &str| -> usize {
        s.split("prompt: ").nth(1).and_then(|rest| rest.split(' ').next()).and_then(|n| n.parse().ok()).unwrap_or(0)
    };
    assert!(
        parse_prompt(&stderr_img) > parse_prompt(&stderr_txt),
        "image prompt must add visual tokens: {stderr_img} vs {stderr_txt}"
    );
}

#[test]
fn generates_from_the_tiny_ling3_model_end_to_end() {
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-ling3")
        .to_str()
        .unwrap()
        .to_string();
    let run = || {
        dluth(&["generate", "--model", &dir, "--prompt", "hi", "--effort", "low", "--max-new", "4", "--max-seq", "64"])
    };
    let out = run();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "stderr: {stderr}");
    assert!(stderr.contains("generated: 4 tokens"), "stderr: {stderr}");
    assert_eq!(run().stdout, out.stdout, "greedy generation must be repeatable");
}
