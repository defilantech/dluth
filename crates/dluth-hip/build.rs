//! Build-time work for the HIP backend crate:
//! 1. compile the kernels ahead of time to a raw AMDGPU ELF code object (HSACO) for one GPU
//!    architecture with `hipcc --genco` and `clang-offload-bundler --unbundle`;
//! 2. generate Rust declarations for the HIP runtime API from AMD's header.
//!
//! Both need the ROCm toolkit, which is why this crate is not a default workspace member.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The AMD GPU architecture the kernels are compiled for: Strix Halo (RDNA 3.5).
/// The library reads the same string back as `BUILT_FOR`, so the two cannot drift apart.
const BUILT_FOR: &str = "gfx1151";

fn main() {
    let rocm = env::var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".into());
    let out = PathBuf::from(env::var("OUT_DIR").expect("cargo sets OUT_DIR"));
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-changed=wrapper.h");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");

    std::fs::write(
        out.join("built_for.rs"),
        format!(
            "/// The AMD GCN/RDNA architecture the embedded kernels were compiled for.\n\
             pub const BUILT_FOR: &str = \"{BUILT_FOR}\";\n"
        ),
    )
    .expect("write built_for.rs");

    // One code object holds every kernel, included in name order so the image does not depend
    // on directory traversal order.
    let mut sources: Vec<PathBuf> = std::fs::read_dir("kernels")
        .expect("read the kernels directory")
        .map(|entry| entry.expect("read a kernels directory entry").path())
        .filter(|path| {
            path.extension().is_some_and(|e| e == "hip")
                && !path.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with('.'))
        })
        .collect();
    sources.sort();
    assert!(!sources.is_empty(), "no kernel sources in kernels/");
    let here = env::current_dir().expect("the crate directory");
    let mut all = String::from("#include <hip/hip_runtime.h>\n");
    for path in &sources {
        all.push_str(&format!("#include \"{}\"\n", here.join(path).display()));
    }
    let all_path = out.join("all_kernels.hip");
    std::fs::write(&all_path, all).expect("write all_kernels.hip");

    let bundle_path = out.join("kernels.bundle");
    let hsaco_path = out.join("kernels.hsaco");
    let hipcc = format!("{rocm}/bin/hipcc");
    let status = Command::new(&hipcc)
        .args(["--genco", &format!("--offload-arch={BUILT_FOR}"), "-O3", "-o"])
        .arg(&bundle_path)
        .arg(&all_path)
        .status()
        .unwrap_or_else(|e| panic!("could not run {hipcc}: {e}. Set ROCM_PATH to the ROCm toolkit directory."));
    assert!(status.success(), "hipcc failed to compile the kernels in kernels/ for {BUILT_FOR}");

    // `hipcc --genco` emits a clang offload bundle; unbundle the single target into a plain
    // AMDGPU ELF code object so `image.rs` can validate every ELF extent before `hipModuleLoadData`.
    let bundler = format!("{rocm}/lib/llvm/bin/clang-offload-bundler");
    let unbundle = Command::new(&bundler)
        .args([
            "--type=o",
            &format!("--targets=hipv4-amdgcn-amd-amdhsa--{BUILT_FOR}"),
            &format!("--input={}", bundle_path.display()),
            &format!("--output={}", hsaco_path.display()),
            "--unbundle",
        ])
        .status()
        .unwrap_or_else(|e| panic!("could not run {bundler}: {e}."));
    assert!(unbundle.success(), "clang-offload-bundler failed to extract {BUILT_FOR} ELF");

    let mut builder = bindgen::Builder::default()
        .header("wrapper.h")
        .clang_arg("-D__HIP_PLATFORM_AMD__")
        .clang_arg(format!("-I{rocm}/include"));
    if let Ok(o) = Command::new("cc").arg("-print-file-name=include").output() {
        let dir = String::from_utf8_lossy(&o.stdout).trim().to_string();
        if Path::new(&dir).join("stddef.h").exists() {
            builder = builder.clang_arg(format!("-I{dir}"));
        }
    }
    builder
        .allowlist_function(
            "hipInit|hipGetDeviceCount|hipDeviceGet|hipGetDevicePropertiesR0600|hipSetDevice\
             |hipStreamCreateWithFlags|hipStreamDestroy|hipStreamSynchronize\
             |hipMalloc|hipFree|hipMemGetInfo|hipHostMalloc|hipHostFree|hipHostGetDevicePointer\
             |hipMemcpyHtoDAsync|hipMemcpyDtoHAsync|hipMemcpyDtoDAsync|hipMemsetAsync\
             |hipModuleLoadData|hipModuleUnload|hipModuleGetFunction|hipModuleLaunchKernel\
             |hipGetErrorString\
             |hipStreamBeginCapture|hipStreamEndCapture|hipGraphInstantiateWithFlags\
             |hipGraphLaunch|hipGraphExecDestroy|hipGraphDestroy",
        )
        .allowlist_var("hipStreamNonBlocking|hipHostMallocMapped")
        .allowlist_type(
            "hipError_t|hipDevice_t|hipDeviceProp_tR0600|hipStream_t|hipModule_t\
             |hipFunction_t|hipGraph_t|hipGraphExec_t|hipStreamCaptureMode",
        )
        .prepend_enum_name(false)
        .layout_tests(false)
        .generate_comments(false)
        .generate()
        .expect("bindgen could not generate HIP runtime bindings from hip_runtime_api.h")
        .write_to_file(out.join("sys.rs"))
        .expect("write sys.rs");

    println!("cargo:rustc-link-search=native={rocm}/lib");
    println!("cargo:rustc-link-lib=dylib=amdhip64");
}
