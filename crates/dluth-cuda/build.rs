//! Build-time work for the CUDA crate:
//! 1. compile the kernels to a cubin (GPU machine code for one architecture) with nvcc;
//! 2. generate Rust declarations for the CUDA driver API from NVIDIA's header.
//!
//! Both need the CUDA toolkit, which is why this crate is not a default workspace member.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The GPU architecture the kernels are compiled for: compute capability (major, minor).
/// The library reads the same pair back as `BUILT_FOR`, so the two cannot drift apart.
const BUILT_FOR: (u32, u32) = (12, 1);

fn main() {
    let cuda = env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".into());
    let out = PathBuf::from(env::var("OUT_DIR").expect("cargo sets OUT_DIR"));
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-changed=wrapper.h");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");

    let arch = format!("compute_{}{}a", BUILT_FOR.0, BUILT_FOR.1);
    let code = format!("sm_{}{}a", BUILT_FOR.0, BUILT_FOR.1);
    std::fs::write(
        out.join("built_for.rs"),
        format!(
            "/// The compute capability (major, minor) the embedded kernels were compiled for.\n\
             pub const BUILT_FOR: (u32, u32) = ({}, {});\n",
            BUILT_FOR.0, BUILT_FOR.1
        ),
    )
    .expect("write built_for.rs");

    // One image holds every kernel. nvcc makes one cubin per source file, so the sources are
    // pulled into a single file, in name order so the image does not depend on directory order.
    let mut sources: Vec<PathBuf> = std::fs::read_dir("kernels")
        .expect("read the kernels directory")
        .map(|entry| entry.expect("read a kernels directory entry").path())
        .filter(|path| path.extension().is_some_and(|e| e == "cu"))
        .collect();
    sources.sort();
    assert!(!sources.is_empty(), "no kernel sources in kernels/");
    let here = env::current_dir().expect("the crate directory");
    let all: String = sources.iter().map(|path| format!("#include \"{}\"\n", here.join(path).display())).collect();
    let all_path = out.join("all_kernels.cu");
    std::fs::write(&all_path, all).expect("write all_kernels.cu");

    let nvcc = format!("{cuda}/bin/nvcc");
    let status = Command::new(&nvcc)
        .args(["-cubin", "-O3", &format!("-arch={arch}"), &format!("-code={code}"), "-o"])
        .arg(out.join("kernels.cubin"))
        .arg(&all_path)
        .status()
        .unwrap_or_else(|e| panic!("could not run {nvcc}: {e}. Set CUDA_HOME to the CUDA toolkit directory."));
    assert!(status.success(), "nvcc failed to compile the kernels in kernels/ for {code}");

    let mut builder = bindgen::Builder::default().header("wrapper.h").clang_arg(format!("-I{cuda}/include"));
    // A machine with only the libclang runtime lacks clang's own freestanding headers
    // (stddef.h and friends). The C compiler's copies serve the same purpose.
    if let Ok(o) = Command::new("cc").arg("-print-file-name=include").output() {
        let dir = String::from_utf8_lossy(&o.stdout).trim().to_string();
        if Path::new(&dir).join("stddef.h").exists() {
            builder = builder.clang_arg(format!("-I{dir}"));
        }
    }
    builder
        // Only the calls the crate makes. Their argument types and the two enums they use
        // (result codes, device attributes) come along automatically.
        .allowlist_function(
            "cuInit|cuDeviceGet|cuDeviceGetCount|cuDeviceGetAttribute|cuDevicePrimaryCtxRetain\
             |cuDevicePrimaryCtxRelease_v2|cuCtxSetCurrent|cuCtxSynchronize|cuModuleLoadData|cuModuleUnload\
             |cuModuleGetFunction|cuFuncSetAttribute|cuMemAlloc_v2|cuMemFree_v2|cuMemGetInfo_v2|cuMemHostAlloc|cuMemFreeHost\
             |cuMemHostGetDevicePointer_v2|cuMemcpyHtoDAsync_v2|cuMemcpyDtoHAsync_v2\
             |cuMemcpyDtoDAsync_v2|cuLaunchKernel|cuGetErrorString\
             |cuStreamCreate|cuStreamDestroy_v2|cuStreamSynchronize|cuStreamBeginCapture_v2|cuStreamEndCapture\
             |cuGraphInstantiateWithFlags|cuGraphLaunch|cuGraphExecDestroy|cuGraphDestroy",
        )
        .allowlist_var("CU_MEMHOSTALLOC_DEVICEMAP")
        .allowlist_type("CUstream_flags_enum")
        // Enum values keep the names the vendor documentation uses (CUDA_SUCCESS, ...).
        .prepend_enum_name(false)
        .layout_tests(false)
        .generate_comments(false)
        .generate()
        .expect("bindgen could not generate CUDA driver bindings from cuda.h")
        .write_to_file(out.join("sys.rs"))
        .expect("write sys.rs");

    println!("cargo:rustc-link-search=native={cuda}/lib64");
    println!("cargo:rustc-link-lib=dylib=cuda");

    // Optional pure-Rust libibverbs RoCE v2 RDMA backend (enabled automatically when
    // `libibverbs-dev` is installed, e.g. on GB10 clusters and deploy/Dockerfile.gb10).
    println!("cargo::rustc-check-cfg=cfg(has_ibverbs)");
    println!("cargo:rerun-if-changed=rdma_shim.h");
    println!("cargo:rerun-if-changed=rdma_shim.c");
    if Path::new("/usr/include/infiniband/verbs.h").exists() {
        let obj = out.join("rdma_shim.o");
        let lib = out.join("libdluth_rdma_shim.a");
        let cc_status = Command::new("cc")
            .args(["-O2", "-fPIC", "-c", "rdma_shim.c", "-o"])
            .arg(&obj)
            .status()
            .expect("run cc on rdma_shim.c");
        assert!(cc_status.success(), "cc failed to compile rdma_shim.c");
        let ar_status = Command::new("ar").args(["rcs"]).arg(&lib).arg(&obj).status().expect("run ar on rdma_shim.o");
        assert!(ar_status.success(), "ar failed to archive libdluth_rdma_shim.a");

        let mut ibv_builder = bindgen::Builder::default().header("rdma_shim.h");
        if let Ok(o) = Command::new("cc").arg("-print-file-name=include").output() {
            let dir = String::from_utf8_lossy(&o.stdout).trim().to_string();
            if Path::new(&dir).join("stddef.h").exists() {
                ibv_builder = ibv_builder.clang_arg(format!("-I{dir}"));
            }
        }
        ibv_builder
            .allowlist_function(
                "ibv_get_device_list|ibv_free_device_list|ibv_get_device_name|ibv_open_device|ibv_close_device\
                 |ibv_alloc_pd|ibv_dealloc_pd|ibv_create_cq|ibv_destroy_cq|ibv_create_qp|ibv_destroy_qp\
                 |ibv_modify_qp|ibv_dereg_mr|ibv_query_gid\
                 |dluth_ibv_query_port|dluth_ibv_reg_mr|dluth_ibv_post_send|dluth_ibv_post_recv|dluth_ibv_poll_cq",
            )
            .allowlist_type(
                "ibv_context|ibv_device|ibv_pd|ibv_cq|ibv_qp|ibv_mr|ibv_gid|ibv_port_attr|ibv_qp_init_attr\
                 |ibv_qp_attr|ibv_qp_attr_mask|ibv_qp_state|ibv_qp_type|ibv_access_flags|ibv_send_wr|ibv_recv_wr\
                 |ibv_sge|ibv_wc|ibv_wc_status|ibv_wc_opcode|ibv_wr_opcode|ibv_send_flags|ibv_port_state|ibv_mtu",
            )
            .prepend_enum_name(false)
            .layout_tests(false)
            .generate_comments(false)
            .generate()
            .expect("bindgen could not generate libibverbs bindings from rdma_shim.h")
            .write_to_file(out.join("ibv_sys.rs"))
            .expect("write ibv_sys.rs");

        println!("cargo:rustc-cfg=has_ibverbs");
        println!("cargo:rustc-link-search=native={}", out.display());
        println!("cargo:rustc-link-lib=static=dluth_rdma_shim");
        println!("cargo:rustc-link-lib=dylib=ibverbs");
    }
}
