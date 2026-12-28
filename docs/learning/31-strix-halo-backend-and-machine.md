# 31. Strix Halo: choosing HIP and measuring the machine

The second GPU target in Dlúth is an AMD Strix Halo (Ryzen AI Max+ 395 with Radeon 8060S Graphics,
`gfx1151`, RDNA 3.5, 40 CUs, 128 GiB unified LPDDR5X). Before writing model kernels, two questions had
to be settled by measurement: which programming model to build on (HIP or Vulkan compute), and what
bandwidth and launch ceiling the machine actually delivers.

## Choosing between HIP and Vulkan compute

We compiled and timed the same `B = 1` matrix-vector kernel on five real model shapes (256 threads per
workgroup, 8 Wave32s per group, one Wave32 per output row, 16-byte coalesced loads, wave reduction,
verified against the CPU reference within `1e-3`, median of 25 runs after 5 warmups) through both:

- **HIP** (ROCm 7.2.4, `hipcc --genco --offload-arch=gfx1151 -O3`, unbundled to a raw AMDGPU ELF
  `.hsaco`, loaded via `hipModuleLoadData` and launched via `hipModuleLaunchKernel`).
- **Vulkan compute** (Mesa RADV 25.2.8, GLSL compiled to SPIR-V with `glslangValidator -V --target-env
  vulkan1.3`, `requiredSubgroupSize = 32`, `vkCreateComputePipelines` and `vkCmdDispatch`).

| Shape | HIP AOT (`.hsaco`) F32 | Vulkan RADV (`.spv`) F32 | HIP AOT (`.hsaco`) BF16 | Vulkan RADV (`.spv`) BF16 |
|---|---:|---:|---:|---:|
| `4096 x 4096` | `0.450 ms` (`149.2 GB/s`) | `0.465 ms` (`144.4 GB/s`) | `0.074 ms` (`455.6 GB/s`, MALL) | `0.084 ms` (`400.0 GB/s`, MALL) |
| `12288 x 3072` | `0.873 ms` (`173.0 GB/s`) | `0.937 ms` (`161.1 GB/s`) | `0.360 ms` (`210.0 GB/s`) | `0.380 ms` (`199.1 GB/s`) |
| `3072 x 12288` | `0.920 ms` (`164.2 GB/s`) | `1.006 ms` (`150.2 GB/s`) | `0.487 ms` (`155.1 GB/s`) | `0.517 ms` (`146.3 GB/s`) |
| `4096 x 12288` | `1.159 ms` (`173.7 GB/s`) | `1.320 ms` (`152.6 GB/s`) | `0.637 ms` (`158.0 GB/s`) | `0.654 ms` (`154.1 GB/s`) |
| `16384 x 4096` | `1.489 ms` (`180.3 GB/s`) | `1.530 ms` (`175.5 GB/s`) | `0.781 ms` (`171.9 GB/s`) | `0.808 ms` (`166.2 GB/s`) |

**Decision: HIP (`crates/dluth-hip/`, AOT `.hsaco` for `gfx1151`).**

1. **Speed and ISA access.** HIP won every shape by 3% to 14%, and gives direct access to `gfx1151`
   Wave32 intrinsics, explicit LDS, `__bf16`, RDNA 3.5 WMMA instructions, and `hipGraph` capture/replay.
2. **True ahead-of-time compilation (no JIT).** `hipcc --genco --offload-arch=gfx1151` followed by
   `clang-offload-bundler --unbundle` produces a raw 64-bit little-endian AMDGPU HSA ELF (`.hsaco`,
   `EM_AMDGPU = 224`, `ELFOSABI_AMDGPU_HSA = 64`), loaded directly with zero runtime compilation.
   Vulkan compiles GLSL to SPIR-V, which RADV then JIT-compiles to `gfx1151` machine code inside
   `vkCreateComputePipelines`.
3. **Contiguous 128 GiB memory.** `hipMalloc` draws from one 128 GiB allocatable pool and handles 16 GB+
   contiguous allocations directly. Vulkan RADV caps `maxStorageBufferRange` and
   `maxMemoryAllocationSize` at `4.00 GiB` (`0xfffffffc`), splits memory across two heaps (`43.33 GiB`
   and `86.67 GiB`), and Mesa RADV 25.2.8 does not expose `VK_KHR_shader_bfloat16`.
4. **Bindings and image footprint.** Generating our own `bindgen` bindings against
   `hip/hip_runtime_api.h` (`-D__HIP_PLATFORM_AMD__`) takes ~25 allowlisted functions that map nearly
   one-to-one onto `crates/dluth-cuda/`. A runtime container image needs `/dev/kfd`, `/dev/dri/renderD128`,
   and ~31 MB of ROCm runtime libraries (`libamdhip64.so.7` and `libhsa-runtime64.so.1`; `libamd_comgr.so`
   is not linked when loading precompiled `.hsaco`).

## Measuring the machine

Repeating the probes from `docs/learning/17-measuring-the-machine.md` (`crates/dluth-hip/kernels/probe.hip`
and `crates/dluth-hip/examples/probe.rs`) on an idle 128 GiB Strix Halo (`gfx1151`, ROCm 7.2.4, Linux 7.0),
checking every sum against the exact 64-bit `pattern_sum(n)`, medians of five runs:

| Measurement | Strix Halo (`gfx1151`) | GB10 reference |
|---|---:|---:|
| GPU summing 16 GB, 4-byte reads (`4,096 x 1,024`) | `230.5 GB/s` | `222 GB/s` |
| GPU summing 16 GB, 16-byte reads (`4,096 x 1,024`) | `232.6 GB/s` | `240 GB/s` |
| GPU summing 4 GB, 16-byte reads (`16,384 x 256`) | `235.0 GB/s` | `250 GB/s` |
| GPU summing 1 GB, 16-byte reads (`4,096 x 1,024`) | `236.8 GB/s` | - |
| CPU summing 4 GB (1 / 8 / 16 / 32 threads) | `30.7` / `98.4` / `118.6` / `117.6 GB/s` | `100 GB/s` (20 cores) |
| GPU (16-byte, 16 GB) + 16 CPU threads simultaneously | `199.9 + 39.2 = 239.1 GB/s` | `168 + 59 = 227 GB/s` |
| One kernel launch, not waiting (`10,000` launches) | `1.73 us` | `2.1 us` |
| One kernel launch, waiting each time (`2,000` launches) | `7.03 us` | `4.8 us` |
| Copy host to device, 2 GB (pageable / pinned) | `80.3` / `84.0 GB/s` | `59 GB/s` |
| Copy device to host, 2 GB (pageable) | `81.4 GB/s` | - |

Four conclusions follow:

- **Sustained memory bandwidth is `232.6` to `235.0 GB/s`**, about 91% to 92% of the 256 GB/s LPDDR5X
  bus peak, with less than `2 GB/s` spread across runs.
- **CPU and GPU share one bus.** Running 4 to 32 CPU reader threads alongside the GPU pulls GPU
  bandwidth down from `233 GB/s` to `200 GB/s` while the combined total stays near `231` to `239 GB/s`.
- **Launching a kernel is cheap.** Async launch overhead is `1.73 us`, slightly faster than the GB10.
- **Model ceilings:**
  - **Inkling 2 Mini** (`~5.3 GB` read per token): **`43.9` to `44.3` tokens/s**.
  - **NemoChonk-Nano-95B-A7B-Preview** (`~6.7B` active parameters, `~4.5` to `5.5 GB` read per token):
    **`~42` to `52` tokens/s** plain decode, and higher with its built-in 3-token MoE MTP head.

## Device plumbing and first kernel

`crates/dluth-hip/` mirrors `crates/dluth-cuda/` as a non-default workspace member:

- `build.rs` compiles `kernels/*.hip` ahead of time for `BUILT_FOR = "gfx1151"`, unbundles the raw
  AMDGPU ELF into `kernels.hsaco`, and runs `bindgen` on `hip/hip_runtime_api.h`.
- `image.rs` validates the ELF header, `ELFOSABI_AMDGPU_HSA`, `EM_AMDGPU`, and every section and
  segment extent before `hipModuleLoadData` sees any bytes.
- `HipDevice` implements `dluth_core::Backend`, tracks every live allocation to reject freed, foreign,
  or stretched `Buffer` handles, strips ROCm target feature suffixes (`:sramecc-:xnack-`) when checking
  `preflight(BUILT_FOR)`, and supports HIP graphs and mapped buffers.
- `vecadd_f32` and the `probe_*` kernels prove the full AOT compile, embed, preflight, launch, and
  host-verification path on Strix Halo hardware.
