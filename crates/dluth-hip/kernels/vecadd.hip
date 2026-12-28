// Elementwise sum of two float arrays. The first Strix Halo kernel: it exists to prove the
// path from source to an embedded, launchable AMDGPU kernel, not to be useful by itself.
// CPU reference: dluth_kernels::cpu::vecadd.
extern "C" __global__ void vecadd_f32(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}
