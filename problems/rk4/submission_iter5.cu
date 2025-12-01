#include <torch/extension.h>
#include <cuda_runtime.h>

#define RADIUS 4

__constant__ float d_coeff[5] = {
    -205.0f / 72.0f,
    8.0f / 5.0f,
    -1.0f / 5.0f,
    8.0f / 315.0f,
    -1.0f / 560.0f
};

__device__ __forceinline__ float compute_laplacian_opt(
    const float* __restrict__ u,
    int idx,
    int Nx, int Ny,
    float inv_hx2,
    float inv_hy2,
    float inv_hz2
) {
    const float uc = __ldg(&u[idx]);
    const int stride_y = Nx;
    const int stride_z = Ny * Nx;
    
    float lap_x = d_coeff[0] * uc +
                  d_coeff[1] * (__ldg(&u[idx+1]) + __ldg(&u[idx-1])) +
                  d_coeff[2] * (__ldg(&u[idx+2]) + __ldg(&u[idx-2])) +
                  d_coeff[3] * (__ldg(&u[idx+3]) + __ldg(&u[idx-3])) +
                  d_coeff[4] * (__ldg(&u[idx+4]) + __ldg(&u[idx-4]));
    
    float lap_y = d_coeff[0] * uc +
                  d_coeff[1] * (__ldg(&u[idx+stride_y]) + __ldg(&u[idx-stride_y])) +
                  d_coeff[2] * (__ldg(&u[idx+2*stride_y]) + __ldg(&u[idx-2*stride_y])) +
                  d_coeff[3] * (__ldg(&u[idx+3*stride_y]) + __ldg(&u[idx-3*stride_y])) +
                  d_coeff[4] * (__ldg(&u[idx+4*stride_y]) + __ldg(&u[idx-4*stride_y]));
    
    float lap_z = d_coeff[0] * uc +
                  d_coeff[1] * (__ldg(&u[idx+stride_z]) + __ldg(&u[idx-stride_z])) +
                  d_coeff[2] * (__ldg(&u[idx+2*stride_z]) + __ldg(&u[idx-2*stride_z])) +
                  d_coeff[3] * (__ldg(&u[idx+3*stride_z]) + __ldg(&u[idx-3*stride_z])) +
                  d_coeff[4] * (__ldg(&u[idx+4*stride_z]) + __ldg(&u[idx-4*stride_z]));
    
    return lap_x * inv_hx2 + lap_y * inv_hy2 + lap_z * inv_hz2;
}

__global__ void rk4_stage_kernel(
    const float* __restrict__ u_in,
    const float* __restrict__ u_base,
    float* __restrict__ u_out,
    float* __restrict__ k_accum,
    float k_weight,
    float alpha,
    float dt_factor,
    float inv_hx2,
    float inv_hy2,
    float inv_hz2,
    int Nz, int Ny, int Nx,
    bool first_stage
) {
    const int gx = blockIdx.x * blockDim.x + threadIdx.x;
    const int gy = blockIdx.y * blockDim.y + threadIdx.y;
    const int gz = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (gx >= Nx || gy >= Ny || gz >= Nz) return;
    
    const int idx = gz * Ny * Nx + gy * Nx + gx;
    const bool interior = (gx >= RADIUS && gx < Nx - RADIUS &&
                          gy >= RADIUS && gy < Ny - RADIUS &&
                          gz >= RADIUS && gz < Nz - RADIUS);
    
    if (interior) {
        const float lap = compute_laplacian_opt(u_in, idx, Nx, Ny, inv_hx2, inv_hy2, inv_hz2);
        const float k = alpha * lap;
        
        if (first_stage) {
            k_accum[idx] = k_weight * k;
        } else {
            k_accum[idx] += k_weight * k;
        }
        
        u_out[idx] = __ldg(&u_base[idx]) + dt_factor * k;
    } else {
        u_out[idx] = u_base[idx];
        if (first_stage) {
            k_accum[idx] = 0.0f;
        }
    }
}

__global__ void rk4_final_kernel(
    const float* __restrict__ u_base,
    const float* __restrict__ k_accum,
    float* __restrict__ u_next,
    float dt_sixth,
    int Nz, int Ny, int Nx
) {
    const int gx = blockIdx.x * blockDim.x + threadIdx.x;
    const int gy = blockIdx.y * blockDim.y + threadIdx.y;
    const int gz = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (gx >= Nx || gy >= Ny || gz >= Nz) return;
    
    const int idx = gz * Ny * Nx + gy * Nx + gx;
    const bool interior = (gx >= RADIUS && gx < Nx - RADIUS &&
                          gy >= RADIUS && gy < Ny - RADIUS &&
                          gz >= RADIUS && gz < Nz - RADIUS);
    
    if (interior) {
        u_next[idx] = __ldg(&u_base[idx]) + dt_sixth * __ldg(&k_accum[idx]);
    } else {
        u_next[idx] = u_base[idx];
    }
}

torch::Tensor custom_kernel(
    torch::Tensor u0,
    float alpha,
    float hx,
    float hy,
    float hz,
    int n_steps
) {
    TORCH_CHECK(u0.device().is_cuda(), "u0 must be a CUDA tensor");
    TORCH_CHECK(u0.scalar_type() == torch::kFloat32, "u0 must be float32");
    TORCH_CHECK(u0.dim() == 3, "u0 must have shape (Nz, Ny, Nx)");
    
    const int Nz = u0.size(0);
    const int Ny = u0.size(1);
    const int Nx = u0.size(2);
    
    TORCH_CHECK(Nx >= 9 && Ny >= 9 && Nz >= 9, 
                "All dimensions must be >= 9 for radius-4 stencil");
    
    const float inv_hx2 = 1.0f / (hx * hx);
    const float inv_hy2 = 1.0f / (hy * hy);
    const float inv_hz2 = 1.0f / (hz * hz);
    const float S = inv_hx2 + inv_hy2 + inv_hz2;
    const float dt = 0.05f / (alpha * S);
    const float dt_half = 0.5f * dt;
    const float dt_sixth = dt / 6.0f;
    
    auto u_current = u0.clone();
    auto u_next = torch::empty_like(u0);
    auto k_accum = torch::empty_like(u0);
    auto u_stage1 = torch::empty_like(u0);
    auto u_stage2 = torch::empty_like(u0);
    auto u_stage3 = torch::empty_like(u0);
    
    dim3 block(32, 4, 4);
    dim3 grid(
        (Nx + block.x - 1) / block.x,
        (Ny + block.y - 1) / block.y,
        (Nz + block.z - 1) / block.z
    );
    
    for (int step = 0; step < n_steps; step++) {
        float* u_curr = u_current.data_ptr<float>();
        float* u_nxt = u_next.data_ptr<float>();
        float* k_acc = k_accum.data_ptr<float>();
        float* us1 = u_stage1.data_ptr<float>();
        float* us2 = u_stage2.data_ptr<float>();
        float* us3 = u_stage3.data_ptr<float>();
        
        rk4_stage_kernel<<<grid, block>>>(
            u_curr, u_curr, us1, k_acc,
            1.0f, alpha, dt_half,
            inv_hx2, inv_hy2, inv_hz2,
            Nz, Ny, Nx, true
        );
        
        rk4_stage_kernel<<<grid, block>>>(
            us1, u_curr, us2, k_acc,
            2.0f, alpha, dt_half,
            inv_hx2, inv_hy2, inv_hz2,
            Nz, Ny, Nx, false
        );
        
        rk4_stage_kernel<<<grid, block>>>(
            us2, u_curr, us3, k_acc,
            2.0f, alpha, dt,
            inv_hx2, inv_hy2, inv_hz2,
            Nz, Ny, Nx, false
        );
        
        rk4_stage_kernel<<<grid, block>>>(
            us3, u_curr, us1, k_acc,
            1.0f, alpha, 0.0f,
            inv_hx2, inv_hy2, inv_hz2,
            Nz, Ny, Nx, false
        );
        
        rk4_final_kernel<<<grid, block>>>(
            u_curr, k_acc, u_nxt,
            dt_sixth,
            Nz, Ny, Nx
        );
        
        std::swap(u_current, u_next);
    }
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err));
    }
    
    cudaDeviceSynchronize();
    
    return u_current;
}
