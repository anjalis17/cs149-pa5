#include <torch/extension.h>
#include <cuda_runtime.h>

#define RADIUS 4
#define MAX_NZ 1024

// 8th-order finite difference coefficients
__constant__ float d_c0 = -205.0f / 72.0f;
__constant__ float d_c1 = 8.0f / 5.0f;
__constant__ float d_c2 = -1.0f / 5.0f;
__constant__ float d_c3 = 8.0f / 315.0f;
__constant__ float d_c4 = -1.0f / 560.0f;

/**
 * CORRECTED Z-Pencil Optimized RK4 Stage Kernel
 * 
 * Key fix: Only read global memory ONCE per Z-layer for X/Y stencils
 * Z-direction reads from registers (loaded once at start)
 */
__global__ void rk4_stage_z_pencil(
    const float* __restrict__ u_in,
    const float* __restrict__ u_current,
    float* __restrict__ u_out,
    float* __restrict__ k_sum,
    float k_weight,
    float alpha,
    float dt_coeff,
    float inv_hx2,
    float inv_hy2,
    float inv_hz2,
    int Nz, int Ny, int Nx,
    bool is_first_stage
) {
    const int gx = blockIdx.x * blockDim.x + threadIdx.x;
    const int gy = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (gx >= Nx || gy >= Ny) return;
    if (Nz > MAX_NZ) return;
    
    const bool x_interior = (gx >= RADIUS && gx < Nx - RADIUS);
    const bool y_interior = (gy >= RADIUS && gy < Ny - RADIUS);
    
    // Allocate Z-pencils in registers
    float z_in[MAX_NZ];
    float z_current[MAX_NZ];
    float z_ksum[MAX_NZ];
    float z_out[MAX_NZ];
    
    // Load entire Z-pencils ONCE
    #pragma unroll 8
    for (int gz = 0; gz < Nz; gz++) {
        const int idx = gz * Ny * Nx + gy * Nx + gx;
        z_in[gz] = u_in[idx];
        z_current[gz] = u_current[idx];
        z_ksum[gz] = is_first_stage ? 0.0f : k_sum[idx];
    }
    
    // Process each Z-layer
    for (int gz = 0; gz < Nz; gz++) {
        const bool z_interior = (gz >= RADIUS && gz < Nz - RADIUS);
        
        if (x_interior && y_interior && z_interior) {
            const int idx = gz * Ny * Nx + gy * Nx + gx;
            
            // X-direction: Read neighbors from global memory (only at THIS z-layer)
            const float uc = z_in[gz];
            const float u_xp1 = u_in[idx + 1];
            const float u_xm1 = u_in[idx - 1];
            const float u_xp2 = u_in[idx + 2];
            const float u_xm2 = u_in[idx - 2];
            const float u_xp3 = u_in[idx + 3];
            const float u_xm3 = u_in[idx - 3];
            const float u_xp4 = u_in[idx + 4];
            const float u_xm4 = u_in[idx - 4];
            
            const float u_xx = (
                d_c0 * uc +
                d_c1 * (u_xp1 + u_xm1) +
                d_c2 * (u_xp2 + u_xm2) +
                d_c3 * (u_xp3 + u_xm3) +
                d_c4 * (u_xp4 + u_xm4)
            ) * inv_hx2;
            
            // Y-direction: Read neighbors from global memory (only at THIS z-layer)
            const float u_yp1 = u_in[idx + Nx];
            const float u_ym1 = u_in[idx - Nx];
            const float u_yp2 = u_in[idx + 2*Nx];
            const float u_ym2 = u_in[idx - 2*Nx];
            const float u_yp3 = u_in[idx + 3*Nx];
            const float u_ym3 = u_in[idx - 3*Nx];
            const float u_yp4 = u_in[idx + 4*Nx];
            const float u_ym4 = u_in[idx - 4*Nx];
            
            const float u_yy = (
                d_c0 * uc +
                d_c1 * (u_yp1 + u_ym1) +
                d_c2 * (u_yp2 + u_ym2) +
                d_c3 * (u_yp3 + u_ym3) +
                d_c4 * (u_yp4 + u_ym4)
            ) * inv_hy2;
            
            // Z-direction: Read from registers (already loaded!)
            const float u_zz = (
                d_c0 * z_in[gz] +
                d_c1 * (z_in[gz + 1] + z_in[gz - 1]) +
                d_c2 * (z_in[gz + 2] + z_in[gz - 2]) +
                d_c3 * (z_in[gz + 3] + z_in[gz - 3]) +
                d_c4 * (z_in[gz + 4] + z_in[gz - 4])
            ) * inv_hz2;
            
            const float lap = u_xx + u_yy + u_zz;
            const float k = alpha * lap;
            
            z_ksum[gz] += k_weight * k;
            z_out[gz] = z_current[gz] + dt_coeff * k;
            
        } else {
            z_out[gz] = z_current[gz];
        }
    }
    
    // Write back ONCE
    #pragma unroll 8
    for (int gz = 0; gz < Nz; gz++) {
        const int idx = gz * Ny * Nx + gy * Nx + gx;
        u_out[idx] = z_out[gz];
        k_sum[idx] = z_ksum[gz];
    }
}

__global__ void rk4_final_combination(
    const float* __restrict__ u_current,
    const float* __restrict__ k_sum,
    float* __restrict__ u_next,
    float dt_over_6,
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
        u_next[idx] = u_current[idx] + dt_over_6 * k_sum[idx];
    } else {
        u_next[idx] = u_current[idx];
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
    TORCH_CHECK(u0.device().is_cuda(), "Tensor u0 must be a CUDA tensor");
    TORCH_CHECK(u0.scalar_type() == torch::kFloat32, "u0 must be float32");
    TORCH_CHECK(u0.dim() == 3, "u0 must have shape (Nz, Ny, Nx)");
    
    const int Nz = u0.size(0);
    const int Ny = u0.size(1);
    const int Nx = u0.size(2);

    TORCH_CHECK(Nx >= 9 && Ny >= 9 && Nz >= 9, 
                "All dimensions must be >= 9 for radius-4 stencil");
    TORCH_CHECK(Nz <= MAX_NZ, 
                "Nz exceeds MAX_NZ");
    
    const float inv_hx2 = 1.0f / (hx * hx);
    const float inv_hy2 = 1.0f / (hy * hy);
    const float inv_hz2 = 1.0f / (hz * hz);
    const float S = inv_hx2 + inv_hy2 + inv_hz2;
    const float dt = 0.05f / (alpha * S);
    const float dt_over_6 = dt / 6.0f;
    
    auto u_current = u0.clone();
    auto u_next = torch::empty_like(u0);
    auto k_sum = torch::empty_like(u0);
    auto u_stage1 = torch::empty_like(u0);
    auto u_stage2 = torch::empty_like(u0);
    auto u_stage3 = torch::empty_like(u0);
    
    dim3 block_pencil(32, 2, 1);
    dim3 grid_pencil(
        (Nx + block_pencil.x - 1) / block_pencil.x,
        (Ny + block_pencil.y - 1) / block_pencil.y,
        1
    );
    
    dim3 block_final(32, 4, 4);
    dim3 grid_final(
        (Nx + block_final.x - 1) / block_final.x,
        (Ny + block_final.y - 1) / block_final.y,
        (Nz + block_final.z - 1) / block_final.z
    );
    
    for (int step = 0; step < n_steps; step++) {
        float* u_curr_ptr = u_current.data_ptr<float>();
        float* u_next_ptr = u_next.data_ptr<float>();
        float* k_sum_ptr = k_sum.data_ptr<float>();
        float* u_stage1_ptr = u_stage1.data_ptr<float>();
        float* u_stage2_ptr = u_stage2.data_ptr<float>();
        float* u_stage3_ptr = u_stage3.data_ptr<float>();
        
        rk4_stage_z_pencil<<<grid_pencil, block_pencil>>>(
            u_curr_ptr, u_curr_ptr, u_stage1_ptr, k_sum_ptr,
            1.0f, alpha, 0.5f * dt, inv_hx2, inv_hy2, inv_hz2,
            Nz, Ny, Nx, true
        );
        
        rk4_stage_z_pencil<<<grid_pencil, block_pencil>>>(
            u_stage1_ptr, u_curr_ptr, u_stage2_ptr, k_sum_ptr,
            2.0f, alpha, 0.5f * dt, inv_hx2, inv_hy2, inv_hz2,
            Nz, Ny, Nx, false
        );
        
        rk4_stage_z_pencil<<<grid_pencil, block_pencil>>>(
            u_stage2_ptr, u_curr_ptr, u_stage3_ptr, k_sum_ptr,
            2.0f, alpha, dt, inv_hx2, inv_hy2, inv_hz2,
            Nz, Ny, Nx, false
        );
        
        rk4_stage_z_pencil<<<grid_pencil, block_pencil>>>(
            u_stage3_ptr, u_curr_ptr, u_stage1_ptr, k_sum_ptr,
            1.0f, alpha, 0.0f, inv_hx2, inv_hy2, inv_hz2,
            Nz, Ny, Nx, false
        );
        
        rk4_final_combination<<<grid_final, block_final>>>(
            u_curr_ptr, k_sum_ptr, u_next_ptr, dt_over_6, Nz, Ny, Nx
        );
        
        std::swap(u_current, u_next);
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string("CUDA error: ") + cudaGetErrorString(err)
        );
    }

    cudaDeviceSynchronize();
    
    return u_current;
}