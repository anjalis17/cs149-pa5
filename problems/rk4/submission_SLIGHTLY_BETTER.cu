#include <torch/extension.h>
#include <cuda_runtime.h>

#define RADIUS 4

// 8th-order finite difference coefficients
__constant__ float d_c0 = -205.0f / 72.0f;
__constant__ float d_c1 = 8.0f / 5.0f;
__constant__ float d_c2 = -1.0f / 5.0f;
__constant__ float d_c3 = 8.0f / 315.0f;
__constant__ float d_c4 = -1.0f / 560.0f;

/**
 * OPTIMIZATION: Compute Laplacian with explicit prefetching and ILP
 * 
 * H100-specific optimizations:
 * - Manual unrolling for instruction-level parallelism
 * - Grouped symmetric loads to enable better scheduling
 * - Explicit use of __ldg() for read-only cache path
 */
__device__ __forceinline__ float compute_laplacian_at_point(
    const float* __restrict__ u,
    int gx, int gy, int gz,
    int Nx, int Ny, int Nz,
    float inv_hx2,
    float inv_hy2,
    float inv_hz2
) {
    const int idx = gz * Ny * Nx + gy * Nx + gx;
    const float uc = __ldg(&u[idx]);
    
    // X-direction: Load all values first for better ILP
    const float ux1_l = __ldg(&u[idx - 1]);
    const float ux1_r = __ldg(&u[idx + 1]);
    const float ux2_l = __ldg(&u[idx - 2]);
    const float ux2_r = __ldg(&u[idx + 2]);
    const float ux3_l = __ldg(&u[idx - 3]);
    const float ux3_r = __ldg(&u[idx + 3]);
    const float ux4_l = __ldg(&u[idx - 4]);
    const float ux4_r = __ldg(&u[idx + 4]);
    
    // Compute with FMA chains
    const float u_xx = fmaf(d_c4, ux4_l + ux4_r,
                       fmaf(d_c3, ux3_l + ux3_r,
                       fmaf(d_c2, ux2_l + ux2_r,
                       fmaf(d_c1, ux1_l + ux1_r, d_c0 * uc)))) * inv_hx2;
    
    // Y-direction
    const int stride_y = Nx;
    const float uy1_l = __ldg(&u[idx - stride_y]);
    const float uy1_r = __ldg(&u[idx + stride_y]);
    const float uy2_l = __ldg(&u[idx - 2*stride_y]);
    const float uy2_r = __ldg(&u[idx + 2*stride_y]);
    const float uy3_l = __ldg(&u[idx - 3*stride_y]);
    const float uy3_r = __ldg(&u[idx + 3*stride_y]);
    const float uy4_l = __ldg(&u[idx - 4*stride_y]);
    const float uy4_r = __ldg(&u[idx + 4*stride_y]);
    
    const float u_yy = fmaf(d_c4, uy4_l + uy4_r,
                       fmaf(d_c3, uy3_l + uy3_r,
                       fmaf(d_c2, uy2_l + uy2_r,
                       fmaf(d_c1, uy1_l + uy1_r, d_c0 * uc)))) * inv_hy2;
    
    // Z-direction
    const int stride_z = Ny * Nx;
    const float uz1_l = __ldg(&u[idx - stride_z]);
    const float uz1_r = __ldg(&u[idx + stride_z]);
    const float uz2_l = __ldg(&u[idx - 2*stride_z]);
    const float uz2_r = __ldg(&u[idx + 2*stride_z]);
    const float uz3_l = __ldg(&u[idx - 3*stride_z]);
    const float uz3_r = __ldg(&u[idx + 3*stride_z]);
    const float uz4_l = __ldg(&u[idx - 4*stride_z]);
    const float uz4_r = __ldg(&u[idx + 4*stride_z]);
    
    const float u_zz = fmaf(d_c4, uz4_l + uz4_r,
                       fmaf(d_c3, uz3_l + uz3_r,
                       fmaf(d_c2, uz2_l + uz2_r,
                       fmaf(d_c1, uz1_l + uz1_r, d_c0 * uc)))) * inv_hz2;
    
    return u_xx + u_yy + u_zz;
}

/**
 * Fused RK4 stage kernel with H100 optimizations
 */
__global__ void rk4_stage_fused(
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
    const int gz = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (gx >= Nx || gy >= Ny || gz >= Nz) return;
    
    const int idx = gz * Ny * Nx + gy * Nx + gx;
    
    const bool interior = (gx >= RADIUS && gx < Nx - RADIUS &&
                          gy >= RADIUS && gy < Ny - RADIUS &&
                          gz >= RADIUS && gz < Nz - RADIUS);
    
    if (interior) {
        const float lap = compute_laplacian_at_point(
            u_in, gx, gy, gz, Nx, Ny, Nz, inv_hx2, inv_hy2, inv_hz2
        );
        
        const float k = alpha * lap;
        const float k_weighted = k_weight * k;
        
        // Progressive accumulation
        if (is_first_stage) {
            k_sum[idx] = k_weighted;
        } else {
            k_sum[idx] = k_sum[idx] + k_weighted;
        }
        
        // Fused stage update
        u_out[idx] = __ldg(&u_current[idx]) + dt_coeff * k;
        
    } else {
        // Boundary handling
        const float u_val = __ldg(&u_current[idx]);
        u_out[idx] = u_val;
        if (is_first_stage) {
            k_sum[idx] = 0.0f;
        }
    }
}

/**
 * Final RK4 combination kernel
 */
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
        u_next[idx] = __ldg(&u_current[idx]) + dt_over_6 * __ldg(&k_sum[idx]);
    } else {
        u_next[idx] = __ldg(&u_current[idx]);
    }
}

/**
 * Main interface
 */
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
                "All dimensions must be >= 9 for radius-4 stencil.");
    
    // Precompute constants
    const float inv_hx2 = 1.0f / (hx * hx);
    const float inv_hy2 = 1.0f / (hy * hy);
    const float inv_hz2 = 1.0f / (hz * hz);
    const float S = inv_hx2 + inv_hy2 + inv_hz2;
    const float dt = 0.05f / (alpha * S);
    const float dt_over_6 = dt / 6.0f;
    
    // Allocate tensors
    auto u_current = u0.clone();
    auto u_next = torch::empty_like(u0);
    auto k_sum = torch::empty_like(u0);
    auto u_stage1 = torch::empty_like(u0);
    auto u_stage2 = torch::empty_like(u0);
    auto u_stage3 = torch::empty_like(u0);
    
    // Grid configuration: 32×4×4 for perfect coalescing
    dim3 block(32, 4, 4);
    dim3 grid(
        (Nx + block.x - 1) / block.x,
        (Ny + block.y - 1) / block.y,
        (Nz + block.z - 1) / block.z
    );
    
    // RK4 time stepping
    for (int step = 0; step < n_steps; step++) {
        float* u_curr_ptr = u_current.data_ptr<float>();
        float* u_next_ptr = u_next.data_ptr<float>();
        float* k_sum_ptr = k_sum.data_ptr<float>();
        float* u_stage1_ptr = u_stage1.data_ptr<float>();
        float* u_stage2_ptr = u_stage2.data_ptr<float>();
        float* u_stage3_ptr = u_stage3.data_ptr<float>();
        
        // Stage 1
        rk4_stage_fused<<<grid, block>>>(
            u_curr_ptr, u_curr_ptr, u_stage1_ptr, k_sum_ptr,
            1.0f, alpha, 0.5f * dt,
            inv_hx2, inv_hy2, inv_hz2,
            Nz, Ny, Nx, true
        );
        
        // Stage 2
        rk4_stage_fused<<<grid, block>>>(
            u_stage1_ptr, u_curr_ptr, u_stage2_ptr, k_sum_ptr,
            2.0f, alpha, 0.5f * dt,
            inv_hx2, inv_hy2, inv_hz2,
            Nz, Ny, Nx, false
        );
        
        // Stage 3
        rk4_stage_fused<<<grid, block>>>(
            u_stage2_ptr, u_curr_ptr, u_stage3_ptr, k_sum_ptr,
            2.0f, alpha, dt,
            inv_hx2, inv_hy2, inv_hz2,
            Nz, Ny, Nx, false
        );
        
        // Stage 4
        rk4_stage_fused<<<grid, block>>>(
            u_stage3_ptr, u_curr_ptr, u_stage1_ptr, k_sum_ptr,
            1.0f, alpha, 0.0f,
            inv_hx2, inv_hy2, inv_hz2,
            Nz, Ny, Nx, false
        );
        
        // Final combination
        rk4_final_combination<<<grid, block>>>(
            u_curr_ptr, k_sum_ptr, u_next_ptr,
            dt_over_6, Nz, Ny, Nx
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