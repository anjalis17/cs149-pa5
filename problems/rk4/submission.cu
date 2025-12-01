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
 * OPTIMIZATION 1: Direct global memory Laplacian (no shared memory)
 * 
 * Eliminates cache thrashing caused by shared memory tiling.
 * Hardware L1/L2 cache manages data reuse automatically.
 * 
 * Expected improvement: 80% L2 hit rate → 95%+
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
    const float uc = u[idx];
    
    // X-direction (stride = 1, excellent cache line reuse)
    const float u_xx = (
        d_c0 * uc +
        d_c1 * (u[idx + 1] + u[idx - 1]) +
        d_c2 * (u[idx + 2] + u[idx - 2]) +
        d_c3 * (u[idx + 3] + u[idx - 3]) +
        d_c4 * (u[idx + 4] + u[idx - 4])
    ) * inv_hx2;
    
    // Y-direction (stride = Nx)
    const float u_yy = (
        d_c0 * uc +
        d_c1 * (u[idx + Nx] + u[idx - Nx]) +
        d_c2 * (u[idx + 2*Nx] + u[idx - 2*Nx]) +
        d_c3 * (u[idx + 3*Nx] + u[idx - 3*Nx]) +
        d_c4 * (u[idx + 4*Nx] + u[idx - 4*Nx])
    ) * inv_hy2;
    
    // Z-direction (stride = Ny*Nx)
    const int stride_z = Ny * Nx;
    const float u_zz = (
        d_c0 * uc +
        d_c1 * (u[idx + stride_z] + u[idx - stride_z]) +
        d_c2 * (u[idx + 2*stride_z] + u[idx - 2*stride_z]) +
        d_c3 * (u[idx + 3*stride_z] + u[idx - 3*stride_z]) +
        d_c4 * (u[idx + 4*stride_z] + u[idx - 4*stride_z])
    ) * inv_hz2;
    
    return u_xx + u_yy + u_zz;
}

/**
 * OPTIMIZATIONS 2, 3, 4: Fused RK4 stage kernel
 * 
 * Fuses:
 *   - Laplacian computation
 *   - Alpha multiplication
 *   - K-value accumulation (progressive sum)
 *   - Stage update (u_out = u_current + dt_coeff * k)
 *   - Boundary handling
 * 
 * Eliminates:
 *   - 3 separate kernel launches per stage
 *   - Intermediate k1, k2, k3 storage (2.6 GB)
 *   - Separate boundary copy kernels
 * 
 * Memory traffic: 1 read + 2 writes = 2.6 GB per stage
 * (vs. old: 2 reads + 2 writes = 3.5 GB per stage)
 */
__global__ void rk4_stage_fused(
    const float* __restrict__ u_in,        // State to compute Laplacian from
    const float* __restrict__ u_current,   // Base state for RK4 formula
    float* __restrict__ u_out,             // Output: u_current + dt_coeff*k
    float* __restrict__ k_sum,             // Accumulator: k1 + 2*k2 + 2*k3 + k4
    float k_weight,                         // Weight: 1.0 for k1/k4, 2.0 for k2/k3
    float alpha,
    float dt_coeff,                         // 0.5*dt for stages 1-2, dt for stage 3
    float inv_hx2,
    float inv_hy2,
    float inv_hz2,
    int Nz, int Ny, int Nx,
    bool is_first_stage
) {
    // OPTIMIZATION 5: 32 threads in X = full warp for coalescing
    const int gx = blockIdx.x * blockDim.x + threadIdx.x;
    const int gy = blockIdx.y * blockDim.y + threadIdx.y;
    const int gz = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (gx >= Nx || gy >= Ny || gz >= Nz) return;
    
    const int idx = gz * Ny * Nx + gy * Nx + gx;
    
    const bool interior = (gx >= RADIUS && gx < Nx - RADIUS &&
                          gy >= RADIUS && gy < Ny - RADIUS &&
                          gz >= RADIUS && gz < Nz - RADIUS);
    
    if (interior) {
        // Compute Laplacian of u_in (uses direct global memory access)
        const float lap = compute_laplacian_at_point(
            u_in, gx, gy, gz, Nx, Ny, Nz, inv_hx2, inv_hy2, inv_hz2
        );
        
        const float k = alpha * lap;
        
        // OPTIMIZATION 4: Progressive accumulation (no separate k arrays)
        if (is_first_stage) {
            k_sum[idx] = k_weight * k;  // Initialize with k1
        } else {
            k_sum[idx] += k_weight * k;  // Accumulate 2*k2, 2*k3, k4
        }
        
        // OPTIMIZATION 2: Fused stage update
        // Always use u_current as base (correct RK4 formula)
        u_out[idx] = u_current[idx] + dt_coeff * k;
        
    } else {
        // OPTIMIZATION 3: Integrated boundary handling
        u_out[idx] = u_current[idx];
        if (is_first_stage) {
            k_sum[idx] = 0.0f;
        }
    }
}

/**
 * Final RK4 combination kernel
 * 
 * Computes: u_next = u_current + (dt/6) * k_sum
 * Simple AXPY with boundary handling.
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
        u_next[idx] = u_current[idx] + dt_over_6 * k_sum[idx];
    } else {
        u_next[idx] = u_current[idx];
    }
}

/**
 * Main interface
 * 
 * PERFORMANCE SUMMARY:
 * -------------------
 * Old implementation:
 *   - 8 kernels per timestep
 *   - 7 active tensors (6 GB memory)
 *   - ~13 GB memory traffic per timestep
 *   - 3.77 ms per Laplacian × 4 = ~15 ms/timestep
 *   - 80% L2 hit rate (cache thrashing)
 * 
 * New implementation:
 *   - 5 kernels per timestep
 *   - 6 active tensors (5.2 GB, but only 3 simultaneously active)
 *   - ~4 GB memory traffic per timestep
 *   - Expected: ~2-3 ms/timestep
 *   - Expected: 95%+ L2 hit rate
 * 
 * Expected speedup: 5-7×
 */
torch::Tensor custom_kernel(
    torch::Tensor u0,
    float alpha,
    float hx,
    float hy,
    float hz,
    int n_steps
) {
    // Validation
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
    
    // OPTIMIZATION 4: Reduced memory footprint
    // Only need: u_current, u_next, k_sum, and 3 stage buffers
    auto u_current = u0.clone();
    auto u_next = torch::empty_like(u0);
    auto k_sum = torch::empty_like(u0);      // Accumulator for k1 + 2*k2 + 2*k3 + k4
    auto u_stage1 = torch::empty_like(u0);   // Temporary for stage 1 result
    auto u_stage2 = torch::empty_like(u0);   // Temporary for stage 2 result
    auto u_stage3 = torch::empty_like(u0);   // Temporary for stage 3 result
    
    // OPTIMIZATION 5: Optimized grid configuration
    // Use 32×4×4 = 512 threads per block
    // 32 threads in X = full warp for perfect memory coalescing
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
        
        // ===== STAGE 1 =====
        // k1 = alpha * Laplacian(u_current)
        // u_stage1 = u_current + 0.5*dt*k1
        // k_sum = k1
        rk4_stage_fused<<<grid, block>>>(
            u_curr_ptr,         // u_in: compute Laplacian from u_current
            u_curr_ptr,         // u_current: base for RK4
            u_stage1_ptr,       // u_out: u_current + 0.5*dt*k1
            k_sum_ptr,          // k_sum accumulator
            1.0f,               // k_weight = 1.0 for k1
            alpha,
            0.5f * dt,          // dt_coeff = 0.5*dt
            inv_hx2, inv_hy2, inv_hz2,
            Nz, Ny, Nx,
            true                // is_first_stage = true
        );
        
        // ===== STAGE 2 =====
        // k2 = alpha * Laplacian(u_stage1)
        // u_stage2 = u_current + 0.5*dt*k2  (base is u_current!)
        // k_sum += 2*k2
        rk4_stage_fused<<<grid, block>>>(
            u_stage1_ptr,       // u_in: compute Laplacian from u_stage1
            u_curr_ptr,         // u_current: base for RK4
            u_stage2_ptr,       // u_out: u_current + 0.5*dt*k2
            k_sum_ptr,          // k_sum accumulator
            2.0f,               // k_weight = 2.0 for k2
            alpha,
            0.5f * dt,          // dt_coeff = 0.5*dt
            inv_hx2, inv_hy2, inv_hz2,
            Nz, Ny, Nx,
            false               // is_first_stage = false
        );
        
        // ===== STAGE 3 =====
        // k3 = alpha * Laplacian(u_stage2)
        // u_stage3 = u_current + dt*k3  (full dt, base is u_current)
        // k_sum += 2*k3
        rk4_stage_fused<<<grid, block>>>(
            u_stage2_ptr,       // u_in: compute Laplacian from u_stage2
            u_curr_ptr,         // u_current: base for RK4
            u_stage3_ptr,       // u_out: u_current + dt*k3
            k_sum_ptr,          // k_sum accumulator
            2.0f,               // k_weight = 2.0 for k3
            alpha,
            dt,                 // dt_coeff = dt (full timestep)
            inv_hx2, inv_hy2, inv_hz2,
            Nz, Ny, Nx,
            false               // is_first_stage = false
        );
        
        // ===== STAGE 4 =====
        // k4 = alpha * Laplacian(u_stage3)
        // k_sum += k4
        // (No need to compute u_stage4 output, just accumulate k4)
        rk4_stage_fused<<<grid, block>>>(
            u_stage3_ptr,       // u_in: compute Laplacian from u_stage3
            u_curr_ptr,         // u_current: base (not used since dt_coeff=0)
            u_stage1_ptr,       // u_out: dummy output (reuse buffer)
            k_sum_ptr,          // k_sum accumulator
            1.0f,               // k_weight = 1.0 for k4
            alpha,
            0.0f,               // dt_coeff = 0 (we don't need this output)
            inv_hx2, inv_hy2, inv_hz2,
            Nz, Ny, Nx,
            false               // is_first_stage = false
        );
        
        // ===== FINAL COMBINATION =====
        // u_next = u_current + (dt/6) * k_sum
        // where k_sum = k1 + 2*k2 + 2*k3 + k4 (already accumulated)
        rk4_final_combination<<<grid, block>>>(
            u_curr_ptr,
            k_sum_ptr,
            u_next_ptr,
            dt_over_6,
            Nz, Ny, Nx
        );
        
        // Swap buffers for next timestep
        std::swap(u_current, u_next);
    }

    // Check for CUDA errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err));
    }

    // Synchronize to ensure all kernels complete
    cudaDeviceSynchronize();
    
    return u_current;
}

            