#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 8
#define RADIUS 4
#define TILE_SIZE (BLOCK_SIZE + 2 * RADIUS)  // 16

// 8th-order finite difference coefficients
__constant__ float d_c0 = -205.0f / 72.0f;
__constant__ float d_c1 = 8.0f / 5.0f;
__constant__ float d_c2 = -1.0f / 5.0f;
__constant__ float d_c3 = 8.0f / 315.0f;
__constant__ float d_c4 = -1.0f / 560.0f;

/**
 * OPTIMIZED: Laplacian kernel with FUSED alpha multiplication
 * Eliminates separate k.mul_(alpha) call
 */
__global__ void laplacian_3d_optimized(
    const float* __restrict__ u,
    float* __restrict__ lap,
    float alpha,        // ← OPTIMIZATION 1: Added alpha parameter
    float inv_hx2,
    float inv_hy2,
    float inv_hz2,
    int Nz, int Ny, int Nx
) {
    // Shared memory tile: includes halo for radius-4 stencil
    __shared__ float s_tile[TILE_SIZE][TILE_SIZE][TILE_SIZE];
    
    // Global indices for this thread's output point (interior region)
    const int gx = blockIdx.x * BLOCK_SIZE + threadIdx.x + RADIUS;
    const int gy = blockIdx.y * BLOCK_SIZE + threadIdx.y + RADIUS;
    const int gz = blockIdx.z * BLOCK_SIZE + threadIdx.z + RADIUS;
    
    // Base indices for this block's tile (including halo)
    const int base_x = blockIdx.x * BLOCK_SIZE;
    const int base_y = blockIdx.y * BLOCK_SIZE;
    const int base_z = blockIdx.z * BLOCK_SIZE;
    
    // === STEP 1: Collaborative loading of tile + halo into shared mem ===
    const int tid = threadIdx.z * BLOCK_SIZE * BLOCK_SIZE + 
                    threadIdx.y * BLOCK_SIZE + 
                    threadIdx.x;
    const int total_threads = BLOCK_SIZE * BLOCK_SIZE * BLOCK_SIZE;
    const int total_elements = TILE_SIZE * TILE_SIZE * TILE_SIZE;
    
    // Each thread loads multiple elements
    for (int idx = tid; idx < total_elements; idx += total_threads) {
        const int tz = idx / (TILE_SIZE * TILE_SIZE);
        const int ty = (idx / TILE_SIZE) % TILE_SIZE;
        const int tx = idx % TILE_SIZE;
        
        // Global coordinates for this tile element
        const int load_x = base_x + tx;
        const int load_y = base_y + ty;
        const int load_z = base_z + tz;
        
        // Bounds checking: clamp to valid range
        float value = 0.0f;
        if (load_x >= 0 && load_x < Nx && 
            load_y >= 0 && load_y < Ny && 
            load_z >= 0 && load_z < Nz) {
            value = u[load_z * Ny * Nx + load_y * Nx + load_x];
        }
        
        s_tile[tz][ty][tx] = value;
    }
    
    __syncthreads();
    
    // === STEP 2: Compute fused 3D Laplacian ===
    if (gx < Nx - RADIUS && gy < Ny - RADIUS && gz < Nz - RADIUS) {
        // Local tile indices (with RADIUS offset for halo)
        const int tx = threadIdx.x + RADIUS;
        const int ty = threadIdx.y + RADIUS;
        const int tz = threadIdx.z + RADIUS;
        
        const float uc = s_tile[tz][ty][tx];
        
        // X-direction second derivative
        const float u_xx = (
            d_c0 * uc +
            d_c1 * (s_tile[tz][ty][tx+1] + s_tile[tz][ty][tx-1]) +
            d_c2 * (s_tile[tz][ty][tx+2] + s_tile[tz][ty][tx-2]) +
            d_c3 * (s_tile[tz][ty][tx+3] + s_tile[tz][ty][tx-3]) +
            d_c4 * (s_tile[tz][ty][tx+4] + s_tile[tz][ty][tx-4])
        ) * inv_hx2;
        
        // Y-direction second derivative
        const float u_yy = (
            d_c0 * uc +
            d_c1 * (s_tile[tz][ty+1][tx] + s_tile[tz][ty-1][tx]) +
            d_c2 * (s_tile[tz][ty+2][tx] + s_tile[tz][ty-2][tx]) +
            d_c3 * (s_tile[tz][ty+3][tx] + s_tile[tz][ty-3][tx]) +
            d_c4 * (s_tile[tz][ty+4][tx] + s_tile[tz][ty-4][tx])
        ) * inv_hy2;
        
        // Z-direction second derivative
        const float u_zz = (
            d_c0 * uc +
            d_c1 * (s_tile[tz+1][ty][tx] + s_tile[tz-1][ty][tx]) +
            d_c2 * (s_tile[tz+2][ty][tx] + s_tile[tz-2][ty][tx]) +
            d_c3 * (s_tile[tz+3][ty][tx] + s_tile[tz-3][ty][tx]) +
            d_c4 * (s_tile[tz+4][ty][tx] + s_tile[tz-4][ty][tx])
        ) * inv_hz2;
        
        // ← OPTIMIZATION 1: Fuse alpha multiplication here
        const int out_idx = gz * Ny * Nx + gy * Nx + gx;
        lap[out_idx] = alpha * (u_xx + u_yy + u_zz);
    }
}

/**
 * OPTIMIZED: axpy kernel with INTEGRATED boundary handling
 * Eliminates separate copy_boundaries_kernel call
 */
__global__ void axpy_with_boundaries_kernel(
    const float* __restrict__ u_in,
    const float* __restrict__ k,
    float* __restrict__ u_out,
    float coeff,
    int Nz, int Ny, int Nx
) {
    // ← OPTIMIZATION 2: Launch over ENTIRE domain, not just interior
    const int gx = blockIdx.x * blockDim.x + threadIdx.x;
    const int gy = blockIdx.y * blockDim.y + threadIdx.y;
    const int gz = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (gx >= Nx || gy >= Ny || gz >= Nz) return;
    
    const int idx = gz * Ny * Nx + gy * Nx + gx;
    
    // ← OPTIMIZATION 2: Branch on interior vs boundary
    if (gx >= RADIUS && gx < Nx - RADIUS &&
        gy >= RADIUS && gy < Ny - RADIUS &&
        gz >= RADIUS && gz < Nz - RADIUS) {
        // Interior: axpy update
        u_out[idx] = u_in[idx] + coeff * k[idx];
    } else {
        // Boundary: just copy from u_in
        u_out[idx] = u_in[idx];
    }
}

/**
 * OPTIMIZED: RK4 combine kernel with INTEGRATED boundary handling
 * Eliminates separate copy_boundaries_kernel call before final combination
 */
__global__ void rk4_combine_with_boundaries_kernel(
    const float* __restrict__ u_in,
    const float* __restrict__ k1,
    const float* __restrict__ k2,
    const float* __restrict__ k3,
    const float* __restrict__ k4,
    float* __restrict__ u_out,
    float dt,
    int Nz, int Ny, int Nx
) {
    // ← OPTIMIZATION 2: Launch over ENTIRE domain
    const int gx = blockIdx.x * blockDim.x + threadIdx.x;
    const int gy = blockIdx.y * blockDim.y + threadIdx.y;
    const int gz = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (gx >= Nx || gy >= Ny || gz >= Nz) return;
    
    const int idx = gz * Ny * Nx + gy * Nx + gx;
    
    // ← OPTIMIZATION 2: Branch on interior vs boundary
    if (gx >= RADIUS && gx < Nx - RADIUS &&
        gy >= RADIUS && gy < Ny - RADIUS &&
        gz >= RADIUS && gz < Nz - RADIUS) {
        // Interior: RK4 combination
        u_out[idx] = u_in[idx] + (dt / 6.0f) * (k1[idx] + 2.0f * k2[idx] + 2.0f * k3[idx] + k4[idx]);
    } else {
        // Boundary: just copy from u_in
        u_out[idx] = u_in[idx];
    }
}

/**
 * Main PyTorch interface function
 */
torch::Tensor custom_kernel(
    torch::Tensor u0,
    float alpha,
    float hx,
    float hy,
    float hz,
    int n_steps
) {
    // Ensure tensors are on CUDA and contiguous
    TORCH_CHECK(u0.device().is_cuda(), "Tensor u0 must be a CUDA tensor");
    TORCH_CHECK(u0.scalar_type() == torch::kFloat32, "u0 must be float32");
    TORCH_CHECK(u0.dim() == 3, "u0 must have shape (Nz, Ny, Nx)");
    
    const int Nz = u0.size(0);
    const int Ny = u0.size(1);
    const int Nx = u0.size(2);

    TORCH_CHECK(Nx >= 9 && Ny >= 9 && Nz >= 9, 
                "All dimensions must be >= 9 for radius-4 stencil.");
    
    // Precompute inverse squared spacings
    const float inv_hx2 = 1.0f / (hx * hx);
    const float inv_hy2 = 1.0f / (hy * hy);
    const float inv_hz2 = 1.0f / (hz * hz);
    
    // Compute time step (CFL condition)
    const float S = inv_hx2 + inv_hy2 + inv_hz2;
    const float dt = 0.05f / (alpha * S);
    
    // Allocate working tensors
    auto u_current = u0.clone();
    auto u_next = torch::empty_like(u0);
    auto k1 = torch::empty_like(u0);
    auto k2 = torch::empty_like(u0);
    auto k3 = torch::empty_like(u0);
    auto k4 = torch::empty_like(u0);
    auto u_stage = torch::empty_like(u0);
    
    // Grid configuration for interior Laplacian computation
    const int interior_x = Nx - 2 * RADIUS;
    const int interior_y = Ny - 2 * RADIUS;
    const int interior_z = Nz - 2 * RADIUS;
    
    dim3 block(BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid(
        (interior_x + BLOCK_SIZE - 1) / BLOCK_SIZE,
        (interior_y + BLOCK_SIZE - 1) / BLOCK_SIZE,
        (interior_z + BLOCK_SIZE - 1) / BLOCK_SIZE
    );
    
    // ← OPTIMIZATION 2: Grid for full domain (for axpy and rk4_combine)
    dim3 block_full(8, 8, 8);
    dim3 grid_full(
        (Nx + 7) / 8,
        (Ny + 7) / 8,
        (Nz + 7) / 8
    );
    
    // RK4 time stepping
    for (int step = 0; step < n_steps; step++) {
        
        // ===== STAGE 1 =====
        // k1 = alpha * Laplacian(u_current)
        laplacian_3d_optimized<<<grid, block>>>(
            u_current.data_ptr<float>(),
            k1.data_ptr<float>(),
            alpha,  // ← OPTIMIZATION 1: Pass alpha to fuse multiplication
            inv_hx2, inv_hy2, inv_hz2,
            Nz, Ny, Nx
        );
        // ← OPTIMIZATION 1: REMOVED k1.mul_(alpha);
        
        // u_stage = u_current + 0.5 * dt * k1 (with boundaries)
        // ← OPTIMIZATION 2: Single kernel handles both interior and boundary
        axpy_with_boundaries_kernel<<<grid_full, block_full>>>(
            u_current.data_ptr<float>(),
            k1.data_ptr<float>(),
            u_stage.data_ptr<float>(),
            0.5f * dt,
            Nz, Ny, Nx
        );
        // ← OPTIMIZATION 2: REMOVED copy_boundaries_kernel call
        
        
        // ===== STAGE 2 =====
        // k2 = alpha * Laplacian(u_stage)
        laplacian_3d_optimized<<<grid, block>>>(
            u_stage.data_ptr<float>(),
            k2.data_ptr<float>(),
            alpha,  // ← OPTIMIZATION 1
            inv_hx2, inv_hy2, inv_hz2,
            Nz, Ny, Nx
        );
        // ← OPTIMIZATION 1: REMOVED k2.mul_(alpha);
        
        // u_stage = u_current + 0.5 * dt * k2 (with boundaries)
        axpy_with_boundaries_kernel<<<grid_full, block_full>>>(
            u_current.data_ptr<float>(),
            k2.data_ptr<float>(),
            u_stage.data_ptr<float>(),
            0.5f * dt,
            Nz, Ny, Nx
        );
        // ← OPTIMIZATION 2: REMOVED copy_boundaries_kernel call
        
        
        // ===== STAGE 3 =====
        // k3 = alpha * Laplacian(u_stage)
        laplacian_3d_optimized<<<grid, block>>>(
            u_stage.data_ptr<float>(),
            k3.data_ptr<float>(),
            alpha,  // ← OPTIMIZATION 1
            inv_hx2, inv_hy2, inv_hz2,
            Nz, Ny, Nx
        );
        // ← OPTIMIZATION 1: REMOVED k3.mul_(alpha);
        
        // u_stage = u_current + dt * k3 (with boundaries)
        axpy_with_boundaries_kernel<<<grid_full, block_full>>>(
            u_current.data_ptr<float>(),
            k3.data_ptr<float>(),
            u_stage.data_ptr<float>(),
            dt,  // Note: full dt for stage 3, not 0.5*dt
            Nz, Ny, Nx
        );
        // ← OPTIMIZATION 2: REMOVED copy_boundaries_kernel call
        
        // ===== STAGE 4 =====
        // k4 = alpha * Laplacian(u_stage)
        laplacian_3d_optimized<<<grid, block>>>(
            u_stage.data_ptr<float>(),
            k4.data_ptr<float>(),
            alpha,  // ← OPTIMIZATION 1
            inv_hx2, inv_hy2, inv_hz2,
            Nz, Ny, Nx
        );
        // ← OPTIMIZATION 1: REMOVED k4.mul_(alpha);
        
        
        // ===== FINAL RK4 COMBINATION =====
        // u_next = u_current + (dt/6) * (k1 + 2*k2 + 2*k3 + k4) (with boundaries)
        rk4_combine_with_boundaries_kernel<<<grid_full, block_full>>>(
            u_current.data_ptr<float>(),
            k1.data_ptr<float>(),
            k2.data_ptr<float>(),
            k3.data_ptr<float>(),
            k4.data_ptr<float>(),
            u_next.data_ptr<float>(),
            dt,
            Nz, Ny, Nx
        );
        // ← OPTIMIZATION 2: REMOVED copy_boundaries_kernel call
        
        // Swap buffers for next time step
        std::swap(u_current, u_next);
    }

    // Check for errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }

    // Synchronize to ensure kernel completion
    cudaDeviceSynchronize();
    
    return u_current;
}