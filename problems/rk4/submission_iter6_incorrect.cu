#include <torch/extension.h>
#include <cuda_runtime.h>

#define RADIUS 4
#define BLOCK_X 32
#define BLOCK_Y 8
#define TILE_X (BLOCK_X + 2*RADIUS)
#define TILE_Y (BLOCK_Y + 2*RADIUS)

// 8th-order finite difference coefficients
__constant__ float d_c0 = -205.0f / 72.0f;
__constant__ float d_c1 = 8.0f / 5.0f;
__constant__ float d_c2 = -1.0f / 5.0f;
__constant__ float d_c3 = 8.0f / 315.0f;
__constant__ float d_c4 = -1.0f / 560.0f;

/**
 * Load XY tile with halo from global memory into shared memory
 */
__device__ __forceinline__ void load_xy_tile_with_halo(
    float s_tile[TILE_Y][TILE_X],
    const float* __restrict__ u_global,
    int gz, int gx, int gy, int tx, int ty,
    int Nx, int Ny, int Nz
) {
    const int sx = tx + RADIUS;
    const int sy = ty + RADIUS;
    
    // Load center point
    if (gx < Nx && gy < Ny && gz < Nz) {
        s_tile[sy][sx] = u_global[gz * Ny * Nx + gy * Nx + gx];
    } else {
        s_tile[sy][sx] = 0.0f;
    }
    
    // Load X-direction halos
    if (tx < RADIUS) {
        // Left halo
        int halo_gx = gx - RADIUS;
        if (halo_gx >= 0 && halo_gx < Nx && gy < Ny && gz < Nz) {
            s_tile[sy][tx] = u_global[gz * Ny * Nx + gy * Nx + halo_gx];
        } else {
            s_tile[sy][tx] = 0.0f;
        }
        
        // Right halo
        halo_gx = gx + BLOCK_X;
        if (halo_gx < Nx && gy < Ny && gz < Nz) {
            s_tile[sy][sx + BLOCK_X] = u_global[gz * Ny * Nx + gy * Nx + halo_gx];
        } else {
            s_tile[sy][sx + BLOCK_X] = 0.0f;
        }
    }
    
    // Load Y-direction halos
    if (ty < RADIUS) {
        // Top halo
        int halo_gy = gy - RADIUS;
        if (halo_gy >= 0 && halo_gy < Ny && gx < Nx && gz < Nz) {
            s_tile[ty][sx] = u_global[gz * Ny * Nx + halo_gy * Nx + gx];
        } else {
            s_tile[ty][sx] = 0.0f;
        }
        
        // Bottom halo
        halo_gy = gy + BLOCK_Y;
        if (halo_gy < Ny && gx < Nx && gz < Nz) {
            s_tile[sy + BLOCK_Y][sx] = u_global[gz * Ny * Nx + halo_gy * Nx + gx];
        } else {
            s_tile[sy + BLOCK_Y][sx] = 0.0f;
        }
    }
    
    // Load corner halos
    if (tx < RADIUS && ty < RADIUS) {
        int halo_gx, halo_gy;
        
        // Top-left
        halo_gx = gx - RADIUS;
        halo_gy = gy - RADIUS;
        if (halo_gx >= 0 && halo_gy >= 0 && halo_gx < Nx && halo_gy < Ny && gz < Nz) {
            s_tile[ty][tx] = u_global[gz * Ny * Nx + halo_gy * Nx + halo_gx];
        } else {
            s_tile[ty][tx] = 0.0f;
        }
        
        // Top-right
        halo_gx = gx + BLOCK_X;
        halo_gy = gy - RADIUS;
        if (halo_gx < Nx && halo_gy >= 0 && halo_gy < Ny && gz < Nz) {
            s_tile[ty][sx + BLOCK_X] = u_global[gz * Ny * Nx + halo_gy * Nx + halo_gx];
        } else {
            s_tile[ty][sx + BLOCK_X] = 0.0f;
        }
        
        // Bottom-left
        halo_gx = gx - RADIUS;
        halo_gy = gy + BLOCK_Y;
        if (halo_gx >= 0 && halo_gy < Ny && halo_gx < Nx && gz < Nz) {
            s_tile[sy + BLOCK_Y][tx] = u_global[gz * Ny * Nx + halo_gy * Nx + halo_gx];
        } else {
            s_tile[sy + BLOCK_Y][tx] = 0.0f;
        }
        
        // Bottom-right
        halo_gx = gx + BLOCK_X;
        halo_gy = gy + BLOCK_Y;
        if (halo_gx < Nx && halo_gy < Ny && gz < Nz) {
            s_tile[sy + BLOCK_Y][sx + BLOCK_X] = u_global[gz * Ny * Nx + halo_gy * Nx + halo_gx];
        } else {
            s_tile[sy + BLOCK_Y][sx + BLOCK_X] = 0.0f;
        }
    }
}

/**
 * Compute XY Laplacian from shared memory tile
 */
__device__ __forceinline__ float laplacian_xy_from_shared(
    const float s_tile[TILE_Y][TILE_X],
    int tx, int ty,
    float inv_hx2, float inv_hy2
) {
    const int sx = tx + RADIUS;
    const int sy = ty + RADIUS;
    
    const float uc = s_tile[sy][sx];
    
    // X-direction
    const float u_xx = (
        d_c0 * uc +
        d_c1 * (s_tile[sy][sx+1] + s_tile[sy][sx-1]) +
        d_c2 * (s_tile[sy][sx+2] + s_tile[sy][sx-2]) +
        d_c3 * (s_tile[sy][sx+3] + s_tile[sy][sx-3]) +
        d_c4 * (s_tile[sy][sx+4] + s_tile[sy][sx-4])
    ) * inv_hx2;
    
    // Y-direction
    const float u_yy = (
        d_c0 * uc +
        d_c1 * (s_tile[sy+1][sx] + s_tile[sy-1][sx]) +
        d_c2 * (s_tile[sy+2][sx] + s_tile[sy-2][sx]) +
        d_c3 * (s_tile[sy+3][sx] + s_tile[sy-3][sx]) +
        d_c4 * (s_tile[sy+4][sx] + s_tile[sy-4][sx])
    ) * inv_hy2;
    
    return u_xx + u_yy;
}

/**
 * Compute Z Laplacian from global memory
 */
__device__ __forceinline__ float laplacian_z_from_global(
    const float* __restrict__ u,
    int gx, int gy, int gz,
    int Nx, int Ny, int Nz,
    float inv_hz2
) {
    const int idx = gz * Ny * Nx + gy * Nx + gx;
    const float uc = u[idx];
    
    const int stride_z = Ny * Nx;
    
    const float u_zz = (
        d_c0 * uc +
        d_c1 * (u[idx + stride_z] + u[idx - stride_z]) +
        d_c2 * (u[idx + 2*stride_z] + u[idx - 2*stride_z]) +
        d_c3 * (u[idx + 3*stride_z] + u[idx - 3*stride_z]) +
        d_c4 * (u[idx + 4*stride_z] + u[idx - 4*stride_z])
    ) * inv_hz2;
    
    return u_zz;
}

/**
 * Single RK4 stage kernel
 * Computes one stage across entire grid
 */
__global__ void rk4_stage_kernel(
    const float* __restrict__ u_in,
    const float* __restrict__ u_base,
    float* __restrict__ u_out,
    float* __restrict__ k_accum,
    float k_weight,
    float alpha,
    float dt_coeff,
    float inv_hx2, float inv_hy2, float inv_hz2,
    int Nz, int Ny, int Nx,
    bool is_first_stage
) {
    const int gx = blockIdx.x * BLOCK_X + threadIdx.x;
    const int gy = blockIdx.y * BLOCK_Y + threadIdx.y;
    const int gz = blockIdx.z;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    
    if (gx >= Nx || gy >= Ny || gz >= Nz) return;
    
    const int idx = gz * Ny * Nx + gy * Nx + gx;
    
    const bool is_interior = (gx >= RADIUS && gx < Nx - RADIUS &&
                              gy >= RADIUS && gy < Ny - RADIUS &&
                              gz >= RADIUS && gz < Nz - RADIUS);
    
    if (!is_interior) {
        u_out[idx] = u_base[idx];
        if (is_first_stage) {
            k_accum[idx] = 0.0f;
        }
        return;
    }
    
    // Shared memory for XY tile
    __shared__ float s_tile[TILE_Y][TILE_X];
    
    // Load XY tile with halos
    load_xy_tile_with_halo(s_tile, u_in, gz, gx, gy, tx, ty, Nx, Ny, Nz);
    __syncthreads();
    
    // Compute Laplacian
    float lap_xy = laplacian_xy_from_shared(s_tile, tx, ty, inv_hx2, inv_hy2);
    float lap_z = laplacian_z_from_global(u_in, gx, gy, gz, Nx, Ny, Nz, inv_hz2);
    float lap = lap_xy + lap_z;
    
    float k = alpha * lap;
    
    // Accumulate k values
    if (is_first_stage) {
        k_accum[idx] = k_weight * k;
    } else {
        k_accum[idx] += k_weight * k;
    }
    
    // Update state
    u_out[idx] = u_base[idx] + dt_coeff * k;
}

/**
 * Final combination kernel
 */
__global__ void rk4_final_kernel(
    const float* __restrict__ u_base,
    const float* __restrict__ k_accum,
    float* __restrict__ u_next,
    float dt_sixth,
    int Nz, int Ny, int Nx
) {
    const int gx = blockIdx.x * BLOCK_X + threadIdx.x;
    const int gy = blockIdx.y * BLOCK_Y + threadIdx.y;
    const int gz = blockIdx.z;
    
    if (gx >= Nx || gy >= Ny || gz >= Nz) return;
    
    const int idx = gz * Ny * Nx + gy * Nx + gx;
    
    const bool is_interior = (gx >= RADIUS && gx < Nx - RADIUS &&
                              gy >= RADIUS && gy < Ny - RADIUS &&
                              gz >= RADIUS && gz < Nz - RADIUS);
    
    if (is_interior) {
        u_next[idx] = u_base[idx] + dt_sixth * k_accum[idx];
    } else {
        u_next[idx] = u_base[idx];
    }
}

/**
 * Host interface function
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

    TORCH_CHECK(Nx >= 2*RADIUS + 1 && Ny >= 2*RADIUS + 1 && Nz >= 2*RADIUS + 1, 
                "All dimensions must be >= 9 for radius-4 stencil.");
    
    // Precompute constants
    const float inv_hx2 = 1.0f / (hx * hx);
    const float inv_hy2 = 1.0f / (hy * hy);
    const float inv_hz2 = 1.0f / (hz * hz);
    const float S = inv_hx2 + inv_hy2 + inv_hz2;
    const float dt = 0.05f / (alpha * S);
    const float dt_half = 0.5f * dt;
    const float dt_sixth = dt / 6.0f;
    
    // Allocate tensors
    auto u_current = u0.clone();
    auto u_next = torch::empty_like(u0);
    auto k_accum = torch::empty_like(u0);
    auto u_stage1 = torch::empty_like(u0);
    auto u_stage2 = torch::empty_like(u0);
    auto u_stage3 = torch::empty_like(u0);
    
    // Configure kernel launch
    dim3 block(BLOCK_X, BLOCK_Y, 1);
    dim3 grid(
        (Nx + BLOCK_X - 1) / BLOCK_X,
        (Ny + BLOCK_Y - 1) / BLOCK_Y,
        Nz
    );
    
    // Time stepping loop
    for (int step = 0; step < n_steps; step++) {
        float* u_curr_ptr = u_current.data_ptr<float>();
        float* u_next_ptr = u_next.data_ptr<float>();
        float* k_accum_ptr = k_accum.data_ptr<float>();
        float* u_stage1_ptr = u_stage1.data_ptr<float>();
        float* u_stage2_ptr = u_stage2.data_ptr<float>();
        float* u_stage3_ptr = u_stage3.data_ptr<float>();
        
        // ===== RK4 STAGE 1 =====
        rk4_stage_kernel<<<grid, block>>>(
            u_curr_ptr,      // u_in: compute from current state
            u_curr_ptr,      // u_base: base for RK4
            u_stage1_ptr,    // u_out: u_base + 0.5*dt*k1
            k_accum_ptr,     // k_accum: initialize with k1
            1.0f,            // k_weight: k1 has weight 1
            alpha,
            dt_half,         // dt_coeff: 0.5*dt
            inv_hx2, inv_hy2, inv_hz2,
            Nz, Ny, Nx,
            true             // is_first_stage
        );
        
        cudaDeviceSynchronize();  // Ensure stage 1 completes before stage 2
        
        // ===== RK4 STAGE 2 =====
        rk4_stage_kernel<<<grid, block>>>(
            u_stage1_ptr,    // u_in: compute from stage 1 result
            u_curr_ptr,      // u_base: base is still original u_current
            u_stage2_ptr,    // u_out: u_base + 0.5*dt*k2
            k_accum_ptr,     // k_accum: add 2*k2
            2.0f,            // k_weight: k2 has weight 2
            alpha,
            dt_half,         // dt_coeff: 0.5*dt
            inv_hx2, inv_hy2, inv_hz2,
            Nz, Ny, Nx,
            false            // is_first_stage
        );
        
        cudaDeviceSynchronize();
        
        // ===== RK4 STAGE 3 =====
        rk4_stage_kernel<<<grid, block>>>(
            u_stage2_ptr,    // u_in: compute from stage 2 result
            u_curr_ptr,      // u_base: base is still original u_current
            u_stage3_ptr,    // u_out: u_base + dt*k3
            k_accum_ptr,     // k_accum: add 2*k3
            2.0f,            // k_weight: k3 has weight 2
            alpha,
            dt,              // dt_coeff: full dt
            inv_hx2, inv_hy2, inv_hz2,
            Nz, Ny, Nx,
            false            // is_first_stage
        );
        
        cudaDeviceSynchronize();
        
        // ===== RK4 STAGE 4 =====
        rk4_stage_kernel<<<grid, block>>>(
            u_stage3_ptr,    // u_in: compute from stage 3 result
            u_curr_ptr,      // u_base: not used (dt_coeff=0)
            u_stage1_ptr,    // u_out: dummy (we don't need this output)
            k_accum_ptr,     // k_accum: add k4
            1.0f,            // k_weight: k4 has weight 1
            alpha,
            0.0f,            // dt_coeff: 0 (don't need output)
            inv_hx2, inv_hy2, inv_hz2,
            Nz, Ny, Nx,
            false            // is_first_stage
        );
        
        cudaDeviceSynchronize();
        
        // ===== FINAL COMBINATION =====
        rk4_final_kernel<<<grid, block>>>(
            u_curr_ptr,
            k_accum_ptr,
            u_next_ptr,
            dt_sixth,
            Nz, Ny, Nx
        );
        
        cudaDeviceSynchronize();
        
        // Swap buffers for next iteration
        std::swap(u_current, u_next);
    }
    
    // Check for errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA kernel error: ") + 
                               cudaGetErrorString(err));
    }
    
    return u_current;
}