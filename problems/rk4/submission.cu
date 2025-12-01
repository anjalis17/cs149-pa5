#include <torch/extension.h>
#include <cuda_runtime.h>

#define RADIUS 4

__constant__ float d_c0 = -205.0f / 72.0f;
__constant__ float d_c1 = 8.0f / 5.0f;
__constant__ float d_c2 = -1.0f / 5.0f;
__constant__ float d_c3 = 8.0f / 315.0f;
__constant__ float d_c4 = -1.0f / 560.0f;

#define TILE_X 32
#define TILE_Y 8
#define TILE_Z 4

#define SHARED_X (TILE_X + 2*RADIUS)
#define SHARED_Y (TILE_Y + 2*RADIUS)
#define SHARED_Z (TILE_Z + 2*RADIUS)

__device__ __forceinline__ float compute_laplacian_shared(
    float s_tile[SHARED_Z][SHARED_Y][SHARED_X],
    int tz, int ty, int tx,
    float inv_hx2, float inv_hy2, float inv_hz2
) {
    const float uc = s_tile[tz+RADIUS][ty+RADIUS][tx+RADIUS];
    
    const float u_xx = fmaf(d_c4,
                       s_tile[tz+RADIUS][ty+RADIUS][tx+0] + s_tile[tz+RADIUS][ty+RADIUS][tx+8],
                       fmaf(d_c3,
                       s_tile[tz+RADIUS][ty+RADIUS][tx+1] + s_tile[tz+RADIUS][ty+RADIUS][tx+7],
                       fmaf(d_c2,
                       s_tile[tz+RADIUS][ty+RADIUS][tx+2] + s_tile[tz+RADIUS][ty+RADIUS][tx+6],
                       fmaf(d_c1,
                       s_tile[tz+RADIUS][ty+RADIUS][tx+3] + s_tile[tz+RADIUS][ty+RADIUS][tx+5],
                       d_c0 * uc)))) * inv_hx2;
    
    const float u_yy = fmaf(d_c4,
                       s_tile[tz+RADIUS][ty+0][tx+RADIUS] + s_tile[tz+RADIUS][ty+8][tx+RADIUS],
                       fmaf(d_c3,
                       s_tile[tz+RADIUS][ty+1][tx+RADIUS] + s_tile[tz+RADIUS][ty+7][tx+RADIUS],
                       fmaf(d_c2,
                       s_tile[tz+RADIUS][ty+2][tx+RADIUS] + s_tile[tz+RADIUS][ty+6][tx+RADIUS],
                       fmaf(d_c1,
                       s_tile[tz+RADIUS][ty+3][tx+RADIUS] + s_tile[tz+RADIUS][ty+5][tx+RADIUS],
                       d_c0 * uc)))) * inv_hy2;
    
    const float u_zz = fmaf(d_c4,
                       s_tile[tz+0][ty+RADIUS][tx+RADIUS] + s_tile[tz+8][ty+RADIUS][tx+RADIUS],
                       fmaf(d_c3,
                       s_tile[tz+1][ty+RADIUS][tx+RADIUS] + s_tile[tz+7][ty+RADIUS][tx+RADIUS],
                       fmaf(d_c2,
                       s_tile[tz+2][ty+RADIUS][tx+RADIUS] + s_tile[tz+6][ty+RADIUS][tx+RADIUS],
                       fmaf(d_c1,
                       s_tile[tz+3][ty+RADIUS][tx+RADIUS] + s_tile[tz+5][ty+RADIUS][tx+RADIUS],
                       d_c0 * uc)))) * inv_hz2;
    
    return u_xx + u_yy + u_zz;
}

/**
 * Properly load tile with complete halo coverage
 * Each thread may load multiple cells to ensure full coverage
 */
__device__ void load_tile_with_halos(
    const float* __restrict__ u,
    float s_tile[SHARED_Z][SHARED_Y][SHARED_X],
    int gx, int gy, int gz,
    int tx, int ty, int tz,
    int Nx, int Ny, int Nz
) {
    // Calculate how many cells each thread needs to load
    // Total cells in shared memory: SHARED_X * SHARED_Y * SHARED_Z
    // Total threads: TILE_X * TILE_Y * TILE_Z
    
    const int total_cells = SHARED_X * SHARED_Y * SHARED_Z;
    const int total_threads = TILE_X * TILE_Y * TILE_Z;
    const int cells_per_thread = (total_cells + total_threads - 1) / total_threads;
    
    const int tid = tz * TILE_Y * TILE_X + ty * TILE_X + tx;
    
    // Each thread loads cells_per_thread elements
    for (int i = 0; i < cells_per_thread; i++) {
        int cell_idx = tid + i * total_threads;
        if (cell_idx >= total_cells) break;
        
        // Convert linear index to 3D shared memory coordinates
        int sx = cell_idx % SHARED_X;
        int sy = (cell_idx / SHARED_X) % SHARED_Y;
        int sz = cell_idx / (SHARED_X * SHARED_Y);
        
        // Convert to global coordinates
        int global_x = blockIdx.x * TILE_X + sx - RADIUS;
        int global_y = blockIdx.y * TILE_Y + sy - RADIUS;
        int global_z = blockIdx.z * TILE_Z + sz - RADIUS;
        
        // Bounds check and load
        if (global_x >= 0 && global_x < Nx &&
            global_y >= 0 && global_y < Ny &&
            global_z >= 0 && global_z < Nz) {
            s_tile[sz][sy][sx] = __ldg(&u[global_z * Ny * Nx + global_y * Nx + global_x]);
        } else {
            s_tile[sz][sy][sx] = 0.0f;  // Padding for out-of-bounds
        }
    }
}

__global__ void rk4_stage_shared(
    const float* __restrict__ u_in,
    const float* __restrict__ u_current,
    float* __restrict__ u_out,
    float* __restrict__ k_out,
    float alpha,
    float dt_coeff,
    float inv_hx2,
    float inv_hy2,
    float inv_hz2,
    int Nz, int Ny, int Nx
) {
    __shared__ float s_tile[SHARED_Z][SHARED_Y][SHARED_X];
    
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tz = threadIdx.z;
    
    const int gx = blockIdx.x * TILE_X + tx;
    const int gy = blockIdx.y * TILE_Y + ty;
    const int gz = blockIdx.z * TILE_Z + tz;
    
    // Load entire tile with halos cooperatively
    load_tile_with_halos(u_in, s_tile, gx, gy, gz, tx, ty, tz, Nx, Ny, Nz);
    __syncthreads();
    
    if (gx >= Nx || gy >= Ny || gz >= Nz) return;
    
    const int idx = gz * Ny * Nx + gy * Nx + gx;
    
    const bool interior = (gx >= RADIUS && gx < Nx - RADIUS &&
                          gy >= RADIUS && gy < Ny - RADIUS &&
                          gz >= RADIUS && gz < Nz - RADIUS);
    
    if (!interior) {
        k_out[idx] = 0.0f;
        u_out[idx] = __ldg(&u_current[idx]);
        return;
    }
    
    // Compute Laplacian from shared memory
    float lap = compute_laplacian_shared(s_tile, tz, ty, tx, inv_hx2, inv_hy2, inv_hz2);
    float k = alpha * lap;
    
    k_out[idx] = k;
    u_out[idx] = __ldg(&u_current[idx]) + dt_coeff * k;
}

__global__ void rk4_final_shared(
    const float* __restrict__ u_stage3,
    const float* __restrict__ u_current,
    const float* __restrict__ k1,
    const float* __restrict__ k2,
    const float* __restrict__ k3,
    float* __restrict__ u_next,
    float alpha,
    float dt_over_6,
    float inv_hx2,
    float inv_hy2,
    float inv_hz2,
    int Nz, int Ny, int Nx
) {
    __shared__ float s_tile[SHARED_Z][SHARED_Y][SHARED_X];
    
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tz = threadIdx.z;
    
    const int gx = blockIdx.x * TILE_X + tx;
    const int gy = blockIdx.y * TILE_Y + ty;
    const int gz = blockIdx.z * TILE_Z + tz;
    
    load_tile_with_halos(u_stage3, s_tile, gx, gy, gz, tx, ty, tz, Nx, Ny, Nz);
    __syncthreads();
    
    if (gx >= Nx || gy >= Ny || gz >= Nz) return;
    
    const int idx = gz * Ny * Nx + gy * Nx + gx;
    
    const bool interior = (gx >= RADIUS && gx < Nx - RADIUS &&
                          gy >= RADIUS && gy < Ny - RADIUS &&
                          gz >= RADIUS && gz < Nz - RADIUS);
    
    if (!interior) {
        u_next[idx] = __ldg(&u_current[idx]);
        return;
    }
    
    float lap4 = compute_laplacian_shared(s_tile, tz, ty, tx, inv_hx2, inv_hy2, inv_hz2);
    float k4 = alpha * lap4;
    
    float k1_val = __ldg(&k1[idx]);
    float k2_val = __ldg(&k2[idx]);
    float k3_val = __ldg(&k3[idx]);
    
    float k_sum = k1_val + 2.0f*k2_val + 2.0f*k3_val + k4;
    u_next[idx] = __ldg(&u_current[idx]) + dt_over_6 * k_sum;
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
                "All dimensions must be >= 9 for radius-4 stencil.");
    
    const float inv_hx2 = 1.0f / (hx * hx);
    const float inv_hy2 = 1.0f / (hy * hy);
    const float inv_hz2 = 1.0f / (hz * hz);
    const float S = inv_hx2 + inv_hy2 + inv_hz2;
    const float dt = 0.05f / (alpha * S);
    const float dt_over_6 = dt / 6.0f;
    
    auto u_current = u0.clone();
    auto u_next = torch::empty_like(u0);
    auto k1 = torch::empty_like(u0);
    auto k2 = torch::empty_like(u0);
    auto k3 = torch::empty_like(u0);
    auto u_stage1 = torch::empty_like(u0);
    auto u_stage2 = torch::empty_like(u0);
    auto u_stage3 = torch::empty_like(u0);
    
    dim3 block(TILE_X, TILE_Y, TILE_Z);
    dim3 grid(
        (Nx + TILE_X - 1) / TILE_X,
        (Ny + TILE_Y - 1) / TILE_Y,
        (Nz + TILE_Z - 1) / TILE_Z
    );
    
    for (int step = 0; step < n_steps; step++) {
        float* u_curr_ptr = u_current.data_ptr<float>();
        float* u_next_ptr = u_next.data_ptr<float>();
        float* k1_ptr = k1.data_ptr<float>();
        float* k2_ptr = k2.data_ptr<float>();
        float* k3_ptr = k3.data_ptr<float>();
        float* u_stage1_ptr = u_stage1.data_ptr<float>();
        float* u_stage2_ptr = u_stage2.data_ptr<float>();
        float* u_stage3_ptr = u_stage3.data_ptr<float>();
        
        rk4_stage_shared<<<grid, block>>>(
            u_curr_ptr, u_curr_ptr, u_stage1_ptr, k1_ptr,
            alpha, 0.5f * dt,
            inv_hx2, inv_hy2, inv_hz2,
            Nz, Ny, Nx
        );
        
        rk4_stage_shared<<<grid, block>>>(
            u_stage1_ptr, u_curr_ptr, u_stage2_ptr, k2_ptr,
            alpha, 0.5f * dt,
            inv_hx2, inv_hy2, inv_hz2,
            Nz, Ny, Nx
        );
        
        rk4_stage_shared<<<grid, block>>>(
            u_stage2_ptr, u_curr_ptr, u_stage3_ptr, k3_ptr,
            alpha, dt,
            inv_hx2, inv_hy2, inv_hz2,
            Nz, Ny, Nx
        );
        
        rk4_final_shared<<<grid, block>>>(
            u_stage3_ptr, u_curr_ptr, k1_ptr, k2_ptr, k3_ptr, u_next_ptr,
            alpha, dt_over_6,
            inv_hx2, inv_hy2, inv_hz2,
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