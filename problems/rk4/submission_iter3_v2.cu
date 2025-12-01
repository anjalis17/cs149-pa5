#include <torch/extension.h>
#include <cuda_runtime.h>

#define RADIUS 4

__constant__ float d_c[5] = {
    -205.0f / 72.0f,
    8.0f / 5.0f,
    -1.0f / 5.0f,
    8.0f / 315.0f,
    -1.0f / 560.0f
};

__device__ __forceinline__ float compute_laplacian_optimized(
    const float* __restrict__ u,
    const int idx,
    const int Nx,
    const int Ny,
    const float inv_hx2,
    const float inv_hy2,
    const float inv_hz2
) {
    const float center = __ldg(&u[idx]);
    const int stride_y = Nx;
    const int stride_z = Ny * Nx;
    
    float lap_x = d_c[0] * center;
    lap_x += d_c[1] * (__ldg(&u[idx - 1]) + __ldg(&u[idx + 1]));
    lap_x += d_c[2] * (__ldg(&u[idx - 2]) + __ldg(&u[idx + 2]));
    lap_x += d_c[3] * (__ldg(&u[idx - 3]) + __ldg(&u[idx + 3]));
    lap_x += d_c[4] * (__ldg(&u[idx - 4]) + __ldg(&u[idx + 4]));
    lap_x *= inv_hx2;
    
    float lap_y = d_c[0] * center;
    lap_y += d_c[1] * (__ldg(&u[idx - stride_y]) + __ldg(&u[idx + stride_y]));
    lap_y += d_c[2] * (__ldg(&u[idx - 2*stride_y]) + __ldg(&u[idx + 2*stride_y]));
    lap_y += d_c[3] * (__ldg(&u[idx - 3*stride_y]) + __ldg(&u[idx + 3*stride_y]));
    lap_y += d_c[4] * (__ldg(&u[idx - 4*stride_y]) + __ldg(&u[idx + 4*stride_y]));
    lap_y *= inv_hy2;
    
    float lap_z = d_c[0] * center;
    lap_z += d_c[1] * (__ldg(&u[idx - stride_z]) + __ldg(&u[idx + stride_z]));
    lap_z += d_c[2] * (__ldg(&u[idx - 2*stride_z]) + __ldg(&u[idx + 2*stride_z]));
    lap_z += d_c[3] * (__ldg(&u[idx - 3*stride_z]) + __ldg(&u[idx + 3*stride_z]));
    lap_z += d_c[4] * (__ldg(&u[idx - 4*stride_z]) + __ldg(&u[idx + 4*stride_z]));
    lap_z *= inv_hz2;
    
    return lap_x + lap_y + lap_z;
}

__global__ void __launch_bounds__(512)
rk4_stage_fused(
    const float* __restrict__ u_in,
    const float* __restrict__ u_current,
    float* __restrict__ u_out,
    float* __restrict__ k_sum,
    const float k_weight,
    const float alpha,
    const float dt_coeff,
    const float inv_hx2,
    const float inv_hy2,
    const float inv_hz2,
    const int Nz,
    const int Ny,
    const int Nx,
    const bool is_first_stage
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
        const float lap = compute_laplacian_optimized(
            u_in, idx, Nx, Ny, inv_hx2, inv_hy2, inv_hz2
        );
        
        const float k = alpha * lap;
        
        if (is_first_stage) {
            k_sum[idx] = k_weight * k;
        } else {
            k_sum[idx] = __ldg(&k_sum[idx]) + k_weight * k;
        }
        
        u_out[idx] = __ldg(&u_current[idx]) + dt_coeff * k;
        
    } else {
        u_out[idx] = __ldg(&u_current[idx]);
        if (is_first_stage) {
            k_sum[idx] = 0.0f;
        }
    }
}

__global__ void __launch_bounds__(512)
rk4_final_combination(
    const float* __restrict__ u_current,
    const float* __restrict__ k_sum,
    float* __restrict__ u_next,
    const float dt_over_6,
    const int Nz,
    const int Ny,
    const int Nx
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
    TORCH_CHECK(u0.is_contiguous(), "u0 must be contiguous");
    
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
    auto k_sum = torch::empty_like(u0);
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
        float* u_curr_ptr = u_current.data_ptr<float>();
        float* u_next_ptr = u_next.data_ptr<float>();
        float* k_sum_ptr = k_sum.data_ptr<float>();
        float* u_stage1_ptr = u_stage1.data_ptr<float>();
        float* u_stage2_ptr = u_stage2.data_ptr<float>();
        float* u_stage3_ptr = u_stage3.data_ptr<float>();
        
        rk4_stage_fused<<<grid, block>>>(
            u_curr_ptr, u_curr_ptr, u_stage1_ptr, k_sum_ptr,
            1.0f, alpha, 0.5f * dt,
            inv_hx2, inv_hy2, inv_hz2,
            Nz, Ny, Nx, true
        );
        
        rk4_stage_fused<<<grid, block>>>(
            u_stage1_ptr, u_curr_ptr, u_stage2_ptr, k_sum_ptr,
            2.0f, alpha, 0.5f * dt,
            inv_hx2, inv_hy2, inv_hz2,
            Nz, Ny, Nx, false
        );
        
        rk4_stage_fused<<<grid, block>>>(
            u_stage2_ptr, u_curr_ptr, u_stage3_ptr, k_sum_ptr,
            2.0f, alpha, dt,
            inv_hx2, inv_hy2, inv_hz2,
            Nz, Ny, Nx, false
        );
        
        rk4_stage_fused<<<grid, block>>>(
            u_stage3_ptr, u_curr_ptr, u_stage1_ptr, k_sum_ptr,
            1.0f, alpha, 0.0f,
            inv_hx2, inv_hy2, inv_hz2,
            Nz, Ny, Nx, false
        );
        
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