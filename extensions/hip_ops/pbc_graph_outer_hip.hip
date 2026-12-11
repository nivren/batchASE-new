#include "pbc_graph_outer_hip.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace {

// 16x16 = 256 threads/block (4 exact wavefronts of 64 on Hygon DCU / CDNA).
constexpr int TILE = 16;
constexpr int BLOCK_THREADS = TILE * TILE;

// Adaptive per-atom edge capacity hint (thread-local, zero-lock).
// Avoids quadratic (n^2 * prod)/16 over-allocation while keeping overflow retries at 0
// in steady-state crystal relaxations.
thread_local double g_edges_per_atom_hint = 32.0;

template <typename T>
__device__ __forceinline__ T get_epsilon() {
    if constexpr (std::is_same_v<T, float>) {
        return static_cast<T>(1e-8f);
    } else if constexpr (std::is_same_v<T, double>) {
        return static_cast<T>(1e-12);
    } else {
        return static_cast<T>(1e-8);
    }
}

__device__ __forceinline__ unsigned long long shfl_u64(
    unsigned long long val,
    int src_lane
) {
    unsigned int lo = static_cast<unsigned int>(val & 0xFFFFFFFFull);
    unsigned int hi = static_cast<unsigned int>(val >> 32);
    lo = __shfl(lo, src_lane);
    hi = __shfl(hi, src_lane);
    return (static_cast<unsigned long long>(hi) << 32) | static_cast<unsigned long long>(lo);
}

// Compute exact replication counts from a 3x3 cell matrix in double precision,
// matching batchase.neighbors.pbc.compute_rep_per_image().
__device__ __forceinline__ void compute_rep_from_cell(
    const double a1x, const double a1y, const double a1z,
    const double a2x, const double a2y, const double a2z,
    const double a3x, const double a3y, const double a3z,
    double radius,
    int pbc_mask,
    int32_t out_rep[3]
) {
    out_rep[0] = 0;
    out_rep[1] = 0;
    out_rep[2] = 0;
    if (pbc_mask == 0) return;

    const double c23x = a2y * a3z - a2z * a3y;
    const double c23y = a2z * a3x - a2x * a3z;
    const double c23z = a2x * a3y - a2y * a3x;
    const double vol = fabs(a1x * c23x + a1y * c23y + a1z * c23z);
    if (vol <= 0.0) return;
    const double inv_vol = 1.0 / vol;

    if (pbc_mask & 1) {
        const double inv_h1 = sqrt(c23x * c23x + c23y * c23y + c23z * c23z) * inv_vol;
        out_rep[0] = static_cast<int32_t>(ceil(radius * inv_h1) * 2.0);
    }
    if (pbc_mask & 2) {
        const double c31x = a3y * a1z - a3z * a1y;
        const double c31y = a3z * a1x - a3x * a1z;
        const double c31z = a3x * a1y - a3y * a1x;
        const double inv_h2 = sqrt(c31x * c31x + c31y * c31y + c31z * c31z) * inv_vol;
        out_rep[1] = static_cast<int32_t>(ceil(radius * inv_h2) * 2.0);
    }
    if (pbc_mask & 4) {
        const double c12x = a1y * a2z - a1z * a2y;
        const double c12y = a1z * a2x - a1x * a2z;
        const double c12z = a1x * a2y - a1y * a2x;
        const double inv_h3 = sqrt(c12x * c12x + c12y * c12y + c12z * c12z) * inv_vol;
        out_rep[2] = static_cast<int32_t>(ceil(radius * inv_h3) * 2.0);
    }
}

// =============================================================================
// Single-pass tiled outer-product PBC radius graph kernel (HIP / Wavefront-64)
// Optimizations (verified via gfx936 ISA & hipprof PMC):
//   1. Uniform early-out for ragged-batch out-of-range tiles.
//   2. Block-uniform Tile AABB shift culling (~90% shifts skipped in 1 scalar branch,
//      mathematically exact for arbitrary unwrapped coordinates and triclinic cells).
//   3. Single-pass wavefront-aggregated emission (eliminates Phase 1 + Phase 2 2x
//      recomputation on the ~96% non-empty blocks).
//   4. Direct contiguous [E, 3] unit_cell output in target scalar_t (eliminates
//      3x int32->scalar casts and PyTorch CatArrayBatchedCopy_contig stack).
//   5. #pragma unroll 1 + LDS-cached cell/AABB constants to eliminate dcc's dead
//      16x unroll and bring SGPR spills from 71 down to 0.
//   6. Optional fused in-kernel rep computation (COMPUTE_REP=true).
// =============================================================================
template <typename scalar_t, bool COMPUTE_REP>
__global__ __launch_bounds__(BLOCK_THREADS)
void radius_graph_pbc_emit_hip_kernel(
    const scalar_t* __restrict__ pos,
    const int64_t* __restrict__ img_offset,
    const int64_t* __restrict__ natoms,
    const scalar_t* __restrict__ cell,
    const int32_t* __restrict__ rep,
    scalar_t radius,
    scalar_t radius_sq,
    int pbc_mask,
    int batch_size,
    int64_t* __restrict__ edge_src,
    int64_t* __restrict__ edge_dst,
    scalar_t* __restrict__ edge_unit_cell,
    unsigned long long* __restrict__ global_edge_count,
    unsigned long long* __restrict__ num_neighbors_image,
    int64_t max_edges
) {
    __shared__ scalar_t pos_i[TILE * 3];
    __shared__ scalar_t pos_j[TILE * 3];
    __shared__ scalar_t s_cell[9];
    __shared__ scalar_t s_lo[3];
    __shared__ scalar_t s_hi[3];
    __shared__ int32_t s_rep[3];
    __shared__ unsigned int s_block_count;

    const int b = static_cast<int>(blockIdx.z);
    if (b >= batch_size) return;

    const int n = static_cast<int>(natoms[b]);
    const int i_base = static_cast<int>(blockIdx.x) * TILE;
    const int j_base = static_cast<int>(blockIdx.y) * TILE;
    if (i_base >= n || j_base >= n) return;

    const int64_t offset = img_offset[b];
    const int i_local = i_base + static_cast<int>(threadIdx.x);
    const int j_local = j_base + static_cast<int>(threadIdx.y);
    const int linear_tid = static_cast<int>(threadIdx.y) * TILE + static_cast<int>(threadIdx.x);

    // Cooperative load of tile positions into LDS
    if (threadIdx.y == 0 && i_local < n) {
        const int64_t ig = offset + i_local;
        pos_i[threadIdx.x * 3 + 0] = pos[ig * 3 + 0];
        pos_i[threadIdx.x * 3 + 1] = pos[ig * 3 + 1];
        pos_i[threadIdx.x * 3 + 2] = pos[ig * 3 + 2];
    }
    if (threadIdx.x == 0 && j_local < n) {
        const int64_t jg = offset + j_local;
        pos_j[threadIdx.y * 3 + 0] = pos[jg * 3 + 0];
        pos_j[threadIdx.y * 3 + 1] = pos[jg * 3 + 1];
        pos_j[threadIdx.y * 3 + 2] = pos[jg * 3 + 2];
    }

    // Cooperative load of 3x3 cell matrix into LDS (keeps SGPR count low)
    if (linear_tid < 9) {
        s_cell[linear_tid] = cell[b * 9 + linear_tid];
    }
    if constexpr (!COMPUTE_REP) {
        if (linear_tid < 3) {
            s_rep[linear_tid] = rep[b * 3 + linear_tid];
        }
    }
    __syncthreads();

    // Thread 0 computes tile AABB bounds and (optionally) rep factors in LDS
    if (linear_tid == 0) {
        s_block_count = 0u;

        if constexpr (COMPUTE_REP) {
            int32_t r_tmp[3];
            compute_rep_from_cell(
                static_cast<double>(s_cell[0]), static_cast<double>(s_cell[1]), static_cast<double>(s_cell[2]),
                static_cast<double>(s_cell[3]), static_cast<double>(s_cell[4]), static_cast<double>(s_cell[5]),
                static_cast<double>(s_cell[6]), static_cast<double>(s_cell[7]), static_cast<double>(s_cell[8]),
                static_cast<double>(radius),
                pbc_mask,
                r_tmp
            );
            s_rep[0] = r_tmp[0];
            s_rep[1] = r_tmp[1];
            s_rep[2] = r_tmp[2];
        }

        const int i_cnt = (n - i_base < TILE) ? (n - i_base) : TILE;
        const int j_cnt = (n - j_base < TILE) ? (n - j_base) : TILE;

        scalar_t min_ix = pos_i[0], max_ix = pos_i[0];
        scalar_t min_iy = pos_i[1], max_iy = pos_i[1];
        scalar_t min_iz = pos_i[2], max_iz = pos_i[2];
        #pragma unroll 1
        for (int k = 1; k < i_cnt; ++k) {
            const scalar_t x = pos_i[k * 3 + 0];
            const scalar_t y = pos_i[k * 3 + 1];
            const scalar_t z = pos_i[k * 3 + 2];
            if (x < min_ix) min_ix = x;
            if (x > max_ix) max_ix = x;
            if (y < min_iy) min_iy = y;
            if (y > max_iy) max_iy = y;
            if (z < min_iz) min_iz = z;
            if (z > max_iz) max_iz = z;
        }

        scalar_t min_jx = pos_j[0], max_jx = pos_j[0];
        scalar_t min_jy = pos_j[1], max_jy = pos_j[1];
        scalar_t min_jz = pos_j[2], max_jz = pos_j[2];
        #pragma unroll 1
        for (int k = 1; k < j_cnt; ++k) {
            const scalar_t x = pos_j[k * 3 + 0];
            const scalar_t y = pos_j[k * 3 + 1];
            const scalar_t z = pos_j[k * 3 + 2];
            if (x < min_jx) min_jx = x;
            if (x > max_jx) max_jx = x;
            if (y < min_jy) min_jy = y;
            if (y > max_jy) max_jy = y;
            if (z < min_jz) min_jz = z;
            if (z > max_jz) max_jz = z;
        }

        // Small positive safety pad prevents FP boundary false negatives.
        const scalar_t r_pad = radius * static_cast<scalar_t>(1.0 + 1e-5) + static_cast<scalar_t>(1e-5);
        s_lo[0] = (min_ix - max_jx) - r_pad;
        s_hi[0] = (max_ix - min_jx) + r_pad;
        s_lo[1] = (min_iy - max_jy) - r_pad;
        s_hi[1] = (max_iy - min_jy) + r_pad;
        s_lo[2] = (min_iz - max_jz) - r_pad;
        s_hi[2] = (max_iz - min_jz) + r_pad;
    }
    __syncthreads();

    const bool active = (i_local < n) && (j_local < n);
    const int64_t i_global = offset + i_local;
    const int64_t j_global = offset + j_local;
    const bool same_atom = (i_local == j_local);

    scalar_t base_dx = 0, base_dy = 0, base_dz = 0;
    if (active) {
        base_dx = pos_i[threadIdx.x * 3 + 0] - pos_j[threadIdx.y * 3 + 0];
        base_dy = pos_i[threadIdx.x * 3 + 1] - pos_j[threadIdx.y * 3 + 1];
        base_dz = pos_i[threadIdx.x * 3 + 2] - pos_j[threadIdx.y * 3 + 2];
    }

    const int32_t rep_x = s_rep[0];
    const int32_t rep_y = s_rep[1];
    const int32_t rep_z = s_rep[2];

    const scalar_t eps = get_epsilon<scalar_t>();
    const int lane = linear_tid & (warpSize - 1);
    const uint64_t lanemask_lt = (1ULL << lane) - 1ULL;

    // Single-pass loop with block-uniform Tile AABB culling and wavefront aggregation
    #pragma unroll 1
    for (int32_t rx = -rep_x; rx <= rep_x; ++rx) {
        const scalar_t rx_s = static_cast<scalar_t>(rx);
        const scalar_t rx_x = rx_s * s_cell[0];
        const scalar_t rx_y = rx_s * s_cell[1];
        const scalar_t rx_z = rx_s * s_cell[2];

        #pragma unroll 1
        for (int32_t ry = -rep_y; ry <= rep_y; ++ry) {
            const scalar_t ry_s = static_cast<scalar_t>(ry);
            const scalar_t rxy_x = rx_x + ry_s * s_cell[3];
            const scalar_t rxy_y = rx_y + ry_s * s_cell[4];
            const scalar_t rxy_z = rx_z + ry_s * s_cell[5];
            const bool rx_ry_zero = (rx == 0) && (ry == 0);

            #pragma unroll 1
            for (int32_t rz = -rep_z; rz <= rep_z; ++rz) {
                const scalar_t rz_s = static_cast<scalar_t>(rz);
                const scalar_t sx = rxy_x + rz_s * s_cell[6];
                const scalar_t sy = rxy_y + rz_s * s_cell[7];
                const scalar_t sz = rxy_z + rz_s * s_cell[8];

                // Block-uniform AABB shift rejection: all 64 lanes take identical branch
                if (sx < s_lo[0] || sx > s_hi[0] ||
                    sy < s_lo[1] || sy > s_hi[1] ||
                    sz < s_lo[2] || sz > s_hi[2]) {
                    continue;
                }

                bool is_valid = false;
                if (active) {
                    const scalar_t dx = base_dx - sx;
                    const scalar_t dy = base_dy - sy;
                    const scalar_t dz = base_dz - sz;
                    const scalar_t d2 = dx * dx + dy * dy + dz * dz;
                    const bool is_self_loop = same_atom && rx_ry_zero && (rz == 0);
                    is_valid = (d2 <= radius_sq) && (d2 > eps) && !is_self_loop;
                }

                const uint64_t ballot = static_cast<uint64_t>(__ballot(is_valid));
                if (ballot == 0ULL) continue;

                const int warp_cnt = __popcll(ballot);
                const int lane_off = __popcll(ballot & lanemask_lt);
                const int leader_lane = __ffsll(static_cast<unsigned long long>(ballot)) - 1;

                unsigned long long base_gidx = 0ull;
                if (lane == leader_lane) {
                    base_gidx = atomicAdd(
                        global_edge_count,
                        static_cast<unsigned long long>(warp_cnt)
                    );
                    atomicAdd(&s_block_count, static_cast<unsigned int>(warp_cnt));
                }
                base_gidx = shfl_u64(base_gidx, leader_lane);

                if (is_valid) {
                    const unsigned long long gidx =
                        base_gidx + static_cast<unsigned long long>(lane_off);
                    if (gidx < static_cast<unsigned long long>(max_edges)) {
                        edge_src[gidx] = j_global;
                        edge_dst[gidx] = i_global;
                        const unsigned long long uc_off = gidx * 3ull;
                        edge_unit_cell[uc_off + 0ull] = rx_s;
                        edge_unit_cell[uc_off + 1ull] = ry_s;
                        edge_unit_cell[uc_off + 2ull] = rz_s;
                    }
                }
            }
        }
    }

    __syncthreads();
    if (linear_tid == 0 && s_block_count > 0u) {
        atomicAdd(
            num_neighbors_image + b,
            static_cast<unsigned long long>(s_block_count)
        );
    }
}

// Fast coalesced 1-pass pack of edge_src[E] and edge_dst[E] into contiguous [2, E].
// Replaces PyTorch torch::stack (CatArrayBatchedCopy_contig) which was ~2.4x slower
// than the entire PBC kernel on DCU.
__global__ void pack_edge_index_hip_kernel(
    const int64_t* __restrict__ src,
    const int64_t* __restrict__ dst,
    int64_t* __restrict__ out_row0,
    int64_t* __restrict__ out_row1,
    int64_t n
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        out_row0[idx] = src[idx];
        out_row1[idx] = dst[idx];
    }
}

template <typename scalar_t, bool COMPUTE_REP>
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
radius_graph_pbc_outer_hip_template(
    torch::Tensor pos,
    torch::Tensor natoms,
    torch::Tensor img_offset,
    torch::Tensor cell,
    const int32_t* rep_ptr,
    int pbc_mask,
    double radius
) {
    const auto device = pos.device();
    const at::cuda::CUDAGuard device_guard(device);
    hipStream_t stream = at::cuda::getCurrentCUDAStream(device.index()).stream();

    const int batch_size = static_cast<int>(natoms.size(0));
    const int64_t sum_natoms = pos.size(0);
    const scalar_t radius_s = static_cast<scalar_t>(radius);
    const scalar_t radius_sq = static_cast<scalar_t>(radius * radius);

    const auto options_int64 = torch::TensorOptions().dtype(torch::kInt64).device(device);
    const auto options_scalar = torch::TensorOptions().dtype(pos.dtype()).device(device);

    // Copy small [B] natoms metadata to host for grid sizing (e.g., 256 bytes for B=32)
    auto natoms_cpu = natoms.to(torch::kCPU);
    auto natoms_acc = natoms_cpu.accessor<int64_t, 1>();
    int64_t max_n = 0;
    for (int b = 0; b < batch_size; ++b) {
        if (natoms_acc[b] > max_n) max_n = natoms_acc[b];
    }

    // Linear physics-informed capacity estimate with thread-local adaptive hint.
    int64_t capacity = static_cast<int64_t>(
        std::ceil(static_cast<double>(sum_natoms) * g_edges_per_atom_hint)
    );
    capacity = std::max<int64_t>(capacity, std::max<int64_t>(sum_natoms * 16, 1024));

    const dim3 grid(
        static_cast<unsigned int>((max_n + TILE - 1) / TILE),
        static_cast<unsigned int>((max_n + TILE - 1) / TILE),
        static_cast<unsigned int>(batch_size)
    );
    const dim3 block(TILE, TILE, 1);

    torch::Tensor edge_src;
    torch::Tensor edge_dst;
    torch::Tensor edge_unit_cell;
    torch::Tensor global_edge_count = torch::zeros({1}, options_int64);
    torch::Tensor num_neighbors_image = torch::zeros({batch_size}, options_int64);

    int64_t actual_edges = 0;
    // At most 2 attempts: initial tight estimate, plus exact-size retry if dense cells overflowed.
    for (int attempt = 0; attempt < 2; ++attempt) {
        edge_src = torch::empty({capacity}, options_int64);
        edge_dst = torch::empty({capacity}, options_int64);
        edge_unit_cell = torch::empty({capacity, 3}, options_scalar);
        if (attempt > 0) {
            global_edge_count.zero_();
            num_neighbors_image.zero_();
        }

        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(radius_graph_pbc_emit_hip_kernel<scalar_t, COMPUTE_REP>),
            grid,
            block,
            0,
            stream,
            pos.data_ptr<scalar_t>(),
            img_offset.data_ptr<int64_t>(),
            natoms.data_ptr<int64_t>(),
            cell.data_ptr<scalar_t>(),
            rep_ptr,
            radius_s,
            radius_sq,
            pbc_mask,
            batch_size,
            edge_src.data_ptr<int64_t>(),
            edge_dst.data_ptr<int64_t>(),
            edge_unit_cell.data_ptr<scalar_t>(),
            reinterpret_cast<unsigned long long*>(global_edge_count.data_ptr<int64_t>()),
            reinterpret_cast<unsigned long long*>(num_neighbors_image.data_ptr<int64_t>()),
            capacity
        );

        hipError_t err = hipGetLastError();
        TORCH_CHECK(
            err == hipSuccess,
            "radius_graph_pbc_emit_hip_kernel launch failed: ",
            hipGetErrorString(err)
        );

        actual_edges = global_edge_count.item<int64_t>();
        if (actual_edges <= capacity) {
            break;
        }
        TORCH_CHECK(
            attempt == 0,
            "radius_graph_pbc_outer_hip overflowed capacity after exact reallocation: actual=",
            actual_edges,
            " capacity=",
            capacity
        );
        capacity = actual_edges;
    }

    // Smoothly adapt thread-local capacity hint for subsequent relaxation steps
    if (actual_edges > 0 && sum_natoms > 0) {
        const double observed = (static_cast<double>(actual_edges) / static_cast<double>(sum_natoms)) * 1.25;
        const double clamped = std::clamp(observed, 16.0, 256.0);
        if (clamped > g_edges_per_atom_hint) {
            g_edges_per_atom_hint = clamped;
        } else {
            g_edges_per_atom_hint = 0.75 * g_edges_per_atom_hint + 0.25 * clamped;
        }
    }

    if (actual_edges == 0) {
        torch::Tensor empty_idx = torch::empty({2, 0}, options_int64);
        torch::Tensor empty_uc = torch::empty({0, 3}, options_scalar);
        return std::make_tuple(empty_idx, empty_uc, num_neighbors_image);
    }

    // Fast coalesced pack into contiguous [2, actual_edges]
    torch::Tensor edge_index = torch::empty({2, actual_edges}, options_int64);
    const int pack_threads = 256;
    const unsigned int pack_blocks = static_cast<unsigned int>((actual_edges + pack_threads - 1) / pack_threads);
    hipLaunchKernelGGL(
        pack_edge_index_hip_kernel,
        dim3(pack_blocks, 1, 1),
        dim3(pack_threads, 1, 1),
        0,
        stream,
        edge_src.data_ptr<int64_t>(),
        edge_dst.data_ptr<int64_t>(),
        edge_index.data_ptr<int64_t>(),
        edge_index.data_ptr<int64_t>() + actual_edges,
        actual_edges
    );
    hipError_t pack_err = hipGetLastError();
    TORCH_CHECK(
        pack_err == hipSuccess,
        "pack_edge_index_hip_kernel launch failed: ",
        hipGetErrorString(pack_err)
    );

    // edge_unit_cell.slice(0, 0, actual_edges) is already 100% contiguous [E, 3].
    // Only clone if huge excess capacity was allocated (e.g., sudden drop in density).
    torch::Tensor unit_cell_out = edge_unit_cell.slice(0, 0, actual_edges);
    if (capacity > actual_edges * 4 && capacity > 65536) {
        unit_cell_out = unit_cell_out.clone();
    }

    return std::make_tuple(edge_index, unit_cell_out, num_neighbors_image);
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
radius_graph_pbc_outer_hip_impl(
    torch::Tensor pos,
    torch::Tensor natoms,
    torch::Tensor img_offset,
    torch::Tensor cell,
    torch::Tensor rep,
    double radius
) {
    if (pos.dtype() == torch::kFloat32) {
        return radius_graph_pbc_outer_hip_template<float, false>(
            pos, natoms, img_offset, cell, rep.data_ptr<int32_t>(), 0, radius
        );
    } else if (pos.dtype() == torch::kFloat64) {
        return radius_graph_pbc_outer_hip_template<double, false>(
            pos, natoms, img_offset, cell, rep.data_ptr<int32_t>(), 0, radius
        );
    }
    TORCH_CHECK(false, "Unsupported dtype: only float32 and float64 are supported");
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
radius_graph_pbc_outer_hip_with_pbc_impl(
    torch::Tensor pos,
    torch::Tensor natoms,
    torch::Tensor img_offset,
    torch::Tensor cell,
    int pbc_mask,
    double radius
) {
    if (pos.dtype() == torch::kFloat32) {
        return radius_graph_pbc_outer_hip_template<float, true>(
            pos, natoms, img_offset, cell, nullptr, pbc_mask, radius
        );
    } else if (pos.dtype() == torch::kFloat64) {
        return radius_graph_pbc_outer_hip_template<double, true>(
            pos, natoms, img_offset, cell, nullptr, pbc_mask, radius
        );
    }
    TORCH_CHECK(false, "Unsupported dtype: only float32 and float64 are supported");
}
