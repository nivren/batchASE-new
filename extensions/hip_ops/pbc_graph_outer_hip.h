#pragma once

#include <torch/extension.h>
#include <tuple>

// ============================================================================
// C++ Interface Layer (HIP / Hygon DCU)
// ============================================================================

/**
 * @brief Outer-product/tiling-based PBC radius graph construction (HIP/ROCm)
 *
 * @param pos           [sumN, 3] atom positions, float32/64, HIP GPU
 * @param natoms        [B] number of atoms per image, int64, HIP GPU
 * @param img_offset    [B+1] cumulative atom offsets, int64, HIP GPU
 * @param cell          [B, 3, 3] cell matrices (row vectors), float32/64, HIP GPU
 * @param rep           [B, 3] PBC replication numbers, int32, HIP GPU
 * @param radius        cutoff radius (scalar)
 *
 * @return tuple of (edge_index, unit_cell, num_neighbors_image)
 *         - edge_index: [2, E] int64, contiguous, [src, dst] = [index2, index1]
 *         - unit_cell: [E, 3] same dtype as pos, contiguous, PBC offsets (rx, ry, rz)
 *         - num_neighbors_image: [B] int64, edge count per image
 */
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
radius_graph_pbc_outer_hip(
    torch::Tensor pos,
    torch::Tensor natoms,
    torch::Tensor img_offset,
    torch::Tensor cell,
    torch::Tensor rep,
    double radius
);

/**
 * @brief Outer-product/tiling-based PBC radius graph with fused in-kernel rep computation.
 *
 * Eliminates PyTorch compute_rep_per_image launch overhead (~28 small kernels) and
 * avoids host-device transfers of the rep tensor.
 */
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
radius_graph_pbc_outer_hip_with_pbc(
    torch::Tensor pos,
    torch::Tensor natoms,
    torch::Tensor img_offset,
    torch::Tensor cell,
    bool pbc_x,
    bool pbc_y,
    bool pbc_z,
    double radius
);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
radius_graph_pbc_outer_hip_impl(
    torch::Tensor pos,
    torch::Tensor natoms,
    torch::Tensor img_offset,
    torch::Tensor cell,
    torch::Tensor rep,
    double radius
);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
radius_graph_pbc_outer_hip_with_pbc_impl(
    torch::Tensor pos,
    torch::Tensor natoms,
    torch::Tensor img_offset,
    torch::Tensor cell,
    int pbc_mask,
    double radius
);
