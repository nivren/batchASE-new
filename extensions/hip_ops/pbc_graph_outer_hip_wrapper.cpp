#include "pbc_graph_outer_hip.h"

#include <torch/extension.h>

#define CHECK_HIP(x) TORCH_CHECK(x.device().is_cuda(), #x " must be a HIP/GPU tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")

namespace {

void validate_common_inputs(
    const torch::Tensor& pos,
    const torch::Tensor& natoms,
    const torch::Tensor& img_offset,
    const torch::Tensor& cell,
    double radius
) {
    CHECK_HIP(pos);
    CHECK_HIP(natoms);
    CHECK_HIP(img_offset);
    CHECK_HIP(cell);

    CHECK_CONTIGUOUS(pos);
    CHECK_CONTIGUOUS(cell);

    TORCH_CHECK(pos.dim() == 2 && pos.size(1) == 3, "pos must be [sumN, 3]");
    TORCH_CHECK(natoms.dim() == 1, "natoms must be [B]");
    TORCH_CHECK(
        img_offset.dim() == 1 && img_offset.size(0) == natoms.size(0) + 1,
        "img_offset must be [B+1]"
    );
    TORCH_CHECK(
        cell.dim() == 3 && cell.size(1) == 3 && cell.size(2) == 3,
        "cell must be [B, 3, 3]"
    );

    TORCH_CHECK(pos.dtype() == cell.dtype(), "pos and cell must have the same dtype");
    TORCH_CHECK(natoms.dtype() == torch::kInt64, "natoms must be int64");
    TORCH_CHECK(img_offset.dtype() == torch::kInt64, "img_offset must be int64");
    TORCH_CHECK(radius > 0.0, "radius must be positive");

    TORCH_CHECK(natoms.size(0) > 0, "batch_size must be positive");
    TORCH_CHECK(pos.size(0) > 0, "sum_natoms must be positive");
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
radius_graph_pbc_outer_hip(
    torch::Tensor pos,         // [sumN, 3]
    torch::Tensor natoms,      // [B]
    torch::Tensor img_offset,  // [B+1]
    torch::Tensor cell,        // [B, 3, 3]
    torch::Tensor rep,         // [B, 3]
    double radius
) {
    validate_common_inputs(pos, natoms, img_offset, cell, radius);
    CHECK_HIP(rep);
    TORCH_CHECK(
        rep.dim() == 2 && rep.size(0) == natoms.size(0) && rep.size(1) == 3,
        "rep must be [B, 3]"
    );
    TORCH_CHECK(rep.dtype() == torch::kInt32, "rep must be int32");

    const auto device = pos.device();
    natoms = natoms.to(device).contiguous();
    img_offset = img_offset.to(device).contiguous();
    rep = rep.to(device).contiguous();
    pos = pos.contiguous();
    cell = cell.contiguous();

    return radius_graph_pbc_outer_hip_impl(
        pos, natoms, img_offset, cell, rep, radius
    );
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
radius_graph_pbc_outer_hip_with_pbc(
    torch::Tensor pos,         // [sumN, 3]
    torch::Tensor natoms,      // [B]
    torch::Tensor img_offset,  // [B+1]
    torch::Tensor cell,        // [B, 3, 3]
    bool pbc_x,
    bool pbc_y,
    bool pbc_z,
    double radius
) {
    validate_common_inputs(pos, natoms, img_offset, cell, radius);

    const auto device = pos.device();
    natoms = natoms.to(device).contiguous();
    img_offset = img_offset.to(device).contiguous();
    pos = pos.contiguous();
    cell = cell.contiguous();

    const int pbc_mask = (pbc_x ? 1 : 0) | (pbc_y ? 2 : 0) | (pbc_z ? 4 : 0);
    return radius_graph_pbc_outer_hip_with_pbc_impl(
        pos, natoms, img_offset, cell, pbc_mask, radius
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "radius_graph_pbc_outer_hip",
        &radius_graph_pbc_outer_hip,
        "Outer-product/tiling-based PBC radius graph (HIP/ROCm)",
        py::arg("pos"),
        py::arg("natoms"),
        py::arg("img_offset"),
        py::arg("cell"),
        py::arg("rep"),
        py::arg("radius")
    );
    m.def(
        "radius_graph_pbc_outer_hip_with_pbc",
        &radius_graph_pbc_outer_hip_with_pbc,
        "Outer-product/tiling-based PBC radius graph with fused in-kernel rep calculation (HIP/ROCm)",
        py::arg("pos"),
        py::arg("natoms"),
        py::arg("img_offset"),
        py::arg("cell"),
        py::arg("pbc_x"),
        py::arg("pbc_y"),
        py::arg("pbc_z"),
        py::arg("radius")
    );
}
