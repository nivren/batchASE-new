"""
Setup script for compiling the pbc_graph_outer_hip extension (Hygon DCU / ROCm).

Usage:
    # Auto-detect visible DCU architecture (e.g. gfx936 on BW1000):
    uv pip install --no-build-isolation ./3rdparty/batchASE/extensions/hip_ops

    # Or target multiple DCU generations explicitly (e.g. Docker build without GPU):
    PYTORCH_ROCM_ARCH="gfx928;gfx936" uv pip install --no-build-isolation ./3rdparty/batchASE/extensions/hip_ops
"""

import os
from setuptools import setup
import torch
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

current_dir = os.path.dirname(os.path.abspath(__file__))
torch_lib_dir = os.path.join(os.path.dirname(torch.__file__), "lib")

# If building in an environment without visible DCU devices (e.g. Docker build)
# and PYTORCH_ROCM_ARCH is not explicitly set, target BW200 (gfx928) + BW1000 (gfx936).
if not os.environ.get("PYTORCH_ROCM_ARCH") and not torch.cuda.is_available():
    os.environ["PYTORCH_ROCM_ARCH"] = "gfx928;gfx936"

setup(
    name="pbc_graph_outer_hip",
    version="0.1.0",
    description="HIP/ROCm-accelerated outer-product PBC graph operations for batchASE (Hygon DCU)",
    python_requires=">=3.10",
    ext_modules=[
        CUDAExtension(
            name="pbc_graph_outer_hip",
            sources=[
                "pbc_graph_outer_hip_wrapper.cpp",
                "pbc_graph_outer_hip.hip",
            ],
            include_dirs=[current_dir],
            library_dirs=[torch_lib_dir],
            runtime_library_dirs=[torch_lib_dir],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                # Keep strict IEEE-754 arithmetic (no -Ofast / --use_fast_math)
                # for float64 numerical parity with reference PBC graph builders.
                "nvcc": ["-O3", "-std=c++17"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
    zip_safe=False,
)
