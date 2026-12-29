#!/usr/bin/env bash
# Run on popdesk. Reuse the shared venv without removing other workstreams' packages.
set -euo pipefail
export CUDA_HOME=/usr/local/cuda-12.3 CUDACXX=/usr/local/cuda-12.3/bin/nvcc
export NVCC="$CUDACXX"
export PATH="$HOME/.local/bin:/usr/local/cuda-12.3/bin:$PATH"
export CC=/usr/bin/gcc-11 CXX=/usr/bin/g++-11 CUDAHOSTCXX=/usr/bin/g++-11
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
root="$HOME/metamorphysics-mmp"
cd "$root/upstream"
for repo in upstream bullet4 tiny-differentiable-simulator; do
    echo "$repo $(git -C "$root/$repo" rev-parse HEAD)"
done
"$CUDACXX" --version
if [[ ! -x "$root/.venv/bin/python" ]]; then
    uv venv --python 3.12 "$root/.venv"
fi
source "$root/.venv/bin/activate"
python -I -c 'import sys; assert sys.version_info[:2] == (3, 12)'
uv pip install -r requirements.txt cmake==3.31.10 ninja==1.13.2 pybind11==3.1.0 \
    pip==26.3.1 scipy==1.18.1 numpy==2.6.0 pytest==9.2.0 build==1.6.1 imgui-bundle==1.93.101
tds="$root/tiny-differentiable-simulator"
enable_tds=OFF
if [[ -f "$tds/third_party/CppAD/include/cppad/cppad.hpp" &&
      -f "$tds/third_party/CppADCodeGen/include/cppad/cg.hpp" ]]; then
    enable_tds=ON
else
    echo "Skipping TDS (CppAD or CppADCodeGen headers absent)"
fi
# CUDA 12.3 has the edge-data APIs, under versioned names. Scope the aliases
# to the affected translation units. Leave both source trees untouched.
compat="$root/work/task1/cu123"
mkdir -p "$compat"
cat > "$compat/graph.cuh" <<'HEADER'
#include <cuda_runtime.h>
#undef cudaStreamGetCaptureInfo
#define cudaStreamGetCaptureInfo cudaStreamGetCaptureInfo_v3
#define cudaGraphAddNode cudaGraphAddNode_v2
#define cudaStreamUpdateCaptureDependencies cudaStreamUpdateCaptureDependencies_v2
// Only the optional B4_STEP_GRAPH_DUMP debugger requests a 12.4
// driver lookup. Query the installed 12.3 driver for available symbols.
#define cudaGetDriverEntryPointByVersion(name, ptr, version, flags, status) \
    cudaGetDriverEntryPoint(name, ptr, flags, status)
HEADER
cat > "$compat/graph.cmake" <<'CMAKE'
if(PROJECT_IS_TOP_LEVEL AND NOT B4_CPU)
  function(task1_graph_api)
    set_property(SOURCE "${B4_DIR}/src/bullet4/rigidbody/kernels/dat_sdf_kernels_cuda.cu"
      TARGET_DIRECTORY Bullet4 APPEND PROPERTY COMPILE_OPTIONS
      "--pre-include=${CMAKE_CURRENT_FUNCTION_LIST_DIR}/graph.cuh")
    set_property(SOURCE "${B4_DIR}/src/bullet4/rigidbody/gpu_rigid_body_pipeline_cuda.cpp"
      TARGET_DIRECTORY Bullet4 APPEND PROPERTY COMPILE_OPTIONS
      "-include${CMAKE_CURRENT_FUNCTION_LIST_DIR}/graph.cuh")
  endfunction()
  cmake_language(DEFER CALL task1_graph_api)
endif()
CMAKE
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-16}"
export CMAKE_ARGS="-DB4_CPU=OFF -DB4_DIR=$root/bullet4 -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_TYPE=Release
-DCMAKE_CUDA_COMPILER=$CUDACXX -DCUDAToolkit_ROOT=$CUDA_HOME -DMMP_BUILD_BROWSER=OFF -DCMAKE_PROJECT_INCLUDE=$compat/graph.cmake
-DMMP_BUILD_CPU_ENGINE=ON -DMMP_BUILD_PPO=ON -DMMP_BUILD_TDS=$enable_tds -DMMP_TDS_DIR=$tds"
python -m pip install -v --no-build-isolation --no-deps --no-cache-dir . -C build-dir=build/task1-cu123
python -I - <<'PY'
import ctypes
from pathlib import Path
import metamorphysics.ppo as ppo
for name in ("mmp_ppo", "mmp_ppo_relu", "mmp_ppo_simba"):
    path = Path(ppo.__file__).parent / f"lib{name}.so"
    print(ctypes.CDLL(str(path)))
PY
python -I tests/smoke.py
python -I -m pytest -q tests/test_metamorphysics.py
MMP_TEST_BACKEND=cuda python -I -m pytest -q tests/test_primal_newton.py
python -I -m metamorphysics.cli --describe --json | tee "$root/work/task1/describe.json"
python -I - "$root/work/task1/describe.json" <<'PY'
import json
import sys
with open(sys.argv[1]) as f:
    info = json.load(f)
assert info["backends"]["cuda"] and info["backends"]["cpu"]
assert info["gpus"][0]["name"] == "NVIDIA RTX A6000"
assert info["solvers"]["mmp_ppo"]["available"]
PY
