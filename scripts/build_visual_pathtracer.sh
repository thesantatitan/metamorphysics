#!/usr/bin/env bash
# Optional standalone binding when upstream was built without MMP_BUILD_TDS.
# Run on popdesk from the project root. Writes only to build/pt.
set -euo pipefail
export CUDA_HOME=/usr/local/cuda-12.3 CUDACXX=/usr/local/cuda-12.3/bin/nvcc
export PATH="$HOME/.local/bin:/usr/local/cuda-12.3/bin:$PATH"
root="$HOME/metamorphysics-mmp"
source "$root/.venv/bin/activate"
cmake -S "$root/bullet4/examples/visualizer/cuda" -B build/pt \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/usr/bin/g++-11
cmake --build build/pt -j6
# This host-only target uses the installed NVRTC library on first render.
/usr/bin/g++-11 -O2 -std=c++17 -shared -fPIC -fvisibility=hidden \
    $(python -m pybind11 --includes) -I"$root/bullet4/examples" \
    -I"$root/bullet4/examples/visualizer" -I"$root/tiny-differentiable-simulator/src" \
    "$root/upstream/bindings/tds/pytinypathtracer.cc" build/pt/libcuda_tinypathtracer.a \
    -ldl -pthread -o build/pt/pytinypathtracer.so
PYTHONPATH=build/pt python -c 'import pytinypathtracer as pt; print(pt.TinyHeadlessRenderer)'
