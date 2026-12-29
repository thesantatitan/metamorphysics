#!/usr/bin/env bash
# Run on popdesk after the editable install. Uses only cached assets and recordings.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_HOME=/usr/local/cuda-12.3 CUDACXX=/usr/local/cuda-12.3/bin/nvcc
export PATH="$HOME/.local/bin:$CUDA_HOME/bin:$PATH"
source "$HOME/metamorphysics-mmp/.venv/bin/activate"
unset DISPLAY OPENARM_SIM_LIB OPENARM_RL_BUILD OPENARM_BENCH_BIN
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TDS_NVRTC_LIBRARY="$CUDA_HOME/lib64/libnvrtc.so.12"
export TINY_PATH_TRACER_CACHE="$PWD/build/pt/cache"
export PYTHONPATH="$PWD/build/pt"
export AUDIT_STRICT=1 AUDIT_REQUIRE_SIM=1 MMP_AUDIT_STRICT=1 AUDIT_REQUIRE_ASTRA=1
export MMP_BENCH=1 OPENARM_STOCK_PARITY=1 OPENARM_INTEGRATED=1
export OPENARM_TEST_A6000=1 OPENARM_TEST_PATHTRACER=1 OPENARM_TEST_BACKENDS=pose,stock,fast

mkdir -p build
out=$(mktemp -d "$PWD/build/verify.XXXXXXXX")
echo "Reports in $out"
listeners() {
    ss -H -ltnp '( sport = :8780 or sport = :8767 or sport = :8299 or sport = :8789 or sport = :8785 )' |
        awk '{print $4, $6}' | sort
}
listeners | tee "$out/listeners.before"
if grep -q ':8789 ' "$out/listeners.before"; then
    echo 'Port 8789 is occupied' >&2
    exit 1
fi
finish() {
    local rc=$?
    listeners > "$out/listeners.after"
    diff -u "$out/listeners.before" "$out/listeners.after" || rc=1
    exit "$rc"
}
trap finish EXIT
python - <<'PY'
import pathlib, openarm_mmp, metamorphysics as m, torch
assert pathlib.Path(openarm_mmp.__file__).resolve().parent == pathlib.Path('python/openarm_mmp').resolve()
assert m.describe()['backends']['cuda'] and 'RTX A6000' in torch.cuda.get_device_name()
print(m.__file__, torch.__version__, torch.cuda.get_device_name())
PY
uv pip check
cmake -B build -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build -j
scripts/build_visual_pathtracer.sh

locked() { flock -w 300 /tmp/mmp_gpu_bench.lock "$@"; }
suite() {
    local name=$1
    shift
    local cmd=(python -m pytest -q -rs -s --junitxml="$out/$name.xml" "$@")
    # These two suites acquire the same lock internally for their timed subprocesses.
    case "$name" in
        unit4|audit2) ;;
        *) cmd=(locked "${cmd[@]}") ;;
    esac
    echo "Running $name"
    "${cmd[@]}" > "$out/$name.log" 2>&1 || { tail -100 "$out/$name.log"; return 1; }
    python - "$out/$name.xml" <<'PY'
import sys, xml.etree.ElementTree as ET
tests = ET.parse(sys.argv[1]).findall(".//testcase")
assert tests and all(t.find("skipped") is None for t in tests), "empty or skipped tests"
print(len(tests), "passed")
PY
}
for i in 1 2 3 4 5; do
    if [[ $i == 4 ]]; then export OPENARM_RL_BUILD="$PWD/build/src/rl"; fi
    suite "unit$i" tests/test_task"${i}"_*.py
    suite "audit$i" "tests/audit_task$i/"
    unset OPENARM_RL_BUILD
done
suite integration tests/test_integrated_e2e.py
grep -hE 'env steps/s|Stock peak gravity|Stage 2 MIT|Stage 2 repeat eval' "$out"/{unit1,unit2,integration}.log

locked build/src/sim/bench_openarm 10 7 | tee "$out/sim.csv"
ppo=(python -m openarm_mmp.train_ppo)
locked "${ppo[@]}" equivalence --sim | tee "$out/equivalence.json"
locked "${ppo[@]}" benchmark --worlds 4096 --iterations 31 | tee "$out/fixture.jsonl"
locked "${ppo[@]}" train --sim --stage 2 --worlds 4096 --iterations 31 --precision bf16 \
    --save "$out/solver.chk" | tee "$out/solver.json"
locked "${ppo[@]}" eval --sim --precision bf16 --load "$out/solver.chk" | tee "$out/eval.json"
locked python scripts/benchmark_visual.py --output "$out/visual.json"
locked python - <<'PY' | tee "$out/still.log"
import hashlib, time
from openarm_mmp.renderer import render_pathtracer_still
from openarm_mmp.visual_assets import VisualFK, load_asset_bundle, seated_poses
bundle = load_asset_bundle()
pose = VisualFK(bundle.urdf_path)(), *seated_poses(bundle.bottle_nominal_base_m)
start = time.perf_counter()
image = render_pathtracer_still(*pose, bundle=bundle, size=(960, 720), samples=128)
elapsed = time.perf_counter() - start
assert image.shape == (720, 960, 3) and image.std() > 20
print("960x720 128 samples, synchronized wall seconds", elapsed, hashlib.sha256(image).hexdigest())
PY

# The Task 2 audit already checks bench_openarm under all four sanitizer tools.
for tool in memcheck racecheck synccheck initcheck; do
    check_cuda() {
        local name=$1
        shift
        echo "$tool $name"
        locked compute-sanitizer --tool "$tool" --error-exitcode 2 "$@" > "$out/$tool-$name.log" 2>&1
        grep -E 'ERROR SUMMARY: 0 errors|RACECHECK SUMMARY: 0 hazards displayed \(0 errors, 0 warnings\)' "$out/$tool-$name.log"
    }
    check_cuda parity build/src/sim/parity_openarm
    check_cuda replay python -m pytest -q tests/test_integrated_e2e.py::test_wire_replay_torque
    check_cuda task4 build/src/rl/task4_checks
    graph=(build/src/rl/openarm_ppo_graph --worlds 64 --steps 2 --horizon 3 --sim)
    check_cuda train "${graph[@]}" --stage 0,2 --save "$out/small.chk"
    check_cuda eval "${graph[@]}" --eval --load "$out/small.chk"
done
echo "Completed verification in $out"
