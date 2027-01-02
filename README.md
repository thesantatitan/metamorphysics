<img src="assets/icon.svg" width="64" height="64" alt="">

# OpenArm on Metamorphysics

This repository runs a bimanual OpenArm v1 and a 100 mL GL45 bottle on `popdesk`. It includes the stock Bullet 4 CUDA reference, a task-specific CUDA simulator, offline MCAP replay, a CUDA-graph PPO trainer and a four-camera EGL viewer. **No demonstrated policy has unscrewed the bottle from home.** The [integrated measurements and limitations](docs/BENCHMARK_AND_AUDIT.md) distinguish physics, training, rendering and replay.

## Build on popdesk

Use the integrated checkout at `~/metamorphysics-mmp/integrated`. The shared environment already contains the official CUDA-enabled `metamorphysics` extension. The machine also provides the pinned Bullet 4 checkout under `~/metamorphysics-mmp/bullet4`, read-only workcell assets under `~/metamorphysics-assets` and the offline cache under `~/metamorphysics-mmp/data/anvil`. These large dependencies are outside Git. [SPEC.md](SPEC.md) lists their layout.

Start a shell with `ssh popdesk`. Run the following from that shell before using any other commands on this page. Driver 545.23.08 requires the CUDA 12.3 toolchain on this host.

```bash
cd ~/metamorphysics-mmp/integrated
export CUDA_HOME=/usr/local/cuda-12.3 CUDACXX=/usr/local/cuda-12.3/bin/nvcc
export PATH="$HOME/.local/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
source ../.venv/bin/activate
unset DISPLAY
cmake -B build -DCMAKE_CUDA_ARCHITECTURES=86 && cmake --build build -j
```

The default Release build fetches the SHA-256-pinned CUTLASS v4.9.0 headers into `build/_deps` for BF16. For offline configuration pass `-DMMP_PPO_CUTLASS=/absolute/path/to/cutlass` with those headers available. `-DOPENARM_FETCH_CUTLASS=OFF` allows a build without BF16 when no headers are installed. The full verification needs BF16.

The simulator library, parity probe and benchmark are in `build/src/sim`. The task library, graph trainer, PPO probe and checks are in `build/src/rl`. The editable package resolves these paths from its source location even if you launch elsewhere. Override with `OPENARM_SIM_LIB` (shared library file) or `OPENARM_RL_BUILD` (directory). Explicit `FastSim(lib_path=...)` and trainer `--build` take precedence. The viewer uses the same FastSim loader.

### Python dependencies

The integrated tree is already installed editable. To provision another checkout in this environment, run the following once from its root. An editable install selects that checkout for other users of the same environment. Avoid changing it during a verification run.

```bash
python -c 'import metamorphysics as m; assert m.describe()["backends"]["cuda"]'
uv pip install -e '.[visual,real2sim,dev]'
uv pip install --extra-index-url https://download.pytorch.org/whl/cu121 'torch==2.5.1+cu121'
uv pip check
python -c 'import metamorphysics as m, torch; print(m.__file__, m.describe()["backends"], torch.cuda.get_device_name())'
```

The PyTorch wheel uses its compatible CUDA 12.1 runtime. All native builds use CUDA 12.3. For a fresh host missing the upstream extension, see [the stock build report](docs/task1_stock_env_report.md) and [upstream build script](scripts/build_upstream_popdesk.sh) before installing the extras. Rebuilding upstream is unnecessary on this machine.

## Verify and benchmark

```bash
./scripts/run_integrated_verify.sh
```

The verifier builds the native targets and optional TinyPathTracer binding, runs five unit suites, five independent audit suites and the cross-module tests, then benchmarks and runs Compute Sanitizer. Each run writes JUnit XML, logs, CSV, JSON and checkpoints under a new `build/verify.*` directory. It fails on skips, checks listener identities before and after, and uses temporary loopback port 8789. It handles the GPU lock internally. **Do not wrap the entire script in a second lock.**

For individual runs, use the same GPU mutex. All commands below run on `popdesk`.

```bash
gpu_locked() { flock -w 300 /tmp/mmp_gpu_bench.lock "$@"; }
gpu_locked env MMP_BENCH=1 python -m pytest -q -s tests/test_task1_stock_env.py -k throughput
gpu_locked build/src/sim/bench_openarm 10 7
gpu_locked python -m openarm_mmp.loaded_parity --output build/loaded_parity
gpu_locked python -m openarm_mmp.train_ppo benchmark --worlds 4096 --iterations 31
gpu_locked python -m openarm_mmp.train_ppo benchmark --worlds 16384 --iterations 31
gpu_locked python scripts/benchmark_visual.py --output build/visual.json
gpu_locked python scripts/verify_visual.py --output build/visual_check
gpu_locked env OPENARM_INTEGRATED=1 python -m pytest -q -s tests/test_integrated_e2e.py
```

The [loaded-contact report](docs/fastsim_vs_bullet4_loaded_parity.md) explains the matched Stock and Stage 2 trajectories, force measurements, baseline build and remaining discrepancies.

## Train and evaluate

Use `--sim` to train with the OpenArm solver. The default without it runs synthetic fixture dynamics. The fixture benchmark compares native TF32 and BF16 graphs with eager PyTorch on the same synthetic task. Only the fixture implements all four reset regimes.

```bash
gpu_locked python -m openarm_mmp.train_ppo parity
gpu_locked python -m openarm_mmp.train_ppo equivalence --sim
gpu_locked python -m openarm_mmp.train_ppo train --sim --arm curriculum \
    --worlds 4096 --steps 8 --iterations 516 --precision bf16 --save build/policy.chk
gpu_locked python -m openarm_mmp.train_ppo eval --sim --precision bf16 --load build/policy.chk
gpu_locked python -m openarm_mmp.train_ppo ablate --sim --worlds 4096 \
    --steps 8 --iterations 516 --precision bf16 --save build/ablation
```

The curriculum widens the learner as it advances through Stages 0, 1 and 2. Use `--stage 2` for fixed-fidelity training. The ablation saves `.curriculum`, `.fast_only` and `.final_only` checkpoints and evaluates every arm with frozen weights and statistics on nominal Stage 2 physics. The solver uses its native reset, which differs from the measured HOME seeds. See [the PPO report](docs/task4_ppo_curriculum_report.md) for the success criteria and training limitations.

## Replay cached robot commands

```bash
episode=../data/anvil/human-bottle-unscrew/0001.mcap
gpu_locked python -m openarm_mmp.fast_replay "$episode"
python - <<'PY'
import json
from openarm_mmp import real2sim
from openarm_mmp.sysid import CONFIG
params = json.loads((CONFIG / "anvil2_sysid.json").read_text())
item = {"path": "human-bottle-unscrew/0001.mcap", "split": "bottle"}
print(real2sim.evaluate((item, params))[0])
PY
```

The first command runs Stage 2 MIT CUDA physics. The second scores the fitted free-space model. Both use the first measured state and hold logged commands over real timestamp intervals. Measured states after reset are for scoring only. The [SysID report](docs/task3_real2sim_report.md) explains the split and the remaining jaw error. No live connection to the robot is needed.

## Launch the viewer

On `popdesk`, start the loopback server in the activated shell.

```bash
python -m openarm_mmp.webapp.server --backend fast --port 8785
```

On your local computer, open the tunnel in a separate terminal.

```bash
ssh -N -L 127.0.0.1:8785:127.0.0.1:8785 popdesk
```

Open [the local viewer](http://127.0.0.1:8785). Switch between Fast CUDA, Stock Bullet 4 and pose inspection. Step or play, select a camera, and save a PNG or MP4. Stop the server and tunnel with Ctrl-C. Leave ports 8780, 8767 and 8299 untouched. [The renderer report](docs/task5_photoreal_report.md) covers calibration, the fitted ISP and offline still rendering.

### Compare reset banks

`scripts/reset_bank_viewer.py` serves a loopback (default `127.0.0.1:8787`) side-by-side viewer for one or more reset banks. Pass `--bank [LABEL=]PATH` once per bank; with two or more banks it opens in side-by-side compare mode with synced browsing, independent scrubbing, nearest-state matching, overlaid distribution plots, summary deltas, and optional `+100ms` FastSim Stage 2 MIT rollouts.

```bash
PYTHONPATH=python python scripts/reset_bank_viewer.py \
  --bank "GPT-6.2-Sol=configs/reset_bank_init_4096.npz" \
  --bank "DeepSeek-Ultrafast=$HOME/metamorphysics-mmp/work/reset_bank_init_4096_deepseek/configs/reset_bank_init_4096.npz" \
  --port 8787
```

Tunnel the port with `ssh -N -L 127.0.0.1:8787:127.0.0.1:8787 popdesk` and open `http://127.0.0.1:8787`. Pass `--sim-lib` to point at an explicit `libopenarm_fast_sim.so`. Leave ports 8780, 8767, 8299 and 8786 untouched.
