# Metamorphysics (`openarm-mmp`) — Architecture & Swarm Contract

Real2Sim2Real GPU physics simulator, task-specialized CUDA kernel, Real2Sim MCAP calibration/replay twin, and single-CUDA-graph `mmp_ppo` RL stack for the **PopVax bimanual OpenArm v1 + DIN 168-1 GL45 100 mL bottle-unscrewing workcell**, built directly on top of the official **Metamorphysics** release ([arXiv:2612.29337](https://arxiv.org/abs/2612.29337), [`bulletphysics/metamorphysics`](https://github.com/bulletphysics/metamorphysics), [`bulletphysics/bullet4`](https://github.com/bulletphysics/bullet4), [`bulletphysics/tiny-differentiable-simulator`](https://github.com/bulletphysics/tiny-differentiable-simulator), and the [`metamorphysics/mmp_sgs_uwlab`](https://github.com/metamorphysics/mmp_sgs_uwlab) acceleration blueprint), targeting **`ssh popdesk`**.

## Target Machine & Pre-Cloned Upstream Checkouts (`ssh popdesk`)

- **Host**: `popdesk` (`10.147.17.16`, user `devrajput`), 96× Xeon Gold 5220R CPUs, 172 GiB RAM, **NVIDIA RTX A6000** (`sm_86`, 48 GB VRAM, ~39.7 GB free, Driver `545.23.08`).
- **CRITICAL CUDA VERSION RULE**: Driver `545.23.08` supports up to **CUDA 12.3**. ALWAYS compile with:
  ```bash
  export CUDA_HOME=/usr/local/cuda-12.3
  export CUDACXX=/usr/local/cuda-12.3/bin/nvcc
  export PATH=$HOME/.local/bin:/usr/local/cuda-12.3/bin:$PATH
  ```
  and `-DCMAKE_CUDA_ARCHITECTURES=86` / `-arch=sm_86`. Using CUDA 12.4/12.8 produces binaries that fail at runtime with `cudaErrorInsufficientDriver`!
- **DO NOT DISTURB RUNNING SERVICES**:
  - `popdesk` ports `8780` (`metamorphysics-webapp`), `8767` (`pi05-webapp-server`, ~8.5 GiB VRAM), `8299` (`live-imitation-learner`) must remain untouched.
  - `anvil` (`10.147.17.114`) is **STRICTLY READ-ONLY DATA SOURCE**. Never issue robot commands, never touch `anvil-web.service` or `operatr-backend.service`.
- **Pre-cloned Upstream Repos on `popdesk`**:
  - `/home/devrajput/metamorphysics-mmp/upstream` (`bulletphysics/metamorphysics`)
  - `/home/devrajput/metamorphysics-mmp/bullet4` (`bulletphysics/bullet4`, contains native engine + `extras/mmp_ppo`)
  - `/home/devrajput/metamorphysics-mmp/tiny-differentiable-simulator` (`bulletphysics/tiny-differentiable-simulator`)
  - `/home/devrajput/metamorphysics-mmp/mmp_sgs_uwlab` (`metamorphysics/mmp_sgs_uwlab`, reference fast CUDA nut-threading + SGS + `mmp_ppo` port)
- **Shared Read-Only Real Workcell Assets on `popdesk`**:
  - `/home/devrajput/metamorphysics-assets/sim-workflows-testing/assets/robot/openarm_v1.urdf`
  - `/home/devrajput/metamorphysics-assets/sim-workflows-testing/.artifacts/photoreal-sim-env/robot/policy_collision.urdf`
  - `/home/devrajput/metamorphysics-assets/sim-workflows-testing/.artifacts/photoreal-sim-env/robot/policy_hulls/` (1,076 OBJ convex hulls)
  - `/home/devrajput/metamorphysics-assets/sim-workflows-testing/.artifacts/photoreal-sim-env/scene.json`, `worktop.png`
  - `/home/devrajput/metamorphysics-assets/sim-workflows-testing/config/bottle.json`
  - `/home/devrajput/metamorphysics-assets/anvil-newstack/calibrations/{intrinsics,extrinsics,gravity/anvil2.json,joint_offsets.json}`
- **Read-Only Real Data on `ssh anvil`**:
  - `/home/anvil/anvil/data/actuator-sysid-{chirp,friction,tones,stationary}*`
  - `/home/anvil/anvil/data/human-bottle-unscrew/*.mcap` (15 episodes)
  - `/home/anvil/anvil/data/live-teleop/*.mcap` (97 episodes)
  - `/home/anvil/anvil/data/unscrewing-bottle/0001.mcap`
  - `/home/anvil/.anvil/workcell.json`
- **Shared Build & Concurrency Rules on `popdesk`**:
  - Per-workstream remote directory: `/home/devrajput/metamorphysics-mmp/work/<workstream>/`
  - Shared upstream CUDA Python venv (built by Task 1): `/home/devrajput/metamorphysics-mmp/.venv`
  - Shared fetched anvil MCAP cache (populated by Task 3): `/home/devrajput/metamorphysics-mmp/data/anvil/`
  - Timed GPU benchmark mutex: ALWAYS wrap timed GPU benchmarks with `flock -w 300 /tmp/mmp_gpu_bench.lock <cmd>` so timings are measured on an uncontended GPU with synchronized CUDA events.

## Physical Ground Truth & Anti-Reward-Hacking Rules

1. **PopSim is NOT ground truth**: Every physical parameter MUST cite provenance (`anvil2_sysid`, `din_168_1`, `openarm_v1_urdf`, `dec9_calib`, or `unverified_placeholder`). Never treat PopSim constants as physical truth.
2. **OpenArm v1 Kinematic & Actuator Facts**:
   - 30 links, 18 movable joints = 16 actuated + 2 mimic finger prismatic joints:
     - `0..6`: `left_joint_1..7` (revolute)
     - `7`: `left_finger_joint1` (`[0, 0.05] m`), mimicked 1:1 by `left_finger_joint2`
     - `8..14`: `right_joint_1..7` (revolute)
     - `15`: `right_finger_joint1` (`[0, 0.05] m`), mimicked 1:1 by `right_finger_joint2`
   - Damiao MIT motor wire clamp: `kd_eff = min(cmd_kd, 5.0)` N·m·s/rad, `KP_MAX = 500.0` N·m/rad.
   - Internal velocity LPF lag: `4.88 ± 0.28 ms` (DM8009/DM4340/DM4310).
   - Calibrated gravity scales (`anvil2.json`):
     - Left J1..J7: `[0.737, 1.0743, 0.7813, 0.7993, 0.8645, 0.7536, 0.6074]`
     - Right J1..J7: `[0.7462, 1.0753, 0.6925, 0.753, 0.8395, 0.7605, 0.5867]`
   - Active software joint offsets are `0.0` (12 offsets burned into Damiao motor flash on 2026-12-07).
   - Never feed measured real jaw position into simulated jaw torque during replay (always compute jaw torque from simulated jaw state!).
3. **GL45 100 mL Bottle (DIN 168-1:1998-04 Table 1 + user measurements)**:
   - Glass outer radius `0.028 m`, glass height `0.100 m`, closed height `0.105 m`, total mass `0.115 kg`.
   - Cap outer radius `0.027 m`, cap height `0.025 m`.
   - Thread: pitch `0.004 m`, 1 start, 3 neck turns (`12 mm` axial lift / `6*pi` rad to release), neck major/minor `45.0 / 42.3 mm`, cap major/minor `45.15 / 42.45 mm`.
   - Unmeasured thread resistance (`breakaway_torque_Nm=0.12`, `running_torque_Nm=0.004`, `seal_release_angle_rad=0.25`, `damping=0.002`, `thread_friction=0.20`): explicitly tagged `unverified_placeholder` and randomized during RL.
4. **Honest Evaluation & Anti-Reward-Hack Gates**:
   - Report `from_home`, `pre_grasped_seated`, `partially_unscrewed`, and `initially_detached` **separately**.
   - Physical success predicate: loaded bilateral grasps (right on bottle body, left on cap) + cap thread disengaged ($\ge 3$ turns / $12$ mm axial lift) + post-release clearance $\ge 10$ mm + bottle tilt $< 30^\circ$ + sustained hold $\ge 0.5$ s + zero illegal penetration or force-stop violation.
   - All custom CUDA kernels must pass `compute-sanitizer` (`memcheck`, `racecheck`, `synccheck`, `initcheck`).
   - All policies/optimizations must pass parity checks against stock Bullet 4 / unmodified reference simulator.

## Shared Repository Layout

```
metamorphysics/
├── SPEC.md
├── pyproject.toml
├── CMakeLists.txt
├── configs/                 # Task 3: anvil2_sysid.json, workcell_config.json, bottle_gl45.json
├── generated/               # Task 2: openarm_model.h (baked from openarm_v1.urdf)
├── src/
│   ├── sim/                 # Task 2: ultra-fast 1-thread-per-world CUDA OpenArm+GL45 kernel & bench/parity
│   └── rl/                  # Task 4: single-CUDA-graph mmp_ppo + OpenArm task + curriculum + surrogate
├── python/openarm_mmp/
│   ├── __init__.py
│   ├── stock_env.py         # Task 1: official Bullet 4 / Metamorphysics reference OpenArm+GL45 env
│   ├── sysid.py             # Task 3: Damiao actuator SysID from anvil MCAPs
│   ├── real2sim.py          # Task 3: MCAP replay, 4-cam calibrated projection, divergence monitor
│   ├── cameras.py           # Task 3: plumb_bob & equidistant fisheye projection/depth alignment
│   ├── train_ppo.py         # Task 4: CUDA-graph mmp_ppo + physics curriculum + 3-arm ablation
│   └── surrogate.py         # Task 4: FP16 execution-time surrogate + exit/return switcher
├── scripts/
│   ├── popdesk_run.sh
│   ├── build_upstream_popdesk.sh  # Task 1
│   ├── bake_openarm_header.py     # Task 2
│   └── fetch_anvil_data.py        # Task 3
├── tests/
│   ├── test_task1_*/        # Task 1 unit tests
│   ├── test_task2_*/        # Task 2 unit tests
│   ├── test_task3_*/        # Task 3 unit tests
│   ├── test_task4_*/        # Task 4 unit tests
│   ├── audit_task1/         # Neon 1 independent adversarial audit suite
│   ├── audit_task2/         # Neon 2 independent adversarial audit suite
│   ├── audit_task3/         # Neon 3 independent adversarial audit suite
│   └── audit_task4/         # Neon 4 independent adversarial audit suite
└── docs/                    # Technical reports, audit verdicts, benchmark tables
```
