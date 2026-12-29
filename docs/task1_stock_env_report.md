# Task 1 · Stock OpenArm reference on popdesk

## Reproduce

On 2026-12-29 the host reported NVIDIA RTX A6000, driver 545.23.08 and CUDA 12.3.107. The Release wheel uses GCC 11.5, sm_86, CPython 3.12.16 and the official Python build backend. Run from the project root, preserving the other files in the remote task directory.

```bash
ssh popdesk 'mkdir -p ~/metamorphysics-mmp/work/task1'
rsync -az python scripts tests pyproject.toml README.md popdesk:metamorphysics-mmp/work/task1/
ssh popdesk 'bash -s' <<'REMOTE'
set -eu
export CUDA_HOME=/usr/local/cuda-12.3 CUDACXX=/usr/local/cuda-12.3/bin/nvcc
export PATH=$HOME/.local/bin:/usr/local/cuda-12.3/bin:$PATH
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
cd ~/metamorphysics-mmp/work/task1
bash scripts/build_upstream_popdesk.sh >build.log 2>&1
source ../../.venv/bin/activate
export PYTHONPATH="$PWD/python"
flock -w 300 /tmp/mmp_gpu_bench.lock env MMP_BENCH=1 python -m pytest -q -s tests/test_task1_stock_env.py
python scripts/dump_stock_parity.py
python scripts/dump_stock_parity.py --output repeat.npz
cmp stock_parity_ref.npz repeat.npz
sha256sum stock_parity_ref.npz
REMOTE
```

| Pre-cloned checkout | Git revision |
|---|---|
| upstream | `5bde24e2839065271a559d02a5095c064ced5e52` |
| bullet4, including extras/mmp_ppo | `837b91d84b52795633b62cff944a6a57e7417f65` |
| tiny-differentiable-simulator | `a0160871eeb47ff70b3004552fbcfc35c339fb25` |

The TDS checkout lacks both CppAD and CppADCodeGen headers. The script enables TDS when both are present. The browser is off. A generated header selects the CUDA 12.3 versioned graph edge APIs in the DAT translation unit and the toolkit's driver symbol lookup for the optional step graph debugger. The latter cannot request CUDA 12.4 symbols by version. There are no changes to upstream source files, kernels or solver equations. Both upstream git trees were clean after installation.

| Command run by the script in upstream | Observed |
|---|---|
| `python -I tests/smoke.py` | CPU resting height 0.04993 m |
| `python -I -m pytest -q tests/test_metamorphysics.py` | 11 passed in 19.03 s |
| `MMP_TEST_BACKEND=cuda python -I -m pytest -q tests/test_primal_newton.py` | 10 passed and 4 subtests passed in 2.06 s |
| `python -I -m metamorphysics.cli --describe --json` | 4.0.0a0, CPU and CUDA enabled, GPU 0 NVIDIA RTX A6000, PPO available on sm_86 |

The build script also loaded the installed `libmmp_ppo.so`, `libmmp_ppo_relu.so` and `libmmp_ppo_simba.so` with ctypes. The CLI output is saved in `work/task1/describe.json`.

## Model and controls

- **openarm_v1_urdf** supplies the inertias, transforms, joint stops and effort limits. The policy URDF references 1,075 unique OBJ files, exactly the set on disk, one fewer than SPEC lists. Each is registered separately from its full vertex set. There are 30 links, 18 movable joints, two native 1:1 mimic constraints and 16 commands in SPEC order. The world uses the stock reduced-coordinate solver and four PGS substeps per 1/240 s frame. Copies share shapes and have isolated collision world IDs.
- **anvil2_json** supplies both seven-element gravity scales. Feedforward uses the simulated downstream centres of mass. The native implicit PD servo uses simulated jaw state and the SPEC wire limits of 500 and 5. This reference does not emulate the real motor velocity filter or flash calibration process.
- **dec9_calib** supplies table centre, size, yaw and bottle XY from the scene. The worktop is horizontal at z = 0.2979482316 m. The nominal base starts 1 µm above it. The registered live bottle Z differs from this surface, so the drop uses an explicit 0.10 m offset.
- **din_168_1** and the user dimensions in the bottle asset give glass radius/height 28/100 mm, cap 27/25 mm, closed height 105 mm, mass 115 g, pitch 4 mm and three turns. **unverified_placeholder** covers the 103/12 g split, solid-cylinder inertias, faceted shoulder and seal, 30 mm worktop thickness, gravity magnitude 9.81, contact coefficients, home pose, controller gains, load and force thresholds. At zero action, arms target zero and each jaw joint targets 40 mm. At zero jaw opening the supplied opposing hulls intersect. Actions are offsets in radians or metres, clipped to the URDF ranges.
- **screw_joint** uses a floating glass articulation with a revolute joint and a coupled prismatic follower at 4 mm per turn. At disengagement it transfers both poses and twists to independent rigid bodies and disables collision on the retired assembly. The compliant seal uses a 0.01 rad deflection at the 0.12 N m limit, then 0.004 N m running resistance beyond 0.25 rad and 0.002 N m s/rad viscous damping. These are **unverified_placeholder** assumptions.
- **sdf_dcd** selects the experimental **convex** implementation. It uses 144 helical wedges per part, a trapezoidal thread approximation, hollow cap and native hull DAT projection on cap, glass and worktop. No sampled SDF is claimed. The 0.20 friction, axial seat and tooth profile approximation are **unverified_placeholder**. Both modes read native manifold overlap after each step. This check covers detected pairs only. Missing contacts, dropped solver rows or nonfinite states are errors.

## Evaluation and measurements

A grasp requires opposed normal loads ≥0.1 N per finger from actual Bullet step impulses. Right contacts must be on the glass body below the neck and left contacts on the cap. Signed, aligned thread motion must cross both 6π and 12 mm under bilateral load. Unloaded release, interrupted alignment, a discontinuous angle jump or spinning after release cannot supply that witness. Clearance is the projected gap from the lowest cap edge to the glass rim. With parallel axes, the cap still overlaps the neck by 8 mm at release, so the 10 mm clearance gate needs 30 mm total lift. Both grasps, clearance and tilt below 30° must persist for 0.5 s. The maximum measured penetration is reported without subtraction. Overlap above 0.10 mm or a per-body summed normal load above 40 N latches failure. These are numerical evaluation choices, not certified hardware safety limits.

**29 tests passed in 12.24 s** under the shared lock, including two benchmarks. The 0.10 m drop reached −0.980999 m/s after 0.1 s. An isolated torque test crossed the native screw release without a grasp and received no success. A separate deliberately aggressive jaw contact test verified both object assignments and rejected the wrong object. The stop latch test used 10 N.

| 5 s zero action, two copies | Peak XY drift | Peak vertical change | Peak tilt | Peak overlap |
|---|---:|---:|---:|---:|
| CUDA | 15.47 µm | 5.13 µm | 0.01777° | 12.80 µm |
| CPU, 4 threads | 14.60 µm | 5.30 µm | 0.01674° | 12.48 µm |

| CUDA screw worlds | 240 frames on world stream | Wall time | Environment steps/s by CUDA events | By wall time |
|---:|---:|---:|---:|---:|
| 1 | 512.407 ms | 0.512465 s | 468.38 | 468.32 |
| 32 | 858.309 ms | 0.858341 s | 8,947.83 | 8,947.50 |

Each measurement follows 20 warmup frames and includes Python control, all physics substeps, host readback and scoring. The ending CUDA event is synchronized. During compound registration Bullet prints occasional `min org` BVH diagnostics. In `gpu_narrow_phase_cuda.cpp` the diagnostic indexes a child array by BVH node index instead of the decoded leaf index and can print nonsensical values. No source patch was applied. The runs checked finite simulation state and dropped contact counts.

| Start | Evidence |
|---|---|
| from_home | Three parity scenarios, zero successes. No unscrewing policy was evaluated. |
| pre_grasped_seated | No bilateral policy rollout. Isolated finger contacts are diagnostic only. |
| partially_unscrewed | No policy rollout. Screw coupling and release tested with applied torque. |
| initially_detached | Rejected by scoring unit test. No credit for free spin after unloaded release. |

## Task 2 parity archive

On popdesk, `/home/devrajput/metamorphysics-mmp/work/task1/stock_parity_ref.npz` matched a second independent CUDA run byte for byte. SHA-256 `ab6acc17d6d072be5ab287320e0c703d2fe4b95ccfcd361929e597f93cf355b4`.

Use NumPy with `allow_pickle=False`. The prefixes are `hold_`, `drop_` and `trajectory_` (seed 168). Each has 240 rows of action offsets and absolute targets, plus 241 rows of state including frame zero. Row k of the action advances state k to k+1. The archive stores the joint names, command indices, home, gains, gravity scales, frame interval and substep count. Joint q and qd each have 18 columns, with the two mimics included. Bottle and cap each have 13 columns in world coordinates, ordered XYZ, quaternion XYZW, linear velocity XYZ and angular velocity XYZ. Each trace also includes applied gravity feedforward and per-frame evaluation fields.
