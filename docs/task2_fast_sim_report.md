# Task 2 — OpenArm GL45 CUDA simulator

Measured 2026-12-29 on popdesk, NVIDIA RTX A6000, driver 545.23.08, CUDA 12.3.107, GCC 9.4, CMake 3.28. The reference acceleration guide and thread-world implementation were inspected at mmp_sgs_uwlab commit `1402d608c42b95da6f43e7b5cbf754b2d1691d23`. This implementation uses the same one-thread-per-world and fused tick approach with a different robot, contact model and solver.

## Throughput

Median **world ticks/s** over seven timed calls, one warm-up, 10 ticks of 1 ms per launch, implicit PD. Each cell counts worlds × 10 divided by event duration. Divide by 10 for 10-tick environment transitions/s. Excludes policy, resets, copies, and learning. Each call starts from the same URDF IK fixture with both jaws squeezing, slightly varied targets and breakaway resistance. At the last substep all worlds had positive normal load on both left cap pads and both right body pads. This is a short pre-grasped seated workload. It gives no success rate, sustained grasp guarantee or throughput estimate for a heterogeneous training distribution.

| Worlds | Stage 0 | Stage 1 | Stage 2 |
|---:|---:|---:|---:|
| 64 | 663,482 | 260,851 | 106,947 |
| 1,024 | 10,741,139 | 4,299,226 | 1,756,235 |
| 4,096 | 22,046,539 | 9,899,688 | 4,518,833 |
| 16,384 | 43,280,163 | 15,708,172 | 5,563,476 |
| 65,536 | 37,940,540 | 13,914,575 | 5,004,835 |

[Raw CSV](task2_fast_sim.csv) includes median milliseconds, loaded counts and checksums. Both events use the simulator stream, followed by `cudaEventSynchronize(end)`. The host reads and checks the final q, qd, bottle, cap, thread and force arrays, rejecting non-finite values. The shared benchmark mutex coordinates participating jobs. Existing services remained online. The advance kernel used 255 registers/thread and a 9,888-byte local stack frame, with zero reported spill loads/stores. Local stack traffic remains significant.

## Model and scope

* **openarm_v1_urdf** supplies 30 raw links and 18 movable joints, including original tensors, dynamics tags, axes, bounds and transforms. The baker also uses the parallel-axis theorem to fold fixed descendants into movable links. The generated header records source SHA-256 hashes. Passive URDF damping/friction are recorded only. The torque model uses commanded control and has no identified joint friction or rotor inertia.
* The two fixed-base 9-DOF ABA passes work in world axes with a common instantaneous origin at each wrist. Each terminal prismatic branch has its own inertia. For the bilateral row J = [0…0, -1, 1], the scalar Cholesky solve subtracts M⁻¹Jᵀ(JM⁻¹Jᵀ)⁻¹J from the identity, for acceleration and every normal, tangent and twist response. M includes the implicit diagonal h kd + h² kp when selected. Targets and feedforward effort drive only finger 1. Joint speed and position bounds are applied on integration.
* **anvil2_sysid** supplies the gravity scales. MIT mode caps kp at 500 and kd at 5, adds scaled gravity and feedforward, then clamps to URDF effort. Stage 2 MIT uses the 4.88 ms exponential velocity filter. Implicit PD uses kp(target − q − h qd) + kd(target_qd − qd) + effort and the same effort limits. All feedback uses simulated state.
* **din_168_1** and the supplied product measurements give the glass and cap dimensions, total mass 0.115 kg, single start, 4 mm pitch and three turns. **dec9_calib** scene data supply worktop dimensions, center, yaw and initial bottle xy. The resting base uses the table plane. The scene's independently fitted bottle base z differs by about 37 mm.
* **unverified_placeholder** covers the 12 g cap share, uniform cylinder inertias, COMs at geometric centers, shoulder at the seated skirt, default home, gains, pad and table friction, spherical pad proxies and twist lever arm. The pad samples approximate the distal policy hull envelope. Stage 0 uses a single 5 mm sphere per pad. Higher stages take the deepest of five samples per pad/object. The solver models pad interactions with the glass, cap and table. It omits other robot links, inter-arm collisions, self-collisions and table side faces. The free cap uses eight skirt samples and a lid sample against glass cylinders. These approximations can miss thin or high-speed contacts.
* Screw pose is analytic until release. The solve preserves assembly linear and angular momentum while projecting the five constrained velocities. The relative coordinate includes axial work through the lead. A unilateral seat stops tightening at zero. Per-world dry resistance changes at the seal angle, with viscous damping and load-dependent thread friction. Defaults 0.12 N m, 0.004 N m, 0.25 rad, 0.002 N m s/rad and 0.20 are **unverified_placeholder**. At 6π rad the ideal lead gives 12 mm. The integrator splits the crossing substep and advances two independent rigid bodies for the remainder. The released cap can still overlap the neck axially by 8 mm. Re-threading and detailed flank deformation are outside this model.
* Stages use 1/2/4 substeps and 1/4/8 soft PGS sweeps respectively. The table samples multiple rim points and includes the downhill extremum when tilted. A level manifold gets a removable symmetric starting impulse. Friction projects onto a circular disk. Stages 1–2 include speculative gaps and bounded twist. Stage 2 adds a depth-triggered split position correction adapted for analytical surfaces, translating objects for residual pad depth and lifting penetrating rims without changing velocities. It preserves the engaged thread transform. This is a limited adaptation of DAT, without Bullet's full mesh or rotational projection.

## API contract

Build target `openarm_fast_sim` exposes [the C ABI](../src/sim/openarm_c_api.h). `openarm_create(n, dt)` owns a nonblocking stream and persistent memory on the current CUDA device. `openarm_step(sim, stage, mode, ticks)` enqueues one kernel. Access arrays from `openarm_ptr(sim, name)` on `openarm_stream(sim)` or order work using events. All arrays are contiguous FP32 [world, width]. Mode 0 selects implicit PD and mode 1 MIT. Graph replay uses the captured stage, mode and tick count. Change state in place or recapture to change launch arguments. Keep the handle alive through replay. The Python `FastSim` wrapper returns the same borrowed pointers via `device_ptrs()`. Host get/set synchronize. Set `OPENARM_SIM_LIB` to override the default build path.

| Field | Columns |
|---|---|
| q, qd, filtered_qd, qdd | L seven joints + two prisms, R seven + two. Mimics follow their drivers. qdd is the final substep's free constrained acceleration before contacts and limits. |
| fk | 18 post-step joint frames, each xyz xyzw |
| target, target_qd, kp, kd, effort, tau | 16 actuator entries in SPEC order. tau is the final clamped command. |
| bottle_pose, cap_pose | COM xyz xyzw. Engaged cap pose is derived from bottle and angle. |
| bottle_vel, cap_vel | world linear xyz and angular xyz. Set both for a moving screw. |
| thread | angle in radians, rate, detached flag. The rate is derived from velocities, then retained at release. |
| forces, contact_normals | final normal N and corresponding world unit normals acting on pads, ordered L1 glass/cap, L2 glass/cap, R1 glass/cap, R2 glass/cap. Zero normals mean no load. |
| params | breakaway, running, seal angle, damping, thread friction, pad friction, table friction, cap mass, table z, gravity magnitude |
| diagnostics | maximum sampled penetration and maximum pad force across the call, final glass/table normal N, signed thread resistance impulse per second, axial lift, signed cap clearance along glass axis |

A controller evaluating physical success must separately verify opposed loaded grasps, witnessed release under load, clearance, tilt, force and penetration limits, and the 0.5 s hold. Use one tick per call if monitoring every tick. No policy evaluation was run for from_home, pre_grasped_seated, partially_unscrewed or initially_detached.

## Verification

The FP64 CPU oracle traverses the original 30 links using rotation matrices. It finite-differences COM positions and orientations for Jacobians, assembles a dense kinetic energy matrix with both fingers using the same reduced coordinate, and differentiates kinetic and potential energy for Coriolis and gravity. It uses dense elimination instead of ABA. Seed 3427, 24 worlds, 48 arms, free forward dynamics with randomized velocities and efforts, zero gains. Maximum errors were 3.60178441e-7 m for position, 1.07439012e-6 for rotation matrix entries, 0.00435412632 for acceleration in joint units/s², and 5.67739189e-5 for absolute acceleration error divided by 1 + absolute reference.

All six stage/mode combinations matched **24,115 FP32 values bitwise** per pair of independent 65-world runs (five ticks, mixed attached and detached states). The parity executable also captured a two-tick stage 2 MIT step, replayed twice and compared q with two direct launches. This establishes repeatability for the tested build and device only.

Python suite passed 11 tests plus a separate opt-in Bullet test. It checks regeneration, graph parity, state restore, opposed contacts, mimic loading, tip/fall, rest, projection, MIT clamps and lag, implicit jaw acceleration, resistance randomization, seat and release. Starting at zero angle with no resistance and 24 rad/s cap spin, the thread reached 17.98058 rad at 750 ms, then detached by 800 ms with 12.21 mm lift and −7.79 mm clearance. Reverse spin remained seated. This test injects initial velocity and makes no policy-success claim.

The additional stock test used the Task 1 CUDA screw-joint environment (stock_env.py SHA-256 `8efe23473f1986c4ead4738e46795e66ba7b942ac843ea5d0735cfd5dbea0e0f`, local Bullet 4 checkout `837b91d84b52795633b62cff944a6a57e7417f65`). Two postures and a 2 cm drop, 20 ticks at 1 ms before impact. Peak gravity torque difference 2.45623e-6 N m. Stage 2 MIT peak joint position difference 2.46435e-4 in joint units. Both body xyz differences were zero at FP32 precision. Loaded contact trajectories and policy transfer to stock Bullet remain unverified.

Compute Sanitizer ran both the full parity suite and the 64-world two-tick benchmark across all stages. Each executable returned the following summaries.

```text
memcheck   ERROR SUMMARY: 0 errors
racecheck  RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)
synccheck  ERROR SUMMARY: 0 errors
initcheck  ERROR SUMMARY: 0 errors
```

## Reproduction

From the checkout root, with the read-only asset tree available on popdesk. The script syncs to the isolated task2 directory and sets CUDA_HOME, CUDACXX and PATH. The optional stock test expects the upstream venv and the Task 1 module either in the merged package or in the neighboring checkout.

```bash
./scripts/popdesk_run.sh task2 '
set -eo pipefail
export CUDA_HOME=/usr/local/cuda-12.3 CUDACXX=/usr/local/cuda-12.3/bin/nvcc
export PATH=$HOME/.local/bin:/usr/local/cuda-12.3/bin:$PATH
test -x .venv/bin/python || uv venv --python 3.11 .venv
uv pip install numpy==2.4.6 scipy==1.17.1 pytest==9.2.0
.venv/bin/python scripts/bake_openarm_header.py --output build/rebaked.h
cmp generated/openarm_model.h build/rebaked.h
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_TYPE=Release -DOPENARM_MMP_BUILD_RL=OFF
cmake --build build -j4
build/src/sim/parity_openarm
PYTHONPATH=python .venv/bin/python -m pytest -q tests/test_task2_fast_sim.py
OPENARM_STOCK_PARITY=1 PYTHONPATH=python:../task1/python/openarm_mmp ../../.venv/bin/python -m pytest -qs tests/test_task2_fast_sim.py -k stock_bullet
for tool in memcheck racecheck synccheck initcheck; do
  compute-sanitizer --tool "$tool" --error-exitcode 99 build/src/sim/parity_openarm 2>&1 | tee "build/$tool-parity.log"
  flock -w 300 /tmp/mmp_gpu_bench.lock compute-sanitizer --tool "$tool" --error-exitcode 99 build/src/sim/bench_openarm 2 1 64 2>&1 | tee "build/$tool-bench.log"
done
flock -w 300 /tmp/mmp_gpu_bench.lock build/src/sim/bench_openarm 10 7 | tee build/task2.csv
'
```

Simulator compilation flags included `-O3 -DNDEBUG -std=c++17 --generate-code=arch=compute_86,code=[compute_86,sm_86] -Xcompiler=-fPIC --use_fast_math -lineinfo --ptxas-options=-v`.
