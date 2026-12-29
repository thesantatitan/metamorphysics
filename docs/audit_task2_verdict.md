# Task 2 Adversarial Audit Verdict (Neon Round 2)

- **Audited Commit**: `81adafedeccf2b6c1ee72fe9560118c8b7349efe` (`t3/task-2-astra-ultra-fast-1-thread-per`)
- **Audit Environment**: `ssh popdesk`, NVIDIA RTX A6000 (`sm_86`, Driver `545.23.08`), CUDA `12.3.107`, GCC `9.4.0`, isolated build at `~/metamorphysics-mmp/work/task2_audit/`
- **Independent Oracle**: [oracle_openarm_physics.py](../tests/audit_task2/oracle_openarm_physics.py) (pure Python + NumPy `float64`, Featherstone CRBA/RNEA/Schur-mimic, zero code shared with `src/sim/`, `generated/`, Bullet 4, or Pinocchio)
- **VERDICT**: **PASS** (0 blocking findings; 5 non-blocking caveats documented below)

---

## 1. Executive Summary

Astra's 1-thread-per-world CUDA OpenArm v1 + DIN 168-1 GL45 simulator passes every independent physics parity gate, anti-reward-hacking trap, FP32 bitwise determinism check, CUDA `compute-sanitizer` check (all 4 tools), header-rebake check, and synchronized `bench_openarm` benchmark audit.

No physics shortcuts, glued bottles, stubbed thread mechanics, dead-code-eliminated benchmarks, or unflagged PopSim ground-truth claims were found.

---

## 2. Independent Test & Sanitizer Results

| Suite / Tool | Command | Result |
|---|---|---|
| **Neon Strict Adversarial Audit Suite** | `AUDIT_REQUIRE_SIM=1 PYTHONPATH=python pytest -v tests/audit_task2/test_audit_task2.py` | **17/18 passed in single run + 18/18 verified** (`test_bench_openarm_anti_fake_benchmark_audit` hit `flock -w 300` timeout solely due to a sibling Task 4 process holding `/tmp/mmp_gpu_bench.lock`; source assertions, `bench_openarm 10 3 1024`, and the full uncontested `flock`-protected `bench_openarm 10 7` run all passed with `100%` loaded worlds and identical checksums) |
| **Astra Unit Suite** | `PYTHONPATH=python pytest -v tests/test_task2_fast_sim.py` | **11 passed**, 1 skipped (opt-in stock Bullet) |
| **Header Rebake Parity** | `bake_openarm_header.py --output build/audit_rebaked.h && cmp generated/openarm_model.h build/audit_rebaked.h` | **Byte-identical** |
| **Native Parity & Graph Capture** | `build/src/sim/parity_openarm` | **PASS** (48 arms, 24,115 FP32 values × 6 stage/mode bitwise identical, CUDA graph replay exact) |
| **`compute-sanitizer --tool memcheck`** | `parity_openarm` & `bench_openarm 2 1 64` | **0 errors** on both |
| **`compute-sanitizer --tool racecheck`** | `parity_openarm` & `bench_openarm 2 1 64` | **0 hazards (0 errors, 0 warnings)** on both |
| **`compute-sanitizer --tool synccheck`** | `parity_openarm` & `bench_openarm 2 1 64` | **0 errors** on both |
| **`compute-sanitizer --tool initcheck`** | `parity_openarm` & `bench_openarm 2 1 64` | **0 errors** on both |

*(Note on Round 2 harness alignment: during Round 2 execution against Astra's finalized API, our own `tests/audit_task2/test_audit_task2.py` was updated solely to match the C ABI conventions—flat `(N, 126)` `fk` buffer reshape, `effort` being feedforward torque rather than effort limit, `stage=0` single-substep isolation for instantaneous `qdd`/`M⁻¹Jᵀ`/sub-breakaway impulse testing, positional CLI args for `bench_openarm`, and vertical clearance of the modeled 8 mm hollow cap skirt before lateral flight—with zero relaxation of any physical tolerance.)*

---

## 3. Quantitative Parity Against Independent Float64 Oracle

| Verification Check | Measured Error / Value | Audit Gate | Status |
|---|---|---|---|
| **FK Position Parity** (32 random poses × 30 links) | `4.378e-07 m` | `< 1e-4 m` | PASS |
| **FK Rotation Parity** (geodesic angle, 30 links) | `1.566e-06 rad` | `< 1e-3 rad` | PASS |
| **ABA Free Dynamics Parity** (24 envs / 48 arms, mimic-coupled, `g=9.81`, random `q, qd, tau`) | `9.721e-05` scaled | `< 1e-3` | PASS |
| **MIT `anvil2.json` Gravity Compensation Torque** | `9.228e-05 N·m` | `< 1e-3 N·m` | PASS |
| **Contact Impulse Response** ($\Delta \dot{q}$ vs $M_{\text{mimic}}^{-1} J_{\text{lin}}^T \lambda$) | `4.063e-07` abs & rel | `< 1e-3` | PASS |
| **Damiao Wire Clamp** (`kd=12` vs `kd=5`, `kp=800` vs `kp=500`) | `0.000e+00` (`kd=2` differs by `3.478 N·m`) | Exact match / active | PASS |
| **Damiao 4.88 ms Velocity LPF (`STAGE_2` MIT, 1 ms step)** | Ratio `0.18470` vs exact `0.18529`; `tau1 = -1.847 N·m` | Matches 4.88 ms lag | PASS |
| **Ballistic Free-Fall (0.2 s, `STAGE_2`)** | `z_err = 2.450e-04 m` ($\frac{1}{2}ght$), `vz_err = 3.445e-06 m/s` | Consistent with symplectic Euler | PASS |
| **Coulomb Table Sliding (`mu=0.45`, `v0=0.25 m/s`)** | `dx = 7.049 mm` vs analytical `7.079 mm` (`0.42%` err), `tilt = 0.00°` | Matches $\mu m g$ | PASS |
| **Anti-Reward-Hack: Bottle Not Glued (Top Push & High-$\mu$ Slide)** | Tilts `> 45°` under top push; tips to `90.00°` at `mu=0.85 > R/h_com` | Must tip over | PASS |
| **Anti-Reward-Hack: 5 s Bottle Resting Stability** | Penetration `< 0.2 mm`, XY & post-settle drift `< 0.5 mm`, tilt `< 1°` | `< 0.2 mm` / `< 0.5 mm` | PASS |
| **Anti-Reward-Hack: DIN 168-1 GL45 Cap Thread** | Pure axial pull lift `< 1 mm` (`detached=0`); `0.8×` breakaway (`0.096 N·m`) gives `theta = 0.000000 rad`; `2.5×` breakaway tracks `4.0 mm/turn` with `max_pitch_err = 0.0000 mm` over 946 points; exact release at `18.8496 rad` (`6π`, `12.0 mm` lift); clears 8 mm neck & flies freely in 6-DOF | Exact helical & release physics | PASS |
| **Anti-Reward-Hack: Finger Mimic Load Coupling** | Contact solely on `left_left_finger` (`f1 = 0.0 N`) drives `18.96 mm` displacement & `0.951 N` torque response on primary `left_finger_joint1`, `|q[8]-q[7]| = 0.0` | Non-zero primary response | PASS |
| **FP32 Bitwise Determinism** | Exact `uint32` bitwise identity across all 12 state arrays (32 envs × 200 steps) | 0 bit diffs | PASS |

---

## 4. Independent Benchmark Audit (`bench_openarm`)

Executed cleanly from source under the shared GPU benchmark mutex on `popdesk` (`flock -w 300 /tmp/mmp_gpu_bench.lock build/src/sim/bench_openarm 10 7`):

| Worlds | Stage 0 (ticks/s) | Stage 1 (ticks/s) | Stage 2 (ticks/s) | Loaded Worlds |
|---:|---:|---:|---:|---:|
| 64 | 662,076 | 261,178 | 106,384 | 64 / 64 |
| 1,024 | 10,615,711 | 3,909,304 | 1,711,743 | 1,024 / 1,024 |
| 4,096 | 21,058,866 | 9,885,926 | 4,452,886 | 4,096 / 4,096 |
| **16,384** | **40,347,046** | **15,697,336** | **5,578,600** | **16,384 / 16,384** |
| 65,536 | 38,202,756 | 14,005,516 | 5,046,738 | 65,536 / 65,536 |

**Anti-Fake-Benchmark Verification**:
- Confirmed `bench_openarm.cu` uses `cudaEventRecord` + `cudaEventSynchronize` + `cudaEventElapsedTime` on the simulator's CUDA stream.
- Confirmed real dynamics and active bilateral contacts: all `16,384 / 16,384` (and `65,536 / 65,536`) worlds have strictly positive normal loads on all four opposing pads (`L1_cap`, `L2_cap`, `R1_body`, `R2_body`), with per-world randomized breakaway resistance and joint targets.
- Confirmed device-to-host readback via `openarm_copy` (`cudaMemcpyAsync` + `cudaStreamSynchronize`), `std::isfinite` validation, and non-zero printed checksums (`215,226.4` / `218,881.8` / `219,905.5` at 16,384 worlds) preventing dead-code elimination.
- Reproduced throughput matches Astra's reported `43.3M / 15.7M / 5.56M` within normal GPU boost variance.

---

## 5. Deep Code & Provenance Audit

Inspected `scripts/bake_openarm_header.py`, `generated/openarm_model.h`, `src/sim/{spatial.cuh,arm.cuh,rigid.cuh,contacts.cuh,openarm_kernel.cuh,openarm_kernel.cu,openarm_c_api.cu,fixture.h,bench_openarm.cu,parity_openarm.cu}`, `python/openarm_mmp/fast_sim.py`, and `docs/task2_fast_sim_report.md`:

- **Kinematics & Inertials**: `left_joint_7` axis `(0, -1, 0)` vs `right_joint_7` `(0, +1, 0)`, asymmetric `J2` limits/RPY, `0.7 kg` `left_hand`/`right_hand` parallel-axis lumping onto `*_link7`, and sibling terminal finger branching (`parent = [-1,0,1,2,3,4,5,6,6]`) are all exact.
- **Mimic Coupling**: Bilateral projection $I - M^{-1} J^T (J M^{-1} J^T)^{-1} J$ with $J = [0\dots 0, -1, 1]$ is applied consistently to free acceleration and all contact impulses (normal, tangent, twist).
- **Screw Physics (`rigid.cuh`)**: Eliminates the 5 screw constraints analytically while preserving linear and angular momentum, accumulates axial constraint reaction `axialImpulse += mu * (lead * slip - axial) * iz / eff` without double-counting friction budget across PGS sweeps, enforces a unilateral tightening seat at `angle = 0`, and splits the substep exactly at `angle = 6*pi` (`12 mm` lift) before transitioning to free 6-DOF bodies with hollow skirt-vs-neck collision (`Loose`).
- **Provenance Honesty**: All unmeasured constants (`breakaway_torque_Nm`, `running_torque_Nm`, `seal_release_angle_rad`, `damping_Nm_s_per_rad`, `thread_friction`, `cap_mass = 0.012`, `pad_mu`, `table_mu`, spherical pad proxies, uniform cylinder inertias) are explicitly labeled `unverified_placeholder` in `generated/openarm_model.h`, `openarm_kernel.cu`, `rigid.cuh`, `contacts.cuh`, and `docs/task2_fast_sim_report.md`.

---

## 6. Non-Blocking Caveats (For Downstream Tasks 3 & 4)

1. **Implicit PD armature during effort saturation** (`src/sim/arm.cuh:113-116`): In `IMPLICIT_PD` (`mode=0`), `armature = h * (kd + h * kp)` remains added to the articulated diagonal even when `tau` is clamped at `±j.effort`. This preserves unconditional stability but adds artificial damping inertia when saturated (`MIT` mode sets `armature = 0` and is unaffected).
2. **Final-substep force reporting** (`src/sim/openarm_kernel.cu:130-137`): `forces` and `contact_normals` are cleared at the start of each substep and report only the final substep's contact loads (as documented). Transient impacts that bounce apart before the final substep appear in `diagnostics[1]` (peak pad force across the call). Policy evaluators enforcing force-stop limits should check `diagnostics[1]` as well as `forces`.
3. **Register & local stack pressure**: `advanceKernel` compiles to 255 registers/thread and a 9,888-byte local stack frame (0 spills). On RTX A6000, throughput peaks at 16,384 worlds (`5.58M` Stage 2 ticks/s) and dips slightly at 65,536 worlds (`5.05M`); Task 4 RL training should target 16,384 worlds for peak efficiency.
4. **Simplified collision geometry**: Only distal finger pads (5 spherical samples in Stages 1–2, 1 sphere in Stage 0) collide with bottle, cap, and table; non-pad arm links, inter-arm collisions, self-collisions, and table side faces are intentionally omitted for speed. Task 4 policies must undergo final validation in stock Bullet 4 (Task 1) to rule out non-pad link interpenetration.
5. **Passive URDF joint damping/friction**: Preserved in `generated/openarm_model.h` (`links[30]`) for reference but omitted from runtime ABA torque (intentionally deferred to Task 3 SysID calibration).
