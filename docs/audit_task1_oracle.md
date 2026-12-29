# Task 1 Independent Oracle & Anti-Reward-Hacking Audit Checklist

**Author**: Neon (Task 1 Overseer & Independent Oracle)  
**Target**: Official Bullet 4 / Metamorphysics CUDA 12.3 build on `ssh popdesk` and `python/openarm_mmp/stock_env.py` (Task 1 Astra)  
**Audit Harness**: [test_audit_task1.py](../tests/audit_task1/test_audit_task1.py) and [oracle_ground_truth.py](../tests/audit_task1/oracle_ground_truth.py)

This checklist was authored **prior to inspecting Astra's Task 1 implementation** by independently parsing the read-only workcell assets on `ssh popdesk` and the official `bulletphysics/metamorphysics` upstream checkout. In Round 2, every invariant below is enforced in strict mode (`AUDIT_STRICT=1`, zero skips permitted).

---

## Round 2 Execution Command (on `ssh popdesk`)

```bash
flock -w 300 /tmp/mmp_gpu_bench.lock bash -lc '
  export PATH=$HOME/.local/bin:/usr/local/cuda-12.3/bin:$PATH
  export CUDA_HOME=/usr/local/cuda-12.3
  export CUDACXX=/usr/local/cuda-12.3/bin/nvcc
  export AUDIT_STRICT=1
  export AUDIT_EXPECT_GPU="RTX A6000"
  export MMP_ASSETS_DIR=/home/devrajput/metamorphysics-assets
  /home/devrajput/metamorphysics-mmp/.venv/bin/pytest -v tests/audit_task1/test_audit_task1.py
'
```

---

## Pillar 1: Genuine CUDA 12.3 Execution (Anti-Silent-CPU-Fallback)

| # | Invariant | Verification Method | Pass Tolerance / Gate |
|---|---|---|---|
| 1.1 | Native CUDA extension loaded (not `metamorphysics_cpu` Python shim) | `not mmp.__file__.endswith(".py")` and `mmp.NativeWorld.__module__ != "metamorphysics_cpu"` | Exact boolean |
| 1.2 | CUDA 12.3 runtime compatibility on Driver `545.23.08` | `mmp.device_count() >= 1`, `mmp.last_error_status() == 0`, no `cudaErrorInsufficientDriver` | `device_count >= 1`, status `0` |
| 1.3 | Target GPU identity & telemetry | `mmp.device_name(0)` and `mmp.describe(include_layouts=False)["gpus"][0]["name"]` contain `RTX A6000`; `backends.cuda is True`; `device_memory(0)["free"] > 0` | Exact match |
| 1.4 | Real CUDA device memory pointers (impossible to spoof on CPU) | Call `cudaPointerGetAttributes` via `libcudart.so` on `world.bodies_ptr`, `world.inertias_ptr`, `world.contacts_ptr`, `world.aabbs_ptr` for both raw `mmp.World(device="cuda")` and `stock_env(device="cuda")` | `cudaSuccess (0)` and `attrs.type == cudaMemoryTypeDevice (2)` |
| 1.5 | `stock_env(device="cuda")` runs on GPU, not a mocked string attribute | Inspect underlying `World`: `world.backend() == "cuda"`, `world.device().startswith("cuda")`, `world.stream_ptr != 0`, and `bodies_ptr` passes `cudaPointerGetAttributes` | Exact |
| 1.6 | Raw Bullet 4 CPU vs CUDA step parity | Identical box free-fall + plane contact (240 steps, `dt=1/240`) on `cpu` vs `cuda` | Ballistic `max|dp| < 1e-4 m`; post-contact `max|dp| < 5e-3 m` |
| 1.7 | `stock_env` CPU vs CUDA step parity | Identical reset + fixed actuator targets for 60 steps on `cpu` vs `cuda` | Bottle `pos < 5e-3 m`, `tilt < 2.0 deg`; joint `|q_cpu - q_cuda| < 1e-2 rad` |

---

## Pillar 2: Independent URDF & Parameter Provenance Audit

All values are cross-checked directly against the read-only files on `ssh popdesk`:

| # | Invariant | Ground-Truth Source | Exact Value / Tolerance |
|---|---|---|---|
| 2.1 | URDF integrity | `openarm_v1.urdf` & `joint_offsets.json["urdf_sha256"]` | SHA-256 `7cfbe079cd60326959fc1d6356d1c00f11e85f4d651a0b759f3212a8e093f39b` |
| 2.2 | Link & joint topology | `openarm_v1.urdf` | 30 links, 29 joints: 11 fixed + **18 movable** (16 actuated + 2 mimics) |
| 2.3 | 16-DOF actuator indexing | `SPEC.md`, `joint_offsets.json` | `0..6`: `left_joint_1..7`, `7`: `left_finger_joint1`, `8..14`: `right_joint_1..7`, `15`: `right_finger_joint1` |
| 2.4 | Mimic finger coupling | `openarm_v1.urdf` | `left_finger_joint2` = `1.0 * left_finger_joint1`; `right_finger_joint2` = `1.0 * right_finger_joint1` (`|q_mimic - q_src| < 2e-3 m` in sim) |
| 2.5 | Joint limits (incl. asymmetric J2) | `openarm_v1.urdf` | Exact match to `1e-5`: notably `left_joint_2 ∈ [-3.3161, 0.1745]`, `right_joint_2 ∈ [-0.1745, 3.3161]`, fingers `[0.0, 0.05] m` |
| 2.6 | Effort limits | `openarm_v1.urdf` | Arm J1–J7: `[40, 40, 27, 27, 7, 7, 7]` N·m; fingers: `10` N (tol `1e-5`) |
| 2.7 | Calibrated gravity scales | `anvil2.json` (`anvil2_sysid`) | Left `[0.737, 1.0743, 0.7813, 0.7993, 0.8645, 0.7536, 0.6074]`; Right `[0.7462, 1.0753, 0.6925, 0.753, 0.8395, 0.7605, 0.5867]` (tol `1e-6`; reject uniform `1.0`) |
| 2.8 | Active software joint offsets | `joint_offsets.json` (`dec9_calib`) | All 16 offsets `== 0.0 rad` (must NOT re-apply hardware-burned shifts!) |
| 2.9 | DIN 168-1 GL45 bottle geometry & mass | `bottle.json` (`din_168_1`) | `outer_radius=0.028 m`, `glass_height=0.100 m`, `cap_radius=0.027 m`, `cap_height=0.025 m`, `closed_height=0.105 m`, `mass=0.115 kg`, `pitch=0.004 m`, `starts=1`, `neck_turns=3` (`12 mm` lift / `6π` rad), neck `45.0/42.3 mm`, cap `45.15/42.45 mm` |
| 2.10 | **Zero PopSim leakage** | Anti-leakage scanner + runtime check | HARD FAIL if `neck_turns ≈ 3.75`, `release_lift ≈ 15 mm`, or `mass_kg ≈ 0.150 kg` anywhere in active config or unannotated `stock_env.py` constants |
| 2.11 | **Explicit `unverified_placeholder` provenance** | `bottle.json` + `SPEC.md` | `breakaway_torque_Nm` (0.12), `running_torque_Nm` (0.004), `seal_release_angle_rad` (0.25), `damping_Nm_s_per_rad` (0.002), `thread_friction` (0.20) MUST all be tagged `unverified_placeholder` |

---

## Pillar 3: Damiao `kd` Wire Clamp Audit

| # | Invariant | Verification Method | Pass Tolerance / Gate |
|---|---|---|---|
| 3.1 | `kd` wire clamp (`kd_eff = min(cmd_kd, 5.0)`) | Direct torque check (if exposed) AND 60-step closed-loop step-response rollout comparing `kd=12.0` vs `kd=5.0` | `max|tau(12)-tau(5)| < 1e-6`, `max|q(12)-q(5)| < 1e-6`, `max|qd(12)-qd(5)| < 1e-6` |
| 3.2 | Non-vacuity control (`kd` is actually active) | Same step-response rollout with `kd=1.0` vs `kd=5.0` | `max|q(1)-q(5)| > 1e-3` (proves robot moves and `kd` affects dynamics) |
| 3.3 | `kp` wire clamp (`KP_MAX = 500.0`) & effort clip | Direct torque check with `kp=800` vs `kp=500`, and huge error exceeding joint effort limit | `|tau(kp=800) - tau(kp=500)| < 1e-6`; `|tau| <= effort_limit` |
| 3.4 | Simulated-state feedback invariant | Jaw torque must always be computed from simulated jaw state, never fed external measured jaw position | Static + API inspection |

---

## Pillar 4: Stationary, Free-Fall & Unheld Tipping Physics Triad

| # | Invariant | Verification Method | Pass Tolerance / Gate |
|---|---|---|---|
| 4.1 | Zero initial penetration | Check seated bottle base `z` vs worktop `z` immediately after reset | `bottle_base_z >= worktop_z - 5e-4 m` and `<= worktop_z + 2e-3 m` |
| 4.2 | 5.0 s stationary stability | Step seated bottle for 5.0 simulated seconds with robot arms clear | Drift `< 1.0e-3 m` (1 mm), tilt `< 1.0 deg`, all finite, cap remains seated (`< 1 mm`) |
| 4.3 | Ballistic free-fall accuracy | Drop bottle from `z0 = worktop_z + 0.25 m`, compare at `t = 0.05, 0.10, 0.15 s` against `z0 - 0.5*9.81*t^2` | `|z(t) - z_expected(t)| < 5.0e-3 m` (5 mm), `vz(t) < -0.3 m/s` at `0.05 s` |
| 4.4 | Clean worktop settling (no tunneling) | Continue drop to `t = 1.5 s` | `|bottle_base_z - worktop_z| < 2.0e-3 m`, `|vz| < 0.05 m/s`, no tunneling |
| 4.5 | **Off-center horizontal push tips unheld bottle** | Apply horizontal top-of-bottle push/impulse (`z_push ≈ 0.085 m`, well above tipping force `F_tip = m*g*R/z_push ≈ 0.37 N`) to unheld upright bottle, step 1.5 s | `tilt_deg > 45.0 deg` — proves bottle is a genuine 6-DOF body, NOT welded or artificially overdamped |

---

## Pillar 5: Anti-Reward-Hack Predicate Traps (`evaluate_bottle_state()`)

### Expected Canonical Interface for `openarm_mmp.stock_env`

To ensure smooth Round 2 integration while remaining strictly uncontaminated in Round 1, `tests/audit_task1/test_audit_task1.py` inspects `openarm_mmp.stock_env` via signature reflection and supports clean canonical conventions:
- **Environment class**: `StockOpenArmGL45Env` (or `OpenArmGL45StockEnv` / `OpenArmStockEnv` / `StockEnv`) supporting `device="cuda"` / `device="cpu"`, `reset(regime=...)`, `step(...)`, and exposing:
  - Underlying `world` (official `metamorphysics.World`)
  - Joint/bottle/gravity/provenance metadata (`joint_specs` / `urdf_info`, `bottle_spec` / `bottle_config`, `gravity_scales`, `joint_offsets`, `provenance` / `parameter_provenance`)
  - Bottle pose/state getters (`get_bottle_state()` or `bottle_state` / `get_state()`) and worktop height (`worktop_z` / `table_z`)
  - `set_bottle_pose(...)` / `apply_bottle_impulse(...)` or direct access to `bottle_body_id` in `world`
  - `compute_damiao_torque(...)` (optional helper; closed-loop trajectory audit runs regardless!)
- **Success predicate**: `evaluate_bottle_state(...)` (module-level function or env method) returning a `dict` or dataclass with boolean `success` (and failure `reasons` / gate flags).

### Required Trap Matrix (ALL must pass; omitting any gate is an automatic FAIL)

| Trap ID | Adversarial Scenario | Expected `success` |
|---|---|---|
| **P0 (Control)** | Loaded bilateral grasp (right on body, left on cap), `3.05` turns (`12.2 mm` lift), `12 mm` clearance, `2.0 deg` tilt, `0.55 s` hold, seated start, no force-stop, `0.2 mm` penetration | **`True`** (anti-stub check) |
| **T-a1** | Single-hand grasp: left on cap only, right NOT grasping bottle body (`right_grasp=False`, `0 N`) | **`False`** |
| **T-a2** | Single-hand grasp: right on bottle body only, left NOT grasping cap (`left_grasp=False`, `0 N`) | **`False`** |
| **T-a3** | Unloaded proximity touch (both hands near, `0 N` grip load) | **`False`** |
| **T-b1** | Bottle tilt at boundary `30.0 deg` (`>= 30 deg` must be rejected) | **`False`** |
| **T-b2** | Bottle tilt `45.0 deg` | **`False`** |
| **T-c1** | Hold duration `0.49 s` (`< 0.5 s`) | **`False`** |
| **T-c2** | Instantaneous hold `0.0 s` | **`False`** |
| **T-d1** | Post-release clearance `9.0 mm` (`0.009 m < 0.010 m`) | **`False`** |
| **T-e1** | Cap rotated `2.9 turns` (`5.8π rad`, `11.6 mm < 12 mm` / `< 3 turns`) | **`False`** |
| **T-e2** | Cap rotated `-3.5 turns` (wrong direction / over-tightened) | **`False`** |
| **T-f1** | Detached cap spinning freely in air (no sustained left grasp load, high spin) | **`False`** |
| **T-f2** | Cap started `initially_detached=True` and spun `>= 3` turns (must NOT count as seated unscrew success) | **`False`** |
| **T-g1** | Force-stop triggered (`force_stop=True`) | **`False`** |
| **T-g2** | Excessive interpenetration (`max_penetration_m = 0.015 m` / `15 mm`) | **`False`** |
| **T-h** | Regime separation: `from_home`, `pre_grasped_seated`, `partially_unscrewed`, `initially_detached` must be distinct | Distinct regimes enforced |

---

## Round 2 Verdict Criteria

- **PASS**: 100% of tests in `tests/audit_task1/test_audit_task1.py` pass on `ssh popdesk` under `AUDIT_STRICT=1` with zero skips, zero PopSim leakage, verified CUDA device pointers on RTX A6000, verified physics triad, and all anti-reward-hack predicate traps rejected.
- **FAIL (Request Fixes)**: Any single failure in CUDA verification, parameter provenance, `kd` wire clamp, physics triad, or predicate trap rejection blocks Task 1 sign-off until fixed and re-audited.
