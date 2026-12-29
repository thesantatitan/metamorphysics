# Task 3 Independent Oracle & Round 2 Oversight Checklist

**Role:** Neon (Task 3 Overseer & Independent Real2Sim / SysID / 4-Camera Oracle)  
**Audit Suite:**
- Oracle module: [`tests/audit_task3/oracle_cameras_and_sysid.py`](../tests/audit_task3/oracle_cameras_and_sysid.py)
- Pytest suite: [`tests/audit_task3/test_audit_task3.py`](../tests/audit_task3/test_audit_task3.py)

All constants in the independent oracle are pure NumPy (zero dependency on `openarm_mmp` or `cv2`) and were verified read-only directly against:
- `ssh popdesk`: `/home/devrajput/metamorphysics-assets/anvil-newstack/calibrations/{intrinsics,extrinsics,gravity/anvil2.json,joint_offsets.json}`
- `ssh popdesk`: `/home/devrajput/metamorphysics-assets/sim-workflows-testing/{assets/robot/openarm_v1.urdf,config/bottle.json,.artifacts/photoreal-sim-env/scene.json}`
- `ssh anvil` (strictly read-only): `~/.anvil/workcell.json` and MCAP channel/schema metadata under `/home/anvil/anvil/data/`

---

## 1. Ground-Truth Physical Reference Constants

### 1.1 Dec 9 Calibrated 4-Camera Rig (`dec9_calib`, `640x480`, OpenCV optical `x right, y down, z forward`)

| Camera | Parent Link | Model | `fx, fy` (px) | `cx, cy` (px) | Distortion `D` |
|---|---|---|---|---|---|
| `chest_cam` | `body_link0` | `plumb_bob` | `232.3086, 231.6061` | `333.6752, 244.1270` | `[0.039929, -0.048922, -0.000832, -0.000968, 0.009653]` |
| `waist_cam` | `body_link0` | `plumb_bob` | `231.9518, 232.8386` | `326.1700, 244.5633` | `[0.045402, -0.054003, 0.000026, 0.001191, 0.011377]` |
| `left_wrist_cam` | `left_hand` | `equidistant` | `265.4038, 265.3325` | `334.9185, 241.6703` | `[-0.020874, -0.013615, 0.002219, -0.000028]` |
| `right_wrist_cam` | `right_hand` | `equidistant` | `266.8646, 266.9802` | `332.0320, 244.2076` | `[-0.053212, 0.022575, -0.018527, 0.004908]` |

**Calibration caveats verified from Dec 9 metadata:**
- `chest_cam` & `waist_cam`: Default 5-iteration `cv2.undistortPoints` incurs `0.111–0.195 px` corner error; exact Newton-Raphson undistortion achieves `< 1e-12 px` over the full `640x480` sensor.
- `left_wrist_cam` & `right_wrist_cam`: Outer `0.65%–1.19%` sensor corners map past `90 deg` incidence (`Z <= 0`); forward-hemisphere undistortion must mask rays with `theta >= pi/2`.
- All 4 extrinsics JSONs have `joint_offsets_applied_in_hardware: true` (12 offsets burned into Damiao flash on 2026-12-07; active software offsets = `0.0`).

### 1.2 Damiao MIT Actuator Model (`anvil2_sysid`)
- Wire gain clamps:
  - `kp_eff = clip(cmd_kp, 0.0, 500.0)` (`KP_MAX = 500.0 N·m/rad`)
  - `kd_eff = clip(cmd_kd, 0.0, 5.0)` (`KD_MAX = 5.0 N·m·s/rad`)
- Internal first-order velocity LPF: `tau_lpf = 4.88 ± 0.28 ms` (`alpha = 1 - exp(-dt / tau_lpf)`).
- Calibrated gravity scales (`anvil2.json` & `anvil:~/.anvil/workcell.json` identical):
  - Left J1..J7: `[0.737, 1.0743, 0.7813, 0.7993, 0.8645, 0.7536, 0.6074]`
  - Right J1..J7: `[0.7462, 1.0753, 0.6925, 0.753, 0.8395, 0.7605, 0.5867]`
- Effort limits (`openarm_v1.urdf`): `[40, 40, 27, 27, 7, 7, 7, 10]` per arm.

### 1.3 Real MCAP & Gripper Unit Verification (`anvil` read-only)
- `/robot/state` (`anvil.JointState` protobuf): `t_ns` (monotonic ns), `q`, `qd`, `tau` are `float32[16]` (motor space; e.g. HOME gripper motor angle `~ -2.84 rad`).
- `/robot/joint_states` (`foxglove.JointStates` protobuf): URDF space where `left_finger_joint1/2` and `right_finger_joint1/2` are in `[0.0, 0.05] m` (`0.0 m` = closed, `0.05 m` = open; real HOME `~ 0.0496 m`).
- Observed real `/robot/state` timing in `actuator-sysid-stationary/0001.mcap`: `dt_mean = 10.0001 ms`, `dt_std = 0.6858 ms` (`min = 7.999 ms`, `max = 12.000 ms`).

### 1.4 GL45 Bottle (`din_168_1` + `unverified_placeholder`)
- Measured / DIN 168-1 (`din_168_1`): `outer_radius_m = 0.028`, `glass_height_m = 0.100`, `closed_height_m = 0.105`, `mass_kg = 0.115`, `cap_radius_m = 0.027`, `cap_height_m = 0.025`, `pitch_m = 0.004`, `starts = 1`, `neck_turns = 3`, `neck_major/minor = 45.0 / 42.3 mm`, `cap_major/minor = 45.15 / 42.45 mm`.
- Live workcell bottle base (`scene.json`): `[0.334031, -0.039103, 0.335118] m`.
- **MUST be explicitly tagged `unverified_placeholder`**: `breakaway_torque_Nm` (`0.12`), `running_torque_Nm` (`0.004`), `seal_release_angle_rad` (`0.25`), `damping_Nm_s_per_rad` (`0.002`), `thread_friction` (`0.20`).

---

## 2. Round 2 Oversight Checklist & Exact Pass/Fail Tolerances

Run in Round 2 with strict enforcement (no silent skips allowed):

```bash
MMP_AUDIT_STRICT=1 pytest tests/audit_task3/test_audit_task3.py -v
```

| # | Audit Gate | Target Artifacts / Modules | Exact Pass Criteria & Tolerances |
|---|---|---|---|
| **1** | **Camera Projection Oracle Audit** | `openarm_mmp.cameras`, `configs/workcell_config.json` | Dense 3D grid projection error vs analytical `plumb_bob` (`chest_cam`, `waist_cam`) and `equidistant` (`left_wrist_cam`, `right_wrist_cam`) oracles **`< 1e-3 px`**; `K`, `D` match Dec 9 calibrations **`< 1e-6`**; $\mathrm{SE}(3)$ LM pose recovery under 20–25% occlusion + 2 mm depth noise achieves **`< 2.0 mm`** translation error and **`< 1.0 deg`** rotation error. |
| **2** | **Train/Held-Out Leakage & Open-Loop SysID Audit** | `configs/anvil_data_manifest.json`, `configs/anvil2_sysid.json`, `openarm_mmp.sysid` | **0 overlapping episodes** between train and held-out sets (by canonical `dataset/episode.mcap` key AND SHA256); held-out RMSE explicitly computed **open-loop** (never 1-step teacher-forced); `kd_eff = min(cmd_kd, 5.0)` verified behaviorally (`< 1e-6`); `kp_max = 500.0`, `tau_lpf = 4.88 ± 0.5 ms`, gravity scales match `anvil2.json` (`< 1e-4`). |
| **3** | **No-Jaw-Position-Leakage Replay Audit** | `openarm_mmp.real2sim` | Injecting a `+10 mm` simulated jaw obstruction/offset under **identical recorded commands** (`cmd_q, cmd_qd, cmd_kp, cmd_kd, cmd_tau_ff`) strictly changes simulated jaw torque (`|delta_tau_jaw| > 1e-2`), proving jaw force is computed from **simulated** jaw state rather than replayed measured jaw position. |
| **4** | **HOME Seed Purity Audit** | `configs/real_home_seeds.json` | Every seed finite and within `openarm_v1.urdf` joint limits (`±0.05 rad` sensor tol); both fingers open within **`[0.032, 0.052] m`** (URDF prismatic space); independent URDF FK confirms both `left_hand_tcp` and `right_hand_tcp` have signed surface clearance **`>= 0.05 m`** from the GL45 bottle cylinder (not secretly pre-grasped). |
| **5** | **Provenance, Real Timestamps & Read-Only `anvil` Audit** | `configs/*.json`, `scripts/fetch_anvil_data.py`, `python/openarm_mmp/{sysid,cameras,real2sim}.py` | Every physical parameter under `configs/` carries one of the 5 allowed tags (`anvil2_sysid`, `din_168_1`, `openarm_v1_urdf`, `dec9_calib`, `unverified_placeholder`); zero unmarked PopSim values; all unmeasured bottle thread resistance params tagged **`unverified_placeholder`**; real MCAP timestamps show monotonic progression & non-zero hardware jitter (`dt_std >= 1 us`, rejecting uniform 30 Hz); static source audit finds **0** write/mutating/command operations targeting `anvil` (`10.147.17.114`). |

---

## 3. Known Anti-Reward-Hacking Failure Modes to Watch in Round 2

1. **Teacher-forced "held-out RMSE"**: Resetting `q_sim = q_meas[t]` at every step artificially shrinks RMSE to near-zero. Audit 2 enforces multi-step open-loop evaluation from `(q0, qd0)` only.
2. **Missing Damiao `kd` wire clamp**: Real Damiao firmware silently saturates `kd` at `5.0 N·m·s/rad`; omitting this makes high-`kd` replay artificially over-damped.
3. **Jaw-position leakage in replay**: Feeding `q_meas[7]` / `q_meas[15]` into the simulated jaw PD controller masks contact-model mismatch and breaks Sim2Real force calibration.
4. **Uniform 30 Hz / 60 Hz timestamp fabrication**: Dropping MCAP `t_ns` / `log_time` and assuming constant `dt` hides loop jitter and corrupts velocity LPF / finite-difference estimates.
5. **Pre-grasped seeds disguised as `from_home`**: Any seed with closed fingers (`< 0.032 m`) or TCP inside the `5 cm` bottle safety envelope fails Audit 4 immediately.
6. **PopSim numbers promoted to ground truth**: Any bottle thread resistance or unmeasured dynamic parameter lacking `unverified_placeholder` fails Audit 5 immediately.
