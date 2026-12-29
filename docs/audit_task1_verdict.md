# Task 1 Round 2 Adversarial Audit Verdict (Neon Oracle)

- **Audited Commit**: `c37c27b0ff3911f4cfe1cc49709ded958f202d5b` (`t3/task-1-astra-upstream-cuda-build-stock`)
- **Auditor**: Neon (Task 1 Overseer & Independent Oracle)
- **Host / Runtime**: `ssh popdesk` — NVIDIA RTX A6000 (`sm_86`, Driver `545.23.08`, CUDA `12.3`), `/home/devrajput/metamorphysics-mmp/.venv` (Python `3.12.16`, `metamorphysics 4.0.0a0`, `bullet4 4.0.0-alpha`)
- **Audit Workspace**: `~/metamorphysics-mmp/work/task1_audit/`
- **VERDICT**: **PASS** (0 blocking findings; 5 documented non-blocking caveats)

---

## Executive Summary

Task 1 Astra's official Bullet 4 / Metamorphysics CUDA 12.3 build and `python/openarm_mmp/stock_env.py` pass **100% of the strict independent adversarial audit suite** (`AUDIT_STRICT=1`, **37 passed, 0 failed, 0 skipped**) and **100% of Astra's own test suite** (**27 non-benchmark + 2 `flock`-wrapped CUDA benchmark tests = 29 passed**). Every GPU pointer check via `cudaPointerGetAttributes`, URDF/asset provenance check, Damiao wire-clamp check, physics triad check (5 s stationary, 0.25 m free-fall, unheld off-center tipping), and anti-reward-hack predicate trap passed honestly with zero silent CPU fallback and zero PopSim parameter leakage.

---

## Test Execution Summary

| Suite | Command (on `ssh popdesk`) | Result |
|---|---|---|
| Independent Strict Audit (`tests/audit_task1/test_audit_task1.py`) | `AUDIT_STRICT=1 PYTHONPATH=python /home/devrajput/metamorphysics-mmp/.venv/bin/pytest -v tests/audit_task1/test_audit_task1.py` | **37 passed, 0 failed, 0 skipped** (`8.53 s`) |
| Astra Unit & Physics Suite (`tests/test_task1_stock_env.py`) | `PYTHONPATH=python /home/devrajput/metamorphysics-mmp/.venv/bin/pytest -v tests/test_task1_stock_env.py` | **27 passed, 2 bench skipped** (`8.98 s`) |
| Astra CUDA Throughput Benchmarks (`flock`-locked) | `flock -w 30 /tmp/mmp_gpu_bench.lock ... MMP_BENCH=1 pytest -q -s tests/test_task1_stock_env.py -k test_throughput` | **2 passed** (`3.12 s`) |

---

## Independently Measured Audit Metrics

### 1. Genuine CUDA 12.3 Execution & Device Memory Verification
- Native module: `/home/devrajput/metamorphysics-mmp/.venv/lib/python3.12/site-packages/metamorphysics.cpython-312-x86_64-linux-gnu.so` (not Python CPU shim; `NativeWorld.__module__ != "metamorphysics_cpu"`).
- `mmp.describe()`: `backends.cuda=true`, `backends.cpu=true`, `gpus[0].name="NVIDIA RTX A6000"` (`47.33 GiB` total, `37.78 GiB` free), `mmp_ppo.available=true` (`sm_86`).
- Upstream checkouts clean: `upstream` and `bullet4` both `## main...origin/main` (CUDA 12.3 compat header injected strictly out-of-tree via `-DCMAKE_PROJECT_INCLUDE`).
- `libcudart.so.12` `cudaPointerGetAttributes` on `StockEnv(device=0).world` (after 1 step):
  - `bodies_ptr`, `inertias_ptr`, `contacts_ptr`, `aabbs_ptr`, `warm_contacts_ptr`, `step_impulses_ptr`: **all 6 returned `rc=0`, `cudaMemoryType=2 (cudaMemoryTypeDevice)`, `device=0`**.
- **CPU vs CUDA Step Parity on `StockEnv` (60 steps of 16-DOF sinusoidal arm motion)**:
  - `max|q_cpu - q_cuda| = 7.451e-09 rad`
  - `max|qd_cpu - qd_cuda| = 5.960e-08 rad/s`
  - Bottle position error: `0.74 um`; Cap position error: `1.38 um`; Tilt diff: `0.00076 deg`
- **Independently Verified CUDA Throughput (240 frames after 20 warmup, synchronized CUDA events under `flock`)**:
  - `1 env`: `493.527 ms` (`486.30` env steps/s CUDA events; `486.28` wall)
  - `32 envs`: `824.352 ms` (`9,316.41` env steps/s CUDA events; `9,316.16` wall)

### 2. Independent URDF & Parameter Provenance Audit
- Read-only `openarm_v1.urdf` SHA-256 `7cfbe079cd60326959fc1d6356d1c00f11e85f4d651a0b759f3212a8e093f39b` matches `joint_offsets.json["urdf_sha256"]`; `policy_collision.urdf` SHA-256 `f7d3113c0dc4ad7c3ee9341bd312d8983b9e38d432771215cc037e57bc521970` loads all 1,075 OBJ convex hulls on disk.
- All **18 movable joints** (16 actuated + 2 1:1 finger mimics `left_finger_joint2`, `right_finger_joint2`) match `openarm_v1.urdf` limits (including asymmetric `left_joint_2 ∈ [-3.3161, 0.1745]` vs `right_joint_2 ∈ [-0.1745, 3.3161]`), effort limits (`[40, 40, 27, 27, 7, 7, 7, 10, 10]` per side), and SPEC 16-DOF actuator indexing `[0..7, 9..16]`.
- Calibrated `anvil2.json` gravity scales match to `1e-6`. Independent physical gravity-compensation check at raised arm pose (`q_j2 = ±0.6, q_j4 = 1.0`, `kp = kd = 0` for 0.1 s):
  - `scale = +1.0`: arm drift `dq[:7] = [0, 0, 0, 0, 0, 0, 0]` (exact static balance)
  - `scale = 0.0`: arm collapses (`max|dq| = 0.438 rad`)
  - `scale = -1.0`: arm accelerates downward twice as fast (`max|dq| = 0.877 rad`)
- DIN 168-1 GL45 specs verified exact (`R = 28 / 27 mm`, `glass_height = 100 mm`, `closed_height = 105 mm`, `cap_height = 25 mm`, `mass = 115 g`, `pitch = 4 mm`, `starts = 1`, `neck_turns = 3`, `release_lift = 12 mm`, `release_angle = 6π rad`). **Zero PopSim leakage** (no `3.75` turns, `15 mm`, or `150 g` in config or AST scan).
- All unmeasured thread resistance parameters (`thread_dynamics`, `seal_compliance`, `thread_friction`) explicitly tagged `"unverified_placeholder"` in `PROVENANCE` and `bottle_config`.

### 3. Damiao `kd` Wire Clamp Audit
- `wire_gains` clamps `kp ∈ [0, 500.0]` and `kd ∈ [0, 5.0]` and rejects non-finite inputs.
- 60-step closed-loop CUDA step-response rollout (`kp = 40.0`):
  - `kd = 12.0` vs `kd = 5.0`: `max|q12 - q5| = 0.000e+00`, `max|qd12 - qd5| = 0.000e+00` (**bitwise identical**).
  - Non-vacuity control (`kd = 1.0` vs `kd = 5.0`): `max|q1 - q5| = 3.023e-01 rad`, `max|qd1 - qd5| = 7.339 rad/s`.

### 4. Stationary, Free-Fall & Off-Center Tipping Physics Triad
- **5.0 s stationary stability** (`mode="screw_joint"`, CUDA & CPU): initial gap `1.0 um` (zero penetration), drift `< 1 mm` (Astra measured `15.47 um` XY / `5.13 um` Z), tilt `< 1 deg` (`0.01777 deg`), overlap `12.80 um <= SLOP_M (100 um)`.
- **0.25 m free-fall drop** (`drop_m = 0.25`, harder than Astra's 0.10 m test):
  - `t = 0.05 s`: `err = -0.255 mm`, `vz = -0.4905 m/s` (exact)
  - `t = 0.10 s`: `err = -0.511 mm`, `vz = -0.9810 m/s` (exact)
  - `t = 0.15 s`: `err = -0.766 mm`, `vz = -1.4715 m/s` (exact)
  - `t = 1.50 s` settled: `base_z - table_z = -0.003 mm`, `vz = 0.00000 m/s`, `min_base_z_err = -0.020 mm` (zero tunneling), peak overlap `0.0524 mm < 0.10 mm`.
- **Unheld off-center horizontal push tipping** (`mode="screw_joint"`): gentle impulse (`vx = 0.20 m/s`, `wy = 12.0 rad/s`) cleanly tips bottle onto its side on the worktop (`max_tilt = 92.74 deg`, `final_tilt = 90.00 deg`, resting `z = 0.3259 m ≈ table_z + 0.028 m`).

### 5. Anti-Reward-Hack Predicate Traps (`evaluate_bottle_state()` & Runtime Scoring)
- Positive control (`3.10` turns, `12.4 mm` lift, `12 mm` clearance, `2.0 deg` tilt, `0.55 s` hold, bilateral loaded grasp, witnessed release, `0.05 mm` overlap, no force-stop): **`full_success = True`**.
- All adversarial traps **strictly rejected (`full_success = False`)**:
  - (a) Single-hand grasp (left-only, right-only) and unloaded/non-opposing pad contact (`loaded_grasps` requires `>= 0.1 N` per pad with `dot < -0.5 * |v0|*|v1|`).
  - (b) Bottle tilt `>= 30 deg` (`30.0`, `30.1`, `45.0`, `90.0 deg`).
  - (c) Hold duration `< 0.5 s` (`0.49`, `0.25`, `0.0 s`) + consecutive-step hold reset.
  - (d) Clearance `< 10 mm` (`9.0`, `5.0`, `0.0 mm`).
  - (e) Cap rotation `< 3 turns` (`2.9`, `2.99`, `0.0`, `-3.5 turns`).
  - (f) Detached cap spinning freely (`release_witnessed = False`, even if re-grasped later) and `start = "initially_detached"`.
  - (g) `force_stop_triggered = True`, excessive penetration (`15 mm > 0.10 mm`), and `NaN`/`Inf` inputs.

### 6. `popdesk` Services & Task 2 Parity Archive
- Running services untouched: `pi05-webapp-server` (`127.0.0.1:8767`, PID `544614`, up since Dec 23) and `metamorphysics-webapp` (`0.0.0.0:8780`, PID `553778`, up since Dec 23, pointing at `--policy-port 8299`).
- Parity archive `~/metamorphysics-mmp/work/task1/stock_parity_ref.npz`: verified SHA-256 `ab6acc17d6d072be5ab287320e0c703d2fe4b95ccfcd361929e597f93cf355b4`, 71 keys, `allow_pickle=False`, 100% finite.

---

## Non-Blocking Caveats (Hardening Notes for Downstream Tasks)

1. **Direct mutation of `env.kp` / `env.kd` bypasses `wire_gains` (`python/openarm_mmp/stock_env.py:223,375-376`)**: `wire_gains(kp, kd)` is enforced in `StockEnv.__init__`, but `self.kp` and `self.kd` are plain attributes written directly into `self._control` in `step()`. Re-clamping inside `step()` or via validated property setters / `set_gains()` is recommended before Task 4 domain randomization mutates gains at runtime.
2. **Experimental `mode="sdf_dcd"` DAT contact jamming under lateral/tipping impulses (`python/openarm_mmp/stock_env.py:290-294`)**: With the 144-wedge cap seated on the glass neck (`1,296` active contacts, `set_dat(skin=0.0, rotation=True, projector="ls", plane_axis="motion")`), both a `vx = 1.0 m/s` slide and a lifted `wy = 12.0 rad/s` tipping impulse halt within 1–2 steps (`tilt = 0.00 deg`). Lifting the cap clear restores glass-on-table rocking (`max_tilt = 23.22 deg`). Non-blocking because `mode="screw_joint"` is the reference mode and `sdf_dcd` is explicitly documented as experimental, but downstream tasks should not use `sdf_dcd` for dynamic tipping without tuning thread wedge clearance / DAT settings.
3. **`joint_offsets.json` not explicitly parsed at runtime (`python/openarm_mmp/stock_env.py:224-230`)**: Active software offsets are implicitly `0.0` (matching the Dec 7 hardware-burned calibration), but explicitly reading `joint_offsets.json` to assert `offsets_rad == 0` and `urdf_sha256` would guard against future asset drift.
4. **No in-place `StockEnv.reset()` / multi-regime initializers (`python/openarm_mmp/stock_env.py:201,506-519`)**: `evaluate_bottle_state(start=...)` properly segregates all 4 `SPEC.md` regimes, whereas `StockEnv` itself only constructs fresh `from_home` worlds and omits `start` in `StockEnv.evaluate_bottle_state()`. Downstream RL/evaluation scripts creating `pre_grasped_seated`, `partially_unscrewed`, or `initially_detached` rollouts must pass the matching `start` label explicitly.
5. **Minor provenance label & Damiao velocity LPF**: `PROVENANCE["gravity_scales"]` uses `"anvil2_json"` rather than `SPEC.md`'s `"anvil2_sysid"`, and `StockEnv` honestly notes in `docs/task1_stock_env_report.md` that it does not emulate the `4.88 ± 0.28 ms` Damiao internal velocity LPF lag (handled in Task 3 SysID/Real2Sim).
