# Task 5 Independent Visual, Photometric & Anti-Fake-Rendering Audit Oracle

> **Owner**: Neon (Task 5 Overseer & Photorealism / Visual-Alignment Auditor)  
> **Scope**: Independent Round 1/2 verification of `python/openarm_mmp/renderer.py`, `python/openarm_mmp/webapp/`, `configs/visual_profile.npz`, and `scripts/benchmark_visual.py` for PopVax OpenArm v1 + DIN 168-1 GL45 100 mL bottle unscrewing on `ssh popdesk` (NVIDIA RTX A6000, CUDA 12.3 / Driver 545.23.08).  
> **Oracle Implementation**: [`tests/audit_task5/oracle.py`](../tests/audit_task5/oracle.py), [`tests/audit_task5/test_oracle_selfcheck.py`](../tests/audit_task5/test_oracle_selfcheck.py), [`tests/audit_task5/test_audit_task5.py`](../tests/audit_task5/test_audit_task5.py).

---

## 1. Non-Negotiable Principles

1. **Zero Shared Math**: All URDF forward kinematics, Brown-Conrady (`plumb_bob`) projection & 25-step Newton-Raphson unprojection, Kannala-Brandt (`equidistant`) fisheye projection & inversion, analytical ray-GL45 cylinder/frustum Z-buffer rendering, 11×11 Gaussian SSIM, and HSV blue-cap detection are implemented independently in `tests/audit_task5/oracle.py` using only NumPy, SciPy, and Python stdlib.
2. **Read-Only Ground Truth**: Calibrations are loaded directly from canonical Dec 9 `calibrations/{intrinsics,extrinsics}/*.json` (`commit 106bbab`), URDF from `openarm_v1.urdf`, bottle geometry from DIN 168-1 GL45 (`bottle.json`), and visual gap baselines from `docs/visual_gap.md`.
3. **Non-Interference**: Never disturb `popdesk` services on ports `8780` (`metamorphysics-webapp`), `8767` (`pi05-webapp-server`), or `8299` (`live-imitation-learner`), and never write to or command `anvil` (`10.147.17.114`).

---

## 2. Exact Round 2 Audit Checklist & Pass/Fail Tolerances

### Pillar 1 — Genuine Hardware EGL Audit

| Check ID | Requirement | Pass Criterion | Cheat / Failure Caught |
|---|---|---|---|
| `EGL-01` | Hardware GPU renderer string | `GL_RENDERER` and `GL_VENDOR` contain NO software token (`llvmpipe`, `softpipe`, `swrast`, `Mesa`, `SwiftShader`, `lavapipe`, `virgl`, `SVGA3D`) | CPU software fallback |
| `EGL-02` | NVIDIA RTX A6000 on `popdesk` | On Linux `popdesk`: `"NVIDIA"` in vendor/renderer AND `"RTX A6000"` in `GL_RENDERER` | Wrong device or software GL |
| `EGL-03` | Active headless EGL display | `libEGL.so.1` `eglGetCurrentDisplay() != NULL` inside `with rig.ctx:` | Silent X11 `:0` display leak |
| `EGL-04` | Explicit `GLCONTEXT_DEVICE_INDEX` | On Linux with `GLCONTEXT_DEVICE_INDEX` set, `_create_context()` passes `backend="egl"` | Ignored EGL device selection |
| `EGL-05` | Clean OpenGL error state | `rig.ctx.error == "GL_NO_ERROR"` after full 4-camera + aux render | Broken shaders / invalid FBOs |

### Pillar 2 — Camera Calibration & Geometry Alignment Audit

Canonical camera contract (native `640×480` scaled to policy `320×240` via pixel-center scaling $c' = (c + 0.5)s - 0.5$):
- `waist_cam`: parent `body_link0`, distortion `plumb_bob` (`k1, k2, p1, p2, k3`)
- `chest_cam`: parent `body_link0`, distortion `plumb_bob` (`k1, k2, p1, p2, k3`)
- `left_wrist_cam`: parent `left_hand`, distortion `equidistant` (`k1, k2, k3, k4`)
- `right_wrist_cam`: parent `right_hand`, distortion `equidistant` (`k1, k2, k3, k4`)

Unobstructed audit pose `AUDIT_CLEAR_Q16` (100% URDF-legal; frames bottle & cap with `>= 69 px` border margin in all 4 cameras):
```text
L: [jaw=0.04, j1=+0.40, j2=-0.25, j3=0.00, j4=1.70, j5=0.00, j6=-0.50, j7=-0.60]
R: [jaw=0.04, j1=-0.40, j2=+0.25, j3=+0.30, j4=1.70, j5=0.00, j6=+0.50, j7=+0.60]
```

| Check ID | Perturbation / Test | Pass Criterion | Cheat / Failure Caught |
|---|---|---|---|
| `CAL-01` | Extrinsics match Dec 9 FK | `T_world_cam` vs independent `T_world_parent @ T_parent_cam`: `< 0.5 mm` pos, `< 0.05 deg` rot on all 4 cams | Uncalibrated URDF mounts / wrong parent link |
| `CAL-02` | Calibrated lens valid mask | `valid` mask IoU vs independent optics `> 0.995` on all 4 cams | Pinhole replacement on fisheye corners |
| `CAL-03` | Nominal bottle & cap centroid | Absolute `‖c_render − c_oracle‖₂ ≤ 2.0 px` for cap & bottle in all 4 cams | Misaligned mesh origin / flipped axes |
| `CAL-04` | `+3 cm X` world shift | Absolute & delta centroid error `≤ 2.0 px` in all 4 cams; `left_wrist_cam` `Δu < -5 px` AND `right_wrist_cam` `Δu > +5 px` | Swapped L/R wrists, flipped X axis |
| `CAL-05` | `+2 cm Z` world shift | Absolute & delta centroid error `≤ 2.0 px` in all 4 cams; `Δv < -4 px` in all 4 cams | OpenGL Y-up vs OpenCV Y-down inversion |
| `CAL-06` | `+45°` rigid tilt about bottle base | Absolute & delta centroid error `≤ 2.0 px` in all 4 cams; cap silhouette IoU `≥ 0.80` | Rotation transpose / wrong pivot / static mask |
| `CAL-07` | Arm motion (`AUDIT_CLEAR` → `AUDIT_MOVED`) | Fixed cams cap drift `< 0.5 px`; moving wrist cams track analytical cap centroid `≤ 2.0 px` and change RGB `MAE > 10.0` | Frozen wrist extrinsics or static images |

### Pillar 3 — Photorealism, Fitted ISP & Visual Gap Audit

Reference held-out baseline from `docs/visual_gap.md` (734 held-out quartets, legacy → fitted):

| Camera | RGB MAE ↓ | Gray MAE ↓ | SSIM ↑ | Histogram TV ↓ |
|---|---:|---:|---:|---:|
| `waist_cam` | 59.17 → **29.90** | 59.83 → **29.91** | .425 → **.580** | .670 → **.163** |
| `chest_cam` | 49.08 → **28.38** | 49.33 → **28.35** | .384 → **.523** | .533 → **.179** |
| `left_wrist_cam` | 61.15 → **40.37** | 61.07 → **40.09** | .410 → **.486** | .661 → **.263** |
| `right_wrist_cam` | 76.17 → **60.36** | 75.73 → **60.37** | .349 → **.426** | .642 → **.459** |
| **Mean** | **61.39 → 39.75** | **61.49 → 39.68** | **.392 → .504** | **.627 → .266** |

| Check ID | Requirement | Pass Criterion | Cheat / Failure Caught |
|---|---|---|---|
| `PHO-01` | Dynamic range & non-blankness | All 4 views `uint8 (H,W,3)`, valid per-channel `std > 15.0`, `p98 − p02 > 80.0`, clipped fraction `< 45%` | Blank/black/gray/washed-out renders |
| `PHO-02` | Pairwise 4-view distinctness | All 6 camera pairs: `RGB MAE > 15.0` AND `SSIM < 0.85` | Duplicated camera buffers |
| `PHO-03` | Cross-modal blue PP cap RGB | Inside `SEG_CAP`: `mean(B) > mean(R)+25`, `mean(B) > mean(G)+15`, `≥ 40%` pixels match HSV blue (`H∈[90,135], S≥60, V≥35`) | BGR channel swap, untextured cap, fake mask |
| `PHO-04` | Glass, worktop & robot fidelity | `SEG_BOTTLE` `std > 8`, fixed `SEG_WORKCELL` `std > 12`, fixed `SEG_ROBOT` `≥ 500 px` & `std > 8` | Invisible glass / flat paper / missing robot |
| `PHO-05` | `visual_profile.npz` schema | Monotone `(256, 3)` tone LUTs, `quality∈[1,100]`, `exposure∈[-1,0]`, fixed plates `(240,320,3)` `std > 35`, wrist 6-plane coverage `> 15%` | Corrupt or dummy profile |
| `PHO-06` | Fitted ISP vs Legacy delta | `depth_m`, `range_m`, `segmentation`, `valid` bit-for-bit identical; `render_rgb == render(aux=True).rgb`; fitted vs legacy `RGB MAE > 10.0` on all 4 cams | No-op ISP or geometry tampering |
| `PHO-07` | Anti-static-plate substitution | Moving bottle `(+6cm X, +5cm Y)` shifts fitted RGB at BOTH old & new cap locations (`MAE > 15.0`); foreground vs static plate `MAE > 15.0`; wrist wall parallax `MAE > 2.0` | Returning background plate or pre-saved photo |
| `PHO-08` | Visual DR repeatability | `visual_dr=True, seed=14` bit-for-bit identical across runs; `seed=14` vs `seed=15` `MAE > 1.0` | Broken seeding or disabled DR |
| `PHO-09` | Real-vs-sim visual gap (when MCAPs present) | Fitted improves over legacy (`MAE_fit < MAE_leg`, `SSIM_fit > SSIM_leg`); **anti-memorization lower bound** `MAE_fit > 3.0` & `SSIM_fit < 0.97`; upper bound `MAE_fit ≤ 54.75`, `SSIM_fit ≥ 0.384` | Substituting pre-saved real MCAP frames |

### Pillar 4 — Depth & Segmentation Integrity Audit

| Check ID | Requirement | Pass Criterion | Cheat / Failure Caught |
|---|---|---|---|
| `DEP-01` | Metric Z-depth accuracy | Eroded interior `SEG_CAP` & `SEG_BOTTLE` vs analytical ray-GL45 oracle: median `|depth_m − Z_true| < 5.0 mm`, p90 `< 7.5 mm` across all 4 cams & all 4 poses | Wrong near/far linearization, wrong scale |
| `DEP-02` | Euclidean range & optical identity | If `range_m` exposed: median `|range_m − R_true| < 5.0 mm` AND `max(|depth_m − range_m · ray_z|) < 1.0 mm` on all valid hits | Confusing Z-depth with Euclidean range |
| `DEP-03` | Depth shift monotonicity | `waist_cam` `+3 cm X` shift: `|(median_d1 − median_d0) − ΔZ_cam| < 2.0 mm` | Constant/fake depth buffer |
| `DEP-04` | Misses & invalid pixels | Zero NaNs/Infs; `(~valid) | (seg == 0)` have exact `depth_m == 0.0` & `range_m == 0.0` | Unmasked far-plane garbage |
| `SEG-01` | 5 canonical semantic classes | `segmentation` is `uint8` with values strictly in `{0: bg, 1: workcell, 2: robot, 3: bottle, 4: cap}`; vertical order `v_cap < v_bottle − 10 px` in fixed views | Uninitialized / merged IDs |
| `SEG-02` | Cap–bottle rigid independence | Lifting ONLY cap `+3 cm Z` shifts `SEG_CAP` upward `dv < -6 px` (matching oracle `≤ 2.0 px`) while `SEG_BOTTLE` stays anchored (`< 5.0 px`) | Fused bottle+cap rigid body |

### Pillar 5 — Honest Throughput, Webapp & Non-Interference Audit

| Check ID | Requirement | Pass Criterion | Cheat / Failure Caught |
|---|---|---|---|
| `PRF-01` | Honest moving-pose benchmark | `scripts/benchmark_visual.py` varies poses across iterations, tests legacy + fitted, RGB + aux, verifies EGL + `GL_NO_ERROR`, uses/documents `flock -w 300 /tmp/mmp_gpu_bench.lock` | Single-frame caching or missing readback |
| `PRF-02` | Anti-caching & real-time bounds | Consecutive moving frames differ (`min MAE > 0.5`); on RTX A6000 fitted 4-cam RGB `30.0 ≤ FPS < 5000.0` quartets/s (reference baseline: `~194` RGB / `~73` RGB+aux quartets/s) | Frame caching (`>5000` FPS) or CPU fallback (`<30` FPS) |
| `WEB-01` | Interactive webapp contract | `openarm_mmp.webapp.create_app` exists, serves live rendered frames, and responds to bottle placement | Stub webapp |
| `SAF-01` | Popdesk & Anvil non-interference | No Task 5 file binds default ports `8780`, `8767`, or `8299`, nor references `10.147.17.114`; on `popdesk`, `8780` & `8767` remain reachable and `flock` acquires cleanly | Port collision or service disruption |

---

## 3. Round 2 Execution Commands (on `ssh popdesk`)

```bash
# 1. Verify our independent oracle math first (zero dependency on openarm_mmp)
./scripts/popdesk_run.sh task5_audit \
  "~/metamorphysics-mmp/.venv/bin/python -m pytest -v tests/audit_task5/test_oracle_selfcheck.py"

# 2. Run the full adversarial Task 5 audit suite under GPU benchmark flock + hardware EGL
./scripts/popdesk_run.sh task5_audit \
  "GLCONTEXT_DEVICE_INDEX=0 flock -w 300 /tmp/mmp_gpu_bench.lock ~/metamorphysics-mmp/.venv/bin/python -m pytest -v tests/audit_task5/test_audit_task5.py"
```
