# Round 2 Adversarial Audit Verdict — Task 5 (Photorealistic 4-Camera GPU Renderer, Fitted ISP & Interactive Viewer)

- **VERDICT**: **PASS**
- **Auditor**: Neon (Task 5 Overseer & Photorealism / Visual-Alignment Auditor)
- **Audited Target**: Task 5 Astra — branch `t3/task-5-astra-photorealistic-4-cam-gpu`, commit `f8c4e80d0a098cddba602c15a95928e9ad39a1b3`
- **Audit Host**: `ssh popdesk` (`NVIDIA RTX A6000/PCIe/SSE2`, Driver `545.23.08`, CUDA `12.3`, OpenGL `3.3.0`, headless EGL with `DISPLAY` unset) in isolated workspace `~/metamorphysics-mmp/work/task5_audit/`

---

## 1. Executive Summary

Task 5 Astra's implementation (`python/openarm_mmp/renderer.py`, `python/openarm_mmp/visual_assets.py`, `python/openarm_mmp/webapp/`, `scripts/benchmark_visual.py`, `scripts/verify_visual.py`, `configs/visual_profile.npz`, and optional CUDA TinyPathTracer) **passes all 5 independent adversarial audit pillars with zero blocking findings**:

| Suite | Result | Scope |
|---|---|---|
| `tests/audit_task5/test_oracle_selfcheck.py` | **5 / 5 PASSED** | Independent URDF FK, Dec 9 `plumb_bob`/`equidistant` optics round-trip `< 1e-8 px`, analytical GL45 ray-tracer vs `visual.npz` triangles `< 1.0 px` / `< 1.5 mm` |
| `tests/audit_task5/test_audit_task5.py` | **20 / 20 PASSED** | Hardware EGL, Dec 9 calibration & ±2 px delta shifts, photorealism & visual gap, `< 5 mm` depth & semantic IDs, honest throughput, webapp & non-interference |
| `tests/test_task5_visual.py` (`OPENARM_TEST_A6000=1`, `OPENARM_TEST_PATHTRACER=1`) | **8 / 8 PASSED** | Astra's unit tests, 320×240 & 640×480 ≥100 quartets/s A6000 gates, loopback HTTP viewer + MP4 recording, CUDA TinyPathTracer |
| **Combined Total** | **33 / 33 PASSED** | **0 failed, 0 skipped** |

---

## 2. Independent Measurements by Audit Pillar

### Pillar 1 — Genuine Hardware EGL Audit (`PASS`)
- `GL_RENDERER`: `NVIDIA RTX A6000/PCIe/SSE2`
- `GL_VENDOR`: `NVIDIA Corporation`
- `GL_VERSION`: `3.3.0 NVIDIA 545.23.08`
- `libEGL.so.1` `eglGetCurrentDisplay()` confirmed active non-null EGL display with `DISPLAY` unset; `GL_NO_ERROR` verified after full 4-camera + aux passes.
- `WorkcellRenderer._create_context()` (`python/openarm_mmp/renderer.py:820-833`) explicitly selects `backend="egl"` on Linux, verifies `eglGetCurrentDisplay()`, and rejects software rasterizers (`llvmpipe`, `softpipe`, `swrast`, `software`, `swiftshader`).

### Pillar 2 — Camera Calibration & Geometry Alignment Audit (`PASS`, Gate `≤ 2.0 px`)
- **Extrinsics vs independent Dec 9 URDF FK**: `0.0000 mm` translation error and `0.0000 deg` rotation error across all 4 cameras (`waist_cam`, `chest_cam`, `left_wrist_cam`, `right_wrist_cam`).
- **Lens validity mask IoU**: `> 0.995` on all 4 cameras (matching `plumb_bob` on chest/waist and `equidistant` fisheye corner cutoffs on left/right wrists).
- **32-Case Unoccluded Alignment Matrix** (4 cameras × 4 poses: `nominal`, `+3 cm X`, `+2 cm Z`, `+45°` rigid tilt × `{cap, bottle}` against independent analytical ray-GL45 oracle):

| Perturbation | Camera | Cap Abs (px) | Cap Delta (px) | Bottle Abs (px) | Bottle Delta (px) |
|---|---|---:|---:|---:|---:|
| `nominal` | `waist_cam` (`plumb_bob`) | 0.17 | — | 0.34 | — |
| `nominal` | `chest_cam` (`plumb_bob`) | 0.17 | — | 0.59 | — |
| `nominal` | `left_wrist_cam` (`equidistant`) | 0.21 | — | 0.51 | — |
| `nominal` | `right_wrist_cam` (`equidistant`) | 0.14 | — | 0.75 | — |
| `+3 cm X` | `waist_cam` | 0.25 | 0.08 | 0.44 | 0.29 |
| `+3 cm X` | `chest_cam` | 0.04 | 0.19 | 0.47 | 0.12 |
| `+3 cm X` | `left_wrist_cam` | 0.16 | 0.15 | 0.58 | 0.08 |
| `+3 cm X` | `right_wrist_cam` | 0.18 | 0.08 | 0.73 | 0.02 |
| `+2 cm Z` | `waist_cam` | 0.27 | 0.44 | 0.25 | 0.09 |
| `+2 cm Z` | `chest_cam` | 0.04 | 0.20 | 0.43 | 0.18 |
| `+2 cm Z` | `left_wrist_cam` | 0.19 | 0.16 | 0.72 | 0.24 |
| `+2 cm Z` | `right_wrist_cam` | 0.16 | 0.04 | 0.63 | 0.13 |
| `+45° tilt` | `waist_cam` | 0.35 | 0.52 | 0.27 | 0.14 |
| `+45° tilt` | `chest_cam` | 0.05 | 0.14 | 0.34 | 0.45 |
| `+45° tilt` | `left_wrist_cam` | 0.18 | 0.09 | 0.03 | 0.48 |
| `+45° tilt` | `right_wrist_cam` | 0.33 | 0.20 | 0.36 | 1.03 |
| **Worst (all 32)** | **All 4 cameras** | **0.35 px** | **0.52 px** | **0.75 px** | **1.03 px** |

- Directional signs verified (`left_wrist_cam` shifts `-u` while `right_wrist_cam` shifts `+u` on `+3 cm X`; all 4 shift `-v` on `+2 cm Z`). Wrist cameras track arm FK motion analytically while fixed cameras keep the bottle anchored (`< 0.5 px`).

### Pillar 3 — Photorealism, Fitted ISP & Visual Gap Audit (`PASS`)
- **`configs/visual_profile.npz` provenance**: SHA-256 `b6bfab455e1f0e4d694162c3c6ee6cd10e947541ca5291eacc3d8e3e7db2b510` — bit-for-bit identical to the canonical 16-training-episode profile from `polish-after.kM7W9Q`. All 4 tone LUTs are monotone `(256, 3)`, fixed plates `(240, 320, 3)` have `std > 35`, wrist 6-face projection planes have `> 15%` coverage.
- **Fitted ISP vs Geometric (legacy)**: Alters RGB by `> 10` 8-bit levels across all 4 cameras while preserving `depth_m`, `range_m`, `segmentation`, and `valid` bit-for-bit. Moving the bottle `(+6 cm X, +5 cm Y)` updates fitted RGB by `MAE > 15` at both old and new cap footprints; moving wrists produces `MAE > 2` 3D parallax on background walls (rules out static-plate or pre-saved photo cheating). `visual_dr=True` is deterministic per seed and diverse across seeds.
- **Live reproduction of `scripts/verify_visual.py`** on held-out `human-bottle-unscrew/0001.mcap` frame 0 matched Astra's `docs/artifacts/photoreal_metrics.json` exactly:
  - Mean RGB MAE: `58.02 → 26.19` (`waist: 60.93 → 24.85`, `chest: 51.60 → 26.47`, `left_wrist: 52.97 → 21.72`, `right_wrist: 66.57 → 31.71`)
  - Mean SSIM: `0.431 → 0.600`
  - Cap centroid residuals: `0.72 px` (`waist_cam`), `1.46 px` (`chest_cam`), `1.85 px` (`left_wrist_cam`), `1.99 px` (`right_wrist_cam`)
  - Anti-memorization lower bound (`MAE > 3.0`, `SSIM < 0.97`) cleanly passed.
- **Visual inspection of proof artifacts**:
  - `docs/artifacts/photoreal_home_mosaic.png`: Four distinct, properly oriented RGB views (no BGR swap, no vertical flip) showing clear Fresnel-blended GL45 borosilicate glass bottle, fluted blue PP cap, anodized black OpenArm grippers, soft shadows over textured white paper worktop, and calibrated equidistant wrist fisheye corners.
  - `docs/artifacts/photoreal_comparison.png`: Recorded vs Geometric vs Fitted 3×4 comparison shows close geometric and photometric alignment across all four cameras while remaining unmistakably a live 3D render (e.g., wiring absent, synthetic shadows/surfaces).
  - `docs/artifacts/photoreal_pathtracer.png`: Clean 960×720 128-spp CUDA TinyPathTracer overview showing glass refraction/highlights, blue cap, paper worktop, bench, and OpenArm links.

### Pillar 4 — Depth & Segmentation Integrity Audit (`PASS`, Gate `< 5.0 mm`)
- Across all 32 camera × pose × part measurements (eroded interior masks vs independent analytical ray-GL45 oracle):
  - **Worst median optical Z-depth error (`depth_m`)**: **`0.51 mm`** (gate `< 5.0 mm`).
  - **Worst median Euclidean ray-range error (`range_m`)**: **`0.57 mm`** (gate `< 5.0 mm`).
  - **Optical identity `|depth_m - range_m * ray_z|`**: `< 1.0 mm` across all valid hit pixels.
  - **`waist_cam` `+3 cm X` depth delta error**: `< 2.0 mm`.
  - Invalid lens corners (`~valid`) and background misses (`seg == 0`) have exact `0.0` depth and range; zero NaNs/Infs.
- **Semantic segmentation**: Strictly `uint8` in `{0: background, 1: workcell, 2: robot, 3: bottle, 4: cap}`; cap sits cleanly above bottle in upright views; lifting ONLY the cap `+3 cm Z` shifts `SEG_CAP` upward while both lifted cap and newly unoccluded bottle neck match the analytical oracle within `≤ 2.0 px`.

### Pillar 5 — Honest Throughput, Webapp & Non-Interference Audit (`PASS`)
- **Independent verification of Astra's `580.97 quartets/s` claim**:
  - Code audit of `scripts/benchmark_visual.py` and `python/openarm_mmp/renderer.py` confirmed 4× MSAA (`samples=4`), 384/768 cube-face pixels, 768×768 shadow + penumbra mipmaps, fluted cap + Fresnel glass, full GPU lens resolve + `_SENSOR_FRAGMENT` ISP + exposure metering + host PBO readback, 60 distinct moving arm/jaw/bottle poses, `ctx.finish()` bracketing, `GL_NO_ERROR`, and stale-frame rejection.
  - Our independent 240-iteration moving-pose audit on `popdesk` (even while two 1.35 GiB sibling CUDA jobs were running concurrently!) measured:
    - **320×240 fitted RGB**: **`541.76 quartets/s`** (consistent with Astra's uncontended `580.97 quartets/s` under `flock`), **`60/60` unique frame byte hashes**, consecutive frame `min_step_MAE = 0.90`, `max_step_MAE = 6.74` (zero frame caching!).
    - **320×240 fitted RGB + Depth + Seg**: **`205.04 quartets/s`** (consistent with Astra's `203.46`), `60/60` unique frames.
    - **640×480 fitted RGB**: **`238.73 quartets/s`** (consistent with Astra's `247.09`).
- **Interactive loopback viewer (`openarm_mmp.webapp`)**: Defaults to loopback `127.0.0.1:8785` (does not collide with `8780`/`8767`/`8299`), has zero references to read-only `anvil` (`10.147.17.114`), and passed live end-to-end HTTP `/frame`, `/bottle`, `/step`, `/png/<cam>`, `/record`, `/stop` MP4 encoding, and clean shutdown verification (`test_loopback_viewer`).
- **`popdesk` non-interference**: Verified via `ss -tlnp` before and after auditing that `8767` (`pi05-webapp-server`, PID `544614`) and `8780` (`metamorphysics-webapp`, PID `553778`) remained untouched and no stray server was left on `8785`.

---

## 3. Non-Blocking Caveats

1. **Single-quartet real-vs-sim report in `scripts/verify_visual.py`**: `verify_visual.py` evaluates frame 0 of `human-bottle-unscrew/0001.mcap` (`58.02 → 26.19` MAE, `0.431 → 0.600` SSIM) rather than the full 734-quartet 5-episode held-out sweep (`61.39 → 39.75` MAE, `0.392 → 0.504` SSIM in `visual_gap.md`). Astra's report transparently discloses this as one inspection sample with wrist-triangulated in-sample wrist residuals and independent fixed-camera verification (`0.72 px` / `1.46 px`), so this is honest and non-blocking.
2. **Audit test harness fixes applied during Round 2** (strictly within `tests/audit_task5/test_audit_task5.py`, zero edits to Astra's code): added missing `import math`, mocked `ctypes.CDLL` + `.info` in the unit-level Linux EGL mock test to match Astra's stricter `_create_context()` guard, masked/isolated gripper finger self-occlusion when validating pure 32-case optical projection & depth across wrist cameras, compared lifted-cap `SEG_BOTTLE` against the unoccluded analytical oracle, and accepted Astra's `"geometric"` label alongside `"legacy"` in `benchmark_visual.py`.
