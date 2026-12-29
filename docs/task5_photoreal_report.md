# OpenArm camera rig and viewer

The fitted renderer returned **581.0 RGB quartets/s at 320×240** and **247.1 at 640×480** on the headless RTX A6000. Each quartet contains all four calibrated views. The overview is a separate camera.

![Nominal inspection pose](artifacts/photoreal_home_mosaic.png)

## Run

Install the visual extra in an environment with Python 3.11 or newer. The default asset root is `~/metamorphysics-assets`. Set `OPENARM_ASSETS` to the directory containing both `sim-workflows-testing` and `anvil-newstack` on another machine. The wheel includes the fitted profile and web files. The URDF, calibration JSON, visual mesh and worktop stay external.

```sh
python -m pip install -e '.[visual,dev]'
python -m openarm_mmp.webapp.server --port 8785
```

Open `http://127.0.0.1:8785`. The default **Pose inspection** mode uses URDF forward kinematics and supports moving the seated bottle by an XY offset. **Stock Bullet 4** and **Fast CUDA** instantiate the corresponding simulation when selected. They require Task 1's Metamorphysics build and Task 2's shared library respectively. Use `--backend stock` or `--backend fast` to select one at startup. A missing backend raises an error. The Web UI keeps the previous session when a switch fails.

Play requests one simulation tick per frame, up to 30 Hz. Step advances one tick. Hold home restores the recovered inspection target with both J4 angles at π/2 and 50 mm finger travel. This is a position target, so gravity and compliance can affect the resulting pose in physics mode. Select a view to inspect or download its PNG. The full PNG and MP4 contain the overview alongside a 2×2 quartet. Recording starts with the current frame and writes one frame per step at 30 fps. Stop & save closes the encoder and downloads the file. The server owns one local session, with no connection to robot controls.

## Pose and image contract

```python
from openarm_mmp.renderer import WorkcellRenderer
from openarm_mmp.visual_assets import VisualFK, load_asset_bundle, seated_poses

assets = load_asset_bundle()
links = VisualFK(assets.urdf_path)()
bottle, cap = seated_poses(assets.bottle_nominal_base_m)
with WorkcellRenderer(assets, overview=False) as rig:
    rgb = rig.render_quartet(links, bottle, cap)
    rgb, depth, seg = rig.render_quartet(links, bottle, cap, True, True)
```

Inputs are world-from-link 4×4 matrices in metres. Supply all rendered URDF links and the two mesh poses. The glass mesh origin lies 34 mm above the base, and the cap mesh is centered 92.5 mm above the seated base. For both simulator COM outputs, the viewer subtracts 16 mm along local bottle Z from the 50 mm COM. It converts xyzw quaternions and reconstructs robot transforms from the simulated joint positions, including both mimic joints. The native engines tested used a 297.948 mm table height. The recovered scene uses a 335.118 mm live base height. The viewer shifts the static geometry and shadow plane by the difference while preserving robot and object poses. The fixed background images still depict the original workcell.

The default output is a dictionary keyed by `waist_cam`, `chest_cam`, `left_wrist_cam` and `right_wrist_cam`. Enabling either auxiliary flag returns a tuple of dictionaries in RGB, depth, segmentation order, omitting unrequested maps. RGB is H×W×3 uint8. Depth is H×W float32 optical Z in metres, which can be negative beyond 90° in a wrist view. Use `rig.render({**links, "bottle": bottle, "cap": cap})` for per-camera ray range, validity, optical pose, RGB, depth and IDs. Missing hits have zero range and depth. Semantic IDs are uint8 with 0 background, 1 workcell, 2 robot, 3 bottle and 4 cap. The auxiliary pass uses the first glass surface and nearest sampling. RGB uses blended reflections and 4× MSAA, so edge pixels can mix classes.

## Appearance and measurement

The port uses the recovered `polish-after.kM7W9Q` shaders and unchanged [visual profile](../configs/visual_profile.npz). Its embedded metadata lists 16 training recordings and 224 frames per camera. The Dec 9 intrinsics and parent-link extrinsics come from the read-only calibration directory. Inverting the plumb-bob and equidistant models at pixel centers determines cube-face projections. The shader composites fixed-camera background plates with dynamic shadows and uses six fitted surface textures per wrist for parallax. The material pass models fluted blue polypropylene and approximates clear glass through Fresnel highlights and alpha blending. The ISP applies response curves, metering, vignetting and blur. It approximates chroma loss without JPEG encoding in the quartet timing. Static plates can omit changes to the room, and cables and fine contact geometry remain approximate.

![Recorded, geometric and fitted images](artifacts/photoreal_comparison.png)

[Comparison metrics](artifacts/photoreal_metrics.json) cover the first quartet of the cached `human-bottle-unscrew/0001.mcap`, outside the profile's training list. This is one inspection sample. The nearest state was 25.8–33.4 ms after each image. Joint angles and the recovered jaw scale are used for visual reprojection only. Both renderers received identical poses. No controller or physics result is inferred from this measurement.

| Camera | Geometric RGB MAE | Fitted RGB MAE | Geometric SSIM | Fitted SSIM | Cap centroid error (px) |
|---|---:|---:|---:|---:|---:|
| Waist | 60.93 | 24.85 | .429 | .614 | .72 |
| Chest | 51.60 | 26.47 | .366 | .539 | 1.46 |
| Left wrist | 52.97 | 21.72 | .510 | .671 | 1.85 |
| Right wrist | 66.57 | 31.71 | .419 | .578 | 1.99 |
| Mean | 58.02 | 26.19 | .431 | .600 | 1.50 |

The bottle was away from its nominal location. A first estimate from the two fixed rays constrained to the nominal cap height missed the left and right wrist centroids by 18.05 and 40.57 px. The comparison instead triangulates the two wrist blue-component centroids in 3D. The wrist residuals are in-sample, and the fixed views check the result independently. No calibration was changed. The nominal home image above is separate. There the right gripper occludes most of the cap, leaving 34 cap pixels. All four cameras see both objects.

## Throughput and checks

[Raw benchmark](artifacts/visual_bench.json) on `popdesk` reported NVIDIA RTX A6000/PCIe/SSE2, OpenGL 3.3.0 NVIDIA 545.23.08, with DISPLAY unset. Linux explicitly selects EGL, requires a current display and rejects software rasterizers. The A6000 test also checks vendor and renderer. Each path ran 240 moving-pose calls after ten warmups with 384 or 768 pixels per cube face. Wall time includes lens remap, ISP, CPU work and completed host transfers. GL finishes bracket each timed loop. The benchmark excludes initialization, FK, physics, overview and video encoding.

| Image size | Mode | RGB quartets/s | RGB p95 ms | RGB + depth + IDs/s | Combined p95 ms |
|---|---|---:|---:|---:|---:|
| 320×240 | Fitted | 580.97 | 1.72 | 203.46 | 5.10 |
| 640×480 | Fitted | 247.09 | 4.37 | 58.12 | 18.91 |
| 320×240 | Geometric | 164.88 | 6.15 | 92.69 | 12.14 |
| 640×480 | Geometric | 55.14 | 22.08 | 35.77 | 29.28 |

The geometric baseline downloads the cube atlas before CPU remapping. The fitted path resolves to the output grid on the GPU before readback.

```sh
unset DISPLAY
flock -w 300 /tmp/mmp_gpu_bench.lock python scripts/benchmark_visual.py
python scripts/verify_visual.py
OPENARM_TEST_A6000=1 OPENARM_TEST_BACKENDS=fast,stock,pose \
  flock -w 300 /tmp/mmp_gpu_bench.lock python -m pytest -q tests/test_task5_visual.py
```

In 60 alternating repeats, 320×240 RGB matched exactly. At 640×480 both RGB-only and combined calls varied by up to one 8-bit level in at most 13 of 921,600 channel values per view. The test bounds both maximum error (one) and mean error (below 0.0001).

All eight tests passed on popdesk with the A6000, both physics engines and TinyPathTracer enabled. Five passed on the Mac with the three GPU-specific cases skipped. The tests check distortion, changing poses, distinct views, blue cap pixels, cap geometry reconstructed from depth, semantic IDs, RGB-only equivalence, the 100 RGB quartet/s gate at both resolutions and loopback capture on an ephemeral port. The backend smoke test used the task-specific Python modules from the two sibling workspaces on popdesk. An integrated checkout imports them directly. The Mac test used Apple M2 OpenGL and an isolated headless Chrome session for play, step, camera inspection, PNG and MP4 downloads. All test servers were shut down.

## Offline TinyPathTracer

The tested upstream revisions were Metamorphysics `5bde24e` and Bullet 4 `837b91d`. The CUDA-only hook uses the Bullet 4 headless renderer, textured worktop, glass material, metal finishes and an overhead area lamp. The example uses the overview pinhole camera, 960×720 pixels and 128 accumulated frames. Policy ISP and lens distortion are separate from this still.

![CUDA TinyPathTracer overview](artifacts/photoreal_pathtracer.png)

On popdesk the main build lacked the optional TDS binding. The following commands build just the upstream headless binding locally and enable its smoke test. NVRTC 12.3 compiled the kernels for sm_86 on first use.

```sh
./scripts/build_visual_pathtracer.sh
export PYTHONPATH="build/pt:python${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="/usr/local/cuda-12.3/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
OPENARM_TEST_PATHTRACER=1 flock -w 300 /tmp/mmp_gpu_bench.lock \
  python -m pytest -q tests/test_task5_visual.py -k offline_cuda
```

With the poses from the example above, call `openarm_mmp.renderer.render_pathtracer_still(links, bottle, cap, size=(960, 720), samples=128)` for an RGB array. Missing bindings or CUDA failures raise an error.
