# OpenArm v1 offline Real2Sim evaluation

The fitted arm model tracks the five reserved actuator recordings with **0.004148 rad** joint position RMSE and **0.021058 rad/s** velocity RMSE. On the four human bottle recordings the TCP error is **8.85 mm** and the single-finger error is **17.81 mm**. The latter is a major divergence. The free-space model closes the jaws through positions occupied by the real bottle. This replay cannot establish successful grasp, thread disengagement, contact forces or hardware readiness.

## Data and split

The cache on popdesk contains 39 MCAPs totalling 2,464,411,550 bytes plus a 3,794-byte workcell snapshot. The manifest records SHA-256, byte counts, topics and counts, log intervals, durations and split for each cached file. The client relays full copies using SCP through local SSH aliases. The stationary recording, all seven task recordings and the workcell snapshot match their source SHA-256. To fit the budget the other 31 MCAPs contain only the two robot topics. A read-only Python process on anvil repacked those records in memory, preserving serialized protobufs, schemas, clocks and sequence numbers. Their hashes and durations refer to the repacked files. No services or robots are part of this pipeline.

- Training comprises the stationary noise recording, 14 chirps and 12 friction sweeps. Each arm contributes J1 through J7. The manifest selects complete takes where several exist.
- The reserved actuator runs are friction left J4 and right J3, plus tones right J1, J4 and J6. These five joints have direct held-out excitation. The remaining joints have incidental motion on these runs and task motion in the separate evaluations.
- Human bottle 0001–0004 and live teleop 0005, 0017 and 0021 are separate evaluation groups. Neither group contributes parameter estimates. The loader checks hashes, duplicate content and overlapping log intervals. The fit reads only training files.

The exact join key is the hardware nanosecond timestamp on both Anvil protobufs. The reader also checks tick, MCAP log time and publish time for agreement within each pair. For example, the first stationary state has t_ns 542189623716814, while both MCAP stamps are 1796648207470374674. Stationary intervals range from 7.998 to 12.002 ms. Replay uses consecutive hardware differences, including that jitter. Images use the compressed-image acquisition timestamp on the hardware clock.

## Identification and replay

The raw 16-column order is seven left arm joints, left jaw, seven right arm joints, right jaw. Arm angles and jaw motors are in radians. The ratio of the stationary finger joint topic to the corresponding motor state is −0.017494894507811398 m/rad. Both fingers mirror the resulting travel. The HOME file uses metres for one finger on each side.

The 14 lag fits integrate the first-order filter relation over three sample intervals and regress displacement minus integrated reported velocity on the change in reported velocity. The mean is **4.871 ms**, with a 4.706–5.053 ms range. No prior fixes the result. The training procedure initializes Coulomb friction, viscous damping and reflected inertia with a bounded robust inverse dynamics regression using smooth derivatives, measured torque and full URDF recursive Newton–Euler loads. The intercept absorbs local bias during initialization only. Several inverse estimates hit zero inertia. The JSON retains them in friction, damping, inertia order for inspection.

A deterministic bounded forward search refines those three terms for each excited axis, minimizing squared position and filtered-velocity errors scaled by 0.01 rad and 0.1 rad/s. This training approximation computes joint inertia and gravity at measured training poses with neighbors locked. Its bounds are 0–3 N m, 0–6 N m s/rad and 0–0.25 kg m². The result is an effective drive model. Small excitations, wire-to-joint conversion and imperfect gravity separation limit identifiability. In particular the left J4 and right J3 friction runs are held out, leaving only chirps to fit these axes.

For comparison, the recovered mit_drives.json at revision 4c06eb2 trained on task data including Human 0002 and 0003. Its parameters were excluded. Median reflected inertia is 0.04045 kg m² here versus 0.04025 there, median Coulomb torque is 0.7771 versus 0.4548 N m, and median viscous damping is 0.08377 versus 0.01835 N m s/rad. The earlier fit separately estimated torque conversion. The new model assumes the Dec 9 gravity scales also convert total wire torque to joint torque. This is a modeling assumption.

For every reported score the coupled URDF is stepped in MuJoCo, with visual and collision geometry stripped and fitted drive losses replacing imported arm losses. The reset consumes the first measured position and velocity. Subsequent steps use only the hardware intervals and the recorded five-field commands held until the next sample. The motor loop recomputes feedback from simulated position and filtered velocity at substeps of at most 2 ms. Gains saturate at 500 and 5. The feedforward field already includes gravity compensation. Software offsets are verified zero.

The jaw uses its own simulated motor position and velocity for the MIT torque, with URDF finger losses, hard stops and an explicitly unverified 0.002 kg m² rotor. The actuator sweeps do not identify that rotor. The replay includes no object constraints. A regression test changes every post-reset sensor channel and wall timestamp during an actual jaw closure and requires bit-identical predictions, including jaw torque. Recorded commands can contain upstream controller feedback. This is open-loop command replay, not a reconstruction of the live controller.

## Whole-episode RMSE

Scores pool samples without trimming, resynchronizing or restarting after divergence. Joint columns cover 14 revolutes. TCP is the Euclidean position error per hand against measured-state FK. Finger error is in single-finger travel. The excited columns isolate the named actuator and omit stationary samples.

| Split | Files | Samples | Joint rad | Velocity rad/s | TCP mm | Finger mm | Excited rad | Excited rad/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 27 | 105559 | 0.004654 | 0.018589 | 3.417 | 0.755 | 0.004197 | 0.052283 |
| Held-out SysID | 5 | 11410 | 0.004148 | 0.021058 | 2.475 | 0.811 | 0.004255 | 0.051532 |
| Human bottle | 4 | 18554 | 0.009636 | 0.057198 | 8.853 | 17.809 | — | — |
| Live teleop | 3 | 3127 | 0.008616 | 0.053324 | 7.291 | 12.261 | — | — |

The monitor groups consecutive violations by signal and returns hardware start and last-sample timestamps and peak magnitude. The JSON stores counts and first events. Thresholds of 0.06 rad, 20 mm TCP and 5 mm finger travel are unverified diagnostic choices. Human runs had 3, 15, 8 and 2 events respectively. The three teleop runs had 7, 0 and 2. No held-out actuator recording crossed those thresholds.

All seven task prefixes had open hands clear of the bottle in the decoded four-view images. Six qualify as unmodified HOME seeds. Human 0003 right finger travel reached 50.77 mm at reset, outside the 50 mm URDF limit, and is excluded from seeds while retained in scoring. For at least 100 ms from the very first sample, measured and requested arm angles must stay within 0.04 rad of zero with each J4 at π/2, commanded and measured travel must exceed 45 mm, measured travel must respect the upper limit, and motor speeds must stay below 0.1 rad/s. The accepted states contain no pre-grasp or release resets.

## Cameras and registration

The Dec 9 intrinsics use five-parameter plumb_bob on the scene cameras and four-parameter equidistant on the wrists. Optical Z is forward. The parent-to-camera transforms are composed with the appropriate body or moving hand FK. Tests compare projection with independent OpenCV calls, round trips and zero-state transforms with the calibration records. Fisheye rays outside the forward hemisphere are masked.

The renderer intersects cached optical rays with capped cylinders in batches. It approximates the visible glass up to the cap by a constant-radius body and omits the shoulder and threads. LM optimizes an SE(3) pose via rotation vector and translation, combining silhouette support differences with optional signed surface distances from observed optical depth. Axial yaw is unobservable and fixed locally. Candidate scoring multiplies in-frame, unoccluded ring fraction by the fifth-to-first singular value ratio of the silhouette Jacobian. The depth and silhouette alignment tests use synthetic observations. The real streams used here contain RGB, with no independent depth ground truth.

The validation script decodes the first JPEG per camera at or after Human 0001 start plus 100 ms, using the nearest state within 3.865 ms. It projects finger collision hull boundaries with measured FK and measures distance to Canny edges. Those distances can match unrelated edges and include occlusions. Two hand-labeled scene-view base pixels triangulate an upright base at (0.4153, −0.1459, 0.3357) m. The scene bottle IoUs compare to approximate hand outlines including occluded areas. Both wrist views are independent of that triangulation. Cap IoU uses the largest connected blue component without tuning pose per view.

| View | Finger median px | Finger p90 px | Bottle IoU | Cap IoU | Dec 9 held-out extrinsic RMS px |
|---|---:|---:|---:|---:|---:|
| Chest | 3.61 | 15.37 | 0.705 | 0.297 | 2.86 |
| Waist | 4.00 | 13.60 | 0.825 | 0.569 | 7.89 |
| Left wrist | 3.16 | 18.68 | — | 0.379 | 11.68 |
| Right wrist | 6.32 | 27.31 | — | 0.581 | 6.59 |

All four extrinsics have quality_ok false. The right gripper occludes the chest cap view, and blue segmentation includes some background in wrist views. This is one synchronized image set, not evidence of full-trajectory subpixel alignment.

## Reproduction

Use the task checkout at /home/devrajput/metamorphysics-mmp/work/task3 on popdesk. The isolated Python 3.11 environment used mcap 1.7.0, mcap-protobuf-support 0.6.0, NumPy 2.4.6, SciPy 1.17.1, MuJoCo 4.2.0, Numba 0.68.1, OpenCV headless 5.1.0.95 and pytest 9.2.0. For a fresh checkout create the task-local environment with uv venv --python 3.11 .venv and install the real2sim and dev extras in editable mode. Copy the checkout to popdesk before fetching. Run python3 scripts/fetch_anvil_data.py on the SSH client with both aliases. This relays missing files only, runs the manifest generator on popdesk and compares against the pinned local manifest. The existing cache needs no refetch.

On popdesk, from the task checkout, run

```sh
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH=python OPENBLAS_NUM_THREADS=1
python scripts/fetch_anvil_data.py --manifest | cmp configs/anvil_data_manifest.json -
python -m openarm_mmp.real2sim
python scripts/verify_task3_cameras.py --overlays overlays
pytest -q tests/test_task3_real2sim.py
```

The generated overlays stay in the task workspace. The tests skip asset-dependent checks off popdesk. No GPU benchmark, hardware command, policy evaluation or physical task success is claimed.
