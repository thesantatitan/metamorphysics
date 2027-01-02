# GL45 grasp PPO

Use the CUDA 12.3 Release build from the README with FastSim, mmp_ppo and CUTLASS enabled.
The Python launcher needs NumPy and an authenticated online W&B SDK. The initial run used
NumPy 2.6.0 and wandb 0.32.0 in a separate logging environment.

```bash
cmake --build build -j6 --target grasp_ppo
PYTHONPATH=python flock -w 300 /tmp/mmp_gpu_bench.lock python -m openarm_mmp.train_grasp \
    --revision "$(git rev-parse HEAD)" --out build/gl45-binary-s17 --seed 17 --iterations 800
```

Choose a fresh output directory. The default project is `metamorphysics-openarm-ppo-sgs`.
The launcher records the run URL, configuration, exact split and JSONL metrics locally.
Only the 3,276 training rows and 410 validation rows are packed into native buffers.
The remaining 410 test IDs stay in the manifest. Each split is balanced between the
two ungrasped substages. Training samples uniformly with replacement and independently
randomizes the five unmeasured resistance parameters ±30% from the baked defaults.

The actor and critic each have two 128-unit ELU layers with 64 shared input features.
The eight outputs increment right-arm targets by at most 0.015 rad and jaw travel by
at most 1 mm per 10 ms. The initial arm means are zero and the initial jaw mean is
−0.25 to encourage closure. The left arm holds its bank targets. The observation includes
no bank label. See `grasp_task.cuh::observe` for the layout.

Every decision costs 0.0005 times the mean squared change in clipped actions divided
by four, starting with a previous action of zero. The sole positive reward is one point
for 250 uninterrupted 2 ms ticks of stable grip on the glass body. The task checks
the two touching-force resultants, opposing normals, force balance, pose, speed,
jaw travel and wrong-object contacts every tick. Unsafe decisions override success.
A 200-decision timeout uses the upstream learner's timeout bootstrap. This criterion
does not establish lifting, Stock Bullet parity or hardware transfer.

W&B logs every ten updates plus the first and last. Train metrics cover finished
episodes since the previous log. PPO statistics describe the final iteration in that
window. Every 50 iterations a separate deterministic learner evaluates nominal
Stage 2 MIT, counting each validation reset once and ignoring padding. The primary
chart is `val/balanced_success`. Compare it with both per-substage success and unsafe
rates. Best selection uses validation successes only.

`latest.gl45` and `best.gl45` are atomic snapshots. They contain seven little-endian
uint32 values (magic 0x474c3435, version 1, iteration, observation count, action count,
width, padded parameter count), two FP32 optimizer scalars, FP64 normalizer count,
then FP32 parameters, first and second moments, and three observation-width arrays
from mmp_ppo. Keep config.json and split.json beside the snapshots. Live worlds and
random streams are omitted. These files are incompatible with the unscrew trainer.

## Replay checkpoints in the web UI

Build the replay binary alongside the trainer:

```bash
cmake --build build -j6 --target grasp_rollout
```

The native CLI runs one selected batch of reset rows in parallel. `BANK.bin` is a
raw sequence of 52-float reset rows (for example, rows extracted from `train.bin`,
`val.bin` or the reset-bank `.npz`). It loads a GL45 v1 snapshot including the
observation normalizer, uses deterministic BF16 mean actions, steps Stage 2 FastSim
with 5 × 2 ms MIT ticks per decision, and records the terminal state before
autoreset:

```bash
build/src/rl/grasp_rollout --bank selected.bin --checkpoint run/best.gl45 --out replay.json
```

Serve the loopback viewer (default `127.0.0.1:8791`). The run directory is read
only; each rollout pins its own copy of `best.gl45` or `latest.gl45` before running
so a live training run can keep replacing those files:

```bash
PYTHONPATH=python python -m openarm_mmp.webapp.grasp_viewer \
  --run-dir build/gl45-binary-s17 --binary build/src/rl/grasp_rollout --port 8791
```

Tunnel with `ssh -N -L 127.0.0.1:8791:127.0.0.1:8791 popdesk` and open
`http://127.0.0.1:8791`. The page runs one random validation approach with
the best checkpoint on load. Press **Play** to watch it. Pick **Latest** to
sample the current training run. Choose a split and substage, then enter an
original reset-bank index or run a random batch of up to 64 episodes.

Select a batch row to replay it from the grip close-up, overview or right wrist.
Scrub either plot to inspect the same instant in the video. The right pad curves
show bottle contact at each recorded decision. Peak force tracks the largest
individual pad contact seen so far. A successful grasp requires 500 ms of
continuous stable pinch. The result badge reports the terminal outcome even
when the replay is paused on an earlier frame.

## Live interactive policy viewer

`scripts/live_grasp_viewer.py` (also `python -m openarm_mmp.webapp.live_grasp_viewer`)
runs the trained GL45 policy continuously on one FastSim Stage 2 MIT world and lets
the bottle be moved live while the policy keeps reacting. It reads `best.gl45`,
`latest.gl45`, `val.bin`, `split.json` and `config.json` from the run directory
without modifying them, evaluates the exact BF16 mean-action actor (64-D observation,
5 x 2 ms ticks per 100 Hz decision, per-tick bilateral grasp predicate) and renders
with the same EGL `WorkcellRenderer` on the single HTTP server thread.

```bash
cmake --build build -j6 --target grasp_rollout
PYTHONPATH=python python scripts/live_grasp_viewer.py \
  --run-dir ~/metamorphysics-mmp/work/ppo-gl45/outputs/gl45-binary-100k-s17 \
  --bank-npz configs/reset_bank_init_4096.npz \
  --port 8792
```

Tunnel with `ssh -N -L 127.0.0.1:8792:127.0.0.1:8792 popdesk` and open
`http://127.0.0.1:8792`. The simulation starts playing immediately and never stops
on its own at grasp success or the 200-step horizon unless **Auto-stop on 200-step
horizon** is enabled. Click or drag anywhere on the top-down table pad
(`x in [0.24, 0.48] m`, `y in [-0.22, 0.06] m`) to teleport the bottle upright and
reseat its cap; the shaded patch (`x in [0.30, 0.42] m`, `y in [-0.15, -0.01] m`) is
the trained init distribution. With **Re-open jaw on bottle move** on (default), a
bottle move opens the right jaw so the policy can cleanly re-approach from a pinch;
switch it off to watch the pure policy recover. The X/Y mm sliders, in-patch random
button, patch-corner presets, Play/Pause, +10/+50 ms steps, speed, Open right jaw,
random approach/enveloping reset and Best/Latest checkpoint switch all update the
running world. Live telemetry shows the status badge (Approaching, Pinching,
Grasped, Paused, Unsafe), F1/F2 right pad forces, continuous hold, bottle position
and tilt, in-patch/OOD badge, penetration, jaw travel/target, sim/render rates and
the eight mean actions.

Endpoints: `GET /`, `/api/meta`, `/api/status`, `/api/frame?view=closeup|overview|right_wrist|all`,
and `POST /api/step`, `/api/bottle`, `/api/reset`, `/api/checkpoint`, `/api/play`,
`/api/settings`, `/api/jaw`. `tests/test_live_grasp_viewer.py` verifies native
parity against `grasp_rollout` on sampled validation rows, live bottle-move
re-grasping, and the HTTP/EGL smoke on popdesk.
