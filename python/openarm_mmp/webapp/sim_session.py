"""Single-owner simulation, OpenGL context, and video encoder for the local viewer."""

import tempfile
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ..renderer import OVERVIEW, WorkcellRenderer, policy_mosaic
from ..visual_assets import (
    BODY_CENTER_M,
    HOME,
    VisualFK,
    load_asset_bundle,
    seated_poses,
)

FPS = 30
# q18 stores both fingers on each side. q16 commands only the first finger.
ACTUATORS = [*range(8), *range(9, 17)]
HOME18 = HOME[[*range(8), 7, *range(8, 16), 15]]


def mesh_pose(state, *, glass=False):
    """Both simulators report COM xyz + xyzw, glass COM 50 mm above its base."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(state[3:7]).as_matrix()
    T[:3, 3] = state[:3]
    if glass:
        T[:3, 3] += (BODY_CENTER_M - 0.050) * T[:3, 2]
    return T


class Physics:
    """Read exactly one world. Engines are imported only on explicit selection."""

    def __init__(self, backend, bundle):
        self.backend = backend
        self.bundle = bundle
        self.fk = VisualFK(bundle.urdf_path)
        self.engine = None
        self.base = bundle.bottle_nominal_base_m.copy()
        self.table = bundle.table_top_z_m
        if backend == "stock":
            from ..stock_env import StockEnv

            self.engine = StockEnv(device=0, assets=bundle.urdf_path.parents[3])
            self.engine.robot.set("q", HOME18[None])
            self.engine.coupling.sync()
            self.table = self.engine.table_z
        elif backend == "fast":
            from ..fast_sim import PARAMETERS, STAGE_2, FastSim

            self.engine = FastSim(1, stage=STAGE_2)
            self.engine.set_state(q=HOME18, target=HOME)
            self.table = self.engine.get_state(["params"])["params"][0, PARAMETERS.index("table_z")]
        elif backend != "pose":
            raise ValueError("Unknown backend")
        self.tick = 0
        self.q = HOME.copy()

    def advance(self, target):
        e = self.engine
        if e is None:
            self.q = target.copy()
        else:
            # Alternate 33/34 substeps at 1 kHz without accumulating clock drift.
            n = round((self.tick + 1) / (FPS * e.dt)) - round(self.tick / (FPS * e.dt))
            if self.backend == "stock":
                for _ in range(n):
                    e.step((target - e.home)[None])
            else:
                e.step(target=target, steps=n)
        self.tick += 1

    def poses(self):
        e = self.engine
        if e is None:
            bottle, cap = seated_poses(self.base)
            return dict(self.fk(self.q), bottle=bottle, cap=cap)
        if self.backend == "stock":
            q = e.robot.get("q")[0]
            body, cap = e.bottle[0], e.cap[0]
        else:
            state = e.get_state(["q", "bottle_pose", "cap_pose"])
            q, body, cap = (state[k][0] for k in ("q", "bottle_pose", "cap_pose"))
        # Keep the actual robot and object poses. Shift the static reconstruction
        # to the backend's table plane when it differs from bottle_live_base_m.
        static = np.eye(4)
        static[2, 3] = self.table - self.bundle.table_top_z_m
        return dict(
            self.fk(q[ACTUATORS]),
            static=static,
            bottle=mesh_pose(body, glass=True),
            cap=mesh_pose(cap),
        )

    def close(self):
        if hasattr(self.engine, "close"):
            self.engine.close()
        self.engine = None


class SimSession:
    def __init__(self, backend="pose"):
        self.bundle = load_asset_bundle()
        self.rig = WorkcellRenderer(self.bundle)
        self.temp = tempfile.TemporaryDirectory(prefix="openarm-")
        self.path = Path(self.temp.name) / "capture.mp4"
        self.writer = None
        self.physics = None
        try:
            self.switch(backend)
        except Exception:
            self.close()
            raise

    def switch(self, backend):
        candidate = Physics(backend, self.bundle)
        try:
            images = self.rig.render_rgb(candidate.poses())
        except Exception:
            candidate.close()
            raise
        if self.physics:
            self.physics.close()
        self.physics = candidate
        self.draw(images)

    def place_bottle(self, x_mm, y_mm):
        """Place the seated bottle relative to the nominal base for inspection."""
        if self.physics.backend != "pose":
            raise ValueError("Bottle placement requires Pose inspection")
        if not (-100 <= x_mm <= 100 and -120 <= y_mm <= 120):
            raise ValueError("Outside inspection area")
        self.physics.base = self.bundle.bottle_nominal_base_m + np.array([x_mm, y_mm, 0]) / 1000
        self.draw()

    def draw(self, images=None):
        self.images = images or self.rig.render_rgb(self.physics.poses())
        # 640x480 overview alongside four native 320x240 images.
        self.canvas = np.hstack([self.images[OVERVIEW], policy_mosaic(self.images)])

    def step(self, arm_deg=0.0, jaw_mm=50.0):
        if not (-15 <= arm_deg <= 15 and 0 <= jaw_mm <= 50):
            raise ValueError("Invalid joint target")
        target = HOME.copy()
        target[[0, 8]] = np.deg2rad(arm_deg)
        target[[7, 15]] = jaw_mm / 1000
        self.physics.advance(target)
        self.draw()
        if self.writer:
            self.writer.send(self.canvas)

    def encode(self, extension, camera="all"):
        rgb = self.canvas if camera == "all" else self.images[camera]
        ok, data = cv2.imencode(extension, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if not ok:
            raise RuntimeError("Image encoding failed")
        return data.tobytes()

    def start_recording(self):
        import imageio_ffmpeg

        if self.writer:
            raise ValueError("Recording already in progress")
        writer = imageio_ffmpeg.write_frames(
            str(self.path),
            self.canvas.shape[1::-1],
            fps=FPS,
            codec="libx264",
            quality=8,
            output_params=["-threads", "2"],
        )
        writer.send(None)
        writer.send(self.canvas)
        self.writer = writer

    def stop_recording(self):
        if not self.writer:
            raise ValueError("No recording in progress")
        writer, self.writer = self.writer, None
        writer.close()
        if not self.path.is_file() or self.path.stat().st_size == 0:
            raise RuntimeError("MP4 encoding failed")
        return self.path

    def close(self):
        try:
            if self.writer:
                self.writer.close()
        finally:
            if self.physics:
                self.physics.close()
            self.rig.close()
            self.temp.cleanup()
