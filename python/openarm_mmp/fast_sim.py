"""Batched FP32 OpenArm physics. Host copies synchronize; device stepping does not."""
import ctypes as ct
import os
from pathlib import Path

import numpy as np

STAGE_0, STAGE_1, STAGE_2 = range(3)
IMPLICIT_PD, MIT = range(2)
FIELDS = ("q qd filtered_qd qdd fk target target_qd kp kd effort tau "
          "bottle_pose cap_pose bottle_vel cap_vel thread forces params diagnostics contact_normals "
          "step_pad_vectors").split()
PARAMETERS = ("breakaway", "running", "seal_angle", "damping", "thread_mu",
              "pad_mu", "table_mu", "cap_mass", "table_z", "gravity")


def _library(path):
    default = Path(__file__).resolve().parents[2] / "build/src/sim/libopenarm_fast_sim.so"
    library = Path(path or os.getenv("OPENARM_SIM_LIB") or default).expanduser().resolve()
    lib = ct.CDLL(str(library))
    ptr, integer, key = ct.c_void_p, ct.c_int, ct.c_char_p
    for name, result, args in [
        ("create", ptr, [integer, ct.c_float]), ("destroy", None, [ptr]),
        ("reset", integer, [ptr]), ("sync", integer, [ptr]),
        ("ptr", ptr, [ptr, key]), ("stream", ptr, [ptr]), ("width", integer, [key]),
        ("copy", integer, [ptr, key, ptr, integer]),
        ("step", integer, [ptr, integer, integer, integer]),
    ]:
        fn = getattr(lib, "openarm_" + name)
        fn.argtypes, fn.restype = args, result
    return lib


def _check(code):
    if code:
        raise RuntimeError(f"OpenArm CUDA error {code}")


class FastSim:
    """One owning handle. All fields have shape (num_envs, width), including fk.

    Joint order is left 7+2, right 7+2. Commands omit the two mimic joints.
    Body poses are COM xyz + xyzw, velocities world linear then angular.
    Thread is [relative angle, relative rate, detached]. In engaged states,
    angle and bottle pose determine the cap pose. Set both bodies' velocities
    consistently when initializing a moving screw. step_pad_vectors gives
    the last tick's mean touching normal forces (xyz N for each left/cap
    finger then each right/body finger). forces remains the last substep.
    """

    def __init__(self, num_envs, dt=0.001, stage=STAGE_2, mode=IMPLICIT_PD, lib_path=None):
        if not (1 <= num_envs <= 10_000_000 and 0 < dt <= 0.01):
            raise ValueError("Invalid world count or timestep")
        self.set_stage(stage)
        self.mode, self.num_envs, self.dt = mode, num_envs, dt
        self._lib = _library(lib_path)
        self.widths = {k: self._lib.openarm_width(k.encode()) for k in FIELDS}
        # Pre-instrumentation libraries can still replay baseline tapes.
        if not self.widths["step_pad_vectors"]:
            del self.widths["step_pad_vectors"]
        self._handle = self._lib.openarm_create(num_envs, dt)
        if not self._handle:
            raise RuntimeError("CUDA simulator initialization failed")

    def set_stage(self, stage):
        if stage not in (STAGE_0, STAGE_1, STAGE_2):
            raise ValueError("stage must be 0, 1 or 2")
        self.stage = stage

    @property
    def handle(self):
        if not self._handle:
            raise RuntimeError("Simulator closed")
        return self._handle

    @property
    def stream(self):
        return self._lib.openarm_stream(self.handle)

    def device_ptrs(self):
        """Borrowed addresses. Order all access on stream or use CUDA events."""
        return {**{k: self._lib.openarm_ptr(self.handle, k.encode()) for k in self.widths},
                "stream": self.stream}

    def reset(self):
        _check(self._lib.openarm_reset(self.handle))

    def sync(self):
        _check(self._lib.openarm_sync(self.handle))

    def get_state(self, fields=None):
        result = {}
        for k in self.widths if fields is None else fields:
            a = np.empty((self.num_envs, self.widths[k]), dtype=np.float32)
            _check(self._lib.openarm_copy(self.handle, k.encode(), a.ctypes.data, 0))
            result[k] = a
        return result

    def set_state(self, state=None, **fields):
        arrays = {}
        for k, value in {**(state or {}), **fields}.items():
            a = np.asarray(value, dtype=np.float32)
            shape = (self.num_envs, self.widths[k])
            if a.shape == (shape[1],):
                a = np.broadcast_to(a, shape)
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError(f"{k} requires finite {shape} values")
            if k == "params" and ((a[:, :7] < 0).any() or
                                  ((a[:, 7] <= 0) | (a[:, 7] >= .115)).any()):
                raise ValueError("Invalid friction, resistance or cap mass")
            if k.endswith("_pose") and not np.allclose(np.linalg.norm(a[:, 3:], axis=1), 1, atol=1e-4):
                raise ValueError("Expected unit xyzw quaternion")
            arrays[k] = np.ascontiguousarray(a)
        for k, a in arrays.items():
            _check(self._lib.openarm_copy(self.handle, k.encode(), a.ctypes.data, 1))

    def step(self, target=None, steps=1):
        """Enqueue steps. With target=None no host copy occurs, suitable for graph capture."""
        if target is not None:
            self.set_state(target=target)
        if steps < 1 or self.mode not in (IMPLICIT_PD, MIT):
            raise ValueError("Invalid step count or mode")
        _check(self._lib.openarm_step(self.handle, self.stage, self.mode, steps))

    def replay_interval(self, elapsed_s, jaw_m_per_rad):
        """Hold raw wire commands through one recorded interval, including gravity."""
        if self.stage != STAGE_2 or self.mode != MIT or not 0 < elapsed_s <= 1:
            raise ValueError("wire replay requires Stage 2 MIT and a valid interval")
        steps = int(np.ceil(elapsed_s / self.dt))
        replay = self._lib.openarm_replay_step
        replay.argtypes = [ct.c_void_p, ct.c_float, ct.c_int, ct.c_float]
        replay.restype = ct.c_int
        _check(replay(self.handle, elapsed_s / steps, steps, jaw_m_per_rad))

    def close(self):
        if getattr(self, "_handle", None):
            self._lib.openarm_destroy(self._handle)
            self._handle = None

    def __del__(self):
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
