"""Headless Bullet 4 reference. SI units, xyzw quaternions, one row per world.

The two material models share the policy hulls, worktop and measurement code.
Only the convex variant models individual thread teeth. Neither estimates real
seal torque. See docs/task1_stock_env_report.md for assumptions and limitations.
"""

from __future__ import annotations

import ctypes
import hashlib
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

ASSETS = Path("/home/devrajput/metamorphysics-assets")
KP_MAX, KD_MAX = 500.0, 5.0
RELEASE_RAD, RELEASE_M = 6 * np.pi, 0.012
LEAD = 0.004 / (2 * np.pi)
# Numerical contact tolerance, distinct from the measured maximum overlap.
SLOP_M = 0.0001
PROVENANCE = {
    "link_inertias_joint_limits_mimics": "openarm_v1_urdf",
    "gravity_scales": "anvil2_sysid",
    "worktop_and_bottle_xy": "dec9_calib",
    "bottle_envelope_mass_and_thread_dimensions": "din_168_1",
    "thread_dynamics": "unverified_placeholder",
    "seal_compliance": "unverified_placeholder",
    "thread_friction": "unverified_placeholder",
    "mass_split_inertias_shoulder_and_seat": "unverified_placeholder",
    "surface_friction_table_thickness": "unverified_placeholder",
    "home_pose_pd_load_and_stop_thresholds": "unverified_placeholder",
}


def wire_gains(kp, kd):
    if not (np.isfinite(kp).all() and np.isfinite(kd).all()):
        raise ValueError("gains must be finite")
    return np.clip(kp, 0, KP_MAX), np.clip(kd, 0, KD_MAX)


def evaluate_bottle_state(
    *,
    right_loaded_grasp,
    left_loaded_grasp,
    cap_unscrew_rad,
    cap_axial_lift_m,
    cap_clearance_m,
    bottle_tilt_deg,
    hold_duration_s,
    max_penetration_m,
    force_stop_triggered,
    release_witnessed,
    start="from_home",
):
    """Vectorized scoring. Angle is engaged travel only. Release requires history.

    release_witnessed means the physical crossing occurred under bilateral
    load, with continuous thread engagement. A final pose cannot prove this.
    """
    detached = (np.asarray(cap_unscrew_rad) >= RELEASE_RAD) & (np.asarray(cap_axial_lift_m) >= RELEASE_M)
    finite = np.logical_and.reduce(
        np.broadcast_arrays(
            *[
                np.isfinite(x)
                for x in (
                    cap_unscrew_rad,
                    cap_axial_lift_m,
                    cap_clearance_m,
                    bottle_tilt_deg,
                    hold_duration_s,
                    max_penetration_m,
                )
            ]
        )
    )
    success = (
        finite
        & detached
        & np.equal(release_witnessed, True)
        & np.equal(right_loaded_grasp, True)
        & np.equal(left_loaded_grasp, True)
        & (np.asarray(cap_clearance_m) >= 0.010)
        & (np.asarray(bottle_tilt_deg) >= 0)
        & (np.asarray(bottle_tilt_deg) < 30)
        & (np.asarray(max_penetration_m) >= 0)
        & (np.asarray(max_penetration_m) <= SLOP_M)
        & np.equal(force_stop_triggered, False)
        & np.not_equal(start, "initially_detached")
    )
    return {
        "start": start,
        "right_loaded_grasp": right_loaded_grasp,
        "left_loaded_grasp": left_loaded_grasp,
        "cap_unscrew_rad": cap_unscrew_rad,
        "cap_axial_lift_m": cap_axial_lift_m,
        "cap_detached": detached,
        "cap_clearance_m": cap_clearance_m,
        "bottle_tilt_deg": bottle_tilt_deg,
        "hold_duration_s": hold_duration_s,
        "max_penetration_m": max_penetration_m,
        "force_stop_triggered": force_stop_triggered,
        "release_witnessed": release_witnessed,
        "full_success": success & (np.asarray(hold_duration_s) >= 0.5),
    }


def _inertia(mass, radius, height):
    transverse = mass * (3 * radius**2 + height**2) / 12
    return np.array([transverse, transverse, mass * radius**2 / 2])


def _screw(robots, masses, inertias, offset, base):
    # Floating glass -> spin -> axial follower. The massless intermediate
    # frame carries no collider. The stock ABA solver couples both DOFs.
    links = [robots.Link(name) for name in ("glass", "spin_frame", "cap")]
    for link, m, inertia in zip(links[::2], masses, inertias):
        link.mass, link.inertia = m, np.diag(inertia)
    spin = robots.Joint("spin", "revolute", "glass", "spin_frame")
    spin.lower, spin.upper = 0.0, RELEASE_RAD + 1.0
    spin.position[2] = offset
    lift = robots.Joint("lift", "prismatic", "spin_frame", "cap")
    lift.mimic = ("spin", LEAD, 0.0)
    for j in (spin, lift):
        j.axis = np.array([0.0, 0.0, 1.0])
    model = SimpleNamespace(
        name="GL45", links=links, joints=[spin, lift], link_index={l.name: i for i, l in enumerate(links)}
    )
    return robots.Articulation(model, floating=True, base_position=base, joint_ranges="urdf")


def _glass_shapes(world, cfg, teeth):
    """Return compounds about the two COMs. Faceted hollow cap and glass neck."""
    thread = cfg["thread"]
    pitch = thread["pitch_m"]
    shoulder = cfg["closed_height_m"] - cfg["cap_height_m"]
    cap_h = cfg["cap_height_m"]
    neck_r = thread["neck_minor_diameter_m" if teeth else "neck_major_diameter_m"] / 2
    inner = thread["cap_major_diameter_m"] / 2
    count = cfg["thread_model"]["contact"]["segments_per_turn"]
    angles = np.linspace(0.0, 2 * np.pi, count + 1)
    ident = [0.0, 0.0, 0.0, 1.0]

    def hull(points):
        idx = world.register_convex_hull_shape(np.asarray(points).ravel().tolist(), [1.0, 1.0, 1.0])
        if idx < 0:
            raise RuntimeError("Bullet shape capacity exceeded")
        return idx, [0.0, 0.0, 0.0], ident

    def cylinder(r, bottom, top):
        return hull([(r * np.cos(a), r * np.sin(a), z) for a in angles[:-1] for z in (bottom, top)])

    glass = [
        cylinder(cfg["outer_radius_m"], -0.05, shoulder - 0.05 - 0.002),
        cylinder(neck_r, shoulder - 0.05 - 0.002, 0.05),
    ]
    lid = cap_h / 2 - (cfg["closed_height_m"] - cfg["glass_height_m"])
    cap = [cylinder(cfg["cap_radius_m"], lid, cap_h / 2)]
    # Inscribed polygon walls clear the largest neck diameter at every angle.
    for a, b in itertools.pairwise(angles):
        cap.append(
            hull(
                [
                    (r * np.cos(t), r * np.sin(t), z)
                    for t in (a, b)
                    for r in (inner / np.cos(np.pi / count), cfg["cap_radius_m"])
                    for z in (-cap_h / 2, lid)
                ]
            )
        )
    if teeth:
        # Trapezoidal approximation to the DIN knuckle profile. Opposite
        # crests are staggered by half a pitch.
        for pieces, root, tip, phase, centre in (
            (glass, neck_r, thread["neck_major_diameter_m"] / 2, 0.0, 0.05),
            (cap, inner, thread["cap_minor_diameter_m"] / 2, -0.5, shoulder + cap_h / 2),
        ):
            for k in range(thread["neck_turns"] * count):
                points = []
                for turn in (k / count, (k + 1) / count):
                    t = turn * 2 * np.pi
                    z = thread["seated_band_start_m"] + pitch * (turn + phase) - centre
                    for r, width in ((root, 0.31), (tip, 0.13)):
                        points.extend(
                            (r * np.cos(t), r * np.sin(t), z + sign * width * pitch) for sign in (-1, 1)
                        )
                pieces.append(hull(points))
    return [world.register_compound_shape(parts) for parts in (glass, cap)]


class StockEnv:
    """Actions are 16 home-relative position targets in SPEC order, in rad or m."""

    def __init__(
        self,
        num_envs=1,
        device=0,
        mode="screw_joint",
        *,
        assets=ASSETS,
        dt=1 / 240,
        drop_m=0.0,
        kp=80.0,
        kd=5.0,
        force_limit_n=40.0,
    ):
        import metamorphysics as mmp
        from metamorphysics import robots

        if mode not in ("screw_joint", "sdf_dcd", "convex") or num_envs < 1:
            raise ValueError("invalid thread mode or batch size")
        if not (0 < dt <= 1 / 120 and 0 < force_limit_n < np.inf and 0 <= drop_m < np.inf):
            raise ValueError("invalid time step, force limit or drop height")
        self.num_envs, self.dt, self.mode, self.force_limit_n = num_envs, dt, mode, force_limit_n
        self.kp, self.kd = wire_gains(kp, kd)
        root = Path(assets) / "sim-workflows-testing"
        art = root / ".artifacts/photoreal-sim-env"
        scene = json.loads((art / "scene.json").read_text())
        calib = Path(assets) / "anvil-newstack/calibrations"
        urdf = root / "assets/robot/openarm_v1.urdf"
        offsets = json.loads((calib / "joint_offsets.json").read_text())
        if not np.array_equal(offsets.get("offsets_rad"), np.zeros(16)):
            raise ValueError("expected 16 zero software joint offsets after flash calibration")
        if offsets.get("urdf_sha256") != hashlib.sha256(urdf.read_bytes()).hexdigest():
            raise ValueError("joint offset calibration does not match the OpenArm URDF")
        gravity = json.loads((calib / "gravity/anvil2.json").read_text())
        self.gravity_scales = np.r_[gravity["left"], 0.0, gravity["right"], 0.0]
        cfg = self.bottle_config = json.loads((root / "config/bottle.json").read_text())
        if (
            cfg["outer_radius_m"],
            cfg["glass_height_m"],
            cfg["closed_height_m"],
            cfg["cap_radius_m"],
            cfg["cap_height_m"],
            cfg["mass_kg"],
            cfg["thread"]["pitch_m"],
            cfg["thread"]["starts"],
            cfg["thread"]["neck_turns"],
        ) != (0.028, 0.1, 0.105, 0.027, 0.025, 0.115, 0.004, 1, 3):
            raise ValueError("unexpected GL45 asset")
        self.resistance = {k: v["value"] for k, v in cfg["thread_dynamics"].items() if isinstance(v, dict)}
        self.thread_friction = cfg["thread_model"]["contact"]["friction"]["value"]
        model = robots.load_urdf(str(urdf))
        policy = robots.load_urdf(str(art / "robot/policy_collision.urdf"))
        if set(model.link_index) != set(policy.link_index):
            raise ValueError("collision link mismatch")
        model.collision_shapes = policy.collision_shapes
        meshes = [s["filename"] for shapes in model.collision_shapes.values() for s in shapes]
        if len(meshes) != 1075 or not all(Path(f).is_file() for f in meshes):
            raise ValueError("incomplete OpenArm policy hulls")
        self.hull_count = len(meshes)
        a = self.arm = robots.Articulation(
            model,
            floating=False,
            joint_ranges="urdf",
            effort_limits="urdf",
            armature=0.0,
            joint_positions={"left_finger_joint1": 0.04, "right_finger_joint1": 0.04},
        )
        self.actuators = [i for i, j in enumerate(a.joints) if not j.mimic]
        if len(a.link_names) != 30 or self.actuators != [*range(8), *range(9, 17)]:
            raise ValueError("unexpected OpenArm joint order")
        self.home = a.default_q[self.actuators]
        self.lower = a.arrays["lower_limit"][1:][self.actuators]
        self.upper = a.arrays["upper_limit"][1:][self.actuators]
        self._moving = [a.link_names.index(j.child) for j in a.joints]
        self._subtree = np.eye(a.num_joints)
        for child in reversed(range(a.num_joints)):
            parent = a.arrays["parent"][child + 1] - 1
            if parent >= 0:
                self._subtree[parent] += self._subtree[child]

        w = self.world = mmp.World(
            device=device,
            movable=False,
            max_bodies=40 * num_envs,
            max_pairs_per_body=128,
            max_shapes=1600,
            max_mesh_vertices=60000,
            max_mesh_triangles=100000,
            max_compound_pairs=32768 * num_envs,
        )
        if w.backend == "cuda":
            self._cuda = ctypes.CDLL("/usr/local/cuda-12.3/lib64/libcudart.so.12")
        w.set_gravity([0.0, 0.0, -9.81])
        w.set_pgs(manifold_model=True, linear_slop=1e-6, contact_hertz=100.0, friction_anchors=True)
        w.set_record_step_impulses(True)
        coupling = self.coupling = robots.Coupling(
            w, frame_dt=dt, substeps=4, self_collision=True, merge_link_shapes=False
        )

        class ExactHulls(robots.ShapeCache):
            def _register_hull(self, vertices):
                return self.world.register_convex_hull_shape(vertices.ravel().tolist(), [1.0, 1.0, 1.0])

        coupling.shapes = ExactHulls(w, merge=False)
        origins = np.zeros((num_envs, 3), np.float32)
        self.robot = coupling.add_robots(a, num_envs, origins=origins, visual_hulls=False)
        self.fingers = self.robot.link_bodies()[
            :, [a.link_names.index(f"{s}_{f}_finger") for s in ("right", "left") for f in ("right", "left")]
        ]
        table = np.array(scene["table_center_m"])
        self.table_z = table[2]
        tab_shape = w.register_box_shape(*(np.asarray(scene["table_size_m"]) / 2), 0.015)
        table_q = Rotation.from_euler("z", scene["registration_yaw_rad"]).as_quat().tolist()
        base = [*scene["bottle_live_base_m"][:2], self.table_z + 0.05 + 1e-6 + drop_m]
        self.seated_offset = cfg["closed_height_m"] - cfg["cap_height_m"] / 2 - 0.05
        self.cap_mass = 0.012
        masses = [cfg["mass_kg"] - self.cap_mass, self.cap_mass]
        inertias = [_inertia(masses[0], 0.028, 0.1), _inertia(masses[1], 0.027, 0.025)]
        shapes = _glass_shapes(w, cfg, mode != "screw_joint")
        if mode != "screw_joint":
            for shape in (*shapes, tab_shape):
                w.set_shape_dat(shape)
                w.set_shape_manifold_reduction(shape, False)
            w.set_dat(skin=0.0, rotation=True, projector="ls", plane_axis="motion")
        self.free = np.empty((num_envs, 2), np.int32)
        self.attached = np.full((num_envs, 3), -1, np.int32)
        self.tables = []
        for i in range(num_envs):
            t = w.add_body(0.0, (table - [0, 0, 0.015]).tolist(), table_q, tab_shape)
            coupling.set_body_world(t, i)
            self.tables.append(t)
            for j in (0, 1):
                pos = np.array(base) + [0.0, 0.0, j * self.seated_offset]
                b = w.add_body(
                    masses[j],
                    pos.tolist(),
                    shape=shapes[j],
                    local_inertia=inertias[j].tolist(),
                    friction=np.sqrt(self.thread_friction) if mode != "screw_joint" else 0.8,
                )
                coupling.set_body_world(b, i)
                self.free[i, j] = b
                if mode == "screw_joint":
                    b = w.add_body(1.0, pos.tolist(), shape=shapes[j], friction=0.8)
                    coupling.set_body_world(b, i)
                    self.attached[i, 2 * j] = b
        w.finalize()
        coupling.start()
        self.released = np.zeros(num_envs, bool)
        self.objects = self.free.copy()
        if mode == "screw_joint":
            # Cover a 10 cm free fall's last frame without inflating every
            # finger pair. Pair reach is half the sum of the bodies' reaches.
            w.set_body_speculative(self.tables, 0.014)
            screw = _screw(robots, masses, inertias, self.seated_offset, base)
            screw.arrays["effort_limit"][1] = self.resistance["breakaway_torque_Nm"]
            screw.arrays["damping"] = np.array([0.0, self.resistance["damping_Nm_s_per_rad"], 0.0], "f")
            self.screw = w.add_robot_group(
                w.add_robot_model(**screw.arrays), self.attached, np.ones(num_envs, np.int32), origins
            )
            w.set_robot_array(self.screw, "q", np.tile(screw.default_q, (num_envs, 1)).astype("f"))
            w.set_robot_array(self.screw, "qd", np.zeros((num_envs, 8), "f"))
            self._switch_colliders()
            coupling.sync()
        self._states = w.get_body_states()
        self._owners = np.full(len(self._states), -1, np.int32)
        for i in range(num_envs):
            ids = np.r_[self.robot.link_bodies()[i], self.tables[i], self.attached[i], self.free[i]]
            self._owners[ids[ids >= 0]] = i
        self._control = np.zeros((num_envs, 18, 4), np.float32)
        self.angle = np.zeros(num_envs)
        self._prev_twist = np.zeros(num_envs)
        self._valid = np.ones(num_envs, bool)
        self.witness = np.zeros(num_envs, bool)
        self.hold_steps = np.zeros(num_envs, int)
        self.penetration = np.zeros(num_envs)
        self.force_stop = np.zeros(num_envs, bool)
        self.loaded = np.zeros((num_envs, 2), bool)
        self.pad_vectors = np.zeros((num_envs, 4, 3))

    def _switch_colliders(self):
        # Preallocated free bodies are completely filtered until release.
        # The retired assembly thereafter cannot collide with any body.
        self.objects = np.where(self.released[:, None], self.free, self.attached[:, ::2])
        mask = np.ones(len(self.world.get_body_states()), np.int32)
        mask[self.free[~self.released]] = 0
        mask[self.attached[self.released, ::2]] = 0
        self.world.set_body_collision_filters(mask, mask)

    @property
    def bottle(self):
        return self._states[self.objects[:, 0]]

    @property
    def cap(self):
        return self._states[self.objects[:, 1]]

    def _gravity_torques(self):
        # Sum each descendant's gravity moment about each joint axis.
        a = self.arm.arrays
        poses = self._states[self.robot.link_bodies()[:, self._moving]]
        rot = Rotation.from_quat(poses[:, :, 3:7].reshape(-1, 4)).as_matrix().reshape(-1, 18, 3, 3)
        xyz = poses[:, :, :3]
        com = xyz + np.einsum("njik,jk->nji", rot, a["com"][1:])
        axes = np.einsum("njik,jk->nji", rot, a["axis"][1:])
        weights = self._subtree * a["mass"][1:] * 9.81
        moment = weights @ com - weights.sum(1)[None, :, None] * xyz
        tau = axes[:, :, 0] * moment[:, :, 1] - axes[:, :, 1] * moment[:, :, 0]
        return self.gravity_scales * tau[:, self.actuators]

    def step(self, action):
        action = np.asarray(action)
        if action.shape not in ((16,), (self.num_envs, 16)) or not np.isfinite(action).all():
            raise ValueError("expected finite (16,) or (num_envs, 16) position targets")
        self.kp, self.kd = wire_gains(self.kp, self.kd)
        c = self._control
        c[:, self.actuators, 0] = np.clip(self.home + action, self.lower, self.upper)
        c[:, self.actuators, 1] = self.kp
        c[:, self.actuators, 2] = self.kd
        c[:, self.actuators, 3] = self._gravity_torques()
        self.robot.set("control", c)
        w = self.world
        if self.mode == "screw_joint":
            qd = w.get_robot_array(self.screw, "qd")[:, 6]
            d = self.resistance
            # Compliant seal with native implicit, effort-limited restoring
            # torque. Beyond the seal use Coulomb drag limited to the angular
            # momentum available in a frame. Viscous damping is passive.
            sealed = w.get_robot_array(self.screw, "q")[:, 7] < d["seal_release_angle_rad"]
            bound = d["running_torque_Nm"]
            control = np.zeros((self.num_envs, 2, 4), "f")
            control[sealed, 0, 1] = d["breakaway_torque_Nm"] / 0.01
            control[~sealed, 0, 3] = -np.clip(
                qd[~sealed] * (self.cap_mass * 0.027**2 / 2) / self.dt, -bound, bound
            )
            w.set_robot_array(self.screw, "control", control)
        self.coupling.step()
        self._states = w.get_body_states()
        if not np.isfinite(self._states).all():
            raise FloatingPointError("nonfinite Bullet state")
        self._contacts()
        self._advance_thread()
        return self._update_hold()

    def _update_hold(self):
        info = self.evaluate_bottle_state()
        keep = (
            self.loaded.all(1)
            & self.witness
            & info["cap_detached"]
            & (info["cap_clearance_m"] >= 0.010)
            & (info["bottle_tilt_deg"] < 30)
            & ~self.force_stop
            & (self.penetration <= SLOP_M)
        )
        self.hold_steps = np.where(keep, self.hold_steps + 1, 0)
        return self.evaluate_bottle_state()

    def _read(self, ptr, n, cols):
        """Copy native records after synchronization, never dereference a CUDA pointer."""
        out = np.empty((n, cols), dtype=np.int32)
        if n:
            if not ptr:
                raise RuntimeError("missing solver record buffer")
            if self.world.backend == "cpu":
                ctypes.memmove(out.ctypes.data, ptr, out.nbytes)
            elif self._cuda.cudaMemcpy(
                ctypes.c_void_p(out.ctypes.data), ctypes.c_void_p(ptr), ctypes.c_size_t(out.nbytes), 2
            ):
                raise RuntimeError("CUDA contact readback failed")
        return out

    def _contacts(self):
        w = self.world
        overlaps = w.dat_overlaps()
        if (
            any(w.dropped_counts().values())
            or w.articulation_stats()["manifolds_without_room"]
            or not np.isfinite(overlaps).all()
        ):
            raise RuntimeError("incomplete Bullet manifold data")
        # b4_Contact4 is 112 bytes. Signed body IDs at offsets 88 and 92.
        raw = self._read(w.contacts_ptr, len(overlaps), 28)
        ids = np.abs(raw[:, 22:24])
        np.maximum.at(self.penetration, self._owners[ids[:, 0]], overlaps)
        # WarmContact order differs from raw contact order. Only step impulse
        # records share its slots, including all four PGS substeps.
        n = w.warm_count
        if w.warm_count_ptr:
            n = int(self._read(w.warm_count_ptr, 1, 1)[0, 0])
        if not 0 <= n <= w.warm_count:
            raise RuntimeError("invalid contact count")
        warm = self._read(w.warm_contacts_ptr, n, 60)
        impulses = self._read(w.step_impulses_ptr, n, 8).view(np.float32)
        force = impulses[:, :4].sum(1) / self.dt
        if not np.isfinite(force).all():
            raise FloatingPointError("invalid contact impulse")
        pairs = warm[:, :2]
        loads = np.zeros(len(self._owners))
        np.add.at(loads, pairs.ravel(), np.repeat(force, 2))
        np.logical_or.at(self.force_stop, self._owners, loads > self.force_limit_n)
        # Only actual finger-to-object loads, with opposing resultant normals.
        vectors = np.zeros((self.num_envs, 4, 3))
        normal = warm.view(np.float32)[:, 4:7]
        # Ignore speculative impulses acting before a pad reaches the object.
        separation = warm.view(np.float32)[:, 11:24:4]
        env = self._owners[pairs[:, 0]]
        for col in (0, 1):
            match = (pairs[:, col, None] == self.fingers[env]) & (
                pairs[:, 1 - col, None] == self.objects[env][:, [0, 0, 1, 1]]
            )
            row, finger = np.nonzero(match)
            if not len(row):
                continue
            # WarmContact anchors are offsets from each body's origin at
            # contact generation. Exclude glass neck contacts above the
            # shoulder and count only the impulses on touching points.
            records = warm.view(np.float32)[row]
            anchor = 8 if col else 24
            quat = 44 if col else 48
            axis = Rotation.from_quat(records[:, quat : quat + 4]).as_matrix()[:, :, 2]
            offsets = records[:, anchor : anchor + 16].reshape(-1, 4, 4)[:, :, :3]
            heights = np.einsum("nki,ni->nk", offsets, axis)
            eligible = (separation[row] <= SLOP_M) & ((finger[:, None] >= 2) | (heights <= 0.028))
            load = (impulses[row, :4] * eligible).sum(1) / self.dt
            np.add.at(vectors, (env[row], finger), (1 - 2 * col) * load[:, None] * normal[row])
        # Retain the measured step-average resultants for trajectory comparisons.
        self.pad_vectors = vectors
        self.loaded = loaded_grasps(vectors)

    def _relative(self):
        b, c = self.bottle, self.cap
        rb, rc = Rotation.from_quat(b[:, 3:7]), Rotation.from_quat(c[:, 3:7])
        axis = rb.as_matrix()[:, :, 2]
        relative = rb.inv() * rc
        distance = rb.inv().apply(c[:, :3] - b[:, :3])
        cosine = np.clip(relative.as_matrix()[:, 2, 2], -1, 1)
        # Lowest point on the tilted cap, projected onto the bottle axis,
        # relative to the *glass rim*, not the point of thread release.
        clearance = distance[:, 2] - 0.05 - 0.0125 * np.abs(cosine) - 0.027 * np.sqrt(1 - cosine**2)
        tilt = np.degrees(np.arccos(np.clip(axis[:, 2], -1, 1)))
        return relative, distance, clearance, tilt

    def _advance_thread(self):
        rel, pos, _, _ = self._relative()
        lift = pos[:, 2] - self.seated_offset
        q = rel.as_quat()
        twist = 2 * np.arctan2(q[:, 2], q[:, 3])
        delta = (twist - self._prev_twist + np.pi) % (2 * np.pi) - np.pi
        self._prev_twist = twist
        travel = self.angle + delta
        if self.mode == "screw_joint":
            travel = self.world.get_robot_array(self.screw, "q")[:, 7]
        # A cap pulled off sideways or lifted out of mesh early cannot
        # requalify by spinning later. Track signed rotation, including rollback.
        aligned = (
            (np.linalg.norm(pos[:, :2], axis=1) < 0.001)
            & (np.linalg.norm(q[:, :2], axis=1) < 0.025)
            & (np.abs(lift - LEAD * travel) < 0.0005)
            & (np.abs(delta) < np.pi / 2)
        )
        # Cross-check unwrapped joint travel against actual relative rotation.
        # A discontinuous 2*pi jump in the generalized coordinate is not a turn.
        aligned &= np.abs(travel - self.angle - delta) < 0.01
        aligned &= (lift < RELEASE_M) | (travel >= RELEASE_RAD)
        self._valid &= aligned | self.released
        self.angle = np.where(self.released | ~self._valid, self.angle, travel)
        crossing = ~self.released & (travel >= RELEASE_RAD) & (lift >= RELEASE_M)
        self.witness |= crossing & self.loaded.all(1) & self._valid & ~self.force_stop
        self.released |= crossing
        if self.mode == "screw_joint" and crossing.any():
            for i in np.flatnonzero(crossing):
                for old, new in zip(self.attached[i, ::2], self.free[i]):
                    self._states[new] = self._states[old]
                    self.world.set_body_states(self._states[new : new + 1], int(new))
            self._switch_colliders()

    def evaluate_bottle_state(self):
        _, pos, clearance, tilt = self._relative()
        return evaluate_bottle_state(
            right_loaded_grasp=self.loaded[:, 0].copy(),
            left_loaded_grasp=self.loaded[:, 1].copy(),
            cap_unscrew_rad=self.angle.copy(),
            cap_axial_lift_m=pos[:, 2] - self.seated_offset,
            cap_clearance_m=clearance,
            bottle_tilt_deg=tilt,
            hold_duration_s=self.hold_steps * self.dt,
            max_penetration_m=self.penetration.copy(),
            force_stop_triggered=self.force_stop.copy(),
            release_witnessed=self.witness.copy(),
        )


def loaded_grasps(vectors):
    """Right/body then left/cap. Require two opposed, loaded pads per hand."""
    v = np.asarray(vectors).reshape(-1, 2, 2, 3)
    norms = np.linalg.norm(v, axis=-1)
    dot = np.sum(v[:, :, 0] * v[:, :, 1], axis=-1)
    return (norms.min(axis=-1) >= 0.1) & (dot < -0.5 * norms.prod(axis=-1))
