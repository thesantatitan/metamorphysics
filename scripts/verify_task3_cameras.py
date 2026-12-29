"""Validate against decoded MCAP JPEGs. Manual labels are pixel coordinates in Human 0001."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
from mcap.reader import make_reader
from mcap_protobuf.decoder import DecoderFactory
from openarm_mmp.cameras import CAP, load_cameras, transform
from openarm_mmp.sysid import ASSETS, CACHE, CONFIG, load_model, read_episode, urdf_q
from scipy.optimize import least_squares

HULLS = ASSETS / "sim-workflows-testing/.artifacts/photoreal-sim-env/robot/policy_hulls"
# Hand annotated on first frames at/after recording start + 100 ms, including
# estimated occluded portions (the right gripper masks much of the chest view).
BASE = {"chest_cam": [425, 173], "waist_cam": [429, 294]}
OUTLINE = {
    "chest_cam": [
        [425, 101],
        [462, 103],
        [458, 128],
        [452, 133],
        [443, 173],
        [433, 180],
        [414, 179],
        [408, 171],
        [416, 136],
        [422, 124],
        [420, 122],
    ],
    "waist_cam": [
        [410, 225],
        [449, 225],
        [449, 243],
        [445, 244],
        [449, 257],
        [449, 290],
        [444, 296],
        [417, 296],
        [409, 291],
        [409, 256],
        [413, 245],
        [410, 243],
    ],
}


def frames(path, cameras, offset=0.1):
    """Use acquisition stamps, never the host time at decode."""
    with path.open("rb") as f:
        r = make_reader(f, decoder_factories=[DecoderFactory()])
        start = r.get_summary().statistics.message_start_time + int(offset * 1e9)
        topics = [f"/camera/{cam}/image" for cam in cameras]
        result = {}
        for _, c, m, d in r.iter_decoded_messages(topics=topics, starting_at=start):
            name = c.topic.split("/")[2]
            if name in result:
                continue
            ts = d.timestamp.seconds * 10**9 + d.timestamp.nanos
            image = cv2.imdecode(np.frombuffer(d.data, np.uint8), cv2.IMREAD_COLOR)
            result[name] = (ts, image)
            if len(result) == len(topics):
                return result
    raise ValueError("missing camera frame")


def link_pose(data, name):
    T = np.eye(4)
    b = data.body(name)
    T[:3, :3] = b.xmat.reshape(3, 3)
    T[:3, 3] = b.xpos
    return T


@lru_cache
def hulls(link):
    result = []
    for p in sorted(HULLS.glob(link + "_c*.obj")):
        result.append(
            np.array(
                [
                    line.split()[1:4]
                    for line in p.read_text().splitlines()
                    if line.startswith("v ")
                ],
                dtype=float,
            )
        )
    if not result:
        raise FileNotFoundError(link)
    return result


def finger_outline(camera, data, T_cam_world):
    mask = np.zeros((camera.height, camera.width), np.uint8)
    for arm in ("left", "right"):
        if "wrist" in camera.name and not camera.name.startswith(arm):
            continue
        for side in ("left", "right"):
            link = f"{arm}_{side}_finger"
            pose = T_cam_world @ link_pose(data, link)
            for points in hulls(link):
                pixels = camera.project(transform(pose, points))
                if np.isfinite(pixels).all():
                    cv2.fillConvexPoly(
                        mask, cv2.convexHull(np.rint(pixels).astype(np.int32)), 1
                    )
    return (mask - cv2.erode(mask, np.ones((3, 3), np.uint8))) > 0


def validate(output=None):
    cams = load_cameras()
    path = CACHE / "human-bottle-unscrew/0001.mcap"
    e = read_episode(path)
    data = mj.MjData(model := load_model())
    obs = frames(path, cams)
    transforms = {}
    results = {}
    for name, cam in cams.items():
        t, image = obs[name]
        k = np.argmin(abs(e.t_ns - t))
        data.qpos[:] = urdf_q(e.q[k])
        mj.mj_kinematics(model, data)
        T = np.linalg.inv(cam.world_pose(link_pose(data, cam.parent_link)))
        transforms[name] = T
        edge = finger_outline(cam, data, T)
        edges = cv2.Canny(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 50, 120)
        dist = cv2.distanceTransform(255 - edges, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        results[name] = {
            "frame_ns": t,
            "skew_ns": int(t - e.t_ns[k]),
            "fk_pixels": int(edge.sum()),
            "finger_edge_median_px": float(np.median(dist[edge])),
            "finger_edge_p90_px": float(np.percentile(dist[edge], 90)),
        }
        if output:
            overlay = image.copy()
            overlay[edge] = (0, 230, 255)
            cv2.imwrite(str(output / f"{name}_fk.jpg"), overlay)

    def residual(x):
        return np.concatenate(
            [cams[n].project(transform(transforms[n], x)) - p for n, p in BASE.items()]
        )

    base = least_squares(residual, [0.4, 0, 0.3]).x
    bottle = np.eye(4)
    bottle[:3, 3] = base
    for name, cam in cams.items():
        T = transforms[name] @ bottle
        image = obs[name][1]
        _, mask = cam.render(T)
        _, cap = cam.render(T, parts=(CAP,))
        if name in OUTLINE:
            label = np.zeros(mask.shape, np.uint8)
            cv2.fillPoly(label, [np.array(OUTLINE[name], np.int32)], 1)
            results[name]["bottle_iou"] = float(
                (mask & label).sum() / (mask | label).sum()
            )
        blue = cv2.inRange(
            cv2.cvtColor(image, cv2.COLOR_BGR2HSV), (100, 65, 65), (135, 255, 255)
        )
        _, labels, stats, _ = cv2.connectedComponentsWithStats(blue)
        observed = labels == (1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        results[name].update(
            cap_iou=float((cap & observed).sum() / (cap | observed).sum()),
            cap_pixels=int(cap.sum()),
            blue_pixels=int(observed.sum()),
        )
        if output:
            overlay = image.copy()
            for binary, color in [
                (mask, (0, 255, 0)),
                (cap, (0, 255, 255)),
                (observed, (0, 0, 255)),
            ]:
                contours, _ = cv2.findContours(
                    binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                cv2.drawContours(overlay, contours, -1, color, 1)
            cv2.imwrite(str(output / f"{name}_bottle.jpg"), overlay)
    return {"base_m": base.tolist(), "views": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overlays", type=Path)
    args = parser.parse_args()
    if args.overlays:
        args.overlays.mkdir(exist_ok=True, parents=True)
        cams = load_cameras()
        for s in json.loads((CONFIG / "real_home_seeds.json").read_text())["seeds"]:
            path = CACHE / s["path"]
            obs = frames(path, cams)
            strip = np.hstack(
                [
                    cv2.resize(obs[n][1], (320, 240))
                    for n in (
                        "chest_cam",
                        "waist_cam",
                        "left_wrist_cam",
                        "right_wrist_cam",
                    )
                ]
            )
            cv2.imwrite(
                str(args.overlays / f"{path.parent.name}_{path.stem}.jpg"), strip
            )
    print(json.dumps(validate(args.overlays), indent=2))
