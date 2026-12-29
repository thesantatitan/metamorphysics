"""Save the inspection pose and compare an independent recorded quartet to measured-joint FK."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from openarm_mmp.renderer import (
    DEFAULT_VISUAL_PROFILE,
    SEG_BOTTLE,
    SEG_CAP,
    SEG_ROBOT,
    WorkcellRenderer,
)
from openarm_mmp.visual_assets import (
    CAP_CENTER_M,
    POLICY_CAMERAS,
    VisualFK,
    load_asset_bundle,
    pixels_to_rays,
    seated_poses,
)

DEFAULT_RECORDING = Path.home() / "metamorphysics-mmp/data/anvil/human-bottle-unscrew/0001.mcap"


def read_quartet(path, size):
    """First quartet and nearest robot state per image using the same MCAP log clock."""
    from mcap.reader import make_reader
    from mcap_protobuf.decoder import DecoderFactory

    topics = {f"/camera/{name}/image": name for name in POLICY_CAMERAS}
    images, times, states = {}, {}, []
    with path.open("rb") as stream:
        reader = make_reader(stream, decoder_factories=[DecoderFactory()])
        for _, channel, message, data in reader.iter_decoded_messages(
            topics=[*topics, "/robot/state"]
        ):
            if channel.topic == "/robot/state":
                states.append((message.log_time, np.asarray(data.q, dtype=float)))
                if len(images) == 4:
                    break
            else:
                name = topics[channel.topic]
                if name in images:
                    continue
                bgr = cv2.imdecode(np.frombuffer(data.data, np.uint8), cv2.IMREAD_COLOR)
                images[name] = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)[
                    :, :, ::-1
                ].copy()
                times[name] = message.log_time
    if len(images) != 4 or not states:
        raise ValueError("Missing camera or robot state")
    joints, skew = {}, {}
    for name, t in times.items():
        ts, q = min(states, key=lambda row: abs(row[0] - t))
        skew[name] = (ts - t) * 1e-6
        if abs(skew[name]) > 50:
            raise ValueError(f"{name} has no matching robot state within 50 ms")
        q = q.copy()
        # Read-only reprojection. Actuator radians to a single finger's travel
        # using the recovered MIT training split jaw scale.
        q[[7, 15]] = np.clip(q[[7, 15]] * (-0.017494894507811398), 0, 0.05)
        joints[name] = q
    return images, joints, skew


def cap_pixel(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (95, 90, 40), (130, 255, 255))
    n, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    if n == 1 or stats[1:, -1].max() < 20:
        return None
    return centers[1 + stats[1:, -1].argmax()]


def estimate_base(rig, links, centers, *, wrists):
    """Triangulate wrist rays, or intersect fixed rays with the nominal cap plane."""
    base = rig.bundle.bottle_nominal_base_m.copy()
    cap_height = base[2] + CAP_CENTER_M
    matrices, rhs = [], []
    for name in POLICY_CAMERAS:
        if ("wrist" in name) != wrists:
            continue
        if centers[name] is None:
            return None
        pose = rig.camera_pose(name, links[name])
        rays, valid = pixels_to_rays(rig.bundle.cameras[name], centers[name], *rig.policy_size)
        if not valid[0]:
            return None
        direction = pose[:3, :3] @ rays[0]
        project = np.eye(3) - np.outer(direction, direction)
        if wrists:
            matrices.append(project)
            rhs.append(project @ pose[:3, 3])
        else:
            matrices.append(project[:, :2])
            rhs.append(project @ (pose[:3, 3] - [0.0, 0.0, cap_height]))
    A = np.vstack(matrices)
    if np.linalg.cond(A) > 20:
        return None
    solution = np.linalg.lstsq(A, np.concatenate(rhs), rcond=None)[0]
    if wrists:
        base = solution - [0, 0, CAP_CENTER_M]
    else:
        base[:2] = solution
    delta = base - rig.bundle.bottle_nominal_base_m
    if np.linalg.norm(delta[:2]) > 0.30 or abs(delta[2]) > 0.04:
        return None
    return base


def centroid_errors(frames, centers):
    errors = {}
    for k, f in frames.items():
        y, x = np.where(f.cap_mask)
        errors[k] = (
            float(np.linalg.norm([x.mean(), y.mean()] - centers[k]))
            if len(x) and centers[k] is not None
            else None
        )
    return errors


def ssim_map(a, b):
    """Local SSIM on 8-bit luma with an 11-pixel Gaussian window (sigma 1.5)."""

    def blur(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5)

    x, y = blur(a), blur(b)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    luminance = (2 * x * y + c1) / (x * x + y * y + c1)
    contrast = (2 * (blur(a * b) - x * y) + c2) / (blur(a * a + b * b) - x * x - y * y + c2)
    return luminance * contrast


def scores(real, sim, foreground):
    a, b = (cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype("f4") for im in (real, sim))
    mae = cv2.absdiff(real, sim).mean(axis=-1)
    ssim = ssim_map(a, b)

    def hist(im):
        return (
            np.stack([cv2.calcHist([im], [ch], None, [32], [0, 256]) for ch in range(3)]) / a.size
        )

    out = {
        "rgb_mae": mae.mean(),
        "gray_mae": np.abs(a - b).mean(),
        "ssim": ssim.mean(),
        "hist_tv": np.abs(hist(real) - hist(sim)).sum() / 6,
    }
    for part, mask in (("foreground", foreground), ("background", ~foreground)):
        # A close-up can occlude every background pixel. Keep the full-frame
        # observation and mark just this undefined region as missing.
        out[part + "_mae"] = mae[mask].mean() if mask.any() else None
        out[part + "_ssim"] = ssim[mask].mean() if mask.any() else None
    return {key: float(value) if value is not None else None for key, value in out.items()}


def sheet(path, rows):
    """Camera labels and comparison rows never cover scored pixels."""
    strips = []
    for label, images in rows:
        tiles = []
        for name in POLICY_CAMERAS:
            im = images[name]
            tile = cv2.copyMakeBorder(im, 34, 2, 2, 2, cv2.BORDER_CONSTANT, value=(19, 26, 36))
            text = label + "   /   " + name.removesuffix("_cam").replace("_", " ").title()
            cv2.putText(
                tile, text, (11, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (231, 237, 248), 1, cv2.LINE_AA
            )
            tiles.append(tile)
        strips.append(np.hstack(tiles))
    if not cv2.imwrite(str(path), np.vstack(strips)[:, :, ::-1]):
        raise OSError(path)


def verify(output, recording):
    output.mkdir(exist_ok=True, parents=True)
    b = load_asset_bundle()
    fk = VisualFK(b.urdf_path)
    bottle, cap = seated_poses(b.bottle_nominal_base_m)
    with WorkcellRenderer(b, overview=False, visual_profile=DEFAULT_VISUAL_PROFILE) as rig:
        rgb, seg = rig.render_quartet(fk(), bottle, cap, return_seg=True)
        summary = {
            "renderer": rig.ctx.info["GL_RENDERER"],
            "visual_revision": rig.visual_revision,
            "nominal_base_m": b.bottle_nominal_base_m.tolist(),
            "home": {
                k: {"bottle_px": int((v == SEG_BOTTLE).sum()), "cap_px": int((v == SEG_CAP).sum())}
                for k, v in seg.items()
            },
        }
        sheet(output / "photoreal_home_mosaic.png", [("Home", rgb)])
        if recording:
            real, q, skew = read_quartet(recording, rig.policy_size)
            centers = {k: cap_pixel(image) for k, image in real.items()}
            links = {k: fk(v) for k, v in q.items()}
            fixed = estimate_base(rig, links, centers, wrists=False)
            wrist = estimate_base(rig, links, centers, wrists=True)
            summary["registration"] = (
                "wrist" if wrist is not None else ("fixed" if fixed is not None else "nominal")
            )
            if fixed is not None:
                summary["fixed_camera_registered_base_m"] = fixed.tolist()
                bottle, cap = seated_poses(fixed)
                fixed_frames = {
                    k: rig.render(dict(v, bottle=bottle, cap=cap), cameras=[k])[k]
                    for k, v in links.items()
                }
                summary["fixed_only_centroid_error_px"] = centroid_errors(fixed_frames, centers)
            if wrist is not None:
                summary["wrist_registered_base_m"] = wrist.tolist()
                bottle, cap = seated_poses(wrist)
            poses = {k: dict(v, bottle=bottle, cap=cap) for k, v in links.items()}
            summary["recording"] = "/".join(recording.parts[-2:])
            summary["state_minus_image_ms"] = skew
            summary["scores"] = {}
            rows = [("Recorded", real)]
            for label, profile in (("Geometric", None), ("Fitted", DEFAULT_VISUAL_PROFILE)):
                with WorkcellRenderer(b, overview=False, visual_profile=profile) as model:
                    frames = {k: model.render(poses[k], cameras=[k])[k] for k in POLICY_CAMERAS}
                    rows.append((label, {k: v.rgb for k, v in frames.items()}))
                    summary["scores"][label] = {
                        k: scores(real[k], f.rgb, f.segmentation >= SEG_ROBOT)
                        for k, f in frames.items()
                    }
            summary["cap_centroid_error_px"] = centroid_errors(frames, centers)
            sheet(output / "photoreal_comparison.png", rows)
    report = json.dumps(summary, indent=2, allow_nan=False)
    (output / "photoreal_metrics.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("docs/artifacts"))
    parser.add_argument(
        "--mcap", type=Path, default=DEFAULT_RECORDING if DEFAULT_RECORDING.is_file() else None
    )
    args = parser.parse_args()
    verify(args.output, args.mcap)
