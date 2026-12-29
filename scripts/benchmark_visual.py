"""Time complete moving-pose RGB and RGB-D+IDs quartets, including fitted ISP and readback.

On popdesk run with flock -w 300 /tmp/mmp_gpu_bench.lock python scripts/benchmark_visual.py
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from openarm_mmp.renderer import DEFAULT_VISUAL_PROFILE, WorkcellRenderer
from openarm_mmp.visual_assets import HOME, VisualFK, load_asset_bundle, seated_poses


def trajectory(bundle):
    fk = VisualFK(bundle.urdf_path)
    path = []
    for phase in np.linspace(0, 2 * np.pi, 60, endpoint=False):
        q = HOME.copy()
        q[[0, 8]] += 0.2 * np.sin(phase)
        q[[7, 15]] -= 0.015 * (1 - np.cos(phase))
        bottle, cap = seated_poses(bundle.bottle_nominal_base_m + [0.01 * np.sin(phase), 0, 0])
        path.append((fk(q), bottle, cap))
    return path


def measure(rig, path, aux, count):
    for pose in path[:10]:
        rig.render_quartet(*pose, aux, aux)
    with rig.ctx:
        rig.ctx.finish()
    start = time.perf_counter()
    stamps = [start]
    for i in range(count):
        rig.render_quartet(*path[i % len(path)], aux, aux)
        stamps.append(time.perf_counter())
    # render_quartet synchronizes by returning host arrays. Include any final GL work.
    with rig.ctx:
        rig.ctx.finish()
        stop = time.perf_counter()
        if (err := rig.ctx.error) != "GL_NO_ERROR":
            raise RuntimeError(err)
    times = np.diff(stamps) * 1e3
    return {
        "quartets_s": count / (stop - start),
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
    }


def benchmark(iterations=240):
    bundle = load_asset_bundle()
    path = trajectory(bundle)
    result = {
        "iterations": iterations,
        "samples": 4,
        "profile_sha256": hashlib.sha256(DEFAULT_VISUAL_PROFILE.read_bytes()).hexdigest(),
    }
    for size in ((320, 240), (640, 480)):
        key = f"{size[0]}x{size[1]}"
        result[key] = {}
        for label, profile in (("fitted", DEFAULT_VISUAL_PROFILE), ("geometric", None)):
            with WorkcellRenderer(
                bundle, policy_size=size, overview=False, visual_profile=profile
            ) as rig:
                result.update(
                    renderer=rig.ctx.info["GL_RENDERER"],
                    version=rig.ctx.info["GL_VERSION"],
                    backend="EGL" if sys.platform.startswith("linux") else "OpenGL",
                )
                home = rig.render_quartet(*path[0])
                moved = rig.render_quartet(*path[15])
                if any(img.std() < 10 or np.array_equal(img, moved[k]) for k, img in home.items()):
                    raise RuntimeError("Empty or stale camera frame")
                result[key][label] = {
                    "face_pixels": rig.policy_face_pixels,
                    "rgb": measure(rig, path, False, iterations),
                    "rgb_depth_seg": measure(rig, path, True, iterations),
                }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=240)
    parser.add_argument("--output", type=Path, default=Path(".artifacts/visual_bench.json"))
    args = parser.parse_args()
    report = json.dumps(benchmark(args.iterations), indent=2)
    print(report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report + "\n")
