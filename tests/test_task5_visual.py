"""Run with the visual extra and OPENARM_ASSETS. See the report for the locked GPU gate."""

import json
import os
import signal
import socket
import subprocess
import sys
import time
from itertools import combinations
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("moderngl")
from openarm_mmp.renderer import SEG_BOTTLE, SEG_CAP, WorkcellRenderer
from openarm_mmp.visual_assets import (
    HOME,
    POLICY_CAMERAS,
    VisualFK,
    load_asset_bundle,
    pixel_rays,
    seated_poses,
)


@pytest.fixture(scope="module")
def bundle():
    root = Path(os.environ.get("OPENARM_ASSETS", Path.home() / "metamorphysics-assets"))
    if not root.is_dir() and "OPENARM_ASSETS" not in os.environ:
        pytest.skip("OpenArm visual assets not installed")
    return load_asset_bundle(root)


@pytest.fixture(scope="module")
def scene(bundle):
    return VisualFK(bundle.urdf_path)(), *seated_poses(bundle.bottle_nominal_base_m)


def test_lens_inverse(bundle):
    for name, camera in bundle.cameras.items():
        rays, valid = pixel_rays(camera, 320, 240)
        np.testing.assert_allclose(np.linalg.norm(rays[valid], axis=1), 1, atol=1e-6)
        assert valid.mean() > 0.98
        K = camera.scaled_K(320, 240)
        y, x = np.where(valid)
        ideal = np.column_stack([x, y, np.ones_like(x)]) @ np.linalg.inv(K).T
        ideal /= np.linalg.norm(ideal, axis=1)[:, None]
        assert np.linalg.norm(ideal - rays[valid], axis=1).max() > 0.01
        if "wrist" in name:
            assert camera.distortion_model == "equidistant"
            assert rays[valid, 2].min() < 0
        else:
            assert camera.distortion_model == "plumb_bob"


@pytest.mark.parametrize("size", [(320, 240), (640, 480)])
def test_quartet(bundle, scene, size):
    w, h = size
    links, bottle, cap = scene
    with WorkcellRenderer(bundle, policy_size=size) as rig:
        rgb, depth, seg = rig.render_quartet(*scene, True, True)
        assert tuple(rgb) == tuple(depth) == tuple(seg) == POLICY_CAMERAS
        for a, b in combinations(rgb.values(), 2):
            assert cv2.absdiff(a, b).mean() > 15
        only = rig.render_quartet(*scene)
        for name in POLICY_CAMERAS:
            assert rig._views[name].multisample.samples == 4
            assert rgb[name].shape == (h, w, 3) and rgb[name].dtype == np.uint8
            assert rgb[name].std() > 20
            # Repeating even the RGB-only path on NVIDIA at native resolution
            # can move a few MSAA edge samples by one 8-bit code value.
            difference = cv2.absdiff(rgb[name], only[name])
            assert difference.max() <= 1 and difference.mean() < 1e-4
            z, s = depth[name], seg[name]
            assert z.dtype == np.float32 and z.shape == (h, w) and np.isfinite(z).all()
            assert s.dtype == np.uint8 and s.shape == (h, w) and s.max() <= 4
            assert (z[s == 0] == 0).all()
            assert (s == SEG_BOTTLE).sum() > 50
            mask = s == SEG_CAP
            assert mask.sum() > 20
            colors = rgb[name][mask].astype(float)
            assert (colors[:, 2] > colors[:, 0] + 15).mean() > 0.8
            # Independent of the renderer's range conversion. Reproject optical
            # depth back into the known 54 mm by 25 mm cap envelope.
            rays, _ = pixel_rays(bundle.cameras[name], w, h)
            pts = rays[mask] * (z[mask] / rays[mask, 2])[:, None]
            T = rig.camera_pose(name, links)
            local = pts @ T[:3, :3].T + T[:3, 3] - cap[:3, 3]
            radius = np.linalg.norm(local[:, :2], axis=1)
            assert radius.max() < 0.029 and np.abs(local[:, 2]).max() < 0.0145
            assert np.percentile(radius, 90) > 0.024
        overview = rig.render({**links, "bottle": bottle, "cap": cap}, cameras=["overview"])[
            "overview"
        ]
        assert overview.rgb.shape == (480, 640, 3)
        assert overview.cap_mask.sum() > 100
        with rig.ctx:
            assert rig.ctx.error == "GL_NO_ERROR"


def test_poses_and_sensor_independence(bundle, scene):
    links, bottle, cap = scene
    with WorkcellRenderer(bundle, overview=False) as rig:
        frames = rig.render({**links, "bottle": bottle, "cap": cap})
        moved = cap.copy()
        moved[2, 3] += 0.08
        q = HOME.copy()
        q[0] += 0.2
        rgb, seg = rig.render_quartet(VisualFK(bundle.urdf_path)(q), bottle, moved, return_seg=True)
        assert cv2.absdiff(rgb["left_wrist_cam"], frames["left_wrist_cam"].rgb).mean() > 5
        assert not (frames["waist_cam"].cap_mask & (seg["waist_cam"] == SEG_CAP)).any()
    with WorkcellRenderer(bundle, visual_profile=None, overview=False) as geometric:
        other = geometric.render({**links, "bottle": bottle, "cap": cap})
        for k, f in frames.items():
            assert np.isfinite(f.range_m).all() and (f.range_m >= 0).all()
            assert cv2.absdiff(f.rgb, other[k].rgb).mean() > 5
            np.testing.assert_array_equal(f.segmentation, other[k].segmentation)
            np.testing.assert_allclose(f.depth_m, other[k].depth_m, atol=1e-6)


@pytest.mark.skipif(
    not os.getenv("OPENARM_TEST_A6000"), reason="Enable under benchmark flock on popdesk"
)
@pytest.mark.parametrize("size", [(320, 240), (640, 480)])
def test_a6000_quartets_per_second(bundle, scene, size):
    fk = VisualFK(bundle.urdf_path)
    poses = []
    for delta in np.linspace(-0.1, 0.1, 60):
        q = HOME.copy()
        q[0] = delta
        poses.append((fk(q), *scene[1:]))
    with WorkcellRenderer(bundle, overview=False, policy_size=size) as rig:
        assert "NVIDIA" in rig.ctx.info["GL_VENDOR"]
        assert "RTX A6000" in rig.ctx.info["GL_RENDERER"]
        for p in poses[:10]:
            rig.render_quartet(*p)
        start = time.perf_counter()
        for p in poses * 3:
            rig.render_quartet(*p)
        assert 180 / (time.perf_counter() - start) >= 100


def test_loopback_viewer(bundle, tmp_path):
    pytest.importorskip("imageio_ffmpeg")
    process = subprocess.Popen(
        [sys.executable, "-m", "openarm_mmp.webapp.server", "--port", "0"],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        url = process.stdout.readline().strip()
        assert url.startswith("http://127.0.0.1:")

        def read(path, body=None):
            data = json.dumps(body).encode() if body is not None else None
            req = Request(url + path, data, headers={"Content-Type": "application/json"})
            with urlopen(req, timeout=30) as response:
                return response.read()

        assert b"OpenArm" in read("/")
        assert b"createImageBitmap" in read("/app.js")
        assert b"#feeds" in read("/styles.css")
        before = read("/frame")
        assert before != read("/bottle", {"x_mm": 30, "y_mm": -20})
        read("/record", {})
        assert before != read("/step", {"arm": 7, "jaw": 20})
        photo = cv2.imdecode(np.frombuffer(read("/png/left_wrist_cam"), np.uint8), cv2.IMREAD_COLOR)
        assert photo.shape == (240, 320, 3)
        assert json.loads(read("/status"))["tick"] == 1
        movie = tmp_path / "clip.mp4"
        movie.write_bytes(read("/stop", {}))
        video = cv2.VideoCapture(str(movie))
        try:
            assert int(video.get(cv2.CAP_PROP_FRAME_COUNT)) == 2
            assert video.read()[1].shape == (480, 1280, 3)
        finally:
            video.release()
        for backend in os.getenv("OPENARM_TEST_BACKENDS", "pose").split(","):
            read("/backend", {"backend": backend})
            read("/step", {"arm": 0, "jaw": 50})
            status = json.loads(read("/status"))
            assert status["backend"] == backend and status["tick"] == 1
    finally:
        process.send_signal(signal.SIGINT)
        process.wait(timeout=15)
    assert process.returncode == 0
    with socket.socket() as sock:
        assert sock.connect_ex(("127.0.0.1", int(url.rsplit(":", 1)[1]))) != 0


@pytest.mark.skipif(not os.getenv("OPENARM_TEST_PATHTRACER"), reason="Requires CUDA TinyPathTracer")
def test_offline_cuda(scene):
    from openarm_mmp.renderer import render_pathtracer_still

    rgb = render_pathtracer_still(*scene, size=(320, 240), samples=8)
    assert rgb.shape == (240, 320, 3) and rgb.dtype == np.uint8
    assert rgb.std() > 20
    r, g, b = rgb.astype(int).transpose(2, 0, 1)
    assert ((b > r + 50) & (b > g + 50)).sum() > 25
