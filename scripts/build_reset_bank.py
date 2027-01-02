#!/usr/bin/env python3
"""Build, physics-validate, and visually audit the OpenArm v1 + GL45 reset bank."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from openarm_mmp.reset_bank import FAMILIES, INIT_SUBSTAGES, ResetBank, ResetBankConfig, build_reset_bank


def render_preview(bank: ResetBank, output_png: Path, samples_per_family: int = 4) -> None:
    """Render an overview + waist_cam contact sheet of samples from each reset family."""
    import cv2
    from openarm_mmp.renderer import OVERVIEW, WorkcellRenderer
    from openarm_mmp.visual_assets import VisualFK, load_asset_bundle
    from openarm_mmp.webapp.sim_session import mesh_pose

    bundle = load_asset_bundle()
    fk = VisualFK(bundle.urdf_path)
    rig = WorkcellRenderer(bundle)
    try:
        rows = []
        for fid, name in enumerate(FAMILIES):
            idxs = bank.family_indices(fid)
            if len(idxs) == 0:
                continue
            # Pick representative samples covering substages / trajectory / unscrew progress
            if name == "init" and samples_per_family >= 3:
                chosen_list = []
                for sid in range(len(INIT_SUBSTAGES)):
                    sub = idxs[bank.substage_id[idxs] == sid]
                    if len(sub):
                        chosen_list.append(int(sub[0]))
                # Fill remaining slots from distinct substages
                for sid in range(len(INIT_SUBSTAGES)):
                    if len(chosen_list) >= samples_per_family:
                        break
                    sub = idxs[bank.substage_id[idxs] == sid]
                    if len(sub) > 1:
                        chosen_list.append(int(sub[len(sub) // 2]))
                chosen = np.array(chosen_list[:samples_per_family], dtype=np.int64)
            elif name == "grasped":
                order = idxs[np.argsort(bank.traj_s_right[idxs])]
                chosen = order[np.linspace(0, len(order) - 1, min(samples_per_family, len(order)), dtype=int)]
            elif name == "unscrew-progress":
                order = idxs[np.argsort(bank.cap_unscrew_progress[idxs])]
                k = min(samples_per_family, len(order))
                bins = np.array_split(order, k)
                chosen_list = []
                for b_idx, b in enumerate(bins):
                    want_hold = (b_idx % 2) == 1
                    match = b[bank.left_holding[b] == want_hold]
                    chosen_list.append(int(match[len(match) // 2] if len(match) else b[len(b) // 2]))
                chosen = np.array(chosen_list, dtype=np.int64)
            else:
                chosen = idxs[np.linspace(0, len(idxs) - 1, min(samples_per_family, len(idxs)), dtype=int)]
            tiles = []
            for idx in chosen:
                q16 = bank.arm_joint_and_gripper_positions[idx]
                static = np.eye(4)
                static[2, 3] = 0.2979482316023998 - bundle.table_top_z_m
                poses = dict(
                    fk(q16),
                    static=static,
                    bottle=mesh_pose(bank.bottle_pose[idx], glass=True),
                    cap=mesh_pose(bank.cap_pose[idx]),
                )
                imgs = rig.render_rgb(poses)
                # Resize overview to 320x240 and stack side-by-side with waist_cam (320x240)
                ov = cv2.resize(imgs[OVERVIEW], (320, 240), interpolation=cv2.INTER_AREA)
                waist = imgs["waist_cam"]
                tile = np.hstack([ov, waist])
                prog = float(bank.cap_unscrew_progress[idx])
                lh = "L:hold" if bank.left_holding[idx] else "L:free"
                rh = "R:hold" if bank.right_holding[idx] else "R:free"
                label = f"{name} #{idx} u={prog:.2f} {rh} {lh}"
                cv2.rectangle(tile, (0, 0), (640, 22), (20, 20, 20), -1)
                cv2.putText(
                    tile,
                    label,
                    (8, 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (240, 240, 240),
                    1,
                    cv2.LINE_AA,
                )
                tiles.append(tile)
            rows.append(np.hstack(tiles))
        width = max(row.shape[1] for row in rows)
        sheet = np.vstack(
            [cv2.copyMakeBorder(row, 0, 0, 0, width - row.shape[1], cv2.BORDER_CONSTANT) for row in rows]
        )
        output_png.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output_png), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR)):
            raise OSError(f"Failed to write reset bank preview to {output_png}")
    finally:
        rig.close()


def audit_stock_bullet4(bank: ResetBank, per_family: int = 8) -> dict:
    """Spot-check a stratified subset in Stock Bullet 4 (all 1,075 convex policy hulls + self-collision)."""
    from openarm_mmp.stock_env import StockEnv

    chosen = []
    for fid in range(len(FAMILIES)):
        idxs = bank.family_indices(fid)
        if len(idxs):
            pick = idxs[np.linspace(0, len(idxs) - 1, min(per_family, len(idxs)), dtype=int)]
            chosen.extend(pick.tolist())
    n = len(chosen)
    idx = np.asarray(chosen, dtype=np.int64)
    env = StockEnv(num_envs=n, device=0, mode="screw_joint", dt=1 / 240, kp=80.0, kd=5.0)
    # Match FastSim MIT finger stiffness (400 N/m) while keeping arm kp=80
    env.kp = np.array([80.0] * 7 + [400.0] + [80.0] * 7 + [400.0], dtype=np.float32)
    env.kd = np.array([4.0] * 7 + [5.0] + [4.0] * 7 + [5.0], dtype=np.float32)
    env.robot.set("q", bank.q[idx])
    env.robot.set("qd", np.zeros((n, 18), dtype=np.float32))
    # Stock floating screw base_q layout: [x, y, z, qx, qy, qz, qw, angle, lift]
    bp = bank.bottle_pose[idx]
    screw_q = np.zeros((n, 9), dtype=np.float32)
    screw_q[:, :7] = bp
    screw_q[:, 7] = bank.thread[idx, 0]
    screw_q[:, 8] = bank.thread[idx, 0] * (0.004 / (2 * np.pi))
    env.world.set_robot_array(env.screw, "q", screw_q)
    env.world.set_robot_array(env.screw, "qd", np.zeros((n, 8), dtype=np.float32))
    env.coupling.sync()
    env._states = env.world.get_body_states()
    # Step 12 frames (50 ms) holding the bank targets and measure overlaps & force stops
    action = bank.target[idx] - env.home[None, :]
    for _ in range(12):
        info = env.step(action)
    pen = info["max_penetration_m"]
    stop = info["force_stop_triggered"]
    return {
        "checked": n,
        "per_family": per_family,
        "max_penetration_mm": float(np.max(pen) * 1000.0),
        "p95_penetration_mm": float(np.percentile(pen, 95) * 1000.0),
        "force_stops": int(np.sum(stop)),
        "right_loaded_on_holding": float(
            np.mean(info["right_loaded_grasp"][bank.right_holding[idx]])
            if bank.right_holding[idx].any()
            else 1.0
        ),
        "left_loaded_on_holding": float(
            np.mean(info["left_loaded_grasp"][bank.left_holding[idx]])
            if bank.left_holding[idx].any()
            else 1.0
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("configs/reset_bank.npz"))
    parser.add_argument("--summary-json", type=Path, default=Path("docs/artifacts/reset_bank_summary.json"))
    parser.add_argument("--preview-png", type=Path, default=Path("docs/artifacts/reset_bank_preview.png"))
    parser.add_argument("--init-count", type=int, default=1024)
    parser.add_argument(
        "--init-substages", nargs="+", choices=INIT_SUBSTAGES, default=INIT_SUBSTAGES,
        help="init substages to sample in balanced quotas (default: all three)",
    )
    parser.add_argument("--grasped-count", type=int, default=1024)
    parser.add_argument("--unscrew-count", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--sim-lib", type=Path, help="path to the FastSim shared library")
    parser.add_argument("--no-preview", action="store_true")
    parser.add_argument("--stock-audit", type=int, default=8, help="samples per family to audit in Stock Bullet 4 (0 disables)")
    args = parser.parse_args()

    cfg = ResetBankConfig(
        init_count=args.init_count,
        grasped_count=args.grasped_count,
        unscrew_count=args.unscrew_count,
        seed=args.seed,
        init_substages=tuple(args.init_substages),
    )
    t0 = time.perf_counter()
    bank = build_reset_bank(cfg, lib_path=args.sim_lib, verbose=True)
    elapsed_s = time.perf_counter() - t0
    bank.save(args.output)

    report = {
        "output_path": str(args.output),
        "size_bytes": args.output.stat().st_size,
        "build_time_s": round(elapsed_s, 3),
        "config": bank.metadata["config"],
        "summary": bank.summary(),
        "generation_stats": bank.metadata["generation_stats"],
    }

    if args.stock_audit > 0:
        report["stock_bullet4_audit"] = audit_stock_bullet4(bank, per_family=args.stock_audit)

    if not args.no_preview:
        render_preview(bank, args.preview_png, samples_per_family=4)
        report["preview_png"] = str(args.preview_png)

    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
