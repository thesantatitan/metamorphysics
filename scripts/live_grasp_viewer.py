#!/usr/bin/env python3
"""Launch the loopback live GL45 grasp policy viewer.

The trained PPO policy runs continuously on FastSim Stage 2 MIT while the
bottle can be dragged anywhere on the reachable table pad.

Example:
    python scripts/live_grasp_viewer.py \
        --run-dir ~/metamorphysics-mmp/work/ppo-gl45/outputs/gl45-binary-100k-s17
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from openarm_mmp.webapp.live_grasp_viewer import build_parser, serve  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        serve(
            args.run_dir,
            bank_npz=args.bank_npz,
            sim_lib=args.sim_lib,
            host=args.host,
            port=args.port,
        )
    except KeyboardInterrupt:
        pass
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
