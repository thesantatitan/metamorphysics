#!/usr/bin/env python3
"""Launch the loopback OpenArm Reset Bank Comparison Viewer.

Examples:
    python scripts/reset_bank_viewer.py
    python scripts/reset_bank_viewer.py \
        --bank "GPT-6.2-Sol=configs/reset_bank_init_4096.npz" \
        --bank "DeepSeek-Ultrafast=/path/to/reset_bank_init_4096.npz"
"""

from __future__ import annotations

import sys

from openarm_mmp.webapp.reset_bank_viewer import build_parser, parse_bank_args, serve


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        specs = parse_bank_args(args.bank)
        serve(specs, host=args.host, port=args.port, lib_path=args.sim_lib)
    except KeyboardInterrupt:
        pass
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
