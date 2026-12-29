"""Run on the SSH client with aliases anvil and popdesk. No installs or writes on anvil."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

CACHE = Path("/home/devrajput/metamorphysics-mmp/data/anvil")
WORK = CACHE.parents[1] / "work/task3"
DATA = Path("/home/anvil/anvil/data")
ANVIL_PY = "/home/anvil/anvil-newstack/native-2.0.0/.venv/bin/python"


def selection():
    yield "workcell.json", "metadata", False
    yield "actuator-sysid-stationary/0001.mcap", "train", False
    for mode in ("chirp", "friction", "tones"):
        for side in ("left", "right"):
            for j in range(1, 8):
                if mode == "tones" and (side == "left" or j not in (1, 4, 6)):
                    continue
                name = f"{mode}-{side}-j{j}"
                n = {
                    "chirp-left-j7": 2,
                    "chirp-right-j6": 3,
                    "friction-left-j1": 2,
                }.get(name, 1)
                test = mode == "tones" or name in (
                    "friction-left-j4",
                    "friction-right-j3",
                )
                yield (
                    f"actuator-sysid-{name}/{n:04}.mcap",
                    "held_out" if test else "train",
                    True,
                )
    for session, ids in [
        ("human-bottle-unscrew", range(1, 5)),
        ("live-teleop", (5, 17, 21)),
    ]:
        for i in ids:
            yield (
                f"{session}/{i:04}.mcap",
                "bottle" if session.startswith("human") else "teleop",
                False,
            )


# Repack in memory only. Preserve original message bytes, both clocks, sequence and schemas.
EXTRACT = """
import io,sys
from mcap.reader import make_reader
from mcap.writer import Writer
out = io.BytesIO()
writer = Writer(out)
writer.start()
channels = {}
with open(sys.argv[1], 'rb') as f:
    for s,c,m in make_reader(f,validate_crcs=True).iter_messages(
            topics=['/robot/state','/robot/command'],log_time_order=False):
        if c.id not in channels:
            sid=writer.register_schema(s.name,s.encoding,s.data)
            channels[c.id]=writer.register_channel(c.topic,c.message_encoding,sid,c.metadata)
        writer.add_message(channels[c.id],m.log_time,m.data,m.publish_time,m.sequence)
writer.finish()
sys.stdout.buffer.write(out.getvalue())
"""


def fetch():
    for name, _, filtered in selection():
        src = (
            DATA / name
            if name.endswith(".mcap")
            else Path("/home/anvil/.anvil/workcell.json")
        )
        dst = CACHE / name
        if (
            subprocess.run(
                ["ssh", "popdesk", f"mkdir -p {dst.parent} && test -s {dst}"],
                check=False,
            ).returncode
            == 0
        ):
            continue
        print(name, flush=True)
        if filtered:
            data = subprocess.check_output(
                ["ssh", "anvil", f"{ANVIL_PY} -B - {src}"], input=EXTRACT.encode()
            )
            subprocess.run(
                ["ssh", "popdesk", f"cat > {dst}.partial"], input=data, check=True
            )
        else:
            subprocess.run(
                ["scp", "-3", f"anvil:{src}", f"popdesk:{dst}.partial"], check=True
            )
        subprocess.run(["ssh", "popdesk", f"mv {dst}.partial {dst}"], check=True)


def manifest():
    from mcap.reader import make_reader

    files = []
    for name, split, filtered in selection():
        p = CACHE / name
        with p.open("rb") as f:
            item = {
                "path": name,
                "split": split,
                "robot_only": filtered,
                "size_bytes": p.stat().st_size,
                "sha256": hashlib.file_digest(f, "sha256").hexdigest(),
            }
            if p.suffix == ".mcap":
                f.seek(0)
                s = make_reader(f).get_summary()
                stats = s.statistics
                item.update(
                    start_log_ns=stats.message_start_time,
                    end_log_ns=stats.message_end_time,
                    duration_ns=stats.message_end_time - stats.message_start_time,
                    topics={
                        c.topic: stats.channel_message_counts[c.id]
                        for c in s.channels.values()
                    },
                )
                if item["topics"]["/robot/state"] != item["topics"]["/robot/command"]:
                    raise ValueError(name)
            files.append(item)
    print(
        json.dumps(
            {
                "provenance": "anvil2_sysid",
                "source": str(DATA),
                "workcell_source": "/home/anvil/.anvil/workcell.json",
                "cache": str(CACHE),
                "files": files,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        action="store_true",
        help="On popdesk, print the manifest of the existing cache",
    )
    args = parser.parse_args()
    if args.manifest:
        manifest()
    else:
        fetch()
        result = subprocess.check_output(
            ["ssh", "popdesk", f"{WORK}/.venv/bin/python - --manifest"],
            input=Path(__file__).read_bytes(),
        )
        dest = Path("configs/anvil_data_manifest.json")
        if dest.exists() and json.loads(dest.read_bytes()) != json.loads(result):
            raise ValueError(
                "cache differs from pinned manifest, inspect --manifest on popdesk"
            )
        dest.write_bytes(result)
