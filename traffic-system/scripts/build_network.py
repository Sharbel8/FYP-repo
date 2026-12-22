"""
Rebuild simulation/network/intersection.net.xml from the node and edge files.

Only needed if you change intersection.nod.xml / intersection.edg.xml.
(You can also open intersection.net.xml in NetEdit to view or edit it visually.)
"""

from __future__ import annotations

import subprocess

import _bootstrap  # noqa: F401

from config import get_settings


def main() -> int:
    import sumolib

    net_dir = get_settings().simulation.path("simulation/network")
    cmd = [
        sumolib.checkBinary("netconvert"),
        "-n", str(net_dir / "intersection.nod.xml"),
        "-e", str(net_dir / "intersection.edg.xml"),
        "-o", str(net_dir / "intersection.net.xml"),
        "--tls.layout", "opposites",
        "--tls.left-green.time", "0",
        "--no-turnarounds", "true",
    ]
    subprocess.run(cmd, check=True)
    print("Built", net_dir / "intersection.net.xml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
