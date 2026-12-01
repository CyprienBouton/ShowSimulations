"""Export the k-space trajectory of a .seq / .pkl file to a standalone interactive HTML page.

No server needed: open the HTML file in any browser.

    python plot_traj.py FILE [-o out.html] [--plane kx-ky] [--color time|readout|sample|none]
                             [--readouts FIRST LAST] [--max-points N] [--3d] [--kt]
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from showsim import figures  # noqa: E402
from showsim.loaders import read_trajectory  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file")
    p.add_argument("-o", "--output", help="output .html (default: next to the input file)")
    p.add_argument("--plane", default="kx-ky", choices=list(figures.PLANES))
    p.add_argument("--color", default="time", choices=list(figures.COLOR_BY))
    p.add_argument("--readouts", nargs=2, type=int, metavar=("FIRST", "LAST"))
    p.add_argument("--max-points", type=int, default=200_000)
    p.add_argument("--3d", dest="three_d", action="store_true", help="3D scatter instead of a 2D projection")
    p.add_argument("--kt", action="store_true", help="k(t) plot instead of a 2D projection")
    p.add_argument("--no-full", action="store_true", help="do not overlay the gradient trajectory")
    args = p.parse_args()

    traj = read_trajectory(args.file)
    print(f"{traj.name} ({traj.kind}): " + ", ".join(f"{k}={v}" for k, v in traj.info.items()))
    rr = tuple(args.readouts) if args.readouts else None
    if args.three_d:
        fig = figures.kspace_3d(traj, args.color, rr, min(args.max_points, 100_000))
        suffix = "_kspace3d"
    elif args.kt:
        fig = figures.kspace_vs_time(traj, rr, args.max_points, show_full=not args.no_full)
        suffix = "_kt"
    else:
        fig = figures.kspace_2d(traj, args.plane, args.color, rr, args.max_points, show_full=not args.no_full)
        suffix = f"_kspace_{args.plane}"

    out = args.output or os.path.splitext(traj.path)[0] + suffix + ".html"
    fig.write_html(out, include_plotlyjs="cdn")
    print(f"Written {out}")


if __name__ == "__main__":
    main()
