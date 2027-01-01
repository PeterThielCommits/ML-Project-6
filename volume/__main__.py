"""Run with python -m volume."""

import argparse
from pathlib import Path

from .audit import audit, infer
from .study import study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("study")
    run.add_argument("--manifest", type=Path)
    run.add_argument("--steps", type=int, default=200)
    run.add_argument("--size", type=int, default=32)
    run.add_argument("--width", type=int, default=8)
    run.add_argument("--seed", type=int, default=17)
    run.add_argument("--out", type=Path, required=True)
    predict = commands.add_parser("infer")
    for key in ("checkpoint", "image", "out"):
        predict.add_argument("--" + key, type=Path, required=True)
    args = vars(parser.parse_args())
    if args.pop("command") == "infer":
        infer(**args)
    else:
        _, test = study(**args)
        audit(args["out"], test)


if __name__ == "__main__":
    main()
