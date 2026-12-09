import argparse
from pathlib import Path

from ..files import save_npz
from .targets import surface_targets


def main():
    parser = argparse.ArgumentParser(description="Extract finger-assigned robot-video contacts on the object mesh.")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--dots", type=Path, required=True)
    parser.add_argument("--frame", type=int, required=True, help="Original video frame ID")
    parser.add_argument("--pad-neighborhood-mm", type=float, required=True, help="Search radius around a native fingertip")
    parser.add_argument("--max-gap-mm", type=float, default=2.)
    parser.add_argument("--max-penetration-mm", type=float, default=1.)
    parser.add_argument("--fingers", nargs="+", help="Active native finger names in the desired slot order")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fields = surface_targets(args.run, args.dots, args.frame, pad_neighborhood_m=args.pad_neighborhood_mm / 1000.,
                            max_gap_m=args.max_gap_mm / 1000., penetration_m=args.max_penetration_mm / 1000.,
                            fingers=args.fingers)
    save_npz(args.output, fields)


if __name__ == "__main__":
    main()
