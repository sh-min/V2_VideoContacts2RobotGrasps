import argparse
from pathlib import Path
import sys

from ..files import save_npz
from .scan import write_scan
from .targets import surface_targets


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    scan = argv[:1] == ['scan']
    parser = argparse.ArgumentParser(description="Extract measured contacts for one frame, or use 'scan' to find an eligible frame.")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--dots", type=Path, required=True)
    if scan:
        parser.add_argument("--preferred-frame", type=int, required=True, help="Search nearest to this original frame ID first")
        parser.add_argument("--report", type=Path, required=True, help="New JSON scan report; written even if no frame qualifies")
    else:
        parser.add_argument("--frame", type=int, required=True, help="Original video frame ID")
    parser.add_argument("--pad-neighborhood-mm", type=float, required=True, help="Search radius around a native fingertip")
    parser.add_argument("--max-gap-mm", type=float, default=2.)
    parser.add_argument("--max-penetration-mm", type=float, default=1.)
    parser.add_argument("--fingers", nargs="+", help="Active native finger names in the desired slot order")
    parser.add_argument("--output", type=Path, required=not scan, help="New NPZ file containing verified targets")
    args = parser.parse_args(argv[1:] if scan else argv)
    options = dict(pad_neighborhood_m=args.pad_neighborhood_mm / 1000., max_gap_m=args.max_gap_mm / 1000.,
                   penetration_m=args.max_penetration_mm / 1000., fingers=args.fingers)
    if scan:
        report = write_scan(args.run, args.dots, args.preferred_frame, args.report, args.output, **options)
        print(args.report.resolve())
        if report['selected_frame'] is None:
            print("No frame has an eligible surface witness for every selected finger.")
            return 3
        print(f"Selected source frame {report['selected_frame']} (preferred {args.preferred_frame})")
    else:
        save_npz(args.output, surface_targets(args.run, args.dots, args.frame, **options))
    return 0


if __name__ == "__main__":
    sys.exit(main())
