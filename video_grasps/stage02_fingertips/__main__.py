import argparse
from pathlib import Path

from ..files import save_npz
from .pads import fingertip_trajectory


def main():
    parser = argparse.ArgumentParser(description="Extract object-local fingertip centers and directions from a retargeted clip.")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    save_npz(args.output, fingertip_trajectory(args.run))


if __name__ == "__main__":
    main()
