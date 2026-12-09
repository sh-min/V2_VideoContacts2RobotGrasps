import argparse
from pathlib import Path

from .tabletop import prepare_tabletop


def main():
    parser = argparse.ArgumentParser(description="Prepare the tabletop scene shared by dot lift and native hand replay.")
    parser.add_argument("--run", type=Path, required=True, help="Stage 1 conversion directory")
    parser.add_argument("--output", type=Path, required=True, help="Directory for the generated scene.xml")
    parser.add_argument("--object-mass-kg", type=float, required=True)
    parser.add_argument("--object-friction", nargs=3, type=float, required=True, metavar=("SLIDE", "TORSION", "ROLL"))
    parser.add_argument("--support-friction", nargs=3, type=float, required=True, metavar=("SLIDE", "TORSION", "ROLL"))
    parser.add_argument("--table-z-m", type=float, required=True)
    parser.add_argument("--timestep-s", type=float, required=True)
    print(prepare_tabletop(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
