import argparse
import json
from pathlib import Path

from .replay import replay_episode


def main():
    parser = argparse.ArgumentParser(description="Replay a successful measured dot trajectory with its articulated native hand.")
    parser.add_argument("--run", type=Path, required=True, help="Stage 1 conversion directory")
    parser.add_argument("--episode", type=Path, required=True, help="Continuous Stage 5 handoff NPZ")
    parser.add_argument("--config", type=Path, required=True, help="JSON configuration for the prepared native scene")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    config["prepared"] = str((args.config.parent / config["prepared"]).resolve())
    print(json.dumps(replay_episode(args.run, args.episode, config), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
