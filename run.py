"""Run the existing SCT-CA command-line programs from a local JSON file."""

import argparse
import json
import os
from pathlib import Path
import subprocess


def commands(config, base):
    """Resolve data paths from the config directory and code paths from this file."""
    root = Path(__file__).resolve().parent
    goal = config["goal"]
    if (
        not isinstance(goal, list)
        or len(goal) != 7
        or any(type(n) is not int or n < 0 for n in goal)
    ):
        raise ValueError("goal must contain seven nonnegative integer cell counts")
    seed = config["seed"]
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")

    def path(key):
        if not isinstance(config[key], str) or not config[key].strip():
            raise ValueError(f"Missing path for {key}")
        return base / config[key]

    def launch(env, script):
        if not isinstance(config[env], str) or not config[env].strip():
            raise ValueError(f"Missing environment name or Python path for {env}")
        if Path(config[env]).is_absolute():
            return [config[env], root / script]
        return [
            os.getenv("CONDA_EXE") or "conda",
            "run",
            "--no-capture-output",
            "-n",
            config[env],
            "python",
            root / script,
        ]

    output = path("output")
    network = launch("train_env", "train_predict.py")
    if config.get("weights") is None:
        network += [
            "--mode",
            "train-predict",
            "--patches",
            path("patches"),
            "--splits",
            path("splits"),
        ]
    else:
        network += ["--mode", "predict", "--weights", path("weights")]
    network += [
        "--features",
        path("features"),
        "--groups",
        path("groups"),
        "--output",
        output / "network",
    ]

    ca = launch("ca_env", "simulate.py")
    ca += [
        "--initial",
        path("initial"),
        "--probability",
        output / "network" / "probability.tif",
        "--goal",
        *map(str, goal),
        "--seed",
        str(seed),
        "--output",
        output / "allocation",
    ]
    if config.get("reference") is not None:
        ca += ["--reference", path("reference")]
    return [list(map(str, cmd)) for cmd in (network, ca)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="Print commands only")
    args = parser.parse_args()
    config_path = args.config.resolve()
    try:
        config = json.loads(config_path.read_text(encoding="utf-8-sig"))
        steps = commands(config, config_path.parent)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    if not args.dry_run:
        for cmd in steps:
            for option in (
                "--patches",
                "--splits",
                "--weights",
                "--features",
                "--groups",
                "--initial",
                "--reference",
            ):
                if option in cmd:
                    source = Path(cmd[cmd.index(option) + 1])
                    if not source.is_file():
                        parser.error(f"Missing input file: {source}")
            target = Path(cmd[cmd.index("--output") + 1])
            if target.exists():
                parser.error(f"Choose a new output directory: {target} already exists")
    for cmd in steps:
        print(subprocess.list2cmdline(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
