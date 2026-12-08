# SPDX-License-Identifier: MIT
"""Call a model with the two evaluation inputs."""

import argparse
import sys
from pathlib import Path


def run(predict):
    if len(sys.argv) == 1:
        from harness import main  # noqa: PLC0415

        main()
        return
    parser = argparse.ArgumentParser()
    for name in ("train", "input", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    predict(args.train, args.input).to_csv(args.output, index=False)
