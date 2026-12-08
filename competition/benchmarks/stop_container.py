# SPDX-License-Identifier: MIT
# ruff: noqa: T201
"""Stop and remove a pack container while keeping the Git snapshots."""

import argparse

from runner import docker, worker_container


def stop(name):
    container = worker_container(name)
    if container:
        docker(["rm", "-f", container], check=True, capture_output=True)
        return True
    return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_name")
    args = parser.parse_args()
    print("Container removed." if stop(args.run_name) else "Container already absent.")
