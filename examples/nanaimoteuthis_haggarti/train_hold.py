"""Convenience entry point for the original fin swimmer Hold experiments."""

import sys

from examples.shared.train_marine import FIN
from examples.shared.train_marine import main as train_marine
from examples.shared.train_marine import train as train


def main() -> None:
    train_marine([FIN, "--behavior", "hold", *sys.argv[1:]])


if __name__ == "__main__":
    main()
