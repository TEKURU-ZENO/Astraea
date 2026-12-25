"""Module entrypoint for `python -m astraea`."""

import sys

from astraea.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
