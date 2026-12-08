"""Module entrypoint for `python -m stemtrace`."""

from __future__ import annotations

import sys

from stemtrace.cli import main

if __name__ == '__main__':
    sys.exit(main())
