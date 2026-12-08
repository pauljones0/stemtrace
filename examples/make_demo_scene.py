"""Regenerate examples/steep_cliff_wui_demo.npz deterministically."""

from __future__ import annotations

import argparse
from pathlib import Path

from stemtrace.demo import DEMO_SCENE_NAME, DEMO_SEED, write_demo_npz


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=DEMO_SEED)
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().with_name(DEMO_SCENE_NAME))
    args = parser.parse_args()
    path = write_demo_npz(args.out, seed=args.seed)
    print(f'Wrote {path}: {path.stat().st_size:,} bytes (seed {args.seed})')


if __name__ == '__main__':
    main()
