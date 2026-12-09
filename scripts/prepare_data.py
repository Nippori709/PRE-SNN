from __future__ import annotations

import argparse

from presnn.data import prepare_manysig


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert ManySig.pkl into mmap-friendly float32 blocks")
    parser.add_argument("--input", default="ManySig.pkl")
    parser.add_argument("--output", default="data")
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--equalized", type=int, nargs="*")
    parser.add_argument("--max-per-block", type=int)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    path = prepare_manysig(args.input, args.output, length=args.length, equalized=args.equalized,
                           max_per_block=args.max_per_block, force=args.force)
    print(path)


if __name__ == "__main__": main()
