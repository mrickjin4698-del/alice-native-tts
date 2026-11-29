"""Regenerate the native Cantonese lexicon from the BSD-licensed ToJyutping 3.2.0 data."""

import argparse
from pathlib import Path

from ToJyutping.Trie import root


def entries(node, prefix=""):
    if node.v:
        yield prefix, node.v[0].jyutping
    for character, child in sorted(node.items()):
        yield from entries(child, prefix + character)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("w", encoding="utf-8", newline="\n") as output:
        for word, reading in entries(root):
            output.write(f"{word}\t{reading}\n")


if __name__ == "__main__":
    main()
