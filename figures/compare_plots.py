"""Compare nine regenerated figure PDFs with the submitted artwork at 144 dpi."""

import argparse
from pathlib import Path
import fitz


def compare(rebuilt, manuscript):
    for number in range(1, 10):
        name = f"fig{number:02d}.pdf"
        with (
            fitz.open(rebuilt / name) as actual,
            fitz.open(manuscript / name) as expected,
        ):
            assert len(actual) == len(expected) == 1, name
            assert actual[0].rect == expected[0].rect, f"{name}: page sizes differ"
            assert (
                actual[0].get_pixmap(dpi=144).samples
                == expected[0].get_pixmap(dpi=144).samples
            ), f"{name}: rendered pixels differ"
        print(f"{name}: page size and all rendered pixels agree")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rebuilt", type=Path)
    parser.add_argument("manuscript", type=Path)
    args = parser.parse_args()
    compare(args.rebuilt, args.manuscript)
