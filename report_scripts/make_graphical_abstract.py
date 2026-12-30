"""Render the compiled graphical abstract (paper_specwave/graphical_abstract.pdf) to PNG and TIFF.

Elsevier asks for at least 1328 x 531 pixels (width x height), readable at 13 x 5 cm; 300 dpi gives about 2.4 times that.

Example:
    cd paper_specwave && tectonic graphical_abstract.tex && cd .. && python report_scripts/make_graphical_abstract.py
"""

import os
import sys

# run from the project root (python report_scripts/<script>.py): import the project modules from there
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse

import pymupdf
from PIL import Image

MIN_WIDTH_PIXELS = 1328
MIN_HEIGHT_PIXELS = 531


def main(args):
    document = pymupdf.open(args.pdf)
    pixmap = document[0].get_pixmap(dpi=args.dpi, alpha=False)
    image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
    image.save(args.png, dpi=(args.dpi, args.dpi))
    # uncompressed: LZW compression crashes this Python build (libtiff) without an error message
    image.save(args.tiff, dpi=(args.dpi, args.dpi))
    width_cm = document[0].rect.width / 72 * 2.54
    height_cm = document[0].rect.height / 72 * 2.54
    print(f"{pixmap.width} x {pixmap.height} px at {args.dpi} dpi ({width_cm:.1f} x {height_cm:.1f} cm)")
    if pixmap.width < MIN_WIDTH_PIXELS or pixmap.height < MIN_HEIGHT_PIXELS:
        raise ValueError("Image is smaller than the Elsevier minimum of 1328 x 531 pixels")
    print(f"Saved {args.png} and {args.tiff}")


def parse_args():
    parser = argparse.ArgumentParser("Render the graphical abstract")
    parser.add_argument("--pdf", default="paper_specwave/graphical_abstract.pdf")
    parser.add_argument("--png", default="paper_specwave/graphical_abstract.png")
    parser.add_argument("--tiff", default="paper_specwave/graphical_abstract.tif")
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
