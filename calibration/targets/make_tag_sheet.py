#!/usr/bin/env python3
"""Printable ArUco tags at true size, drawn as vector squares.

Follows the printing of an external-tracking target (user
2026-11-24): US Letter by default, 100 % scale, never fit to page; each 60 mm black-square tag centred in an
80 x 80 mm cut square (10 mm white border, dashed cut lines); a 100 mm scale bar; every mark at least 10 mm from the
page edge. Our tags are DICT_4X4_50 ids 0-5, so they cannot be taken for that pipeline's AprilTag 36h11 cube (ids
0-4) and base board (10-15) or for ECHO's ChArUco board (DICT_5X5_1000).

    python calibration/targets/make_tag_sheet.py                      # Letter, ids 0-5, 60 mm tags in 80 mm squares
    python calibration/targets/make_tag_sheet.py --paper a4 --ids 6 7 8 9 10 11

After printing: the scale bar must read 100.0 +- 0.2 mm (else fix the printer settings and reprint); measure the
black-square side of each tag with calipers and give the mean to the tag tools. Needs OpenCV only for the bit patterns.
"""
from __future__ import annotations

import argparse
from pathlib import Path

MM = 72 / 25.4                     # PDF points per mm
PAPER = {"letter": (215.9, 279.4), "a4": (210.0, 297.0)}     # portrait width, height, mm


def bits(dictionary: str, tag_id: int):
    """Rows of 0/1 (1 = white), border included, top row first."""
    import cv2
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    n = d.markerSize + 2
    img = cv2.aruco.generateImageMarker(d, tag_id, n)
    return [[1 if img[r, c] > 127 else 0 for c in range(n)] for r in range(n)]


def page(tags, size_mm, dictionary, paper="letter", cut_mm=80.0, gap_mm=2.0, top_mm=10.0):
    """Content stream (mm drawn as points): 2 columns of cut squares, tag centred in each, label in the border."""
    pw, ph = PAPER[paper]
    if cut_mm < size_mm + 10:
        raise ValueError("the cut square needs at least 5 mm of white around the tag")
    cols = 2
    rows = -(-len(tags) // cols)
    x0 = (pw - (cols * cut_mm + (cols - 1) * gap_mm)) / 2
    bottom = ph - top_mm - rows * cut_mm - (rows - 1) * gap_mm
    if x0 < 10 or bottom < 22:
        raise ValueError(f"{len(tags)} tags in {cut_mm:g} mm squares do not fit {paper} with 10 mm margins and the bar")
    m = lambda v: f"{v * MM:.3f}"
    ops = []
    for k, (tid, grid) in enumerate(tags):
        r, c = divmod(k, cols)
        cx = x0 + c * (cut_mm + gap_mm)
        cy = ph - top_mm - (r + 1) * cut_mm - r * gap_mm
        ops.append(f"0 g 0 G 0.4 w [4 3] 0 d {m(cx)} {m(cy)} {m(cut_mm)} {m(cut_mm)} re S [] 0 d")   # dashed cut line
        tx, ty = cx + (cut_mm - size_mm) / 2, cy + (cut_mm - size_mm) / 2
        n = len(grid); cell = size_mm / n
        for i, row in enumerate(grid):
            for j, white in enumerate(row):
                if not white:
                    ops.append(f"{m(tx + j * cell)} {m(ty + (n - 1 - i) * cell)} {m(cell)} {m(cell)} re f")
        border = (cut_mm - size_mm) / 2
        ops.append(f"BT /F1 6 Tf {m(tx)} {m(cy + border / 2 - 1)} Td ({dictionary} id {tid}: {size_mm:g} mm black square, "
                   f"cut {cut_mm:g} x {cut_mm:g} mm) Tj ET")
        ops.append(f"BT /F1 6 Tf {m(tx)} {m(ty + size_mm + border / 2 - 1)} Td (top) Tj ET")
    bx, by = x0, 11.0                                   # 100 mm bar, 10 mm ticks, every mark 10 mm+ from the edge
    ops.append(f"{m(bx)} {m(by)} {m(100)} {m(0.7)} re f")
    for t in range(11):
        ops.append(f"{m(bx + t * 10 - 0.15)} {m(by)} {m(0.3)} {m(3.5 if t % 5 == 0 else 2.0)} re f")
    ops.append(f"BT /F1 6 Tf {m(bx + 104)} {m(by)} Td (Bar = 100 mm: must read 100.0 +- 0.2 mm.) Tj ET")
    ops.append(f"BT /F1 6 Tf {m(bx + 104)} {m(by + 3.5)} Td (Print at 100 %, never fit to page ({paper}).) Tj ET")
    ops.append(f"BT /F1 6 Tf {m(bx + 104)} {m(by + 7)} Td (Calipers on each black square after printing.) Tj ET")
    return "\n".join(ops)


def write_pdf(path: Path, content: str, paper: str = "letter") -> None:
    pw, ph = (v * MM for v in PAPER[paper])
    objs = ["<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {pw:.2f} {ph:.2f}] /Contents 4 0 R "
            "/Resources << /Font << /F1 5 0 R >> >> >>",
            f"<< /Length {len(content.encode())} >>\nstream\n{content}\nendstream",
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offsets = "%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out.encode()))
        out += f"{i} 0 obj\n{o}\nendobj\n"
    xref = len(out.encode())
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n" + "".join(f"{o:010d} 00000 n \n" for o in offsets)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    path.write_bytes(out.encode())


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dictionary", default="DICT_4X4_50")
    p.add_argument("--ids", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    p.add_argument("--size-mm", type=float, default=60.0, help="black-square edge")
    p.add_argument("--cut-mm", type=float, default=80.0, help="cut square around each tag")
    p.add_argument("--paper", choices=sorted(PAPER), default="letter")
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    if len(a.ids) > 6:
        p.error("at most 6 tags per sheet")
    out = a.out or Path(__file__).with_name(f"aruco_{a.dictionary[5:].lower()}_ids{a.ids[0]}-{a.ids[-1]}_{a.size_mm:g}mm_{a.paper}.pdf")
    write_pdf(out, page([(i, bits(a.dictionary, i)) for i in a.ids], a.size_mm, a.dictionary, a.paper, a.cut_mm), a.paper)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
