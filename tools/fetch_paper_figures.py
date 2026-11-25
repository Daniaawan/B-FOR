"""Download the paper figures used in the README from the arXiv HTML version.

Run once from the repository root before committing:
    pip install requests beautifulsoup4 pillow
    python tools/fetch_paper_figures.py

Figures are saved to assets/ with the names the README expects.
"""
import argparse
import io
import os
import re
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from PIL import Image

ARXIV_HTML = "https://arxiv.org/html/2608.29232v1/"

# figure number in the paper -> file name used by README.md
FIGURES = {
    1: "fig1_teaser.png",
    2: "fig2_overview.png",
    5: "fig5_objectness_bias.png",
    6: "fig6_top1_unlabeled.png",
    10: "fig10_qualitative_coco.png",
}


def figure_number(fig):
    cap = fig.find("figcaption")
    if cap is None:
        return None
    m = re.search(r"Figure\s*(\d+)", cap.get_text(" ", strip=True))
    return int(m.group(1)) if m else None


def stitch(images, gap=8):
    """Place several panels side by side on a white canvas (same height)."""
    h = max(im.height for im in images)
    resized = [im if im.height == h else im.resize((round(im.width * h / im.height), h)) for im in images]
    w = sum(im.width for im in resized) + gap * (len(resized) - 1)
    canvas = Image.new("RGB", (w, h), "white")
    x = 0
    for im in resized:
        canvas.paste(im, (x, 0))
        x += im.width + gap
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=ARXIV_HTML)
    ap.add_argument("--out", default="assets")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    session = requests.Session()
    session.headers["User-Agent"] = "B-FOR-figure-fetcher"
    html = session.get(args.url, timeout=60)
    html.raise_for_status()
    soup = BeautifulSoup(html.text, "html.parser")

    # Outer <figure> elements only (sub-figures are nested inside them).
    figures = [f for f in soup.find_all("figure") if f.find_parent("figure") is None]
    found = {}
    for fig in figures:
        n = figure_number(fig)
        if n in FIGURES and n not in found:
            found[n] = fig

    for n, name in FIGURES.items():
        fig = found.get(n)
        if fig is None:
            print(f"Figure {n}: not found, skipped")
            continue
        panels = []
        for img in fig.find_all("img"):
            src = urljoin(args.url, img["src"])
            r = session.get(src, timeout=60)
            r.raise_for_status()
            panels.append(Image.open(io.BytesIO(r.content)).convert("RGB"))
        if not panels:
            print(f"Figure {n}: no images, skipped")
            continue
        out = panels[0] if len(panels) == 1 else stitch(panels)
        path = os.path.join(args.out, name)
        out.save(path, optimize=True)
        print(f"Figure {n}: {len(panels)} panel(s) -> {path} ({out.width}x{out.height})")


if __name__ == "__main__":
    main()
