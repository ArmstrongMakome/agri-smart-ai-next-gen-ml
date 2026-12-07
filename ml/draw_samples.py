"""Build labelled educational SVG illustrations, never used for ML training."""
from pathlib import Path
import random

OUT = Path(__file__).resolve().parents[1] / "dist/assets"
LEAF = "M-30 170C38 72 116 74 213 80C312 85 384 55 455 10C408 112 329 154 221 146C106 136 41 137-30 170Z"
for index, condition in enumerate(["healthy", "common_rust", "northern_leaf_blight", "grey_leaf_spot"]):
    rng = random.Random(42)
    colours = ["#e8efdb", "#eee9d7", "#eee9d4", "#e5e9dd"]
    lesions = ""
    if condition == "common_rust":
        for _ in range(75):
            x, y = rng.randint(35, 390), rng.randint(55, 148)
            lesions += f'<ellipse cx="{x}" cy="{y}" rx="{rng.uniform(1.3,3.8):.1f}" ry="{rng.uniform(.8,1.6):.1f}" fill="#985f2c" stroke="#b79347" stroke-width="1.1" transform="rotate(-9 {x} {y})"/>'
    if condition == "northern_leaf_blight":
        for x,y,s in [(90,122,1),(222,103,1.5),(332,95,.8)]:
            lesions += f'<path d="M{x-40*s} {y}q{40*s} {-17*s} {80*s} {-10*s}q{-35*s} {20*s} {-80*s} {10*s}Z" fill="#b4a66b" stroke="#a89453" stroke-width="2"/>'
    if condition == "grey_leaf_spot":
        for x,y,w in [(82,114,36),(150,94,44),(207,116,38),(280,99,54),(345,79,40),(167,126,22),(250,87,23)]:
            lesions += f'<path d="m{x} {y} {w} -5v7l-{w} 5Z" fill="#a1a082" stroke="#8d8b69" stroke-width=".7"/>'
    veins = ''.join(f'<path d="M-15 {y}C120 {y-62} 265 {y+6} 454 {y-111}"/>' for y in range(123,193,5))
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 420 210"><defs><linearGradient id="leaf" x1="0" y1="0" x2="1" y2="1"><stop stop-color="#b0c17a"/><stop offset=".35" stop-color="#6f974e"/><stop offset=".7" stop-color="#476e37"/><stop offset="1" stop-color="#769254"/></linearGradient><clipPath id="clip"><path d="{LEAF}"/></clipPath><filter id="shadow"><feDropShadow dx="0" dy="9" stdDeviation="8" flood-color="#324628" flood-opacity=".13"/></filter></defs><path fill="{colours[index]}" d="M0 0h420v210H0Z"/><circle cx="355" cy="27" r="137" fill="#ffffff" opacity=".16"/><path d="M0 210 420 0" stroke="#fff" opacity=".25"/><g transform="translate(0 12)" filter="url(#shadow)"><path d="{LEAF}" fill="url(#leaf)"/><g clip-path="url(#clip)"><g fill="none" stroke="#c3d18c" stroke-width=".6" opacity=".4">{veins}</g>{lesions}</g><path d="M-20 165C89 106 227 128 350 76C396 56 435 28 455 10" fill="none" stroke="#c7d994" stroke-width="2.3" opacity=".65"/></g></svg>'''
    (OUT / f"{condition}.svg").write_text(svg)
