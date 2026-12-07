"""Cover for the EmbeddingGemma 2 on a Iris Xe i5-1340P article: textless, drawn in Pillow.

A laptop whose APU glows on the keyboard deck, beside a unit sphere carrying
clustered points: L2-normalised embedding vectors, which is what the model outputs.
Palette from publishing-kit's make-cover.py. Drawn at 2x and downsampled.

usage: python3 make_cover.py <out-dir>
writes devto-cover.<sha8>.jpg (1376x578) and builder-cover.<sha8>.jpg (1200x675)
"""
import hashlib
import math
import pathlib
import random
import sys

from PIL import Image, ImageDraw, ImageFilter

SURFACE = (26, 26, 25)
TILE_BG = (32, 32, 31)
PAPER = (195, 194, 183)
MUTED = (128, 127, 120)
RULE = (58, 58, 55)
BLUE = (57, 135, 229)
ORANGE = (217, 89, 38)

S = 2  # supersample


def glow(size, centre, radius, colour, strength):
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    cx, cy = centre
    d.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=colour + (strength,))
    return layer.filter(ImageFilter.GaussianBlur(radius * 0.6))


def draw(W, H):
    w, h = W * S, H * S
    img = Image.new("RGBA", (w, h), SURFACE + (255,))
    rnd = random.Random(1340)

    # ── laptop, left ───────────────────────────────────────────────────────
    lx, base_y = int(w * 0.07), int(h * 0.74)
    lw = int(w * 0.36)
    deck = [(lx, base_y), (lx + lw, base_y), (lx + lw - int(lw * 0.08), base_y - int(h * 0.12)),
            (lx + int(lw * 0.08), base_y - int(h * 0.12))]
    screen_bottom = base_y - int(h * 0.12)
    screen = [lx + int(lw * 0.08), screen_bottom - int(h * 0.50), lx + lw - int(lw * 0.08), screen_bottom]

    # APU glow under everything on the deck
    chip_c = (lx + lw // 2, base_y - int(h * 0.06))
    img.alpha_composite(glow((w, h), chip_c, int(h * 0.16), BLUE, 150))

    d = ImageDraw.Draw(img)
    d.rounded_rectangle(screen, radius=10 * S, fill=TILE_BG + (255,), outline=RULE + (255,), width=3 * S)
    inner = [screen[0] + 14 * S, screen[1] + 14 * S, screen[2] - 14 * S, screen[3] - 14 * S]
    d.rectangle(inner, fill=(20, 20, 19, 255))
    d.polygon(deck, fill=TILE_BG + (255,), outline=RULE + (255,))
    d.line([(lx - 6 * S, base_y), (lx + lw + 6 * S, base_y)], fill=RULE + (255,), width=4 * S)

    # The APU: a square die, six CPU cores (muted) and seven GPU compute units (orange)
    cs = int(h * 0.11)
    cx0, cy0 = chip_c[0] - cs, chip_c[1] - cs // 2
    d.rectangle([cx0, cy0, cx0 + 2 * cs, cy0 + cs], fill=(40, 40, 38, 255), outline=PAPER + (255,), width=2 * S)
    pad, gap = 6 * S, 4 * S
    cell = (cs - 2 * pad - gap) // 2
    for i in range(6):  # CPU: 3 x 2 on the left half
        r, c = divmod(i, 3)
        x = cx0 + pad + c * ((cs - 2 * pad) // 3)
        y = cy0 + pad + r * (cell + gap)
        d.rectangle([x, y, x + (cs - 2 * pad) // 3 - gap, y + cell], fill=MUTED + (255,))
    for i in range(7):  # GPU: 4 + 3 on the right half
        r, c = divmod(i, 4)
        x = cx0 + cs + pad + c * ((cs - 2 * pad) // 4)
        y = cy0 + pad + r * (cell + gap)
        d.rectangle([x, y, x + (cs - 2 * pad) // 4 - gap, y + cell], fill=BLUE + (255,))

    # Screen: a faint column of embedding rows, short horizontal bars of varying length
    for i in range(9):
        y = inner[1] + 26 * S + i * 24 * S
        if y > inner[3] - 20 * S:
            break
        bx = inner[0] + 26 * S
        for j in range(10):
            ln = rnd.randint(6, 26) * S
            col = ORANGE if (i + j) % 4 == 0 else RULE
            d.rectangle([bx, y, bx + ln, y + 8 * S], fill=col + (255,))
            bx += ln + 8 * S
            if bx > inner[2] - 40 * S:
                break

    # ── unit sphere, right ────────────────────────────────────────────────
    R = int(h * 0.36)
    sc = (int(w * 0.72), int(h * 0.50))
    img.alpha_composite(glow((w, h), sc, int(R * 1.05), ORANGE, 40))
    d = ImageDraw.Draw(img)
    d.ellipse([sc[0] - R, sc[1] - R, sc[0] + R, sc[1] + R], outline=RULE + (255,), width=3 * S)
    for k in (-0.6, -0.3, 0.0, 0.3, 0.6):  # latitudes
        ry = R * math.sqrt(1 - k * k)
        yy = sc[1] + k * R
        d.ellipse([sc[0] - ry, yy - ry * 0.22, sc[0] + ry, yy + ry * 0.22], outline=RULE + (200,), width=2 * S)
    for a in (0.35, 0.7):  # meridians
        rx = R * a
        d.ellipse([sc[0] - rx, sc[1] - R, sc[0] + rx, sc[1] + R], outline=RULE + (200,), width=2 * S)

    def on_sphere(theta, phi):
        x = math.sin(theta) * math.cos(phi)
        y = math.cos(theta)
        z = math.sin(theta) * math.sin(phi)
        return sc[0] + x * R, sc[1] - y * R, z

    clusters = [((1.0, 0.6), ORANGE), ((2.0, 1.1), BLUE), ((1.35, 2.2), PAPER), ((2.35, 2.7), ORANGE)]
    pts = []
    for (t0, p0), col in clusters:
        for _ in range(16):
            t = t0 + rnd.gauss(0, 0.13)
            p = p0 + rnd.gauss(0, 0.18)
            x, y, z = on_sphere(t, p)
            pts.append((x, y, z, col))
    # near-neighbour links inside each cluster, faint
    for i, a in enumerate(pts):
        for b in pts[i + 1:]:
            if a[3] == b[3] and math.hypot(a[0] - b[0], a[1] - b[1]) < 0.12 * R and a[2] > -0.3 and b[2] > -0.3:
                d.line([(a[0], a[1]), (b[0], b[1])], fill=a[3] + (60,), width=S)
    for x, y, z, col in sorted(pts, key=lambda q: q[2]):
        r = (3.5 + 3 * (z + 1) / 2) * S
        alpha = 255 if z > 0 else 110
        d.ellipse([x - r, y - r, x + r, y + r], fill=col + (alpha,))

    # one query vector from the centre to the blue cluster, with its neighbours close by
    qx, qy, _ = on_sphere(1.0, 0.6)
    d.line([sc, (qx, qy)], fill=PAPER + (255,), width=3 * S)
    d.ellipse([sc[0] - 6 * S, sc[1] - 6 * S, sc[0] + 6 * S, sc[1] + 6 * S], fill=PAPER + (255,))

    # a thin bridge from the laptop to the sphere: the vectors leave the screen
    for i in range(5):
        t = i / 4
        y = screen[1] + (screen[3] - screen[1]) * (0.35 + 0.08 * i)
        x0 = screen[2] + 18 * S
        x1 = sc[0] - R - 30 * S
        d.line([(x0, y), (x1, sc[1] + (y - sc[1]) * 0.4)], fill=(ORANGE if i == 2 else RULE) + (int(90 + 60 * t),), width=2 * S)

    return img.convert("RGB").resize((W, H), Image.LANCZOS)


def save(img, out_dir, stem):
    tmp = out_dir / f"{stem}.jpg"
    img.save(tmp, quality=90, optimize=True)
    h = hashlib.sha256(tmp.read_bytes()).hexdigest()[:8]
    final = out_dir / f"{stem}.{h}.jpg"
    tmp.rename(final)
    print("wrote", final.name, img.size, f"{final.stat().st_size // 1024} KB")


if __name__ == "__main__":
    out = pathlib.Path(sys.argv[1])
    save(draw(1376, 578), out, "devto-cover")
    save(draw(1200, 675), out, "builder-cover")
