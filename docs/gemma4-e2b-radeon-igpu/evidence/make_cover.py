"""Cover for the Gemma 4 E2B on a Radeon iGPU article: textless, drawn in Pillow.

An APU die glowing on the left; from it a lane of token tiles runs right. Tiles the
model has written are paper-coloured; ahead of them a small drafter has laid down
pairs of blue tiles, and the model's verification sweep turns each pair accepted
(blue, solid) or, now and then, rejects the second (orange outline). Speculative
decoding with a 2-token drafter, on the GPU inside a laptop chip.
Palette from publishing-kit's make-cover.py. Drawn at 2x and downsampled.

usage: python3 make_cover.py <out-dir>
writes devto-cover.<sha8>.jpg (1376x578) and builder-cover.<sha8>.jpg (1200x675)
"""
import hashlib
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
S = 2


def glow(size, centre, radius, colour, strength):
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    cx, cy = centre
    d.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=colour + (strength,))
    return layer.filter(ImageFilter.GaussianBlur(radius * 0.6))


def draw(W, H):
    w, h = W * S, H * S
    img = Image.new("RGBA", (w, h), SURFACE + (255,))
    rnd = random.Random(7530)

    # APU die, left: 6 CPU cores muted, 7 GPU compute units orange-lit
    cs = int(h * 0.34)
    cx, cy = int(w * 0.15), int(h * 0.5)
    img.alpha_composite(glow((w, h), (cx, cy), int(cs * 0.9), ORANGE, 120))
    d = ImageDraw.Draw(img)
    x0, y0 = cx - cs // 2, cy - cs // 2
    # package pins
    for i in range(9):
        t = x0 + 10 * S + i * (cs - 20 * S) // 8
        for yy in (y0 - 14 * S, y0 + cs + 4 * S):
            d.rectangle([t - 3 * S, yy, t + 3 * S, yy + 10 * S], fill=RULE + (255,))
        u = y0 + 10 * S + i * (cs - 20 * S) // 8
        for xx in (x0 - 14 * S, x0 + cs + 4 * S):
            d.rectangle([xx, u - 3 * S, xx + 10 * S, u + 3 * S], fill=RULE + (255,))
    d.rounded_rectangle([x0, y0, x0 + cs, y0 + cs], radius=8 * S, fill=(40, 40, 38, 255), outline=PAPER + (255,), width=3 * S)
    pad = 14 * S
    inner = cs - 2 * pad
    half = inner // 2 - 4 * S
    for i in range(6):
        r, c = divmod(i, 2)
        cw, ch = (half - 6 * S) // 2, (inner - 12 * S) // 3
        x = x0 + pad + c * (cw + 6 * S)
        y = y0 + pad + r * (ch + 6 * S)
        d.rectangle([x, y, x + cw, y + ch], fill=MUTED + (255,))
    for i in range(7):
        r, c = divmod(i, 2)
        if r == 3:
            c = 0
        cw, ch = (half - 6 * S) // 2, (inner - 18 * S) // 4
        x = x0 + pad + half + 8 * S + c * (cw + 6 * S)
        y = y0 + pad + r * (ch + 6 * S)
        d.rectangle([x, y, x + cw, y + ch], fill=ORANGE + (255,))

    # token lane
    lane_y = cy
    t = int(h * 0.085)
    gap = int(t * 0.32)
    x = x0 + cs + 40 * S
    end = int(w * 0.95)
    d.line([(x0 + cs + 18 * S, lane_y), (end, lane_y)], fill=RULE + (255,), width=2 * S)
    n_written = 9
    i = 0
    while x + t < end:
        top = lane_y - t // 2
        if i < n_written:
            shade = PAPER if i % 3 else (170, 169, 160)
            d.rounded_rectangle([x, top, x + t, top + t], radius=4 * S, fill=shade + (255,))
        else:
            k = i - n_written
            pair, pos = divmod(k, 2)
            rejected = pos == 1 and pair in (1, 4)
            if pair < 6:
                if rejected:
                    d.rounded_rectangle([x, top, x + t, top + t], radius=4 * S, outline=ORANGE + (255,), width=3 * S)
                    d.line([(x + t * 0.25, top + t * 0.25), (x + t * 0.75, top + t * 0.75)], fill=ORANGE + (255,), width=3 * S)
                    d.line([(x + t * 0.75, top + t * 0.25), (x + t * 0.25, top + t * 0.75)], fill=ORANGE + (255,), width=3 * S)
                else:
                    d.rounded_rectangle([x, top, x + t, top + t], radius=4 * S, fill=BLUE + (255,))
            else:
                d.rounded_rectangle([x, top, x + t, top + t], radius=4 * S, outline=BLUE + (110,), width=2 * S)
            if pos == 1:
                # bracket over each drafted pair
                bx0 = x - t - gap
                d.line([(bx0, top - 16 * S), (x + t, top - 16 * S)], fill=BLUE + (150,), width=2 * S)
                d.line([(bx0, top - 16 * S), (bx0, top - 8 * S)], fill=BLUE + (150,), width=2 * S)
                d.line([(x + t, top - 16 * S), (x + t, top - 8 * S)], fill=BLUE + (150,), width=2 * S)
        x += t + gap
        i += 1

    # verification sweep: a soft vertical beam at the frontier of written tokens
    fx = x0 + cs + 40 * S + n_written * (t + gap) - gap // 2
    beam = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    bd = ImageDraw.Draw(beam)
    bd.rectangle([fx - 3 * S, lane_y - int(h * 0.30), fx + 3 * S, lane_y + int(h * 0.30)], fill=PAPER + (150,))
    img.alpha_composite(beam.filter(ImageFilter.GaussianBlur(4 * S)))

    # faint second and third lanes behind: more questions queued
    d = ImageDraw.Draw(img)
    for off, alpha in ((-int(h * 0.24), 70), (int(h * 0.24), 70)):
        xx = x0 + cs + 40 * S + rnd.randint(0, 3) * (t + gap)
        while xx + t < end:
            top = lane_y + off - t // 3
            d.rounded_rectangle([xx, top, xx + int(t * 0.66), top + int(t * 0.66)], radius=3 * S, fill=RULE + (255,) if rnd.random() < 0.7 else BLUE + (alpha,))
            xx += int(t * 0.66) + gap
    return img.convert("RGB").resize((W, H), Image.LANCZOS)


def save(img, out_dir, stem):
    tmp = out_dir / f"{stem}.jpg"
    img.save(tmp, quality=90, optimize=True)
    hsh = hashlib.sha256(tmp.read_bytes()).hexdigest()[:8]
    final = out_dir / f"{stem}.{hsh}.jpg"
    tmp.rename(final)
    print("wrote", final.name, img.size, f"{final.stat().st_size // 1024} KB")


if __name__ == "__main__":
    out = pathlib.Path(sys.argv[1])
    save(draw(1376, 578), out, "devto-cover")
    save(draw(1200, 675), out, "builder-cover")
