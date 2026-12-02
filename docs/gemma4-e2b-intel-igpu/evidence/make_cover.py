"""Cover for the Gemma 4 E2B on Intel Iris Xe article: textless, drawn in Pillow.

A laptop processor die on the left, CPU cores in paper, GPU block in blue. Four lanes of
token tiles leave it to the right, one per way of running the model: the CPU lane runs
furthest; two GPU lanes (Vulkan, OpenVINO) run level with each other; the SYCL lane is
shortest. Lane lengths are proportional to measured tg128 (25.98, 20.78, 20.65, 14.91).
Palette from publishing-kit's make-cover.py. Drawn at 2x and downsampled.

usage: python3 make_cover.py <out-dir>
"""
import hashlib, pathlib, sys
from PIL import Image, ImageDraw, ImageFilter

SURFACE = (26, 26, 25); PAPER = (195, 194, 183); MUTED = (128, 127, 120)
RULE = (58, 58, 55); BLUE = (57, 135, 229); ORANGE = (217, 89, 38)
S = 2
LANES = [(25.98, PAPER), (20.78, BLUE), (20.65, BLUE), (14.91, ORANGE)]


def draw(W, H):
    w, h = W * S, H * S
    img = Image.new("RGBA", (w, h), SURFACE + (255,))
    cs = int(h * 0.46)
    cx, cy = int(w * 0.14), h // 2
    g = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(g).ellipse([cx - cs, cy - cs, cx + cs, cy + cs], fill=BLUE + (70,))
    img.alpha_composite(g.filter(ImageFilter.GaussianBlur(cs * 0.5)))
    d = ImageDraw.Draw(img)
    x0, y0 = cx - cs // 2, cy - cs // 2
    for i in range(10):
        t = x0 + 12 * S + i * (cs - 24 * S) // 9
        for yy in (y0 - 14 * S, y0 + cs + 4 * S):
            d.rectangle([t - 3 * S, yy, t + 3 * S, yy + 10 * S], fill=RULE)
    d.rounded_rectangle([x0, y0, x0 + cs, y0 + cs], radius=8 * S, fill=(40, 40, 38), outline=PAPER, width=3 * S)
    pad = 14 * S; inner = cs - 2 * pad
    # 2 big P-cores and 8 small E-cores on top 55%, GPU block below
    top_h = int(inner * 0.52)
    pw = inner // 4 - 4 * S
    for i in range(2):
        x = x0 + pad + i * (pw + 6 * S)
        d.rectangle([x, y0 + pad, x + pw, y0 + pad + top_h], fill=PAPER)
    ex0 = x0 + pad + 2 * (pw + 6 * S)
    ew = (x0 + pad + inner - ex0 - 3 * 5 * S) // 4
    eh = (top_h - 5 * S) // 2
    for i in range(8):
        r, c = divmod(i, 4)
        x = ex0 + c * (ew + 5 * S); y = y0 + pad + r * (eh + 5 * S)
        d.rectangle([x, y, x + ew, y + eh], fill=MUTED)
    gy = y0 + pad + top_h + 8 * S
    for i in range(6):
        gw = (inner - 5 * 5 * S) // 6
        x = x0 + pad + i * (gw + 5 * S)
        d.rectangle([x, gy, x + gw, y0 + cs - pad], fill=BLUE)

    start = x0 + cs + 36 * S
    full = int(w * 0.95) - start
    t = int(h * 0.075); gap = int(t * 0.3)
    spacing = int(h * 0.17)
    ys = [cy + int((k - 1.5) * spacing) for k in range(4)]
    for (v, col), ly in zip(LANES, ys):
        d.line([(x0 + cs + 6 * S, cy), (start - 10 * S, ly)], fill=RULE, width=2 * S)
        d.line([(start, ly), (start + full, ly)], fill=RULE, width=2 * S)
        length = int(full * v / LANES[0][0])
        x = start
        while x + t <= start + length:
            d.rounded_rectangle([x, ly - t // 2, x + t, ly + t // 2], radius=4 * S, fill=col)
            x += t + gap
    return img.convert("RGB").resize((W, H), Image.LANCZOS)


def save(img, out_dir, stem):
    tmp = out_dir / f"{stem}.jpg"
    img.save(tmp, quality=90, optimize=True)
    final = out_dir / f"{stem}.{hashlib.sha256(tmp.read_bytes()).hexdigest()[:8]}.jpg"
    tmp.rename(final)
    print("wrote", final.name, img.size)


if __name__ == "__main__":
    out = pathlib.Path(sys.argv[1])
    save(draw(1376, 578), out, "devto-cover")
    save(draw(1200, 675), out, "builder-cover")
