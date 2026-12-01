"""Иконка Silm: глаз шалфейного цвета на светлом квадрате. python tools/make_icon.py → assets/silm.ico, silm.png"""
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
BG, INK = (246, 244, 239, 255), (61, 107, 95, 255)


def quad(p0, c, p1, n=80):
    return [((1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * c[0] + t * t * p1[0],
             (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * c[1] + t * t * p1[1]) for t in (i / n for i in range(n + 1))]


def draw(size=1024):
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    s = size / 1024
    d.rounded_rectangle([40 * s, 40 * s, 984 * s, 984 * s], radius=210 * s, fill=BG, outline=(225, 220, 209, 255), width=int(10 * s))
    def almond(x0, x1, cy_top, cy_bottom):
        top = quad((x0 * s, 512 * s), (512 * s, cy_top * s), (x1 * s, 512 * s))
        bottom = quad((x1 * s, 512 * s), (512 * s, cy_bottom * s), (x0 * s, 512 * s))
        return top + bottom[1:]

    d.polygon(almond(178, 846, 160, 864), fill=INK)          # внешний контур глаза
    d.polygon(almond(262, 762, 292, 732), fill=BG)           # просвет — контур одной толщины
    r = 112 * s
    d.ellipse([512 * s - r, 512 * s - r, 512 * s + r, 512 * s + r], fill=INK)
    return im


if __name__ == "__main__":
    big = draw()
    (ROOT / "assets").mkdir(exist_ok=True)
    big.resize((256, 256), Image.LANCZOS).save(ROOT / "assets" / "silm.png")
    sizes = [16, 20, 24, 32, 40, 48, 64, 128, 256]
    big.resize((256, 256), Image.LANCZOS).save(ROOT / "assets" / "silm.ico", sizes=[(n, n) for n in sizes])
    print("assets/silm.ico, assets/silm.png")
