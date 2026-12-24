"""보기: 자리를 읽기 쉽게 사진을 잘라 키우고 눈금을 얹는다 (ARCHITECTURE.md D-33)."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .check import FONT, SEEN
from .files import PhotoError, photo, read
from .sight import DOUBT, SIGHT


def look(path, out, box=None, size: int = 1400, sight=None) -> dict:
    """box = 원본 화소의 [x0, y0, x1, y1]. 눈금의 숫자는 원본 화소다. sight를 주면 잰 선을 겹친다."""
    img = photo(path)
    h, w = img.shape[:2]
    x0, y0, x1, y1 = (int(v) for v in (box or (0, 0, w, h)))
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if x1 - x0 < 4 or y1 - y0 < 4:
        raise PhotoError("자를 곳이 사진 밖이거나 너무 작습니다.", "--box")
    k = size / max(x1 - x0, y1 - y0)
    im = Image.fromarray(img[y0:y1, x0:x1]).resize((round((x1 - x0) * k), round((y1 - y0) * k)), Image.Resampling.LANCZOS)
    step = next((s for s in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000) if s * k >= 70), 2000)
    lay = Image.new("RGBA", im.size)
    d, font = ImageDraw.Draw(lay), ImageFont.truetype(str(FONT), 18)
    put = lambda x, y: ((x - x0 + 0.5) * k, (y - y0 + 0.5) * k)
    for v in range(-(-x0 // step) * step, x1, step):
        a = put(v, 0)[0]
        d.line([(a, 0), (a, im.height)], fill=(255, 255, 255, 90))
        d.text((a + 3, 2), str(v), font=font, fill=(255, 255, 0, 255), stroke_width=2, stroke_fill=(0, 0, 0, 255))
    for v in range(-(-y0 // step) * step, y1, step):
        a = put(0, v)[1]
        d.line([(0, a), (im.width, a)], fill=(255, 255, 255, 90))
        d.text((3, a + 1), str(v), font=font, fill=(255, 255, 0, 255), stroke_width=2, stroke_fill=(0, 0, 0, 255))
    if sight:
        s = read(sight, SIGHT)
        for name, l in s["lines"].items():
            p = [put(*q) for q in l["points"]]
            for i in range(len(p) if l["closed"] else len(p) - 1):       # 흐려서 못 믿을 자리는 빨갛게
                d.line([p[i], p[(i + 1) % len(p)]], fill=(*(SEEN if l["sure"][i] >= DOUBT else (255, 40, 40)), 255), width=2)
            d.text(p[len(p) // 2], name, font=font, fill=(255, 255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0, 255))
        for name, q in s["points"].items():
            a = np.array(put(*q))
            d.ellipse([*(a - 5), *(a + 5)], outline=(0, 220, 255, 255), width=2)
            d.text(tuple(a + 6), name, font=font, fill=(0, 220, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0, 255))
    Image.alpha_composite(im.convert("RGBA"), lay).convert("RGB").save(out)
    return {"box": [x0, y0, x1, y1], "zoom": round(k, 3), "grid": step}
