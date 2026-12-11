"""t05 선 견본 시트. render/raster.py가 그은 선을 사람이 눈으로 판단하기 위한 그림.

줄마다 한 가지 성질만 바꾼다: 굵기 변화, 끝 가늘어짐, 필압, 진하기, 겹침, 아주 가는 선, 곡선.
맨 아래 줄은 같은 선을 시제품 방식(Pillow line을 마디마다 다른 굵기로, 3배 슈퍼샘플)과 나란히 그린다.

실행: PYTHONPATH=. python3 spikes/raster_specimen.py
출력: out/spikes/raster_specimen.png
엔진 코드가 아니다. 라벨 글자는 이 시트에서만 Pillow로 쓴다.
"""
from __future__ import annotations

import os
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from drawsmith.render.raster import InkCanvas
from drawsmith.core.ids import stroke_rng

W, H = 1400, 1980
X0, X1 = 330, 1340
ROW = 120
FONT = "data/fonts/NotoSansKR-Regular.otf"


def wave(t, y, amp=10.0, k=1.0):
    return np.c_[X0 + (X1 - X0) * t, y + amp * np.sin(2 * np.pi * k * t)]


def irregular_pressure(stroke_id, t):
    """불규칙한 필압 0~1. 선 ID 난수로만 만든다 (같은 ID면 같은 값).

    1. 간격이 제각각인 조절점에 무작위 값을 두고 코사인 보간 (느린 강약)
    2. 위치·폭·세기가 다른 강세 1~3개 (힘을 주는 곳)
    3. 짧은 떨림 (작은 진폭)
    견본용 임시 모델이다. 실제 필압 모델은 M1 선 단계에서 만든다.
    """
    g = stroke_rng(stroke_id)
    knots = [0.0]
    while knots[-1] < 1.0:
        knots.append(knots[-1] + g.uniform(0.05, 0.22))
    knots = np.array(knots)
    vals = g.normal(0.0, 0.22, len(knots))
    i = np.clip(np.searchsorted(knots, t, side="right") - 1, 0, len(knots) - 2)
    f = (t - knots[i]) / (knots[i + 1] - knots[i])
    f = 0.5 - 0.5 * np.cos(np.pi * f)
    slow = vals[i] + (vals[i + 1] - vals[i]) * f
    accent = np.zeros_like(t)
    for _ in range(int(g.integers(1, 4))):
        c, s, a = g.uniform(0.1, 0.9), g.uniform(0.03, 0.12), g.uniform(0.15, 0.45)
        accent += a * np.exp(-0.5 * ((t - c) / s) ** 2)
    tremor = np.convolve(g.normal(0.0, 0.05, len(t) + 4), np.ones(5) / 5, mode="valid")
    return np.clip(0.5 + slow + accent + tremor, 0.1, 1.0)


def pressure_stroke(stroke_id, t, y):
    p = irregular_pressure(stroke_id, t)
    taper = np.minimum(1.0, np.minimum(t, 1.0 - t) / 0.08) ** 0.7
    return (wave(t, y), 0.4 + 6.0 * p * (0.3 + 0.7 * taper), np.clip(0.45 + 0.5 * p, 0.0, 1.0))


def rows():
    t = np.linspace(0.0, 1.0, 200)
    taper = np.sin(np.pi * t) ** 0.6
    out = []
    out.append(("굵기 0.5 → 8 px", [(wave(t, 0), 0.5 + 7.5 * t, np.full_like(t, 0.9))]))
    out.append(("양끝 가늘어짐 (진하기 일정)", [(wave(t, 0), 0.3 + 6.0 * taper, np.full_like(t, 0.9))]))
    out.append(("필압 (이전: 사인파, 주기적)", [(wave(t, 0), 2.0 + 2.5 * (0.5 + 0.5 * np.sin(t * 40)), np.full_like(t, 0.85))]))
    out.append(("필압 불규칙 A (굵기·진하기)", [pressure_stroke("line/specimen.pressure/outer/0", t, 0)]))
    out.append(("필압 불규칙 B (다른 선 ID)", [pressure_stroke("line/specimen.pressure/outer/1", t, 0)]))
    out.append(("진하기 0.05 → 1.0 (굵기 3)", [(wave(t, 0), np.full_like(t, 3.0), 0.05 + 0.95 * t)]))
    over = []
    for k in range(5):
        s = np.linspace(0.0, 1.0, 80)
        over.append((np.c_[X0 + 60 + 900 * s, -30 + 15 * k + 25 * np.sin(np.pi * s)], np.full(80, 3.0), np.full(80, 0.35)))
    out.append(("겹침: 진하기 0.35 선 5개", over))
    thin = []
    for k, w in enumerate((0.25, 0.5, 0.75, 1.0, 1.5)):
        s = np.linspace(0.0, 1.0, 2)
        thin.append((np.c_[X0 + 1010 * s, np.full(2, -40 + 20 * k) + 30 * s], np.full(2, w), np.full(2, 1.0)))
    out.append(("가는 선 0.25 / 0.5 / 0.75 / 1 / 1.5 px", thin))
    th = np.linspace(0.0, 2 * np.pi, 400)
    loop = np.c_[X0 + 505 + 480 * np.cos(th) * (0.6 + 0.4 * np.cos(3 * th)), 45 * np.sin(2 * th)]
    out.append(("곡선과 자기 겹침 (같은 선)", [(loop, 1.0 + 3.0 * (0.5 + 0.5 * np.cos(5 * th)), np.full_like(th, 0.8))]))
    return out


def prototype_stroke(img, pts, widths, alphas, ss=3):
    """시제품 방식: 마디마다 정수 굵기 Pillow line, 3배 슈퍼샘플 레이어를 알파 합성."""
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    q = pts * ss
    for i in range(len(q) - 1):
        wpx = max(1, int(round(widths[i] * ss)))
        d.line([tuple(q[i]), tuple(q[i + 1])], fill=(0, 0, 0, int(255 * alphas[i])), width=wpx)
    return Image.alpha_composite(img, layer)


def main():
    canvas = InkCanvas(W, H)
    labels = []
    t_draw = 0.0
    n_strokes = 0
    for i, (name, strokes) in enumerate(rows()):
        y = 90 + i * ROW
        labels.append((y, name))
        for pts, w, a in strokes:
            t0 = time.perf_counter()
            canvas.draw(pts + [0, y], w, a)
            t_draw += time.perf_counter() - t0
            n_strokes += 1

    # 맨 아래: 같은 선을 새 래스터라이저(위)와 시제품 방식(아래)으로
    t = np.linspace(0.0, 1.0, 60)
    pts = np.c_[X0 + (X1 - X0) * t, 30 * np.sin(2 * np.pi * t)]
    w = 0.6 + 7.0 * np.sin(np.pi * t) ** 0.6
    a = np.full_like(t, 0.85)
    yn = 90 + len(labels) * ROW
    canvas.draw(pts + [0, yn], w, a)
    labels.append((yn, "같은 선: 새 래스터라이저"))
    yp = yn + ROW
    labels.append((yp, "같은 선: 시제품 방식 (Pillow 마디별)"))

    ink = canvas.ink()
    # 꺾인 선: 마디 이음새가 드러나는 경우
    tz = np.linspace(0.0, 1.0, 9)
    zig = np.c_[X0 + 40 + (X1 - X0 - 80) * tz, np.where(np.arange(9) % 2 == 0, -28.0, 28.0)]
    zw = 2.0 + 6.0 * tz
    za = np.full_like(tz, 0.85)
    yz = yp + ROW
    canvas.draw(zig + [0, yz], zw, za)
    labels.append((yz, "꺾인 선: 새 래스터라이저"))
    yzp = yz + ROW
    labels.append((yzp, "꺾인 선: 시제품 방식"))
    ink = canvas.ink()
    gray = Image.fromarray((255 - np.round(ink * 255)).astype(np.uint8), "L")

    ss = 3
    proto = Image.new("RGBA", (W * ss, H * ss), (0, 0, 0, 0))
    proto = prototype_stroke(proto, pts + [0, yp], w, a, ss)
    proto = prototype_stroke(proto, zig + [0, yzp], zw, za, ss)
    pa = np.asarray(proto.split()[3].resize((W, H), Image.LANCZOS), dtype=np.float64) / 255.0
    out = np.asarray(gray, dtype=np.float64) * (1.0 - pa)
    sheet = Image.fromarray(np.clip(np.round(out), 0, 255).astype(np.uint8), "L")

    d = ImageDraw.Draw(sheet)
    f = ImageFont.truetype(FONT, 22)
    fs = ImageFont.truetype(FONT, 17)
    for y, name in labels:
        d.text((24, y - 14), name, fill=90, font=f)
    d.text((24, 24), f"render/raster.py 선 견본  ·  선 {n_strokes + 2}개 그리기 {t_draw * 1000:.0f} ms", fill=60, font=fs)

    os.makedirs("out/spikes", exist_ok=True)
    sheet.save("out/spikes/raster_specimen.png", optimize=True)
    print(f"out/spikes/raster_specimen.png  선 {n_strokes + 2}개, 그리기 {t_draw:.3f}초")


if __name__ == "__main__":
    main()
