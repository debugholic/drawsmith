"""t21 브러시 견본 시트. render/brush.py가 만든 선을 사람이 눈으로 판단하기 위한 그림.

줄마다 브러시 설정 하나를 바꾼다. 위쪽은 같은 직선 모양 곡선, 아래쪽은 손으로 그은 듯한 곡선 묶음이다.
맨 아래에는 필압 떨림 값 그래프 3개(선 ID가 다른 선)를 그린다.

실행: PYTHONPATH=. python3 spikes/brush_specimen.py
출력: out/spikes/brush_specimen.png
엔진 코드가 아니다. 라벨 글자는 이 시트에서만 Pillow로 쓴다.
"""
from __future__ import annotations

import os
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from drawsmith.render.brush import expand_stroke, pressure_profile
from drawsmith.render.raster import InkCanvas

W, H = 1400, 1980
X0, X1 = 330, 1340
ROW = 110
FONT = "data/fonts/NotoSansKR-Regular.otf"


def curve(y, n=120, amp=12.0):
    t = np.linspace(0.0, 1.0, n)
    return np.c_[X0 + (X1 - X0) * t, y + amp * np.sin(np.pi * t) - 0.5 * amp]


def rows():
    out = []
    plain = {"width": 4.0, "alpha": 0.9}
    out.append(("브러시 없음 (굵기 4)", [("line/specimen.plain/outer/0", plain, None)]))
    out.append(("끝 가늘어짐 taper [0.15, 0.3]", [("line/specimen.taper/outer/0", plain, {"taper": [0.15, 0.3]})]))
    out.append(("필압 떨림 jitter 0.6, 선 A", [("line/specimen.jitter/outer/0", plain, {"taper": [0.1, 0.2], "jitter": 0.6})]))
    out.append(("필압 떨림 jitter 0.6, 선 B", [("line/specimen.jitter/outer/1", plain, {"taper": [0.1, 0.2], "jitter": 0.6})]))
    out.append(("필압 떨림 jitter 1.0", [("line/specimen.jitter/outer/2", plain, {"taper": [0.1, 0.2], "jitter": 1.0})]))
    out.append(("흔들림 wobble 2 px", [("line/specimen.wobble/outer/0", plain, {"taper": [0.1, 0.2], "wobble": 2.0})]))
    out.append(("여러 번 긋기 passes 3, wobble 1.5", [("line/specimen.passes/outer/0", {"width": 2.5, "alpha": 0.9},
                                                     {"taper": [0.1, 0.2], "jitter": 0.4, "passes": 3, "wobble": 1.5})]))
    out.append(("탐색 선 (explore ID, 연하게 3번)", [(f"explore/specimen/try/{k}", {"width": 1.4, "alpha": 0.35},
                                                   {"taper": [0.2, 0.2], "jitter": 0.5, "wobble": 3.0}) for k in range(3)]))
    out.append(("전부: taper·jitter 0.5·passes 2·wobble 1", [("line/specimen.all/outer/0", {"width": 3.5, "alpha": 0.9},
                                                          {"taper": [0.12, 0.25], "jitter": 0.5, "passes": 2, "wobble": 1.0})]))
    return out


def main():
    canvas = InkCanvas(W, H)
    labels = []
    t_draw = 0.0
    n_pass = 0
    for i, (name, strokes) in enumerate(rows()):
        y = 90 + i * ROW
        labels.append((y, name))
        for k, (sid, base, brush) in enumerate(strokes):
            pts = curve(y + 6 * k, amp=12.0 + 6 * k)
            w = np.full(len(pts), base["width"])
            a = np.full(len(pts), base["alpha"])
            t0 = time.perf_counter()
            for pp, ww, aa in expand_stroke(sid, pts, w, a, brush):
                canvas.draw(pp, ww, aa)
                n_pass += 1
            t_draw += time.perf_counter() - t0

    # 손으로 그은 듯한 곡선 묶음: 같은 설정, 선 ID만 다름
    yb = 90 + len(labels) * ROW + 40
    labels.append((yb + 60, "같은 설정, 선 ID만 다른 곡선 6개"))
    th = np.linspace(0.0, 1.0, 160)
    for k in range(6):
        sid = f"line/specimen.bundle/outer/{k}"
        x = X0 + 40 + 150 * k + 120 * th
        y = yb + 220 * th - 40 * np.sin(np.pi * th) * (1 + 0.2 * k)
        w = 1.5 + 3.5 * np.sin(np.pi * th) ** 0.5
        t0 = time.perf_counter()
        for pp, ww, aa in expand_stroke(sid, np.c_[x, y], w, np.full_like(th, 0.9),
                                        {"taper": [0.1, 0.25], "jitter": 0.6, "wobble": 1.0}):
            canvas.draw(pp, ww, aa)
            n_pass += 1
        t_draw += time.perf_counter() - t0

    ink = canvas.ink()
    sheet = Image.fromarray((255 - np.round(ink * 255)).astype(np.uint8), "L")
    d = ImageDraw.Draw(sheet)

    # 필압 떨림 그래프
    yg = yb + 300
    labels.append((yg + 40, "필압 떨림 값 (선 3개, 길이 1000 px)"))
    s = np.arange(0.0, 1000.0, 2.0)
    for k, sid in enumerate(("line/specimen.jitter/outer/0", "line/specimen.jitter/outer/1", "gesture/torso/action/0")):
        v = pressure_profile(sid, s)
        base = yg + 70 * k + 20
        d.line([(X0, base), (X0 + 1000, base)], fill=200)
        d.line(list(zip(X0 + s, base - 40 * v)), fill=40, width=2)

    f = ImageFont.truetype(FONT, 22)
    fs = ImageFont.truetype(FONT, 17)
    for y, name in labels:
        d.text((24, y - 14), name, fill=90, font=f)
    d.text((24, 24), f"render/brush.py 견본  ·  패스 {n_pass}개 브러시+그리기 {t_draw * 1000:.0f} ms", fill=60, font=fs)

    os.makedirs("out/spikes", exist_ok=True)
    sheet.save("out/spikes/brush_specimen.png", optimize=True)
    print(f"out/spikes/brush_specimen.png  패스 {n_pass}개, {t_draw:.3f}초")


if __name__ == "__main__":
    main()
