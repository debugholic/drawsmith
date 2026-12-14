"""t23 렌더 견본. 그림 파일 하나를 만들어 `drawsmith render`로 그리고 단계별 시간을 적는다.

레이어 셋(gesture 숨김, structure, line), 종이 질감, 라벨이 있는 1500×2000 그림 파일이다.
선은 타원과 곡선을 흩뿌린 시험용 선이고 인체가 아니다 (인체 그리기는 아트 담당 스킬 몫).

실행: PYTHONPATH=. python3 spikes/render_specimen.py
출력: out/spikes/render_specimen.drawing.json, out/spikes/render_specimen.png (숨긴 레이어 포함본 _all.png)
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from drawsmith.drawing import document, edit

OUT = Path("out/spikes")
W, H = 1500, 2000


def ellipse(cx, cy, rx, ry, rot, n=64, start=0.0, end=2 * np.pi):
    t = np.linspace(start, end, n)
    x, y = rx * np.cos(t), ry * np.sin(t)
    c, s = np.cos(rot), np.sin(rot)
    return np.c_[cx + c * x - s * y, cy + s * x + c * y].round(3).tolist()


def wave(x0, y0, x1, y1, amp, n=80, phase=0.0):
    t = np.linspace(0, 1, n)
    nx, ny = -(y1 - y0), x1 - x0
    norm = np.hypot(nx, ny)
    off = amp * np.sin(np.pi * t + phase)
    return np.c_[x0 + (x1 - x0) * t + nx / norm * off, y0 + (y1 - y0) * t + ny / norm * off].round(3).tolist()


def build() -> dict:
    doc = document.new_drawing(W, H, paper=True, layers=[("gesture", False), ("structure", True), ("line", True)])
    g = np.random.default_rng(7)
    strokes = [{"id": "gesture/specimen/curve/0", "layer": "gesture", "points": wave(750, 150, 700, 1850, 120),
                "width": 3.0, "alpha": 0.8}]
    for i in range(60):
        cx, cy = g.uniform(200, 1300), g.uniform(250, 1800)
        strokes.append({"id": f"structure/specimen.{i}/mass/0", "layer": "structure",
                        "points": ellipse(cx, cy, g.uniform(40, 160), g.uniform(30, 110), g.uniform(0, np.pi)),
                        "width": 1.6, "alpha": 0.35, "brush": {"jitter": 0.4, "passes": 2, "wobble": 1.0}})
    for i in range(120):
        x0, y0 = g.uniform(150, 1350), g.uniform(200, 1850)
        ang, ln = g.uniform(0, 2 * np.pi), g.uniform(120, 420)
        n = 80
        w = (2.0 + 3.0 * np.sin(np.linspace(0, np.pi, n))).round(3).tolist()
        strokes.append({"id": f"line/specimen.{i}/outer/0", "layer": "line",
                        "points": wave(x0, y0, x0 + ln * np.cos(ang), y0 + ln * np.sin(ang), g.uniform(-30, 30), n),
                        "width": w, "alpha": 0.9,
                        "brush": {"taper": [0.1, 0.25], "jitter": 0.5, "passes": 2, "wobble": 0.8}})
    edit.add_strokes(doc, strokes)
    doc["labels"] = [{"text": "렌더 견본 · 레이어 structure, line · 종이 질감", "at": [40, 40]},
                     {"text": "선 181개 (gesture 1개는 숨김)", "at": [40, 76]}]
    document.validate(doc)
    return doc


def render(path: Path, out: Path, *layers: str) -> dict:
    cmd = [sys.executable, "-m", "drawsmith", "render", str(path), "-o", str(out), "--json"]
    if layers:
        cmd += ["--layers", *layers]
    return json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "render_specimen.drawing.json"
    document.save(build(), path)
    reports = [render(path, OUT / "render_specimen.png") for _ in range(3)]
    full = render(path, OUT / "render_specimen_all.png", "gesture", "structure", "line")
    same = len({r["pixels_sha256"] for r in reports}) == 1
    for r in reports + [full]:
        print(r["out"], r["layers"], f"선 {r['strokes']} 패스 {r['passes']}", r["seconds"])
    print("3회 같은 픽셀:", same)


if __name__ == "__main__":
    main()
