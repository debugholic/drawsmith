"""SP-4 곡선 위 배치 스파이크 (ARCHITECTURE.md D-03 `curves`, t10). 도구 코드가 아니다.

질문: 같은 뼈 길이로 곡선이 바뀔 때 곡선 위 관절이 꺾이지 않고 따라오는가.

두 방식을 비교한다.
- A 비율: 사슬의 누적 뼈 길이 비율을 호 길이 비율 s로 써서 `Spline3.at(s)`에 놓는다.
  곡선 길이가 사슬 길이와 다르면 뼈가 늘거나 준다.
- B 뼈 길이: 첫 관절을 곡선 시작에 두고, 다음 관절은 앞 관절에서 직선 거리가 뼈 길이인
  곡선 위 첫 점에 놓는다. 곡선이 짧으면 남은 관절은 끝 접선 방향으로 곧게 잇는다.

곡선: 곧은 선, C자, S자, 그리고 굽힘을 0에서 크게 바꾸는 곡선 묶음 (같은 끝점 사이 길이도 바뀜).
막대 사슬 뼈 길이는 형식 검사용 값이다 (체형 값 아님).

재는 것:
- 뼈 길이 오차 (%): |관절 간 거리 / 뼈 길이 − 1|
- 곡선에서 떨어짐: 관절과 곡선 사이 거리, 뼈 가운데점과 곡선 사이 거리(H)
- 꺾임: 관절에서 앞뒤 뼈가 이루는 각과, 같은 두 점 사이 곡선이 도는 각의 차이(도)
- 연속성: 곡선을 조금 바꿀 때 관절이 움직인 최대 거리 / 곡선 제어점이 움직인 거리

실행: PYTHONPATH=$PWD python3 spikes/sp4_curve_placement.py out/spikes/sp4.png
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from drawsmith.core.spline import Spline3

ROOT = Path(__file__).resolve().parents[1]
FONT = ROOT / "data" / "fonts" / "NotoSansKR-Regular.otf"
BONES = np.array([0.6, 0.6, 0.55, 0.5, 0.45, 0.4, 0.5])
"""관절 8개 사이 뼈 7개 (H). 형식 검사용 막대 사슬."""
DENSE = 4096


def place_ratio(curve: Spline3, bones: np.ndarray) -> np.ndarray:
    s = np.concatenate([[0.0], np.cumsum(bones)]) / bones.sum()
    return curve.at(s)


def place_length(curve: Spline3, bones: np.ndarray) -> tuple[np.ndarray, bool]:
    """B 방식. 곡선 표본 위를 앞으로만 걸으며 거리가 뼈 길이를 넘는 첫 칸을 찾고 이분법으로 맞춘다."""
    s_grid = np.linspace(0.0, 1.0, DENSE)
    pts = curve.at(s_grid)
    out = [pts[0]]
    k, s_prev, ran_out = 0, 0.0, False
    for L in bones:
        p = out[-1]
        if ran_out:
            out.append(p + L * end_dir)
            continue
        d = np.linalg.norm(pts[k:] - p, axis=1)
        hit = np.nonzero(d >= L)[0]
        if len(hit) == 0:
            ran_out = True
            end_dir = curve.tangent(1.0)
            out.append(p + L * end_dir)
            continue
        j = k + int(hit[0])
        lo, hi = (s_grid[j - 1] if j > k else s_prev), s_grid[j]
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if np.linalg.norm(curve.at(mid) - p) < L:
                lo = mid
            else:
                hi = mid
        s_prev = hi
        out.append(curve.at(hi))
        k = max(j - 1, 0)
    return np.array(out), ran_out


def nearest_dist(curve: Spline3, q: np.ndarray) -> np.ndarray:
    pts = curve.sample(DENSE)
    return np.min(np.linalg.norm(q[:, None, :] - pts[None, :, :], axis=2), axis=1)


def metrics(curve: Spline3, J: np.ndarray, bones: np.ndarray, on_curve: int) -> dict:
    seg = np.diff(J, axis=0)
    lens = np.linalg.norm(seg, axis=1)
    mids = 0.5 * (J[:-1] + J[1:])
    n = on_curve
    # 꺾임: 관절 i에서 뼈 방향 변화와, 같은 구간 곡선 현(chord)들이 도는 각
    s_grid = np.linspace(0, 1, DENSE)
    pts = curve.at(s_grid)
    idx = [int(np.argmin(np.linalg.norm(pts - j, axis=1))) for j in J[:n]]
    kink = []
    for i in range(1, n - 1):
        a, b = seg[i - 1], seg[i]
        bone_turn = np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1)))
        ta = curve.tangent(s_grid[idx[i - 1]: idx[i] + 1].mean())
        tb = curve.tangent(s_grid[idx[i]: idx[i + 1] + 1].mean())
        curve_turn = np.degrees(np.arccos(np.clip(ta @ tb, -1, 1)))
        kink.append(abs(bone_turn - curve_turn))
    return {
        "length_err_pct": float(np.max(np.abs(lens / bones - 1)) * 100),
        "joint_off": float(nearest_dist(curve, J[:n]).max()),
        "mid_off": float(nearest_dist(curve, mids[: max(n - 1, 1)]).max()),
        "kink_deg": float(max(kink) if kink else 0.0),
        "curve_len": curve.length,
    }


def bend_curve(bend: float, length_scale: float = 1.0) -> Spline3:
    """척추 같은 곡선. bend 0이면 곧고, 클수록 앞으로 휜다. 끝점 높이는 사슬 길이 × length_scale."""
    total = BONES.sum() * length_scale
    ys = np.linspace(0, total, 5)
    zs = bend * np.sin(np.linspace(0, np.pi, 5))
    return Spline3(np.column_stack([np.zeros(5), ys, zs]))


CASES = {
    "곧음": Spline3([[0, 0, 0], [0, BONES.sum(), 0]]),
    "C자": bend_curve(0.8),
    "S자": Spline3([[0, 0, 0], [0, 1.0, 0.45], [0, 2.0, -0.45], [0, BONES.sum() * 0.95, 0.1]]),
    "C자 김": bend_curve(0.8, 1.25),
    "C자 짧음": bend_curve(0.8, 0.8),
}


def continuity(method) -> float:
    """굽힘을 0.002H씩 바꿀 때 관절 이동 / 제어점 이동 최댓값."""
    worst, prev = 0.0, None
    for bend in np.arange(0.0, 1.4 + 1e-9, 0.002):
        J = method(bend_curve(bend))
        if prev is not None:
            worst = max(worst, float(np.max(np.linalg.norm(J - prev, axis=1)) / 0.002))
        prev = J
    return worst


def draw(path: Path, rows: list) -> None:
    W, Hh = 1500, 760
    img = Image.new("RGB", (W, Hh), "white")
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype(str(FONT), 20)
    small = ImageFont.truetype(str(FONT), 15)
    cw = W // len(CASES)
    scale = 150
    for c, (name, curve) in enumerate(CASES.items()):
        ox, oy = c * cw + cw // 2 - 40, Hh - 90
        to = lambda p: (ox + p[2] * scale, oy - p[1] * scale)   # 측면: z 오른쪽, y 위
        cp = curve.sample(400)
        d.line([to(p) for p in cp], fill=(170, 170, 170), width=3)
        Ja = place_ratio(curve, BONES)
        Jb, _ = place_length(curve, BONES)
        for J, col, dx in ((Ja, (210, 70, 40), -0), (Jb, (30, 90, 200), 0)):
            d.line([to(p) for p in J], fill=col, width=2)
            for p in J:
                x, y = to(p)
                d.ellipse([x - 4, y - 4, x + 4, y + 4], outline=col, width=2)
        d.text((c * cw + 16, 14), name, font=font, fill="black")
        ma, mb = rows[c][1], rows[c][2]
        d.text((c * cw + 16, 44), f"A 뼈 길이 ±{ma['length_err_pct']:.1f}%", font=small, fill=(210, 70, 40))
        d.text((c * cw + 16, 64), f"B 뼈 길이 ±{mb['length_err_pct']:.1f}%", font=small, fill=(30, 90, 200))
    d.text((16, Hh - 34), "회색 곡선, 빨강 A 비율, 파랑 B 뼈 길이 (측면, 위가 +y, 오른쪽이 +z)", font=small, fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def main(out: str) -> None:
    t = time.perf_counter()
    rows = []
    print(f"{'곡선':8} {'곡선/사슬':>8} | {'A 길이%':>7} {'A 관절':>7} {'A 가운데':>8} {'A 꺾임°':>7} | "
          f"{'B 길이%':>7} {'B 관절':>7} {'B 가운데':>8} {'B 꺾임°':>7} 넘침")
    for name, curve in CASES.items():
        Ja = place_ratio(curve, BONES)
        Jb, ran_out = place_length(curve, BONES)
        nb = len(Jb)
        if ran_out:
            nb = int(np.sum(nearest_dist(curve, Jb) < 1e-3))
        ma = metrics(curve, Ja, BONES, len(Ja))
        mb = metrics(curve, Jb, BONES, nb)
        rows.append((name, ma, mb))
        print(f"{name:8} {curve.length / BONES.sum():8.3f} | {ma['length_err_pct']:7.2f} {ma['joint_off']:7.4f} "
              f"{ma['mid_off']:8.4f} {ma['kink_deg']:7.2f} | {mb['length_err_pct']:7.2f} {mb['joint_off']:7.4f} "
              f"{mb['mid_off']:8.4f} {mb['kink_deg']:7.2f} {'예' if ran_out else ''}")
    ca = continuity(lambda c: place_ratio(c, BONES))
    cb = continuity(lambda c: place_length(c, BONES)[0])
    print(f"연속성 (관절 이동 / 굽힘 변화, 굽힘 0~1.4H): A {ca:.3f}, B {cb:.3f}")
    draw(Path(out), rows)
    print(f"그림: {out}, {time.perf_counter() - t:.2f}초")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "out/spikes/sp4.png")
