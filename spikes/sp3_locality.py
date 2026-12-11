"""SP-3 국소성 스파이크 (ARCHITECTURE.md D-07, todo t09). 엔진 코드 아님.

질문: 인물 기준 왼팔의 팔꿈치 각도만 바꿨을 때, 광선 행진 결과가 지정 영역 밖에서 그대로인가.

비교하는 방법
  A. 몸 전체를 하나의 SDF로 합치고(다항식 smin) 그대로 광선 행진
  B. A + 표면에 닿은 뒤 이분법 보정, 깊이를 2^-20 H 격자에 맞춤 (D-07 대응 1)
  C. 부위(머리, 몸통, 팔, 다리)마다 따로 광선 행진하고 깊이가 가까운 쪽을 고름

경우
  away: 아래팔이 몸통에서 떨어진 채로 앞으로 굽음
  near: 아래팔이 배 앞을 가로지름 (몸통과 0.1H 안쪽까지 가까워짐)

지정 영역: 수정 전후 왼팔이 차지한 픽셀의 바운딩 박스 합집합 + 최대 선 굵기(8px) (스펙 "완료 기준 수치")
판정 버퍼: 맞음 여부, 깊이, 부위 ID, 가림 경계(이웃 깊이 차 > 0.10). 이 넷이 윤곽 단계의 입력이다.

실행: PYTHONPATH=$PWD python3 spikes/sp3_locality.py  →  out/spikes/sp3_locality.png, 표준 출력에 수치
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent

PX = 1 / 120                    # 픽셀당 머리 길이 (키 7.5H = 900px)
X0, Y1 = -2.5, 7.3
W, H = 600, 900
EPS = 1e-3
MAX_STEPS = 256
RELAX = 0.8                     # 타원체·원뿔 SDF가 정확한 거리가 아니라서 걸음을 줄인다
CAM_Z = 10.0                    # 정면 정사영. 인물은 +z를 보고, 카메라는 z=10에서 -z로 본다
TMIN, TMAX = 8.0, 11.5          # 형태와 무관한 고정값 (형태에서 구하면 팔이 바뀔 때 모든 광선이 바뀜)
DEPTH_GRID = 2.0 ** -20
EDGE_JUMP = 0.10
MARGIN_PX = 8


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------- SDF
def ellipsoid(c, r):
    c, r = np.asarray(c, float), np.asarray(r, float)

    def f(p):
        q = p - c
        k0 = np.linalg.norm(q / r, axis=1)
        k1 = np.linalg.norm(q / (r * r), axis=1)
        return k0 * (k0 - 1) / np.maximum(k1, 1e-12)
    f.box = (c - r, c + r)
    return f


def cone(a, b, ra, rb):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ba = b - a
    bb = ba @ ba

    def f(p):
        pa = p - a
        h = np.clip((pa @ ba) / bb, 0, 1)
        return np.linalg.norm(pa - h[:, None] * ba, axis=1) - (ra + (rb - ra) * h)
    f.box = (np.minimum(a - ra, b - rb), np.maximum(a + ra, b + rb))
    return f


def smin(d1, d2, k):
    """다항식 smin. |d1 - d2| >= k 이면 정확히 min(d1, d2)."""
    h = np.clip(0.5 + 0.5 * (d2 - d1) / k, 0, 1)
    return d2 * (1 - h) + d1 * h - k * h * (1 - h)


class Part:
    def __init__(self, name, items):
        self.name, self.items = name, items          # [(prim, k)], 첫 k는 무시

    def sdf(self, p):
        d = self.items[0][0](p)
        for f, k in self.items[1:]:
            d = smin(d, f(p), k)
        return d

    def box(self):
        lo = np.min([f.box[0] for f, _ in self.items], axis=0)
        hi = np.max([f.box[1] for f, _ in self.items], axis=0)
        return lo, hi


# ---------------------------------------------------------------- 인물
JOIN_K = {"head": 0.10, "arm.left": 0.12, "arm.right": 0.12, "leg.left": 0.15, "leg.right": 0.15}


def build(forearm_dir_left):
    """정면 인물 하나. 좌우는 인물 기준(+x = 인물의 왼쪽, 화면 오른쪽)."""
    parts = [Part("torso", [
        (ellipsoid((0, 5.35, 0), (0.75, 0.95, 0.50)), 0),
        (ellipsoid((0, 4.40, 0.02), (0.55, 0.50, 0.40)), 0.25),
        (ellipsoid((0, 3.85, 0), (0.72, 0.50, 0.45)), 0.25),
        (cone((0, 6.15, 0), (0, 6.60, 0.02), 0.20, 0.18), 0.10)])]
    parts.append(Part("head", [(ellipsoid((0, 6.95, 0.05), (0.36, 0.48, 0.42)), 0)]))
    for s, side in ((1, "left"), (-1, "right")):
        sh = np.array([s * 0.90, 6.05, 0.0])
        el = sh + 1.30 * unit((s * 0.18, -1, 0.05))
        fdir = unit(forearm_dir_left) if side == "left" else unit((-0.12, -1, 0.25))
        wr = el + 1.15 * fdir
        parts.append(Part(f"arm.{side}", [
            (cone(sh, el, 0.17, 0.12), 0),
            (cone(el, wr, 0.12, 0.08), 0.06),
            (cone(wr, wr + 0.45 * fdir, 0.09, 0.06), 0.04)]))
    for s, side in ((1, "left"), (-1, "right")):
        hip = np.array([s * 0.40, 3.70, 0.0])
        kn = np.array([s * 0.38, 2.00, 0.05])
        an = np.array([s * 0.36, 0.30, 0.0])
        parts.append(Part(f"leg.{side}", [
            (cone(hip, kn, 0.32, 0.20), 0),
            (cone(kn, an, 0.18, 0.10), 0.06),
            (cone(an, an + np.array([s * 0.04, -0.20, 0.70]), 0.12, 0.08), 0.05)]))
    return parts


def whole_sdf(parts):
    torso = parts[0]
    rest = parts[1:]

    def f(p):
        d = torso.sdf(p)
        for part in rest:
            d = smin(d, part.sdf(p), JOIN_K[part.name])
        return d
    return f


# ---------------------------------------------------------------- 광선 행진
def march(sdf, rows, cols, refine):
    uu = X0 + (cols + 0.5) * PX
    vv = Y1 - (rows + 0.5) * PX
    O = np.stack([uu, vv, np.full_like(uu, CAM_Z)], axis=1)
    n = len(uu)
    t = np.full(n, TMIN)
    hit = np.zeros(n, bool)
    act = np.arange(n)
    for _ in range(MAX_STEPS):
        if len(act) == 0:
            break
        P = O[act].copy()
        P[:, 2] -= t[act]
        d = sdf(P)
        h = d < EPS
        hit[act[h]] = True
        t[act[~h]] += RELAX * d[~h]
        act = act[~h]
        act = act[t[act] < TMAX]
    if refine and hit.any():
        t[hit] = bisect(sdf, O[hit], t[hit])
    return hit, t


def bisect(sdf, O, t):
    """닿은 점 근처에서 부호가 바뀌는 구간을 찾아 이분법으로 표면을 찾고 격자에 맞춘다."""
    def f(tt):
        P = O.copy()
        P[:, 2] -= tt
        return sdf(P)
    a, b = t - 4 * EPS, t + 4 * EPS
    fb = f(b)
    for _ in range(8):
        bad = fb >= 0
        if not bad.any():
            break
        b = np.where(bad, b + (b - a), b)
        fb = np.where(bad, f(b), fb)
    ok = (f(a) > 0) & (fb < 0)
    lo, hi = a.copy(), b.copy()
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        lo = np.where(fm > 0, mid, lo)
        hi = np.where(fm > 0, hi, mid)
    out = np.where(ok, 0.5 * (lo + hi), t)
    return np.round(out / DEPTH_GRID) * DEPTH_GRID


def screen_box(lo, hi, pad=4):
    c0 = max(int(np.floor((lo[0] - X0) / PX)) - pad, 0)
    c1 = min(int(np.ceil((hi[0] - X0) / PX)) + pad, W)
    r0 = max(int(np.floor((Y1 - hi[1]) / PX)) - pad, 0)
    r1 = min(int(np.ceil((Y1 - lo[1]) / PX)) + pad, H)
    return r0, r1, c0, c1


def render(parts, method):
    """맞음, 깊이(빈 곳은 inf), 부위 번호(빈 곳은 -1)."""
    depth = np.full((H, W), np.inf)
    owner = np.full((H, W), -1, np.int64)
    if method in ("A", "B"):
        lo = np.min([p.box()[0] for p in parts], axis=0)
        hi = np.max([p.box()[1] for p in parts], axis=0)
        r0, r1, c0, c1 = screen_box(lo, hi)
        rr, cc = np.mgrid[r0:r1, c0:c1]
        rows, cols = rr.ravel(), cc.ravel()
        hit, t = march(whole_sdf(parts), rows, cols, refine=(method == "B"))
        depth[rows[hit], cols[hit]] = t[hit]
        P = np.stack([X0 + (cols[hit] + 0.5) * PX, Y1 - (rows[hit] + 0.5) * PX, CAM_Z - t[hit]], axis=1)
        owner[rows[hit], cols[hit]] = np.argmin([p.sdf(P) for p in parts], axis=0)
    else:
        for i, part in enumerate(parts):
            r0, r1, c0, c1 = screen_box(*part.box())
            rr, cc = np.mgrid[r0:r1, c0:c1]
            rows, cols = rr.ravel(), cc.ravel()
            hit, t = march(part.sdf, rows, cols, refine=False)
            rows, cols, t = rows[hit], cols[hit], t[hit]
            closer = t < depth[rows, cols]
            depth[rows[closer], cols[closer]] = t[closer]
            owner[rows[closer], cols[closer]] = i
    return np.isfinite(depth), depth, owner


def edges(depth):
    """이웃 깊이 차가 EDGE_JUMP보다 큰 픽셀 (빈 곳과의 경계 포함)."""
    d = np.where(np.isfinite(depth), depth, 1e9)
    e = np.zeros(depth.shape, bool)
    jx = np.abs(d[:, 1:] - d[:, :-1]) > EDGE_JUMP
    jy = np.abs(d[1:, :] - d[:-1, :]) > EDGE_JUMP
    e[:, 1:] |= jx
    e[:, :-1] |= jx
    e[1:, :] |= jy
    e[:-1, :] |= jy
    return e


def region(owner_a, owner_b, part_index, margin):
    ys, xs = np.nonzero((owner_a == part_index) | (owner_b == part_index))
    r = np.zeros((H, W), bool)
    r[max(ys.min() - margin, 0):ys.max() + margin + 1, max(xs.min() - margin, 0):xs.max() + margin + 1] = True
    return r


CASES = {
    "away": ((0.15, -1.0, 0.35), (0.15, -0.55, 1.0)),
    "near": ((0.20, -1.0, 0.30), (-1.0, -0.25, 0.8)),
}


def main():
    out = ROOT / "out" / "spikes"
    out.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype(str(ROOT / "data" / "fonts" / "NotoSansKR-Regular.otf"), 15)
    panels = []
    print(f"{'경우':5} {'방법':3} {'시간(초)':>8} {'맞음':>5} {'깊이(비트)':>10} {'깊이 최대차':>11} {'경계':>5} {'부위':>5}  "
          f"| k 여유 영역 밖: {'맞음':>4} {'경계':>4}")
    for case, (before_dir, after_dir) in CASES.items():
        for method in ("A", "B", "C"):
            t0 = time.perf_counter()
            before = build(before_dir)
            hb, db, ob = render(before, method)
            ha, da, oa = render(build(after_dir), method)
            dt = (time.perf_counter() - t0) / 2
            hb2, db2, ob2 = render(before, method)
            assert np.array_equal(hb, hb2) and np.array_equal(db, db2) and np.array_equal(ob, ob2), "같은 입력 2회 렌더가 다름"
            arm = [p.name for p in before].index("arm.left")
            R = region(ob, oa, arm, MARGIN_PX)
            Rk = region(ob, oa, arm, MARGIN_PX + int(np.ceil(JOIN_K["arm.left"] / PX)))
            both = hb & ha
            hit_diff = hb != ha
            depth_diff = both & (db != da)
            maxd = float(np.abs(db[both & ~R] - da[both & ~R]).max()) if (both & ~R).any() else 0.0
            edge_diff = edges(db) != edges(da)
            owner_diff = ob != oa
            stats = [int((m & ~R).sum()) for m in (hit_diff, depth_diff)] + [maxd] + \
                    [int((m & ~R).sum()) for m in (edge_diff, owner_diff)] + \
                    [int((m & ~Rk).sum()) for m in (hit_diff, edge_diff)]
            print(f"{case:5} {method:3} {dt:8.2f} {stats[0]:5d} {stats[1]:10d} {stats[2]:11.2e} {stats[3]:5d} {stats[4]:5d}  "
                  f"| {stats[5]:16d} {stats[6]:4d}")
            sys.stdout.flush()
            panels.append((case, method, ha, R, hit_diff | edge_diff | owner_diff | depth_diff))

    cols, rows_ = 3, 2
    x0, x1 = 120, 480
    pw, ph = (x1 - x0), H
    sheet = Image.new("RGB", (cols * pw, rows_ * (ph + 24)), "white")
    for k, (case, method, hit, R, diff) in enumerate(panels):
        img = np.full((H, W, 3), 255, np.uint8)
        img[hit] = (215, 215, 215)
        grow = diff.copy()
        for _ in range(2):
            grow[1:, :] |= grow[:-1, :]; grow[:-1, :] |= grow[1:, :]
            grow[:, 1:] |= grow[:, :-1]; grow[:, :-1] |= grow[:, 1:]
        img[grow & R] = (255, 170, 0)
        img[grow & ~R] = (230, 0, 0)
        im = Image.fromarray(img[:, x0:x1])
        d = ImageDraw.Draw(im)
        ys, xs = np.nonzero(R)
        d.rectangle([xs.min() - x0, ys.min(), xs.max() - x0, ys.max()], outline=(0, 90, 255), width=2)
        cell = Image.new("RGB", (pw, ph + 24), "white")
        cell.paste(im, (0, 24))
        ImageDraw.Draw(cell).text((6, 2), f"{case} / {method}", fill="black", font=font)
        sheet.paste(cell, ((k % cols) * pw, (k // cols) * (ph + 24)))
    sheet = sheet.resize((sheet.width // 2, sheet.height // 2), Image.LANCZOS)
    sheet.save(out / "sp3_locality.png", optimize=True)
    print(f"그림: {out / 'sp3_locality.png'}")


if __name__ == "__main__":
    main()
