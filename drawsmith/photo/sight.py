"""재기: 대강 그은 선을 사진의 경계에 붙인다 (ARCHITECTURE.md D-33).

부르는 쪽은 눈으로 본 자리를 거칠게 적고, 도구가 그 둘레에서 색이 가장 크게 바뀌는 길을 찾는다.
길은 선에 수직으로 비킨 거리의 줄이고, 이웃끼리 크게 어긋나지 않는 길 가운데 가장 뚜렷한 것을 동적 계획법으로 고른다.
"""
from __future__ import annotations

import numpy as np

from drawsmith.light.image import blur, read as pick

from . import line
from .files import PhotoError, beside, known, photo, read

PLAN, SIGHT = "drawsmith.sight-plan/1", "drawsmith.sight/1"
STEP, FINE = 2.0, 0.5
"""선을 따라가는 간격과 수직으로 살피는 간격(px)."""
FAINT = 0.05
"""이만한 색 차이(0~1)면 반쯤 믿는다."""
DOUBT = 0.4
"""믿음이 이보다 낮은 자리는 사람이 다시 봐야 한다."""


def path(gain: np.ndarray, bend: float, closed: bool) -> np.ndarray:
    """줄마다 한 칸을 골라 얻는 것이 가장 큰 길. 이웃 칸과의 차이는 제곱으로 물린다."""
    if closed:
        n = len(gain)
        return path(np.tile(gain, (3, 1)), bend, False)[n:2 * n]
    n, m = gain.shape
    k = np.arange(m)
    toll = bend * (k[:, None] - k[None]) ** 2
    best, back = gain[0].copy(), np.zeros((n, m), int)
    for i in range(1, n):
        t = best[None] - toll
        back[i] = t.argmax(1)
        best = t[k, back[i]] + gain[i]
    out = np.empty(n, int)
    out[-1] = best.argmax()
    for i in range(n - 1, 0, -1):
        out[i - 1] = back[i, out[i]]
    return out


def snap(img: np.ndarray, rough, reach: float, closed: bool = False, stiff: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """거친 선 → 사진의 경계에 붙은 선과 점마다의 믿음(0~1). img는 0~1로 읽어 살짝 흐린 사진."""
    p = line.spread(rough, STEP, closed)
    n = line.normal(p, closed)
    d = np.arange(-reach - 1, reach + 1 + FINE / 2, FINE)
    at = p[:, None] + n[:, None] * d[None, :, None]
    c = pick(img, at[..., 0], at[..., 1])
    k = int(round(1 / FINE))
    edge = np.linalg.norm(c[:, 2 * k:] - c[:, :-2 * k], axis=-1)
    d = d[k:-k]
    row = np.pad(edge, ((1, 1), (0, 0)), mode="wrap" if closed else "edge")
    edge = (row[:-2] + 2 * row[1:-1] + row[2:]) / 4          # 이웃 줄과 함께 보아 혼자 튀는 점을 누른다
    gain = edge / max(np.quantile(edge, 0.98), 1e-6) - 0.2 * (d / max(reach, 1)) ** 2
    j = path(gain, 0.06 * stiff, closed)
    i, a = np.arange(len(p)), np.clip(j, 1, len(d) - 2)
    l, m, r = edge[i, a - 1], edge[i, a], edge[i, a + 1]
    low = l - 2 * m + r
    off = d[a] + np.where(low < -1e-9, np.clip((l - r) / (2 * np.where(low < -1e-9, low, -1)), -1, 1), 0) * FINE
    for _ in range(2):
        q = np.pad(off, 1, mode="wrap" if closed else "edge")
        off = (q[:-2] + 2 * q[1:-1] + q[2:]) / 4
    return p + n * off[:, None], edge[i, j] / (edge[i, j] + FAINT)


def measure(plan_path) -> dict:
    """재기 계획 파일 → 사진에서 잰 파일의 내용."""
    plan = known(read(plan_path, PLAN), {"format", "photo", "lines", "points", "blur"}, "재기 계획")
    raw = photo(beside(plan_path, plan["photo"]))
    h, w = raw.shape[:2]
    img = blur(raw.astype("f4") / 255, float(plan.get("blur", 0.8)))
    out = {"format": SIGHT, "photo": str(beside(plan_path, plan["photo"])), "size": [w, h], "lines": {}, "points": {}, "warnings": []}
    for name, d in plan.get("lines", {}).items():
        where = f"lines.{name}"
        known(d, {"points", "closed", "reach", "stiff", "keep", "inside"}, where)
        rough = np.asarray(d.get("points", []), float)
        if rough.ndim != 2 or rough.shape[1] != 2 or len(rough) < 2:
            raise PhotoError("points는 [x, y] 두 개 이상이어야 합니다.", where)
        if (rough < 0).any() or (rough > [w - 1, h - 1]).any():
            raise PhotoError(f"사진({w} x {h}) 밖의 자리가 있습니다.", where)
        closed = bool(d.get("closed", False))
        if d.get("keep"):                                    # 가려져 짐작한 선은 옮기지 않는다
            p = line.spread(rough, STEP, closed)
            sure = np.full(len(p), 0.5)
        else:
            p, sure = snap(img, rough, float(d.get("reach", 6)), closed, float(d.get("stiff", 1)))
        moved = line.nearest(p, line.spread(rough, 0.5, closed))[1]
        out["lines"][name] = {"closed": closed, "points": np.round(p, 2).tolist(), "sure": np.round(sure, 2).tolist(),
                              "guess": bool(d.get("keep", False)), "moved": round(float(moved.mean()), 2), "inside": d.get("inside")}
        weak = float((sure < DOUBT).mean())
        if weak > 0.25 and not d.get("keep"):
            out["warnings"].append(f"{name}: 경계가 흐린 자리가 {weak:.0%}입니다. 크게 확대해 다시 보거나 keep으로 짐작임을 적으십시오.")
    for name, at in plan.get("points", {}).items():
        if len(at) != 2 or not (0 <= at[0] < w and 0 <= at[1] < h):
            raise PhotoError("사진 안의 [x, y]여야 합니다.", f"points.{name}")
        out["points"][name] = [float(at[0]), float(at[1])]
    return out
