"""2D 도형: 중심선 + 위치별 굵기 표 → 윤곽 폴리곤 (ARCHITECTURE.md D-01).

도형 파일 `drawsmith.shape/1`
    {"format": "drawsmith.shape/1",
     "shapes": [{"id": "arm.left.upper",
                 "axis": [[512, 300], [530, 420], [540, 520]],
                 "widths": [[0, 22, 18], [0.4, 19, 15], [1, 14, 13]],
                 "caps": ["round", "flat"]}]}

- `axis`: 중심선. 픽셀 좌표(x 오른쪽, y 아래) 점 2개 이상. 2개면 직선, 3개 이상이면 구심 Catmull-Rom
  곡선(`core.spline`, 동세 곡선과 같은 방식)이라 모든 점을 지난다.
- `widths`: `[t, a, b]` 행 목록. t는 축 길이 비율(0 ~ 1, 오름차순), a·b는 축에서 윤곽까지 거리(px).
  a는 화면에서 축이 나아가는 방향의 왼쪽, b는 오른쪽이다. `[t, w]`로 쓰면 양쪽이 같다.
  굵기 이름에 left/right를 쓰지 않는 것은 데이터의 left/right가 인물 기준이기 때문이다 (D-02).
  행 사이는 넘치지 않는 3차 보간(PCHIP, Fritsch-Carlson)으로 잇는다. 표 밖 t는 끝 행 값이다.
- `caps`: [시작, 끝] 뚜껑. "round"(볼록 길이 = 두 굵기 평균), "flat"(직선), 또는 볼록 길이(px) 숫자.
  하나만 쓰면 양 끝에 같이 쓴다. 기본 "round".

어떤 부위에 어떤 굵기를 쓸지는 부르는 쪽이 정한다. 도구는 모양 값을 갖지 않는다.
윤곽 점은 1/1024 px로 맞춘다 (D-06). 같은 입력이면 같은 점이 나온다.
"""
from __future__ import annotations

import math
import re

import numpy as np

from drawsmith.core.quant import quantize
from drawsmith.core.spline import Spline3

FORMAT = "drawsmith.shape/1"
SHAPE_KEYS = ("id", "axis", "widths", "caps")
ID_RE = re.compile(r"\S+")
MAX_ID_LENGTH = 200

STEP_PX = 2.0
"""축 표본 간격(px). 축 길이에 맞춰 표본 수를 정한다."""
MAX_SAMPLES = 4001
CAP_SAMPLES = 16
"""뚜껑 하나의 호를 나누는 칸 수."""


class GeometryError(Exception):
    """도형·폴리곤·선 입력 오류. `where`는 JSON 경로다 (예: `shapes[0].widths[2]`)."""

    def __init__(self, message: str, where: str = ""):
        super().__init__(f"{where}: {message}" if where else message)
        self.message = message
        self.where = where


class Outline:
    """도형 하나의 윤곽. `points`는 닫힌 폴리곤 (첫 점을 끝에 다시 쓰지 않음)."""

    def __init__(self, sid: str, points: np.ndarray, warnings: list[str]):
        self.id = sid
        self.points = points
        self.warnings = warnings

    def to_json(self) -> dict:
        return {"id": self.id, "points": self.points.tolist()}


# ---------- 입력 검사 ----------

def parse_shape_file(obj, where: str = "") -> list[dict]:
    """도형 파일을 검사하고 도형 목록을 돌려준다."""
    require_object(obj, where, ("format", "shapes"), required=("format", "shapes"))
    if obj["format"] != FORMAT:
        raise GeometryError(f"형식이 {FORMAT}이어야 합니다: {obj['format']!r}", join(where, "format"))
    shapes = obj["shapes"]
    here = join(where, "shapes")
    if not (isinstance(shapes, list) and shapes):
        raise GeometryError("도형 목록(1개 이상)이어야 합니다.", here)
    seen = set()
    for i, s in enumerate(shapes):
        check_shape(s, f"{here}[{i}]")
        if s["id"] in seen:
            raise GeometryError(f"ID가 겹칩니다: {s['id']!r}", f"{here}[{i}].id")
        seen.add(s["id"])
    return shapes


def check_shape(s, where: str) -> None:
    require_object(s, where, SHAPE_KEYS, required=("id", "axis", "widths"))
    check_id(s["id"], f"{where}.id")
    axis = s["axis"]
    if not (isinstance(axis, list) and len(axis) >= 2):
        raise GeometryError("[x, y] 점 2개 이상의 목록이어야 합니다.", f"{where}.axis")
    for j, p in enumerate(axis):
        check_point(p, f"{where}.axis[{j}]")
        if j and p[0] == axis[j - 1][0] and p[1] == axis[j - 1][1]:
            raise GeometryError(f"{j - 1}번 점과 같은 위치입니다.", f"{where}.axis[{j}]")
    rows = s["widths"]
    if not (isinstance(rows, list) and rows):
        raise GeometryError("[t, 굵기] 또는 [t, a, b] 행 목록(1개 이상)이어야 합니다.", f"{where}.widths")
    last = -math.inf
    for j, row in enumerate(rows):
        here = f"{where}.widths[{j}]"
        if not (isinstance(row, list) and len(row) in (2, 3) and all(is_number(v) for v in row)):
            raise GeometryError("[t, 굵기] 또는 [t, a, b] 숫자 목록이어야 합니다.", here)
        if not 0 <= row[0] <= 1:
            raise GeometryError(f"t는 0 이상 1 이하여야 합니다: {row[0]!r}", f"{here}[0]")
        if row[0] <= last:
            raise GeometryError("t는 앞 행보다 커야 합니다.", f"{here}[0]")
        last = row[0]
        for k, v in enumerate(row[1:], 1):
            if v < 0:
                raise GeometryError(f"굵기는 0 이상이어야 합니다: {v!r}", f"{here}[{k}]")
    if "caps" in s:
        caps = s["caps"]
        if isinstance(caps, list) and len(caps) not in (1, 2):
            raise GeometryError("뚜껑 하나 또는 [시작, 끝]이어야 합니다.", f"{where}.caps")
        items = caps if isinstance(caps, list) else [caps]
        for j, c in enumerate(items):
            here = f"{where}.caps[{j}]" if isinstance(caps, list) else f"{where}.caps"
            if not (c in ("round", "flat") or (is_number(c) and c >= 0)):
                raise GeometryError(f"\"round\", \"flat\" 또는 0 이상의 숫자여야 합니다: {c!r}", here)


def check_id(value, where: str) -> None:
    if not isinstance(value, str) or not ID_RE.fullmatch(value) or len(value) > MAX_ID_LENGTH:
        raise GeometryError(f"공백 없는 문자열(최대 {MAX_ID_LENGTH}자)이어야 합니다: {value!r}", where)


def check_point(p, where: str) -> None:
    if not (isinstance(p, list) and len(p) == 2 and all(is_number(v) for v in p)):
        raise GeometryError(f"[x, y] 유한한 숫자 두 개여야 합니다: {p!r}", where)


# ---------- 윤곽 계산 ----------

def outline(s: dict, where: str = "") -> Outline:
    """검사를 통과한 도형 하나의 윤곽."""
    axis = np.asarray(s["axis"], dtype=np.float64)
    try:
        curve = Spline3(np.column_stack([axis, np.zeros(len(axis))]))
    except ValueError as exc:
        raise GeometryError(str(exc), join(where, "axis")) from None
    n = int(min(MAX_SAMPLES, max(2, math.ceil(curve.length / STEP_PX) + 1)))
    t = np.linspace(0.0, 1.0, n)
    c = curve.at(t)[:, :2]
    tan = curve.tangent(t)[:, :2]
    tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-12)
    left = np.column_stack([tan[:, 1], -tan[:, 0]])     # y 아래 좌표에서 진행 방향 왼쪽
    wa, wb = widths_at(s["widths"], t)
    side_a = c + left * wa[:, None]
    side_b = c - left * wb[:, None]

    caps = s.get("caps", "round")
    caps = caps if isinstance(caps, list) else [caps]
    end_arc = _cap(c[-1], tan[-1], left[-1], wa[-1], wb[-1], caps[-1])
    start_arc = _cap(c[0], -tan[0], -left[0], wb[0], wa[0], caps[0])
    pts = dedupe(quantize(np.vstack([side_a, end_arc, side_b[::-1], start_arc])))

    sid = s["id"]
    warnings = [f"{sid}: 축 진행 방향 {name} 윤곽이 t {a:.2f}~{b:.2f}에서 접힙니다 (굵기가 축 곡률 반경보다 큼)"
                for name, side in (("왼쪽", side_a), ("오른쪽", side_b))
                for a, b in _folds(side, tan, t)]
    return Outline(sid, pts, warnings)


def outlines(shapes: list[dict], where: str = "shapes") -> list[Outline]:
    return [outline(s, f"{where}[{i}]") for i, s in enumerate(shapes)]


def widths_at(rows, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """굵기 표를 t에서 PCHIP 보간한 (a, b)."""
    x = np.array([r[0] for r in rows], dtype=np.float64)
    a = np.array([r[1] for r in rows], dtype=np.float64)
    b = np.array([r[2] if len(r) == 3 else r[1] for r in rows], dtype=np.float64)
    return pchip(x, a, t), pchip(x, b, t)


def pchip(x: np.ndarray, y: np.ndarray, xq: np.ndarray) -> np.ndarray:
    """단조 구간에서 넘치지 않는 3차 에르미트 보간 (Fritsch-Carlson). 범위 밖은 끝 값."""
    xq = np.clip(np.asarray(xq, dtype=np.float64), x[0], x[-1])
    if len(x) == 1:
        return np.full(xq.shape, y[0])
    h = np.diff(x)
    d = np.diff(y) / h
    m = np.zeros_like(y)
    if len(x) == 2:
        m[:] = d[0]
    else:
        for k in range(1, len(x) - 1):
            if d[k - 1] * d[k] > 0:
                w1, w2 = 2 * h[k] + h[k - 1], h[k] + 2 * h[k - 1]
                m[k] = (w1 + w2) / (w1 / d[k - 1] + w2 / d[k])
        m[0] = _end_slope(h[0], h[1], d[0], d[1])
        m[-1] = _end_slope(h[-1], h[-2], d[-1], d[-2])
    i = np.clip(np.searchsorted(x, xq, side="right") - 1, 0, len(x) - 2)
    s = (xq - x[i]) / h[i]
    h00, h10 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s
    h01, h11 = -2 * s**3 + 3 * s**2, s**3 - s**2
    return h00 * y[i] + h10 * h[i] * m[i] + h01 * y[i + 1] + h11 * h[i] * m[i + 1]


def _end_slope(h0, h1, d0, d1) -> float:
    m = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
    if m * d0 <= 0:
        return 0.0
    if d0 * d1 <= 0 and abs(m) > abs(3 * d0):
        return 3 * d0
    return m


def _cap(c, tan, left, wl, wr, kind) -> np.ndarray:
    """끝점 c에서 왼쪽 윤곽(wl)부터 바깥(tan 쪽)으로 돌아 오른쪽 윤곽(wr)까지 가는 호. 양 끝점은 뺀다."""
    bulge = 0.5 * (wl + wr) if kind == "round" else 0.0 if kind == "flat" else float(kind)
    if bulge == 0.0:
        return np.empty((0, 2))
    th = np.linspace(0.0, math.pi, CAP_SAMPLES + 1)[1:-1]
    cos, sin = np.cos(th), np.sin(th)
    across = np.where(cos >= 0, wl, wr) * cos
    return c + left * across[:, None] + tan * (bulge * sin)[:, None]


def _folds(side: np.ndarray, tan: np.ndarray, t: np.ndarray) -> list[tuple[float, float]]:
    """윤곽 구간이 축 진행 방향과 반대로 가는 t 범위들."""
    bad = (np.diff(side, axis=0) * (tan[:-1] + tan[1:])).sum(1) < 0
    out, k = [], 0
    while k < len(bad):
        if bad[k]:
            j = k
            while j + 1 < len(bad) and bad[j + 1]:
                j += 1
            out.append((float(t[k]), float(t[j + 1])))
            k = j + 1
        else:
            k += 1
    return out


# ---------- 공통 ----------

def dedupe(pts: np.ndarray) -> np.ndarray:
    """닫힌 폴리곤에서 이어서 겹치는 점을 뺀다."""
    keep = np.ones(len(pts), dtype=bool)
    keep[1:] = np.any(pts[1:] != pts[:-1], axis=1)
    pts = pts[keep]
    if len(pts) > 1 and np.all(pts[0] == pts[-1]):
        pts = pts[:-1]
    return pts


def require_object(obj, where: str, allowed, *, required) -> None:
    if not isinstance(obj, dict):
        raise GeometryError("객체여야 합니다.", where)
    for key in obj:
        if key not in allowed:
            raise GeometryError(f"모르는 키입니다 (가능: {', '.join(allowed)})", join(where, key))
    for key in required:
        if key not in obj:
            raise GeometryError("필수 키가 없습니다.", join(where, key))


def join(where: str, key: str) -> str:
    return f"{where}.{key}" if where else key


def is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
