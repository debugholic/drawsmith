"""폴리곤 클리핑과 합집합 (ARCHITECTURE.md D-08).

- 폴리라인을 폴리곤 여러 개의 합집합 안 또는 밖으로 잘라 조각을 돌려준다 (`clip_polyline`, `clip_stroke`).
  선분을 폴리곤 변과 만나는 곳에서 나누고, 나눈 토막의 중점이 어느 폴리곤 안에 있는지 짝홀 규칙으로 본다.
- 폴리곤 합집합의 경계 고리를 돌려준다 (`union`). 각 폴리곤의 변을 다른 폴리곤 변과 만나는 곳에서 나누고,
  다른 폴리곤 안에 들지 않는 토막만 이어 붙인다. 측정의 포함·겹침(D-10)에도 쓴다.
- 무엇을 끊을지, 끊긴 끝을 어떻게 처리할지는 부르는 쪽이 정한다. 조각마다 원래 선의 호 길이 구간을 준다.

폴리곤 파일
- `drawsmith.polygons/1`: {"format": "drawsmith.polygons/1", "polygons": [{"id": ..., "points": [[x, y], ...]}]}.
  항목에 `closed: false`면 열린 선(D-24 `outline`), `kind`·`bone`은 설명값. 영역으로 쓰는 곳(`read_polygons`)은 열린 선을 뺀다.
  `drawsmith shape --json` 출력도 그대로 받는다 (`ok`, `command`, `warnings` 키는 무시).
- `drawsmith.shape/1` 도형 파일도 받는다. 윤곽을 계산해서 쓴다.

경계에 정확히 닿는 토막(폴리곤 변 위를 따라가는 선)은 안·밖이 정해지지 않는다. 결과는 결정적이지만 어느 쪽인지는 보장하지 않는다.
좌표는 1/1024 px로 맞춘다 (D-06).
"""
from __future__ import annotations

import copy

import numpy as np

from drawsmith.core.quant import quantize, to_fixed
from drawsmith.geometry import shape2d
from drawsmith.geometry.shape2d import GeometryError, check_id, check_point, is_number, join, require_object

POLYGONS_FORMAT = "drawsmith.polygons/1"
POLYGON_FILE_KEYS = ("format", "polygons", "ok", "command", "warnings", "camera")
POLYGON_ITEM_KEYS = ("id", "points", "closed", "kind", "bone")
PER_POINT_KEYS = ("width", "alpha")
EPS = 1e-12


# ---------- 폴리곤 읽기 ----------

def read_polygons(obj, where: str = "") -> list[tuple[str, np.ndarray]]:
    """폴리곤 파일 또는 도형 파일에서 (ID, 점 (M, 2)) 목록. 열린 선(`closed: false`, D-24)은 영역이 아니라서 뺀다."""
    return [(i, p) for i, p, closed in read_items(obj, where) if closed]


def read_items(obj, where: str = "") -> list[tuple[str, np.ndarray, bool]]:
    """폴리곤 파일 또는 도형 파일에서 (ID, 점 (M, 2), 닫힘) 목록. 열린 선은 점 2개 이상, 닫힌 선은 3개 이상."""
    if isinstance(obj, dict) and obj.get("format") == shape2d.FORMAT:
        shapes = shape2d.parse_shape_file(obj, where)
        return [(o.id, o.points, True) for o in shape2d.outlines(shapes, join(where, "shapes"))]
    require_object(obj, where, POLYGON_FILE_KEYS, required=("format", "polygons"))
    if obj["format"] != POLYGONS_FORMAT:
        raise GeometryError(f"형식이 {POLYGONS_FORMAT} 또는 {shape2d.FORMAT}이어야 합니다: {obj['format']!r}",
                            join(where, "format"))
    items = obj["polygons"]
    here = join(where, "polygons")
    if not (isinstance(items, list) and items):
        raise GeometryError("폴리곤 목록(1개 이상)이어야 합니다.", here)
    out = []
    for i, p in enumerate(items):
        w = f"{here}[{i}]"
        require_object(p, w, POLYGON_ITEM_KEYS, required=("id", "points"))
        check_id(p["id"], f"{w}.id")
        closed = p.get("closed", True)
        if not isinstance(closed, bool):
            raise GeometryError("closed는 참·거짓이어야 합니다.", f"{w}.closed")
        need = 3 if closed else 2
        pts = p["points"]
        if not (isinstance(pts, list) and len(pts) >= need):
            raise GeometryError(f"[x, y] 점 {need}개 이상의 목록이어야 합니다.", f"{w}.points")
        for j, q in enumerate(pts):
            check_point(q, f"{w}.points[{j}]")
        arr = shape2d.dedupe(np.asarray(pts, dtype=np.float64))
        if len(arr) < need:
            raise GeometryError(f"서로 다른 점이 {need}개 이상이어야 합니다.", f"{w}.points")
        out.append((p["id"], arr, closed))
    return out


# ---------- 포함 검사 ----------

def contains(poly: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """짝홀 규칙 점-다각형 포함 검사. poly (M, 2), pts (N, 2) → (N,) bool."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    x, y = pts[:, 0:1], pts[:, 1:2]
    x0, y0 = poly[None, :, 0], poly[None, :, 1]
    q = np.roll(poly, -1, axis=0)
    x1, y1 = q[None, :, 0], q[None, :, 1]
    straddle = (y0 > y) != (y1 > y)
    dy = np.where(straddle, y1 - y0, 1.0)
    xc = x0 + (y - y0) * (x1 - x0) / dy
    return (straddle & (x < xc)).sum(1) % 2 == 1


def contains_any(polys, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    hit = np.zeros(len(pts), dtype=bool)
    for p in polys:
        hit |= contains(p, pts)
    return hit


# ---------- 선분 교차 ----------

def _crossings(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray):
    """선분 a→b (N개)와 c→d (M개)가 만나는 매개변수. (s (N, M), u (N, M), 만남 (N, M))."""
    r = (b - a)[:, None, :]
    q = (d - c)[None, :, :]
    w = c[None, :, :] - a[:, None, :]
    den = r[..., 0] * q[..., 1] - r[..., 1] * q[..., 0]
    ok = np.abs(den) > EPS
    safe = np.where(ok, den, 1.0)
    s = (w[..., 0] * q[..., 1] - w[..., 1] * q[..., 0]) / safe
    u = (w[..., 0] * r[..., 1] - w[..., 1] * r[..., 0]) / safe
    hit = ok & (s >= 0) & (s <= 1) & (u >= 0) & (u <= 1)
    return s, u, hit


def _edges(poly: np.ndarray):
    return poly, np.roll(poly, -1, axis=0)


# ---------- 폴리라인 클리핑 ----------

def clip_polyline(points, polys, *, inside: bool) -> list[tuple[float, float]]:
    """남길 조각들의 꼭짓점 매개변수 구간 [(p0, p1), ...]. p는 점 번호 + 선분 안 비율 (0 ~ N-1)."""
    P = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(P) < 2:
        keep = bool(contains_any(polys, P)[0]) == inside if len(P) else False
        return [(0.0, 0.0)] if keep else []
    a, b = P[:-1], P[1:]
    cuts = [[] for _ in range(len(a))]
    for poly in polys:
        c, d = _edges(poly)
        s, _, hit = _crossings(a, b, c, d)
        for i, j in zip(*np.nonzero(hit)):
            cuts[i].append(float(s[i, j]))
    spans = []                                    # (p0, p1) 토막들
    for i in range(len(a)):
        ss = sorted(set([0.0, 1.0] + [v for v in cuts[i] if 0.0 < v < 1.0]))
        for s0, s1 in zip(ss[:-1], ss[1:]):
            spans.append((i + s0, i + s1))
    mids = np.array([_at(P, 0.5 * (p0 + p1)) for p0, p1 in spans])
    keep = contains_any(polys, mids) == inside
    pieces: list[list[float]] = []
    for (p0, p1), k in zip(spans, keep):
        if not k:
            continue
        if pieces and pieces[-1][1] == p0:
            pieces[-1][1] = p1
        else:
            pieces.append([p0, p1])
    return [(p0, p1) for p0, p1 in pieces]


def _at(P: np.ndarray, p: float) -> np.ndarray:
    i = min(int(np.floor(p)), len(P) - 2)
    f = p - i
    return P[i] * (1 - f) + P[i + 1] * f


def _piece_points(P: np.ndarray, p0: float, p1: float) -> tuple[np.ndarray, np.ndarray]:
    """구간의 점과 각 점의 매개변수. 양 끝은 잘린 점, 가운데는 원래 꼭짓점."""
    inner = [float(k) for k in range(int(np.floor(p0)) + 1, int(np.ceil(p1))) if p0 < k < p1]
    params = np.array([p0, *inner, p1])
    pts = np.array([_at(P, p) for p in params]) if len(P) > 1 else P[:1].copy()
    return pts, params


def _arc_fraction(P: np.ndarray, p: float) -> float:
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    total = float(seg.sum())
    if total <= 0:
        return 0.0
    i = min(int(np.floor(p)), len(seg) - 1)
    return float((seg[:i].sum() + (p - i) * seg[i]) / total)


# ---------- 선 클리핑 ----------

def check_stroke(s, where: str) -> int:
    """클리핑에 필요한 키만 본다. 나머지 키는 그대로 옮기고 `stroke add`가 검사한다."""
    if not isinstance(s, dict):
        raise GeometryError("객체여야 합니다.", where)
    for key in ("id", "points", "width"):
        if key not in s:
            raise GeometryError("필수 키가 없습니다.", join(where, key))
    check_id(s["id"], f"{where}.id")
    pts = s["points"]
    if not (isinstance(pts, list) and pts):
        raise GeometryError("[x, y] 목록(1개 이상)이어야 합니다.", f"{where}.points")
    for j, p in enumerate(pts):
        check_point(p, f"{where}.points[{j}]")
    n = len(pts)
    for key in PER_POINT_KEYS:
        if key not in s:
            continue
        v = s[key]
        values = v if isinstance(v, list) else [v]
        if isinstance(v, list) and len(v) != n:
            raise GeometryError(f"숫자 하나이거나 점 수({n})와 같은 길이의 목록이어야 합니다: 길이 {len(v)}",
                                f"{where}.{key}")
        for j, x in enumerate(values):
            if not is_number(x):
                raise GeometryError(f"숫자여야 합니다: {x!r}", f"{where}.{key}[{j}]" if isinstance(v, list)
                                    else f"{where}.{key}")
    return n


def clip_stroke(stroke: dict, polys, *, inside: bool) -> list[tuple[dict, list[float]]]:
    """선 하나를 잘라 (조각 선, [t0, t1]) 목록. t는 원래 선의 호 길이 비율.

    조각 ID는 `<원래 ID>:<번호>`. 점마다 적은 `width`·`alpha`는 잘린 점에서 선형 보간한다.
    나머지 키(layer, brush, source 등)는 그대로 옮긴다.
    """
    P = np.asarray(stroke["points"], dtype=np.float64)
    out = []
    for k, (p0, p1) in enumerate(clip_polyline(P, polys, inside=inside)):
        pts, params = _piece_points(P, p0, p1)
        piece = copy.deepcopy(stroke)
        piece["id"] = f"{stroke['id']}:{k}"
        piece["points"] = quantize(pts).tolist()
        for key in PER_POINT_KEYS:
            v = stroke.get(key)
            if isinstance(v, list):
                piece[key] = [float(x) for x in np.interp(params, np.arange(len(v)), np.asarray(v, float))]
        if len(P) > 1:
            span = [_arc_fraction(P, p0), _arc_fraction(P, p1)]
        else:
            span = [0.0, 1.0]
        out.append((piece, [round(x, 6) for x in span]))
    return out


# ---------- 합집합 ----------

ON_EDGE = 1e-6
"""점이 변 위에 있다고 보는 거리(px)."""


def union(polys) -> list[np.ndarray]:
    """폴리곤 합집합의 경계 고리들. 바깥 고리와 구멍 고리를 모두 돌려준다.

    폴리곤은 먼저 같은 방향(화면 y 아래 좌표에서 시계 방향, 부호 면적 > 0)으로 맞춘다.
    두 폴리곤의 변이 겹치면 방향이 같을 때 번호가 작은 쪽만 남기고, 반대일 때(맞닿은 경계) 둘 다 뺀다.
    고리 순서와 시작점은 입력 순서로 정해진다. 같은 입력이면 같은 결과다.
    """
    polys = [_oriented(np.asarray(p, dtype=np.float64)) for p in polys]
    pieces = []                                  # (시작 고정소수점, 끝 고정소수점, 시작 점)
    for i, A in enumerate(polys):
        a, b = _edges(A)
        cuts = [[] for _ in range(len(a))]
        for j, B in enumerate(polys):
            if i == j:
                continue
            c, d = _edges(B)
            s, u, hit = _crossings(a, b, c, d)
            for e, f in zip(*np.nonzero(hit)):
                cuts[e].append((float(s[e, f]), _meet(i, int(e), j, int(f), A, B, s[e, f], u[e, f])))
            for e in range(len(a)):                  # 겹친 변: 다른 폴리곤 꼭짓점이 이 변 위에 있으면 나눔
                for q in B[_on_segment(B, a[e], b[e])]:
                    cuts[e].append((_param(a[e], b[e], q), q))
        for e in range(len(a)):
            inner = sorted((x for x in cuts[e] if 0.0 < x[0] < 1.0), key=lambda x: x[0])
            pts = [(0.0, a[e])] + inner + [(1.0, b[e])]
            for (_, q0), (_, q1) in zip(pts[:-1], pts[1:]):
                q0, q1 = quantize(q0), quantize(q1)
                if np.all(q0 == q1) or not _keep(i, q0, q1, polys):
                    continue
                pieces.append((tuple(to_fixed(q0)), tuple(to_fixed(q1)), q0))
    return _chain(pieces)


def _keep(i: int, q0, q1, polys) -> bool:
    mid = 0.5 * (q0 + q1)
    direction = q1 - q0
    for j, B in enumerate(polys):
        if j == i:
            continue
        c, d = _edges(B)
        on = _point_on_edges(mid, c, d)
        if on.any():
            k = int(np.argmax(on))
            same = float(np.dot(direction, d[k] - c[k])) > 0
            if not same or j < i:
                return False
            continue
        if contains(B, mid)[0]:
            return False
    return True


def _oriented(P: np.ndarray) -> np.ndarray:
    signed = np.dot(P[:, 0], np.roll(P[:, 1], -1)) - np.dot(P[:, 1], np.roll(P[:, 0], -1))
    return P if signed >= 0 else P[::-1].copy()


def _point_on_edges(q, c, d) -> np.ndarray:
    r = d - c
    L2 = np.maximum((r * r).sum(1), EPS)
    t = np.clip(((q - c) * r).sum(1) / L2, 0.0, 1.0)
    return np.linalg.norm(c + r * t[:, None] - q, axis=1) < ON_EDGE


def _on_segment(P: np.ndarray, a, b) -> np.ndarray:
    """P의 점 중 선분 a→b 안쪽(양 끝 제외)에 놓인 것."""
    r = b - a
    L2 = float(r @ r)
    if L2 < EPS:
        return np.zeros(len(P), dtype=bool)
    t = ((P - a) @ r) / L2
    dist = np.linalg.norm(a + np.outer(t, r) - P, axis=1)
    return (dist < ON_EDGE) & (t > 0) & (t < 1)


def _param(a, b, q) -> float:
    r = b - a
    return float(((q - a) @ r) / (r @ r))


def _meet(i, e, j, f, A, B, s, u) -> np.ndarray:
    """두 변의 교점. 두 폴리곤 쪽에서 같은 값이 나오도록 번호가 작은 폴리곤의 변으로 계산한다."""
    if (i, e) < (j, f):
        p, q, t = A[e], A[(e + 1) % len(A)], s
    else:
        p, q, t = B[f], B[(f + 1) % len(B)], u
    return p + (q - p) * float(t)


def _chain(pieces) -> list[np.ndarray]:
    by_start: dict[tuple, list[int]] = {}
    for k, pc in enumerate(pieces):
        by_start.setdefault(pc[0], []).append(k)
    used = [False] * len(pieces)
    loops = []
    for k in range(len(pieces)):
        if used[k]:
            continue
        loop, cur = [], k
        while cur is not None and not used[cur]:
            used[cur] = True
            loop.append(pieces[cur][2])
            nxt = [m for m in by_start.get(pieces[cur][1], []) if not used[m]]
            cur = nxt[0] if nxt else None
        if len(loop) >= 3:
            loops.append(shape2d.dedupe(np.array(loop)))
    return loops


# ---------- 단면 (t46) ----------

def slice_polygon(poly: np.ndarray, a, b) -> dict:
    """선분 a→b가 폴리곤과 만나는 점과 안쪽 구간. 측정만 하고 기준값은 없다.

    crossings: 만난 점 (a에서 가까운 순), spans: 안쪽 구간 [시작점, 끝점, 길이],
    width: 안쪽 길이 합, extent: 첫 만남부터 마지막 만남까지 길이.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    length = float(np.hypot(*(b - a)))
    if length <= EPS:
        raise GeometryError("자르는 선의 길이가 0입니다.")
    c, d = _edges(poly)
    s, _, hit = _crossings(a[None, :], b[None, :], c, d)
    ts = np.unique(np.round(s[0][hit[0]] * length, 6)) / length
    pts = a[None, :] + ts[:, None] * (b - a)[None, :]
    spans = []
    for i in range(len(ts) - 1):
        mid = a + (ts[i] + ts[i + 1]) / 2 * (b - a)
        if contains(poly, mid[None, :])[0]:
            spans.append((pts[i], pts[i + 1], (ts[i + 1] - ts[i]) * length))
    q = quantize(pts) if len(pts) else pts
    return {
        "crossings": q.tolist(),
        "spans": [{"from": quantize(p).tolist(), "to": quantize(r).tolist(), "length": round(float(n), 3)}
                  for p, r, n in spans],
        "width": round(float(sum(n for _, _, n in spans)), 3),
        "extent": round(float((ts[-1] - ts[0]) * length), 3) if len(ts) >= 2 else 0.0,
    }
