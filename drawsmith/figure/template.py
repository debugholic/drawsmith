"""부위 템플릿 배치 (ARCHITECTURE.md D-22).

템플릿 파일(`drawsmith.template/1`)은 아트 담당 스킬의 데이터다. 이목구비, 손, 발·신발 같은 부위 도안을
부위 3D 틀(관절 위치와 회전으로 만든 원점과 축) 위의 점으로 적는다. 도구는 틀을 계산하고, 점을 카메라로
투영하고, 카메라를 등진 점을 뺀다. 무엇을 어떤 비례로 그릴지는 모두 파일 쪽이 정한다.

    {"format": "drawsmith.template/1",
     "frames": [...], "let": {...},                  # 덩어리 파일(drawsmith.masses/1)과 같은 식
     "parts": [{"id": "face",
                "frame": {"origin": 식, "x": 식, "up": 식} 또는 틀 이름,
                "scale": 1.0 또는 [sx, sy, sz],
                "surface": {"radii": [rx, ry, rz]},   # 선택. 겉면 점과 법선용 타원체
                "layer": "face",                       # 선택. 없으면 id 첫 마디
                "strokes": [{"id": "eye_l", "points": [[x, y, z] 또는 {"lon", "lat", "lift"}...],
                             "closed": false, "width": 1.2 또는 [..], "alpha": 0.9 또는 [..],
                             "cull": true, "brush": {...}, "note": "..."}]}]}

- 틀 좌표: x는 틀 x, y는 위, z는 앞 (front = x × up, 덩어리 파일 틀과 같음). `[x, y, z]`에 scale을 곱한다.
- 겉면 점 `{"lon": 도, "lat": 도, "lift": 수}`: 반지름 radii×scale 타원체 위. lon 0이 앞, +면 틀 x 쪽, lat +가 위.
  lift는 반지름에 더해 겉면에서 띄운다. 이웃한 두 겉면 점 사이는 경위도로 촘촘히 보간해 곡면을 따른다.
- 법선 있는 점 `{"p": [x, y, z], "n": [x, y, z]}`: 겉면이 타원체가 아닌 부위(신발 밑창 둘레, 손가락 마디)용. n은 틀 좌표 법선.
- cull: 겉면 점은 겉면 법선, `{p, n}` 점은 n, `[x, y, z]` 점은 틀 앞(z)이 카메라를 등지면 뺀다. 남은 구간마다 선을 나눈다.
"""
from __future__ import annotations

import math

import numpy as np

from drawsmith.figure import mass as fm

FORMAT = "drawsmith.template/1"
PART_KEYS = {"id", "frame", "scale", "surface", "layer", "strokes", "note"}
STROKE_KEYS = {"id", "points", "closed", "width", "alpha", "cull", "brush", "note", "layer", "source"}
SUBDIV = 8
"""이웃한 겉면 점 사이에 넣는 칸 수."""


class TemplateError(Exception):
    def __init__(self, message: str, where: str = ""):
        super().__init__(f"{where}: {message}" if where else message)
        self.message, self.where = message, where


def _frame(ev, fr, w):
    if isinstance(fr, str):
        f = ev.frames.get(fr)
        if f is None:
            raise TemplateError(f"틀이 없습니다: {fr!r}", w)
        return None, f
    if not isinstance(fr, dict) or set(fr) != {"origin", "x", "up"}:
        raise TemplateError("frame은 틀 이름이거나 {origin, x, up}이어야 합니다.", w)
    up = fm._unit(ev.vec(fr["up"], w + ".up"))
    x = fm._unit(fm._rej(ev.vec(fr["x"], w + ".x"), up))
    return ev.vec(fr["origin"], w + ".origin"), {"x": x, "up": up, "front": np.cross(x, up)}


def _scale(v, w):
    if isinstance(v, bool):
        raise TemplateError("scale은 숫자 또는 [sx, sy, sz]여야 합니다.", w)
    if isinstance(v, (int, float)):
        s = np.full(3, float(v))
    elif isinstance(v, list) and len(v) == 3 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
        s = np.asarray(v, dtype=np.float64)
    else:
        raise TemplateError("scale은 숫자 또는 [sx, sy, sz]여야 합니다.", w)
    if np.any(s <= 0):
        raise TemplateError("scale은 0보다 커야 합니다.", w)
    return s


def _local_points(stroke, radii, sc, w):
    """선 점 → (틀 좌표 (n, 3), 틀 법선 (n, 3), 원래 점 번호 (n,)). 겉면 점 사이는 보간한다."""
    pts = stroke.get("points")
    if not isinstance(pts, list) or len(pts) < 2:
        raise TemplateError("points는 점 2개 이상 목록이어야 합니다.", w + ".points")
    kinds = []
    for i, q in enumerate(pts):
        wq = f"{w}.points[{i}]"
        if isinstance(q, dict) and "p" in q:
            bad = set(q) - {"p", "n"}
            vec = lambda v: isinstance(v, list) and len(v) == 3 and all(
                isinstance(c, (int, float)) and not isinstance(c, bool) for c in v)
            if bad or not vec(q["p"]) or ("n" in q and not vec(q["n"])):
                raise TemplateError("법선 있는 점은 {p: [x, y, z], n: [x, y, z]}입니다.", wq)
            nv = np.asarray(q.get("n", [0, 0, 1]), dtype=np.float64)
            if not np.linalg.norm(nv) > 1e-9:
                raise TemplateError("n은 0 벡터일 수 없습니다.", wq)
            kinds.append(("p", (np.asarray(q["p"], dtype=np.float64) * sc, nv / sc / np.linalg.norm(nv / sc))))
        elif isinstance(q, dict):
            if radii is None:
                raise TemplateError("겉면 점을 쓰려면 부위에 surface.radii가 있어야 합니다.", wq)
            bad = set(q) - {"lon", "lat", "lift"}
            if bad or "lon" not in q or "lat" not in q:
                raise TemplateError("겉면 점은 {lon, lat, lift}입니다.", wq)
            vals = [q["lon"], q["lat"], q.get("lift", 0.0)]
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in vals):
                raise TemplateError("lon, lat, lift는 숫자여야 합니다.", wq)
            kinds.append(("s", tuple(float(v) for v in vals)))
        elif isinstance(q, list) and len(q) == 3 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in q):
            kinds.append(("p", (np.asarray(q, dtype=np.float64) * sc, np.array([0.0, 0.0, 1.0]))))
        else:
            raise TemplateError("점은 [x, y, z], {p, n} 또는 {lon, lat, lift}여야 합니다.", wq)

    def surf(lon, lat, lift):
        a, b = math.radians(lon), math.radians(lat)
        r = radii + lift
        p = np.array([r[0] * math.cos(b) * math.sin(a), r[1] * math.sin(b), r[2] * math.cos(b) * math.cos(a)])
        n = p / (r * r)
        return p, n / np.linalg.norm(n)

    P, N, idx = [], [], []
    seq = [(float(i), kv) for i, kv in enumerate(kinds)]
    if stroke.get("closed"):
        seq.append((float(len(kinds)), kinds[0]))
    for k, (iv, (t, v)) in enumerate(seq):
        if t == "s":
            if k > 0 and seq[k - 1][1][0] == "s":
                ju, (_, u) = seq[k - 1]
                for m in range(1, SUBDIV):
                    f = m / SUBDIV
                    p, n = surf(*(u[c] + (v[c] - u[c]) * f for c in range(3)))
                    P.append(p), N.append(n), idx.append(ju + (iv - ju) * f)
            p, n = surf(*v)
        else:
            p, n = v
        P.append(p), N.append(n), idx.append(iv)
    return np.array(P), np.array(N), np.array(idx)


def _per_point(v, idx, n_orig, closed, w):
    if isinstance(v, list):
        if len(v) != n_orig or any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in v):
            raise TemplateError(f"점마다 값이면 점 수({n_orig})만큼 숫자여야 합니다.", w)
        vals = list(map(float, v)) + ([float(v[0])] if closed else [])
        return np.interp(idx, np.arange(len(vals)), vals)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise TemplateError("숫자 또는 숫자 목록이어야 합니다.", w)
    return np.full(len(idx), float(v))


def place(spec: dict, positions: dict, body: dict, camera, px, side: str = "left",
          rotations: dict | None = None) -> list[dict]:
    """템플릿 → 그림 선 목록. px는 3D 점 (n, 3) → 픽셀 (n, 2). camera.forward로 등진 쪽을 정한다."""
    if not isinstance(spec, dict) or spec.get("format") != FORMAT:
        raise TemplateError(f"format이 {FORMAT}이어야 합니다.", "format")
    parts = spec.get("parts")
    if not isinstance(parts, list) or not parts:
        raise TemplateError("parts는 부위 목록이어야 합니다.", "parts")
    import json
    sides = ["left", "right"] if side == "both" else [side]
    fwd = np.asarray(camera.forward, dtype=np.float64)
    out: list[dict] = []
    seen: set = set()
    for sd in sides:
        ev = fm.Evaluator(positions, body, sd, rotations)
        try:
            fm._frames_and_lets(ev, spec)
        except KeyError as exc:
            raise TemplateError(f"필요한 키가 없습니다: {exc.args[0]}", "frames") from None
        except fm.MassError as exc:
            raise TemplateError(exc.message, exc.where) from None
        for i, part in enumerate(parts):
            w = f"parts[{i}]"
            if not isinstance(part, dict) or not isinstance(part.get("id"), str):
                raise TemplateError("id가 있는 객체여야 합니다.", w)
            bad = set(part) - PART_KEYS
            if bad:
                raise TemplateError(f"모르는 키입니다: {', '.join(sorted(bad))}", w)
            sided = "{side}" in json.dumps(part, ensure_ascii=False)
            if side == "both" and not sided and sd == "right":
                continue
            suffix = f".{sd}" if side == "both" and sided else ""
            try:
                origin, fr = _frame(ev, part.get("frame"), w + ".frame")
            except fm.MassError as exc:
                raise TemplateError(exc.message, exc.where) from None
            if origin is None:
                origin = np.zeros(3)
            R = np.stack([fr["x"], fr["up"], fr["front"]], 1)
            sc = _scale(part.get("scale", 1.0), w + ".scale")
            radii = None
            if "surface" in part:
                r = (part["surface"] or {}).get("radii") if isinstance(part["surface"], dict) else None
                if not (isinstance(r, list) and len(r) == 3 and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                                                   and v > 0 for v in r)):
                    raise TemplateError("surface.radii는 양수 3개여야 합니다.", w + ".surface.radii")
                radii = np.asarray(r, dtype=np.float64) * sc
            strokes = part.get("strokes")
            if not isinstance(strokes, list) or not strokes:
                raise TemplateError("strokes는 선 목록이어야 합니다.", w + ".strokes")
            for k, st in enumerate(strokes):
                ws = f"{w}.strokes[{k}]"
                if not isinstance(st, dict) or not isinstance(st.get("id"), str):
                    raise TemplateError("id가 있는 객체여야 합니다.", ws)
                bad = set(st) - STROKE_KEYS
                if bad:
                    raise TemplateError(f"모르는 키입니다: {', '.join(sorted(bad))}", ws)
                L, N, idx = _local_points(st, radii, sc, ws)
                closed = bool(st.get("closed"))
                n_orig = len(st["points"])
                width = _per_point(st.get("width", 1.0), idx, n_orig, closed, ws + ".width")
                alpha = _per_point(st.get("alpha", 0.9), idx, n_orig, closed, ws + ".alpha")
                X = origin + L @ R.T
                vis = np.ones(len(X), bool)
                if st.get("cull"):
                    vis = (N @ R.T) @ fwd < 0
                runs, s0 = [], None
                for j in range(len(X) + 1):
                    if j < len(X) and vis[j]:
                        s0 = j if s0 is None else s0
                    elif s0 is not None:
                        if j - s0 >= 2:
                            runs.append((s0, j))
                        s0 = None
                pix = px(X)
                base = f"{part['id']}/{st['id']}{suffix}"
                if base in seen:
                    raise TemplateError(f"선 ID가 겹칩니다: {base}", ws + ".id")
                seen.add(base)
                layer = st.get("layer") or part.get("layer") or part["id"].split("/")[0]
                source = dict(st.get("source") or {})
                source.setdefault("template", part["id"])
                if st.get("note"):
                    source.setdefault("note", st["note"])
                for m, (a, b) in enumerate(runs):
                    out.append({"id": base if len(runs) == 1 else f"{base}/{m}", "layer": layer,
                                "points": [[round(float(x), 2), round(float(y), 2)] for x, y in pix[a:b]],
                                "width": [round(float(v), 3) for v in width[a:b]],
                                "alpha": [round(float(v), 3) for v in alpha[a:b]],
                                "brush": st.get("brush", {}), "source": source})
    return out
