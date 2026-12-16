"""측정식 평가 (ARCHITECTURE.md D-10). `drawsmith measure` 본체이자 규칙 파일 `measure`의 평가기.

측정식은 선언형 JSON이다. 임의 코드를 실행하지 않는다. 값은 그림 파일 데이터(기준점, 선 점)에서만 읽고
렌더 픽셀은 보지 않는다. 숨긴 레이어 선도 읽는다. 단위는 픽셀, 화면 y는 아래가 +다.

참조
- 점: `"lm:<이름>"`(기준점), `"stroke:<ID>:start"` / `"stroke:<ID>:end"`(선 끝점), `[x, y]`,
  또는 점을 내는 식(`point`, `centroid`).
- 점 묶음: `"stroke:<ID>"`(선 하나의 점), `"strokes:<접두어>"`(ID가 접두어로 시작하는 선들의 점),
  `"layer:<ID>"`(레이어 선들의 점), `"landmarks:<접두어>"`(이름이 접두어로 시작하는 기준점), 점 참조 목록,
  또는 묶음·다각형을 내는 식(`hull`).
- 다각형: `hull` 식, `"stroke:<ID>"`(선을 닫힌 고리로 봄), 점 참조 3개 이상 목록.
- 숫자: 숫자 그대로 또는 숫자를 내는 식.

연산 (`op`)
- `point`: `landmark` 또는 `stroke` + `at`(`start`, `end`, 호 길이 비율 0~1) → 점
- `distance`, `dx`, `dy`: `from`, `to` → 숫자. dx = to.x − from.x, dy = to.y − from.y
- `angle`: `from`, `to` → 방향각(도, 0 = 화면 오른쪽, 90 = 화면 위, (−180, 180]).
  `a`, `at`, `b` → at에서 잰 사이각(도, 0~180)
- `offset`: `point`, `from`, `to` → point가 from → to 직선에서 벗어난 수직 거리(부호 있음).
  from → to 방향을 화면에서 시계 방향으로 90° 돌린 쪽이 + (위로 향한 직선이면 화면 오른쪽이 +)
- `ratio`: `a`, `b` → a / b
- `centroid`: `items`([{`at`: 점, `weight`: 숫자}, ...]) 또는 `of`(점 묶음, 같은 가중치) → 점
- `hull`: `of`(점 묶음) → 다각형
- `contains`: `polygon`, `points`(점 하나 또는 묶음) → 모든 점이 안에 있으면 참
- `overlap`: `a`, `b`(다각형) → 겹친 넓이(px²)
- `bbox`: `of`(점 묶음), `get`(`x0`, `y0`, `x1`, `y1`, `width`, `height`, 빼면 사각형) → 숫자 또는 사각형
- `count`: `strokes`(접두어), `layer`(레이어 ID). 둘 다 선택 → 선 개수
- `bend`: `of`(점 묶음, 보통 선 하나), `get`(`corner_deg` 꺾임, `crowd_deg` 몰림, `shelf_px` 선반,
  `concave_px` 오목), 선택 `scale`(1H당 px, 기본 165), `closed`(참이면 닫힌 고리로 봄) → 숫자
- `reversals`: `of` → 굽음 방향이 뒤집힌 횟수
- `join`: `of`(이은 선), `base`(바탕 선), 선택 `get`(`start`, `end`, 빼면 둘 중 큰 값) → 이음 꺾임(도)

결과 숫자와 좌표는 소수 6자리로 반올림한다 (D-06). 규칙 판정도 반올림한 값으로 한다.
근거는 실제로 읽은 기준점 이름과 선 ID다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from drawsmith.geometry import measure2d

DIGITS = 6
BBOX_PARTS = ("x0", "y0", "x1", "y1", "width", "height")

_OPS = {
    "point": ((), ("landmark", "stroke", "at")),
    "distance": (("from", "to"), ()),
    "dx": (("from", "to"), ()),
    "dy": (("from", "to"), ()),
    "offset": (("point", "from", "to"), ()),
    "angle": ((), ("from", "to", "a", "at", "b")),
    "ratio": (("a", "b"), ()),
    "centroid": ((), ("items", "of")),
    "hull": (("of",), ()),
    "contains": (("polygon", "points"), ()),
    "overlap": (("a", "b"), ()),
    "bbox": (("of",), ("get",)),
    "count": ((), ("strokes", "layer")),
    "bend": (("of", "get"), ("scale", "closed")),
    "reversals": (("of",), ()),
    "join": (("of", "base"), ("get",)),
}
OPS = tuple(_OPS)


class MeasureError(ValueError):
    """측정식 오류. `where`는 식 안의 JSON 경로다 (예: `a.from`)."""

    def __init__(self, message: str, where: str = ""):
        super().__init__(f"{where}: {message}" if where else message)
        self.message = message
        self.where = where


@dataclass
class Value:
    kind: str
    """number, bool, point, points, polygon, bbox"""
    value: object

    def to_json(self):
        if self.kind == "bool":
            return bool(self.value)
        if self.kind == "number":
            return _round(self.value)
        return np.round(np.asarray(self.value, dtype=np.float64), DIGITS).tolist()


@dataclass
class Evidence:
    landmarks: set = field(default_factory=set)
    strokes: set = field(default_factory=set)

    def to_json(self) -> dict:
        return {"landmarks": sorted(self.landmarks), "strokes": sorted(self.strokes)}


def evaluate(doc: dict, expr, where: str = "") -> tuple[Value, Evidence]:
    """그림(dict)에서 측정식을 평가한다. 틀리면 MeasureError."""
    ctx = _Context(doc)
    v = ctx.eval(expr, where)
    if v.kind == "number":
        v = Value("number", _round(v.value))
    return v, ctx.evidence


def _round(x) -> float:
    r = round(float(x), DIGITS)
    return 0.0 if r == 0 else r


def _join(where: str, key) -> str:
    if isinstance(key, int):
        return f"{where}[{key}]"
    return f"{where}.{key}" if where else key


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


class _Context:
    def __init__(self, doc):
        self.doc = doc
        self.strokes = {s["id"]: s for s in doc["strokes"]}
        self.evidence = Evidence()

    # ---------- 식 ----------

    def eval(self, expr, where: str) -> Value:
        if not isinstance(expr, dict):
            raise MeasureError("측정식 객체({\"op\": ...})여야 합니다.", where)
        op = expr.get("op")
        if op not in _OPS:
            raise MeasureError(f"모르는 연산입니다: {op!r} (가능: {', '.join(OPS)})", _join(where, "op"))
        required, optional = _OPS[op]
        for key in expr:
            if key != "op" and key not in required + optional:
                raise MeasureError(f"모르는 키입니다 (가능: op, {', '.join(required + optional)})", _join(where, key))
        for key in required:
            if key not in expr:
                raise MeasureError("필수 키가 없습니다.", _join(where, key))
        return getattr(self, "_op_" + op)(expr, where)

    def _op_point(self, e, w):
        if ("landmark" in e) == ("stroke" in e):
            raise MeasureError("landmark와 stroke 중 하나만 줘야 합니다.", w)
        if "landmark" in e:
            if "at" in e:
                raise MeasureError("landmark에는 at을 쓰지 않습니다.", _join(w, "at"))
            return Value("point", self._landmark(e["landmark"], _join(w, "landmark")))
        s = self._stroke(e["stroke"], _join(w, "stroke"))
        at = e.get("at", "start")
        here = _join(w, "at")
        if at == "start":
            return Value("point", np.asarray(s["points"][0], dtype=np.float64))
        if at == "end":
            return Value("point", np.asarray(s["points"][-1], dtype=np.float64))
        if _is_number(at) and 0 <= at <= 1:
            return Value("point", measure2d.point_along(s["points"], at))
        raise MeasureError(f"start, end 또는 0~1 숫자여야 합니다: {at!r}", here)

    def _op_distance(self, e, w):
        return Value("number", measure2d.distance(self.point(e["from"], _join(w, "from")),
                                                  self.point(e["to"], _join(w, "to"))))

    def _op_dx(self, e, w):
        a, b = self.point(e["from"], _join(w, "from")), self.point(e["to"], _join(w, "to"))
        return Value("number", float(b[0] - a[0]))

    def _op_dy(self, e, w):
        a, b = self.point(e["from"], _join(w, "from")), self.point(e["to"], _join(w, "to"))
        return Value("number", float(b[1] - a[1]))

    def _op_offset(self, e, w):
        p, a, b = (self.point(e[k], _join(w, k)) for k in ("point", "from", "to"))
        try:
            return Value("number", measure2d.offset(p, a, b))
        except ValueError as exc:
            raise MeasureError(str(exc), w) from None

    def _op_angle(self, e, w):
        direction = "from" in e or "to" in e
        interior = any(k in e for k in ("a", "at", "b"))
        if direction == interior:
            raise MeasureError("from·to(방향각) 또는 a·at·b(사이각) 중 한 가지만 줘야 합니다.", w)
        keys = ("from", "to") if direction else ("a", "at", "b")
        for key in keys:
            if key not in e:
                raise MeasureError("필수 키가 없습니다.", _join(w, key))
        pts = [self.point(e[k], _join(w, k)) for k in keys]
        try:
            deg = measure2d.direction_deg(*pts) if direction else measure2d.interior_deg(*pts)
        except ValueError as exc:
            raise MeasureError(str(exc), w) from None
        return Value("number", deg)

    def _op_ratio(self, e, w):
        a, b = self.number(e["a"], _join(w, "a")), self.number(e["b"], _join(w, "b"))
        if b == 0:
            raise MeasureError("분모가 0입니다.", _join(w, "b"))
        return Value("number", a / b)

    def _op_centroid(self, e, w):
        if ("items" in e) == ("of" in e):
            raise MeasureError("items와 of 중 하나만 줘야 합니다.", w)
        if "of" in e:
            pts = self.points(e["of"], _join(w, "of"))
            weights = np.ones(len(pts))
        else:
            items, here = e["items"], _join(w, "items")
            if not (isinstance(items, list) and items):
                raise MeasureError("[{\"at\": 점, \"weight\": 숫자}, ...] 목록(1개 이상)이어야 합니다.", here)
            pts, weights = [], []
            for i, it in enumerate(items):
                wi = _join(here, i)
                if not isinstance(it, dict) or set(it) - {"at", "weight"} or "at" not in it:
                    raise MeasureError("{\"at\": 점, \"weight\": 숫자} 객체여야 합니다.", wi)
                pts.append(self.point(it["at"], _join(wi, "at")))
                weight = self.number(it.get("weight", 1.0), _join(wi, "weight"))
                if weight < 0:
                    raise MeasureError(f"가중치는 0 이상이어야 합니다: {weight}", _join(wi, "weight"))
                weights.append(weight)
        try:
            return Value("point", measure2d.centroid(pts, weights))
        except ValueError as exc:
            raise MeasureError(str(exc), w) from None

    def _op_hull(self, e, w):
        try:
            return Value("polygon", measure2d.hull(self.points(e["of"], _join(w, "of"))))
        except ValueError as exc:
            raise MeasureError(str(exc), _join(w, "of")) from None

    def _op_contains(self, e, w):
        poly = self.polygon(e["polygon"], _join(w, "polygon"))
        ref, here = e["points"], _join(w, "points")
        pts = [self.point(ref, here)] if self._looks_like_point(ref) else self.points(ref, here)
        return Value("bool", measure2d.contains_all(poly, np.asarray(pts)))

    def _op_overlap(self, e, w):
        return Value("number", measure2d.overlap_area(self.polygon(e["a"], _join(w, "a")),
                                                      self.polygon(e["b"], _join(w, "b"))))

    def _op_bbox(self, e, w):
        box = measure2d.bbox(self.points(e["of"], _join(w, "of")))
        get = e.get("get")
        if get is None:
            return Value("bbox", box)
        if get not in BBOX_PARTS:
            raise MeasureError(f"모르는 값입니다: {get!r} (가능: {', '.join(BBOX_PARTS)})", _join(w, "get"))
        x0, y0, x1, y1 = box
        return Value("number", {"x0": x0, "y0": y0, "x1": x1, "y1": y1,
                                "width": x1 - x0, "height": y1 - y0}[get])

    def _op_count(self, e, w):
        prefix, layer = e.get("strokes"), e.get("layer")
        if prefix is not None and not isinstance(prefix, str):
            raise MeasureError("선 ID 접두어(문자열)여야 합니다.", _join(w, "strokes"))
        if layer is not None:
            self._layer(layer, _join(w, "layer"))
        found = [s["id"] for s in self.doc["strokes"]
                 if (prefix is None or s["id"].startswith(prefix)) and (layer is None or s["layer"] == layer)]
        self.evidence.strokes.update(found)
        return Value("number", float(len(found)))

    def _op_bend(self, e, w):
        from drawsmith.figure import curve as cv

        keys = ("corner_deg", "crowd_deg", "shelf_px", "concave_px")
        if e["get"] not in keys:
            raise MeasureError(f"모르는 값입니다: {e['get']!r} (가능: {', '.join(keys)})", _join(w, "get"))
        P = self.points(e["of"], _join(w, "of"))
        if e.get("closed"):
            P = np.vstack([P, P[:1]])
        scale = self.number(e.get("scale", 165), _join(w, "scale"))
        try:
            return Value("number", float(cv.bend(P, scale, 3.0)[e["get"]]))
        except ValueError as exc:
            raise MeasureError(str(exc), _join(w, "of")) from None

    def _op_reversals(self, e, w):
        from drawsmith.figure import curve as cv

        return Value("number", float(cv.reversals(self.points(e["of"], _join(w, "of")), 3.0)))

    def _op_join(self, e, w):
        from drawsmith.figure import curve as cv

        a, b = cv.join_deg(self.points(e["of"], _join(w, "of")), self.points(e["base"], _join(w, "base")))
        get = e.get("get")
        if get not in (None, "start", "end"):
            raise MeasureError(f"모르는 값입니다: {get!r} (가능: start, end)", _join(w, "get"))
        return Value("number", float({"start": a, "end": b}.get(get, max(a, b))))

    # ---------- 참조 ----------

    def number(self, ref, where: str) -> float:
        if _is_number(ref):
            return float(ref)
        if isinstance(ref, dict):
            v = self.eval(ref, where)
            if v.kind == "number":
                return float(v.value)
            raise MeasureError(f"숫자를 내는 식이어야 합니다 (이 식은 {v.kind})", where)
        raise MeasureError(f"숫자 또는 측정식이어야 합니다: {ref!r}", where)

    def point(self, ref, where: str) -> np.ndarray:
        if isinstance(ref, str):
            if ref.startswith("lm:"):
                return self._landmark(ref[3:], where)
            if ref.startswith("stroke:"):
                sid, _, end = ref[len("stroke:"):].rpartition(":")
                if end not in ("start", "end") or not sid:
                    raise MeasureError("선 끝점은 'stroke:<ID>:start' 또는 'stroke:<ID>:end'입니다.", where)
                pts = self._stroke(sid, where)["points"]
                return np.asarray(pts[0] if end == "start" else pts[-1], dtype=np.float64)
            raise MeasureError(f"점 참조는 'lm:<이름>', 'stroke:<ID>:start|end', [x, y], 식입니다: {ref!r}", where)
        if isinstance(ref, list) and len(ref) == 2 and all(_is_number(v) for v in ref):
            return np.asarray(ref, dtype=np.float64)
        if isinstance(ref, dict):
            v = self.eval(ref, where)
            if v.kind == "point":
                return np.asarray(v.value, dtype=np.float64)
            raise MeasureError(f"점을 내는 식이어야 합니다 (이 식은 {v.kind})", where)
        raise MeasureError(f"점 참조여야 합니다: {ref!r}", where)

    def points(self, ref, where: str) -> np.ndarray:
        if isinstance(ref, str):
            kind, _, name = ref.partition(":")
            if kind == "stroke":
                return np.asarray(self._stroke(name, where)["points"], dtype=np.float64)
            if kind == "strokes":
                found = [s for s in self.doc["strokes"] if s["id"].startswith(name)]
                if not found:
                    raise MeasureError(f"ID가 {name!r}로 시작하는 선이 없습니다.", where)
                return self._stroke_points(found)
            if kind == "layer":
                self._layer(name, where)
                found = [s for s in self.doc["strokes"] if s["layer"] == name]
                if not found:
                    raise MeasureError(f"레이어에 선이 없습니다: {name!r}", where)
                return self._stroke_points(found)
            if kind == "landmarks":
                names = sorted(n for n in self.doc["landmarks"] if n.startswith(name))
                if not names:
                    raise MeasureError(f"이름이 {name!r}로 시작하는 기준점이 없습니다.", where)
                self.evidence.landmarks.update(names)
                return np.asarray([self.doc["landmarks"][n] for n in names], dtype=np.float64)
            raise MeasureError("점 묶음 참조는 'stroke:<ID>', 'strokes:<접두어>', 'layer:<ID>', "
                               f"'landmarks:<접두어>', 점 목록, 식입니다: {ref!r}", where)
        if isinstance(ref, list):
            if not ref or self._looks_like_point(ref):
                raise MeasureError("점 참조 목록(1개 이상)이어야 합니다.", where)
            return np.asarray([self.point(r, _join(where, i)) for i, r in enumerate(ref)])
        if isinstance(ref, dict):
            v = self.eval(ref, where)
            if v.kind in ("points", "polygon"):
                return np.asarray(v.value, dtype=np.float64)
            if v.kind == "point":
                return np.asarray([v.value], dtype=np.float64)
            raise MeasureError(f"점 묶음을 내는 식이어야 합니다 (이 식은 {v.kind})", where)
        raise MeasureError(f"점 묶음 참조여야 합니다: {ref!r}", where)

    def polygon(self, ref, where: str) -> np.ndarray:
        if isinstance(ref, dict):
            v = self.eval(ref, where)
            if v.kind != "polygon":
                raise MeasureError(f"다각형을 내는 식(hull)이어야 합니다 (이 식은 {v.kind})", where)
            return np.asarray(v.value, dtype=np.float64)
        if isinstance(ref, str) and not ref.startswith("stroke:"):
            raise MeasureError(f"다각형 참조는 hull 식, 'stroke:<ID>', 점 3개 이상 목록입니다: {ref!r}", where)
        pts = self.points(ref, where)
        if len(np.unique(pts, axis=0)) < 3:
            raise MeasureError("다각형에는 서로 다른 점이 3개 이상 필요합니다.", where)
        return pts

    # ---------- 그림 데이터 ----------

    @staticmethod
    def _looks_like_point(ref) -> bool:
        return (isinstance(ref, list) and len(ref) == 2 and all(_is_number(v) for v in ref)) or \
            (isinstance(ref, str) and (ref.startswith("lm:") or
                                       (ref.startswith("stroke:") and ref.endswith((":start", ":end")))))

    def _landmark(self, name, where: str) -> np.ndarray:
        if not isinstance(name, str) or name not in self.doc["landmarks"]:
            raise MeasureError(f"없는 기준점입니다: {name!r}", where)
        self.evidence.landmarks.add(name)
        return np.asarray(self.doc["landmarks"][name], dtype=np.float64)

    def _stroke(self, sid, where: str) -> dict:
        if not isinstance(sid, str) or sid not in self.strokes:
            raise MeasureError(f"없는 선 ID입니다: {sid!r}", where)
        self.evidence.strokes.add(sid)
        return self.strokes[sid]

    def _layer(self, lid, where: str) -> None:
        ids = [layer["id"] for layer in self.doc["layers"]]
        if lid not in ids:
            raise MeasureError(f"없는 레이어입니다: {lid!r} (있는 레이어: {', '.join(ids) or '없음'})", where)

    def _stroke_points(self, found) -> np.ndarray:
        self.evidence.strokes.update(s["id"] for s in found)
        return np.concatenate([np.asarray(s["points"], dtype=np.float64) for s in found])
