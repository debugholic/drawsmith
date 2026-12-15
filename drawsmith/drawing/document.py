"""그림 파일 형식 `drawsmith.drawing/1` (ARCHITECTURE.md D-04).

그림 파일 하나가 그림 전체다: 캔버스, 레이어, 기준점, 선, 지우개 획, 라벨.
이 모듈은 형식 검사, 읽기, 쓰기만 한다. 편집은 `drawing.edit`, 명령 묶음은 `io.batch`가 한다.

형식 요점
- 선과 지우개 획은 도구가 매기는 `order`(0 이상 정수, 두 목록을 통틀어 하나)를 갖는다.
  그리는 순서는 `order` 오름차순이다. 지우개 획은 자기보다 `order`가 작은 같은 레이어 선에만 작용한다.
- 선·지우개 획 ID는 두 목록을 통틀어 하나여야 한다. ID 형식은 권장만 한다 (D-11).
- 선의 `width`, `alpha`는 숫자 하나(모든 점에 같은 값) 또는 점마다 값을 적은 목록이다. `alpha`를 빼면 1.0이다.
- `brush`, `source`는 부르는 쪽이 넣는 자유 JSON이다. 이 모듈은 객체인지만 본다.
- 모르는 키는 오류다 (오타를 일찍 잡기 위해).

쓰기는 같은 내용이면 같은 바이트다 (키 순서 고정, 숫자 목록은 한 줄). 임시 파일에 쓴 뒤 바꿔치기한다.
"""
from __future__ import annotations

import json
import math
import os
import re
import tempfile
from pathlib import Path

from drawsmith.core.reach import item_reach

FORMAT = "drawsmith.drawing/1"

NAME_RE = re.compile(r"[a-z][a-z0-9_]*")
LANDMARK_RE = re.compile(r"[a-z][a-z0-9_]*(?:\.[a-z0-9_]+)*")
ID_RE = re.compile(r"\S+")
MAX_ID_LENGTH = 200

TOP_KEYS = ("format", "canvas", "view", "layers", "landmarks", "strokes", "erasers", "labels")
REQUIRED_TOP_KEYS = ("format", "canvas", "layers", "landmarks", "strokes", "erasers", "labels")
"""`view`(그린 시점 이름)만 선택 키다. 실제 시점 이름인지는 check가 본다 (D-04)."""
CANVAS_KEYS = ("width", "height", "paper")
PAPER_KEYS = ("texture", "seed")
LAYER_KEYS = ("id", "visible")
STROKE_KEYS = ("id", "layer", "order", "points", "width", "alpha", "brush", "source")
ERASER_KEYS = ("id", "layers", "order", "points", "width", "strength", "mark", "source")
LABEL_KEYS = ("text", "at")


class DrawingError(ValueError):
    """그림 파일이나 편집 명령이 틀렸을 때. `where`는 틀린 위치(JSON 경로)다."""

    def __init__(self, message: str, where: str = ""):
        super().__init__(f"{where}: {message}" if where else message)
        self.message = message
        self.where = where


# ---------- 만들기 ----------

def new_drawing(width: int, height: int, *, paper: bool = False,
                layers: list[tuple[str, bool]] = (), view: str | None = None) -> dict:
    """빈 그림. layers는 (레이어 ID, 보임) 목록이다. view는 선택 시점 이름."""
    doc = {
        "format": FORMAT,
        "canvas": {"width": width, "height": height,
                   "paper": {"texture": True, "seed": "paper"} if paper else {"texture": False}},
        **({"view": view} if view is not None else {}),
        "layers": [{"id": lid, "visible": bool(vis)} for lid, vis in layers],
        "landmarks": {},
        "strokes": [],
        "erasers": [],
        "labels": [],
    }
    validate(doc)
    return doc


# ---------- 검사 ----------

def validate(doc) -> None:
    """그림 전체를 검사한다. 틀리면 DrawingError (where = JSON 경로)."""
    _require_object(doc, "", TOP_KEYS, required=REQUIRED_TOP_KEYS)
    if doc["format"] != FORMAT:
        raise DrawingError(f"형식이 {FORMAT!r}가 아닙니다: {doc['format']!r}", "format")
    _validate_canvas(doc["canvas"])
    if "view" in doc and not (isinstance(doc["view"], str) and NAME_RE.fullmatch(doc["view"])):
        raise DrawingError(f"시점 이름(영문 소문자, 숫자, _)이어야 합니다: {doc['view']!r}", "view")
    layer_ids = _validate_layers(doc["layers"])
    _validate_landmarks(doc["landmarks"])

    seen_ids: dict[str, str] = {}
    seen_orders: dict[int, str] = {}
    strokes = doc["strokes"]
    if not isinstance(strokes, list):
        raise DrawingError("목록이어야 합니다.", "strokes")
    for i, s in enumerate(strokes):
        validate_stroke(s, layer_ids, f"strokes[{i}]", with_order=True)
        _claim(s, f"strokes[{i}]", seen_ids, seen_orders)
    erasers = doc["erasers"]
    if not isinstance(erasers, list):
        raise DrawingError("목록이어야 합니다.", "erasers")
    for i, e in enumerate(erasers):
        _validate_eraser(e, layer_ids, f"erasers[{i}]")
        _claim(e, f"erasers[{i}]", seen_ids, seen_orders)
    labels = doc["labels"]
    if not isinstance(labels, list):
        raise DrawingError("목록이어야 합니다.", "labels")
    for i, lab in enumerate(labels):
        _require_object(lab, f"labels[{i}]", LABEL_KEYS, required=LABEL_KEYS)
        if not isinstance(lab["text"], str):
            raise DrawingError("문자열이어야 합니다.", f"labels[{i}].text")
        check_point(lab["at"], f"labels[{i}].at")


def validate_stroke(s, layer_ids, where: str, *, with_order: bool) -> None:
    """선 하나를 검사한다. with_order=False면 `order`가 없어야 한다 (도구가 매김)."""
    required = ("id", "layer", "points", "width") + (("order",) if with_order else ())
    allowed = STROKE_KEYS if with_order else tuple(k for k in STROKE_KEYS if k != "order")
    _require_object(s, where, allowed, required=required)
    check_id(s["id"], f"{where}.id")
    if s["layer"] not in layer_ids:
        raise DrawingError(f"없는 레이어입니다: {s['layer']!r} (있는 레이어: {', '.join(layer_ids) or '없음'})",
                           f"{where}.layer")
    if with_order:
        _check_order(s["order"], f"{where}.order")
    n = _check_points(s["points"], f"{where}.points")
    _check_per_point(s["width"], n, f"{where}.width", lo=0.0, hi=None)
    if "alpha" in s:
        _check_per_point(s["alpha"], n, f"{where}.alpha", lo=0.0, hi=1.0)
    for key in ("brush", "source"):
        if key in s and not isinstance(s[key], dict):
            raise DrawingError("객체여야 합니다.", f"{where}.{key}")


def check_id(value, where: str) -> None:
    if not isinstance(value, str) or not ID_RE.fullmatch(value) or len(value) > MAX_ID_LENGTH:
        raise DrawingError(f"ID는 공백 없는 문자열(최대 {MAX_ID_LENGTH}자)이어야 합니다: {value!r}", where)


def check_layer_id(value, where: str) -> None:
    if not isinstance(value, str) or not NAME_RE.fullmatch(value):
        raise DrawingError(f"레이어 ID는 소문자로 시작하는 [a-z0-9_] 이름이어야 합니다: {value!r}", where)


def check_landmark_name(value, where: str) -> None:
    if not isinstance(value, str) or not LANDMARK_RE.fullmatch(value):
        raise DrawingError(f"기준점 이름은 점으로 이은 소문자 이름이어야 합니다 (예: heel.left): {value!r}", where)


def check_point(value, where: str) -> None:
    if not (isinstance(value, list) and len(value) == 2 and all(_is_finite_number(v) for v in value)):
        raise DrawingError(f"[x, y] 유한한 숫자 두 개여야 합니다: {value!r}", where)


def _validate_canvas(c) -> None:
    _require_object(c, "canvas", CANVAS_KEYS, required=CANVAS_KEYS)
    for key in ("width", "height"):
        v = c[key]
        if not (isinstance(v, int) and not isinstance(v, bool) and v > 0):
            raise DrawingError(f"1 이상의 정수여야 합니다: {v!r}", f"canvas.{key}")
    p = c["paper"]
    _require_object(p, "canvas.paper", PAPER_KEYS, required=("texture",))
    if not isinstance(p["texture"], bool):
        raise DrawingError("true 또는 false여야 합니다.", "canvas.paper.texture")
    if "seed" in p and not isinstance(p["seed"], str):
        raise DrawingError("문자열이어야 합니다.", "canvas.paper.seed")


def _validate_layers(layers) -> list[str]:
    if not isinstance(layers, list):
        raise DrawingError("목록이어야 합니다.", "layers")
    ids: list[str] = []
    for i, layer in enumerate(layers):
        _require_object(layer, f"layers[{i}]", LAYER_KEYS, required=LAYER_KEYS)
        check_layer_id(layer["id"], f"layers[{i}].id")
        if layer["id"] in ids:
            raise DrawingError(f"레이어 ID가 겹칩니다: {layer['id']!r}", f"layers[{i}].id")
        if not isinstance(layer["visible"], bool):
            raise DrawingError("true 또는 false여야 합니다.", f"layers[{i}].visible")
        ids.append(layer["id"])
    return ids


def _validate_landmarks(lms) -> None:
    if not isinstance(lms, dict):
        raise DrawingError("객체여야 합니다.", "landmarks")
    for name, xy in lms.items():
        check_landmark_name(name, f"landmarks.{name}")
        check_point(xy, f"landmarks.{name}")


def _validate_eraser(e, layer_ids, where: str) -> None:
    validate_eraser(e, layer_ids, where, with_order=True)


def validate_eraser(e, layer_ids, where: str, *, with_order: bool) -> None:
    """지우개 획 하나를 검사한다 (D-15). with_order=False면 `order`가 없어야 한다 (도구가 매김)."""
    required = ("id", "layers", "points", "width") + (("order",) if with_order else ())
    allowed = ERASER_KEYS if with_order else tuple(k for k in ERASER_KEYS if k != "order")
    _require_object(e, where, allowed, required=required)
    check_id(e["id"], f"{where}.id")
    if with_order:
        _check_order(e["order"], f"{where}.order")
    if not (isinstance(e["layers"], list) and e["layers"]):
        raise DrawingError("레이어 ID 목록(1개 이상)이어야 합니다.", f"{where}.layers")
    for j, lid in enumerate(e["layers"]):
        if lid not in layer_ids:
            raise DrawingError(f"없는 레이어입니다: {lid!r}", f"{where}.layers[{j}]")
    _check_points(e["points"], f"{where}.points")
    if not (_is_finite_number(e["width"]) and e["width"] >= 0):
        raise DrawingError(f"0 이상의 숫자여야 합니다: {e['width']!r}", f"{where}.width")
    if "strength" in e and not (_is_finite_number(e["strength"]) and 0 <= e["strength"] <= 1):
        raise DrawingError(f"0~1 사이여야 합니다: {e['strength']!r}", f"{where}.strength")
    if len(set(e["layers"])) != len(e["layers"]):
        raise DrawingError("같은 레이어가 두 번 있습니다.", f"{where}.layers")
    if "mark" in e and not isinstance(e["mark"], bool):
        raise DrawingError("true 또는 false여야 합니다.", f"{where}.mark")
    if "source" in e and not isinstance(e["source"], dict):
        raise DrawingError("객체여야 합니다.", f"{where}.source")


def _claim(item, where, seen_ids, seen_orders) -> None:
    if item["id"] in seen_ids:
        raise DrawingError(f"ID가 겹칩니다: {item['id']!r} (먼저 나온 곳: {seen_ids[item['id']]})", f"{where}.id")
    if item["order"] in seen_orders:
        raise DrawingError(f"order가 겹칩니다: {item['order']} (먼저 나온 곳: {seen_orders[item['order']]})",
                           f"{where}.order")
    seen_ids[item["id"]] = where
    seen_orders[item["order"]] = where


def _require_object(obj, where: str, allowed, *, required) -> None:
    if not isinstance(obj, dict):
        raise DrawingError("객체여야 합니다.", where)
    for key in obj:
        if key not in allowed:
            raise DrawingError(f"모르는 키입니다 (가능: {', '.join(allowed)})", f"{where}.{key}" if where else key)
    for key in required:
        if key not in obj:
            raise DrawingError("필수 키가 없습니다.", f"{where}.{key}" if where else key)


def _check_order(v, where: str) -> None:
    if not (isinstance(v, int) and not isinstance(v, bool) and v >= 0):
        raise DrawingError(f"0 이상의 정수여야 합니다: {v!r}", where)


def _check_points(points, where: str) -> int:
    if not (isinstance(points, list) and points):
        raise DrawingError("[x, y] 목록(1개 이상)이어야 합니다.", where)
    for j, p in enumerate(points):
        check_point(p, f"{where}[{j}]")
    return len(points)


def _check_per_point(value, n: int, where: str, *, lo: float, hi: float | None) -> None:
    values = value if isinstance(value, list) else [value]
    if isinstance(value, list) and len(value) != n:
        raise DrawingError(f"숫자 하나이거나 점 수({n})와 같은 길이의 목록이어야 합니다: 길이 {len(value)}", where)
    for j, v in enumerate(values):
        here = f"{where}[{j}]" if isinstance(value, list) else where
        if not _is_finite_number(v) or v < lo or (hi is not None and v > hi):
            rng = f"{lo}~{hi}" if hi is not None else f"{lo} 이상"
            raise DrawingError(f"{rng}의 숫자여야 합니다: {v!r}", here)


def _is_finite_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


# ---------- 계산 ----------

def stroke_bbox(item) -> list[float]:
    """선(또는 지우개 획)이 덮을 수 있는 범위 [x0, y0, x1, y1]. 점 범위에 닿는 범위(`core.reach.item_reach`)를 더한다.

    닿는 범위는 브러시 흔들림, 필압 떨림 굵기 상한, 안티에일리어싱을 포함한다 (D-07).
    """
    xs = [p[0] for p in item["points"]]
    ys = [p[1] for p in item["points"]]
    pad = item_reach(item)
    return [min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad]


def union_bbox(boxes) -> list[float] | None:
    boxes = [b for b in boxes if b is not None]
    if not boxes:
        return None
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]


def next_order(doc) -> int:
    orders = [item["order"] for key in ("strokes", "erasers") for item in doc[key]]
    return max(orders) + 1 if orders else 0


# ---------- 읽기와 쓰기 ----------

def load(path) -> dict:
    """그림 파일을 읽고 검사한다."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise DrawingError(f"그림 파일이 없습니다: {path}") from None
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DrawingError(f"JSON이 아닙니다: {exc.msg} (줄 {exc.lineno}, 칸 {exc.colno})") from None
    validate(doc)
    return doc


def save(doc, path) -> None:
    """검사한 뒤 같은 폴더의 임시 파일에 쓰고 바꿔치기한다. 중간에 실패해도 원래 파일은 그대로다."""
    validate(doc)
    path = Path(path)
    data = dumps(doc).encode("utf-8")
    fd, tmp = tempfile.mkstemp(dir=path.parent or ".", prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def dumps(doc) -> str:
    """같은 내용이면 같은 문자열. 키는 형식에 정한 순서, 숫자 목록과 점 목록은 한 줄."""
    return _encode(_ordered(doc), 0) + "\n"


_KEY_ORDER = {
    "": TOP_KEYS, "canvas": CANVAS_KEYS, "paper": PAPER_KEYS, "layer": LAYER_KEYS,
    "stroke": STROKE_KEYS, "eraser": ERASER_KEYS, "label": LABEL_KEYS,
}


def _ordered(doc) -> dict:
    def pick(obj, kind):
        keys = _KEY_ORDER[kind]
        return {k: obj[k] for k in keys if k in obj}

    out = pick(doc, "")
    out["canvas"] = pick(doc["canvas"], "canvas")
    out["canvas"]["paper"] = pick(doc["canvas"]["paper"], "paper")
    out["layers"] = [pick(x, "layer") for x in doc["layers"]]
    out["landmarks"] = dict(doc["landmarks"])
    out["strokes"] = [pick(x, "stroke") for x in doc["strokes"]]
    out["erasers"] = [pick(x, "eraser") for x in doc["erasers"]]
    out["labels"] = [pick(x, "label") for x in doc["labels"]]
    return out


def _is_flat(v) -> bool:
    """한 줄로 쓸 값: 숫자 목록, 또는 숫자 목록의 목록."""
    if not isinstance(v, list):
        return False
    return all(_is_finite_number(x) or (isinstance(x, list) and all(_is_finite_number(y) for y in x)) for x in v)


def _encode(v, depth: int) -> str:
    pad, inner = "  " * depth, "  " * (depth + 1)
    if isinstance(v, dict):
        if not v:
            return "{}"
        items = [f"{inner}{json.dumps(k, ensure_ascii=False)}: {_encode(x, depth + 1)}" for k, x in v.items()]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(v, list):
        if not v or _is_flat(v):
            return json.dumps(v, ensure_ascii=False, separators=(", ", ": "))
        return "[\n" + ",\n".join(inner + _encode(x, depth + 1) for x in v) + "\n" + pad + "]"
    return json.dumps(v, ensure_ascii=False, allow_nan=False)
