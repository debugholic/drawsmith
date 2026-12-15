"""그림 파일 편집 (ARCHITECTURE.md D-04, D-16).

편집 함수는 그림(dict)을 그 자리에서 바꾸고 `EditResult`를 돌려준다.
- `changed`: 바뀐 선 ID, 기준점 이름, 레이어 ID
- `bbox`: 픽셀이 바뀔 수 있는 범위 [x0, y0, x1, y1]. 픽셀이 안 바뀌면 None

실패하면 DrawingError를 내고 그림은 바꾸지 않는다.
지우개 (D-15): `erase_items`(ID·접두어로 선이나 지우개 획 빼기), `add_erasers`(지우개 획 넣기).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

from drawsmith.drawing.document import (
    DrawingError, check_landmark_name, check_layer_id, check_point, next_order,
    stroke_bbox, union_bbox, validate_eraser, validate_stroke,
)


@dataclass
class EditResult:
    changed: list[str] = field(default_factory=list)
    bbox: list[float] | None = None

    def merge(self, other: "EditResult") -> "EditResult":
        return EditResult(self.changed + other.changed, union_bbox([self.bbox, other.bbox]))

    def to_json(self) -> dict:
        return {"changed": list(self.changed), "bbox": self.bbox}


def _sub(where: str, key: str) -> str:
    return f"{where}.{key}" if where else key


def _layer_ids(doc) -> list[str]:
    return [layer["id"] for layer in doc["layers"]]


def _all_ids(doc) -> set[str]:
    return {item["id"] for key in ("strokes", "erasers") for item in doc[key]}


def add_strokes(doc, strokes, where: str = "strokes") -> EditResult:
    """선을 넣는다. `order`는 도구가 매긴다 (넣은 순서대로 맨 뒤). ID가 겹치면 오류."""
    if isinstance(strokes, dict):
        strokes = [strokes]
    if not (isinstance(strokes, list) and strokes):
        raise DrawingError("선 객체 또는 선 목록(1개 이상)이어야 합니다.", where)
    layer_ids = _layer_ids(doc)
    taken = _all_ids(doc)
    for i, s in enumerate(strokes):
        here = f"{where}[{i}]"
        validate_stroke(s, layer_ids, here, with_order=False)
        if s["id"] in taken:
            raise DrawingError(f"ID가 이미 있습니다: {s['id']!r}", f"{here}.id")
        taken.add(s["id"])
    order = next_order(doc)
    added = []
    for i, s in enumerate(strokes):
        item = copy.deepcopy(s)
        item["order"] = order + i
        added.append(item)
    doc["strokes"].extend(added)
    return EditResult([s["id"] for s in added], union_bbox(stroke_bbox(s) for s in added))


def remove_strokes(doc, ids, where: str = "ids") -> EditResult:
    """선 ID로 선을 뺀다. 없는 ID는 오류."""
    if isinstance(ids, str):
        ids = [ids]
    if not (isinstance(ids, list) and ids and all(isinstance(x, str) for x in ids)):
        raise DrawingError("선 ID 목록(1개 이상)이어야 합니다.", where)
    by_id = {s["id"]: s for s in doc["strokes"]}
    for i, sid in enumerate(ids):
        if sid not in by_id:
            raise DrawingError(f"없는 선 ID입니다: {sid!r}", f"{where}[{i}]")
    if len(set(ids)) != len(ids):
        raise DrawingError("같은 ID가 두 번 있습니다.", where)
    gone = set(ids)
    bbox = union_bbox(stroke_bbox(by_id[sid]) for sid in ids)
    doc["strokes"] = [s for s in doc["strokes"] if s["id"] not in gone]
    return EditResult(list(ids), bbox)


def set_landmark(doc, name, at, where: str = "") -> EditResult:
    """기준점을 넣거나 옮긴다. 기준점은 렌더되지 않으므로 bbox는 None."""
    check_landmark_name(name, _sub(where, "name"))
    check_point(at, _sub(where, "at"))
    landmarks = dict(doc["landmarks"])
    landmarks[name] = [at[0], at[1]]
    doc["landmarks"] = dict(sorted(landmarks.items()))
    return EditResult([name], None)


def add_layer(doc, layer_id, visible: bool = True, where: str = "") -> EditResult:
    """레이어를 맨 위에 더한다. 레이어 ID가 겹치면 오류."""
    check_layer_id(layer_id, _sub(where, "id"))
    if layer_id in _layer_ids(doc):
        raise DrawingError(f"레이어가 이미 있습니다: {layer_id!r}", _sub(where, "id"))
    if not isinstance(visible, bool):
        raise DrawingError("true 또는 false여야 합니다.", _sub(where, "visible"))
    doc["layers"].append({"id": layer_id, "visible": visible})
    return EditResult([layer_id], None)


def set_layer_visible(doc, layer_id, visible, where: str = "") -> EditResult:
    """레이어를 보이거나 숨긴다. bbox는 그 레이어 선 전체 (보임이 실제로 바뀔 때만)."""
    layer = next((x for x in doc["layers"] if x["id"] == layer_id), None)
    if layer is None:
        raise DrawingError(f"없는 레이어입니다: {layer_id!r} (있는 레이어: {', '.join(_layer_ids(doc)) or '없음'})",
                           _sub(where, "id"))
    if not isinstance(visible, bool):
        raise DrawingError("true 또는 false여야 합니다.", _sub(where, "visible"))
    if layer["visible"] == visible:
        return EditResult([layer_id], None)
    layer["visible"] = visible
    bbox = union_bbox(stroke_bbox(s) for s in doc["strokes"] if s["layer"] == layer_id)
    return EditResult([layer_id], bbox)


def add_erasers(doc, erasers, where: str = "erasers") -> EditResult:
    """지우개 획을 넣는다. `order`는 도구가 매긴다 (넣은 순서대로 맨 뒤). ID가 겹치면 오류.

    지우개 획은 자기보다 먼저 그은(`order`가 작은) 대상 레이어 선에만 작용한다.
    """
    if isinstance(erasers, dict):
        erasers = [erasers]
    if not (isinstance(erasers, list) and erasers):
        raise DrawingError("지우개 획 객체 또는 목록(1개 이상)이어야 합니다.", where)
    layer_ids = _layer_ids(doc)
    taken = _all_ids(doc)
    for i, e in enumerate(erasers):
        here = f"{where}[{i}]"
        validate_eraser(e, layer_ids, here, with_order=False)
        if e["id"] in taken:
            raise DrawingError(f"ID가 이미 있습니다: {e['id']!r}", f"{here}.id")
        taken.add(e["id"])
    order = next_order(doc)
    added = []
    for i, e in enumerate(erasers):
        item = copy.deepcopy(e)
        item["order"] = order + i
        added.append(item)
    doc["erasers"].extend(added)
    return EditResult([e["id"] for e in added], union_bbox(stroke_bbox(e) for e in added))


def erase_items(doc, *, ids=None, prefix=None, where: str = "") -> EditResult:
    """선 단위 지우기. ID 목록이나 ID 접두어로 선과 지우개 획을 그림 파일에서 뺀다 (둘 중 하나만).

    선과 지우개 획은 ID 공간이 하나라 둘 다 뺄 수 있다. 맞는 것이 없으면 오류.
    """
    if (ids is None) == (prefix is None):
        raise DrawingError("ids와 prefix 중 하나만 주어야 합니다.", where)
    items = [(key, item) for key in ("strokes", "erasers") for item in doc[key]]
    if prefix is not None:
        here = _sub(where, "prefix")
        if not (isinstance(prefix, str) and prefix):
            raise DrawingError("빈 문자열이 아닌 접두어여야 합니다.", here)
        hit = [item["id"] for _, item in items if item["id"].startswith(prefix)]
        if not hit:
            raise DrawingError(f"이 접두어로 시작하는 선·지우개 획이 없습니다: {prefix!r}", here)
    else:
        here = _sub(where, "ids")
        if isinstance(ids, str):
            ids = [ids]
        if not (isinstance(ids, list) and ids and all(isinstance(x, str) for x in ids)):
            raise DrawingError("ID 목록(1개 이상)이어야 합니다.", here)
        known = {item["id"] for _, item in items}
        for i, x in enumerate(ids):
            if x not in known:
                raise DrawingError(f"없는 선·지우개 획 ID입니다: {x!r}", f"{here}[{i}]")
        if len(set(ids)) != len(ids):
            raise DrawingError("같은 ID가 두 번 있습니다.", here)
        hit = list(ids)
    gone = set(hit)
    bbox = union_bbox(stroke_bbox(item) for _, item in items if item["id"] in gone)
    for key in ("strokes", "erasers"):
        doc[key] = [item for item in doc[key] if item["id"] not in gone]
    return EditResult(hit, bbox)
