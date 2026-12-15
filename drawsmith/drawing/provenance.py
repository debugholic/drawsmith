"""선 출처 조회의 데이터 부분 (ARCHITECTURE.md D-11, t22).

출처 내용(`source`)은 부르는 쪽이 넣는다. 이 모듈은 그림 파일에서 ID로 선이나 지우개 획을 찾아
도구가 아는 정보(종류, 레이어, 순서, 보임)를 붙인다. 픽셀이 필요한 부분(덮은 지우개 획, `--at`)은
`render/trace.py`가 한다 (drawing 층은 render에 의존하지 않는다).
"""
from __future__ import annotations

from drawsmith.drawing.document import DrawingError


def find(doc, item_id: str, where: str = "선ID") -> tuple[str, dict]:
    """ID로 ("stroke" | "eraser", 항목)을 찾는다. 없으면 DrawingError."""
    for kind, key in (("stroke", "strokes"), ("eraser", "erasers")):
        for item in doc[key]:
            if item["id"] == item_id:
                return kind, item
    raise DrawingError(f"없는 선·지우개 획 ID입니다: {item_id!r}", where)


def record(doc, kind: str, item) -> dict:
    """조회 결과의 기본 항목. `source`가 없으면 None."""
    visible = {layer["id"]: layer["visible"] for layer in doc["layers"]}
    out = {"id": item["id"], "kind": kind, "order": item["order"]}
    if kind == "stroke":
        out["layer"] = item["layer"]
        out["visible"] = visible[item["layer"]]
    else:
        out["layers"] = list(item["layers"])
        out["strength"] = float(item.get("strength", 1.0))
        out["mark"] = bool(item.get("mark", False))
    out["source"] = item.get("source")
    return out
