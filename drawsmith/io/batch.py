"""명령 묶음 `drawsmith apply` (ARCHITECTURE.md D-16).

명령 파일 형식 `drawsmith.commands/1`:
{
  "format": "drawsmith.commands/1",
  "commands": [
    { "op": "layer.add", "id": "gesture", "visible": true },
    { "op": "stroke.add", "strokes": [ { "id": "...", "layer": "gesture", "points": [...], "width": 3 } ] },
    { "op": "stroke.remove", "ids": ["..."] },
    { "op": "landmark.set", "name": "heel.left", "at": [612.5, 1890.0] },
    { "op": "layer.set", "id": "gesture", "visible": false },
    { "op": "erase.prefix", "prefix": "line/arm.left" },
    { "op": "erase.ids", "ids": ["..."] },
    { "op": "erase.add", "erasers": [ { "id": "erase/arm.left/cut/0", "layers": ["line"], "points": [...], "width": 6 } ] }
  ]
}

명령은 순서대로 그림의 사본에 적용한다. 모두 성공했을 때만 저장하므로, 하나라도 실패하면 그림 파일은 그대로다.
오류의 `where`는 `commands[i]...` 형태라 몇 번째 명령이 틀렸는지 알 수 있다.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from drawsmith.drawing import document, edit
from drawsmith.drawing.document import DrawingError

FORMAT = "drawsmith.commands/1"

_OPS = {
    "stroke.add": (("strokes",), ()),
    "stroke.remove": (("ids",), ()),
    "landmark.set": (("name", "at"), ()),
    "layer.add": (("id",), ("visible",)),
    "layer.set": (("id", "visible"), ()),
    "erase.ids": (("ids",), ()),
    "erase.prefix": (("prefix",), ()),
    "erase.add": (("erasers",), ()),
    "curves.add": (("spec",), ()),
}


def load_commands(path) -> list[dict]:
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise DrawingError(f"명령 파일이 없습니다: {path}") from None
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DrawingError(f"JSON이 아닙니다: {exc.msg} (줄 {exc.lineno}, 칸 {exc.colno})") from None
    if not isinstance(data, dict):
        raise DrawingError("객체여야 합니다.", "")
    for key in data:
        if key not in ("format", "commands"):
            raise DrawingError("모르는 키입니다 (가능: format, commands)", key)
    if data.get("format") != FORMAT:
        raise DrawingError(f"형식이 {FORMAT!r}가 아닙니다: {data.get('format')!r}", "format")
    commands = data.get("commands")
    if not isinstance(commands, list):
        raise DrawingError("명령 목록이어야 합니다.", "commands")
    return commands


def apply_commands(doc, commands) -> tuple[dict, edit.EditResult]:
    """그림의 사본에 명령을 차례로 적용하고 (새 그림, 결과)를 돌려준다. 원본은 바꾸지 않는다."""
    work = copy.deepcopy(doc)
    total = edit.EditResult()
    for i, cmd in enumerate(commands):
        total = total.merge(_apply_one(work, cmd, f"commands[{i}]"))
    document.validate(work)
    return work, total


def apply_file(drawing_path, commands_path) -> edit.EditResult:
    """명령 파일을 그림 파일에 적용한다. 모두 성공하면 저장, 아니면 파일을 건드리지 않는다."""
    doc = document.load(drawing_path)
    commands = load_commands(commands_path)
    new_doc, result = apply_commands(doc, commands)
    document.save(new_doc, drawing_path)
    return result


def _apply_one(doc, cmd, where: str) -> edit.EditResult:
    if not isinstance(cmd, dict):
        raise DrawingError("명령 객체여야 합니다.", where)
    op = cmd.get("op")
    if op not in _OPS:
        raise DrawingError(f"모르는 명령입니다: {op!r} (가능: {', '.join(_OPS)})", f"{where}.op")
    required, optional = _OPS[op]
    for key in cmd:
        if key != "op" and key not in required + optional:
            raise DrawingError(f"모르는 키입니다 (가능: op, {', '.join(required + optional)})", f"{where}.{key}")
    for key in required:
        if key not in cmd:
            raise DrawingError("필수 키가 없습니다.", f"{where}.{key}")

    if op == "stroke.add":
        return edit.add_strokes(doc, cmd["strokes"], f"{where}.strokes")
    if op == "stroke.remove":
        return edit.remove_strokes(doc, cmd["ids"], f"{where}.ids")
    if op == "landmark.set":
        return edit.set_landmark(doc, cmd["name"], cmd["at"], where)
    if op == "layer.add":
        return edit.add_layer(doc, cmd["id"], cmd.get("visible", True), where)
    if op == "erase.ids":
        return edit.erase_items(doc, ids=cmd["ids"], where=where)
    if op == "erase.prefix":
        return edit.erase_items(doc, prefix=cmd["prefix"], where=where)
    if op == "erase.add":
        return edit.add_erasers(doc, cmd["erasers"], f"{where}.erasers")
    if op == "curves.add":
        return _add_curves(doc, cmd["spec"], f"{where}.spec")
    return edit.set_layer_visible(doc, cmd["id"], cmd["visible"], where)


def _add_curves(doc, spec, where: str) -> edit.EditResult:
    """선 계획(파일 경로 또는 객체)을 계산해 선을 넣는다. 같은 ID 선은 바꾼다."""
    from drawsmith.figure import curves

    base = Path(".")
    if isinstance(spec, str):
        path = Path(spec)
        try:
            spec = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise DrawingError(f"선 계획 파일이 없습니다: {path}", where) from None
        except json.JSONDecodeError as exc:
            raise DrawingError(f"선 계획 파일이 JSON이 아닙니다: {exc.msg}", where) from None
        base = path.resolve().parent
    try:
        strokes, _ = curves.evaluate(spec, base)
    except curves.CurveError as exc:
        raise DrawingError(exc.message, f"{where}.{exc.where}" if exc.where else where) from None
    ids = {s["id"] for s in strokes}
    doc["strokes"] = [s for s in doc["strokes"] if s["id"] not in ids]
    return edit.add_strokes(doc, strokes, where)
