"""화풍 파일의 체형 변형 (ARCHITECTURE.md D-20).

화풍 파일(`drawsmith.style/1`)은 아트 담당 스킬의 데이터다. 여기서는 그중 `body`(체형 변형)만 읽어
체형 파일 사본에 적용한다. 채색(`paint`)은 `light/paint.py`가 읽고, 다른 키는 보지 않는다. 값은 모두 파일 쪽이 정한다.

    {"format": "drawsmith.style/1",
     "body": {
       "lengths":  {"관절 이름 또는 glob": 배율},
       "sections": {"단면 키 또는 glob": 배율 또는 [front, back, out, in] 배율},
       "values":   [{"path": ["키", 번호, {"name": 관절}, ...], "mul": 배율} 또는 {"path": [...], "set": 값}]}}

- lengths: 골격 관절의 `length`(부모에서 그 관절까지 뼈 길이)에 곱한다. 뿌리는 length가 없어 고를 수 없다.
- sections: 단면표(`[[t, front, back, out, in], ...]`)는 t를 빼고 곱한다. 숫자 목록(예: 타원체 반지름)은 배율 하나만 받는다.
- values: 체형 파일 안 아무 값이나 경로로 골라 곱하거나 바꾼다. 경로의 `{"name": X}`는 목록에서 name이 X인 항목이다.
  뿌리 높이, landmarks처럼 lengths·sections로 못 고르는 값을 위한 것이다.
- 적용 순서: lengths → sections → values. 고른 것이 없는 이름·경로는 오류다 (오타를 잡는다).
"""
from __future__ import annotations

import copy
import fnmatch
import json
from pathlib import Path

STYLE_FORMAT = "drawsmith.style/1"
BODY_KEYS = {"lengths", "sections", "values"}


class StyleError(Exception):
    def __init__(self, message: str, where: str = ""):
        super().__init__(f"{where}: {message}" if where else message)
        self.message, self.where = message, where


def load(path: str | Path) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise StyleError(f"화풍 파일이 없습니다: {path}") from None
    except json.JSONDecodeError as exc:
        raise StyleError(f"화풍 파일이 JSON이 아닙니다: {exc.msg} (줄 {exc.lineno})") from None
    if not isinstance(data, dict) or data.get("format") != STYLE_FORMAT:
        raise StyleError(f"format이 {STYLE_FORMAT}이어야 합니다.", "format")
    return data


def _factor(v, where: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0:
        raise StyleError("배율은 0보다 큰 숫자여야 합니다.", where)
    return float(v)


def _match(names, pattern: str) -> list:
    return [n for n in names if n == pattern or fnmatch.fnmatchcase(n, pattern)]


def _step(node, key, where):
    if isinstance(key, dict) and set(key) == {"name"} and isinstance(node, list):
        hits = [x for x in node if isinstance(x, dict) and x.get("name") == key["name"]]
        if len(hits) != 1:
            raise StyleError(f"name이 {key['name']!r}인 항목이 {len(hits)}개입니다.", where)
        return hits[0]
    try:
        if isinstance(key, bool):
            raise TypeError
        return node[key]
    except (KeyError, IndexError, TypeError):
        raise StyleError(f"체형 파일에 없는 경로입니다: {key!r}", where) from None


def apply(body: dict, style: dict | None) -> tuple[dict, dict]:
    """체형 파일 사본에 화풍 체형 변형을 적용한다. → (새 체형 dict, {"lengths": n, "sections": n, "values": n})."""
    counts = {"lengths": 0, "sections": 0, "values": 0}
    if not style:
        return body, counts
    if not isinstance(style, dict) or style.get("format") != STYLE_FORMAT:
        raise StyleError(f"format이 {STYLE_FORMAT}이어야 합니다.", "format")
    spec = style.get("body", {})
    if not isinstance(spec, dict):
        raise StyleError("body는 객체여야 합니다.", "body")
    unknown = set(spec) - BODY_KEYS
    if unknown:
        raise StyleError(f"모르는 키입니다: {', '.join(sorted(unknown))}", "body")
    out = copy.deepcopy(body)

    lengths = spec.get("lengths", {})
    if not isinstance(lengths, dict):
        raise StyleError("lengths는 {관절: 배율} 객체여야 합니다.", "body.lengths")
    joints = out.get("skeleton", {}).get("joints", []) if isinstance(out.get("skeleton"), dict) else []
    with_len = {j["name"]: j for j in joints if isinstance(j, dict) and "length" in j and "name" in j}
    for pat, v in lengths.items():
        w = f"body.lengths.{pat}"
        k = _factor(v, w)
        hits = _match(with_len, pat)
        if not hits:
            raise StyleError("length가 있는 관절 중 맞는 이름이 없습니다.", w)
        for n in hits:
            with_len[n]["length"] = with_len[n]["length"] * k
            counts["lengths"] += 1

    sections = spec.get("sections", {})
    if not isinstance(sections, dict):
        raise StyleError("sections는 {키: 배율} 객체여야 합니다.", "body.sections")
    table = out.get("sections", {})
    for pat, v in sections.items():
        w = f"body.sections.{pat}"
        hits = _match(table, pat) if isinstance(table, dict) else []
        if not hits:
            raise StyleError("체형 파일 sections에 맞는 키가 없습니다.", w)
        if isinstance(v, list):
            if len(v) != 4:
                raise StyleError("면 배율은 [front, back, out, in] 4개여야 합니다.", w)
            ks = [_factor(x, f"{w}[{i}]") for i, x in enumerate(v)]
        else:
            ks = [_factor(v, w)] * 4
        for n in hits:
            val = table[n]
            if isinstance(val, list) and val and all(isinstance(r, list) and len(r) == 5 for r in val):
                table[n] = [[r[0], *(r[c + 1] * ks[c] for c in range(4))] for r in val]
            elif isinstance(val, list) and all(isinstance(x, (int, float)) for x in val):
                if len(set(ks)) != 1:
                    raise StyleError(f"단면표가 아닌 값({n})은 배율 하나만 받습니다.", w)
                table[n] = [x * ks[0] for x in val]
            elif isinstance(val, (int, float)) and not isinstance(val, bool):
                if len(set(ks)) != 1:
                    raise StyleError(f"숫자 값({n})은 배율 하나만 받습니다.", w)
                table[n] = val * ks[0]
            else:
                raise StyleError(f"곱할 수 없는 값입니다: {n}", w)
            counts["sections"] += 1

    values = spec.get("values", [])
    if not isinstance(values, list):
        raise StyleError("values는 목록이어야 합니다.", "body.values")
    for i, item in enumerate(values):
        w = f"body.values[{i}]"
        if not isinstance(item, dict) or "path" not in item or len(set(item) & {"mul", "set"}) != 1:
            raise StyleError("{path, mul} 또는 {path, set} 객체여야 합니다.", w)
        path = item["path"]
        if not isinstance(path, list) or not path:
            raise StyleError("path는 비어 있지 않은 목록이어야 합니다.", w + ".path")
        node = out
        for j, key in enumerate(path[:-1]):
            node = _step(node, key, f"{w}.path[{j}]")
        last = path[-1]
        cur = _step(node, last, f"{w}.path[{len(path) - 1}]")
        if isinstance(last, dict):
            raise StyleError("path 마지막은 키나 번호여야 합니다.", w + ".path")
        if "set" in item:
            node[last] = copy.deepcopy(item["set"])
        else:
            k = _factor(item["mul"], w + ".mul")
            if isinstance(cur, bool) or not isinstance(cur, (int, float)):
                raise StyleError("mul은 숫자 값에만 씁니다.", w)
            node[last] = cur * k
        counts["values"] += 1
    return out, counts
