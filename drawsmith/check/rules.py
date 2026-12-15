"""규칙 파일 `drawsmith.rule/1` 읽기와 평가 (ARCHITECTURE.md D-10). `drawsmith check` 본체.

규칙 내용은 도구에 없다. 규칙 파일 하나에 규칙 하나이고, 폴더를 주면 그 아래 `*.json`을 모두 읽는다
(하위 폴더 포함, 상대 경로 순). 모든 파일이 규칙 파일이어야 한다.

{
  "format": "drawsmith.rule/1",
  "id": "R-002", "category": "비례", "source": "시트 03 지적",
  "applies": { "views": ["any"] }, "cross_check": ["R-003"],
  "measure": { "op": "ratio", "a": {...}, "b": {...} },
  "expect": { "min": 1.4, "max": 1.6 },
  "targets": ["drawings/walk__male_7_5__side.drawing.json"]
}
- 필수: format, id, measure, expect. 나머지는 선택이다 (`applies`를 빼면 모든 시점).
- `expect`: 숫자 측정은 `min`·`max` 중 하나 이상(경계 포함), 참/거짓 측정은 `is`.
- `applies.views`: 시점 이름 목록(`geometry/camera.py` VIEWS) 또는 `["any"]`.
- `cross_check`: 교차 검증 규칙 ID 목록. 함께 읽은 규칙에 없으면 경고만 낸다.
- `targets`: 회귀 대상 그림 경로 목록. 형식만 본다 (실행은 스킬과 `regress` 몫).

판정 (`status`): `pass` 통과, `fail` 위반, `n/a` 해당 없음(시점이 안 맞음), `error` 측정 실패
(없는 기준점, 0으로 나눔, 시점 정보 없음 등). 규칙 파일 형식 오류는 판정 전에 RuleError로 끝난다.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from drawsmith.check.expr import MeasureError, evaluate
from drawsmith.check.report import STATUSES, label
from drawsmith.geometry.camera import VIEWS

FORMAT = "drawsmith.rule/1"
RULE_KEYS = ("format", "id", "category", "source", "applies", "cross_check", "measure", "expect", "targets")
REQUIRED = ("format", "id", "measure", "expect")
ANY = "any"
ID_RE = re.compile(r"\S+")


class RuleError(ValueError):
    """규칙 파일 형식 오류. `where`는 파일 경로와 JSON 경로다 (예: `rules/R-002.json:expect.min`)."""

    def __init__(self, message: str, where: str = ""):
        super().__init__(f"{where}: {message}" if where else message)
        self.message = message
        self.where = where


@dataclass
class Rule:
    data: dict
    path: str

    @property
    def id(self) -> str:
        return self.data["id"]


@dataclass
class Result:
    rule: Rule
    status: str
    value: object = None
    kind: str | None = None
    evidence: dict | None = None
    reason: str | None = None
    where: str | None = None

    def to_json(self) -> dict:
        d = self.rule.data
        out = {"id": d["id"], "file": self.rule.path, "status": self.status,
               "value": self.value, "expect": d["expect"],
               "evidence": self.evidence or {"landmarks": [], "strokes": []}}
        for key in ("category", "source"):
            if key in d:
                out[key] = d[key]
        if self.reason is not None:
            out["reason"] = self.reason
        if self.where is not None:
            out["where"] = self.where
        out["label"] = label(self)
        return out


# ---------- 읽기 ----------

def load_rules(path) -> list[Rule]:
    """규칙 파일 하나 또는 폴더. 규칙 ID가 겹치면 RuleError."""
    path = Path(path)
    if path.is_dir():
        files = sorted(path.rglob("*.json"), key=lambda p: p.relative_to(path).as_posix())
        if not files:
            raise RuleError(f"폴더에 규칙 파일(*.json)이 없습니다: {path}")
    elif path.exists():
        files = [path]
    else:
        raise RuleError(f"규칙 파일·폴더가 없습니다: {path}")
    rules, seen = [], {}
    for f in files:
        rule = Rule(parse_rule(_read(f), str(f)), str(f))
        if rule.id in seen:
            raise RuleError(f"규칙 ID가 겹칩니다: {rule.id!r} (먼저 나온 곳: {seen[rule.id]})", f"{f}:id")
        seen[rule.id] = str(f)
        rules.append(rule)
    return rules


def _read(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuleError(f"JSON이 아닙니다: {exc.msg} (줄 {exc.lineno}, 칸 {exc.colno})", str(path)) from None


def parse_rule(obj, name: str = "") -> dict:
    """규칙 하나의 형식을 검사하고 그대로 돌려준다. 측정식 내용은 평가할 때 검사한다."""
    w = (lambda key: f"{name}:{key}") if name else (lambda key: key)
    if not isinstance(obj, dict):
        raise RuleError("객체여야 합니다.", name)
    for key in obj:
        if key not in RULE_KEYS:
            raise RuleError(f"모르는 키입니다 (가능: {', '.join(RULE_KEYS)})", w(key))
    for key in REQUIRED:
        if key not in obj:
            raise RuleError("필수 키가 없습니다.", w(key))
    if obj["format"] != FORMAT:
        raise RuleError(f"형식이 {FORMAT!r}가 아닙니다: {obj['format']!r}", w("format"))
    _check_id(obj["id"], w("id"))
    for key in ("category", "source"):
        if key in obj and not isinstance(obj[key], str):
            raise RuleError("문자열이어야 합니다.", w(key))
    if "applies" in obj:
        _check_applies(obj["applies"], w("applies"))
    if "cross_check" in obj:
        _check_string_list(obj["cross_check"], w("cross_check"), ids=True)
    if "targets" in obj:
        _check_string_list(obj["targets"], w("targets"), ids=False)
    if not isinstance(obj["measure"], dict):
        raise RuleError("측정식 객체여야 합니다.", w("measure"))
    _check_expect(obj["expect"], w("expect"))
    return obj


def _check_id(v, where):
    if not (isinstance(v, str) and ID_RE.fullmatch(v) and len(v) <= 200):
        raise RuleError(f"공백 없는 문자열(최대 200자)이어야 합니다: {v!r}", where)


def _check_applies(a, where):
    if not isinstance(a, dict):
        raise RuleError("객체여야 합니다.", where)
    for key in a:
        if key != "views":
            raise RuleError("모르는 키입니다 (가능: views)", f"{where}.{key}")
    views = a.get("views")
    if not (isinstance(views, list) and views):
        raise RuleError("시점 이름 목록(1개 이상)이어야 합니다.", f"{where}.views")
    for i, v in enumerate(views):
        if v != ANY and v not in VIEWS:
            raise RuleError(f"모르는 시점입니다: {v!r} (가능: {ANY}, {', '.join(VIEWS)})", f"{where}.views[{i}]")
    if ANY in views and len(views) > 1:
        raise RuleError(f"{ANY!r}는 혼자 써야 합니다.", f"{where}.views")


def _check_string_list(v, where, *, ids):
    if not isinstance(v, list):
        raise RuleError("문자열 목록이어야 합니다.", where)
    for i, x in enumerate(v):
        if ids:
            _check_id(x, f"{where}[{i}]")
        elif not (isinstance(x, str) and x):
            raise RuleError(f"빈 문자열이 아닌 경로여야 합니다: {x!r}", f"{where}[{i}]")


def _check_expect(e, where):
    if not isinstance(e, dict):
        raise RuleError("객체여야 합니다.", where)
    for key in e:
        if key not in ("min", "max", "is"):
            raise RuleError("모르는 키입니다 (가능: min, max, is)", f"{where}.{key}")
    if "is" in e:
        if len(e) > 1:
            raise RuleError("is는 min, max와 함께 쓰지 않습니다.", where)
        if not isinstance(e["is"], bool):
            raise RuleError("true 또는 false여야 합니다.", f"{where}.is")
        return
    if not e:
        raise RuleError("min, max 중 하나 이상 또는 is가 있어야 합니다.", where)
    for key in ("min", "max"):
        if key in e and not _is_number(e[key]):
            raise RuleError(f"숫자여야 합니다: {e[key]!r}", f"{where}.{key}")
    if "min" in e and "max" in e and e["min"] > e["max"]:
        raise RuleError(f"min({e['min']})이 max({e['max']})보다 큽니다.", where)


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


# ---------- 평가 ----------

def check(doc: dict, rules: list[Rule], view: str | None = None) -> tuple[list[Result], list[str]]:
    """규칙마다 판정한다. view를 주면 그림 파일의 `view` 대신 쓴다. 반환: (결과, 경고)."""
    view = view if view is not None else doc.get("view")
    results = [evaluate_rule(doc, r, view) for r in rules]
    ids = {r.id for r in rules}
    warnings = []
    for r in rules:
        missing = [x for x in r.data.get("cross_check", []) if x not in ids]
        if missing:
            warnings.append(f"{r.id}: 교차 검증 규칙을 함께 읽지 않았습니다: {', '.join(missing)}")
    return results, warnings


def evaluate_rule(doc: dict, rule: Rule, view: str | None) -> Result:
    views = rule.data.get("applies", {}).get("views", [ANY])
    if views != [ANY]:
        if view is None:
            return Result(rule, "error", reason="시점 정보가 없습니다 (그림 파일 view 또는 --view)")
        if view not in VIEWS:
            return Result(rule, "error", reason=f"모르는 시점입니다: {view!r}", where="view")
        if view not in views:
            return Result(rule, "n/a", reason=f"시점 {view}는 대상이 아닙니다 (대상: {', '.join(views)})")
    try:
        v, ev = evaluate(doc, rule.data["measure"], "measure")
    except MeasureError as exc:
        return Result(rule, "error", reason=exc.message, where=exc.where)
    expect = rule.data["expect"]
    if v.kind not in ("number", "bool"):
        return Result(rule, "error", kind=v.kind, evidence=ev.to_json(),
                      reason=f"규칙 측정은 숫자나 참/거짓이어야 합니다 (이 식은 {v.kind})", where="measure")
    if ("is" in expect) != (v.kind == "bool"):
        want = "참/거짓(is)" if v.kind == "bool" else "숫자 범위(min, max)"
        return Result(rule, "error", value=v.to_json(), kind=v.kind, evidence=ev.to_json(),
                      reason=f"측정값이 {v.kind}라 expect는 {want}여야 합니다", where="expect")
    value = v.to_json()
    if v.kind == "bool":
        ok = value == expect["is"]
    else:
        ok = ("min" not in expect or value >= expect["min"]) and ("max" not in expect or value <= expect["max"])
    return Result(rule, "pass" if ok else "fail", value=value, kind=v.kind, evidence=ev.to_json())
