"""뼈 파일(`drawsmith.bones/1`)과 돌림 파일(`drawsmith.turns/1`) 읽기 (ARCHITECTURE.md D-34).

어느 뼈가 무엇인지, 어디에서 이어지는지는 뼈 파일이 적는다. 도구는 부위 이름과 치수를 갖지 않는다."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from drawsmith.light.engine import LightError

BONES, TURNS = "drawsmith.bones/1", "drawsmith.turns/1"
KEYS = {"format", "title", "unit", "bones", "stack", "spans", "limbs", "digits", "parts"}
ITEMS = {"bones": ({"name"}, {"name", "parent", "joint"}), "stack": ({"bone", "band"}, {"bone", "band", "lean"}),
         "spans": ({"name", "bones"}, {"name", "bones", "limits"}),
         "limbs": ({"name", "on", "bones", "joints", "labels"}, {"name", "on", "bones", "joints", "labels", "fold", "face", "limits"}),
         "digits": ({"name", "limb", "joints", "face"}, {"name", "limb", "joints", "face"}),
         "parts": ({"bone", "low", "back", "ease", "check"}, {"bone", "low", "back", "ease", "check"})}
"""항목마다 (꼭 적을 것, 적을 수 있는 것).
bones 부모부터 적는다. joint = 도는 자리(몸 파일의 관절 이름이나 [x, y, z]).
stack 몸통을 아래에서 위로 쌓은 뼈. band = 앞 뼈에서 이 뼈로 넘어가는 높이 [시작, 끝], lean = 앞으로 나온 만큼 높게 치는 몫.
spans 이어진 뼈 여럿을 한 이음매로 보고 함께 돈 각을 재는 곳. bones = 아래부터 이어진 뼈들, limits = {yaw, pitch, roll: [가장 작은 각, 가장 큰 각]}.
limbs 몸통에서 뻗은 것. on에 붙고, joints 넷(뿌리, 가운데, 끝, 맨 끝)에 bones 셋이 놓이며, labels는 몸 파일에서 그 살의 번호.
    fold = 가운데가 접히는 쪽, face = 끝이 숙이는 쪽(선 자세의 방향), limits = {roll, fold, turn, bow, side: [가장 작은 각, 가장 큰 각]}.
digits 뻗은 것(limb)의 끝에서 갈라진 가지. joints = 뿌리, 가운데, 끝 마디와 맨 끝(셋째 관절에서 잰 [x, y, z] 넷), face = 굽는 쪽.
parts 한 뼈에 통째로 붙는 얼굴 같은 메시. low = 둘레에서 가장 낮은 기준점(marks)의 번호, back = 둘레 뒤쪽 기준점들.
ease = 둘레에서 잰 높이 [아래 뼈만 따르는 곳, 이 뼈만 따르는 곳], check = {under: 둘레 밑으로 재는 깊이, most: 벗어나도 되는 mm}."""
TURN = {"yaw", "pitch", "roll"}
BENT = {"bend", "spread", "spin"}
REACH = {"at", "pole", "twist", "turn", "spin", "end", "touch"}
ENDS = TURN | {"bow", "side"}


class PoseError(LightError):
    """뼈 파일이나 돌림 파일의 잘못, 또는 검사에 걸린 자세. 명령은 종료 코드 1로 끝난다."""


def read_json(path, form: str) -> dict:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise PoseError("파일이 없습니다.", str(path)) from None
    except json.JSONDecodeError as exc:
        raise PoseError(f"JSON이 아닙니다: {exc}", str(path)) from None
    if not isinstance(d, dict) or d.get("format") != form:
        raise PoseError(f"format은 {form!r}이어야 합니다.", str(path))
    return d


def known(d, keys: set, where: str) -> None:
    if not isinstance(d, dict):
        raise PoseError("객체여야 합니다.", where)
    if lost := sorted(set(d) - keys):
        raise PoseError(f"모르는 항목: {', '.join(lost)}", where)


def check(d: dict) -> dict:
    """뼈 파일의 형식을 살핀 사본. 뼈는 부모가 먼저 나와야 한다."""
    known(d, KEYS, "뼈 파일")
    d = {"spans": [], "limbs": [], "digits": [], "parts": [], **d}
    for k in ("unit", "bones", "stack"):
        if not d.get(k):
            raise PoseError("필요한 항목이 없습니다.", k)
    seen: list[str] = []
    for kind, (must, may) in ITEMS.items():
        for i, item in enumerate(d[kind]):
            at = f"{kind}[{i}]"
            known(item, may, at)
            if lost := sorted(must - set(item)):
                raise PoseError(f"필요한 항목이 없습니다: {', '.join(lost)}", at)
            if kind == "bones":
                if item["name"] in seen or ("parent" in item and item["parent"] not in seen):
                    raise PoseError("이름이 겹치거나 부모가 앞에 없습니다.", at)
                seen.append(item["name"])
                if "joint" in item and not isinstance(item["joint"], str) and np.shape(item["joint"]) != (3,):
                    raise PoseError("joint는 관절 이름이거나 수 셋이어야 합니다.", at)
            for b in ([item["bone"]] if "bone" in item else [item["on"], *item["bones"]] if kind == "limbs" else item["bones"] if kind == "spans" else []):
                if b not in seen:
                    raise PoseError(f"bones에 없는 뼈입니다: {b!r}", at)
            if kind == "spans":
                under = {x["name"]: x.get("parent") for x in d["bones"]}
                if not item["bones"] or any(under[b] != a for a, b in zip(item["bones"], item["bones"][1:])):
                    raise PoseError("bones는 아래부터 차례로 이어진 뼈여야 합니다.", at)
                if item["name"] in {x.get("name") for x in [*d["limbs"], *d["spans"][:i]]}:
                    raise PoseError("이름이 limbs나 다른 spans와 겹칩니다.", at)
                known(item.get("limits", {}), TURN, f"{at}.limits")
            if kind == "limbs" and (len(item["bones"]), len(item["joints"]), len(item["labels"])) != (3, 4, 3):
                raise PoseError("bones 셋, joints 넷, labels 셋이어야 합니다.", at)
            if kind == "limbs" and any(np.shape(item[k]) != (3,) for k in ("fold", "face") if k in item):
                raise PoseError("fold와 face는 수 셋이어야 합니다.", at)
            if kind == "limbs":
                known(item.get("limits", {}), {"roll", "fold", "turn", "bow", "side"}, f"{at}.limits")
            if kind == "digits" and (item["limb"] not in {x["name"] for x in d["limbs"]} or np.shape(item["joints"]) != (4, 3) or np.shape(item["face"]) != (3,)):
                raise PoseError("limb은 limbs의 이름, joints는 수 셋씩 넷, face는 수 셋이어야 합니다.", at)
            if kind == "parts":
                known(item["check"], {"under", "most"}, f"{at}.check")
                if set(item["check"]) != {"under", "most"}:
                    raise PoseError("under와 most가 있어야 합니다.", f"{at}.check")
            for k in ("band", "ease"):
                if k in item and not item[k][0] < item[k][1]:
                    raise PoseError("낮은 값부터 적습니다.", f"{at}.{k}")
    return d


def bones(path) -> dict:
    return check(read_json(path, BONES))


def turns(path, b: dict) -> dict:
    """돌림 파일: {"turns": {뼈: {yaw, pitch, roll}}, "limbs": {이름: {at, pole, twist, turn, spin, end}},
    "digits": {이름: {bend: [뿌리, 가운데, 끝], spread, spin}}}. 각은 도."""
    d = read_json(path, TURNS)
    known(d, {"format", "title", "turns", "limbs", "digits"}, "돌림 파일")
    names, limbs = {x["name"] for x in b["bones"]}, {x["name"]: x for x in b["limbs"]}
    led = {n for x in b["limbs"] for n in x["bones"]}
    for k, v in d.get("turns", {}).items():
        if k not in names or k in led:
            raise PoseError("bones에 없거나 limbs가 움직이는 뼈입니다.", f"turns.{k}")
        known(v, TURN, f"turns.{k}")
    for k, v in d.get("limbs", {}).items():
        if k not in limbs:
            raise PoseError("뼈 파일의 limbs에 없습니다.", f"limbs.{k}")
        known(v, REACH, f"limbs.{k}")
        known(v.get("end", {}), ENDS, f"limbs.{k}.end")
        if {"bow", "side"} & set(v.get("end", {})) and "face" not in limbs[k]:
            raise PoseError("bow와 side를 쓰려면 뼈 파일의 limbs에 face가 있어야 합니다.", f"limbs.{k}.end")
        if "touch" in v:
            known(v["touch"], {"at", "face", "away"}, f"limbs.{k}.touch")
        for n in ("at", "pole") if "touch" not in v else ("pole",):
            if np.shape(v.get(n)) != (3,):
                raise PoseError("수 셋이어야 합니다.", f"limbs.{k}.{n}")
    for k, v in d.get("digits", {}).items():
        if k not in {x["name"] for x in b["digits"]}:
            raise PoseError("뼈 파일의 digits에 없습니다.", f"digits.{k}")
        known(v, BENT, f"digits.{k}")
        if np.shape(v.get("bend", [0, 0, 0])) != (3,):
            raise PoseError("bend는 마디 셋의 각이어야 합니다.", f"digits.{k}.bend")
    return {"turns": {}, "limbs": {}, "digits": {}, **d}
