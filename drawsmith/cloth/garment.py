"""옷 파일(`drawsmith.garment/1`) 읽기 (ARCHITECTURE.md D-32)."""
from __future__ import annotations

import json
from pathlib import Path

from drawsmith.light.engine import LightError

from .fabric import FABRICS, THREADS, TRIMS

FORMAT = "drawsmith.garment/1"
KEYS = {"format", "title", "rig", "fabric", "size", "seconds", "panels", "seams", "hold", "lines", "ridges", "stitches", "tacks", "patches", "studs", "bumps", "cuffs", "wear"}
PANEL = {"on", "roof", "face", "fold", "edges", "outline", "inner", "outer", "top", "shift", "wind"}
WEAR = {"fade", "stretched", "fit", "memory", "stance", "spots", "creases"}
"""fade 물 빠짐, fit 몸에 맞게 줄어든 정도 {조각: [[높이, 줄어든 몫], …]}, stretched 늘어난 자리, memory 천이 기억하는 불룩함, stance 갈래를 벌리고(open) 들었다 내린(lift) 뒤 서는 자세(rest)"""
RIG = {"fork": {"joints", "reach", "root_band", "bend_band", "seat", "soft", "bulge", "share", "floor"}, "trunk": {"joint", "reach", "drop", "half"}, "tube": {"joints", "start", "other"}, "coil": {"joint", "reach"}}
WIND = {"turns", "from", "gather", "folds", "lean", "sway", "step", "drop", "rise", "slow"}
"""감는 천(coil)을 감는 법. turns 바퀴 수, from 시작하는 쪽(도, 0이 앞), gather 너비를 모아 쥔 높이(m), folds 모아 쥘 때 접은 수, lean 한 바퀴에 접은 줄이 몇 줄 내려가나,
sway 접은 줄이 굽이치는 정도, step·drop 한 바퀴마다 밖으로·아래로 물리는 길이(m), rise 관절에서 윗단까지의 높이(m), slow 놓은 뒤 튀지 않게 천천히만 움직이는 시간(초)."""
LOOSE = {"other"}            # 적지 않아도 되는 항목
"""두르기 파일(`drawsmith.rig/1`)의 항목. 몸의 부위와 치수는 도구가 갖지 않고 이 파일이 적는다.
fork 두 갈래로 갈라진 몸, trunk 몸통, tube 몸통에서 뻗은 것 하나(joints는 뿌리에서 끝까지 차례대로 둘 이상, other는 거울 짝의 관절), coil 긴 천을 감는 기둥(joint 높이에서 가운데로부터 reach 안쪽). 길이는 m."""
ITEMS = {"hold": {"panel", "along", "wide", "pin", "stiff", "apart"}, "ridges": {"panel", "along", "high", "wide", "open", "above", "below", "worn", "rib", "lap", "under"},
         "stitches": {"panel", "along", "at", "thread", "above", "below", "kind", "under"}, "tacks": {"panel", "from", "to", "wide", "thread", "lift"},
         "patches": {"panel", "top", "bottom", "high", "material", "rows", "lines", "worn", "tacks", "puff", "open", "stiff", "thread", "lines_thread"},
         "studs": {"panel", "at", "kind", "size", "material", "lift"}, "bumps": {"panel", "at", "size", "high", "worn"},
         "cuffs": {"panel", "hem", "seam", "inner", "high", "selvedge", "thread"}}
NEED = {"hold": ("panel", "along"), "ridges": ("panel", "along"), "stitches": ("panel", "along"), "tacks": ("panel", "from", "to"), "patches": ("panel", "top", "bottom"),
        "studs": ("panel", "at"), "bumps": ("panel", "at", "size"), "cuffs": ("panel", "hem", "seam", "inner")}


class GarmentError(LightError):
    """옷 파일의 잘못. 명령은 종료 코드 1로 끝난다."""


def known(d, keys: set, where: str) -> None:
    if not isinstance(d, dict):
        raise GarmentError("객체여야 합니다.", where)
    if lost := sorted(set(d) - keys):
        raise GarmentError(f"모르는 항목: {', '.join(lost)}", where)


def need(d: dict, keys, where: str) -> None:
    for k in keys:
        if k not in d:
            raise GarmentError("필요한 항목이 없습니다.", f"{where}.{k}")


def read_json(path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise GarmentError("파일이 없습니다.", str(path)) from None
    except json.JSONDecodeError as exc:
        raise GarmentError(f"JSON이 아닙니다: {exc}", str(path)) from None


def read(path) -> dict:
    """옷 파일. rig에 적은 두르기 파일(옷 파일이 있는 폴더 기준)도 함께 읽는다."""
    d = check(read_json(path))
    need(d, ("rig",), "옷")
    r = read_json(Path(path).parent / Path(d["rig"]).expanduser())
    if not isinstance(r, dict) or r.get("format") != "drawsmith.rig/1":
        raise GarmentError("format은 'drawsmith.rig/1'이어야 합니다.", "rig")
    need(r, ("unit", *{p["on"] for p in d["panels"].values()}), "rig")
    for k, keys in RIG.items():
        if k in r:
            known(r[k], keys, f"rig.{k}")
            need(r[k], sorted(keys - LOOSE), f"rig.{k}")
    d["rig"] = r
    return d


def check(d: dict) -> dict:
    """형식을 살피고, 천의 이름을 천의 값으로 바꾼 사본."""
    if not isinstance(d, dict) or d.get("format") != FORMAT:
        raise GarmentError(f"format은 {FORMAT!r}이어야 합니다.", "format")
    known(d, KEYS, "옷")
    need(d, ("fabric", "panels", "seams"), "옷")
    d = {**{k: [] for k in ITEMS}, "size": 0.008, "seconds": 3.6, "lines": {}, "wear": {}, **d}
    fabric = d["fabric"] if isinstance(d["fabric"], dict) else {"like": d["fabric"]}
    like = fabric.get("like")
    if like not in FABRICS:
        raise GarmentError(f"천은 {', '.join(FABRICS)} 가운데 하나를 바탕(like)으로 삼아야 합니다: {like!r}", "fabric")
    known(fabric, set(FABRICS[like]) | {"like", "back"}, "fabric")
    d["fabric"] = {**FABRICS[like], **{k: v for k, v in fabric.items() if k != "like"}, "look": {**FABRICS[like]["look"], **fabric.get("look", {})}}
    for name, p in d["panels"].items():
        at = f"panels.{name}"
        known(p, PANEL, at)
        need(p, ("on", "edges", "outline", *(("roof",) if p.get("on") == "trunk" else ())), at)
        if p["on"] not in RIG:
            raise GarmentError("on은 fork, trunk, tube, coil 가운데 하나여야 합니다.", at)
        if p["on"] == "coil":
            known(p.get("wind", {}), WIND, f"{at}.wind")
            need(p.get("wind", {}), ("turns", "gather"), f"{at}.wind")
        elif p["on"] != "tube" and p.get("face") not in ("front", "back"):
            raise GarmentError("face는 front나 back이어야 합니다.", at)
        for k in p["outline"]:
            if k.lstrip("-") not in p["edges"]:
                raise GarmentError(f"edges에 없는 가장자리입니다: {k!r}", f"{at}.outline")
    known(d["wear"], WEAR, "wear")
    for kind, keys in ITEMS.items():
        for i, item in enumerate(d[kind]):
            at = f"{kind}[{i}]"
            known(item, keys | {"side"}, at)
            need(item, NEED[kind], at)
            if item["panel"] not in d["panels"]:
                raise GarmentError(f"없는 조각입니다: {item['panel']!r}", at)
            if item.get("side", "left") not in ("left", "right"):
                raise GarmentError("side는 left나 right이어야 합니다.", at)
            if (t := item.get("thread")) and t not in THREADS:
                raise GarmentError(f"실은 {', '.join(THREADS)} 가운데 하나여야 합니다: {t!r}", at)
            if (t := item.get("material")) and t not in TRIMS:
                raise GarmentError(f"재질은 {', '.join(TRIMS)} 가운데 하나여야 합니다: {t!r}", at)
    return d
