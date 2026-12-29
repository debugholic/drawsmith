"""입힌 옷의 손질(`drawsmith.tailor/1`): 움직여 생긴 접힘, 늘어뜨리기, 바램, 깃 달기, 속이 비치는 가죽 (ARCHITECTURE.md D-45)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .band import band, placket
from .collar import collar
from .crease import crease
from .fade import fade
from .figure import Figure
from .garment import GarmentError, known, need, read_json
from .hang import hang
from .leather import core
from .strip import strip
from .stuff import press, stuff
from .tuck import tuck
from .turn import turn
from .wear import open_
from .worn import Worn

FORMAT = "drawsmith.tailor/1"
STEPS = {"hang": {"held", "free", "girth", "extra", "gap", "cross", "down", "bend", "sharpen", "uneven", "firm", "folded", "seconds", "seed"},
         "fade": {"material", "keep", "base", "areas", "seams", "folds", "grain", "seed"},
         "crease": {"material", "tubes", "stiff", "thick", "soft", "wide", "fold", "straight", "keep", "share", "seed"},
         "turn": {"along", "wide", "from", "angle", "round"},
         "collar": {"along", "stand", "leaf", "tip", "wide", "spread", "front", "lean", "thick", "stitch", "round", "snap", "material", "like", "thread", "seconds", "seed"},
         "band": {"along", "high", "thick", "rib", "close", "pull", "gap", "stitch", "material", "thread", "seed"},
         "placket": {"panel", "slit", "low", "wide", "thick", "lap", "buttons", "open", "size", "deep", "stitch", "box", "material", "thread", "button"},
         "strip": {"along", "path", "wide", "out", "thick", "lift", "span", "stitch", "material", "like", "color", "thread", "seed"},
         "press": {"gear", "deep", "beyond", "soft", "puff", "from", "bands"},
         "stuff": {"into", "material", "extra", "top", "girth", "flare", "pleat", "bend", "seconds", "seed"},
         "tuck": {"into", "full", "high", "fold", "keep", "seed"},
         "core": {"materials", "skin", "core", "worn", "bend", "scuffs", "look", "seed"}}
NEED = {"hang": ("held", "free"), "fade": (), "crease": ("tubes",), "turn": ("along", "wide", "from"), "collar": ("along", "stand", "leaf"), "band": ("along",), "placket": ("panel", "slit", "low", "buttons"), "strip": ("wide", "material"), "tuck": ("into",), "press": ("gear",), "stuff": ("into",), "core": ("materials", "skin", "core")}
PARTS = {("fade", "seams"): ({"panel", "side", "edge", "high", "at", "wide"}, ("panel", "high")),
         ("fade", "areas"): ({"panel", "side", "high", "across", "edge", "uneven"}, ("panel", "high")),
         ("crease", "tubes"): ({"panels", "along", "side", "acts", "from", "to", "layered"}, ("panels", "along", "acts")),
         ("core", "scuffs"): ({"material", "at", "size", "amount"}, ("at", "size"))}
ACT = {"flex", "out", "twist", "held", "pull", "bunch", "weight", "times", "vary"}
BODY = ("hang", "crease", "collar", "band", "stuff")                                                    # 몸에 부딪히는 일
CLOTH = ("hang", "fade", "crease", "turn", "collar", "band", "placket", "strip", "tuck", "press", "stuff")                                   # 옷본의 자리를 알아야 하는 일


def check(d) -> dict:
    if not isinstance(d, dict) or d.get("format") != FORMAT:
        raise GarmentError(f"format은 {FORMAT!r}이어야 합니다.", "format")
    known(d, {"format", "title", "rig", "steps", "look"}, "손질")
    need(d, ("steps",), "손질")
    for n, s in enumerate(d["steps"]):
        at, what = f"steps[{n}]", s.get("do") if isinstance(s, dict) else None
        if what not in STEPS:
            raise GarmentError(f"do는 {', '.join(STEPS)} 가운데 하나여야 합니다: {what!r}", at)
        known(s, STEPS[what] | {"do"}, at)
        need(s, NEED[what], at)
        if what == "hang" and s["free"] >= s["held"]:
            raise GarmentError("놓아 주는 높이(free)는 붙드는 높이(held)보다 낮아야 합니다.", at)
        for act in (a for tube in s.get("tubes", []) for a in tube.get("acts", [])):
            known(act, ACT, f"{at}.tubes.acts")
            need(act, ("flex",), f"{at}.tubes.acts")
            for key, keys, must in (("held", {"bone", "along", "around"}, ("along", "around")), ("pull", {"by", "wide"}, ("by", "wide"))):
                for item in act.get(key, []) if key == "held" else [act[key]] if key in act else []:
                    known(item, keys, f"{at}.tubes.acts.{key}")
                    need(item, must, f"{at}.tubes.acts.{key}")
        for (do, key), (keys, must) in PARTS.items():
            for m, item in enumerate(s.get(key, []) if do == what else []):
                known(item, keys, f"{at}.{key}[{m}]")
                need(item, must, f"{at}.{key}[{m}]")
    return d


def tailor(worn, path, body=None, over: list = ()) -> tuple[dict, dict]:
    """(파일에 담을 배열, 단계마다 잰 값). body = 옷을 입은 몸 파일, over = 옷이 얹히는 신발 같은 것의 파일."""
    d, w = check(read_json(path)), Worn(open_(worn))
    if not w.panels and any(s["do"] in CLOTH for s in d["steps"]):
        raise GarmentError("옷본의 자리가 없는 파일입니다. wear로 다시 입히십시오.", str(worn))
    fig = None
    if any(s["do"] in BODY for s in d["steps"]):
        if body is None or "rig" not in d:
            raise GarmentError("늘어뜨리거나 깃을 달려면 몸 파일(--on)과 손질 파일의 rig가 있어야 합니다.", "--on")
        fig = Figure(body, read_json(Path(path).parent / Path(d["rig"]).expanduser()))
    others = [solid(p) for p in over]
    report = []
    for s in d["steps"]:
        if s["do"] == "hang":
            got = hang(w, s, fig, others)
        elif s["do"] == "tuck":
            got = tuck(w, s, [Worn(open_(p)) for p in over])
        elif s["do"] == "press":
            got = press(w, s, Path(path).parent, [Worn(open_(p)) for p in over])
        elif s["do"] == "stuff":
            got = stuff(w, s, fig, Path(path).parent)
        elif s["do"] in ("crease", "collar", "band"):
            got = {"crease": crease, "collar": collar, "band": band}[s["do"]](w, s, fig)
        else:
            got = {"fade": fade, "turn": turn, "placket": placket, "strip": strip, "core": core}[s["do"]](w, s)
        report.append({"do": s["do"], **got})
    for k, v in d.get("look", {}).items():
        if k not in w.materials:
            raise GarmentError(f"없는 재질입니다: {k!r}", "look")
        w.materials[k] = {**w.materials[k], **v}
    w.arrays["materials"] = np.array(json.dumps(w.materials, ensure_ascii=False))
    if fig is not None and "body" in w.arrays:                                               # 손질로 옮긴 천에 맞춰 드러난 살을 다시 고른다
        if (stance := json.loads(str(w.arrays["stance"]))) is not None:
            fig.stance(stance)
        layers = [z for z in map(open_, over) if "drape_x" in z]
        w.arrays["body"] = fig.bare([(w.x, w.t), *((z["drape_x"].astype(float), z["drape_t"].astype(np.int64)) for z in layers)])
    return w.arrays, {"steps": report}


def solid(path) -> dict:
    """겉면(`tri:`)과 방향(`round:`)이 있는 파일."""
    try:
        z = np.load(path)
        out = {k: z[k] for k in z.files if k.startswith(("tri:", "round:"))}
    except FileNotFoundError:
        raise GarmentError("파일이 없습니다.", str(path)) from None
    except (OSError, ValueError):
        raise GarmentError("겉면이 있는 NPZ가 아닙니다.", str(path)) from None
    if not any(k.startswith("tri:") for k in out):
        raise GarmentError("겉면(tri:)이 없습니다.", str(path))
    return out
