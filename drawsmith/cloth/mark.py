"""가봉: 입힌 자리에서 바르게 표시해 옷본을 고치기 (`fit --mark`, ARCHITECTURE.md D-46).

몸의 앞뒤와 옆은 굴곡이 달라, 옷본에서 반듯한 선이 입으면 기운다. 재단사는 입혀 놓고 밑단을 수평으로 표시한 뒤 벗겨서 자른다. 그 일을 그대로 한다."""
from __future__ import annotations

import copy

import numpy as np

from .fit import Fit
from .line import even, length
from .worn import table

REACH = .05
"""앞 끝에 달린 단추와 단춧구멍으로 볼 거리 (m)."""
DIG = .035
"""한 번에 파거나 돋우는 깊이의 끝 (m). 파면 둘레가 눕기 때문에 조금씩 파고 다시 입혀 본다."""


def mark(raw: dict, f: Fit, checks: dict, part: float = 1) -> dict:
    """raw = 옷 파일 그대로. part = 표시한 자리까지 옮기는 몫. 거의 맞은 옷은 절반씩 옮겨야 지나치지 않는다. 검사 파일의 drop, upright, flat, level이 가리키는 선을 옮긴 새 옷 파일."""
    d = copy.deepcopy(raw)
    for do in ("drop", "upright", "flat", "level"):
        for i in checks["items"]:
            if i["do"] == do:
                {"drop": drop, "upright": upright, "flat": flat, "level": level}[do](d, f, i)
    d["patches"] = [k if "material" in k else {**k, **{n: np.round(k[n], 4).tolist() for n in ("top", "bottom")}} for k in d.get("patches", [])]
    return blend(raw, d, part) if part < 1 else d


def blend(a, b, part: float):
    """두 옷 파일의 사이. 점의 수가 달라진 선은 b를 그대로 쓴다."""
    if isinstance(a, dict) and isinstance(b, dict):
        return {k: blend(a[k], v, part) if k in a else v for k, v in b.items()}
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [blend(u, v, part) for u, v in zip(a, b)]
    if type(a) in (int, float) and type(b) in (int, float) and a != b:
        return round(a + (b - a) * part, 4)
    return b


def sides(f: Fit, panel: str, q, only: str | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """옷본 자리 q의 (자리, 옷본에서 옆으로 1 갈 때, 위로 1 갈 때). 거울 짝은 뒤집어 고른다. only = 한쪽에만 있는 것이면 "left"나 "right"."""
    q, h = np.atleast_2d(np.asarray(q, float)), .02
    got = []
    for j in f.w.panel(panel):
        if only and only != ("right" if f.w.panels[j].endswith("~") else "left"):
            continue
        turn = [-1 if f.w.panels[j].endswith("~") else 1, 1, 1]
        got.append([f.at(j, q) * turn, *((f.at(j, q + s) - f.at(j, q - s)) * turn / (2 * h) for s in ([h, 0], [0, h]))])
    return tuple(np.mean(got, 0))


def shift(p: dict, edge: str, by) -> None:
    """조각의 끝 하나를 옮긴다. 그 꼭짓점에서 만나는 끝은 가까운 쪽만 따라 늘어난다."""
    old = np.asarray(p["edges"][edge], float)
    for corner, move in ((old[0], by[0]), (old[-1], by[-1])):
        for k, c in p["edges"].items():
            c = np.asarray(c, float)
            if k != edge and min(np.abs(c[0] - corner).max(), np.abs(c[-1] - corner).max()) < 1e-6:
                far = length(c) / length(c)[-1]
                far = (far if np.abs(c[-1] - corner).max() < 1e-6 else 1 - far) ** 2
                p["edges"][k] = np.round(c + np.outer(far, move), 4).tolist()
    p["edges"][edge] = np.round(old + by, 4).tolist()


def drop(d: dict, f: Fit, i: dict) -> None:
    """두른 선의 낮아야 하는 끝을 열린 앞 끝을 따라 내려 판다."""
    panel, _, edge = i["along"].partition(".")
    p = d["panels"][panel]
    c, z = np.asarray(p["edges"][edge], float), np.asarray(p["edges"][i["end"].partition(".")[2]], float)
    low = 0 if min(np.linalg.norm(z - c[0], axis=1)) < 1e-6 else -1
    x, _, up = sides(f, panel, c[[0, -1]])
    more = np.mean([i["min"], i["max"]]) - (x[-1 - low, 2] - x[low, 2])
    way = c[low] - (z[-1] if np.allclose(z[0], c[low]) else z[0])
    to = c[low] - way / way[1] * np.clip(more / max(up[low, 2], .5), -DIG, DIG)
    far = length(c) / length(c)[-1]
    old = c[low].copy()
    p["edges"][edge] = np.round(c + np.outer(far if low else 1 - far, to - old), 4).tolist()
    for k, e in p["edges"].items():
        if k != edge:
            p["edges"][k] = [np.round(to, 4).tolist() if np.allclose(v, old, atol=1e-6) else v for v in e]


def upright(d: dict, f: Fit, i: dict) -> None:
    """앞 끝을 곧은 선으로 두고, 입은 자리에서 서도록 기울인다. apart가 있으면 두 끝이 그만큼 떨어지게 옮긴다."""
    panel, _, edge = i["along"].partition(".")
    p = d["panels"][panel]
    c = np.asarray(p["edges"][edge], float)
    lo, hi = c[:, 1].min(), c[:, 1].max()
    q = np.c_[np.interp(np.linspace(lo, hi, 25), *c[np.argsort(c[:, 1])][:, ::-1].T), np.linspace(lo, hi, 25)]
    x, across, _ = sides(f, panel, q)
    ok = (x[:, 2] > i.get("from", -np.inf)) & (x[:, 2] < i.get("to", np.inf))
    to = table(i["apart"], x[ok, 2]) / 2 if "apart" in i else x[ok, 0].mean()
    lean = np.polyfit(q[ok, 1], (to - x[ok, 0]) / np.maximum(across[ok, 0], .3), 1)
    move = lambda y: np.polyval(lean, y)
    for k in ("tacks", "studs"):
        for t in d.get(k, []):
            if t["panel"] == panel:
                for n in (("from", "to") if k == "tacks" else ("at",)):
                    v = np.atleast_2d(np.asarray(t[n], float))
                    near = np.abs(v[:, 0] - np.interp(v[:, 1], *c[np.argsort(c[:, 1])][:, ::-1].T)) < REACH
                    v[near, 0] += move(v[near, 1])
                    t[n] = np.round(v if k == "studs" else v[0], 4).tolist()
    shift(p, edge, np.c_[move(c[:, 1]), np.zeros(len(c))])


def flat(d: dict, f: Fit, i: dict) -> None:
    """끝을 한 높이에 맞춘다. 높이는 지금의 가운데 값이다."""
    marks = []
    for name in i["along"]:
        panel, _, edge = name.partition(".")
        c = np.asarray(d["panels"][panel]["edges"][edge], float)
        c = even(c, max(len(c), 5))                                                    # 두세 점뿐인 끝도 굽을 수 있게
        x, _, up = sides(f, panel, c)
        marks.append((panel, edge, c, x[:, 2], np.maximum(up[:, 2], .3)))
    level_ = float(np.median(np.concatenate([m[3] for m in marks])))
    for panel, edge, c, z, up in marks:
        d["panels"][panel]["edges"][edge] = c.tolist()
        shift(d["panels"][panel], edge, np.c_[np.zeros(len(c)), (level_ - z) / up])


def level(d: dict, f: Fit, i: dict) -> None:
    """덧댄 조각의 입구를 수평으로, 옆선을 수직으로 돌려 단다. 크기와 가운데는 그대로다."""
    for k in d.get("patches", []):
        if "material" in k or i.get("panel", k["panel"]) != k["panel"]:
            continue
        top, low = np.asarray(k["top"], float), np.asarray(k["bottom"], float)
        mid = (top.mean(0) + (low.min(0) + low.max(0)) / 2) / 2
        a, b = np.meshgrid(np.linspace(top[0, 0], top[-1, 0], 5), np.linspace(low[:, 1].min(), top[:, 1].max(), 5))
        q = np.c_[a.ravel(), b.ravel()]
        x, _, _ = sides(f, k["panel"], q, k.get("side"))
        out = np.linalg.lstsq(np.c_[q, np.ones(len(q))], x, rcond=None)[0]            # 이 자리의 천이 놓인 모양을 한 판으로 본다
        along = out[0, :2] / np.linalg.norm(out[0, :2])
        aside = out[:2, :2] @ along                                                    # 옷본에서 움직일 때 옆으로 가는 정도
        mouth, side = np.array([out[1, 2], -out[0, 2]]), np.array([-aside[1], aside[0]])
        turn = np.c_[mouth / np.linalg.norm(mouth), side / np.linalg.norm(side)].T
        ref = top[-1] - top[0]
        ref = np.c_[ref / np.linalg.norm(ref), np.array([-ref[1], ref[0]]) / np.linalg.norm(ref)]
        k.update({n: (mid + (v - mid) @ ref @ turn).tolist() for n, v in (("top", top), ("bottom", low))})
