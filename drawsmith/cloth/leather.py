"""속의 색이 비치는 가죽 (ARCHITECTURE.md D-45).

겉만 물들인 가죽은 닳은 모서리와 접힌 등에서 속의 색이 드러난다. 물감을 뿌리듯 점으로 찍지 않고,
이미 닳은 정도와 볼록하게 굽은 정도로만 드러낸다. 평평한 면은 겉의 색 그대로다."""
from __future__ import annotations

import numpy as np

from .garment import GarmentError
from .line import ease
from .mesh import add
from .uneven import noise
from .worn import Worn

ROUND = 900.0                                                                # 굽음의 끝(1/m). 이보다 뾰족한 곳은 그물의 흠이다


def bend(p: np.ndarray, way: np.ndarray, i: np.ndarray, n: int) -> np.ndarray:
    """꼭짓점마다 볼록하면 +인 굽음(1/m). p, way = 삼각형 꼭짓점마다의 자리와 방향, i = 같은 자리끼리의 번호."""
    q = np.arange(len(p)).reshape(-1, 3)
    a, b = q.ravel(), np.roll(q, -1, 1).ravel()
    e = p[b] - p[a]
    l = (e * e).sum(1)
    c = np.where(l > 1e-12, ((way[b] - way[a]) * e).sum(1) / np.maximum(l, 1e-12), 0)
    both, back = np.r_[i[a], i[b]], np.r_[i[b], i[a]]
    deg = np.maximum(np.bincount(both, minlength=n), 1)
    k = np.clip(np.bincount(both, np.r_[c, c], n) / deg, -ROUND, ROUND)
    for _ in range(4):
        k = .4 * k + .6 * np.bincount(both, k[back], n) / deg
    return k


def core(w: Worn, step: dict) -> dict:
    """겉은 skin, 닳은 곳은 core의 색으로 입힌다. 색을 곱하는 재질(짜지 않은 것)에만 쓴다."""
    skin, inner = np.array(step["skin"], float), np.array(step["core"], float)
    out = {}
    for name in step["materials"]:
        if "tri:" + name not in w.arrays:
            raise GarmentError(f"없는 재질입니다: {name!r}", "core.materials")
        look = w.materials.get(name, {})
        if look.get("kind") == "woven":
            raise GarmentError(f"짠 천에는 속의 색을 비출 수 없습니다: {name!r}", "core.materials")
        p, r = w.arrays["tri:" + name].reshape(-1, 3).astype(float), w.arrays["round:" + name].astype(float)
        way, tone = r[:, :9].reshape(-1, 3), r[:, 9:].reshape(-1, 3)
        _, i = np.unique(np.round(p / 2e-5).astype(np.int64) @ np.array([1, 1 << 21, 1 << 42]), return_inverse=True)
        i, n = i.reshape(-1), int(i.max()) + 1
        count = np.bincount(i, minlength=n)
        at = add(i, p, n) / count[:, None]
        q, s = at[:, [0, 2]] + at[:, 1:2] * .7, step.get("seed", 21)                    # 한 가죽을 여러 재질로 나눈 옷에서도 얼룩이 이어지게 씨앗은 하나다
        patch, fine = .55 + .75 * noise(q, (70, 70), s) + .35 * noise(q, (260, 260), s + 1), noise(q, (900, 900), s + 2)
        rubbed = ease(*step.get("worn", (1.6, 2.8)), np.bincount(i, tone[:, 0], n) / count)
        edge = ease(*step.get("bend", (110, 340)), bend(p, way, i, n))
        show = .55 * rubbed * np.clip(.55 + .45 * patch, .3, 1.1) + .85 * edge * np.clip(patch + .15, 0, 1.2) * (1 + .4 * fine)
        show = np.clip((np.clip(show, 0, 1) - .14) / .80, 0, 1)              # 옅게 번진 몫은 버린다. 남기면 평평한 면에 갈색 점이 흩어진다
        for m, b in enumerate(b for b in step.get("scuffs", []) if b.get("material", name) == name):
            d = np.linalg.norm((at - b["at"]) / b["size"], axis=1)           # 바닥이나 벽에 넓게 쓸린 자리: 그 안의 점은 지우고 고르게 비춘다
            streak = np.clip(.55 + .6 * noise(q, (38, 38), s + 5 + m) + .35 * noise(np.c_[at[:, 0], at[:, 2] * 4 + at[:, 1]], (260, 160), s + 6 + m), 0, 1.1)
            show = show * (1 - .85 * ease(1.35, .8, d)) + b.get("amount", .2) * ease(1, .3, d) * streak
        show = np.clip(show, 0, 1)[:, None]
        colour = (skin * (1 - show) + inner * show) * (1 + .10 * np.clip(patch - .5, -1, 1))[:, None]
        r[:, 9:] = (colour / inner)[i].reshape(-1, 9)
        w.arrays["round:" + name] = r.astype("f4")
        w.materials[name] = {**look, "color": inner.tolist(), "dark": (skin * 1.2).tolist(), "stain": .16, **step.get("look", {})}      # dark는 곱하지 않고 그대로 섞이므로 겉의 색이어야 한다
        out[name] = round(float((show > .3).mean()), 3)
    return {"shown": out}
