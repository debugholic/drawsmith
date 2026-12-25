"""윗옷을 바지 속에 넣어 입는 손질 (ARCHITECTURE.md D-45).

넣어 입은 옷은 허리단에서 조이고 그 위로 살짝 부풀어 넘친다. 남는 둘레는 허리단에서 모인 주름이 되어 위로 흩어진다."""
from __future__ import annotations

import numpy as np

from drawsmith.light.engine import Points

from .carry import spun
from .garment import GarmentError
from .line import ease
from .uneven import noise
from .worn import Worn

FULL = 2 * np.pi


def loop(over: list[Worn], names: list[str]) -> np.ndarray:
    """바지의 허리 끝선을 이루는 점."""
    plain = lambda k: ".".join(p.rstrip("~") for p in k.split("."))
    got = [w.x[v] for w in over for k, v in w.edges.items() if plain(k) in names]
    if not got:
        raise GarmentError(f"--over의 옷에 없는 끝입니다: {', '.join(names)}", "tuck.into")
    return np.concatenate(got)


def tuck(w: Worn, step: dict, over: list[Worn]) -> dict:
    """into = 바지의 허리 끝선, full = 넘친 천이 허리단 밖으로 부푼 정도, high = 부푼 데가 사라지는 높이(m), fold = 모인 주름의 깊이."""
    p = loop(over, step["into"])
    mid = np.array([(p[:, 0].min() + p[:, 0].max()) / 2, (p[:, 1].min() + p[:, 1].max()) / 2])
    polar = lambda q: (np.arctan2(q[:, 0] - mid[0], mid[1] - q[:, 1]), np.hypot(*(q[:, :2] - mid).T))
    a, r = polar(p)
    o = np.argsort(a)
    rows = np.linspace(-np.pi, np.pi, 361)
    turn = lambda v: np.interp(rows, np.r_[a[o] - FULL, a[o], a[o] + FULL], np.r_[v[o], v[o], v[o]])
    soft = lambda v: np.convolve(np.r_[v[-9:-1], v, v[1:9]], np.hanning(19)[1:-1] / np.hanning(19)[1:-1].sum(), "valid")
    rim, top = soft(turn(r)), soft(turn(p[:, 2]))
    full, high, fold, seed = step.get("full", .014), step.get("high", .13), step.get("fold", .005), step.get("seed", 5)

    def move(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a, r = polar(q)
        s = q[:, 2] - np.interp(a, rows, top)
        waist = np.interp(a, rows, rim) - .0040
        out = waist + full * np.interp(s, [-.02, .002, .008, .018, .032, .055], [0, .05, .45, .82, 1, .96])
        flat = np.c_[a * .135, s * .30]
        pleat = noise(flat, (24, 24), seed) + .6 * noise(flat, (47, 36), seed + 1)
        out = out + pleat * fold * np.interp(s, [-.01, .004, .022, .06, high], [.1, .5, 1, .65, 0])
        k = ease(.02, high, s)
        to = np.where(s < high, np.where(s < 0, np.where(s > -.05, waist, np.minimum(waist, r)), out * (1 - k) + r * k), r)
        near = r < np.interp(a, rows, rim) + .12                                               # 곁에 늘어뜨린 소매는 건드리지 않는다
        to = np.where(near, to, r)
        x = q.copy()
        x[:, :2] = mid + (q[:, :2] - mid) * (to / np.maximum(r, 1e-6))[:, None]
        return x, np.where(near, s, 1.0)

    limb = np.array([any(k in n for k in step.get("keep", ["sleeve"])) for n in w.panels])
    body = np.unique(w.t[~limb[w.part]])
    mine = np.zeros(len(w.x), bool)
    mine[body] = True
    near, cut = Points(w.x), 0

    def moved(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q = q.astype(float)
        on, x, s = mine[near.near(q)[1].reshape(-1)], q.copy(), np.ones(len(q))
        if on.any():
            x[on], s[on] = move(q[on])
        return x, s

    for k in [k for k in w.arrays if k.startswith("tri:")]:                                    # 모인 주름은 천의 그물보다 잘아 겉면의 점을 바로 옮긴다
        v, way = w.arrays[k], w.arrays["round:" + k[4:]].reshape(len(w.arrays[k]), -1).copy()
        p, same = np.unique(v.reshape(-1, 3), axis=0, return_inverse=True)
        to, s = moved(p)
        to, s = to[same.ravel()].reshape(v.shape), s[same.ravel()].reshape(-1, 3)
        way[:, :9] = spun(v, to, way[:, :9].reshape(-1, 3, 3)).reshape(-1, 9)
        keep = (s > -.024).all(1)
        cut += int((~keep).sum())
        w.arrays[k], w.arrays["round:" + k[4:]] = to[keep].astype("f4"), way[keep]
    for k in [k for k in w.arrays if k.startswith("ends:")]:
        v = w.arrays[k].copy()
        (v[:, :3], s), (v[:, 3:6], _) = moved(v[:, :3]), moved(v[:, 3:6])
        w.arrays[k] = v[s > -.020]
    w.x = moved(w.x)[0]
    w.arrays["drape_x"] = w.x.astype("f4")
    return {"round": round(float(rim.mean() * FULL) * 100, 1), "cut": cut}
