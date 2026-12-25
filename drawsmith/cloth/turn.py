"""풀어 놓은 앞자락이 바깥으로 젖혀지는 손질 (ARCHITECTURE.md D-45).

여미지 않은 옷은 깃과 앞단의 무게가 목둘레 밖에 걸려 위쪽이 밖으로 열린다. 앞 끝이 몸 쪽으로 반듯이 서 있으면 아직 여민 옷처럼 보인다.
앞단을 접힌 금 없이 둥글게 말아, 위에서 가장 많이 젖혀지고 아래로 갈수록 풀리게 한다."""
from __future__ import annotations

import numpy as np

from .garment import GarmentError
from .line import blur, ease, even
from .worn import Follow, Worn

ROWS, STEP = 121, 6


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def turn(w: Worn, step: dict) -> dict:
    """along의 끝을 from(옷본의 높이)에서 위로 갈수록 넓게, 맨 위에서 wide만큼 말아 젖힌다. angle = 맨 위에서 돌아간 각, round = 말린 반지름."""
    panel, _, edge = step["along"].partition(".")
    found = [k for k in w.edges if k.split(".")[0].rstrip("~") == panel and k.split(".")[1].rstrip("~") == edge]
    if not found:
        raise GarmentError(f"없는 끝입니다: {step['along']!r}", "turn.along")
    flat, to, normal, far = np.zeros((len(w.x), 2)), w.x.copy(), w.normals, 0.0
    more = []
    for key in found:
        j = w.panels.index(key.split(".")[0])
        t = w.t[w.part == j]
        flat[t] = w.sheet[w.part == j]
        e = flat[w.edges[key]]
        e = even(e if e[0, 1] < e[-1, 1] else e[::-1], ROWS)                                   # 아래에서 위로
        way = unit(np.gradient(e, axis=0)) @ [[0, 1], [-1, 0]]
        i = np.unique(t)
        way *= np.sign(((flat[i].mean(0) - e.mean(0)) * way.mean(0)).sum())                     # 조각의 안쪽
        k = ease(step["from"], e[-1, 1], e[:, 1])
        wide = step["wide"] * k
        root, back = w.at(j, e + way * wide[:, None]), w.at(j, e + way * (wide + .012)[:, None])
        root, side = blur(root, 3), unit(blur(root - back, 5))
        up = unit(np.gradient(root, axis=0))
        out = np.cross(side, up)
        near = i[np.linalg.norm(flat[i] - e[ROWS // 2], axis=1).argsort()[:200]]
        out = unit(out * np.sign((out.mean(0) * normal[near].mean(0)).sum()))
        fine = np.array([(a, b, STEP - a - b) for a in range(STEP + 1) for b in range(STEP + 1 - a)]) / STEP
        near = t[np.linalg.norm(flat[t].mean(1)[:, None] - e[None, ::4], axis=2).min(1) < step["wide"] + .02]
        dense = (np.einsum("ij,njk->nik", fine, flat[near]).reshape(-1, 2), np.einsum("ij,njk->nik", fine, w.x[near]).reshape(-1, 3))

        def rolled(q: np.ndarray, x: np.ndarray) -> np.ndarray:
            s = np.clip(((q[:, None] - e[:-1]) * (e[1:] - e[:-1])).sum(2) / ((e[1:] - e[:-1]) ** 2).sum(1), 0, 1)
            d = np.linalg.norm(q[:, None] - e[:-1] - s[..., None] * (e[1:] - e[:-1]), axis=2)
            n = d.argmin(1)
            at = n + s[np.arange(len(q)), n]
            pick = lambda v: np.stack([np.interp(at, np.arange(ROWS), c) for c in np.atleast_2d(v.T)], -1)
            past = np.maximum(pick(wide)[:, 0] - d.min(1), 0)
            r = step.get("round", .03)
            a = np.minimum(past / r, np.radians(step.get("angle", 100)) * pick(k)[:, 0])
            rest = past - a * r
            along, away = r * np.sin(a) + rest * np.cos(a), r * (1 - np.cos(a)) + rest * np.sin(a)
            return x + pick(side) * (along - past)[:, None] + pick(out) * away[:, None]

        on = np.unique(near)
        to[on] = rolled(flat[on], w.x[on])
        more.append((dense[1], rolled(*dense)))
        far = max(far, float(np.linalg.norm(to[on] - w.x[on], axis=1).max()))
    was, now = (np.concatenate(v) for v in zip((w.x, to), *more))
    w.arrays, w.x = Follow(was, now).whole(w.arrays), to                                       # 천의 그물은 성겨, 말린 자리를 촘촘히 채워야 겉면이 우글거리지 않는다
    return {"away": round(far * 1000, 1)}
