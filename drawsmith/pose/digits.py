"""뻗은 것의 끝에서 갈라진 가지(손가락 같은 것)를 마디마다 굽힌다 (ARCHITECTURE.md D-57).

지은 자세 그대로의 살을 먼저 굽히고, 그 다음에 뼈가 살을 옮긴다. 마디의 자리와 굽는 쪽은 뼈 파일이, 굽힐 각은 돌림 파일이 적는다."""
from __future__ import annotations

import numpy as np

from .bend import around, ease, unit

SPREAD = 14                  # 몫을 메시 위에서 번지게 하는 횟수. 가지가 갈라진 자리의 살이 부드러워진다


def lines(b: dict, joints: dict) -> list[tuple[dict, int, np.ndarray, np.ndarray]]:
    """가지마다 (적은 것, 살의 번호, 마디 자리 넷, 굽는 쪽). 자리는 뻗은 것의 셋째 관절에서 잰다."""
    limbs, out = {x["name"]: x for x in b["limbs"]}, []
    for d in b["digits"]:
        x = limbs[d["limb"]]
        out.append((d, x["labels"][2], np.array(joints[x["joints"][2]], float) + np.array(d["joints"], float), np.array(d["face"], float)))
    return out


def parts(v: np.ndarray, faces: np.ndarray, rays: list[np.ndarray]) -> np.ndarray:
    """점마다 (가지, 마디 셋)의 몫. 가장 가까운 가지의 것이 되고, 이웃한 점끼리 조금씩 나눈다."""
    far = []
    for p in rays:
        a, d = p[0], p[3] - p[0]
        t = np.clip((v - a) @ d / (d @ d), 0, 1)
        far.append(np.linalg.norm(v - a - t[:, None] * d, axis=1))
    own, w = np.argmin(far, 0), np.zeros((len(v), len(rays), 3))
    for k, p in enumerate(rays):
        d, m = unit(p[3] - p[0]), own == k
        s, at = (v[m] - p[0]) @ d, [(q - p[0]) @ d for q in p]
        w[m, k] = np.stack([ease(s, -0.13 * at[1], 0.6 * at[1])] + [ease(s, at[i] - 0.12 * at[3], at[i] + 0.12 * at[3]) for i in (1, 2)], 1)
    _, same = np.unique(v.round(5), axis=0, return_inverse=True)
    same = same.ravel()
    n = same.max() + 1
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.unique(same[np.r_[e, e[:, ::-1]]], axis=0)
    deg = np.maximum(np.bincount(e[:, 0], minlength=n), 1)[:, None]
    x = np.stack([np.bincount(same, q, n) for q in w.reshape(len(v), -1).T], 1) / np.bincount(same, minlength=n)[:, None]
    for _ in range(SPREAD):
        x = 0.5 * x + 0.5 * np.stack([np.bincount(e[:, 0], q[e[:, 1]], n) for q in x.T], 1) / deg
    return x[same].reshape(-1, len(rays), 3)


def chain(p: np.ndarray, face: np.ndarray, turn: dict) -> list[tuple[np.ndarray, np.ndarray]]:
    """마디 셋의 (회전, 옮김). bend는 마디마다 굽는 쪽으로, spread는 옆으로 벌리고, spin은 긴 축으로 돈다."""
    d = unit(p[3] - p[0])
    face = unit(face - (face @ d) * d)
    axis, r, to, out = np.cross(d, face), np.eye(3), np.zeros(3), []
    for i, a in enumerate(turn.get("bend", [0, 0, 0])):
        q = around(axis, a)
        if i == 0:
            q = around(face, turn.get("spread", 0)) @ q @ around(d, turn.get("spin", 0))
        r, to = r @ q, r @ (p[i] - q @ p[i]) + to
        out.append((r, to))
    return out


def bent(b: dict, turns: dict, joints: dict, v: np.ndarray, faces: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """가지를 굽힌 살. 돌림 파일에 적지 않은 가지는 그대로 있는다."""
    out, every = v.copy(), lines(b, joints)
    for n in {label for d, label, _, _ in every if d["name"] in turns}:
        at = np.flatnonzero(labels == n)
        if not len(at):
            continue
        new = np.full(len(v), -1)
        new[at] = np.arange(len(at))
        f = new[faces]
        group = [x for x in every if x[1] == n]
        w, was = parts(v[at], f[(f >= 0).all(1)], [x[2] for x in group]), v[at]
        for k, (d, _, p, face) in enumerate(group):
            last = was
            for i, (r, to) in enumerate(chain(p, face, turns.get(d["name"], {}))):
                now = was @ r.T + to
                out[at] += (now - last) * w[:, k, i:i + 1]
                last = now
    return out
