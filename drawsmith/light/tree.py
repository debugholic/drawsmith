"""나무 (ARCHITECTURE.md D-29): 줄기에서 가지가 갈라지고, 잔가지 끝마다 잎을 한 장씩 단다."""
from __future__ import annotations

import numpy as np

from .shape import Model, unit


def tree(seed: int = 0, height: float = 11.0, spread: float = 1.0, leaves: int = 46) -> dict:
    """height = 높이(m), spread = 가지가 벌어지는 정도, leaves = 잎 다발 하나에 다는 잎의 수."""
    r, model, tubes, tips = np.random.default_rng(seed), Model(), [], []

    def limb(p, d, length, radius, level):
        steps = 4
        for i in range(steps):                                  # 조금씩 휘며 위로 향한다
            d = unit(d + r.normal(0, 0.13, 3) + [0, 0, 0.06 * level])
            q = p + d * length / steps
            tubes.append((p, q, radius * (1 - 0.13 * i)))
            p = q
            if level >= 2 and i >= 1:
                tips.append(p + r.normal(0, 0.15, 3))
            if 0 < level < 3 and i >= 1:
                branch(p, d, length * r.uniform(0.45, 0.68), radius * 0.45, level + 1)
        if level < 3:
            for _ in range(2):
                branch(p, d, length * r.uniform(0.5, 0.75), radius * 0.55, level + 1)
        else:
            tips.append(p)

    def branch(p, d, length, radius, level):
        across, lean = unit(np.cross(d, r.normal(0, 1, 3))), r.uniform(0.5, 1.0)
        limb(p, d * np.cos(lean) + across * np.sin(lean) * spread, length, max(radius, 0.008), level)

    root = np.array([0, 0, -0.3])
    limb(root, np.array([0, 0, 1.0]), height * 0.30, height * 0.016, 0)
    crown = root + [0, 0, height * 0.27]
    for k in range(7):
        a = k * 2.4 + r.uniform(-0.4, 0.4)
        d = unit(np.array([np.cos(a), np.sin(a), r.uniform(0.35, 1.5)]))
        limb(crown + [0, 0, height * 0.02 * k], d, height * r.uniform(0.30, 0.42), height * 0.008, 1)
    thick = np.array([t[2] > 0.03 for t in tubes])
    for sides, on in ((3, ~thick), (5, thick)):
        if on.any():
            model.tubes("bark", [t for t, yes in zip(tubes, on) if yes], sides)

    # 잔가지 다발마다 크기와 성김이 달라야 덩어리가 공처럼 뭉치지 않는다
    tips = np.array(tips)
    tips = tips[r.random(len(tips)) < 0.55]
    which = np.repeat(np.arange(len(tips)), r.integers(leaves // 3, leaves * 5 // 3, len(tips)))
    out = unit(tips - [0, 0, height * 0.42])
    out += r.normal(0, 0.45, out.shape)                          # 다발이 뻗는 쪽(나무 바깥쪽)
    n = len(which)
    along = r.uniform(-0.45, 0.75, (n, 1))
    c = tips[which] + out[which] * along + r.normal(0, 0.17, (n, 3)) * (1.1 - np.abs(along)) - [0, 0, 0.18] * along ** 2
    u = unit(out[which] * 0.8 + r.normal(0, 0.8, (n, 3)) + [0, 0, -0.35])
    w = unit(np.cross(u, r.normal(0, 0.8, (n, 3)) + [0, 0, 1.4]))
    size = r.uniform(0.07, 0.14, (n, 1))
    q = np.stack([c - u * size, c + w * size * 0.45, c + u * size, c - w * size * 0.45], 1)
    bright = np.clip(r.uniform(0.2, 0.8, len(tips))[which] + r.normal(0, 0.14, n), 0.05, 1)
    model.add("leaf", q, np.arange(4 * n).reshape(-1, 4), bright)
    return model.triangles()
