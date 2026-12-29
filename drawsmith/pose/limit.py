"""뻗은 것의 이음매가 도는 각을 재고, 뼈 파일이 적은 한도를 넘으면 멈춘다. 끝을 어디에 댈지만 적으면 한도 안에서 푼다 (ARCHITECTURE.md D-57).

한도의 값은 뼈 파일(`limbs`와 `spans`의 `limits`)이 갖는다. 도구는 재는 법만 안다."""
from __future__ import annotations

import numpy as np

from .bones import PoseError

ANGLES = ("roll", "fold", "turn", "bow", "side")
"""roll = 첫 마디가 제 축으로 돈 각, fold = 가운데 이음매가 굽은 각, turn = 둘째 마디가 제 축으로 돈 각,
bow = 끝 마디가 face 쪽으로 숙인 각(반대쪽은 음수), side = 끝 마디가 옆으로 기운 각."""
TRIES, KEEP, ROUNDS = 60, 10, 45      # touch를 푸는 표본: 한 번에 뽑는 수, 남기는 수, 되풀이


def unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-12)


def around(axis, deg: float) -> np.ndarray:
    a, t = unit(axis), np.radians(deg)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * k + (1 - np.cos(t)) * k @ k


def between(a, b) -> np.ndarray:
    """a 방향을 b 방향으로 옮기는 가장 짧은 돌림."""
    a, b = unit(a), unit(b)
    c = np.cross(a, b)
    if np.linalg.norm(c) < 1e-6:
        c = np.cross(a, np.eye(3)[np.argmin(np.abs(a))])
    return around(c, np.degrees(np.arccos(np.clip(a @ b, -1, 1))))


def flat(v, axis) -> np.ndarray:
    """axis와 나란한 몫을 뺀 방향."""
    axis = unit(axis)
    return unit(np.asarray(v, float) - (np.asarray(v, float) @ axis) * axis)


def swing(axis, a, b) -> float:
    """axis를 축으로 a를 b 쪽으로 돌리는 각(도)."""
    a, b = flat(a, axis), flat(b, axis)
    return float(np.degrees(np.arctan2(np.cross(a, b) @ unit(axis), a @ b)))


def bowed(tip, face, bow: float, side: float) -> np.ndarray:
    """끝 마디를 face 쪽으로 bow, 옆으로 side만큼 꺾는 돌림."""
    n = flat(face, tip)
    return around(np.cross(unit(tip), n), bow) @ around(n, side)


def angles(limb: dict, parts: tuple, turns: tuple) -> dict:
    """parts = 선 자세의 마디 셋(방향), turns = 받침과 마디 셋의 회전. 이음매마다 잰 각."""
    (a, b, c), (base, one, two, three) = parts, turns
    seen = {"fold": float(np.degrees(np.arccos(np.clip(unit(one @ a) @ unit(two @ b), -1, 1))))}
    plain = between(base @ a, one @ a) @ base
    seen["roll"] = swing(one @ a, plain @ flat([.3, .5, .8], a), one @ flat([.3, .5, .8], a))
    plain = between(one @ b, two @ b) @ one
    seen["turn"] = swing(two @ b, plain @ flat([.3, .5, .8], b), two @ flat([.3, .5, .8], b))
    if "face" in limb:
        q, n = two.T @ three, flat(limb["face"], c)
        h, across = q @ unit(c), np.cross(unit(c), n)
        seen["bow"] = float(np.degrees(np.arctan2(h @ n, h @ unit(c))))
        seen["side"] = float(np.degrees(np.arcsin(np.clip(-(h @ across), -1, 1))))
        # 끝 마디만 제 축으로 돈 몫은 둘째 마디가 돈 것으로 친다. 이음매에는 그런 돌림이 없다
        seen["turn"] += swing(h, bowed(c, limb["face"], seen["bow"], seen["side"]) @ n, q @ n)
    return {k: round((v + 180) % 360 - 180, 1) for k, v in seen.items()}


def bent(base: np.ndarray, last: np.ndarray) -> dict:
    """이어진 뼈 여럿이 함께 돈 각. base = 첫 뼈 바로 아래의 회전, last = 마지막 뼈의 회전. 돌림 파일의 yaw, pitch, roll과 같은 차례로 푼다."""
    q = base.T @ last
    pitch, level = np.degrees(np.arcsin(np.clip(-q[1, 2], -1, 1))), np.hypot(q[1, 0], q[1, 1])
    yaw, roll = (np.degrees(np.arctan2(q[0, 2], q[2, 2])), np.degrees(np.arctan2(q[1, 0], q[1, 1]))) if level > .02 else (np.degrees(np.arctan2(-q[2, 0], q[0, 0])), 0)
    if abs(yaw) > 90:                        # 직각을 넘어 숙인 것이지 뒤로 돈 것이 아니다
        yaw, pitch, roll = yaw - 180, 180 - pitch, roll - 180
    return {k: round((float(v) + 180) % 360 - 180, 1) + 0. for k, v in (("yaw", yaw), ("pitch", pitch), ("roll", roll))}


def check(where: str, limits: dict, seen: dict, how: str) -> None:
    """한도를 넘은 이음매가 있으면 모두 적어 멈춘다. how = 고치는 법."""
    over = []
    for k, (low, high) in limits.items():
        if k in seen and not low - .5 <= seen[k] <= high + .5:
            over.append(f"{k} {seen[k]:g}도(한도 {low:g}~{high:g}도, {max(low - seen[k], seen[k] - high):.0f}도 넘음)")
    if over:
        raise PoseError("이음매가 한도를 넘어 꺾였습니다: " + ", ".join(over) + f". {how}", where)


def solve(limb: dict, want: dict, place) -> dict:
    """touch(끝이 닿을 자리, face가 볼 쪽, 피할 공들) → at, pole, turn, end. place(want) = (받침, 뿌리, 가운데, 끝, 맨 끝, 회전들, 잰 각)."""
    touch, limits = want["touch"], limb.get("limits", {})
    if missing := [k for k in ("fold", "turn", "bow", "side") if k not in limits] or [k for k in ("face", "fold") if k not in limb]:
        raise PoseError(f"touch로 풀려면 뼈 파일에 {', '.join(missing)}이(가) 있어야 합니다.", "limbs")
    r, goal, away = np.random.default_rng(7), np.array(touch["at"], float), [np.array(x, float) for x in touch.get("away", [])]
    pole = np.array(want["pole"], float)

    def made(x) -> dict:
        return {"at": x[:3], "pole": x[3:6], "turn": x[6], "end": {"bow": x[7], "side": x[8]}}

    def cost(x) -> float:
        root, mid, end, tip, turns, seen = place(made(x))
        size = np.linalg.norm(mid - root)
        c = 60 * np.sum((tip - goal) ** 2) / size ** 2 + .25 * (1 - unit(mid - (root + end) / 2) @ unit(pole))
        if "face" in touch:
            c += 1.2 * (1 - (turns[3] @ unit(limb["face"])) @ unit(touch["face"]))
        for k, (low, high) in limits.items():
            t = (seen[k] - (low + high) / 2) / ((high - low) / 2) if k != "fold" else seen[k] / high
            c += .12 * t ** 4 + 40 * max(abs(t) - .8, 0) ** 2 + 4e3 * max(abs(t) - .97, 0)
        for o in away:
            for p in (mid * .5 + end * .5, end, end * .5 + tip * .5):
                c += 90 * max(1 - np.linalg.norm(p - o[:3]) / o[3], 0) ** 2
        return float(c)

    root, mid, *_ = place(made(np.r_[goal, pole, 0, 0, 0]))
    size = np.linalg.norm(mid - root)
    best = None
    for _ in range(2):
        m, s = np.r_[goal + (root - goal) * .3, pole, 0, 0, 0], np.r_[[.5 * size] * 3, [.6] * 3, 50, 35, 15]
        for _ in range(ROUNDS):
            x = m + s * r.normal(size=(TRIES, 9))
            x[:, 3:6] /= np.linalg.norm(x[:, 3:6], axis=1, keepdims=True)
            c = np.array([cost(q) for q in x])
            top = x[np.argsort(c)[:KEEP]]
            m, s = .3 * m + .7 * top.mean(0), .35 * s + .65 * top.std(0) + 1e-6
            if best is None or c.min() < best[0]:
                best = c.min(), x[np.argmin(c)]
    out = made(best[1])
    return {"at": out["at"].round(4).tolist(), "pole": out["pole"].round(4).tolist(), "turn": round(float(out["turn"]), 2), "end": {k: round(float(v), 2) for k, v in out["end"].items()}}
