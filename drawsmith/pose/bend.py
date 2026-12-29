"""뼈를 돌리고 살을 옮긴다. 얼굴처럼 한 뼈에 통째로 붙는 메시는 둘레를 따로 재어 붙인다 (ARCHITECTURE.md D-34).

좌표는 몸 파일의 것(x 몸 왼쪽, y 위, z 앞)이고 단위도 몸 파일을 따른다."""
from __future__ import annotations

import hashlib

import numpy as np

from drawsmith.light.engine import cache

from . import limit
from .bones import PoseError
from .limit import around, between, unit

SPREAD, HOLD = 260, 0.4      # 뻗은 것의 몫을 메시 위에서 번지게 하는 횟수와 제 몫을 지키는 정도


def ease(x, a: float, b: float) -> np.ndarray:
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def turned(d: dict) -> np.ndarray:
    return around([0, 1, 0], d.get("yaw", 0)) @ around([1, 0, 0], d.get("pitch", 0)) @ around([0, 0, 1], d.get("roll", 0))


def reach(root, mid, end, target, pole) -> tuple[np.ndarray, np.ndarray]:
    """끝이 target에 닿는 (가운데, 끝) 자리. 너무 멀면 곧게 펴서 그쪽을 향한다."""
    a, b, d = np.linalg.norm(mid - root), np.linalg.norm(end - mid), target - root
    far = np.clip(np.linalg.norm(d), abs(a - b) * 1.001 + 1e-9, (a + b) * 0.999)
    d = unit(d)
    x = (a * a - b * b + far * far) / (2 * far)
    side = unit(pole - (pole @ d) * d)
    m = root + d * x + side * np.sqrt(max(a * a - x * x, 0))
    return m, root + d * far


def limb(x: dict, want: dict, base: np.ndarray, move: np.ndarray, at: list) -> tuple:
    """뻗은 것 하나. (뿌리, 가운데, 끝, 맨 끝, 받침과 마디 셋의 회전, 이음매마다 잰 각)."""
    s, m, e, tip = at
    root, pole = base @ s + move, np.array(want["pole"], float)
    mid, end = reach(root, root + (m - s), root + (e - s), np.array(want["at"], float), pole)
    first = between(base @ (m - s), mid - root) @ base @ around(m - s, want.get("twist", 0))
    if "fold" in x:                              # 가운데 이음매는 정한 쪽으로만 접힌다. 첫 마디를 제 축으로 돌려 그쪽을 맞춘다
        bent = np.linalg.norm(np.cross(unit(mid - root), unit(end - mid)))
        first = around(mid - root, limit.swing(mid - root, first @ np.array(x["fold"], float), end - mid) * ease(bent, 0, .35)) @ first
    second = between(first @ (e - m), end - mid) @ first @ around(e - m, want.get("turn", 0))
    last = want.get("end", {})
    third = second @ (limit.bowed(tip - e, x["face"], last.get("bow", 0), last.get("side", 0)) if {"bow", "side"} & set(last) else around(tip - e, want.get("spin", 0)) @ turned(last))
    turns = base, first, second, third
    return root, mid, end, end + third @ (tip - e), turns, limit.angles(x, (m - s, e - m, tip - e), turns)


def frames(b: dict, t: dict, joints: dict, angles: dict | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """뼈 이름 → (회전, 옮김). 살의 자리 p는 회전 @ p + 옮김으로 간다."""
    def joint(name) -> np.ndarray:
        if not isinstance(name, str):            # 관절 이름 대신 적은 자리
            return np.array(name, float)
        if name not in joints:
            raise PoseError(f"몸 파일의 joints에 {name}이 있어야 합니다.", "joints")
        return np.array(joints[name], float)

    out = {}
    for x in b["bones"]:
        r, move = out.get(x.get("parent"), (np.eye(3), np.zeros(3)))
        if x["name"] in t["turns"]:
            if "joint" not in x:
                raise PoseError("돌릴 뼈에는 joint가 있어야 합니다.", f"turns.{x['name']}")
            q, at = turned(t["turns"][x["name"]]), joint(x["joint"])
            r, move = r @ q, r @ (at - q @ at) + move
        out[x["name"]] = r, move
    under = {x["name"]: x.get("parent") for x in b["bones"]}
    for x in b.get("spans", []):
        seen = limit.bent(out.get(under[x["bones"][0]], (np.eye(3), 0))[0], out[x["bones"][-1]][0])
        limit.check(f"spans.{x['name']}", x.get("limits", {}), seen, f"turns의 {', '.join(x['bones'])}을(를) 줄이십시오.")
        if angles is not None:
            angles[x["name"]] = seen
    for x in b["limbs"]:
        base, move = out[x["on"]]
        if x["name"] not in t["limbs"]:
            out |= {n: (base, move) for n in x["bones"]}
            continue
        want, at = t["limbs"][x["name"]], [joint(n) for n in x["joints"]]
        if "touch" in want:
            want = t["limbs"][x["name"]] = limit.solve(x, want, lambda w: limb(x, w, base, move, at))
        *spots, _, (_, *turns), seen = limb(x, want, base, move, at)
        limit.check(f"limbs.{x['name']}", x.get("limits", {}), seen, "at이나 pole, turn, end를 고치거나 touch로 풀게 하십시오.")
        out |= {n: (r, to - r @ p) for n, r, to, p in zip(x["bones"], turns, spots, at)}
        if angles is not None:
            angles[x["name"]] = seen
    return out


def stacked(b: dict, v: np.ndarray) -> np.ndarray:
    """몸통에 쌓은 뼈마다의 몫. 높이로 나눈다."""
    names = [x["name"] for x in b["bones"]]
    w, left = np.zeros((len(v), len(names))), np.ones(len(v))
    for x in reversed(b["stack"]):
        k = ease(v[:, 1] + x.get("lean", 0) * v[:, 2], *x["band"])
        w[:, names.index(x["bone"])] += left * k
        left = left * (1 - k)
    w[:, 0] += left
    return w


def shares(b: dict, v: np.ndarray, faces: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """몸의 살마다 뼈의 몫. 뻗은 것의 몫은 메시 위에서 번지게 해 이음매를 부드럽게 한다."""
    marks = [n for x in b["limbs"] for n in x["labels"]]
    base = stacked(b, v)
    if not np.isin(labels, marks).any():
        return base
    key = hashlib.sha1(v.astype("f4").tobytes() + faces.astype("i4").tobytes() + labels.astype("i4").tobytes() + repr((marks, SPREAD, HOLD)).encode()).hexdigest()[:16]
    at = cache() / f"pose-{key}.npy"
    if at.exists():
        a = np.load(at)
    else:
        a = np.stack([labels == n for n in marks], 1).astype(float)
        e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        _, same = np.unique(np.round(v, 5), axis=0, return_inverse=True)     # 겹쳐 놓인 점은 함께 움직인다
        same = same.ravel()
        e = np.unique(np.sort(same[e], 1), axis=0)
        e = e[e[:, 0] != e[:, 1]]
        e, n = np.r_[e, e[:, ::-1]], same.max() + 1
        a = np.stack([np.bincount(same, x, n) for x in a.T], 1) / np.bincount(same, minlength=n)[:, None]
        deg = np.maximum(np.bincount(e[:, 0], minlength=n), 1)[:, None]
        for _ in range(SPREAD):
            a = HOLD * a + (1 - HOLD) * np.stack([np.bincount(e[:, 0], x[e[:, 1]], n) for x in a.T], 1) / deg
        a = a[same]
        np.save(at, a)
    names = [x["name"] for x in b["bones"]]
    w = base * (1 - a.sum(1, keepdims=True))
    for n, x in zip([n for x in b["limbs"] for n in x["bones"]], a.T):
        w[:, names.index(n)] += x
    return w


def height(part: dict, v: np.ndarray, marks: np.ndarray) -> np.ndarray:
    """얼굴 둘레에서 잰 높이. 둘레는 낮은 점에서 뒤로 갈수록 올라가는 비스듬한 면이다."""
    low, back = marks[part["low"]], marks[part["back"]].mean(0)
    if low[2] - back[2] < 1e-6:
        raise PoseError("low는 back보다 앞에 있어야 합니다.", "parts")
    z = np.clip(v[:, 2], back[2] - 0.04, None)
    return v[:, 1] - low[1] - (back[1] - low[1]) / (back[2] - low[2]) * (z - low[2])


def attached(b: dict, part: dict, v: np.ndarray, marks: np.ndarray) -> np.ndarray:
    """얼굴의 살마다 뼈의 몫. 둘레까지는 제 뼈만 따르고, 그 밑에서 아래 뼈로 넘어간다.
    키로만 나누면 고개를 돌릴 때 둘레의 낮은 곳이 아래 뼈를 따라가 한쪽으로 밀린다."""
    names, order = [x["name"] for x in b["bones"]], [x["bone"] for x in b["stack"]]
    own = names.index(part["bone"])
    below = names.index(order[order.index(part["bone"]) - 1]) if part["bone"] in order[1:] else 0
    w = stacked(b, v)
    rest = w.copy()
    rest[:, own] = 0
    total = rest.sum(1, keepdims=True)
    rest = np.where(total > 1e-6, rest / np.maximum(total, 1e-9), np.eye(len(names))[below])
    k = ease(height(part, v, marks), *part["ease"])[:, None]
    w = rest * (1 - k)
    w[:, own] = k[:, 0]
    return w


def move(b: dict, f: dict, v: np.ndarray, w: np.ndarray) -> np.ndarray:
    out = np.zeros_like(v)
    for i, x in enumerate(b["bones"]):
        if w[:, i].any():
            r, to = f[x["name"]]
            out += w[:, i:i + 1] * (v @ r.T + to)
    return out


def measure(part: dict, f: dict, v: np.ndarray, posed: np.ndarray, marks: np.ndarray, mm: float) -> dict:
    """자세를 잡은 얼굴을 제 뼈의 자리로 되돌려, 지은 모양에서 얼마나 벗어났는지 잰다. mm = 몸 파일 단위 하나의 mm.
    off 둘레와 그 밑 살이 벗어난 가장 먼 거리, before·after 좌우 폭의 차이(높이마다 재어 가장 큰 것)."""
    r, to = f[part["bone"]]
    back = (posed - to) @ r
    h = height(part, v, marks)
    on = np.flatnonzero(h > -part["check"]["under"])
    off = np.linalg.norm(back[on] - v[on], axis=1)
    mid = marks[part["low"], 0]
    rim = on[(h[on] < 0.5 * part["check"]["under"])]
    step, wide = part["check"]["under"] / 4, []
    for y in np.arange(v[rim, 1].min(), v[rim, 1].max(), step):
        k = rim[np.abs(v[rim, 1] - y) < step]
        if len(k) and v[k, 0].min() < mid < v[k, 0].max():
            wide.append([p[k, 0].max() + p[k, 0].min() - 2 * mid for p in (v, back)])
    before, after = np.abs(np.array(wide or [[0, 0]])).max(0) * mm
    return {"off_mm": round(float(off.max() * mm), 2), "before_mm": round(float(before), 2), "after_mm": round(float(after), 2)}
