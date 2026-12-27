"""뽑은 선 정리 (ARCHITECTURE.md D-43).

입체에서 뽑은 선은 토막 나고, 잘게 떨리고, 같은 자리에 겹친다. 이어질 획은 잇고, 겹친 획은 빼고, 떨림은 획의 길이에 맞춰 편다.
모서리에서는 나눠 펴므로 꺾인 자리가 뭉개지지 않고, 양 끝은 제자리에 남는다.
"""
from __future__ import annotations

import numpy as np

STEP = 4.0                                       # 획을 이 간격으로 다시 찍는다
WINDOW = 7                                       # 꺾임을 재는 앞뒤 점의 수
TAIL = 12                                        # 끝의 방향을 재는 점의 수
OPTIONS = {"join": 12.0, "double": 9.0, "least": 40.0, "even": 0.07, "most": 15.0, "corner": 48.0, "stray": 5.0}
"""join = 이만큼 떨어진 끝끼리 잇는다, double = 이만큼 가까이 나란하면 겹친 획이다, least = 이보다 짧은 획은 뺀다,
even = 획 길이의 이만큼을 고르는 폭으로 삼는다, most = 고르는 폭의 한도, corner = 이만큼 꺾이면 모서리로 본다(도),
stray = 펴면서 이보다 멀리 옮기지 않는다(칠한 면과 선이 벌어지지 않게). 길이는 화소."""
FIRST = ("contour", "border")                    # 겹치면 남기는 획


def resample(p: np.ndarray, step: float = STEP) -> np.ndarray:
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1))]
    u = np.linspace(0, s[-1], max(8, int(s[-1] / step)))
    return np.stack([np.interp(u, s, p[:, k]) for k in range(p.shape[1])], 1)


def length(p: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1).sum())


def smooth(p: np.ndarray, sigma: float) -> np.ndarray:
    """양 끝을 붙잡고 떨림만 편다. sigma = 점의 수."""
    sigma = min(sigma, (len(p) - 2) / 3)
    r = int(sigma * 3)
    if r < 1:
        return p
    w = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    long = np.concatenate([2 * p[0] - p[r:0:-1], p, 2 * p[-1] - p[-2:-r - 2:-1]])
    return np.stack([np.convolve(long[:, k], w / w.sum(), "valid") for k in range(p.shape[1])], 1)


def corners(p: np.ndarray, limit: float) -> list[int]:
    if len(p) <= 2 * WINDOW:
        return []
    a, b = p[WINDOW:-WINDOW] - p[:-2 * WINDOW], p[2 * WINDOW:] - p[WINDOW:-WINDOW]
    turn = np.zeros(len(p))
    turn[WINDOW:-WINDOW] = np.abs(np.degrees(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))))
    out = []
    while turn.max() > limit:
        i = int(turn.argmax())
        out.append(i)
        turn[max(0, i - 2 * WINDOW):i + 2 * WINDOW] = 0
    return sorted(out)


def joined(lines: list, gap: float) -> list:
    """끝과 끝이 가깝고 방향이 이어지는 획을 가까운 것부터 하나로 잇는다. lines = [(점과 굵기와 진하기, 갈래)]."""
    lines = list(lines)
    while len(lines) > 1:
        ends = np.array([[p[0, :2], p[-1, :2]] for p, _ in lines])                      # 획, 앞뒤, xy
        way = np.array([[p[0, :2] - p[min(TAIL, len(p) - 1), :2], p[-1, :2] - p[-1 - min(TAIL, len(p) - 1), :2]] for p, _ in lines])
        way = way / np.maximum(np.linalg.norm(way, axis=2, keepdims=True), 1e-9)       # 끝에서 밖으로 나가는 쪽
        kind = {k: i for i, k in enumerate(dict.fromkeys(k for _, k in lines))}
        e, w, who = ends.reshape(-1, 2), way.reshape(-1, 2), np.repeat([kind[k] for _, k in lines], 2)
        to = e[None] - e[:, None]
        far = np.linalg.norm(to, axis=2)
        straight = -(w @ w.T)
        ahead = (to * w[:, None]).sum(2) / np.maximum(far, 1e-9)
        ok = (far <= gap) & (straight > 0.86) & ((far < 8) | (ahead > 0.5)) & (who[:, None] == who[None])
        own = np.arange(len(e)) // 2
        ok &= own[:, None] != own[None]
        if not ok.any():
            break
        i, j = np.unravel_index(np.where(ok, far, np.inf).argmin(), far.shape)
        a, b = lines[i // 2][0], lines[j // 2][0]
        one = np.concatenate([a if i % 2 else a[::-1], b[::-1] if j % 2 else b])
        new = (resample(one), lines[i // 2][1])
        lines = [x for n, x in enumerate(lines) if n not in (i // 2, j // 2)] + [new]
    return lines


def single(lines: list, near: float) -> list:
    """겹친 획을 뺀다. 윤곽과 긴 획이 남고, 끝만 겹친 획은 겹친 만큼 잘린다."""
    lines = sorted(lines, key=lambda x: (x[1][0] not in FIRST, -length(x[0])))
    kept: list = []
    for p, kind in lines:
        if kept:
            q = np.concatenate([k[0][:, :2] for k in kept])
            close = np.array([((q - x) ** 2).sum(1).min() for x in p[:, :2]]) < near ** 2
            if close.mean() > 0.55:
                continue
            i = np.where(~close)[0]
            p = p[max(0, i[0] - 3):i[-1] + 4]
        if len(p) > 1:
            kept.append((p, kind))
    return kept


def tidy(strokes: list[dict], options: dict | None = None) -> list[dict]:
    """획들을 정리해 새 획 목록을 준다. 갈래(source.note)와 레이어가 같은 획끼리만 잇는다."""
    o = {**OPTIONS, **(options or {})}
    if lost := sorted(set(o) - set(OPTIONS)):
        raise ValueError(f"모르는 항목: {', '.join(lost)}")
    lines, sample = [], {}
    for s in strokes:
        n = len(s["points"])
        full = lambda v: np.broadcast_to(np.asarray(v, float), (n,))
        kind = ((s.get("source") or {}).get("note", ""), s["layer"])
        sample.setdefault(kind, s)
        if n > 1:
            lines.append((resample(np.c_[np.asarray(s["points"], float), full(s["width"]), full(s["alpha"])]), kind))
    out = []
    for p, kind in single(joined(lines, o["join"]), o["double"]):
        if length(p) < o["least"]:
            continue
        cut, q = [0, *corners(p[:, :2], o["corner"]), len(p) - 1], p.copy()
        for a, b in zip(cut[:-1], cut[1:]):
            if b - a > 8:
                sigma = min(o["most"], max(2, (b - a) * o["even"]))
                while sigma > 0.3:
                    q[a:b + 1] = smooth(p[a:b + 1], sigma)
                    if np.linalg.norm(q[a:b + 1, :2] - p[a:b + 1, :2], axis=1).max() <= o["stray"]:
                        break
                    sigma *= 0.7
        q[:, 2:] = np.clip(smooth(p[:, 2:], 8), p[:, 2:].min(0), p[:, 2:].max(0))
        base = sample[kind]
        note = kind[0] or "line"
        k = sum(1 for x in out if x["source"]["note"] == note and x["layer"] == kind[1])
        out.append({"id": f"{kind[1]}/{note}/{k}", "layer": kind[1], "order": len(out), "points": q[:, :2].round(2).tolist(), "width": q[:, 2].round(2).tolist(),
                    "alpha": q[:, 3].round(3).tolist(), **({"brush": dict(base["brush"])} if base.get("brush") else {}),
                    "source": {**(base.get("source") or {}), "note": note}})
    return out
