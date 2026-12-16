"""선 계산: 다시 뽑기, 가우시안 평활, 다듬기(fair), 에르미트 사슬, 빛 굵기, 굽음 측정 (D-17).

단위는 픽셀이다. 열린 선과 닫힌 선을 나눠 받는다. 값은 재기만 하고 기준은 부르는 쪽이 정한다.
"""
from __future__ import annotations

import math

import numpy as np

from drawsmith.geometry import measure2d


def as_points(P) -> np.ndarray:
    return np.asarray(P, dtype=np.float64).reshape(-1, 2)


def length(P) -> float:
    P = as_points(P)
    return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()) if len(P) > 1 else 0.0


def resample(P, step: float = 3.0, closed: bool = False) -> np.ndarray:
    """호 길이 간격 step으로 다시 뽑는다. 열린 선은 끝점을 지킨다. 닫힌 선은 처음 점을 되풀이하지 않는다."""
    P = as_points(P)
    if len(P) < 2:
        return P.copy()
    if closed:
        P = np.vstack([P, P[:1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    if s[-1] <= 0:
        return P[:1].copy()
    if closed:
        u = np.linspace(0, s[-1], max(int(s[-1] / step), 8), endpoint=False)
    else:
        u = np.r_[np.arange(0, s[-1], step), s[-1]]
        if len(u) > 2 and u[-1] - u[-2] < 1e-9:
            u = u[:-1]
    return np.stack([np.interp(u, s, P[:, 0]), np.interp(u, s, P[:, 1])], 1)


def gsmooth(x, sigma: float) -> np.ndarray:
    """1차원 가우시안 평활(열린 선). 양 끝은 끝 기울기로 뒤집어 늘려 선이 줄어들지 않게 한다."""
    x = np.asarray(x, dtype=np.float64)
    if sigma <= 0 or len(x) < 3:
        return x.copy()
    r = min(int(3 * sigma) + 1, len(x) - 1)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    xx = np.concatenate([2 * x[0] - x[1:r + 1][::-1], x, 2 * x[-1] - x[-r - 1:-1][::-1]], 0)
    if x.ndim == 1:
        return np.convolve(xx, k, mode="same")[r:r + len(x)]
    return np.stack([np.convolve(xx[:, j], k, mode="same") for j in range(x.shape[1])], 1)[r:r + len(x)]


def cyc_smooth(P, sigma: float) -> np.ndarray:
    """닫힌 선 가우시안 평활."""
    P = as_points(P)
    if sigma <= 0 or len(P) < 3:
        return P.copy()
    r = min(int(3 * sigma) + 1, len(P) - 1)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    xx = np.concatenate([P[-r:], P, P[:r]], 0)
    return np.stack([np.convolve(xx[:, j], k, mode="valid") for j in range(2)], 1)


def hermite(p0, m0, p1, m1, n: int = 24) -> np.ndarray:
    t = np.linspace(0, 1, n)[:, None]
    return ((2 * t**3 - 3 * t**2 + 1) * p0 + (t**3 - 2 * t**2 + t) * m0
            + (-2 * t**3 + 3 * t**2) * p1 + (t**3 - t**2) * m1)


def chain(Q, samples: int = 20) -> np.ndarray:
    """손으로 찍은 점을 지나는 에르미트 사슬. 접선은 이웃 점 차이의 절반 (Catmull-Rom)."""
    Q = as_points(Q)
    if len(Q) < 2:
        return Q.copy()
    m = [(Q[min(i + 1, len(Q) - 1)] - Q[max(i - 1, 0)]) * 0.5 for i in range(len(Q))]
    out = [Q[0]]
    for i in range(len(Q) - 1):
        out += list(hermite(Q[i], m[i], Q[i + 1], m[i + 1], samples)[1:])
    return np.array(out)


def fair(P, sigma: float, passes: int = 3, step: float = 3.0, closed: bool = False) -> np.ndarray:
    """잔 굽음을 편다. 열린 선은 양 끝 위치와 방향을 지킨다 (끝으로 갈수록 평활을 덜 섞는다)."""
    if closed:
        Q = resample(P, step, closed=True)
        for _ in range(passes):
            Q = resample(cyc_smooth(Q, sigma), step, closed=True)
        return Q
    Q = resample(P, step)
    e = max(int(3 * sigma), 1)
    for _ in range(passes):
        S = gsmooth(Q, sigma)
        r = np.clip(np.arange(len(Q)) / e, 0, 1)
        r = np.minimum(r, r[::-1])[:, None]
        Q = resample(Q * (1 - r) + S * r, step)
    return Q


def dist_to_poly(q, P, closed: bool = True) -> float:
    A = as_points(P)
    if closed:
        B = np.roll(A, -1, 0)
    else:
        A, B = A[:-1], A[1:]
    AB = B - A
    t = np.clip(((q - A) * AB).sum(1) / np.maximum((AB * AB).sum(1), 1e-9), 0, 1)
    return float(np.linalg.norm(A + AB * t[:, None] - q, axis=1).min())


def shift(before, after) -> float:
    """다듬은 선이 원래 선에서 가장 멀리 움직인 거리(px)."""
    B = as_points(before)
    return max(dist_to_poly(a, B, closed=False) for a in as_points(after))


def light_weight(P, light, width, alpha=None, closed: bool = True, sigma: float = 6.0, side: float | None = None):
    """빛 반대쪽일수록 굵고 진하게. light는 빛이 오는 쪽 화면 방향 (예: [-0.6, -0.8], 왼쪽 위).
    side는 바깥쪽 부호 (+1이면 진행 방향 오른쪽 법선 [ty, -tx]가 바깥). 없으면 선 자체의 감김 방향으로 정한다.
    닫힌 선에서 자른 조각은 자체 감김이 부모와 반대일 수 있으니 부모 기준 부호를 넘긴다 (piece_side).
    돌려주는 값: (점, 굵기 목록, 농도 목록). 닫힌 선이면 처음 점을 끝에 한 번 더 붙인다."""
    Q = as_points(P)
    if closed:
        Q = np.vstack([Q, Q[:1]])
    L = np.asarray(light, dtype=np.float64)
    L = L / np.linalg.norm(L)
    T = np.gradient(Q, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9
    if side is None:
        side = 1.0 if measure2d.signed_area(Q[:-1] if closed else Q) > 0 else -1.0
    sign = 1.0 if side > 0 else -1.0
    N = np.stack([T[:, 1], -T[:, 0]], 1) * sign
    s = gsmooth(np.clip(-(N @ L), 0, 1), sigma)
    lo, hi = width
    a_lo, a_hi = alpha if alpha is not None else (0.55, 0.95)
    return Q, (lo + (hi - lo) * s), (a_lo + (a_hi - a_lo) * s)


# ---------- 굽음 측정 ----------

def bend_profile(P, step: float = 3.0):
    Q = resample(P, step)
    th = np.unwrap(np.arctan2(np.diff(Q[:, 1]), np.diff(Q[:, 0])))
    return Q, th


def bend(P, scale: float, step: float = 3.0, crowd_len: float = 0.1, shelf_turn: float = 25.0,
         shelf_edge: float = 0.05, skip: tuple[float, float] | None = None) -> dict:
    """- corner_deg: 꼭짓점 하나(step 간격)의 최대 꺾임
    - crowd_deg: crowd_len(H) 길이 안의 최대 꺾임
    - shelf_px: 거의 곧은 구간(꼭짓점마다 5° 미만) 중 양 끝 shelf_edge(H) 안에서 각각 shelf_turn° 넘게 꺾이는 것의 최대 길이
    - concave_px: 볼록 껍질에서 안으로 들어간 최대 깊이
    skip=(앞 px, 뒤 px)를 주면 열린 선 양 끝 그 호 길이 안의 꺾임은 corner_deg·crowd_deg에서 빼고,
    대신 끝마다 그 안의 최대 꺾임을 end_corner_deg [앞, 뒤]로 낸다 (빼지 않은 끝은 null)."""
    Q, th = bend_profile(P, step)
    if len(th) < 3:
        out = dict(corner_deg=0.0, crowd_deg=0.0, shelf_px=0.0, concave_px=0.0)
        if skip is not None:
            out["end_corner_deg"] = [0.0 if s > 0 else None for s in skip]
        return out
    turn = np.degrees(np.abs(np.diff(th)))
    k = max(int(crowd_len * scale / step), 1)
    crowd = np.degrees(np.abs(th[k:] - th[:-k])) if len(th) > k else np.array([0.0])
    ends = None
    if skip is not None:
        L = (len(Q) - 1) * step
        s0, s1 = (max(float(s), 0.0) for s in skip)
        at = (np.arange(len(turn)) + 1) * step              # turn[i]는 점 Q[i+1]에 있다
        head, tail = at < s0, at > L - s1
        ends = [float(turn[head].max()) if s0 > 0 and head.any() else (0.0 if s0 > 0 else None),
                float(turn[tail].max()) if s1 > 0 and tail.any() else (0.0 if s1 > 0 else None)]
        keep = ~(head | tail)
        turn_kept = turn[keep] if keep.any() else np.array([0.0])
        if len(th) > k:
            lo = (np.arange(len(crowd)) + 0.5) * step         # crowd[i]는 th[i]..th[i+k] 구간
            ok = (lo >= s0) & (lo + k * step <= L - s1)
            crowd = crowd[ok] if ok.any() else np.array([0.0])
    else:
        turn_kept = turn
    e = max(int(shelf_edge * scale / step), 1)
    shelf, i = 0.0, 0
    while i < len(turn):
        if turn[i] >= 5:
            i += 1
            continue
        j = i
        while j < len(turn) and turn[j] < 5:
            j += 1
        a = np.degrees(abs(th[i] - th[max(i - e, 0)]))
        b = np.degrees(abs(th[min(j + e, len(th) - 1)] - th[j]))
        if a > shelf_turn and b > shelf_turn:
            shelf = max(shelf, (j - i) * step)
        i = j
    try:
        hull = measure2d.hull(Q)
        concave = max(dist_to_poly(q, hull) for q in Q)
    except ValueError:
        concave = 0.0
    out = dict(corner_deg=float(turn_kept.max()), crowd_deg=float(crowd.max()), shelf_px=float(shelf),
               concave_px=float(concave))
    if ends is not None:
        out["end_corner_deg"] = ends
    return out


def corners(P, min_deg: float, step: float = 3.0, merge_px: float = 20.0, closed: bool = False) -> list[dict]:
    """꼭짓점 하나(step 간격)의 꺾임이 min_deg 이상인 자리. 호 길이 merge_px 안의 자리는 하나로 묶고
    가장 크게 꺾인 점을 남긴다. 반환: [{"x", "y", "deg"}], 선을 따라가는 순서. 열린 선이면 가까운 끝까지 호 길이
    "from_end"(px)를 더한다. 기준값은 부르는 쪽이 정한다."""
    Q = resample(P, step, closed=closed)
    if closed and len(Q) > 2:
        Q = np.vstack([Q, Q[:2]])
    if len(Q) < 3:
        return []
    d = np.diff(Q, axis=0)
    a = np.arctan2(d[:, 1], d[:, 0])
    turn = np.degrees(np.abs((np.diff(a) + np.pi) % (2 * np.pi) - np.pi))
    at = Q[1:-1]
    n = len(turn)
    hit = [i for i in range(n) if turn[i] >= min_deg]
    gap = max(int(round(merge_px / step)), 1)
    groups: list[list[int]] = []
    for i in hit:
        if groups and i - groups[-1][-1] <= gap:
            groups[-1].append(i)
        else:
            groups.append([i])
    if closed and len(groups) > 1 and groups[0][0] + n - groups[-1][-1] <= gap:
        groups[0] = groups.pop() + groups[0]
    out = []
    total = (len(Q) - 1) * step
    for g in groups:
        i = max(g, key=lambda j: turn[j])
        q = {"x": round(float(at[i, 0]), 1), "y": round(float(at[i, 1]), 1), "deg": round(float(turn[i]), 1)}
        if not closed:   # 가까운 끝까지 호 길이. 끝에서 몇 px인지 보고 끝 모양인지 가운데 꺾임인지 가른다
            q["from_end"] = round(float(min((i + 1) * step, total - (i + 1) * step)), 1)
        out.append(q)
    return out


def reversals(P, step: float = 3.0, min_turn: float = 0.4) -> int:
    """굽음 방향이 뒤집힌 횟수. 꼭짓점마다 min_turn(도)보다 작은 굽음은 곧은 것으로 본다."""
    _, th = bend_profile(P, step)
    if len(th) < 2:
        return 0
    k = gsmooth(np.degrees(np.diff(th)), 1.0)
    big = k[np.abs(k) > min_turn]
    return int(np.sum(np.diff(np.sign(big)) != 0)) if len(big) > 1 else 0


def join_deg(curve, base) -> tuple[float, float]:
    """선 양 끝이 닫힌 선(base)에 붙는 곳의 방향 차이(도). base 접선은 선 진행 방향 쪽으로 맞춘다."""
    C, S = as_points(curve), as_points(base)
    n = len(S)

    def ang(a, b):
        a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
        return float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))

    out = []
    for end, inward in ((0, C[min(4, len(C) - 1)] - C[0]), (len(C) - 1, C[-1] - C[max(len(C) - 5, 0)])):
        k = int(np.argmin(np.linalg.norm(S - C[end], axis=1)))
        t = S[(k + 3) % n] - S[(k - 3) % n]
        if t @ inward < 0:
            t = -t
        out.append(ang(inward, t))
    return out[0], out[1]


# ---------- 닫힌 선 조각 ----------

def nearest(S, p) -> int:
    return int(np.argmin(np.linalg.norm(as_points(S) - np.asarray(p, dtype=np.float64), axis=1)))


def cut_open(S, start, end, longer: bool = False) -> np.ndarray:
    """닫힌 선 S에서 start에 가장 가까운 점부터 end에 가장 가까운 점까지. 기본은 두 길 중 짧은 쪽."""
    S = as_points(S)
    n = len(S)
    i, j = nearest(S, start), nearest(S, end)
    fwd = S[[(i + k) % n for k in range(((j - i) % n) + 1)]]
    back = S[[(i - k) % n for k in range(((i - j) % n) + 1)]]
    short, long_ = (fwd, back) if length(fwd) <= length(back) else (back, fwd)
    return long_ if longer else short


def closed_side(S) -> float:
    """닫힌 선의 바깥쪽 부호 (light_weight의 side)."""
    return 1.0 if measure2d.signed_area(as_points(S)) > 0 else -1.0


def piece_side(S, piece) -> float:
    """닫힌 선 S에서 자른 조각(cut_open 결과)의 바깥쪽 부호. 조각이 S를 거꾸로 따라가면 부호를 뒤집는다."""
    S, C = as_points(S), as_points(piece)
    side = closed_side(S)
    if len(C) < 2:
        return side
    n = len(S)
    forward = (nearest(S, C[1]) - nearest(S, C[0])) % n == 1
    return side if forward else -side


def side_near(S, P, probe: float = 6.0) -> float | None:
    """닫힌 선 S 위나 근처를 지나는 열린 선 P의 바깥쪽 부호 (light_weight의 side).

    P의 점마다 진행 방향 오른쪽 법선 [ty, -tx]으로 probe px 떨어진 두 점(오른쪽, 왼쪽)이 S 안인지 보고,
    한쪽만 안이면 안이 아닌 쪽을 바깥으로 센다. 많이 나온 쪽을 돌려준다. 두 쪽 모두 안이거나 밖인 점은 세지 않는다.
    셀 점이 없으면 None (부르는 쪽이 선 자체 감김으로 정함).
    선 자체 감김은 S 안쪽으로 휜(오목한) 선에서 바깥을 거꾸로 잡는다 (t50)."""
    from drawsmith.geometry import clip as _clip

    Q = as_points(P)
    if len(Q) < 2:
        return None
    T = np.gradient(Q, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9
    R = np.stack([T[:, 1], -T[:, 0]], 1)
    S = as_points(S)
    right = _clip.contains(S, Q + R * probe)
    left = _clip.contains(S, Q - R * probe)
    out_right = int(np.sum(left & ~right))
    out_left = int(np.sum(right & ~left))
    if out_right == out_left:
        return None
    return 1.0 if out_right > out_left else -1.0


def splice(S, curve, step: float = 3.0, sigma: float = 0.0) -> np.ndarray:
    """닫힌 선 S에서 curve 양 끝에 가장 가까운 두 점 사이 짧은 구간을 curve로 바꾼 닫힌 선."""
    S, C = as_points(S), as_points(curve)
    n = len(S)
    i, j = nearest(S, C[0]), nearest(S, C[-1])
    fwd_len = ((j - i) % n)
    # C가 i→j로 가므로, 남는 쪽은 j→i(앞으로)다. i→j 앞쪽 구간이 더 짧으면 그 구간을 바꾼다.
    rest_fwd = S[[(j + k) % n for k in range(((i - j) % n) + 1)]]   # j → i
    rest_back = S[[(j - k) % n for k in range(((j - i) % n) + 1)]]  # j → i 뒤로
    if fwd_len <= n - fwd_len:
        loop = np.vstack([C, rest_fwd[1:-1]])
    else:
        loop = np.vstack([C, rest_back[1:-1]])
    loop = resample(loop, step, closed=True)
    return cyc_smooth(loop, sigma) if sigma > 0 else loop


def bridge(S, near, half_px: float, bulge: float, step: float = 3.0, sigma: float = 2.0):
    """닫힌 선 S의 near 근처 모서리를 잇는 선. 양 끝은 S 위, 끝 방향은 S 접선.
    bulge는 구간 길이 비율로, + 원래 모서리 쪽으로 부풀림, − 안쪽으로 조임, 0 팽팽."""
    S = as_points(S)
    n = len(S)
    k = nearest(S, near)
    s = max(int(round(half_px / step)), 2)
    i, j = (k - s) % n, (k + s) % n

    def tangent(q):
        t = S[(q + 3) % n] - S[(q - 3) % n]
        return t / np.linalg.norm(t)

    p0, p1 = S[i], S[j]
    d = float(np.linalg.norm(p1 - p0))
    nrm = np.array([-(p1 - p0)[1], (p1 - p0)[0]]) / d
    side = 1.0 if (S[k] - (p0 + p1) / 2) @ nrm > 0 else -1.0
    base = hermite(p0, tangent(i) * d, p1, tangent(j) * d, 30)
    tt = np.linspace(0, 1, len(base))[:, None]
    return fair(base + side * bulge * d * np.sin(np.pi * tt) * nrm, sigma, step=step)
