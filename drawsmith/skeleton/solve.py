"""골격 계산 (ARCHITECTURE.md D-03 계산 방법).

관절을 부모부터 한 번씩 훑으며 관절마다 월드 회전과 위치를 정한다. 부모가 먼저 정해지므로
몸통을 돌려도 그 아래 곡선 모양과 IK 목표는 다시 맞춰진다. 관절 하나의 값은 아래 순서로 정한다.

1. `curves`: 곡선 위 관절은 SP-4 방식(뼈 길이 유지)으로 곡선에 놓는다. 곡선의 이웃 두 관절 가운데
   부모 쪽 관절은 자식 쪽 뼈가 곡선 배치 방향을 향하도록 가장 작은 회전으로 돈다.
   - 곡선은 모양(뼈 방향)을 정한다. 위치는 뿌리 관절이 곡선에 있을 때만 곡선 그대로이고, 아니면 곡선의
     맨 위 관절(뿌리에 가장 가까운 관절)이 부모에서 이어진 자리에 오고 나머지가 그 모양을 따른다.
   - 맨 위 관절은 곡선이 위아래 두 자식으로 갈 수 있다. 그러면 곡선 앞쪽 자식을 정확히 맞추고, 뒤쪽 자식은
     앞쪽 뼈를 축으로 도는 회전으로 가장 가깝게 맞춘다.
2. `ik`: 사슬 뿌리의 위치가 정해지면 두 마디 해석적 IK로 가운데·끝 관절 자리를 구하고, 뿌리와 가운데
   관절이 그쪽을 향하도록 돈다.
3. `rotations`: 곡선·IK가 정하지 않은 관절은 부모에 대한 로컬 회전(flex, abduct, twist)이다.
   곡선·IK가 방향을 정한 관절에는 `twist`만 쓰고(정해진 뼈를 축으로 돈다), `flex`·`abduct`는 쓰지 않고 알린다.
4. `overrides`: 앞에서 정한 그 관절의 로컬 값에서 준 축만 바꾼다. 곡선·IK 결과를 깨도 막지 않는다.

가동 범위는 막지 않는다. 곡선·IK 목표에서 벗어난 결과는 경고로 알린다.
로컬 회전은 관절 로컬 축 `frames`(열: x 굽힘, y 뼈, z) 기준 R = R_flex · R_abduct · R_twist다 (core.quat).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from drawsmith.core import quat
from drawsmith.core.spline import Spline3
from drawsmith.skeleton.ik import two_bone
from drawsmith.skeleton.schema import Curve, Pose, Skeleton

DENSE = 4096
"""곡선 위 배치에서 곡선을 걷는 표본 수 (SP-4)."""
BISECT = 50
CURVE_END_TOLERANCE = 1e-3
"""곡선이 사슬보다 이만큼(H) 넘게 길면 "곡선 끝 남음"을 알린다."""
POSITION_TOLERANCE = 1e-6
AXES = ("flex", "abduct", "twist")


@dataclass(frozen=True)
class Placement:
    curve: Curve
    points: np.ndarray
    """(k, 3) 곡선 관절 순서대로 놓인 자리."""
    notes: tuple[str, ...]


@dataclass(frozen=True)
class Solved:
    skeleton: Skeleton
    positions: np.ndarray
    """(n, 3) 관절 3D 위치."""
    rotations: np.ndarray
    """(n, 3, 3) 관절 월드 회전 (기준 자세 대비)."""
    ik: dict[str, dict]
    """사슬 이름 → {target, distance}. distance는 끝 관절과 목표점 사이 거리."""
    warnings: tuple[str, ...]


def solve(skeleton: Skeleton, pose: Pose) -> Solved:
    n = len(skeleton.names)
    names, parents, offsets, frames = skeleton.names, skeleton.parents, skeleton.offsets, skeleton.frames
    warnings: list[str] = []

    placements = [place_on_curve(c, skeleton) for c in pose.curves]
    aims: dict[int, list[tuple[int, np.ndarray]]] = {}
    root_position = skeleton.root_position
    for pl in placements:
        warnings += pl.notes
        js = pl.curve.joints
        for k in range(1, len(js)):
            a, b = js[k - 1], js[k]
            p, c = (a, b) if parents[b] == a else (b, a)
            d = pl.points[js.index(c)] - pl.points[js.index(p)]
            aims.setdefault(p, []).append((c, d / np.linalg.norm(d)))
        if 0 in js:
            root_position = pl.points[js.index(0)]
    ik_roots = {chain[0]: name for name, chain in skeleton.chains.items() if name in pose.ik}
    # 사슬 뿌리가 곡선의 부모 쪽 관절이면 방향을 둘이 정하게 되므로 parse_pose가 막는다.

    P = np.zeros((n, 3))
    W = np.zeros((n, 3, 3))
    ik_aims: dict[int, np.ndarray] = {}
    hinge_W: dict[int, np.ndarray] = {}
    for i in range(n):
        p = parents[i]
        Wp = np.eye(3) if p < 0 else W[p]
        P[i] = root_position if p < 0 else P[p] + Wp @ offsets[i]
        given = pose.rotations.get(i, {})
        cons = aims.get(i)
        if i in ik_roots:
            cname = ik_roots[i]
            _, m, e = skeleton.chains[cname]
            spec = pose.ik[cname]
            fallback = Wp @ offsets[m]
            sol = two_bone(P[i], spec["target"], float(np.linalg.norm(offsets[m])),
                           float(np.linalg.norm(offsets[e])), spec["pole"], fallback)
            warnings += [f"ik[{cname!r}]: {note}" for note in sol.notes]
            cons = [(m, _unit(sol.mid - P[i]))]
            ik_aims[m] = _unit(sol.end - sol.mid)
            if spec.get("hinge"):
                if given.get("twist"):
                    warnings.append(f"rotations[{names[i]!r}]: 경첩 사슬 {cname!r}의 뿌리라 twist를 쓰지 않았습니다 "
                                    "(비틀림은 굽힘 평면이 정함).")
                given = {k: v for k, v in given.items() if k != "twist"}
                hinge_W[i] = _hinge_frame(offsets[m], frames[m][:, 0], cons[0][1], sol.normal)
        elif i in ik_aims:
            cons = [(skeleton.chains[_chain_of(skeleton, i)][2], ik_aims[i])]
        if cons:
            ignored = [a for a in ("flex", "abduct") if a in given]
            if ignored:
                warnings.append(f"rotations[{names[i]!r}]: 곡선·IK가 방향을 정한 관절이라 "
                                f"{', '.join(ignored)}를 쓰지 않았습니다 (바꾸려면 overrides).")
            twist = given.get("twist", 0.0)
            if twist and len(cons) > 1:
                warnings.append(f"rotations[{names[i]!r}]: 곡선이 두 방향을 정한 관절이라 twist를 쓰지 않았습니다.")
            Wi = hinge_W[i] if i in hinge_W else _aim(Wp, offsets, cons, twist, frames[i])
        else:
            Wi = Wp @ _local_matrix(frames[i], given)
        if i in pose.overrides:
            angles = local_angles(Wp.T @ Wi, frames[i])
            angles.update(pose.overrides[i])
            Wi = Wp @ _local_matrix(frames[i], angles)
        W[i] = Wi

    for pl in placements:
        warnings += _curve_drift(pl, P, skeleton)
    ik_out = {}
    for cname, spec in pose.ik.items():
        e = skeleton.chains[cname][2]
        dist = float(np.linalg.norm(P[e] - spec["target"]))
        ik_out[cname] = {"target": spec["target"], "distance": dist}
        if dist > POSITION_TOLERANCE and not any(w.startswith(f"ik[{cname!r}]") for w in warnings):
            warnings.append(f"ik[{cname!r}]: 끝 관절 {names[e]!r}이 목표점에서 {dist:.4f} 떨어졌습니다 (overrides 때문).")
    return Solved(skeleton, P, W, ik_out, tuple(warnings))


# ---------- 곡선 위 배치 (SP-4 B 방식) ----------

def place_on_curve(curve: Curve, skeleton: Skeleton) -> Placement:
    """첫 관절을 곡선 시작에 두고, 다음 관절은 앞 관절에서 직선 거리가 뼈 길이인 곡선 위 첫 점에 둔다.
    곡선 표본을 앞으로만 걸으며 거리가 뼈 길이를 넘는 첫 칸을 찾고 이분법으로 맞춘다."""
    spline = Spline3(curve.points)
    js = curve.joints
    bones = [float(np.linalg.norm(skeleton.offsets[b if skeleton.parents[b] == a else a]))
             for a, b in zip(js, js[1:])]
    grid = np.linspace(0.0, 1.0, DENSE)
    pts = spline.at(grid)
    out = [pts[0]]
    k, s_prev, short_from = 0, 0.0, None
    end_dir = spline.tangent(1.0)
    for idx, L in enumerate(bones):
        p = out[-1]
        if short_from is None:
            d = np.linalg.norm(pts[k:] - p, axis=1)
            hit = np.nonzero(d >= L)[0]
            if len(hit):
                j = k + int(hit[0])
                lo, hi = (grid[j - 1] if j > k else s_prev), grid[j]
                for _ in range(BISECT):
                    mid = 0.5 * (lo + hi)
                    if np.linalg.norm(spline.at(mid) - p) < L:
                        lo = mid
                    else:
                        hi = mid
                s_prev = hi
                out.append(spline.at(hi))
                k = max(j - 1, 0)
                continue
            short_from = idx + 1
        out.append(p + L * end_dir)
    notes = []
    label = f"curves[{curve.id!r}]"
    if short_from is not None:
        rest = ", ".join(skeleton.names[j] for j in js[short_from:])
        notes.append(f"{label}: 곡선이 사슬보다 짧아 {rest}을 곡선 끝 접선으로 곧게 이었습니다.")
    else:
        left = (1.0 - s_prev) * spline.length if len(js) > 1 else spline.length
        if left > CURVE_END_TOLERANCE:
            notes.append(f"{label}: 곡선이 사슬보다 길어 끝 {left:.4f}이 남았습니다.")
    return Placement(curve, np.array(out), tuple(notes))


def _curve_drift(pl: Placement, P: np.ndarray, skeleton: Skeleton) -> list[str]:
    js = list(pl.curve.joints)
    anchor = min(js)
    ka = js.index(anchor)
    label = f"curves[{pl.curve.id!r}]"
    out = []
    shift = P[anchor] - pl.points[ka]
    if np.linalg.norm(shift) > POSITION_TOLERANCE:
        out.append(f"{label}: 맨 위 관절 {skeleton.names[anchor]!r}이 부모에서 이어진 자리라 곡선에서 "
                   f"{np.linalg.norm(shift):.4f} 떨어졌습니다. 곡선 관절은 곡선 모양을 그만큼 옮긴 자리에 있습니다.")
    drift = [np.linalg.norm(P[j] - pl.points[k] - shift) for k, j in enumerate(js)]
    worst = int(np.argmax(drift))
    if drift[worst] > POSITION_TOLERANCE:
        out.append(f"{label}: 관절 {skeleton.names[js[worst]]!r}이 곡선 모양에서 {drift[worst]:.4f} 벗어났습니다 "
                   "(두 갈래 곡선이나 overrides 때문).")
    return out


# ---------- 회전 ----------

def _hinge_frame(bone, axis, d, normal) -> np.ndarray:
    """경첩 사슬 뿌리의 월드 회전: 쉬는 자세의 뼈 방향 `bone`을 d로, 가운데 관절 굽힘 축 `axis`를 굽힘 평면 법선으로."""
    o = _unit(np.asarray(bone, float))
    a = _unit(axis - np.dot(axis, o) * o)
    L = np.column_stack([o, a, np.cross(o, a)])
    Wd = np.column_stack([d, normal, np.cross(d, normal)])
    return Wd @ L.T


def _aim(Wp, offsets, cons, twist, frame) -> np.ndarray:
    """로컬 회전 0에서 시작해 cons[0]의 자식 뼈를 방향 d에 맞추는 가장 작은 회전을 더한다."""
    c1, d1 = cons[0]
    W = _rotation_between(Wp @ offsets[c1], d1, Wp @ frame[:, 0]) @ Wp
    if len(cons) > 1:
        c2, d2 = cons[1]
        a = _reject(W @ offsets[c2], d1)
        b = _reject(d2, d1)
        if np.linalg.norm(a) > 1e-9 and np.linalg.norm(b) > 1e-9:
            ang = math.atan2(float(np.dot(np.cross(a, b), d1)), float(np.dot(a, b)))
            W = axis_angle(d1, math.degrees(ang)) @ W
    elif twist:
        W = axis_angle(d1, twist) @ W
    return W


def _local_matrix(frame: np.ndarray, angles: dict[str, float]) -> np.ndarray:
    """로컬 해부학 각도 → 기준 자세 월드 좌표의 회전 F · R · Fᵀ."""
    R = quat.to_matrix(quat.from_anatomical(*(angles.get(a, 0.0) for a in AXES)))
    return frame @ R @ frame.T


def local_angles(L: np.ndarray, frame: np.ndarray) -> dict[str, float]:
    """부모 대비 회전 L(기준 자세 월드 좌표) → {flex, abduct, twist} 도. R = Rx(flex)·Rz(abduct)·Ry(twist)."""
    R = frame.T @ L @ frame
    sb = float(np.clip(-R[0, 1], -1.0, 1.0))
    abduct = math.asin(sb)
    if math.sqrt(max(0.0, 1.0 - sb * sb)) > 1e-9:
        flex = math.atan2(R[2, 1], R[1, 1])
        twist = math.atan2(R[0, 2], R[0, 0])
    else:  # abduct ±90°: flex와 twist를 나눌 수 없어 twist를 0으로 둔다
        twist = 0.0
        flex = math.atan2(-R[1, 2], R[1, 0] * sb)
    return {"flex": math.degrees(flex), "abduct": math.degrees(abduct), "twist": math.degrees(twist)}


def axis_angle(axis, deg: float) -> np.ndarray:
    return quat.to_matrix(quat.from_axis_angle(axis, deg))


def _rotation_between(v, d, hint) -> np.ndarray:
    """v 방향을 d 방향으로 보내는 가장 작은 회전. 정반대면 hint(v에 수직 성분)를 축으로 180° 돈다."""
    v = _unit(v)
    axis = np.cross(v, d)
    s, c = float(np.linalg.norm(axis)), float(np.dot(v, d))
    if s < 1e-12:
        if c > 0:
            return np.eye(3)
        axis = _reject(hint, v)
        if np.linalg.norm(axis) < 1e-9:
            axis = _reject(np.array([1.0, 0.0, 0.0]) if abs(v[0]) < 0.9 else np.array([0.0, 0.0, 1.0]), v)
        return axis_angle(axis, 180.0)
    return axis_angle(axis, math.degrees(math.atan2(s, c)))


def _chain_of(skeleton: Skeleton, mid: int) -> str:
    return next(name for name, ch in skeleton.chains.items() if ch[1] == mid)


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def _reject(v, axis) -> np.ndarray:
    return v - np.dot(v, axis) * axis
