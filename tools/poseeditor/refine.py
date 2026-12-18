"""몸 메시 일부를 잘게 나누기: 근육 사이 좁은 골이 꼭짓점 사이에서 번지지 않게.

편집기는 원래 메시로 뼈·근육·살을 모두 셈한 뒤, 나뉜 자리의 새 정점을 모서리 가운데에 놓고
그 자리에서 따로 센 골·칸 높이만 더함 (muscle.js musFine). 근육 자료가 fine.P, fine.T와
새 정점마다의 골(G)·칸(D) 값을 함께 실어 옴.
"""
import numpy as np


def triangles(F, remap):
    """편집기와 같은 삼각형 (build.py와 같은 부채꼴 나눔)."""
    tri = []
    for f in F:
        f = [remap[i] for i in f]
        for k in range(1, len(f) - 1): tri.append((f[0], f[k], f[k + 1]))
    return tri


def inside(r):
    """자리 하나: (점이 안에 있는지 보는 함수, 나눌 횟수)."""
    if isinstance(r, dict):
        a, b, rad = np.asarray(r["a"], float), np.asarray(r["b"], float), float(r["r"]); ab = b - a; L2 = float(ab @ ab)
        def f(p):
            t = 0.0 if L2 == 0 else min(1.0, max(0.0, float((p - a) @ ab) / L2))
            return float(np.linalg.norm(p - (a + t * ab))) <= rad
        return f, int(r.get("n", 2))
    c, rr = np.asarray(r[:3], float), np.asarray(r[3:6], float)
    return (lambda p: float((((p - c) / rr) ** 2).sum()) <= 1.0), int(r[6]) if len(r) > 6 else 2


def refine(V, tri, regions):
    """타원체 안의 삼각형을 4개로 나누기를 거듭. 경계 삼각형은 나뉜 모서리 수에 맞춰 2·3개로 (틈 없이).

    regions: 자리 목록 (V와 같은 좌표). [x, y, z, rx, ry, rz, 횟수]는 타원체,
    {"a": [x, y, z], "b": [x, y, z], "r": 반지름, "n": 횟수}는 a–b 선분 둘레 캡슐 (팔다리처럼 비스듬한 자리).
    돌려줌: (P, T, pos). P는 새 정점마다 (a, b) 모서리 양 끝 (앞서 만든 새 정점일 수 있음, 만든 차례),
    T는 그릴 삼각형 전체, pos는 쉬는 자리 (원래 정점 + 새 정점, 모서리 가운데).
    """
    pos = [np.asarray(p, float) for p in V]; P = []; T = [tuple(int(i) for i in t) for t in tri]
    R = [inside(r) for r in regions]
    for lv in range(max([n for _, n in R], default=0)):   # 겹친 자리도 한 번만: 한 단계마다 어느 자리든 안이면 나눔
        ins = [any(n > lv and f(p) for f, n in R) for p in pos]
        split = set()
        for a, b, cc in T:
            if ins[a] and ins[b] and ins[cc]: split |= {(min(a, b), max(a, b)), (min(b, cc), max(b, cc)), (min(cc, a), max(cc, a))}
        mid = {}
        for e in sorted(split):
            mid[e] = len(pos); pos.append((pos[e[0]] + pos[e[1]]) / 2); P.append(e)
        m = lambda a, b: mid.get((min(a, b), max(a, b)))
        T2 = []
        for a, b, cc in T:
            ab, bc, ca = m(a, b), m(b, cc), m(cc, a)
            k = (ab is not None) + (bc is not None) + (ca is not None)
            if k == 0: T2.append((a, b, cc)); continue
            if k == 3: T2 += [(a, ab, ca), (ab, b, bc), (ca, bc, cc), (ab, bc, ca)]; continue
            for _r in range(3):   # 돌려서 나뉜 모서리가 ab (둘이면 ab, bc)가 되게, 감는 방향은 그대로
                if ab is not None and (k == 1 or bc is not None): break
                a, b, cc = b, cc, a; ab, bc, ca = bc, ca, ab
            if k == 1: T2 += [(a, ab, cc), (ab, b, cc)]
            else: T2 += [(a, ab, cc), (ab, b, bc), (ab, bc, cc)]
        T = T2
    return P, T, np.array(pos)


def lerp(base, P):
    """원래 정점 값(base)을 새 정점까지 모서리 가운데 값으로 늘림."""
    out = list(np.asarray(base, float))
    for a, b in P: out.append((out[a] + out[b]) / 2)
    return np.array(out)
