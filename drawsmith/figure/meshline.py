"""메시 윤곽선 (ARCHITECTURE.md D-24).

자세 잡힌 메시(`drawsmith.mesh/1`)를 카메라로 투영해 보이는 윤곽을 폴리선으로 낸다.
면을 깊이(면 평균) 순으로 2배 해상도에 칠해 면 번호 버퍼를 만들고, 앞면·뒷면이 갈리는 모서리(열린 가장자리 포함)
가운데 보이는 것을 골라 꼭짓점으로 잇는다. 무엇을 선으로 쓸지는 선 계획(`curve`)이 정한다.
"""
from __future__ import annotations

import numpy as np

from drawsmith.geometry.camera import Camera

SS = 2


class MeshLineError(Exception):
    def __init__(self, message: str, where: str = ""):
        super().__init__(f"{where}: {message}" if where else message)
        self.message, self.where = message, where


def camera_of(cam: dict):
    if not isinstance(cam, dict) or not {"yaw", "pitch", "scale", "origin"} <= set(cam):
        raise MeshLineError("camera에 yaw, pitch, scale, origin이 있어야 합니다.", "camera")
    c = Camera(yaw=float(cam["yaw"]), pitch=float(cam["pitch"]), target=tuple(cam.get("target", (0, 0, 0))))
    return c, float(cam["scale"]), [float(v) for v in cam["origin"]]


def lines(mesh: dict, tol: float = 0.15, min_px: float = 6.0, size=None) -> tuple[dict, dict]:
    """→ ({id: {"points", "closed", "kind", "bone"}}, 정보). silhouette은 가장 큰 바깥 윤곽(닫힘)."""
    from PIL import Image, ImageDraw

    from drawsmith.figure.outline import largest_contour

    try:
        V = np.asarray(mesh["vertices"], dtype=np.float64)
        F = [list(map(int, f)) for f in mesh["faces"]]
    except (KeyError, TypeError, ValueError):
        raise MeshLineError("vertices, faces가 필요합니다.", "") from None
    if V.ndim != 2 or V.shape[1] != 3 or not F:
        raise MeshLineError("vertices는 [x, y, z] 목록, faces는 비어 있지 않아야 합니다.", "")
    if min(min(f) for f in F) < 0 or max(max(f) for f in F) >= len(V) or min(len(f) for f in F) < 3:
        raise MeshLineError("면 정점 번호가 범위 밖이거나 면 꼭짓점이 3개 미만입니다.", "faces")
    cam, scale, origin = camera_of(mesh.get("camera"))
    px, depth = cam.to_pixels(V, scale, origin)
    near = -depth  # 클수록 카메라 쪽
    tocam = -cam.forward
    vb = np.asarray(mesh.get("vertex_bone", [-1] * len(V)), dtype=int)
    names = list(mesh.get("bones", []))

    fd = np.array([near[f].mean() for f in F])
    nrm = np.array([np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]]) for f in F])
    front = (nrm @ tocam) > 0
    if size is None:
        size = mesh.get("camera", {}).get("size")
    if size is None:
        hi = px.max(0)
        size = [int(np.ceil(hi[0])) + 20, int(np.ceil(hi[1])) + 20]
    W, H = int(size[0]) * SS, int(size[1]) * SS
    img = Image.new("I", (W, H), -1)
    dr = ImageDraw.Draw(img)
    for i in np.lexsort((np.arange(len(F)), fd)):
        f = F[i]
        dr.polygon([(float(px[v, 0] * SS), float(px[v, 1] * SS)) for v in f], fill=int(i))
    ids = np.asarray(img, dtype=np.int64)
    dbuf = np.where(ids >= 0, fd[np.clip(ids, 0, None)], -np.inf)

    emap: dict = {}
    for i, f in enumerate(F):
        for j in range(len(f)):
            a, b = f[j], f[(j + 1) % len(f)]
            emap.setdefault((a, b) if a < b else (b, a), []).append(i)
    sel = []
    for (a, b), fs in sorted(emap.items()):
        if len(fs) == 2 and front[fs[0]] == front[fs[1]]:
            continue
        if len(fs) > 2:
            continue
        vis = 0
        bg = 0
        for t in (0.25, 0.5, 0.75):
            x = int((px[a, 0] * (1 - t) + px[b, 0] * t) * SS)
            y = int((px[a, 1] * (1 - t) + px[b, 1] * t) * SS)
            if not (0 <= x < W and 0 <= y < H):
                continue
            en = near[a] * (1 - t) + near[b] * t
            if ids[y, x] < 0 or dbuf[y, x] <= en + tol:
                vis += 1
            # 바깥 윤곽인지: 모서리 둘레 몇 칸에 빈칸이 있는가
            ys, xs = slice(max(y - 3, 0), y + 4), slice(max(x - 3, 0), x + 4)
            if (ids[ys, xs] < 0).any():
                bg += 1
        if vis >= 2:
            sel.append((a, b, bg >= 2))

    # 꼭짓점으로 잇기 (갈림길에서 끊음)
    adj: dict = {}
    outer = {}
    for a, b, o in sel:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
        outer[(min(a, b), max(a, b))] = o
    for k in adj:
        adj[k].sort()
    used = set()
    chains = []

    def walk(s, n0):
        ch = [s, n0]
        used.add((min(s, n0), max(s, n0)))
        prev, cur = s, n0
        while len(adj[cur]) == 2:
            nxt = adj[cur][0] if adj[cur][0] != prev else adj[cur][1]
            e = (min(cur, nxt), max(cur, nxt))
            if e in used:
                break
            used.add(e)
            ch.append(nxt)
            prev, cur = cur, nxt
        return ch

    for s in sorted(adj):
        if len(adj[s]) != 2:
            for n0 in adj[s]:
                if (min(s, n0), max(s, n0)) not in used:
                    chains.append(walk(s, n0))
    for s in sorted(adj):
        for n0 in adj[s]:
            if (min(s, n0), max(s, n0)) not in used:
                chains.append(walk(s, n0))

    # 겉·안 판정이 바뀌는 자리에서 다시 나눈다 (겉 윤곽과 겹침 선을 따로 쓰게)
    runs = []
    for ch in chains:
        es = [outer[(min(ch[i], ch[i + 1]), max(ch[i], ch[i + 1]))] for i in range(len(ch) - 1)]
        loop = len(ch) > 3 and ch[0] == ch[-1]
        cuts = [i for i in range(1, len(es)) if es[i] != es[i - 1]]
        if not cuts:
            runs.append((ch, es[0], loop))
            continue
        if loop:  # 고리는 첫 바뀜 자리에서 시작하게 돌린다
            r0 = cuts[0]
            ch = ch[r0:-1] + ch[:r0 + 1]
            es = es[r0:] + es[:r0]
            cuts = [i for i in range(1, len(es)) if es[i] != es[i - 1]]
        b = 0
        for c in cuts + [len(es)]:
            runs.append((ch[b:c + 1], es[b], False))
            b = c

    items = []
    for ch, is_outer, closed in runs:
        pts = px[ch]
        if closed:
            pts = pts[:-1]
        seg = np.linalg.norm(np.diff(px[ch], axis=0), axis=1).sum()
        if seg < min_px or len(ch) < 2:
            continue
        kind = "outer" if is_outer else "inner"
        bones = vb[ch]
        bones = bones[bones >= 0]
        bone = names[int(np.bincount(bones).argmax())] if bones.size and names else None
        items.append((-float(seg), round(float(pts[0, 0]), 3), round(float(pts[0, 1]), 3), pts, closed, kind, bone))
    items.sort(key=lambda t: t[:3])
    out = {}
    for i, (_, _, _, pts, closed, kind, bone) in enumerate(items):
        out[f"line/{i}"] = {"points": pts, "closed": bool(closed), "kind": kind, "bone": bone}

    mask = (ids >= 0).astype(np.float64)
    if mask.any():
        from PIL import ImageFilter
        m = Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.0))
        Z = np.asarray(m, dtype=np.float64) / 255.0
        sil = largest_contour(Z, 0.5) / SS
        out = {"silhouette": {"points": sil, "closed": True, "kind": "silhouette", "bone": None}, **out}
    info = {"faces": len(F), "edges": len(sel), "lines": len(items),
            "outer": sum(1 for t in items if t[5] == "outer")}
    return out, info
