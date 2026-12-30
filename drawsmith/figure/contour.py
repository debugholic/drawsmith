"""여러 방향에서 본 그림의 바깥선과 입체 몸의 바깥선을 재고, 몸을 그 선에 맞춘다 (ARCHITECTURE.md D-59).

몸의 바깥선 위 점마다 선에 곧은 방향으로 그림을 읽어 빛깔이 가장 급히 바뀌는 자리를 찾는다. 가로로만 재면 어깨처럼
누운 선은 재지 못한다. 맞출 때는 잰 차이를 곁의 살에 부드럽게 나누고 다시 잰다. 꼭짓점의 수와 차례는 그대로다.

선 파일 (길이는 모두 몸의 길이에 `unit`을 곱한 값, 그림 자리는 화소):
    {"format": "drawsmith.contour/1", "unit": 24.8, "image": "sheet.png",
     "within": 0.4,                                  이 안이면 맞은 것
     "reach": 3,                                     이보다 멀리 떨어진 선은 다른 선으로 보고 재지 않는다
     "spread": 5, "turns": 8, "mirror": true,        맞출 때: 살을 나누는 너비, 되풀이, 좌우를 같게
     "views": [{"name": "앞", "yaw": 0, "box": [8, 110, 262, 925], "center": 135, "floor": 908, "scale": 116.6,
                "skip": [[8, 110, 262, 215]]}],      옷이나 머리카락에 가려 재지 않을 네모
     "still": ["head", "wrist.left"]}                가까운 살을 옮기지 않을 관절
yaw는 `figure`의 시점과 같다(90은 화면 왼쪽을, -90은 화면 오른쪽을 본다).
center는 몸의 가운데(x=0, 옆모습이면 z=0)가 놓인 가로 자리이고, `slide`를 적으면 그만큼(화소)의 둘레에서 가장 잘 겹치는 자리를 스스로 찾는다. floor는 높이 0의 세로 자리, scale은 몸의 길이 1에 든 화소.
view마다 `image`를 따로 적을 수 있다. 배경은 양 끝의 빛깔을 높이마다 이은 것으로 본다. `tone`(기본 13)보다 다르면 사람이다.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .figure import FigureError
from .resize import Net, load, need, read
from .sketch import raster, vertex_normals

FORMAT = "drawsmith.contour/1"
FINE = 2                                      # 몸의 바깥선은 그림의 화소 하나를 이만큼 나누어 잰다
NEAREST = 48                                  # 한 점의 살을 옮길 때 보는 바깥선 점의 수
FACING = 2.0                                  # 맞은편 살을 멀게 보는 정도(spread의 배수). 안쪽 허벅지가 바깥쪽을 따라가지 않게


def area(im: np.ndarray, tone: float) -> np.ndarray:
    """배경과 다른 곳을 메워 사람이 덮은 자리를 얻는다."""
    from PIL import Image, ImageFilter

    h, w = im.shape[:2]
    soft = np.asarray(Image.fromarray(np.uint8(im)).filter(ImageFilter.GaussianBlur(3))).astype(float)
    left, right, u = soft[:, 1:5].mean(1), soft[:, -5:-1].mean(1), np.linspace(0, 1, w)[None, :, None]
    m = np.abs(im - left[:, None] * (1 - u) - right[:, None] * u).max(2) > tone
    m = np.asarray(Image.fromarray(np.uint8(m) * 255).filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))) > 0
    shut = np.pad(m, 1)
    out = np.zeros_like(shut)
    out[0] = out[-1] = out[:, 0] = out[:, -1] = True
    while True:                                                        # 바깥에서 물을 채워 닿지 않는 곳이 사람
        g = out.copy()
        g[1:] |= out[:-1]
        g[:-1] |= out[1:]
        g[:, 1:] |= out[:, :-1]
        g[:, :-1] |= out[:, 1:]
        g &= ~shut
        if (g == out).all():
            break
        out = g
    m = Image.fromarray(np.uint8(~out[1:-1, 1:-1]) * 255).filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
    return np.asarray(m) > 0


def sample(a: np.ndarray, x, y) -> np.ndarray:
    """화소 사이의 값. 화소 가운데가 .5이다."""
    x, y = np.clip(x - 0.5, 0, a.shape[1] - 1.001), np.clip(y - 0.5, 0, a.shape[0] - 1.001)
    i, j = x.astype(int), y.astype(int)
    u, v = (x - i), (y - j)
    if a.ndim == 3:
        u, v = u[..., None], v[..., None]
    return (a[j, i] * (1 - u) + a[j, i + 1] * u) * (1 - v) + (a[j + 1, i] * (1 - u) + a[j + 1, i + 1] * u) * v


class View:
    """그림 한 방향."""

    def __init__(self, d: dict, base: Path, image, where: str):
        from PIL import Image

        need(d, ("name", "yaw", "box", "center", "floor", "scale"), where)
        self.name, self.yaw, self.s = d["name"], np.radians(d["yaw"]), float(d["scale"])
        name = d.get("image", image)
        if not name:
            raise FigureError("그림 파일(image)이 없습니다.", where)
        try:
            with Image.open(base / name) as im:
                full = im.convert("RGB")
        except OSError as exc:
            raise FigureError(f"그림을 읽을 수 없습니다: {exc}", f"{where}.image") from None
        x0, y0, x1, y1 = (int(v) for v in d["box"])
        if not (0 <= x0 < x1 <= full.width and 0 <= y0 < y1 <= full.height):
            raise FigureError(f"box가 그림({full.width}x{full.height}) 밖입니다: {d['box']}", f"{where}.box")
        self.left = x0
        self.im = np.asarray(full.crop((x0, y0, x1, y1))).astype(float)
        self.h, self.w = self.im.shape[:2]
        self.cx, self.floor = d["center"] - x0, d["floor"] - y0
        self.skip = [(a - x0, b - y0, c - x0, e - y0) for a, b, c, e in d.get("skip", [])]
        self.mask = area(self.im, float(d.get("tone", 13)))
        if not 0.02 < self.mask.mean() < 0.9:
            raise FigureError("배경과 사람을 가르지 못했습니다. box 양 끝이 배경인지, tone이 알맞은지 보세요.", where)
        self.slide = float(d.get("slide", 0))
        self.right = np.array([np.cos(self.yaw), 0, -np.sin(self.yaw)])   # 화면 오른쪽과 보는 쪽
        self.toward = np.array([np.sin(self.yaw), 0, np.cos(self.yaw)])

    def flat(self, v: np.ndarray) -> np.ndarray:
        return np.stack([v @ self.right * self.s + self.cx, self.floor - v[:, 1] * self.s], 1)

    def rim(self, v: np.ndarray, t: np.ndarray):
        """몸의 바깥선: 화면 자리, 바깥으로 곧은 방향, 그 자리의 입체 점, 가까운 꼭짓점."""
        k = FINE
        p = self.flat(v) * k
        ids, a, b, _ = raster(p, v @ self.toward, t, (self.w * k, self.h * k))
        on = ids >= 0
        q = np.pad(on, 1)
        edge = on & ~(q[:-2, 1:-1] & q[2:, 1:-1] & q[1:-1, :-2] & q[1:-1, 2:])
        edge[:2] = edge[-2:] = edge[:, :2] = edge[:, -2:] = False          # 그림 끝에서 잘린 자리는 선이 아니다
        soft = blur(on.astype(float), 1.6 * k)
        gy, gx = np.gradient(soft)
        y, x = np.nonzero(edge)
        n = -np.stack([gx[y, x], gy[y, x]], 1)
        size = np.linalg.norm(n, axis=1)
        ok = size > 1e-3 / k
        y, x, n = y[ok], x[ok], n[ok] / size[ok, None]
        f, wa, wb = t[ids[y, x]], a[y, x], b[y, x]
        w = np.stack([wa, wb, 1 - wa - wb], 1)
        near = f[np.arange(len(f)), w.argmax(1)]
        at = np.stack([x + 0.5, y + 0.5], 1) / k + n * 0.5 / k            # 화소의 가운데에서 가장자리로
        return at, n, (v[f] * w[..., None]).sum(1), near

    def read(self, at: np.ndarray, n: np.ndarray, reach: float):
        """바깥선 점마다 그림의 선까지 거리(화소, 바깥이 +)와 잰 까닭. 못 재면 nan."""
        step = 0.5
        r = np.arange(-reach - 3, reach + 3 + step / 2, step)
        x, y = at[:, :1] + n[:, :1] * r, at[:, 1:] + n[:, 1:] * r
        inside = sample(self.mask.astype(float), x, y)
        drop = (inside[:, :-1] >= 0.5) & (inside[:, 1:] < 0.5)            # 사람에서 배경으로 나가는 자리만
        mid = (r[:-1] + r[1:]) / 2
        far = np.where(drop & (np.abs(mid) <= reach), np.abs(mid), np.inf)
        j = far.argmin(1)
        hit = np.isfinite(far[np.arange(len(at)), j])
        side = np.stack([-n[:, 1], n[:, 0]], 1)
        c = np.mean([sample(self.im, x + side[:, :1] * q, y + side[:, 1:] * q) for q in (-2, 0, 2)], 0)
        g = np.linalg.norm(c[:, 2:] - c[:, :-2], axis=2)                  # 화소 하나를 사이에 둔 빛깔의 차이
        g = np.pad(g, ((0, 0), (1, 1)))
        g[:, 1:-1] = g[:, :-2] * 0.25 + g[:, 1:-1] * 0.5 + g[:, 2:] * 0.25
        where = np.where(np.abs(r[None] - mid[j][:, None]) <= 3, g, -1)    # 덮은 자리의 끝 둘레 3화소
        i = np.clip(where.argmax(1), 1, len(r) - 2)
        k = np.arange(len(at))
        lo, md, hi = g[k, i - 1], g[k, i], g[k, i + 1]
        bend = lo - 2 * md + hi
        d = r[i] + np.where(np.abs(bend) > 1e-9, 0.5 * (lo - hi) / np.where(np.abs(bend) > 1e-9, bend, 1), 0) * step
        d = np.where(hit & (md > 3) & (np.abs(d) <= reach), d, np.nan)
        hidden = np.zeros(len(at), bool)
        for x0, y0, x1, y1 in self.skip:
            hidden |= (at[:, 0] >= x0) & (at[:, 0] <= x1) & (at[:, 1] >= y0) & (at[:, 1] <= y1)
        d[hidden] = np.nan
        return d, hidden


    def settle(self, v: np.ndarray, t: np.ndarray) -> None:
        """몸의 가운데를 그림에 맞춘다. 왼쪽 선과 오른쪽 선이 벗어난 만큼을 고르게 나누므로 굵기의 차이에 끌려가지 않는다."""
        at, n, _, _ = self.rim(v, t)
        moved = 0.0
        for _ in range(8):
            d, _ = self.read(at + [moved, 0], n, self.slide)
            left, right = (np.isfinite(d) & (n[:, 0] * s > 0.8) for s in (-1, 1))
            if min(left.sum(), right.sum()) < 20:
                raise FigureError("slide 안에서 그림의 선을 찾지 못했습니다. center를 가깝게 적으세요.", self.name)
            go = (np.median(d[right]) - np.median(d[left])) / 2
            moved = float(np.clip(moved + go, -self.slide, self.slide))
            if abs(go) < 0.05:
                break
        self.cx += moved
        self.slide = 0.0


def blur(a: np.ndarray, s: float) -> np.ndarray:
    n = int(3 * s)
    g = np.exp(-0.5 * (np.arange(-n, n + 1) / s) ** 2)
    g /= g.sum()
    for axis in (0, 1):
        a = np.apply_along_axis(lambda q: np.convolve(np.pad(q, n, mode="edge"), g, "valid"), axis, a)
    return a


def quiet(at, n, d, wide: float) -> np.ndarray:
    """곁의 점과 동떨어진 값을 버리고 선을 따라 고른다. 한 점의 잡티가 살의 우글거림이 되지 않게."""
    from drawsmith.light.engine import Points

    ok = np.isfinite(d)
    out = np.full(len(d), np.nan)
    if ok.sum() < 8:
        return out
    q = np.concatenate([at, n * wide * 2], 1)
    who = np.flatnonzero(ok)
    gap, near = Points(q[ok]).near(q[ok], min(6 * FINE, len(who)))
    v = d[who][near]
    mid = np.median(v, 1)
    keep = np.abs(d[who] - mid) <= np.maximum(1.2, 2.5 * np.median(np.abs(v - mid[:, None]), 1))
    w = np.exp(-0.5 * (gap / wide) ** 2) * keep[near]
    s = w.sum(1)
    good = keep & (s > 0)
    out[who[good]] = ((w * v).sum(1) / np.maximum(s, 1e-9))[good]
    return out


class Contour:
    def __init__(self, path, body):
        self.d, base = read(path, FORMAT), Path(path).parent
        need(self.d, ("views",), str(path))
        self.unit = float(self.d.get("unit", 1))
        self.views = [View(v, base, self.d.get("image"), f"views[{i}]") for i, v in enumerate(self.d["views"])]
        self.meta, self.z = body
        self.t = self.z["body_T"].astype(int)
        self.names = list(self.meta["joints"])
        if lost := set(self.d.get("still", [])) - set(self.names):
            raise FigureError(f"없는 관절입니다: {', '.join(sorted(lost))}", "still")

    def measure(self, v: np.ndarray) -> list[dict]:
        out = []
        for w in self.views:
            if w.slide:
                w.settle(v, self.t)
            at, n, p, near = w.rim(v, self.t)
            if not len(at):
                raise FigureError("이 방향에서 몸이 그림 안에 들지 않습니다. center, floor, scale을 보세요.", w.name)
            d, hidden = w.read(at, n, float(self.d.get("reach", 3)) / self.unit * w.s)
            out.append({"view": w, "at": at, "n": n, "p": p, "near": near, "d": quiet(at, n, d, 3.0), "hidden": hidden})
        return out

    def shift(self, v: np.ndarray, rows: list[dict], facing: float = FACING, broad: float = 1.0) -> np.ndarray:
        """잰 차이를 살에 나눈다. 자리와 살이 보는 쪽이 모두 가까운 바깥선일수록 많이 따른다.
        facing이 0이면 맞은편 살도 함께 움직여 팔다리가 통째로 옮겨 간다."""
        from drawsmith.light.engine import Points

        wide = float(self.d.get("spread", 5)) / self.unit * broad
        n = vertex_normals(v, self.t)
        lots, weights = np.zeros_like(v), np.zeros((len(v), 3))
        for r in rows:
            w, ok = r["view"], np.isfinite(r["d"])
            if ok.sum() < NEAREST:
                continue
            push = (r["n"][ok, :1] * w.right - r["n"][ok, 1:] * np.array([0, 1.0, 0]))
            here = np.concatenate([r["p"][ok], push * wide * facing], 1)
            gap, who = Points(here).near(np.concatenate([v, n * wide * facing], 1), NEAREST)
            g = np.exp(-0.5 * (gap / wide) ** 2) - np.exp(-0.5 * (gap[:, -1:] / wide) ** 2)   # 맨 먼 점에서 0이 되어 턱이 지지 않는다
            u = push[who] * (r["d"][ok] / w.s)[who][..., None]
            total = g.sum(1, keepdims=True)
            trust = np.exp(-0.5 * (np.maximum(gap[:, :1] - wide * 0.5, 0) / wide) ** 2)
            axis = np.abs(w.right) + np.array([0, 1.0, 0])                   # 이 그림이 말해 줄 수 있는 쪽
            lots += trust * axis * (g[..., None] * u).sum(1) / np.maximum(total, 1e-12)
            weights += trust * axis
        return lots / np.maximum(weights, 1.0)


def pair(v: np.ndarray, near: float):
    """좌우로 짝이 되는 꼭짓점. 짝이 없으면 -1."""
    from drawsmith.light.engine import Points

    gap, who = Points(v).near(v * [-1, 1, 1], 1)
    return np.where((gap <= near) & (who[np.minimum(who, len(v) - 1)] == np.arange(len(v))), who, -1)


def fit(c: Contour, turns: int):
    """→ 맞춘 꼭짓점, 옮긴 관절."""
    from drawsmith.light.engine import Points

    v0 = c.z["body_V"].astype(float)
    v, net = v0.copy(), Net(c.t, len(v0))
    names = c.names
    joints = np.array([c.meta["joints"][k] for k in names], float)
    who = pair(v0, 0.05 / c.unit) if c.d.get("mirror") else None
    if who is not None and (who >= 0).mean() < 0.9:
        raise FigureError("몸의 좌우 꼭짓점이 짝을 이루지 않아 mirror를 쓸 수 없습니다.", "mirror")
    held = np.zeros(len(v))
    if c.d.get("still"):
        wide = float(c.d.get("spread", 5)) / c.unit
        near, which = Points(joints).near(v0, 2)
        mine = np.isin(np.array(names)[which[:, 0]], c.d["still"])
        held = np.where(mine, np.clip((near[:, 1] - near[:, 0]) / wide, 0, 1), 0)
        held = held * held * (3 - 2 * held)
    for i in range(turns):                                                    # 큰 자리부터 옮기고 굵기는 나중에 맞춘다. 거꾸로 하면 멀리 있던 살이 뒤집힌다
        late = min(i / max(turns * 0.5, 1), 1.0)
        u = net.even(c.shift(v, c.measure(v), FACING * late, 2 - late), 6)
        if who is not None:
            m = who >= 0
            u[m] = (u[m] + u[who[m]] * [-1, 1, 1]) / 2
        v = v + u * (1 - held)[:, None]
    moved = v - v0
    gap, k = Points(v0).near(joints, 600 if len(v0) > 600 else len(v0))      # 관절은 둘러싼 살의 평균을 따라간다
    g = np.exp(-0.5 * (gap / np.maximum(gap[:, :1] * 1.5, 1e-6)) ** 2)
    joints = joints + (g[..., None] * moved[k]).sum(1) / g.sum(1, keepdims=True)
    return v, dict(zip(names, joints.round(6).tolist()))


def report(c: Contour, rows: list[dict]) -> list[dict]:
    """방향과 가까운 관절마다 묶어 얼마나 벗어났는지. 많이 벗어난 것부터."""
    from drawsmith.light.engine import Points

    j = np.array([c.meta["joints"][k] for k in c.names], float)
    within, out = float(c.d.get("within", 0.4)), []
    for r in rows:
        w, d = r["view"], r["d"] / r["view"].s * c.unit
        near = Points(j).near(r["p"], 1)[1]
        side = np.where(np.abs(r["n"][:, 1]) > 0.8, np.where(r["n"][:, 1] < 0, "위", "아래"), np.where(r["n"][:, 0] < 0, "화면 왼쪽", "화면 오른쪽"))
        for k in np.unique(near):
            for s in np.unique(side[near == k]):
                m = (near == k) & (side == s)
                g = d[m & np.isfinite(d)]
                if len(g) < 3 * FINE:
                    continue
                i = np.flatnonzero(m & np.isfinite(d))[np.abs(g).argmax()]
                far = float(np.percentile(np.abs(g), 95))
                out.append({"view": w.name, "joint": c.names[k], "side": str(s), "mean": round(float(g.mean()), 2), "far": round(far, 2),
                            "at": [round(float(q), 1) for q in r["at"][i]], "height": round(float(r["p"][i, 1] * c.unit), 1), "ok": far <= within})
    return sorted(out, key=lambda x: -x["far"])


def summary(c: Contour, rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        d, seen = np.abs(r["d"]) / r["view"].s * c.unit, ~r["hidden"]
        g = d[np.isfinite(d)]
        out.append({"view": r["view"].name, "center": round(float(r["view"].cx + r["view"].left), 1), "median": round(float(np.median(g)), 2) if len(g) else None, "far": round(float(np.percentile(g, 95)), 2) if len(g) else None,
                    "measured": round(float(np.isfinite(d).sum() / max(len(d), 1)), 2), "missed": round(float((seen & ~np.isfinite(d)).sum() / max(len(d), 1)), 2)})
    return out


def sheet(c: Contour, rows: list[dict], path, big: int = 3) -> None:
    """그림 위에 몸의 선을 얹는다. 초록 = 맞음, 빨강 = 그림의 선이 바깥, 파랑 = 그림의 선이 안쪽, 회색 = 재지 않음."""
    from PIL import Image

    within, out = float(c.d.get("within", 0.4)), []
    for r in rows:
        w = r["view"]
        im = np.asarray(Image.fromarray(np.uint8(w.im)).resize((w.w * big, w.h * big), Image.LANCZOS)).copy()
        d = r["d"] / w.s * c.unit
        color = np.where(np.isfinite(d)[:, None], np.where((np.abs(d) <= within)[:, None], [40, 220, 90], np.where((d > 0)[:, None], [255, 60, 50], [60, 120, 255])), [150, 150, 150])
        far = np.isfinite(d) & (np.abs(d) > within)
        for u in np.linspace(0, 1, 12):                                     # 벗어난 만큼 눈금을 긋는다
            q = ((r["at"][far] + r["n"][far] * r["d"][far, None] * u) * big).astype(int)
            im[q[:, 1].clip(0, w.h * big - 1), q[:, 0].clip(0, w.w * big - 1)] = (color[far] * 0.6 + 60).clip(0, 255)
        q = (r["at"] * big).astype(int)
        for dx in (0, 1):
            im[q[:, 1].clip(0, w.h * big - 1), (q[:, 0] + dx).clip(0, w.w * big - 1)] = color
        out.append(im)
    high = max(i.shape[0] for i in out)
    Image.fromarray(np.uint8(np.concatenate([np.pad(i, ((0, high - i.shape[0]), (0, 6), (0, 0)), constant_values=255) for i in out], 1))).save(path)


def run(body, spec, out=None, picture=None) -> dict:
    c = Contour(spec, load(body))
    v = c.z["body_V"].astype(float)
    rows = c.measure(v)
    info = {"before": summary(c, rows)}
    if out:
        out = Path(out)
        v, joints = fit(c, int(c.d.get("turns", 8)))
        c.meta = {**c.meta, "joints": joints, "arrays": out.with_suffix(".npz").name}
        c.z = {**c.z, "body_V": v.astype("f4")}
        np.savez(out.with_suffix(".npz"), **c.z)
        out.write_text(json.dumps(c.meta, ensure_ascii=False), encoding="utf-8")
        rows = c.measure(v)
        info |= {"after": summary(c, rows), "out": str(out)}
    if picture:
        sheet(c, rows, picture)
        info["sheet"] = str(picture)
    places = report(c, rows)
    return {**info, "within": float(c.d.get("within", 0.4)), "places": places, "failed": sum(not p["ok"] for p in places) + sum(s["median"] is None for s in info.get("after", info["before"]))}
