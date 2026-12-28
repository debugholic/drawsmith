"""밑색 위에 면을 쌓는 붓질 한 차례 (ARCHITECTURE.md D-54).

칠한 그림의 색과 빛은 그대로 두고 붓질만 새로 한다. 순서가 정해져 있다.
가린 자리를 둘레의 색으로 잇기 → 큰 면으로 펴기 → 면을 거듭 둘로 가르기 → 얼룩 걷기 → 주변색과 섞기 → 잔면 되살리기
→ 형태를 감싸는 획 → 경계의 굳기를 자리마다 달리하기 → 번들거림 덜기.
길이는 모두 unit의 배수라 그림의 크기나 인물의 크기가 달라도 같은 붓자국이 나온다. 기준점이 있으면 unit은 두 눈의 가운데에서 턱끝까지의 1/152이다.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from . import brush, facet
from .image import blur, resize, wide

LUMA = np.float32([0.3, 0.59, 0.11])
LOOK = {"unit": None, "flat": 0.6, "plane": 30, "splits": 5, "depth": 0.015, "form": 0.1, "line": 0.8, "even": 0.4, "same": 0.035, "blend": 1.0, "keep": 0.65, "round": 1.8, "cover": 0.55, "vary": 0.008,
        "firm": 0.75, "hue": 0.1, "matte": 0.8}
"""붓질의 정도. unit = 길이의 단위(화소, 적지 않으면 기준점에서 잰다), flat = 밝기를 면으로 펴는 정도(0~1), plane = 가르기 시작하는 면의 폭(unit의 배수), splits = 면을 거듭 가르는 번수, depth = 가른 면끼리의 밝기 차이, form = 겉의 굴곡을 면으로 떠서 밝히고 가라앉히는 정도(솟은 쪽이 빛을 받고 꺼진 쪽이 가라앉는다),
line = 밑색의 또렷한 골(그림을 가르는 짙은 선)을 되살리는 몫(0~1),
even = 얼룩을 걷는 정도(0~1. 크면 깨끗하고 작으면 면이 더 남는다), same = 이만큼까지의 밝기 차이는 얼룩으로 보고 한 색으로 모은다(이보다 크게 꺾이는 경계는 남는다), blend = 주변색과 섞는 정도(0~1),
keep = 섞으며 지워진 잔면을 되살리는 몫(0~1), round = 형태를 감싸는 획의 세기(0이면 긋지 않는다), cover = 그 획이 덮는 몫(0~1), vary = 획마다 밝기의 흔들림, firm = 경계를 조이는 정도(0~1), hue = 그늘에 도는 빛깔의 흔들림, matte = 번들거림을 더는 몫(0~1)."""
PLANES = ((34, 0.4), (18, 0.34), (9, 0.26))
"""밑색을 펴는 면의 폭과 섞는 몫. 큰 면이 덩어리를, 작은 면이 굴곡을 맡는다."""
FORMS = ((9, 15, 0.45), (4, 8, 0.35), (1.8, 4.5, 0.3))
"""굴곡을 뜨는 크기, 그 굴곡을 펴는 면의 폭, 더하는 몫."""
BLEND = [{"radius": 1.6, "long": 2.2, "full": 2.4, "move": 0.35, "pick": 0.5, "edge": 0.12, "turn": 0.5}, {"radius": 0.9, "long": 3, "full": 2.2, "move": 0.4, "pick": 0.45, "edge": 0.15, "turn": 0.4},
         {"radius": 0.5, "long": 5, "full": 2, "move": 0.4, "pick": 0.4, "edge": 0.18, "turn": 0.25}]
"""섞는 붓. 길고 결을 가로지르면 털처럼 번지므로 짧게 결을 따라 끈다."""
ROUND = ((650, 5, 8.5, 14, 30, 0.42), (1100, 3, 5.5, 9, 22, 0.46), (1300, 1.5, 3.2, 6, 15, 0.5))
"""형태를 감싸는 획: 넓이 20000에 긋는 수, 가장 가는 폭, 가장 굵은 폭, 가장 짧은 길이, 가장 긴 길이, 짙기."""


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)


def ramp(a: float, b: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def cloud(size: tuple[int, int], width: float, seed: int) -> np.ndarray:
    """폭이 width쯤인 얼룩. 평균 0, 퍼짐 1."""
    (h, w), q = size, max(width / 3, 1)
    n = blur(np.random.default_rng(seed).normal(size=(int(h / q) + 2, int(w / q) + 2)).astype("f4"), width / q)
    return resize(n / n.std(), w, h)


def mix(way: np.ndarray, a: np.ndarray, much: np.ndarray, soft: float) -> np.ndarray:
    """붓이 갈 방향을 각 a로 much만큼 돌린다. 방향은 앞뒤가 같으므로 두 배의 각으로 섞는다."""
    b = np.arctan2(way[..., 1], way[..., 0])
    c, s = (wide(f(2 * b) * (1 - much) + f(2 * a) * much, soft) for f in (np.cos, np.sin))
    t = 0.5 * np.arctan2(s, c)
    return np.stack([np.cos(t), np.sin(t)], -1).astype("f4")


def wrap(n: np.ndarray, on: np.ndarray, u: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(형태를 가로질러 감싸는 쪽, 잔 굴곡을 뺀 겉, 큰 덩어리만 남긴 겉)."""
    def one(size: float):
        g = unit(wide(n * on[..., None], size))
        gy, gx = np.gradient(g, axis=(0, 1))
        xx, yy, xy = (gx * gx).sum(-1) * on, (gy * gy).sum(-1) * on, (gx * gy).sum(-1) * on
        c, s, all_ = wide(xx - yy, size), wide(2 * xy, size), wide(xx + yy, size)
        return 0.5 * np.arctan2(s, c), np.clip(np.hypot(c, s) / np.maximum(all_, 1e-12) * 1.4, 0, 1), g
    a, sure, near = one(6 * u)
    b, _, far = one(13 * u)
    return mix(np.stack([np.cos(b), np.sin(b)], -1), a, sure, 2.5 * u), near, far


def follow(way: np.ndarray, light: np.ndarray, u: float, low: float, high: float) -> np.ndarray:
    """빛과 그늘이 갈리는 줄에서는 그 줄을 따라 긋는다. 가로질러 그으면 털처럼 보인다."""
    gy, gx = np.gradient(blur(light, 1.2 * u))
    xx, yy, xy = (blur(v, 3 * u) for v in (gx * gx, gy * gy, gx * gy))
    return mix(way, 0.5 * np.arctan2(2 * xy, xx - yy) + np.pi / 2, ramp(low, high, np.sqrt(xx + yy) * u), 1.5 * u)


def under(img: np.ndarray, on: np.ndarray, u: float) -> np.ndarray:
    """다른 것에 가린 자리를 둘레의 색으로 잇는다. 붓이 가장자리에서 끊기지 않는다."""
    sure = (on > 0.97).astype("f4")
    out, have = img * sure[..., None], sure.copy()
    for size in (0.8, 2, 5, 12, 30):
        w = wide(sure, size * u)
        more = np.clip(w / 0.08, 0, 1) * (1 - have)
        out += wide(img * sure[..., None], size * u) / np.maximum(w, 1e-4)[..., None] * more[..., None]
        have += more
    return out + (1 - have)[..., None] * img


def halves(own: np.ndarray, q: np.ndarray, n: np.ndarray, sun: np.ndarray, u: float, depth: float, times: int, seed: int) -> np.ndarray:
    """면마다 긴 쪽을 따라 거듭 둘로 가른다. 빛을 향한 조각은 밝고 등진 조각은 어둡다. 가를수록 차이가 줄고 경계가 가늘어진다."""
    ids, out, rng = own[q], np.zeros(own.shape, "f4"), np.random.default_rng(seed)
    y, x = np.nonzero(q)
    px, py = (v + 7 * u * n[q][:, i] + 1.6 * u * cloud(own.shape, 9 * u, seed + 18 + i)[q] for i, v in enumerate((x, y)))
    loose = np.clip(0.5 + 0.45 * cloud(own.shape, 14 * u, seed + 20), 0, 1)
    for level in range(times):
        _, ids = np.unique(ids, return_inverse=True)
        m = ids.max() + 1
        count = np.maximum(np.bincount(ids, minlength=m), 1)
        mean = lambda v: np.bincount(ids, v, m) / count
        dx, dy = px - mean(px)[ids], py - mean(py)[ids]
        xx, yy, xy = mean(dx * dx), mean(dy * dy), mean(dx * dy)
        t, e = 0.5 * np.arctan2(2 * xy, xx - yy), np.hypot((xx - yy) / 2, xy)
        long, short = (np.sqrt(np.maximum((xx + yy) / 2 + s * e, 0)) for s in (1, -1))
        thin = long > short * 2.7                                                        # 너무 길쭉해지면 짧게 끊는다
        a, broad = np.where(thin, t, t + np.pi / 2), np.where(thin, long, short)
        ca, sa, ok = np.cos(a), np.sin(a), broad > 0.75 * u
        side = dx * ca[ids] + dy * sa[ids] + (broad * rng.uniform(-0.35, 0.35, m))[ids] > 0
        lit = ca * sun[0] + sa * sun[1]
        lit = lit + np.sign(lit + 1e-9) * 0.25
        step = np.zeros(own.shape, "f4")
        step[q] = depth * 0.9 ** level * np.where(side, lit[ids], -lit[ids]) * rng.uniform(0.5, 1.4, 2 * m)[ids * 2 + side] * ok[ids]
        soft = np.clip(2.2 * 0.72 ** level, 0.35, 3) * u
        out += blur(step, 0.45 * soft) * (1 - loose) + blur(step, 1.5 * soft) * loose
        ids = ids * 2 + (side & ok[ids])
    return out


def even(img: np.ndarray, on: np.ndarray, u: float, much: float, reach: float, same: float, times: int) -> np.ndarray:
    """얼룩만 걷는다. 이웃과 밝기가 same 안에서 다른 자리는 한 색으로 모으고, 그보다 크게 꺾이는 경계는 둔다. 빛깔은 밝기보다 넓게 모은다."""
    (h, w), f = on.shape, min(2.2 / u, 1)
    sh, sw = max(round(h * f), 1), max(round(w * f), 1)
    first, mask = resize(img, sw, sh, smooth=False), resize(on, sw, sh, smooth=False)

    def once(c: np.ndarray, light: np.ndarray, size: float, step: float) -> np.ndarray:
        r = max(int(size * 2.2), 2)
        wc, wl, wm = np.pad(c, ((r, r), (r, r), (0, 0)), "edge"), np.pad(light, r, "edge"), np.pad(mask, r)
        out, all_ = np.zeros_like(c), np.zeros((sh, sw, 1), "f4")
        for dy in range(-r, r + 1, 2):
            for dx in range(-r, r + 1, 2):
                if dx * dx + dy * dy > r * r:
                    continue
                at = (slice(r + dy, r + dy + sh), slice(r + dx, r + dx + sw))
                k = (np.exp(-(wl[at] - light) ** 2 / (2 * step * step) - (dx * dx + dy * dy) / (2 * (r / 2) ** 2)) * wm[at])[..., None]
                out += wc[at] * k
                all_ += k
        return np.where(all_ > 1e-4, out / np.maximum(all_, 1e-4), c)

    c = first
    for _ in range(times):
        c = once(c, c @ LUMA, reach, same)
    light = c @ LUMA
    dye = once(c / np.maximum(light, 0.01)[..., None], light, reach * 1.6, same * 1.6)
    c = dye * (light / np.maximum(dye @ LUMA, 1e-3))[..., None]
    return np.clip(img + resize((c - first) * mask[..., None], w, h) * (much * on)[..., None], 0, 1)


def forms(n: np.ndarray, on: np.ndarray, near: np.ndarray, sun: np.ndarray, bend: np.ndarray, hard: np.ndarray, u: float) -> np.ndarray:
    """겉의 굴곡을 크기마다 떠서 면으로 편 밝기(-1~1쯤). 둘레보다 빛 쪽으로 기운 자리는 밝고 등진 자리는 어둡다. 무작위가 아니라 형태에서 나오므로 많아도 얼룩이 되지 않는다."""
    key, q, out = unit(np.float32([sun[0] * 0.75, sun[1] * 0.75, -0.66])), on > 0.5, 0
    mean = lambda v, size: wide(v * on[..., None], size) / np.maximum(wide(on, size), 0.05)[..., None]
    for size, step, much in FORMS:
        t = (mean(n, size * u) - mean(n, 3 * size * u)) @ key * on
        t = np.tanh(t / max(np.sqrt((t[q] ** 2 * (1 - bend[q])).mean()), 1e-6) * 0.7)
        out = out + much * blur(facet.split(t.astype("f4"), near, hard, step * u, 3.0, 5.0)[0], 0.3 * u)
    return out * on


def planes(img: np.ndarray, on: np.ndarray, n: np.ndarray, near: np.ndarray, far: np.ndarray, bend: np.ndarray, p: dict, u: float, seed: int, sun: np.ndarray, slow: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(밑색을 큰 면에서 작은 면으로 편 색, 그 위에 가른 면의 밝기)."""
    q, light = on > 0.5, img @ LUMA
    hard = np.where(q, 0, -1).astype("i4")
    own = facet.split(slow, unit(near * 0.6 + far * 0.4), hard, p["plane"] * u, 3.0, 6.0)[1]
    fine, v = unit(blur(n, 1.5 * u)), blur(light, 0.8 * u)
    aim = sum(much * blur(facet.split(v, fine, hard, size * u, 3.0, 9.0)[0], 0.35 * u) for size, much in PLANES)
    new = light * (1 + (np.clip((aim + 0.02) / (light + 0.02), 0.6, 1.6) - 1) * p["flat"] * (1 - 0.75 * bend) * on)
    edges = np.linspace(light[q].min(), light[q].max() + 1e-6, 33)                       # 새 밝기의 색은 그 밝기였던 자리의 색에서 가져온다. 곱하기만 하면 잿빛이 돈다
    at = np.clip(np.digitize(light[q], edges) - 1, 0, 31)
    count = np.bincount(at, minlength=32)
    have, mid = count > min(30, count.max() - 1), (edges[1:] + edges[:-1]) / 2
    dye = [np.bincount(at, img[q][:, i], 32)[have] / count[have] for i in range(3)]
    pick = lambda t: np.stack([np.interp(t, mid[have], d) for d in dye], -1).astype("f4")
    cut = halves(own, q, n, sun, u, p["depth"], int(p["splits"]), seed + 2) * on * (1 - 0.15 * (1 - ramp(0.12, 0.34, slow)))
    if p["form"]:
        cut = cut + p["form"] * forms(n, on, unit(near), sun, bend, hard, u) * (1 - 0.35 * (1 - ramp(0.12, 0.34, slow)))
    return img + (pick(new) - pick(light)) * on[..., None], cut


def strokes(img: np.ndarray, on: np.ndarray, way: np.ndarray, far: np.ndarray, p: dict, u: float, seed: int, sun: np.ndarray, spare: np.ndarray) -> np.ndarray:
    """형태를 감싸는 둥근 획. 덩어리의 밝고 어두움을 조금 벌린 색으로 긋고, 색이 크게 달라지는 자리에서 멈춘다."""
    (h, w), much, rng, light = on.shape, p["round"], np.random.default_rng(seed + 11), img @ LUMA
    turn = far @ unit(np.float32([sun[0] * 0.6, sun[1] * 0.6, 0.79]))
    turn = turn - wide(turn * on, 17 * u) / np.maximum(wide(on, 17 * u), 0.05)
    turn = np.tanh(turn / max(np.sqrt((turn * turn * on).sum() / max(on.sum(), 1)), 1e-6) * 0.8) * on
    red = np.clip((img[..., 0] + 0.02) / (img[..., 1] + 0.02) - 1.9, 0, 0.7) / 0.7
    dark, lit = np.clip(-turn, 0, 1)[..., None], np.clip(turn, 0, 1)[..., None]
    aim = img * (1 + 0.06 * much * turn)[..., None] * (1 + much * dark * np.float32([0.02, -0.012, -0.035]) * (1 - red)[..., None] + much * lit * np.float32([0, 0.008, 0.012]))
    hold = blur(np.clip((np.hypot(*np.gradient(blur(light, 0.8 * u))) * u - 0.03) / 0.05, 0, 1).astype("f4"), 0.6 * u)
    soft = np.clip(blur(aim * on[..., None], 0.9 * u) / np.maximum(blur(on, 0.9 * u), 0.05)[..., None], 0, 1)
    out = aim.copy()
    ys, xs = (v * 3 for v in np.nonzero(on[::3, ::3] > 0.5))
    cell = lambda q: (np.clip(q[:, 1].astype(int), 0, h - 1), np.clip(q[:, 0].astype(int), 0, w - 1))
    for many, thin, thick, short, long, ink in ROUND:
        pick = rng.integers(len(ys), size=int(many * (on > 0.5).sum() / u / u / 20000))
        start, dye, reach = np.stack([xs[pick], ys[pick]], 1).astype(float), soft[ys[pick], xs[pick]], rng.uniform(short, long, len(pick))
        sides = []
        for sign in (-1, 1):
            q, d, live, path, alive = start.copy(), way[cell(start)] * sign, np.ones(len(pick), bool), [], []
            for step in range(int(long / 3)):
                at = cell(q)
                live = live & (step * 1.5 < reach / 2) & (on[at] > 0.5) & (np.abs(soft[at] - dye).max(-1) < 0.03) & (hold[at] < 0.55)
                v = way[at]
                d = unit(v * np.where((v * d).sum(-1) < 0, -1, 1)[:, None] * 0.6 + d * 0.4)
                q = q + d * 1.5 * u * live[:, None]
                path.append(q)
                alive.append(live)
            sides.append((np.array(path).reshape(-1, len(pick), 2), np.array(alive).reshape(-1, len(pick))))
        for j in range(len(pick)):
            back, on_ = (path[alive[:, j], j] for path, alive in sides)
            line = np.concatenate([back[::-1], start[j][None], on_])
            if len(line) < 5:
                continue
            along, t = np.gradient(line, axis=0), np.linspace(0, 1, len(line))
            half = min(rng.uniform(thin, thick), len(line) * 0.9) / 2 * u * np.sin(np.pi * (0.12 + t * 0.8)) ** 0.5 * (1 + 0.25 * np.sin(t * rng.uniform(2, 6) + rng.uniform(0, 6)))
            off = unit(np.stack([-along[:, 1], along[:, 0]], 1)) * half[:, None]
            edge, melt = np.concatenate([line + off, (line - off)[::-1]]), rng.uniform(0.35, 1.1) * u
            x0, y0 = np.maximum(edge.min(0) - 3 * melt, 0).astype(int)
            x1, y1 = np.minimum(edge.max(0) + 3 * melt + 2, [w, h]).astype(int)
            tone = dye[j] * (1 + much ** 0.7 * rng.normal(0, p["vary"])) * np.float32([1, 1 + rng.normal(0, 0.002), 1 + rng.normal(0, 0.005)])
            if x1 <= x0 or y1 <= y0:
                continue
            mark = Image.new("L", (int(x1 - x0), int(y1 - y0)))
            ImageDraw.Draw(mark).polygon([tuple(v) for v in (edge - [x0, y0]).tolist()], fill=255)
            at = (slice(y0, y1), slice(x0, x1))
            out[at] += (tone.astype("f4") - out[at]) * (blur(np.asarray(mark, "f4") / 255, melt) * ink * on[at])[..., None]
    k = ((1 - 0.9 * hold) * spare * p["cover"])[..., None]
    return img + (aim * (1 - k) + out * k - img) * on[..., None]


def tint(img: np.ndarray, on: np.ndarray, much: float, u: float, seed: int) -> np.ndarray:
    """그늘에는 붉고 푸른 기가, 밝은 곳에는 옅은 온기가 번갈아 돈다. 밝기는 그대로다."""
    light = img @ LUMA
    slow = blur(light, u)
    dark, lit = 1 - ramp(0.16, 0.36, slow), ramp(0.36, 0.5, slow)
    a, b = np.tanh(cloud(on.shape, 4 * u, seed + 1)), np.tanh(cloud(on.shape, 3 * u, seed + 2))
    go = sum((k[..., None] * np.float32(c) for k, c in ((dark * np.clip(a + 0.35, 0, 1), [-0.07, 0.035, -0.11]), (dark * np.clip(-a - 0.1, 0, 1), [0.015, -0.03, 0.1]),
                                                        (lit * np.clip(b, 0, 1), [0.012, -0.01, 0.035]), (lit * np.clip(-b, 0, 1), [-0.004, 0.01, -0.035]))))
    new = img * (1 + go * much)
    new *= (light / np.maximum(new @ LUMA, 1e-3))[..., None]
    return img + (new - img) * on[..., None]


def matte(img: np.ndarray, on: np.ndarray, much: float, u: float) -> np.ndarray:
    """둘레의 밝은 살보다 더 튀는 밝기만 누른다."""
    light, q = img @ LUMA, on > 0.5
    high = np.percentile(light[q], 70)
    lit = ramp(high * 0.75, high, light) * on
    over = np.maximum(light - np.minimum(wide(light * lit, 8 * u) / np.maximum(wide(lit, 8 * u), 0.02), np.percentile(light[q], 88)), 0)
    return img * ((light - much * 0.8 * lit * over * (1 - 0.22 / (1 + over / 0.05))) / np.maximum(light, 1e-3))[..., None]


def draw(img: np.ndarray, part: np.ndarray, n: np.ndarray, look: dict, u: float, seed: int = 1, marks: np.ndarray | None = None, specks: np.ndarray | None = None) -> np.ndarray:
    """img = 0~1의 색, part = 칠할 부분이 보이는 몫, n = 겉이 보는 쪽(카메라 기준), u = 길이의 단위(화소), marks = 기준점(화소), specks = 이 부분 위로 비어져 나온 점이면 덮을 다른 부분의 몫."""
    p, part, n = {**LOOK, **look}, np.asarray(part, "f4"), np.asarray(n, "f4")
    first, (h, w) = np.asarray(img, "f4"), part.shape
    on = (blur(part, 0.8 * u) > 0.25).astype("f4")
    if not (part > 0.97).any():
        return first
    out = under(first, part, u)
    q, light = on > 0.5, out @ LUMA
    slow = (wide(light * on, 4 * u) / np.maximum(wide(on, 4 * u), 0.05)).astype("f4")
    sun = np.array([np.cov(n[q][:, i], slow[q])[0, 1] for i in (0, 1)])                  # 밝기가 겉의 어느 쪽을 따라 커지는가
    sun = sun / max(np.hypot(*sun), 1e-9)
    way, near, far = wrap(n, on, u)
    way = follow(way, light, u, 0.004, 0.014)
    bend = np.sqrt(sum(d * d for i in range(3) for d in np.gradient(blur(n[..., i] * on, 1.2 * u))))
    low, high = np.percentile(bend[q], [50, 95])
    bend = ramp(low, max(high, low + 1e-6), blur(bend, 2 * u)).astype("f4")              # 이목구비처럼 많이 굽은 곳은 뭉개지 않는다
    calm, base = on * (1 - 0.8 * bend), out
    out, cut = planes(out, on, n, near, far, bend, p, u, seed, sun, slow)
    if p["even"]:                                                                         # 얼룩을 걷은 뒤에 면을 놓아야 면이 함께 지워지지 않는다
        out = even(out, calm, u, p["even"], 9, p["same"], 2)
    out = np.clip(out * (1 + cut[..., None] * np.float32([0.92, 1, 1.04])), 0, 1)
    cut = out
    way = follow(way, out @ LUMA, u, 0.002, 0.007)
    if p["blend"]:
        out = brush.blend(out, way, on * p["blend"], [{**b, "radius": b["radius"] * u} for b in BLEND], seed)
        fine = lambda v: (lambda t: blur(t, 0.35 * u) - blur(t, 3 * u))(np.log(np.maximum(v, 0) + 0.03))
        out = np.clip((out + 0.03) * np.exp((fine(cut) - fine(out)) * (on * p["keep"])[..., None]) - 0.03, 0, 1)
    if p["round"]:
        spare = np.ones((h, w), "f4")
        if marks is not None and len(marks) == 68:                                       # 콧대에서는 획을 아낀다. 많이 덮으면 뭉개진다
            (cx, cy), (y, x) = np.mean(marks[27:36], 0), np.mgrid[:h, :w].astype("f4")
            spare = 1 - 0.6 * np.exp(-((x - cx) / (16 * u)) ** 2 - ((y - cy) / (30 * u)) ** 2)
        out = strokes(out, on, way, far, p, u, seed, sun, spare)
    if p["firm"]:
        much = np.clip(0.3 + 0.6 * bend + 0.22 * cloud((h, w), 4.5 * u, seed), 0, 1) * p["firm"]
        out = brush.crisp(out, on, much, turns=int(4 + 5 * p["firm"]), size=max(0.4 * u, 1))
        out = out + (blur(out, 0.2 * u) - out) * on[..., None]
    if p["line"]:                                                                         # 얼룩을 걷다 함께 지워진 골만 되살린다. 옅은 차이는 얼룩이므로 두지 않는다
        deep = lambda v: (lambda t: np.maximum(blur(t, 4.5 * u) - blur(t, 0.3 * u) - 0.05, 0))(np.log(np.maximum(v @ LUMA, 0) + 0.03))
        out = np.clip((out + 0.03) * np.exp(-p["line"] * blur(np.maximum(deep(base) - deep(out), 0) * on, 0.25 * u))[..., None] - 0.03, 0, 1)
    if p["hue"]:
        out = tint(out, on, p["hue"], u, seed)
    if p["even"]:
        out = even(out, calm, u, p["even"] / 3, 6, p["same"] * 0.7, 1)
    if p["matte"]:
        out = matte(out, on, p["matte"], u)
    new = first + (out - base) * part[..., None]                                          # 가린 자리에는 번지지 않고, 바뀐 만큼만 얹는다
    if specks is not None:
        poke = ramp(0.7, 0.85, blur(part, 1.2 * u)) * ramp(0, 0.05, blur(np.asarray(specks, "f4"), 0.6 * u))
        new = new + (out - new) * poke[..., None]
    return np.clip(new, 0, 1).astype("f4")
