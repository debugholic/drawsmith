"""번지는 물감, 펜 획, 부분의 둘레 선 (ARCHITECTURE.md D-43). 손질 파일의 wash, pen, lines, edge, trim이 쓴다.

부분의 자리와 받은 빛은 `paint --save-cells`로 남긴 값에서 읽으므로, 명암의 경계는 손으로 적지 않고 비춘 빛에서 온다.
길이는 모두 손질 파일의 size에 적은 화소다. k = 그림이 그보다 몇 배 큰가.
"""
from __future__ import annotations

from collections import deque

import numpy as np
from PIL import Image, ImageFilter

from .engine import LightError
from .image import blur, resize, wide

GRAIN = ((0.75, 1.0), (0.3, 0.38), (0.1, 0.024))   # 번짐의 결: (세기, 얼룩의 크기가 grain의 몇 배인가)
BANK = 6.0                                       # 가장자리에 물감이 고이는 폭
HOLE = 4                                         # 둘러싸인 구멍은 틈의 폭의 이 배수를 한 변으로 하는 넓이까지 메운다
CELL = 4                                         # 자투리를 셀 때 한 칸의 크기


class Seen:
    """남겨 둔 값에서 읽은 부분들의 자리와 받은 빛. size = 그림의 (세로, 가로)."""

    def __init__(self, path: str | None, size: tuple[int, int], k: float, even: float = 0):
        self.path, self.size, self.k, self.even = path, size, k, even
        self.made: dict = {}
        self.parts: dict[str, np.ndarray] | None = None

    def spots(self) -> tuple[dict, np.ndarray, np.ndarray]:
        """(얼굴의 기준점과 눈알의 자리, 눈알이 보이는 몫, 살이 보이는 몫). features가 쓴다."""
        try:
            z = np.load(self.path) if self.path else {}
            names, shares = z["names"].tolist(), z["shares"]
            at, skin = {"marks": z["marks"], "rings": z["rings"]}, str(z["skin"])
        except (OSError, KeyError, ValueError):
            raise ValueError("눈과 기준점이 적힌 얼굴 하나를 paint --save-cells로 남긴 값(--cells)이 있어야 합니다") from None
        h, w = self.size
        def much(wanted):
            on = shares[..., [i for i, n in enumerate(names) if n in wanted]].astype("f4").sum(-1) / 255
            return np.clip(resize(on, w, h) if on.shape != (h, w) else on, 0, 1)

        return at, much(("eye", "cornea")), much((skin, "flesh"))

    def kept(self, name: str) -> np.ndarray | None:
        """남겨 둔 값 하나. 없으면 None."""
        z = np.load(self.path) if self.path else {}
        return z[name] if name in z else None

    def marks(self) -> np.ndarray | None:
        """기준점의 자리(화소). 얼굴이 없는 그림이면 None."""
        at = self.kept("marks")
        return None if at is None else np.asarray(at, float) * self.size[::-1]

    def normals(self) -> np.ndarray:
        """겉이 보는 쪽(카메라 기준의 단위 벡터)."""
        n = self.kept("n")
        if n is None:
            raise ValueError("planes로 칠하며 남긴 값(--cells)이어야 합니다")
        h, w = self.size
        n = resize(n.astype("f4"), w, h) if n.shape[:2] != (h, w) else n.astype("f4")
        return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)

    def read(self) -> None:
        if self.parts is not None:
            return
        if not self.path:
            raise ValueError("part, light를 쓰려면 --cells로 paint --save-cells의 값을 주어야 합니다")
        try:
            z = np.load(self.path)
            shares, names = z["shares"], z["names"].tolist()
            color, cells = (z["color"], z["cells"]) if "color" in z.files else (None, None)      # planes로 남긴 값에는 부분만 있다
        except (OSError, KeyError, ValueError):
            raise LightError("paint --save-cells로 남긴 파일이 아닙니다.", self.path) from None
        h, w = self.size
        if abs(shares.shape[1] / shares.shape[0] / (w / h) - 1) > 0.01:
            raise LightError(f"값({shares.shape[1]}x{shares.shape[0]})과 그림({w}x{h})의 가로세로 비율이 다릅니다.", self.path)
        fit = lambda a: resize(a.astype("f4"), w, h) if a.shape[:2] != (h, w) else a.astype("f4")
        on = np.clip(fit(shares) / 255, 0, 1)
        if self.even:                                                  # 천과 천이 스치는 자리의 톱니를 고른다
            full = np.concatenate([on, np.clip(1 - on.sum(-1, keepdims=True), 0, 1)], -1)
            pick = wide(full, self.even * self.k).argmax(-1)
            on = np.stack([blur((pick == i).astype("f4"), 0.6 * self.k) for i in range(len(names))], -1)
        self.parts = {n: on[..., i] for i, n in enumerate(names)}
        if color is None:
            return
        there = cells[..., 3] > 0.9
        light = np.where(there, color.mean(-1) / np.maximum(cells[..., 4:7].mean(-1) / np.maximum(cells[..., 3], 1e-3), 0.02), 0).astype("f4")
        light = np.minimum(light / max(np.percentile(light[there], 99), 1e-6), 1.2) if there.any() else light
        far = 0.0
        for s in (32, 12, 4):                                          # 가장자리 밖으로 이어 두어야 경계에서 어두워지지 않는다
            w_ = wide(there.astype("f4"), s)
            far = np.where(w_ > 0.02, wide(light, s) / np.maximum(w_, 0.02), far)
        self.lit = fit(np.where(there, light, far))

    def part(self, names) -> np.ndarray:
        """부분들이 차지한 몫(0~1)."""
        self.read()
        names = [names] if isinstance(names, str) else names
        if lost := [n for n in names if n not in self.parts]:
            raise ValueError(f"없는 부분: {', '.join(map(str, lost))} (있는 것: {', '.join(self.parts)})")
        return np.clip(sum(self.parts[n] for n in names), 0, 1)

    def light(self, soft: float) -> np.ndarray:
        """받은 빛. 그림에서 가장 밝은 곳이 1이다."""
        self.read()
        key = ("light", soft)
        if key not in self.made:
            self.made[key] = wide(self.lit, soft * self.k) if soft else self.lit
        return self.made[key]

    def grain(self, size: float, seed: int) -> np.ndarray:
        """물감이 번진 얼룩. 평균 0, 퍼짐 1쯤. 그림을 키워도 같은 자리에 같은 얼룩이 온다."""
        key = ("grain", size, seed)
        if key not in self.made:
            rng, (h, w), out = np.random.default_rng(seed), self.size, 0
            for strength, step in GRAIN:
                step = max(size * step, 2)
                n = rng.normal(size=(int(np.ceil(h / self.k / step)) + 3, int(np.ceil(w / self.k / step)) + 3)).astype("f4")
                big = resize(n, int(round(n.shape[1] * step * self.k)), int(round(n.shape[0] * step * self.k)))
                big = big[:h, :w] - big[:h, :w].mean()
                out = out + strength * big / max(float(big.std()), 1e-6)
            self.made[key] = out.astype("f4")
        return self.made[key]


def scraps(mark: np.ndarray, on: np.ndarray, least: float, k: float) -> np.ndarray:
    """붓 한 번으로 칠할 수 없는 작은 조각은 둘레에 넣는다. least = 남길 조각의 넓이."""
    step = max(int(round(CELL * k)), 1)
    a, o = mark[step // 2::step, step // 2::step] > 0.5, on[step // 2::step, step // 2::step] > 0.5
    (h, w), done, want = a.shape, ~o, a.copy()
    for i, j in np.argwhere(o):
        if done[i, j]:
            continue
        done[i, j] = True
        line, bit = deque([(i, j)]), []
        while line:
            y, x = line.popleft()
            bit.append((y, x))
            for u, v in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= u < h and 0 <= v < w and not done[u, v] and a[u, v] == a[i, j]:
                    done[u, v] = True
                    line.append((u, v))
        if len(bit) * CELL ** 2 < least:
            u = np.array(bit)
            want[u[:, 0], u[:, 1]] = ~a[i, j]
    back = lambda b: np.clip(resize(np.pad(b, ((0, 1), (0, 1)), mode="edge").astype("f4"), (w + 1) * step, (h + 1) * step), 0, 1)[:mark.shape[0], :mark.shape[1]]
    grown = lambda b, f: np.asarray(Image.fromarray(np.uint8(b * 255)).filter(f), "f4") / 255
    mark = np.clip(mark, back(grown(want, ImageFilter.MinFilter(5))), back(grown(want, ImageFilter.MaxFilter(5))))     # 옮긴 조각의 옅은 자취까지 걷는다
    moved = back(grown(want != a, ImageFilter.MaxFilter(3)))
    return mark * (1 - moved) + back(want) * moved


def wash(img: np.ndarray, color, mark: np.ndarray, grain: np.ndarray, flow: float, pool: float, k: float) -> np.ndarray:
    """물감 한 겹. 밑의 색에 겹치고, 짙고 옅음이 번지며, 가장자리에 물감이 고인다. 비치는 자리는 흰 종이로 본다."""
    rim = np.clip(1 - wide(mark, BANK * k), 0, 0.5) * mark
    much = (mark * np.clip(1 + grain * flow + 4 * pool * rim, 0, 1.6))[..., None]                  # 1을 넘으면 적은 색보다 짙다
    a = img[..., 3:]
    under = img[..., :3] * a + 1 - a
    seen = np.maximum(a, mark[..., None])
    out = under * np.clip(1 - much * (1 - np.float32(color) / 255), 0, 1)
    return np.concatenate([np.clip((out - (1 - seen)) / np.maximum(seen, 1e-4), 0, 1), seen], -1)


def pressed(path: np.ndarray, width: float, root: float) -> np.ndarray:
    """뿌리에서 눌렀다가 끝으로 길게 빠지는 펜 획의 면. root = 가장 굵은 자리(0~1)."""
    along = np.gradient(path, axis=0)
    side = np.stack([-along[:, 1], along[:, 0]], 1) / np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-9)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    s = s / max(s[-1], 1e-9)
    root = float(np.clip(root, 0.01, 0.99))
    half = np.where(s < root, np.sin(s / root * np.pi / 2), np.clip((1 - s) / (1 - root), 0, 1) ** 0.8) * width / 2 + width * 0.05
    return np.concatenate([path + side * half[:, None], (path - side * half[:, None])[::-1]])


def rim(on: np.ndarray, width: float, inward: float, k: float) -> np.ndarray:
    """덮은 자리의 둘레를 따라가는 고른 선. inward = 둘레에서 안으로 들어간 거리."""
    q = max(2.5, inward * 1.2) * k
    away = np.sqrt(2) * q * inverse(wide(on, q)) - inward * k
    return np.clip(width * k / 2 + 0.5 - np.abs(away), 0, 1).astype("f4")


def inverse(b: np.ndarray) -> np.ndarray:
    """흐린 값(0~1)에서 둘레까지의 거리를 되짚는다. erf의 역함수(Winitzki의 어림식)."""
    y = np.clip(2 * b - 1, -0.9999, 0.9999)
    g = np.log(1 - y * y)
    t = 2 / (np.pi * 0.147) + g / 2
    return np.sign(y) * np.sqrt(np.sqrt(t * t - g / 0.147) - t)


def spilled(on: np.ndarray, ink: np.ndarray, reach: float, k: float) -> np.ndarray:
    """선(ink) 밖으로 샌 자리. 바깥에서 reach만큼 들어가되 선을 넘지 않는다. 선이 끊긴 곳의 좁은 홈은 두어야 흰 흠이 안 생긴다."""
    wall, out = ink > 0.35, on < 0.5
    free = out & ~wall
    for _ in range(max(int(round(reach * k)), 1)):
        more = free.copy()
        more[1:] |= free[:-1]
        more[:-1] |= free[1:]
        more[:, 1:] |= free[:, :-1]
        more[:, :-1] |= free[:, 1:]
        free = more & ~wall
    h, w = on.shape
    small = (max(round(w / k / 2), 1), max(round(h / k / 2), 1))                     # 16만큼 넓혔다 좁힌다. 작게 줄여서 한다
    left = Image.fromarray(np.uint8(~out & ~free) * 255).resize(small, Image.Resampling.BOX)
    for turn in (ImageFilter.MaxFilter, ImageFilter.MinFilter):
        for _ in range(4):
            left = left.filter(turn(5))
    return blur((free & (np.asarray(left.resize((w, h), Image.Resampling.BILINEAR)) < 128)).astype("f4"), 0.5 * k)


def groove(on: np.ndarray, ink: np.ndarray, width: float, k: float) -> np.ndarray:
    """면과 선 사이에 벌어진 틈. 폭이 width보다 넓은 틈은 두어 떨어진 것끼리 붙지 않게 하되, 선과 면이 둘러싼 작은 구멍은 넓어도 메운다."""
    shut, turns = (on > 0.5) | (ink > 0.35), max(int(round(width * k / 2)), 1)
    for turn in (ImageFilter.MaxFilter, ImageFilter.MinFilter):
        for i in range(turns):                                                       # 네모와 십자를 번갈아 둥글게 넓힌다. 네모만 쓰면 끝이 각진다
            if i % 2 == 0:
                shut = np.asarray(Image.fromarray(np.uint8(shut) * 255).filter(turn(3))) > 127
            else:
                side = np.pad(shut, 1, mode="edge")
                side = np.stack([side[1:-1, 1:-1], side[:-2, 1:-1], side[2:, 1:-1], side[1:-1, :-2], side[1:-1, 2:]])
                shut = side.any(0) if turn is ImageFilter.MaxFilter else side.all(0)
    step = max(int(round(k)), 1)
    hole = np.asarray(Image.fromarray(np.uint8(~shut) * 255).reduce(step), "f4") > 127
    (h, w), done, small = hole.shape, ~hole, np.zeros(hole.shape, bool)
    for i, j in np.argwhere(hole):
        if done[i, j]:
            continue
        done[i, j] = True
        line, bit = deque([(i, j)]), []
        while line:
            y, x = line.popleft()
            bit.append((y, x))
            for u, v in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= u < h and 0 <= v < w and not done[u, v]:
                    done[u, v] = True
                    line.append((u, v))
        if len(bit) * (step / k) ** 2 < (HOLE * width) ** 2:
            small[tuple(np.array(bit).T)] = True
    small = Image.fromarray(np.uint8(small) * 255).filter(ImageFilter.MaxFilter(3)).resize((w * step, h * step))
    shut = shut | (np.asarray(small)[:on.shape[0], :on.shape[1]] > 127)
    return np.clip(blur(shut.astype("f4"), 0.4 * k) - on, 0, 1)


def around(on: np.ndarray, margin: float) -> tuple[slice, slice]:
    """on이 있는 자리를 margin만큼 넓게 감싼 칸. 셈할 자리를 줄인다."""
    y, x = np.where(on.max(1) > 0.002)[0], np.where(on.max(0) > 0.002)[0]
    if not len(y):
        return slice(0, 1), slice(0, 1)
    m = int(margin)
    return slice(max(y[0] - m, 0), y[-1] + m + 1), slice(max(x[0] - m, 0), x[-1] + m + 1)
