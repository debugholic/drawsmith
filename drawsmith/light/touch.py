"""칠한 그림 위에 덧그리기 (ARCHITECTURE.md D-35).

모델을 고치지 않고 그림에서 바로 고치는 단계다. 고칠 것은 파일에 차례대로 적으므로, 밑그림을 다시 뽑아도 같은 손질을 그대로 얹는다.

    {"format": "drawsmith.touch/1", "size": [900, 1200],
     "marks": [{"do": "push", "from": [[x, y], ...], "to": [[x, y], ...], "reach": 22},
               {"do": "heal", "path": [[x, y], ...], "width": 10},
               {"do": "fill", "shape": [[x, y], ...], "color": "near"},
               {"do": "line", "path": [[x, y], ...], "width": 3, "color": [80, 60, 70]},
               {"do": "wash", "part": "cloth", "color": [128, 144, 184], "light": [0.28, 0.32]},
               {"do": "pen", "path": [[x, y], ...], "width": 5, "color": [28, 24, 26]}]}

자리와 굵기는 size에 적은 크기의 화소다. 그림이 그보다 크거나 작으면 함께 늘고 준다.
push = 바깥선을 다른 길로 옮긴다(둘레가 함께 따라온다). heal = 군선을 지우고 둘레 색으로 메운다. fill = 면을 칠한다. line = 한 획을 긋는다.
wash = 물감 한 겹(밑의 색에 겹친다). pen = 뿌리에서 눌렀다 빼는 획. lines = 그림 파일(sketch, tidy)의 선을 얹는다. tuft = 끝이 갈라지는 획 한 뭉치. edge = 부분의 둘레를 따라 긋는다. trim = 선에 맞춰 샌 색을 걷고 틈을 메운다. use = 따로 그려 둔 손질 파일을 놓는다 (D-43).
part는 `paint --save-cells`로 남긴 값(--cells)에 든 재질의 이름이다. 밑그림 없이 빈 종이에서 시작하려면 파일에 "paper": [255, 255, 255]를 적는다.
색은 [빨강, 초록, 파랑]이거나 "near"(칠할 자리 바깥의 색을 끌어온다)다. line의 near는 그 자리 색을 ink만큼 짙게 한 것이다. fill의 "under"는 밑의 색에 ink를 곱한 것이라 붓자국이 남는다(255보다 크면 밝아진다).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .engine import LightError
from .image import blur, read, resize, wide
from .wash import Seen, around, groove, pressed, rim, scraps, spilled, wash

FORMAT = "drawsmith.touch/1"
SHARED = {"do", "note"}
PAIRS = [*range(16, -1, -1), *range(26, 16, -1), *range(27, 31), *range(35, 30, -1), 45, 44, 43, 42, 47, 46, 39, 38, 37, 36, 41, 40,
         *range(54, 47, -1), *range(59, 54, -1), *range(64, 59, -1), *range(67, 64, -1)]
"""기준점 68개를 좌우로 뒤집을 때 저마다 짝이 되는 번호."""
PLACES = ("from", "to", "path", "shape", "source", "fade")
DOES = {"push": {"from": None, "to": None, "reach": 22}, "heal": {"path": None, "width": None, "strength": 1},
        "fill": {"shape": None, "color": "near", "strength": 1, "soft": 0, "smooth": False, "outside": False, "avoid": 0, "source": [], "fade": [], "ink": [255, 255, 255]},
        "line": {"path": None, "width": None, "color": "near", "ink": [92, 62, 74], "strength": 1, "ends": 0.1, "outside": False},
        "wash": {"color": None, "part": [], "shape": [], "smooth": False, "soft": 0.6, "strength": 1, "light": [], "even": 4, "least": 0,
                 "flow": 0.1, "pool": 0.12, "grain": 105, "seed": 3, "fresh": False},
        "pen": {"path": None, "width": None, "color": None, "strength": 1, "root": 0.18, "outside": True},
        "lines": {"file": None, "color": None, "strength": 1, "layers": [], "outside": True},
        "edge": {"part": None, "width": None, "color": None, "strength": 1, "inward": 0, "beside": [], "shape": [], "gaps": False, "outside": True},
        "trim": {"part": None, "file": None, "reach": 4.5, "fill": 4, "layers": []},
        "brush": {"part": [], "shape": [], "soft": 6, "way": None, "layers": [], "strength": 0.6, "seed": 1},
        "lock": {"path": None, "width": None, "color": None, "strands": 60, "root": 0.3, "shade": 0.35, "loose": 0.08, "strength": 1, "seed": 1},
        "fur": {"path": None, "width": None, "color": None, "long": 0.8, "lean": [0, 1], "spread": 0.9, "clump": 0.5, "sun": [-0.6, -0.8], "full": 1, "strength": 1, "seed": 1},
        "paste": {"file": None, "box": None, "soft": 8, "strength": 1},
        "features": {"look": {}, "seed": 1},
        "relief": {"part": None, "specks": [], "look": {}, "strength": 1, "seed": 1},
        "keep": {},
        "clump": {"path": None, "width": None, "color": None, "root": 0.4, "side": 0.45, "lit": 0.5, "count": 9, "strength": 1, "seed": 1},
        "tuft": {"path": None, "width": None, "color": None, "count": 8, "spread": 18, "short": 0.5, "strength": 1, "seed": 1},
        "use": {"file": None, "at": [0, 0], "scale": 1, "fit": False, "mirror": False, "colors": {}, "tint": [255, 255, 255], "strength": 1}}
"""할 일마다의 항목과 기본값(None이면 꼭 적는다). reach = 함께 움직이는 둘레, soft = 가장자리의 무름, smooth = 꼭짓점을 둥글게 잇는가, outside = 그림이 없던 자리에도 칠하는가,
avoid = near의 색을 떠 올 때 칠할 자리에서 이만큼 떨어진다(그은 선의 색이 묻지 않게), source = near의 색을 떠 올 면(적지 않으면 칠할 자리의 둘레), fade = [[x, y], [x, y]] 앞의 자리에서 다 칠하고 뒤의 자리로 가며 비운다(한쪽 가장자리만 또렷하고 반대쪽은 풀리는 면), ends = 획의 양 끝이 가늘어지는 몫(0~0.5).
wash: light = [어두운 쪽, 밝은 쪽] 받은 빛이 앞의 값보다 어두우면 다 칠하고 뒤의 값보다 밝으면 비운다(그림에서 가장 밝은 곳이 1). 두 값이 가까우면 끊긴 그늘, 멀면 한 번에 번진 먹이 된다.
even = 빛을 고르는 폭, least = 이보다 작은 조각은 둘레에 넣는다(넓이), flow = 짙고 옅은 정도, pool = 가장자리에 고이는 정도, grain = 얼룩의 크기, fresh = 밑을 흰 종이로 비우고 칠한다.
pen: root = 가장 굵은 자리. edge: inward = 둘레에서 안으로, beside = 이 부분과 맞닿은 곳에만, shape = 이 면 안에만, gaps = 이미 짙은 선이 있는 곳은 거른다. trim: file = 선이 든 그림 파일, reach = 걷을 깊이, fill = 면과 선 사이의 틈이 이보다 좁으면 곁의 색으로 메운다. 선과 면이 둘러싼 작은 구멍은 넓어도 메운다. 같은 부분의 gaps는 메운 뒤의 둘레를 따른다.
lock = 올이 모인 다발 하나: width = 가장 넓은 자리, color = [짙은 색, 바탕, 밝은 색], strands = 올의 수, root = 가장 넓은 자리(0~1), shade = 밑에 깔리는 그늘, loose = 빠져나온 올의 몫.
fur = 띠를 따라 난 짧은 털(깃, 소매 끝의 털): width = 띠의 폭, color = lock과 같다, long = 털의 길이(폭의 배수), lean = 털이 눕는 쪽 [오른쪽, 아래], spread = 띠의 둘레에서 바깥으로 벌어지는 정도, clump = 이웃한 털이 뭉쳐 함께 휘는 정도, sun = 빛이 오는 쪽, full = 촘촘함.
brush = 붓을 한 번 더 지나가게 한다(part나 shape가 없으면 온 그림). paste = 따로 크게 칠한 부분의 그림을 box [왼쪽, 위, 오른쪽, 아래]에 놓는다. features = 얼굴의 이목구비를 그린다(look은 features.py의 LOOK).
relief = 칠한 색 위에서 면을 가르고, 섞고, 형태를 감싸는 붓질을 한 차례 한다(look은 relief.py의 LOOK. 이목구비보다 먼저 적는다). specks = 그 부분에 점처럼 비어져 나왔으면 덮을 다른 부분들 (D-54).
keep = 여기까지를 밑그림으로 삼는다(trim이 걷은 자리에 이것이 드러난다). 적지 않으면 처음 그림이다.
clump = 붓으로 크게 놓는 다발 하나(lock은 올을 하나씩 긋는다): 뿌리는 바늘처럼 가늘게 나와 root에서 가장 넓고(width), 오목하게 줄다가 끝이 갈라진다. color = lock과 같다, side = 빛을 받는 쪽(양수면 길을 따라가는 눈의 왼쪽, 음수면 오른쪽), lit = 밝은 면의 세기, count = 갈라지는 획의 수.
tuft = 한 뿌리에서 나와 끝에서 갈라지는 획 여럿: width = 가운데 획의 굵기, count = 획의 수, spread = 끝에서 벌어지는 폭, short = 가장 짧은 획의 길이(0~1).
use: file = 따로 그려 둔 손질 파일, at = 그 파일의 왼쪽 위가 놓일 자리, scale = 줄이는 배수. 자리와 굵기가 함께 준다. strength = 모든 손질의 세기에 곱한다.
fit = 그 파일의 spots(기준점 68개)가 이 그림의 기준점(--cells) 위에 오도록 자리를 옮긴다. scale은 쓰지 않고, at은 맞추기 전에 그 파일의 크기로 미는 거리다(눈동자가 보는 쪽). 그 파일에 of를 적으면 spots가 68개 가운데 몇 번인지 뜻한다(눈 하나, 입만 옮기는 견본). mirror = 좌우를 뒤집어 옮긴다(반대쪽을 보는 얼굴. 빛이 오는 쪽도 함께 뒤집힌다). colors = 그 파일의 colors에 적힌 이름의 색을 바꾼다. tint = 모든 색에 곱하는 빛(255가 그대로). under와 near에는 곱하지 않는다 (D-43)."""
LONG = ("width", "reach", "soft", "avoid", "even", "grain", "inward", "fill", "spread")          # 크기를 바꾸면 함께 느는 길이
OPEN = {"way"}                                 # None이어도 적지 않아도 되는 것
BROAD = {"wash", "lines", "edge", "trim"}     # 자리만이 아니라 그림 전체를 보고 하는 것
STROKES = [{"radius": 5, "long": 7, "full": 1.3, "ink": 0.55, "near": 0.2, "edge": 0.12, "easy": 0.01, "vary": 0.04},
           {"radius": 2.2, "long": 8, "full": 1.3, "ink": 0.5, "near": 0.35, "edge": 0.12, "easy": 0.02, "vary": 0.03}]            # brush의 붓. 굵기는 폭의 천분율
FINE = 4                                     # 가장자리를 고르게 하려고 이만큼 크게 그려 줄인다


def load(path) -> dict:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise LightError("파일이 없습니다.", str(path)) from None
    except json.JSONDecodeError as exc:
        raise LightError(f"JSON이 아닙니다: {exc}", str(path)) from None
    if not isinstance(d, dict) or d.get("format") != FORMAT:
        raise LightError(f"format은 {FORMAT!r}이어야 합니다.", "format")
    if len(d.get("size", [])) != 2:
        raise LightError("자리를 잰 그림의 크기 [가로, 세로]가 있어야 합니다.", "size")
    for i, m in enumerate(d.get("marks", [])):
        where = f"marks[{i}]"
        if not isinstance(m, dict) or m.get("do") not in DOES:
            raise LightError(f"do는 {', '.join(DOES)} 가운데 하나여야 합니다.", where)
        rest = DOES[m["do"]]
        if lost := sorted(set(m) - set(rest) - SHARED):
            raise LightError(f"모르는 항목: {', '.join(lost)}", where)
        if lost := [k for k, v in rest.items() if v is None and k not in m and k not in OPEN]:
            raise LightError(f"필요한 항목이 없습니다: {', '.join(lost)}", where)
    return d


def curve(points, step: float = 1.0) -> np.ndarray:
    """점들을 지나는 매끄러운 줄. 점 사이가 들쭉날쭉해도 고리가 생기지 않는다."""
    p = np.asarray(points, float)
    if len(p) < 3:
        n = max(int(np.linalg.norm(p[-1] - p[0]) / step), 2)
        return p[0] + (p[-1] - p[0]) * np.linspace(0, 1, n)[:, None]
    p = np.concatenate([2 * p[:1] - p[1:2], p, 2 * p[-1:] - p[-2:-1]])
    t = np.r_[0, np.cumsum(np.sqrt(np.maximum(np.linalg.norm(np.diff(p, axis=0), axis=1), 1e-6)))]
    out = []
    for i in range(1, len(p) - 2):
        s = np.linspace(t[i], t[i + 1], max(int(np.linalg.norm(p[i + 1] - p[i]) / step), 2), endpoint=False)[:, None]
        a, b, c = (((t[k + 1] - s) * p[k] + (s - t[k]) * p[k + 1]) / (t[k + 1] - t[k]) for k in (i - 1, i, i + 1))
        d, e = ((t[i + 1] - s) * a + (s - t[i - 1]) * b) / (t[i + 1] - t[i - 1]), ((t[i + 2] - s) * b + (s - t[i]) * c) / (t[i + 2] - t[i])
        out.append(((t[i + 1] - s) * d + (s - t[i]) * e) / (t[i + 1] - t[i]))
    return np.concatenate(out + [p[-2:-1]])


def cover(shape: tuple[int, int], polygon: np.ndarray, soft: float = 0) -> np.ndarray:
    """면이 화소를 덮은 몫(0~1)."""
    h, w = shape
    x0, y0 = np.maximum(np.floor(polygon.min(0)).astype(int) - 2, 0)
    x1, y1 = np.minimum(np.ceil(polygon.max(0)).astype(int) + 3, [w, h])
    out = np.zeros(shape, "f4")
    if x1 > x0 and y1 > y0:
        big = Image.new("L", (int(x1 - x0) * FINE, int(y1 - y0) * FINE))
        ImageDraw.Draw(big).polygon([tuple(q) for q in ((polygon - [x0, y0] + 0.5) * FINE - 0.5).tolist()], fill=255)
        out[y0:y1, x0:x1] = np.asarray(big.resize((int(x1 - x0), int(y1 - y0)), Image.Resampling.BOX), "f4") / 255
    return blur(out, soft) if soft else out


def thinning(shape: tuple[int, int], ends: np.ndarray) -> np.ndarray:
    """앞의 자리에서 1, 뒤의 자리로 가며 0이 되는 몫(0~1)."""
    a, b = np.asarray(ends, float)
    go = b - a
    if go @ go < 1e-6:
        raise ValueError("fade의 두 자리가 같습니다")
    y, x = np.mgrid[:shape[0], :shape[1]].astype("f4")
    t = np.clip(((x - a[0]) * go[0] + (y - a[1]) * go[1]) / (go @ go), 0, 1).astype("f4")
    return 1 - t * t * (3 - 2 * t)


def stroke(shape: tuple[int, int], path: np.ndarray, width: float, ends: float) -> np.ndarray:
    """양 끝이 가늘어지는 한 획."""
    along = np.gradient(path, axis=0)
    side = np.stack([-along[:, 1], along[:, 0]], 1) / np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-9)
    s = np.linspace(0, 1, len(path))
    half = width / 2 * np.clip(np.minimum(s, 1 - s) / max(ends, 1e-3), 0.18, 1)[:, None]
    return cover(shape, np.concatenate([path + side * half, (path - side * half)[::-1]]))


def near(img: np.ndarray, from_: np.ndarray, sizes=(2.5, 6, 14, 30)) -> np.ndarray:
    """from_(0~1)인 자리의 색을 바깥으로 번지게 한다."""
    out, have = img[..., :3].copy(), (from_ > 0.5).astype("f4")
    for s in sizes:
        w = wide(have[..., None], s)
        far = wide(out * have[..., None], s) / np.maximum(w, 0.01)
        out = np.where((have[..., None] > 0) | (w < 0.02), out, far)
        have = np.maximum(have, (w[..., 0] >= 0.02).astype("f4"))
    return out


def lay(img: np.ndarray, color, mark: np.ndarray, outside: bool) -> np.ndarray:
    """mark만큼 색을 얹는다. outside가 아니면 그림이 있는 자리에만 얹는다."""
    m, a = mark[..., None], img[..., 3:]
    if not outside:
        return np.concatenate([img[..., :3] * (1 - m) + color * m, a], -1)
    new = 1 - (1 - a) * (1 - m)
    return np.concatenate([(img[..., :3] * a * (1 - m) + color * m) / np.maximum(new, 1e-4), new], -1)


def push(img: np.ndarray, was: np.ndarray, to: np.ndarray, reach: float) -> np.ndarray:
    """was를 지나던 선이 to를 지나게 그림을 민다. was의 자리마다 to에서 가장 가까운 자리로 옮기므로 모서리도 둥글게 펴진다. 양 끝은 두 길이 만나게 적는다."""
    n = min(int(np.linalg.norm(np.diff(was, axis=0), axis=1).sum() / (reach * 0.4)) + 2, 120)
    a = was[np.linspace(0, len(was) - 1, n).astype(int)]
    b = to[((a[:, None] - to[None]) ** 2).sum(-1).argmin(1)]
    pull = lambda p, q: np.exp(-((p[:, None] - q[None]) ** 2).sum(-1) / reach ** 2)
    weight = np.linalg.solve(pull(b, b) + 0.03 * np.eye(n), b - a)
    h, w = img.shape[:2]
    x0, y0 = np.maximum(np.floor(np.minimum(a, b).min(0) - 3 * reach).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(np.maximum(a, b).max(0) + 3 * reach).astype(int), [w, h])
    y, x = np.mgrid[y0:y1, x0:x1].astype("f4")
    move = np.zeros((x.size, 2))
    for i in range(0, x.size, 200000):
        move[i:i + 200000] = pull(np.stack([x.ravel(), y.ravel()], 1)[i:i + 200000], b) @ weight
    move = move.reshape(*x.shape, 2)
    flat = np.concatenate([img[..., :3] * img[..., 3:], img[..., 3:]], -1)
    got = read(flat, x - move[..., 0], y - move[..., 1])
    out = img.copy()
    out[y0:y1, x0:x1] = np.concatenate([got[..., :3] / np.maximum(got[..., 3:], 1e-4), got[..., 3:]], -1)
    return out


def moved(old: np.ndarray, new: np.ndarray, near: float = 0.45):
    """old의 점들이 new 위로 가도록 자리를 옮기는 셈. (옮기는 함수, 길이의 배수). 점에서 멀어지면 고른 기울임만 남는다."""
    old, new = np.asarray(old, float), np.asarray(new, float)
    if old.shape != new.shape or len(old) < 4:
        raise ValueError("spots의 수가 이 그림의 기준점과 다릅니다")
    full = lambda p: np.concatenate([p, np.ones((len(p), 1))], 1)
    flat = np.linalg.lstsq(full(old), new, rcond=None)[0]
    size = near * np.ptp(old, axis=0).max()
    bell = lambda p: np.exp(-((p[:, None] - old[None]) ** 2).sum(-1) / (2 * size * size))
    pull = np.linalg.solve(bell(old) + 0.01 * np.eye(len(old)), new - full(old) @ flat)
    return lambda p: full(p) @ flat + bell(p) @ pull, float(np.sqrt(abs(np.linalg.det(flat[:2]))))


def tinted(m: dict, light: list) -> dict:
    """손질에 적힌 색마다 빛을 곱한다."""
    if list(light) == [255, 255, 255]:
        return m
    under = np.asarray(light, float) / 255
    def go(v):
        if isinstance(v, dict):
            return {key: go(one) for key, one in v.items()}
        if isinstance(v, list) and v and isinstance(v[0], list):
            return [go(one) for one in v]
        return np.clip(np.asarray(v, float) * under, 0, 255).tolist() if isinstance(v, list) and len(v) == 3 else v
    return {**m, **{key: go(m[key]) for key in ("color", "look") if key in m}}


def unfold(marks: list, base: Path, where: str = "marks", deep: int = 0, spots=None, colors: dict | None = None) -> list[tuple[str, dict]]:
    """use를 그 파일의 손질로 펼친다. (어디에 적힌 것인지, 손질)의 목록. spots = 이 그림의 기준점(적힌 크기의 화소)을 주는 함수, colors = 이름 붙은 색."""
    out = []
    for i, m in enumerate(marks):
        here = f"{where}[{i}]"
        if isinstance(m.get("color"), str) and m["color"] in (colors or {}):
            m = {**m, "color": colors[m["color"]]}
        if m["do"] != "use":
            out.append((here, m))
            continue
        if deep > 4:
            raise LightError("파일이 서로를 부릅니다.", here)
        m = {**DOES["use"], **m}
        path = base / m["file"]
        d = load(path)
        names = d.get("colors", {})
        if lost := sorted(set(m["colors"]) - set(names)):
            raise LightError(f"그 파일에 없는 색의 이름: {', '.join(lost)}", here)
        if m["fit"]:
            if spots is None or len(d.get("spots", [])) < 4:
                raise LightError("fit을 쓰려면 그 파일에 spots가, 이 그림에 기준점(--cells)이 있어야 합니다.", here)
            try:
                to, which = np.asarray(spots(), float), d.get("of", range(len(d["spots"])))
                if len(which) != len(d["spots"]) or ("of" not in d and len(which) != len(to)) or max(which) >= len(to):
                    raise ValueError("spots의 수가 이 그림의 기준점과 다릅니다")
                if m["mirror"]:
                    if len(to) != len(PAIRS):
                        raise ValueError(f"mirror는 기준점이 {len(PAIRS)}개인 그림에만 씁니다")
                    which = [PAIRS[i] for i in which]
                turn = np.float64([-1, 1]) if m["mirror"] else np.ones(2)
                fit, s = moved(np.asarray(d["spots"], float) * turn, to[list(which)])
                go = lambda p, fit=fit, turn=turn, by=np.asarray(m["at"], float): fit(p * turn + by)
            except ValueError as exc:
                raise LightError(str(exc), here) from None
        elif m["mirror"]:
            raise LightError("mirror는 fit과 함께 씁니다.", here)
        else:
            s = float(m["scale"])
            go = lambda p, s=s, m=m: p * s + m["at"]
        for at, q in unfold(d["marks"], path.parent, f"{here} {m['file']}:marks", deep + 1, colors={**names, **m["colors"]}):
            q = {**DOES[q["do"]], **q}
            for key in PLACES:
                if q.get(key):
                    q[key] = go(np.asarray(q[key], float)).tolist()
            q.update({key: q[key] * s for key in LONG if q.get(key) and (key != "spread" or q["do"] == "tuft")})          # 털의 spread는 길이가 아니라 비율이다
            if q.get("least"):
                q["least"] *= s * s
            if m["mirror"]:                                                     # 빛을 받는 쪽과 눕는 쪽도 뒤집는다
                q.update({key: -q[key] for key in ("side",) if key in q} | {key: [-q[key][0], q[key][1]] for key in ("lean", "sun") if key in q})
            if q.get("file"):
                raise LightError("다른 파일에서 부르는 손질에는 선 파일을 쓸 수 없습니다.", at)
            q = tinted(q, m["tint"])
            if "strength" in q:
                q["strength"] = q["strength"] * m["strength"]
            out.append((at, q))
    return out


def inked(file: str, layers: list, seen, base: Path) -> np.ndarray:
    """그림 파일의 선이 덮은 몫. 그림의 크기에 맞춘다."""
    from drawsmith.drawing import document
    from drawsmith.drawing.document import DrawingError
    from drawsmith.render import compose

    key = ("ink", file, tuple(layers))
    if key not in seen.made:
        try:
            doc = document.load(base / file)
            ink = compose.render_ink(doc, layers or None)
        except DrawingError as exc:
            raise ValueError(f"{file}: {exc.message}") from None
        except OSError:
            raise ValueError(f"파일이 없습니다: {base / file}") from None
        h, w = seen.size
        if abs(ink.shape[1] / ink.shape[0] / (w / h) - 1) > 0.01:
            raise ValueError(f"{file}의 종이({ink.shape[1]}x{ink.shape[0]})와 그림({w}x{h})의 가로세로 비율이 다릅니다")
        seen.made[key] = np.clip(resize(ink.astype("f4"), w, h, smooth=ink.shape[1] < w), 0, 1) if ink.shape != (h, w) else ink.astype("f4")
    return seen.made[key]


def broad(img: np.ndarray, first: np.ndarray, m: dict, at: dict, k: float, seen: Seen, base: Path) -> None:
    """그림 전체의 값을 보고 하는 손질: wash, lines, edge, trim. img를 그 자리에서 고친다. first = 밑그림(keep)."""
    if m["do"] == "lines":
        ink = inked(m["file"], m["layers"], seen, base)
        here = around(ink, 0)
        img[here] = lay(img[here], np.float32(m["color"]) / 255, ink[here] * m["strength"], m["outside"])
        return
    on = seen.part(m["part"]) if m["part"] else None
    face = ("trimmed", *([m["part"]] if isinstance(m["part"], str) else m["part"] or []))
    if m["do"] == "edge" and m["gaps"]:
        on = seen.made.get(face, on)                              # 선까지 메운 면의 둘레를 따라야 겹선이 안 생긴다
    if "shape" in at:
        shape = curve(np.concatenate([at["shape"], at["shape"][:1]])) if m.get("smooth") else at["shape"]
        within = cover(img.shape[:2], shape, m.get("soft", 0) * k)
        on = within if on is None else on if m["do"] == "edge" else on * within
    if on is None:
        raise ValueError("part나 shape가 있어야 합니다")
    here = around(on, 24 * k)
    on, old = on[here], img[here]
    if m["do"] == "trim":
        ink = inked(m["file"], m["layers"], seen, base)[here]
        gone = spilled(on, ink, m["reach"], k)[..., None]
        was, a = first[here], old[..., 3:] * (1 - gone) + first[here][..., 3:] * gone
        img[here] = np.concatenate([(old[..., :3] * old[..., 3:] * (1 - gone) + was[..., :3] * was[..., 3:] * gone) / np.maximum(a, 1e-4), a], -1)
        if m["fill"]:
            kept = np.clip(on - gone[..., 0], 0, 1)
            more = groove(kept, ink, m["fill"], k)
            img[here] = lay(img[here], near(img[here], kept > 0.95, (2.5, 6)), more, True)
            seen.made[face] = whole = np.zeros(img.shape[:2], "f4")
            whole[here] = np.clip(kept + more, 0, 1)
    elif m["do"] == "edge":
        mark = rim(on, m["width"], m["inward"], k)
        if "shape" in at:
            mark = mark * within[here]
        if m["beside"]:
            mark = mark * np.clip(wide(seen.part(m["beside"])[here], 6 * k) * 8 - 0.8, 0, 1)
        if m["gaps"]:
            dark = (old[..., :3].mean(-1) * old[..., 3] + 1 - old[..., 3] < 0.4).astype("f4")
            mark = mark * (1 - np.clip(blur(dark, 2 * k) * 6, 0, 1))
        img[here] = lay(old, np.float32(m["color"]) / 255, mark * m["strength"], m["outside"])
    else:
        if m["part"] and m["soft"]:
            on = blur(on, m["soft"] * k)
        if m["fresh"]:
            old = lay(old, np.ones(3, "f4"), on, True)
        grain, mark = seen.grain(m["grain"], m["seed"])[here], on
        if m["light"]:
            dark, bright = m["light"]
            if not dark < bright:
                raise ValueError("light는 [어두운 쪽, 밝은 쪽]입니다")
            t = np.clip((seen.light(m["even"])[here] + grain * 0.05 * m["flow"] - dark) / (bright - dark), 0, 1)
            much = 1 - t * t * (3 - 2 * t)
            mark = on * (scraps(much, on, m["least"], k) if m["least"] else much)
        img[here] = wash(old, m["color"], mark * m["strength"], grain, m["flow"], m["pool"], k)


def paste(img: np.ndarray, m: dict, k: float, base: Path) -> np.ndarray:
    """따로 크게 칠한 부분을 제자리에 놓는다. 가장자리는 soft만큼 풀어 밑그림과 잇는다."""
    try:
        new = Image.open(base / m["file"]).convert("RGBA")
    except OSError:
        raise ValueError(f"그림을 열 수 없습니다: {base / m['file']}") from None
    h, w = img.shape[:2]
    x0, y0, x1, y1 = (v * k for v in m["box"])
    a, b, c, d = max(round(x0), 0), max(round(y0), 0), min(round(x1), w), min(round(y1), h)
    if c <= a or d <= b:
        raise ValueError("그림 밖입니다")
    sx, sy = new.width / (x1 - x0), new.height / (y1 - y0)
    if abs(sx / sy - 1) > 0.02:
        raise ValueError("box와 붙일 그림의 가로세로 비율이 다릅니다")
    view = tuple(np.clip([(a - x0) * sx, (b - y0) * sy, (c - x0) * sx, (d - y0) * sy], 0, [new.width, new.height] * 2))
    got = np.asarray(new.resize((c - a, d - b), Image.Resampling.LANCZOS if sx > 1 else Image.Resampling.BICUBIC, view), "f4") / 255
    y, x = np.mgrid[b:d, a:c].astype("f4")
    soft = max(m["soft"] * k, 1e-3)
    edge = [np.where(on, 1e9, v) for v, on in ((x - a, a == 0), (c - 1 - x, c == w), (y - b, b == 0), (d - 1 - y, d == h))]          # 그림의 끝과 맞닿은 쪽은 풀지 않는다
    t = np.clip(np.minimum.reduce(edge) / soft, 0, 1)
    out = img.copy()
    out[b:d, a:c] = lay(img[b:d, a:c], got[..., :3], got[..., 3] * t * t * (3 - 2 * t) * m["strength"], True)
    return out


def again(img: np.ndarray, m: dict, at: dict, k: float, seen: Seen) -> np.ndarray:
    """이미 칠한 그림 위로 붓을 한 번 더 지나가게 한다. 새로 얹은 면이 둘레와 같은 붓자국으로 이어진다. way = 붓이 가는 쪽(없으면 그림의 밝기를 따른다)."""
    from . import brush
    h, w = img.shape[:2]
    on = np.ones((h, w), "f4")
    if m["part"]:
        on = on * seen.part(m["part"])
    if "shape" in at:
        on = on * cover((h, w), at["shape"], m["soft"] * k)
    a = np.ascontiguousarray(img[..., :3])
    u = w / 1000
    if m["way"]:
        way = np.broadcast_to(np.float32(m["way"]) / max(np.hypot(*m["way"]), 1e-6), (h, w, 2)).copy()
        y, x = np.mgrid[:h, :w].astype("f4") / u
        way[..., 1] += 0.14 * np.sin(x * 0.010 + y * 0.017)
    else:
        way = brush.along(blur(a @ np.float32([0.3, 0.59, 0.11]), 3 * u), np.zeros((h, w, 3), "f4") + np.float32([0, 0, 1]), 14 * u).astype("f4")
    room = (on > 0.02).astype("f4")
    done = brush.lay(a, a, way, room, m["layers"] or STROKES, m["seed"])
    return np.concatenate([a + (done - a) * (on * m["strength"])[..., None], img[..., 3:]], -1)


def modelled(img: np.ndarray, m: dict, k: float, seen: Seen) -> np.ndarray:
    """칠한 색 위에서 면을 쌓는 붓질 한 차례. 길이의 단위는 기준점에서 재고, 기준점이 없는 그림에는 look의 unit(적힌 크기의 화소)을 적는다."""
    from . import relief
    if lost := sorted(set(m["look"]) - set(relief.LOOK)):
        raise ValueError(f"모르는 look: {', '.join(lost)}")
    part, n, marks = seen.part(m["part"]), seen.normals(), seen.marks()
    u = m["look"].get("unit")
    if not u and (marks is None or len(marks) != 68):
        raise ValueError("기준점이 없는 그림에는 look에 unit을 적습니다")
    u = round(u * k if u else float(np.linalg.norm(marks[36:48].mean(0) - marks[8])) / 152, 3)       # 끝자리의 어긋남에 획의 수가 달라지지 않게 한다
    done = relief.draw(img[..., :3], part, n, m["look"], u, m["seed"], marks, seen.part(m["specks"]) if m["specks"] else None)
    return np.concatenate([img[..., :3] + (done - img[..., :3]) * m["strength"], img[..., 3:]], -1)


def lock(img: np.ndarray, path: np.ndarray, m: dict, k: float) -> np.ndarray:
    """올이 모인 다발 하나. 밑에 그늘을 깔고, 덩어리를 놓고, 짙은 올에서 밝은 올로 겹친다. 끝에서는 모이고 몇 올은 빠져나온다."""
    rng, size, wide_ = np.random.default_rng(m["seed"]), img.shape[:2], m["width"] * k
    tones = np.float32(m["color"]) / 255                                    # [짙은 색, 바탕, 밝은 색]
    along = np.gradient(path, axis=0)
    side = np.stack([-along[:, 1], along[:, 0]], 1) / np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-9)
    t = np.linspace(0, 1, len(path))
    half = np.interp(t, [0, m["root"] * 0.35, m["root"], 0.7, 1], [0.03, 0.55, 1, 0.75, 0.04]) * wide_ / 2
    body = lambda grow, move: np.concatenate([path + side * (half * grow)[:, None] + move, (path - side * (half * grow)[:, None])[::-1] + move])
    img = img.copy()
    img[..., :3] *= 1 - (cover(size, body(1.15, np.array([0.05, 0.12]) * wide_), 0.10 * wide_) * m["shade"] * m["strength"])[..., None] * np.float32([0.75, 0.95, 1])
    img = lay(img, tones[1], cover(size, body(0.92, 0), 0.6 * k) * m["strength"], False)
    n = int(m["strands"])
    for i in range(n):
        late, out = i / max(n - 1, 1), rng.random() < m["loose"]
        u, a, b = rng.uniform(-1, 1), rng.uniform(0, 0.45) * (0.3 + late), rng.uniform(0.72, 1.0)
        at = slice(int(a * (len(path) - 1)), max(int(b * (len(path) - 1)), int(a * (len(path) - 1)) + 4))
        line = path[at] + side[at] * (half[at] * u * (1 if not out else 1.25))[:, None]
        q = np.linspace(0, 1, len(line))
        line = line + side[at] * ((q ** 2 * rng.normal(0, 0.45 if out else 0.07) + np.sin(q * np.pi) * rng.normal(0, 0.05)) * wide_)[:, None]
        light = np.clip(late * 1.1 - 0.15 - 0.45 * abs(u + 0.2) + rng.normal(0, 0.16), 0, 1)
        color = tones[0] + (tones[1] - tones[0]) * min(light * 2, 1) + (tones[2] - tones[1]) * max(light * 2 - 1, 0)
        img = lay(img, color, cover(size, pressed(line, max(rng.uniform(0.03, 0.10) * wide_ ** 0.5 * k ** 0.5 * 2.2, 0.8), 0.4)) * m["strength"] * rng.uniform(0.45, 0.85), out)
    return img


def tuft(img: np.ndarray, path: np.ndarray, m: dict, k: float) -> np.ndarray:
    """한 뿌리에서 나와 끝에서 갈라지는 획 여럿. 길이와 굵기가 저마다 달라 끝이 고르게 잘리지 않는다."""
    rng, size, color = np.random.default_rng(m["seed"]), img.shape[:2], np.float32(m["color"]) / 255
    along = np.gradient(path, axis=0)
    side = np.stack([-along[:, 1], along[:, 0]], 1) / np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-9)
    t = np.linspace(0, 1, len(path))
    for i in range(int(m["count"])):
        u, end = (rng.uniform(-1, 1), rng.uniform(m["short"], 1)) if i else (0, 1)
        off = u * m["width"] * k * 0.35 + (u * t ** 1.7 + rng.uniform(-0.25, 0.25) * np.sin(t * np.pi)) * m["spread"] * k
        line = (path + side * off[:, None])[:max(int(len(path) * end), 4)]
        wide_ = m["width"] * k * (rng.uniform(0.12, 0.5) if i else 1)
        img = lay(img, color, cover(size, pressed(line, max(wide_, 0.8), rng.uniform(0.12, 0.4))) * m["strength"], True)
    return img


def clump(img: np.ndarray, path: np.ndarray, m: dict, k: float) -> np.ndarray:
    """붓으로 크게 놓는 다발 하나. 짙은 면, 바탕 면, 빛을 받는 좁은 면을 차례로 겹치고 끝을 가는 획으로 가른다."""
    half, tones, n = m["width"] * k / 2, m["color"], len(path)
    along = np.gradient(path, axis=0)
    side = np.stack([along[:, 1], -along[:, 0]], 1) / np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-9)
    t = np.linspace(0, 1, n)
    full = np.minimum(1, t / max(m["root"], 0.02)) ** 1.1 * np.minimum(1, (1 - t) / 0.75) ** 1.25
    for tone, wide_, a, b, off, soft, much in ((0, 1, 0, 1, 0, 0.05, 1), (1, 0.62, 0.1, 0.85, 0.5, 0.12, 0.75), (2, 0.2, 0.24, 0.66, 1, 0.1, m["lit"])):
        at = (t >= a) & (t <= b)
        r = half * wide_ * full[at] * (np.sin(np.pi * (t[at] - a) / (b - a)) ** 0.7 if tone else 1)
        mid = path[at] + side[at] * (half * m["side"] * off * full[at])[:, None]
        mark = cover(img.shape[:2], np.concatenate([mid + side[at] * r[:, None], (mid - side[at] * r[:, None])[::-1]]), soft * half)
        img = lay(img, np.float32(tones[tone]) / 255, mark * much * m["strength"], True)
    more = np.linspace(1, 2, max(n // 14, 2))[1:, None]
    tail = np.concatenate([path, path[-1] + (path[-1] - path[-max(n // 14, 2)]) * (more - 1)])
    ends = {"color": tones[0], "count": m["count"], "width": max(m["width"] * 0.1, 2), "spread": m["width"] * 0.575, "short": 0.35, "strength": 0.95 * m["strength"], "seed": m["seed"]}
    img = tuft(img, tail[int(n * 0.42):], ends, k)
    fine = {**ends, "color": tones[1], "count": max(m["count"] * 2 // 3, 1), "width": max(m["width"] * 0.03, 1.5), "spread": m["width"] * 0.45, "strength": 0.5 * m["strength"], "seed": m["seed"] + 50}
    return tuft(img, path[int(n * 0.12):max(int(n * 0.86), 5)], fine, k)


def fur(img: np.ndarray, path: np.ndarray, m: dict, k: float) -> np.ndarray:
    """띠를 따라 난 짧은 털. 고른 밑색을 덮고 짙은 털에서 밝은 털로 얹는다. 이웃한 털은 같은 쪽으로 뭉쳐 눕고, 둘레의 털은 바깥으로 벌어져 윤곽을 푼다."""
    from .features import Hand
    rng, wide_, tones = np.random.default_rng(m["seed"]), m["width"] * k, np.float32(m["color"])
    out = img.copy()
    hand, long = Hand(out[..., :3]), m["long"] * wide_
    hand.much = m["strength"]
    along = np.gradient(path, axis=0)
    side = np.stack([-along[:, 1], along[:, 0]], 1) / np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-9)
    run = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
    half = np.interp(np.linspace(0, 1, len(path)), [0, 0.06, 0.94, 1], [0.6, 1, 1, 0.6])[:, None] * wide_ / 2
    hand.fill(np.concatenate([path + side * half, (path - side * half)[::-1]]), tones[1] * 0.6 + tones[0] * 0.4, 1, 0.1 * long)
    lean, sun = np.array(m["lean"], float), np.array(m["sun"], float)
    sun = sun / max(np.hypot(*sun), 1e-6)
    n = int(np.clip(run * wide_ / (0.15 * long) ** 2 * 0.55 * m["full"], 40, 20000))
    tufts = rng.normal(0, 1, (max(int(run / (0.37 * long)), 2) + 2, 5, 3))                      # 뭉치마다 [휘는 각, 길이, 밝기]
    for i in range(n):
        late, at, u = i / n, rng.random(), rng.uniform(-1, 1)
        j = int(at * (len(path) - 1))
        g = tufts[int(at * (len(tufts) - 1)), int((u + 1) * 2.49)] * m["clump"]
        d = lean / max(np.hypot(*lean), 1e-6) + side[j] * u * abs(u) * m["spread"]
        a = np.arctan2(d[1], d[0]) + 0.45 * g[0] + rng.normal(0, 0.16)
        size = long * np.clip(1 + 0.22 * g[1] + rng.normal(0, 0.15), 0.4, 1.6) * (0.75 + 0.35 * abs(u))
        go, bend = np.array([np.cos(a), np.sin(a)]) * size, np.array([-np.sin(a), np.cos(a)]) * size * (0.12 * g[0] + rng.normal(0, 0.06))
        root = path[j] + side[j] * half[j] * u * 0.86 - go * 0.35
        lit = np.clip(0.42 + 0.42 * u * float(side[j] @ sun) + 0.16 * g[2] + 0.35 * (late - 0.55) + rng.normal(0, 0.10), 0, 1)
        color = tones[0] + (tones[1] - tones[0]) * min(lit * 2, 1) + (tones[2] - tones[1]) * max(lit * 2 - 1, 0)
        hand.fill(pressed(curve([root, root + go * 0.5 + bend, root + go], 0.7 * max(k, 0.5)), max(long * rng.uniform(0.045, 0.105), 0.9), 0.3), color, rng.uniform(0.5, 0.9), 0.35, lit=False)
    return out


def one(img: np.ndarray, m: dict, at: dict, k: float) -> np.ndarray:
    """손질 하나. at = 화소로 바꾼 자리들, k = 적힌 크기에 견준 배수."""
    size, ready = img.shape[:2], img[..., 3] > 0.9
    if m["do"] == "push":
        return push(img, curve(at["from"]), curve(at["to"]), m["reach"] * k)
    if m["do"] == "lock":
        return lock(img, curve(at["path"]), m, k)
    if m["do"] == "clump":
        return clump(img, curve(at["path"]), m, k)
    if m["do"] == "tuft":
        return tuft(img, curve(at["path"]), m, k)
    if m["do"] == "fur":
        return fur(img, curve(at["path"]), m, k)
    if m["do"] == "heal":
        mark = blur(stroke(size, curve(at["path"]), m["width"] * k, 0), 1.2 * k)
        return lay(img, near(img, (mark < 0.02) & ready), np.clip(mark * 2, 0, 1) * m["strength"], False)
    if m["do"] == "pen":
        return lay(img, np.float32(m["color"]) / 255, cover(size, pressed(curve(at["path"]), max(m["width"] * k, 0.8), m["root"])) * m["strength"], m["outside"])
    if m["do"] == "line":
        mark = stroke(size, curve(at["path"]), max(m["width"] * k, 0.8), m["ends"])
        color = blur(img[..., :3], 1.5 * k) * np.float32(m["ink"]) / 255 if m["color"] == "near" else np.float32(m["color"]) / 255
    else:
        shape = curve(np.concatenate([at["shape"], at["shape"][:1]])) if m["smooth"] else at["shape"]
        mark = cover(size, shape, m["soft"] * k)
        if "fade" in at:
            mark = mark * thinning(size, at["fade"])
        if m["color"] == "near":
            away = cover(size, at["source"]) > 0.9 if "source" in at else (blur(mark, m["avoid"] * k / 2) if m["avoid"] else mark) < 0.02
            color = near(img, away & ready)
        elif m["color"] == "under":
            color = np.minimum(img[..., :3] * np.float32(m["ink"]) / 255, 1)
        else:
            color = np.float32(m["color"]) / 255
    return lay(img, color, mark * m["strength"], m["outside"])


def touch(img: np.ndarray, d: dict, cells: str | None = None, base: Path = Path()) -> np.ndarray:
    """img = 0~1의 빨강·초록·파랑·덮임. 적힌 차례대로 손질한 그림을 준다. cells = paint --save-cells로 남긴 파일, base = 손질 파일이 있는 폴더."""
    h, w = img.shape[:2]
    if abs(w / h / (d["size"][0] / d["size"][1]) - 1) > 0.01:
        raise LightError(f"그림({w}x{h})과 가로세로 비율이 다릅니다.", "size")
    k, img = w / d["size"][0], img.astype("f4")
    first, seen = img.copy(), Seen(cells, (h, w), k, d.get("even", 0))
    def spots():
        return np.asarray(seen.spots()[0]["marks"], float) * d["size"]

    for where, given in unfold(d["marks"], base, spots=spots, colors=d.get("colors")):
        m = {**DOES[given["do"]], **given}
        if m["do"] == "keep":
            first = img.copy()
            continue
        try:
            at = {key: np.asarray(m[key], float) * k + (k - 1) / 2 for key in PLACES if m.get(key)}
            if m["do"] == "paste":
                img = paste(img, m, k, base)
                continue
            if m["do"] == "brush":
                img = again(img, m, at, k, seen)
                continue
            if m["do"] == "features":
                from . import features
                at_, on, skin = seen.spots()
                img = features.draw(img, at_, on, m["look"], m["seed"], skin)
                continue
            if m["do"] == "relief":
                img = modelled(img, m, k, seen)
                continue
            if m["do"] in BROAD:
                broad(img, first, m, at, k, seen, base)
                continue
            every = np.concatenate(list(at.values()))
            room = (90 + 3 * m.get("soft", 0)) * k                                                 # 무르게 번지는 자리까지
            x0, y0 = np.clip(np.floor(every.min(0) - room).astype(int), 0, [w, h])           # 손질할 자리의 둘레만 셈한다
            x1, y1 = np.clip(np.ceil(every.max(0) + room).astype(int), 0, [w, h])
            if x1 <= x0 or y1 <= y0:
                raise ValueError("그림 밖입니다")
            img[y0:y1, x0:x1] = one(img[y0:y1, x0:x1], m, {key: v - [x0, y0] for key, v in at.items()}, k)
        except (ValueError, IndexError, TypeError, np.linalg.LinAlgError) as exc:
            raise LightError(f"자리나 값이 맞지 않습니다 ({exc})", where) from None
    return np.clip(img, 0, 1)


def run(source: str | None, marks: str, out: str, cells: str | None = None, scale: float = 1.0) -> dict:
    d = load(marks)
    if source is None:
        if len(d.get("paper", [])) != 3:
            raise LightError("밑그림을 주지 않으면 종이의 색 [빨강, 초록, 파랑]이 있어야 합니다.", "paper")
        picture = Image.new("RGB", (round(d["size"][0] * scale), round(d["size"][1] * scale)), tuple(d["paper"]))
    else:
        picture = Image.open(source)
    clear = "A" in picture.getbands()
    img = touch(np.asarray(picture.convert("RGBA"), "f4") / 255, d, cells, Path(marks).parent)
    if clear and not out.lower().endswith(".png"):
        raise LightError("비치는 자리가 있는 그림은 .png로 남겨야 합니다.", out)
    Image.fromarray(np.uint8(img * 255 + 0.5)[..., :4 if clear else 3].copy()).save(out)
    return {"size": [img.shape[1], img.shape[0]], "marks": len(d["marks"]), "warnings": []}
