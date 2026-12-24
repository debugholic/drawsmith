"""칠한 그림 위에 덧그리기 (ARCHITECTURE.md D-35).

모델을 고치지 않고 그림에서 바로 고치는 단계다. 고칠 것은 파일에 차례대로 적으므로, 밑그림을 다시 뽑아도 같은 손질을 그대로 얹는다.

    {"format": "drawsmith.touch/1", "size": [900, 1200],
     "marks": [{"do": "push", "from": [[x, y], ...], "to": [[x, y], ...], "reach": 22},
               {"do": "heal", "path": [[x, y], ...], "width": 10},
               {"do": "fill", "shape": [[x, y], ...], "color": "near"},
               {"do": "line", "path": [[x, y], ...], "width": 3, "color": [80, 60, 70]}]}

자리와 굵기는 size에 적은 크기의 화소다. 그림이 그보다 크거나 작으면 함께 늘고 준다.
push = 바깥선을 다른 길로 옮긴다(둘레가 함께 따라온다). heal = 군선을 지우고 둘레 색으로 메운다. fill = 면을 칠한다. line = 한 획을 긋는다.
색은 [빨강, 초록, 파랑]이거나 "near"(칠할 자리 바깥의 색을 끌어온다)다. line의 near는 그 자리 색을 ink만큼 짙게 한 것이다.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .engine import LightError
from .image import blur, read, wide

FORMAT = "drawsmith.touch/1"
SHARED = {"do", "note"}
DOES = {"push": {"from": None, "to": None, "reach": 22}, "heal": {"path": None, "width": None, "strength": 1},
        "fill": {"shape": None, "color": "near", "strength": 1, "soft": 0, "smooth": False, "outside": False, "avoid": 0, "source": []},
        "line": {"path": None, "width": None, "color": "near", "ink": [92, 62, 74], "strength": 1, "ends": 0.1, "outside": False}}
"""할 일마다의 항목과 기본값(None이면 꼭 적는다). reach = 함께 움직이는 둘레, soft = 가장자리의 무름, smooth = 꼭짓점을 둥글게 잇는가, outside = 그림이 없던 자리에도 칠하는가,
avoid = near의 색을 떠 올 때 칠할 자리에서 이만큼 떨어진다(그은 선의 색이 묻지 않게), source = near의 색을 떠 올 면(적지 않으면 칠할 자리의 둘레), ends = 획의 양 끝이 가늘어지는 몫(0~0.5)."""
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
        if lost := [k for k, v in rest.items() if v is None and k not in m]:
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


def one(img: np.ndarray, m: dict, at: dict, k: float) -> np.ndarray:
    """손질 하나. at = 화소로 바꾼 자리들, k = 적힌 크기에 견준 배수."""
    size, ready = img.shape[:2], img[..., 3] > 0.9
    if m["do"] == "push":
        return push(img, curve(at["from"]), curve(at["to"]), m["reach"] * k)
    if m["do"] == "heal":
        mark = blur(stroke(size, curve(at["path"]), m["width"] * k, 0), 1.2 * k)
        return lay(img, near(img, (mark < 0.02) & ready), np.clip(mark * 2, 0, 1) * m["strength"], False)
    if m["do"] == "line":
        mark = stroke(size, curve(at["path"]), max(m["width"] * k, 0.8), m["ends"])
        color = blur(img[..., :3], 1.5 * k) * np.float32(m["ink"]) / 255 if m["color"] == "near" else np.float32(m["color"]) / 255
    else:
        shape = curve(np.concatenate([at["shape"], at["shape"][:1]])) if m["smooth"] else at["shape"]
        mark = cover(size, shape, m["soft"] * k)
        if m["color"] == "near":
            away = cover(size, at["source"]) > 0.9 if "source" in at else (blur(mark, m["avoid"] * k / 2) if m["avoid"] else mark) < 0.02
            color = near(img, away & ready)
        else:
            color = np.float32(m["color"]) / 255
    return lay(img, color, mark * m["strength"], m["outside"])


def touch(img: np.ndarray, d: dict) -> np.ndarray:
    """img = 0~1의 빨강·초록·파랑·덮임. 적힌 차례대로 손질한 그림을 준다."""
    h, w = img.shape[:2]
    if abs(w / h / (d["size"][0] / d["size"][1]) - 1) > 0.01:
        raise LightError(f"그림({w}x{h})과 가로세로 비율이 다릅니다.", "size")
    k, img = w / d["size"][0], img.astype("f4")
    for i, given in enumerate(d["marks"]):
        m = {**DOES[given["do"]], **given}
        try:
            at = {key: np.asarray(m[key], float) * k + (k - 1) / 2 for key in ("from", "to", "path", "shape", "source") if m.get(key)}
            every = np.concatenate(list(at.values()))
            x0, y0 = np.clip(np.floor(every.min(0) - 90 * k).astype(int), 0, [w, h])           # 손질할 자리의 둘레만 셈한다
            x1, y1 = np.clip(np.ceil(every.max(0) + 90 * k).astype(int), 0, [w, h])
            if x1 <= x0 or y1 <= y0:
                raise ValueError("그림 밖입니다")
            img[y0:y1, x0:x1] = one(img[y0:y1, x0:x1], m, {key: v - [x0, y0] for key, v in at.items()}, k)
        except (ValueError, IndexError, TypeError, np.linalg.LinAlgError) as exc:
            raise LightError(f"자리나 값이 맞지 않습니다 ({exc})", f"marks[{i}]") from None
    return np.clip(img, 0, 1)


def run(source: str, marks: str, out: str) -> dict:
    d = load(marks)
    picture = Image.open(source)
    clear = "A" in picture.getbands()
    img = touch(np.asarray(picture.convert("RGBA"), "f4") / 255, d)
    if clear and not out.lower().endswith(".png"):
        raise LightError("비치는 자리가 있는 그림은 .png로 남겨야 합니다.", out)
    Image.fromarray(np.uint8(img * 255 + 0.5)[..., :4 if clear else 3].copy()).save(out)
    return {"size": [img.shape[1], img.shape[0]], "marks": len(d["marks"]), "warnings": []}
