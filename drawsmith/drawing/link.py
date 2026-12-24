"""획의 구간을 이어 윤곽마다 한 획으로 다시 긋기 (ARCHITECTURE.md D-44).

뽑은 획의 흠을 지우고 짧은 획으로 때우면 때운 자리마다 턱과 겹선이 남는다. 그래서 쓸 구간만 골라 모서리째 한 획으로 잇는다.
구간은 셋이다: 있던 획의 한 도막, 부분과 부분이 갈리는 경계의 한 도막, 손으로 적은 점.
"""
from __future__ import annotations

import heapq
import json
from pathlib import Path

import numpy as np

from .document import DrawingError
from .tidy import length, resample, smooth

FORMAT = "drawsmith.link/1"
LINE = {"id": None, "path": None, "width": None, "taper": [0, 0], "soft": None, "layer": None}
TOP = {"format": None, "scale": 1.0, "layer": "line", "soft": 3.0, "meet": 3.0, "keep": [], "lines": None}
"""scale = 적힌 자리와 길이에 곱해 그림의 화소로 바꾼다, soft = 이음매를 펴는 폭, meet = 끝이 이만큼 가까운 선이 있으면 그 한가운데에 붙인다,
keep = 그대로 둘 획의 ID나 접두어. taper가 0인 끝만 다른 선에 붙는다. 가늘게 빼는 끝은 허공에서 끝나는 끝이다."""
STEP = 2.0                                       # 이은 획을 이 간격으로 찍는다(화소)
NONE = "none"                                    # between에서 아무 부분도 없는 바탕


def load(path) -> dict:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DrawingError(f"잇기 파일을 읽을 수 없습니다: {exc}", str(path)) from exc
    if not isinstance(d, dict) or d.get("format") != FORMAT:
        raise DrawingError(f"{FORMAT} 파일이 아닙니다", "format")
    d = known(d, TOP, "")
    if not isinstance(d["lines"], list) or not d["lines"]:
        raise DrawingError("이을 선이 없습니다", "lines")
    d["lines"] = [known(x, LINE, f"lines[{i}]") for i, x in enumerate(d["lines"])]
    ids = [x["id"] for x in d["lines"]]
    for i, x in enumerate(d["lines"]):
        if not isinstance(x["id"], str) or not x["id"] or ids.count(x["id"]) > 1:
            raise DrawingError("선마다 서로 다른 id가 있어야 합니다", f"lines[{i}].id")
        if not isinstance(x["path"], list) or not x["path"]:
            raise DrawingError("path에 구간이 하나는 있어야 합니다", f"lines[{i}].path")
    return d


def known(d: dict, form: dict, where: str) -> dict:
    if not isinstance(d, dict):
        raise DrawingError("객체여야 합니다", where)
    if lost := sorted(set(d) - set(form)):
        raise DrawingError(f"모르는 항목: {', '.join(lost)}", where)
    return {**form, **d}


def between(p: np.ndarray, start, end) -> np.ndarray:
    """획에서 start에 가장 가까운 점부터 end에 가장 가까운 점까지. 거꾸로 적으면 거꾸로 준다."""
    near = lambda q, other: other if q is None else int(((p - q) ** 2).sum(1).argmin())
    a, b = near(start, 0), near(end, len(p) - 1)
    return p[a:b + 1] if a <= b else p[b:a + 1][::-1]


class Border:
    """칠할 값(paint --save-cells)에서 부분과 부분이 갈리는 자리를 읽는다."""

    def __init__(self, path, canvas: tuple[float, float]):
        with np.load(path, allow_pickle=False) as z:
            self.names, share = [str(x) for x in z["names"]], z["shares"].astype("i2")
        bare = 255 - share.sum(-1, keepdims=True)
        self.which = np.concatenate([share, bare], -1).argmax(-1)
        self.names.append(NONE)
        self.k = np.array([canvas[0] / share.shape[1], canvas[1] / share.shape[0]])

    def mask(self, parts) -> np.ndarray:
        parts = [parts] if isinstance(parts, str) else list(parts)
        if lost := sorted(set(parts) - set(self.names)):
            raise ValueError(f"없는 부분: {', '.join(lost)} (있는 부분: {', '.join(self.names)})")
        return np.isin(self.which, [self.names.index(x) for x in parts])

    def line(self, pair, start, end) -> np.ndarray:
        """앞 부분과 뒤 부분이 맞닿은 자리를 start에서 end까지 따라간다."""
        a, b = self.mask(pair[0]), self.mask(pair[1])
        on = np.zeros_like(a)                                       # 맞닿은 앞쪽 칸
        side = np.zeros(a.shape + (2,), "f4")                       # 경계는 두 칸의 사이에 있다
        for axis in (0, 1):
            for way in (1, -1):
                put, get = [slice(None)] * 2, [slice(None)] * 2
                put[axis], get[axis] = (slice(None, -1), slice(1, None)) if way == 1 else (slice(1, None), slice(None, -1))
                hit = a[tuple(put)] & b[tuple(get)]
                on[tuple(put)] |= hit
                side[tuple(put) + (1 - axis,)] += hit * way * 0.5
        y, x = np.nonzero(on)
        if not len(x):
            raise ValueError(f"{pair[0]}와 {pair[1]}가 맞닿은 자리가 없습니다")
        at = (np.stack([x, y], 1) + 0.5) * self.k
        first, last = (tuple(np.array([y, x])[:, ((at - q) ** 2).sum(1).argmin()]) for q in (start, end))
        steps = [(i, j, i * i + j * j) for i in range(-3, 4) for j in range(-3, 4) if i or j]
        cost, come, wait, done = {first: 0}, {first: None}, [(0, first)], set()
        while wait and last not in done:                            # 값이 거리의 제곱이라 붙은 칸을 밟고, 끊긴 두세 칸만 건너뛴다
            _, now = heapq.heappop(wait)
            if now in done:
                continue
            done.add(now)
            for i, j, far in steps:
                to = (now[0] + i, now[1] + j)
                if 0 <= to[0] < on.shape[0] and 0 <= to[1] < on.shape[1] and on[to] and cost[now] + far < cost.get(to, np.inf):
                    cost[to], come[to] = cost[now] + far, now
                    heapq.heappush(wait, (cost[to], to))
        if last not in come:
            raise ValueError("start에서 end까지 경계가 이어지지 않습니다")
        way, now = [], last
        while now is not None:
            way.append(now)
            now = come[now]
        way = np.array(way[::-1])
        p = (way[:, ::-1] + 0.5 + side[way[:, 0], way[:, 1]]) * self.k
        return smooth(p, 4) if len(p) > 6 else p


def section(s, strokes: dict, border, k: float, where: str) -> np.ndarray:
    if isinstance(s, dict):
        s = known(s, {"from": None, "between": None, "start": None, "end": None}, where)
        start, end = (None if q is None else np.asarray(q, float) * k for q in (s["start"], s["end"]))
        if (s["from"] is None) == (s["between"] is None):
            raise DrawingError("from과 between 가운데 하나를 적으십시오", where)
        if s["from"] is not None:
            if s["from"] not in strokes:
                raise DrawingError(f"없는 획: {s['from']}", where)
            return between(np.asarray(strokes[s["from"]]["points"], float), start, end)
        if border is None:
            raise DrawingError("between에는 --cells가 있어야 합니다", where)
        if start is None or end is None or len(s["between"]) != 2:
            raise DrawingError("between에는 두 부분과 start, end가 있어야 합니다", where)
        return border.line(s["between"], start, end)
    p = np.asarray(s, float)
    if p.ndim != 2 or p.shape[1] != 2:
        raise DrawingError("점은 [[x, y], ...]입니다", where)
    return p * k


def one(parts: list, soft: float) -> np.ndarray:
    """구간들을 이어 이음매와 모서리를 soft만큼만 편다. 양 끝은 제자리에 남는다."""
    p = np.concatenate([resample(q, 4 * STEP) if len(q) > 2 else q for q in parts])
    p = p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-6]]
    if len(p) < 2:
        raise ValueError("점이 둘은 있어야 합니다")
    return smooth(resample(p, STEP), soft / STEP)


def onto(q: np.ndarray, p: np.ndarray) -> np.ndarray:
    """꺾은선 p 위에서 점 q에 가장 가까운 자리."""
    a, d = p[:-1], np.diff(p, axis=0)
    t = np.clip(((q - a) * d).sum(1) / np.maximum((d ** 2).sum(1), 1e-9), 0, 1)
    c = a + d * t[:, None]
    return c[((c - q) ** 2).sum(1).argmin()]


def meet(lines: dict, tapers: dict, others: list, reach: float) -> list[str]:
    """가늘게 빼지 않는 끝을 가까운 선의 한가운데에 붙인다. 붙을 선이 없는 끝의 이름을 준다."""
    loose = []
    for name, p in lines.items():
        for end, taper in zip((0, -1), tapers[name]):
            if taper:
                continue
            spots = [onto(p[end], q) for q in [*(q for n, q in lines.items() if n != name), *others] if len(q) > 1]
            far = [float(np.linalg.norm(s - p[end])) for s in spots]
            if not far or min(far) > reach:
                loose.append(f"{name} {'처음' if end == 0 else '끝'}")
                continue
            run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
            run = run if end == 0 else run[-1] - run
            p += (spots[int(np.argmin(far))] - p[end]) * np.exp(-(run / (3 * reach)) ** 2)[:, None]
    return loose


def link(doc: dict, d: dict, cells=None) -> tuple[list[dict], dict]:
    """새 획 목록과 보고. keep에 없는 옛 획은 남기지 않는다."""
    k, strokes = float(d["scale"]), {s["id"]: s for s in doc["strokes"]}
    border = Border(cells, (doc["canvas"]["width"], doc["canvas"]["height"])) if cells else None
    kept = [s for s in doc["strokes"] if any(s["id"] == x or s["id"].startswith(x.rstrip("/") + "/") for x in d["keep"])]
    lines, tapers, widths = {}, {}, {}
    for i, x in enumerate(d["lines"]):
        where = f"lines[{i}].path"
        try:
            parts = [section(s, strokes, border, k, f"{where}[{j}]") for j, s in enumerate(x["path"])]
            lines[x["id"]] = one(parts, float(d["soft"] if x["soft"] is None else x["soft"]) * k)
        except ValueError as exc:
            raise DrawingError(str(exc), where) from exc
        used = [np.median(strokes[s["from"]]["width"]) for s in x["path"] if isinstance(s, dict) and s.get("from")]
        if x["width"] is None and not used:
            raise DrawingError("있던 획을 쓰지 않는 선에는 width가 있어야 합니다", f"lines[{i}].width")
        widths[x["id"]] = float(np.median(used)) if x["width"] is None else x["width"] * k
        tapers[x["id"]] = [float(t) for t in x["taper"]]
    loose = meet(lines, tapers, [np.asarray(s["points"], float) for s in kept], d["meet"] * k)
    if clash := sorted(set(lines) & {s["id"] for s in kept}):
        raise DrawingError(f"그대로 둘 획과 id가 같습니다: {', '.join(clash)}", "lines")
    out = []
    for x in d["lines"]:
        p = lines[x["id"]]
        out.append({"id": x["id"], "layer": x["layer"] or d["layer"], "points": p.round(2).tolist(), "width": [round(widths[x["id"]], 2)] * len(p), "alpha": [1.0] * len(p),
                    "brush": {"taper": tapers[x["id"]], "jitter": 0.0}, "source": {"note": "link"}})
    out = [dict(s) for s in kept] + out
    for i, s in enumerate(out):
        s["order"] = i
    return out, {"lines": len(lines), "kept": len(kept), "dropped": len(strokes) - len(kept), "loose": loose, "longest": round(max(map(length, lines.values())), 1)}
