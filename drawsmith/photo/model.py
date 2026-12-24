"""맞출 모델: 점과 면, 바꿀 수 있는 것(카메라, 모양 섞기, 손잡이, 자유로운 휨) (ARCHITECTURE.md D-33).

모델이 무엇인지는 모른다. 어느 점이 어느 부위인지와 어디를 축으로 도는지는 모델 파일과 계획 파일이 적는다.
"""
from __future__ import annotations

import json
from fnmatch import fnmatchcase
from pathlib import Path

import numpy as np

from drawsmith.geometry.camera import Camera

from .files import PhotoError, known

KINDS = {"turn": "도", "slide": "모델 단위", "grow": "비율에서 1을 뺀 값"}
VIEW = {"yaw": 0.0, "pitch": 0.0, "roll": 0.0, "scale": 1.0, "x": 0.0, "y": 0.0, "distance": 0.0}
"""카메라의 처음 값. scale은 모델 단위당 화소, x·y는 pivot이 놓이는 화소, distance 0은 원근 없음."""


def swing(p: np.ndarray, axis, deg: np.ndarray) -> np.ndarray:
    """점마다 제 각도(도)만큼 축 둘레로 돌린다."""
    k, a = np.asarray(axis, float) / np.linalg.norm(axis), np.radians(deg)[:, None]
    return p * np.cos(a) + np.cross(k, p) * np.sin(a) + k * (p @ k)[:, None] * (1 - np.cos(a))



class Model:
    def __init__(self, path, handles: dict | None = None, pivot=None):
        d = self._load(path)
        self.points, self.faces = d["points"], d["faces"]
        n = len(self.points)
        self.shapes = d.get("shapes", np.zeros((0, n, 3)))
        self.shape_names = [str(s) for s in d.get("shape_names", range(len(self.shapes)))]
        self.weights = d.get("weights", np.zeros((n, 0)))
        self.weight_names = [str(s) for s in d.get("weight_names", range(self.weights.shape[1]))]
        if self.shapes.shape[1:] != (n, 3) or len(self.shape_names) != len(self.shapes) or self.weights.shape != (n, len(self.weight_names)):
            raise PhotoError("shapes는 (갯수, 점, 3), weights는 (점, 갯수)이고 이름 수가 같아야 합니다.", str(path))
        if self.faces.min() < 0 or self.faces.max() >= n:
            raise PhotoError("faces가 없는 점을 가리킵니다.", str(path))
        self.span = float(np.linalg.norm(np.ptp(self.points, axis=0)))
        self.pivot = np.asarray(self.points.mean(0) if pivot is None else pivot, float)
        self.handles = handles or {}
        for name, h in self.handles.items():
            known(h, {"kind", "at", "axis", "weight"}, f"handles.{name}")
            if h.get("kind") not in KINDS or len(h.get("at", [0, 0, 0])) != 3 or (h["kind"] != "grow" and np.linalg.norm(h.get("axis", 0)) < 1e-9):
                raise PhotoError(f"kind는 {', '.join(KINDS)} 가운데 하나이고 axis와 at은 값 셋이어야 합니다.", f"handles.{name}")
            self.weight(h.get("weight"), f"handles.{name}")

    @staticmethod
    def _load(path) -> dict:
        if Path(path).suffix.lower() == ".npz":
            with np.load(path, allow_pickle=False) as z:
                d = {k: z[k] for k in z.files}
        else:
            d = json.loads(Path(path).read_text(encoding="utf-8"))
        d["points"] = d.get("points", d.get("vertices"))
        if d["points"] is None or d.get("faces") is None:
            raise PhotoError("points와 faces가 있어야 합니다.", str(path))
        if not isinstance(d["faces"], np.ndarray):
            d["faces"] = [[f[0], f[i], f[i + 1]] for f in d["faces"] for i in range(1, len(f) - 1)]
        d["points"], d["faces"] = np.asarray(d["points"], float), np.asarray(d["faces"], int)
        return d

    def weight(self, name: str | None, where: str = "weight") -> np.ndarray:
        if name is None:
            return np.ones(len(self.points))
        if name not in self.weight_names:
            raise PhotoError(f"모델에 없는 무게입니다: {name}", where)
        return self.weights[:, self.weight_names.index(name)]

    def named(self, patterns, where: str) -> list[int]:
        """이름 무늬(`*` 가능)에 맞는 모양 번호."""
        out = [i for i, s in enumerate(self.shape_names) if any(fnmatchcase(s, p) for p in patterns)]
        if not out:
            raise PhotoError(f"맞는 모양이 없습니다: {patterns}", where)
        return out


class State:
    """모델의 지금 값. 사본을 만들어 값을 바꿔 가며 견준다."""

    def __init__(self, model: Model, view: dict | None = None):
        self.m = model
        self.view = {**VIEW, **(view or {})}
        self.hold = {k: 0.0 for k in model.handles}
        self.mix = np.zeros(len(model.shapes))
        self.bend = np.zeros_like(model.points)

    def copy(self) -> "State":
        s = object.__new__(State)
        s.m, s.view, s.hold, s.mix, s.bend = self.m, dict(self.view), dict(self.hold), self.mix.copy(), self.bend
        return s

    def rest(self, ids=slice(None)) -> np.ndarray:
        """손잡이를 돌리기 전의 점."""
        on = np.nonzero(self.mix)[0]
        return self.m.points[ids] + self.bend[ids] + (np.tensordot(self.mix[on], self.m.shapes[on][:, ids], 1) if len(on) else 0)

    def posed(self, ids=slice(None), nudge=None) -> np.ndarray:
        """손잡이를 적힌 차례로 움직인 점. 끝마디를 먼저 적으면 뒤의 것이 통째로 데려간다."""
        p = self.rest(ids)
        p = p if nudge is None else p + nudge
        for name, h in self.m.handles.items():
            v = self.hold[name]
            if v == 0:
                continue
            w, at = self.m.weight(h.get("weight"))[ids], np.asarray(h.get("at", [0, 0, 0]), float)
            if h["kind"] == "slide":
                p = p + (w * v)[:, None] * np.asarray(h["axis"], float)
            elif h["kind"] == "grow":
                p = at + (p - at) * (1 + w * v)[:, None]
            else:
                on = np.nonzero(w)[0]
                p = p.copy()
                p[on] = swing(p[on] - at, h["axis"], w[on] * v) + at
        return p

    def pixels(self, p: np.ndarray) -> np.ndarray:
        """점 → (x, y, 깊이). 깊이는 클수록 멀고 모델 단위다."""
        v = self.view
        cam = Camera(yaw=v["yaw"], pitch=v["pitch"], target=tuple(self.m.pivot))
        uv, z = cam.project(p)
        r = np.radians(v["roll"])                          # +면 그림에서 시계 방향으로 기운다
        x, y = uv[:, 0] * np.cos(r) + uv[:, 1] * np.sin(r), uv[:, 1] * np.cos(r) - uv[:, 0] * np.sin(r)
        k = v["scale"] * (1 if v["distance"] <= 0 else v["distance"] / np.maximum(v["distance"] + z, 1e-3 * v["distance"]))
        return np.stack([v["x"] + x * k, v["y"] - y * k, z], 1)

    def dump(self) -> dict:
        return {"camera": {k: round(float(x), 5) for k, x in self.view.items()}, "handles": {k: round(float(x), 5) for k, x in self.hold.items()},
                "shapes": {n: round(float(x), 5) for n, x in zip(self.m.shape_names, self.mix) if x}}
