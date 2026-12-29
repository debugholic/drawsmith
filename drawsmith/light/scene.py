"""장면 파일(`drawsmith.scene/1`)을 읽어 빛 엔진에 넘긴다 (ARCHITECTURE.md D-27).

    {"format": "drawsmith.scene/1", "size": [900, 1200],
     "camera": {"at": [0.4, -3.2, 1.4], "look": [0, 0, 1.1], "view": 34},
     "sky": {"sun": [12, 250], "haze": 0.8, "gain": 17},
     "things": [{"use": "ground", "material": "concrete", "area": [-20, 20, -20, 20]},
                {"use": "mesh", "file": "mesh.json", "skin": "tan", "cover": ["pelvis.*", "upperleg*"]}],
     "photo": {"gain": 0.5}, "times": {"sunset": {"sky": {"sun": [4, 250]}}}}

장면 좌표는 x 오른쪽(동), y 뒤(북), z 위이고 단위는 m이다. 몸의 앞은 -y를 본다.
"""
from __future__ import annotations

import fnmatch
import json
import math
from pathlib import Path

import numpy as np

from drawsmith.geometry.camera import Camera

from . import body, building, facade, image, object as thing, shape, skin, sky, town, tree, press, warp, weld
from .engine import KINDS, MAT, Light, LightError
from .surface import MATERIALS

FORMAT = "drawsmith.scene/1"
KEYS = {"format", "title", "size", "camera", "sky", "things", "materials", "photo", "drawing", "rays", "bounces", "calm", "night", "times", "warp", "lights", "clear", "press", "cut", "weld"}
THINGS = {"boxes": {"material", "items"}, "ground": {"material", "area"},
          "mesh": {"file", "unit", "at", "turn", "seed", "skin", "cover", "marks", "eyes", "iris", "gaze", "squint", "hair", "locks", "flesh", "smooth", "material", "cloth", "frame", "posed"},
          "building": {"kind", "at", "turn"}, "tree": {"seed", "height", "spread", "leaves", "at", "turn"}, "car": {"color", "at", "turn"}, "lamps": {"items"},
          "town": {"seed"}, "garment": {"file", "body", "skin", "between", "seed", "at", "turn"}, "object": {"file", "at", "turn"}}
WARPED = {"mesh", "garment", "object"}         # 장면의 warp를 따라 휘는 것. 항목에 "warp": false를 적으면 그대로 둔다
CAMERA = {"at", "look", "view", "roll", "lens", "focus", "mesh"}
SKY = {"sun", "haze", "gain", "even", "studio", "back"}
PANEL = {"from", "wide", "color", "power", "soft", "note"}
PHOTO = {"curve": [[0.3945, -0.942], [0.4685, -0.942], [0.5489, -0.942]], "balance": [0, 0, 0], "grade": 1.28, "soft": 0.45, "grain": 2.0,
         "far": 9000, "key": 0.5, "gain": None, "clouds": 0, "cloud_sun": [2.5, 2.42, 2.3], "cloud_shade": [0.7, 0.76, 0.88],
         "comb": 0, "strand": 0.25, "deep": 1.3}
"""사진 마무리의 기본값. curve = 빨강·초록·파랑마다 (밝기, 굽음), far = 공기 때문에 흐려지는 거리(m), gain이 없으면 key에 맞춰 밝기를 정한다.
comb = 촘촘한 올의 빛을 결 따라 고르는 길이(올이 덮은 덩어리 두께의 천분율, 0이면 고르지 않음), strand = 남길 낱올의 몫(0~1), deep = 다발의 명암을 키우는 배수."""
DRAWING = {"cuts": [0.25, 0.7], "depth": 0.5, "light": 1.0, "tint": 0.7, "vivid": 1.1, "line": 0.85, "ink": [44, 38, 52],
           "form": 0, "fold": 0, "fine": 1}
"""그림 마무리의 기본값. cuts = 어두운 곳(0)과 밝은 곳(1) 사이에서 빛을 끊는 자리, depth = 그늘의 짙기(1이면 계산한 그대로, 0이면 그늘이 없음), light = 빛의 세기, tint = 빛의 색을 그림에 옮기는 정도, vivid = 색의 짙기, line·ink = 선의 진하기와 색.
form = 면의 방향으로 세운 명암을 섞는 몫(0~1), fold = 근육이 갈라지는 자리에 긋는 선의 진하기(0~1), fine = 몇 배로 촘촘히 뽑아 줄일지(정수). 몸을 그릴 때는 1, 1, 2 (D-31)."""
PLAIN = {"kind": "plain", "color": [0, 0, 0], "dark": [0.1, 0.085, 0.065], "rough": 0.6, "metal": 0, "stain": 0, "stain_scale": 3, "bump": None, "shadow": True,
         "from": 0.48, "to": 0.75, "squash": 0.35, "octaves": 8,      # 얼룩: 번지기 시작하는 값과 다 덮는 값, 세로로 늘어진 정도, 잔 정도
         "lit": 0, "vary": 0,                                          # 방에 불이 켜지면 받는 빛, 채마다 색이 다른 정도(짠 천에서는 실이 고르지 않은 정도)
         "gloss": 0.075, "glow": [0, 0, 0],                            # 유리의 흐림, 스스로 내는 빛
         "under": [0.0008, 0.00038, 0.00022], "shine": 0.04,           # 살 안으로 번지는 거리(m), 똑바로 볼 때 겉에서 튀는 몫
         "coat": 0, "coat_rough": 0.12, "coat_even": 0.5,             # 바탕 위의 투명한 광택 막: 덮은 몫(0~1), 거칠기, 바탕의 잔 요철을 메우는 몫(0~1)
         "grain": [0, 0],                                             # 가죽의 결: 알갱이 하나의 크기(m)와 깊이(m). 둥근 겉에만 선다
         "cover": 0.5}                                                # 비치는 천(sheer)을 똑바로 볼 때 실이 가리는 몫(0~1). 비스듬히 볼수록 짙어진다
LAMP = np.array([1, 0.62, 0.28]) * 420
"""가로등 하나의 빛."""
SUN_SIZE = math.radians(0.266)
FAR_EYE = 400.0              # 직교 투영을 흉내 낼 때 물러서는 거리(m). 이만큼 떨어지면 원근 차이가 1/400 아래다
WAYS = 32                                    # 올이 누운 쪽을 나누는 칸 수
AGES = 6                                     # 올의 뿌리에서 끝까지를 나누는 칸 수


def layer(under: dict, over: dict) -> dict:
    """under 위에 over를 덮는다. 묶음 안의 항목은 하나씩 덮는다."""
    out = dict(under)
    for k, v in over.items():
        out[k] = layer(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def known(d, keys: set, where: str) -> None:
    if not isinstance(d, dict):
        raise LightError("객체여야 합니다.", where)
    if lost := sorted(set(d) - keys):
        raise LightError(f"모르는 항목: {', '.join(lost)}", where)


class Scene:
    def __init__(self, path, when: str | None = None):
        """when = 장면 파일의 times에 적은 때(낮, 해 질 녘 같은 것). 그때의 값이 위에 덮인다."""
        self.path = Path(path)
        d = self.read(self.path)
        if not isinstance(d, dict) or d.get("format") != FORMAT:
            raise LightError(f"format은 {FORMAT!r}이어야 합니다.", "format")
        known(d, KEYS, "장면")
        times = d.pop("times", {})
        if when is None and times:
            when = next(iter(times))
        if when is not None:
            if when not in times:
                raise LightError(f"없는 때입니다: {when!r} (장면에 적힌 때: {', '.join(times) or '없음'})", "times")
            d = layer(d, times[when])
        for k in ("camera", "sky", "things"):
            if k not in d:
                raise LightError("필요한 항목이 없습니다.", k)
        known(d["camera"], CAMERA, "camera")
        known(d["sky"], SKY, "sky")
        known(d.get("photo", {}), set(PHOTO), "photo")
        known(d.get("drawing", {}), set(DRAWING), "drawing")
        for i, t in enumerate(d["things"]):
            if not isinstance(t, dict) or t.get("use") not in THINGS:
                raise LightError(f"use는 {', '.join(THINGS)} 가운데 하나여야 합니다.", f"things[{i}]")
            known(t, THINGS[t["use"]] | {"use"} | ({"warp"} if t["use"] in WARPED else set()), f"things[{i}]")
        self.d, self.meshes, self.worn, self.made, self.objects = d, {}, {}, {}, {}
        self.naps: dict[int, dict] = {}                 # 사물마다 재질의 결 (자리, 누운 쪽, 뿌리에서 떨어진 정도)
        self.photo, self.drawing = {**PHOTO, **d.get("photo", {})}, {**DRAWING, **d.get("drawing", {})}
        if type(self.drawing["fine"]) is not int or not 1 <= self.drawing["fine"] <= 4:
            raise LightError("fine은 1부터 4까지의 정수여야 합니다.", "drawing.fine")
        self.warp = warp.Warp(self.path.parent / Path(d["warp"]).expanduser()) if "warp" in d else None      # 비례를 바꾸는 휨 (D-40)
        self.without: list[str] = []                    # 화풍이 그리지 않는 털의 재질. 장면은 그대로 두고 넣지만 않는다
        self.mats = layer(layer(layer(MATERIALS, self._garments()), self._objects()), d.get("materials", {}))
        for name, m in self.mats.items():
            known(m, set(PLAIN), f"materials.{name}")
            if m.get("kind", "plain") not in KINDS:
                raise LightError(f"kind는 {', '.join(KINDS)} 가운데 하나여야 합니다.", f"materials.{name}")
            for k in ("coat", "coat_even", "cover"):
                if k in m and not 0 <= m[k] <= 1:
                    raise LightError(f"{k}는 0에서 1 사이여야 합니다.", f"materials.{name}.{k}")
            if "grain" in m and not (isinstance(m["grain"], list) and len(m["grain"]) == 2 and min(m["grain"]) >= 0):
                raise LightError("grain은 [알갱이의 크기, 깊이]입니다(m).", f"materials.{name}.grain")
        self.sun, self.heat, self._sky = None, None, None
        self.at, self.corner, self.across, self.down, self.size = self._camera()

    @staticmethod
    def read(path: Path):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise LightError("파일이 없습니다.", str(path)) from None
        except json.JSONDecodeError as exc:
            raise LightError(f"JSON이 아닙니다: {exc}", str(path)) from None

    def mesh(self, name: str) -> dict:
        """장면 파일이 있는 폴더 기준의 메시 파일."""
        if name not in self.meshes:
            m = self.read(self.path.parent / Path(name).expanduser())
            body.check(m, name)
            self.meshes[name] = m
        return self.meshes[name]

    def _garments(self) -> dict:
        """입힌 옷을 읽고 그 재질표를 준다. 재질 이름은 '파일 이름.재질'이라 장면의 materials에서 덮어쓸 수 있다."""
        out = {}
        for i, t in enumerate(self.d["things"]):
            if t["use"] == "garment" and t.get("file") not in self.worn:
                from drawsmith.cloth.wear import load
                if "file" not in t:
                    raise LightError("필요한 항목이 없습니다.", f"things[{i}].file")
                name = Path(t["file"]).stem
                solids, threads, mats, figure = load(self.path.parent / Path(t["file"]).expanduser())
                self.worn[t["file"]] = {f"{name}.{k}": v for k, v in solids.items()}, {f"{name}.{k}": v for k, v in threads.items()}, figure
                out |= {f"{name}.{k}": v for k, v in mats.items()}
        return out

    def _objects(self) -> dict:
        """사물 파일을 읽고 그 재질표를 준다. 장면의 materials가 같은 이름을 덮는다."""
        out = {}
        for i, t in enumerate(self.d["things"]):
            if t["use"] == "object":
                if "file" not in t:
                    raise LightError("필요한 항목이 없습니다.", f"things[{i}].file")
                self.objects[t["file"]] = d = thing.read(self.path.parent / Path(t["file"]).expanduser())
                out = layer(out, d.get("materials", {}))
        return out

    @property
    def calm(self) -> float:
        """점을 지우는 세기. 살결처럼 잔 무늬가 중요하면 낮춘다."""
        return self.d.get("calm", 1.7 if any("skin" in t for t in self.d["things"]) else 2.5)

    # ---------- 카메라
    @staticmethod
    def place(t: dict) -> tuple[np.ndarray, np.ndarray]:
        a = math.radians(t.get("turn", 0))
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]), np.array(t.get("at", [0, 0, 0]), float)

    def _camera(self):
        """(눈 자리, 왼쪽 위 모서리로 가는 시선, 가로 전체, 세로 전체, 그림 크기)."""
        c = self.d["camera"]
        if "mesh" in c:
            if lost := set(c) - {"mesh"}:
                raise LightError(f"mesh와 함께 쓸 수 없는 항목: {', '.join(sorted(lost))}", "camera")
            t = next((t for t in self.d["things"] if t.get("file") == c["mesh"]), None)
            if t is None:
                raise LightError(f"things에 없는 메시 파일입니다: {c['mesh']!r}", "camera.mesh")
            k, unit = self.mesh(c["mesh"])["camera"], t.get("unit", 0.24)
            size = self.d.get("size") or k.get("size")
            if not size:
                raise LightError("메시 파일에 종이 크기가 없으니 size를 적어야 합니다.", "size")
            eye, (r, move) = Camera(k["yaw"], k["pitch"], tuple(k["target"])), self.place(t)
            fwd, right, up = (body.turned(v) @ r.T for v in (eye.forward, eye.right, eye.up))
            step = unit / k["scale"] / FAR_EYE                      # 화소 하나의 폭
            middle = body.turned(np.array(eye.target)) * unit @ r.T + move
            corner = fwd - right * k["origin"][0] * step + up * k["origin"][1] * step
            return middle - fwd * FAR_EYE, corner, right * size[0] * step, -up * size[1] * step, size
        for k in ("at", "look"):
            if k not in c:
                raise LightError("필요한 항목이 없습니다.", f"camera.{k}")
        size = self.d.get("size", [900, 1200])
        at, look = np.array(c["at"], float), np.array(c["look"], float)
        fwd = look - at
        if np.linalg.norm(fwd) < 1e-6 or np.hypot(fwd[0], fwd[1]) < 1e-6:
            raise LightError("look은 at과 다르고, 바로 위나 바로 아래가 아니어야 합니다.", "camera.look")
        fwd /= np.linalg.norm(fwd)
        right = shape.unit(np.cross(fwd, [0, 0, 1]))
        up, a = np.cross(right, fwd), math.radians(c.get("roll", 0))
        right, up = right * math.cos(a) + up * math.sin(a), up * math.cos(a) - right * math.sin(a)
        high = math.tan(math.radians(c.get("view", 35)) / 2)
        wide = high * size[0] / size[1]
        return at, fwd - right * wide + up * high, right * 2 * wide, -up * 2 * high, size

    def rays(self, width: int, height: int, part) -> np.ndarray:
        """화소마다의 시선(길이 1)."""
        x0, y0, x1, y1 = part
        u = x0 + (np.arange(width) + 0.5) / width * (x1 - x0)
        v = y0 + (np.arange(height) + 0.5) / height * (y1 - y0)
        return shape.unit(self.corner + u[None, :, None] * self.across + v[:, None, None] * self.down)

    def grain(self, height: int, part) -> float:
        """화소 하나가 look이 있는 거리에서 차지하는 폭(mm). height = 뽑은 그림의 세로 화소."""
        c = self.d["camera"]
        far = FAR_EYE if "mesh" in c else math.dist(c["at"], c["look"])
        return float(np.linalg.norm(self.down)) * (part[3] - part[1]) / height * far * 1000

    def bodies(self, cells: np.ndarray, part) -> tuple[np.ndarray, list]:
        """(화소마다의 자리, 메시마다의 상자). 상자의 바닥은 발이 디딘 땅이 들지 않게 5mm 띄운다."""
        h, w = cells.shape[:2]
        spot = self.at + self.rays(w, h, part) * (cells[..., 11:12] / np.maximum(cells[..., 3:4], 1e-3))
        boxes = []
        for t in (t for t in self.d["things"] if t["use"] == "mesh"):
            r, move = self.place(t)
            p = body.turned(np.asarray(self.mesh(t["file"])["vertices"], float)) * t.get("unit", 0.24)
            if self.warp and t.get("warp", True):
                p = self.warp(t.get("material", "skin"), p)[:, :3]
            p = p @ r.T + move
            boxes.append((p.min(0) + [-0.01, -0.01, 0.005], p.max(0) + 0.01))
        return spot, boxes

    def axes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(그림의 오른쪽, 아래쪽, 해가 있는 쪽). 해가 없는 고른 하늘이면 눈의 왼쪽 위에서 비추는 것으로 본다."""
        right, down = shape.unit(self.across), shape.unit(self.down)
        self.sky_image()
        return right, down, self.sun if self.sun is not None else shape.unit(-0.62 * right - 0.56 * down + 0.55 * np.cross(down, right))

    def view(self, scale: float, part) -> tuple[int, int, list]:
        """(가로, 세로, 엔진에 넘길 카메라 12칸). part = 결과 그림에서 볼 자리(x0, y0, x1, y1, 0~1)."""
        x0, y0, x1, y1 = part
        w, h = max(round(self.size[0] * scale * (x1 - x0)), 1), max(round(self.size[1] * scale * (y1 - y0)), 1)
        o = self.corner + self.across * x0 + self.down * y0
        return w, h, [*self.at, *o, *(self.across * (x1 - x0) / w), *(self.down * (y1 - y0) / h)]

    # ---------- 하늘
    def sky_image(self) -> np.ndarray:
        """하늘 한 장. 해의 높이와 방위(sun)로 계산하거나, 사방이 고른 빛(even)."""
        if self._sky is None:
            k = self.d["sky"]
            if "even" in k:
                self._sky = np.full((64, 128, 3), k["even"], "f4")
            elif "sun" in k:
                self._sky, self.sun, self.heat = sky.sky(*k["sun"], k.get("haze", 1.5), k.get("gain", 17))
            elif "studio" in k:
                self._sky = sky.studio(self._panels(k["studio"]), k.get("back", [0.01, 0.01, 0.012]))
            else:
                raise LightError("sun(해의 높이, 방위), even(고른 빛의 세기), studio(조명판들) 가운데 하나가 있어야 합니다.", "sky")
        return self._sky

    @staticmethod
    def _panels(panels) -> list:
        if not isinstance(panels, list) or not panels:
            raise LightError("조명판의 목록이어야 합니다.", "sky.studio")
        for i, v in enumerate(panels):
            known(v, PANEL, f"sky.studio[{i}]")
            for k in ("from", "wide"):
                if not isinstance(v.get(k), list) or len(v[k]) != 2:
                    raise LightError(f"{k}은 수 둘의 목록입니다(도).", f"sky.studio[{i}].{k}")
            if not all(0 < w < 170 for w in v["wide"]):
                raise LightError("wide는 0보다 크고 170보다 작아야 합니다.", f"sky.studio[{i}].wide")
        return panels

    def sky_at(self, d: np.ndarray) -> np.ndarray:
        """방향마다 하늘의 밝기."""
        img = self.sky_image()
        x = (0.5 - np.arctan2(d[..., 1], d[..., 0]) / (2 * np.pi)) % 1 * img.shape[1] - 0.5
        return image.read(img, x, np.arccos(np.clip(d[..., 2], -1, 1)) / np.pi * img.shape[0] - 0.5, wrap_x=True)

    def shares(self, width: int, height: int, camera: list, rays: int = 16) -> tuple[np.ndarray, list[str]]:
        """(화소마다 재질들이 차지한 몫 0~1, 재질 이름). 빨강·초록·파랑에 재질을 하나씩 맡겨 셋씩 뽑는다. load를 부른 뒤에 쓰며, 엔진에 든 장면은 지워진다."""
        names, out, c = list(self.used), [], self.d["camera"]
        for i in range(0, len(names), 3):
            marks = {n: np.eye(3)[k] for k, n in enumerate(names[i:i + 3])}
            if i:
                light.recolor(self.flat(marks))                          # 모양은 그대로이니 색만 바꾼다
            else:
                light = self.load(marks)
            out.append(light.render(camera, width, height, rays, 1, c.get("lens", 0), c.get("focus", 1))[..., 4:7])
        return np.clip(np.concatenate(out, -1)[..., :len(names)], 0, 1), names

    def flow(self, width: int, height: int, camera: list, rays: int = 16) -> np.ndarray:
        """화소마다 올이 그림 위에서 누운 쪽: (cos 2a x 덮은 몫, sin 2a x 덮은 몫, 덮은 몫, 끝에 가까운 정도 x 덮은 몫). 올에는 앞뒤가 없어 각을 두 배로 한다. shares처럼 엔진에 든 장면은 지워진다."""
        c = self.d["camera"]
        light = self.load({}, True)
        look = lambda: light.render(camera, width, height, rays, 1, c.get("lens", 0), c.get("focus", 1))[..., 4:7]
        seen, table = look(), self.flat({})
        extra = np.repeat(table[:1], WAYS * AGES)
        extra["color"] = extra["dark"] = np.repeat(np.linspace(0, 1, AGES), WAYS)[:, None]
        light.recolor(np.concatenate([table, extra]))
        return np.concatenate([seen[..., :2] * 2 - seen[..., 2:], seen[..., 2:], look()[..., :1]], -1)

    def lean(self, ends: np.ndarray, at: tuple) -> np.ndarray:
        """토막마다 그림 위에서 누운 쪽의 칸 번호(0~WAYS-1). at = 심은 자리(x, y, z, 각, 크기)."""
        c, s = math.cos(at[3]), math.sin(at[3])
        p = ends[:, :6].reshape(-1, 3) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) * at[4] + at[:3] - self.at
        far, u, v = np.linalg.solve(np.stack([self.corner, self.across, self.down], 1), p.T)
        spot = np.stack([u / far * self.size[0], v / far * self.size[1]], 1).reshape(-1, 2, 2)
        d = spot[:, 1] - spot[:, 0]
        return np.rint(np.arctan2(d[:, 1], d[:, 0]) / np.pi * WAYS).astype(int) % WAYS

    def nap(self, lies: np.ndarray, at: tuple) -> np.ndarray:
        """겉의 결을 올의 토막처럼 읽은 칸 번호. 결이 없는 삼각형은 -1."""
        known = np.isfinite(lies[:, 0])
        out = np.full(len(lies), -1)
        go = shape.unit(lies[known, 3:6]) * 0.001
        late = np.clip(lies[known, 6] * AGES, 0, AGES - 1).astype(int)
        out[known] = self.lean(np.c_[lies[known, :3], lies[known, :3] + go], at) + WAYS * late
        return out

    def age(self, ends: np.ndarray) -> np.ndarray:
        """토막마다 뿌리(0)에서 끝(AGES-1) 사이의 어디인지. 앞 토막의 끝에서 이어지는 토막은 같은 올이다."""
        fresh = np.r_[True, np.abs(ends[1:, :3] - ends[:-1, 3:6]).max(1) > 1e-5]
        first = np.flatnonzero(fresh)
        long = np.diff(np.r_[first, len(ends)])
        at = np.arange(len(ends)) - np.repeat(first, long)
        return np.minimum(((at + 0.5) / np.repeat(long, long) * AGES).astype(int), AGES - 1)

    # ---------- 엔진에 넣기
    def table(self, names: list[str], paints: list[str]) -> np.ndarray:
        out = np.zeros(len(names), MAT)
        for i, n in enumerate(names):
            m = {**PLAIN, **self.mats[n]}
            bump = m["bump"] if m["bump"] is not None else 0.002 if m["kind"] == "glass" else 0
            out[i] = (m["color"], m["dark"], m["rough"], m["metal"], m["stain"], m["stain_scale"], KINDS.index(m["kind"]), paints.index(n) if n in paints else -1, bump, m["shadow"], m["from"], m["to"],
                      m["squash"], m["lit"], m["vary"], m["gloss"], m["glow"], m["octaves"], m["under"], m["shine"], m["coat"], m["coat_rough"], m["coat_even"], m["cover"], *m["grain"])
        return out

    def warnings(self) -> list[str]:
        """살갗이 밀랍처럼 보이게 하는 값."""
        out = []
        for t in self.d["things"]:
            if "skin" in t:
                name = t.get("material", "skin")
                if name in self.mats:
                    out += [w for w in skin.warnings(name, {**PLAIN, **self.mats[name]}, self.calm) if w not in out]
        return out

    def put(self, t: dict, where: str) -> tuple[list, list, list]:
        """놓을 것 하나: (모양들, 심을 자리 [(모양 번호, x, y, z, 각, 크기, 무작위 수)], 가로등 자리)."""
        use, more = t["use"], {k: v for k, v in t.items() if k not in ("use", "at", "turn")}
        for k in {"boxes": ("material", "items"), "ground": ("material", "area"), "mesh": ("file",), "building": ("kind",), "lamps": ("items",)}.get(use, ()):
            if k not in t:
                raise LightError("필요한 항목이 없습니다.", f"{where}.{k}")
        if use == "town":
            return town.town(**more)
        lamps = []
        if use == "mesh":
            if "locks" in t:                                 # 머리카락 파일. 수염처럼 따로 나는 털은 목록으로 잇는다
                def opened(k):
                    return self.read(self.path.parent / Path(k).expanduser()) if isinstance(k, str) else k
                t = {**t, "locks": [opened(k) for k in t["locks"]] if isinstance(t["locks"], list) else opened(t["locks"])}
            faces, strands, lies = body.kept(self.mesh(t["file"]), t, where)
            if "posed" in t:
                faces, strands, lies = body.posed(faces, strands, lies, t["posed"], where)
            shapes = [faces] + ([strands] if strands else [])
            if lies:
                self.naps[id(faces)] = lies
        elif use == "garment":
            solids, threads, figure = self.worn[t["file"]]
            if "body" in t:                      # 옷과 같은 자세로 선 몸. between = [아래, 위](m). 그 밖은 따로 놓은 머리나 신발의 몫이라 뺀다
                low, high = t.get("between", [-np.inf, np.inf])
                figure = figure[(figure[:, 2:9:3].max(1) > low) & (figure[:, 2:9:3].min(1) < high)]
                solids = {**solids, t["body"]: body.bare(figure, t.get("skin"), t.get("seed", 0))}
            shapes = [solids] + ([threads] if threads else [])
        elif use == "object":
            lies: dict = {}
            shapes = [thing.shapes(self.objects[t["file"]], t["file"], lies)]
            if lies:
                self.naps[id(shapes[0])] = lies
        elif use in ("boxes", "ground"):
            tri = shape.boxes(t["items"]) if use == "boxes" else shape.ground(*t["area"])
            shapes = [{t["material"]: (tri, np.zeros((len(tri), 4)), None)}]
        elif use == "lamps":
            model = shape.Model()
            lamps = town.lamps(model, t["items"])
            shapes = [model.triangles()]
        else:
            shapes = [{"building": building.building, "tree": tree.tree, "car": town.car}[use](**more)]
        if self.warp and use in WARPED and t.get("warp", True):
            shapes = self.warp.shapes(shapes)
        return shapes, [(i, *t.get("at", [0, 0, 0]), math.radians(t.get("turn", 0)), 1, 0.5) for i in range(len(shapes))], lamps

    def _parts(self, name: str, where: str) -> list:
        """이름이 맞는 겉과 그것이 놓인 자리: [(모양, 재질, 회전, 옮김)]."""
        out = [(s, m, *self.place(t)) for i, t in enumerate(self.d["things"]) for s in self.made[i][0] for m in s
               if fnmatch.fnmatch(m, name) and not isinstance(s[m], np.ndarray)]
        if not out:
            raise LightError(f"없는 부분: {name}", where)
        return out

    def _weld(self, c: dict, where: str) -> None:
        """따로 지은 두 겉을 잇는다. part의 겉에서 높이가 to 아래인 점을 onto의 겉으로 옮긴다. from 아래는 꼭 맞고, 그 사이는 서서히 제자리로 돌아간다(m)."""
        if set(c) - {"note"} != {"part", "onto", "from", "to"} or not c["from"] < c["to"]:
            raise LightError("weld에는 part, onto, from, to를 적고, from은 to보다 낮아야 합니다.", where)
        under = [s[m][0].reshape(-1, 3) @ r.T + by for s, m, r, by in self._parts(c["onto"], where)]
        for s, m, r, by in self._parts(c["part"], where):
            tri, feel, bend = s[m]
            got, turned = weld.weld(tri.reshape(-1, 3) @ r.T + by, None if bend is None else bend[:, :9].reshape(-1, 3) @ r.T, np.concatenate(under), c["from"], c["to"], where)
            if bend is not None:
                bend = np.concatenate([(turned @ r).reshape(-1, 9), bend[:, 9:]], 1).astype("f4")
            s[m] = (((got - by) @ r).reshape(tri.shape).astype("f4"), feel, bend)

    def _cut(self, c: dict, where: str) -> None:
        """옷의 한쪽을 잘라 낸다. part = 재질의 이름(무늬 글자도 된다), at과 off = 이 자리에서 off 쪽을 잘라 낸다(없으면 통째로), within = [[x, y, z], 반지름] 안의 것만."""
        if lost := sorted(set(c) - {"part", "at", "off", "within", "note"}):
            raise LightError(f"모르는 항목: {', '.join(lost)}", where)
        if "part" not in c or ("at" in c) != ("off" in c):
            raise LightError("part를 적고, at과 off는 함께 적습니다.", where)
        hit = False
        for i in self.made:
            for s in self.made[i][0]:
                for m in [m for m, v in s.items() if fnmatch.fnmatch(m, c["part"]) and not isinstance(v, np.ndarray)]:
                    hit = True
                    mid = s[m][0].reshape(-1, 3, 3).mean(1)
                    keep = (mid - np.array(c["at"], float)) @ np.array(c["off"], float) <= 0 if "at" in c else np.zeros(len(s[m][0]), bool)
                    if "within" in c:
                        keep |= np.linalg.norm(mid - np.array(c["within"][0], float), axis=1) > c["within"][1]
                    if keep.any():
                        s[m] = tuple(v[keep] if isinstance(v, np.ndarray) and len(v) == len(keep) else v for v in s[m])
                    else:
                        del s[m]
        if not hit:
            raise LightError(f"없는 부분: {c['part']}", where)

    def flat(self, marks: dict) -> np.ndarray:
        """재질마다 무늬 없이 marks의 색만 칠한 재질표. 없는 것은 검정이다."""
        table = np.zeros(len(self.used), MAT)
        table["color"], table["dark"] = ([marks.get(m, (0, 0, 0)) for m in self.used] for _ in range(2))
        table["paint"], table["rough"], table["octaves"] = -1, 1, 1
        return table

    def load(self, marks: dict | None = None, ways: bool = False) -> Light:
        """장면을 엔진에 넣는다. marks = 재질마다 대신 칠할 색. 주면 무늬와 결 없이 그 색만 칠해, 화소마다 어느 재질인지 읽을 수 있다. ways = 올을 누운 쪽마다 다른 색으로 칠한다."""
        shapes, places, lamps = [], [], []
        if not self.made:                                                # 부분과 결을 읽으려고 같은 장면을 거듭 넣는다
            self.made = {i: self.put(t, f"things[{i}]") for i, t in enumerate(self.d["things"])}
            if self.warp:                                                # 겉을 펴면 그 위에 얹힌 다른 것도 따라가야 하므로 다 놓은 뒤에 한다
                self.warp.soften([s for i, t in enumerate(self.d["things"]) if t["use"] in WARPED and t.get("warp", True) for s in self.made[i][0]])
            for i, c in enumerate(self.d.get("weld", [])):
                self._weld(c, f"weld[{i}]")
            for i, c in enumerate(self.d.get("cut", [])):
                self._cut(c, f"cut[{i}]")
            if self.d.get("press"):
                press.press([s for i in self.made for s in self.made[i][0]], self.d["press"], self.d["camera"]["at"])
        for i in range(len(self.d["things"])):
            new, at, more = self.made[i]
            places += [(p[0] + len(shapes), *p[1:]) for p in at]
            shapes += new
            lamps += more
        if not shapes:
            raise LightError("놓을 것이 하나도 없습니다.", "things")
        if self.without:
            left = [{m: v for m, v in s.items() if not (isinstance(v, np.ndarray) and any(fnmatch.fnmatch(m, k) for k in self.without))} for s in shapes]
            self.naps.update({id(new): self.naps[id(old)] for old, new in zip(shapes, left) if id(old) in self.naps})
            order = np.cumsum([bool(s) for s in left]) - 1                       # 통째로 빠진 모양만큼 심을 번호를 당긴다
            places = [(int(order[p[0]]), *p[1:]) for p in places if left[p[0]]]
            shapes = [s for s in left if s]
        used = sorted({m for s in shapes for m in s})
        if lost := [m for m in used if m not in self.mats]:
            raise LightError(f"재질표에 없는 재질: {', '.join(lost)}", "materials")
        self.used = used
        paints = facade.kept([k for k in building.KINDS if f"{k}-wall" in used]) if marks is None else {}
        light, table = Light(), self.table(used, list(paints))
        if marks is not None:
            table = self.flat(marks)
        if ways:
            turn, extra = np.tile(np.arange(WAYS), AGES) / WAYS * 2 * np.pi, np.repeat(table[:1], WAYS * AGES)
            extra["color"] = extra["dark"] = np.stack([np.cos(turn) / 2 + 0.5, np.sin(turn) / 2 + 0.5, np.ones(len(turn))], 1)
            table = np.concatenate([table, extra])
        light.materials(table)
        for color, high, bounds in paints.values():
            light.paint(color, high, bounds)
        for i, s in enumerate(shapes):
            if all(isinstance(v, np.ndarray) for v in s.values()):              # 털
                ends = np.concatenate(list(s.values()))
                if ways:
                    light.strands(ends, len(used) + self.lean(ends, next((p[1:] for p in places if p[0] == i), (0, 0, 0, 0, 1))) + WAYS * self.age(ends))
                    continue
                light.strands(ends, np.concatenate([np.full(len(v), used.index(m)) for m, v in s.items()]))
                continue
            bend = None
            if any(r is not None for _, _, r in s.values()):
                bend = np.concatenate([np.zeros((len(v), 18)) if r is None else r for _, v, r in s.values()])
                if marks is not None:
                    bend = np.where(np.arange(18) >= 9, 1, bend)              # 꼭짓점마다의 색도 지운다
            kind = [np.full(len(v), used.index(m)) for m, (_, v, _) in s.items()]
            if ways and (lies := self.naps.get(id(s))):
                at = next((p[1:] for p in places if p[0] == i), (0, 0, 0, 0, 1))
                for j, m in enumerate(s):
                    if m in lies:
                        way = self.nap(lies[m], at)
                        kind[j] = np.where(way >= 0, len(used) + way, kind[j])
            light.mesh(np.concatenate([t.reshape(-1, 9) for t, _, _ in s.values()]), np.concatenate(kind),
                       np.concatenate([v for _, v, _ in s.values()]), bend)
        light.copies([p[0] for p in places], [p[1:] for p in places])
        light.sky(self.sky_image())
        if self.sun is not None and self.heat.max() > 0:
            light.sun(self.sun, self.heat, SUN_SIZE)
        on = self.d.get("night", 0)
        light.night(on, [(*p, *LAMP) for p in lamps] if on > 0.3 else [])
        return light
