"""빛 엔진(engine.cpp)을 부르는 다리 (ARCHITECTURE.md D-27).

처음 쓸 때 한 번 그 기계의 C++ 번역기로 번역해 `$DRAW_WORK/light/`에 두고, 원본이 바뀌면 다시 번역한다.
"""
from __future__ import annotations

import ctypes as C
import hashlib
import os
import platform
import shutil
import subprocess
import threading
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).with_name("engine.cpp")
MAT = np.dtype([
    ("color", "f4", 3), ("dark", "f4", 3), ("rough", "f4"), ("metal", "f4"), ("stain", "f4"), ("stain_scale", "f4"),
    ("kind", "i4"), ("paint", "i4"), ("bump", "f4"), ("shadow", "f4"), ("from", "f4"), ("to", "f4"), ("squash", "f4"),
    ("lit", "f4"), ("vary", "f4"), ("gloss", "f4"), ("glow", "f4", 3), ("octaves", "i4"), ("under", "f4", 3), ("shine", "f4"),
    ("coat", "f4"), ("coat_rough", "f4"), ("coat_even", "f4"), ("cover", "f4"), ("grain", "f4"), ("grain_deep", "f4")])
"""재질표 한 줄. engine.cpp의 Mat과 차례와 크기가 같아야 한다."""
KINDS = ["plain", "glass", "cloth", "lace", "foil", "skin", "woven", "hair", "sheer"]
CELLS = 13
"""화소마다 색 3, 덮임 1, 바탕색 3, 면의 방향 3, 흔들림 1, 거리 1, 공기에 가려진 몫 1."""


class LightError(Exception):
    """장면 파일이나 실행 환경의 잘못. 명령은 종료 코드 1로 끝난다."""

    def __init__(self, message: str, where: str = ""):
        super().__init__(f"{where}: {message}" if where else message)
        self.message, self.where = message, where


def cache() -> Path:
    """번역한 엔진과 지어 둔 모양을 두는 곳."""
    p = Path(os.environ.get("DRAW_WORK", "/tmp/drawing-work")) / "light"
    p.mkdir(parents=True, exist_ok=True)
    return p


def flags() -> list[str]:
    """그 기계에 맞춘 번역 설정. 애플 칩의 기본값은 이미 그 칩에 맞춰져 있다."""
    tuned = ["-march=native"] if platform.machine() in ("x86_64", "AMD64") else []
    return ["-O3", *tuned, "-ffast-math", "-shared", "-fPIC", "-std=c++17", "-pthread"]


_BUILDING = threading.Lock()


def build(source: Path = SOURCE) -> Path:
    """번역한 라이브러리의 자리. 없으면 번역한다. 한 프로그램의 여러 갈래가 함께 불러도 한 번만 번역한다."""
    with _BUILDING:
        return _build(source)


def _build(source: Path) -> Path:
    mark = hashlib.sha1(source.read_bytes() + " ".join(flags()).encode()).hexdigest()[:10]
    lib = cache() / f"{source.stem}-{mark}-{platform.system()}-{platform.machine()}.so"
    if lib.exists():
        return lib
    tool = os.environ.get("CXX") or shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
    if not tool:
        raise LightError("C++ 번역기가 없습니다. 맥에서는 `xcode-select --install`로 깝니다.")
    part = lib.with_suffix(f".{os.getpid()}.part")          # 여러 곳에서 한꺼번에 번역해도 반쯤 된 것을 읽지 않게
    done = subprocess.run([tool, *flags(), str(source), "-o", str(part)], capture_output=True, text=True)
    if done.returncode:
        raise LightError(f"{source.name}을 번역하지 못했습니다: {done.stderr.strip()[:600]}")
    os.replace(part, lib)
    return lib


_LIB: C.CDLL | None = None


def library() -> C.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = C.CDLL(str(build()))
    return _LIB


def ptr(a: np.ndarray) -> C.c_void_p:
    return a.ctypes.data_as(C.c_void_p)


class Points:
    """점 모음에서 가까운 점 찾기."""

    def __init__(self, points):
        self.p = np.ascontiguousarray(points, "f4")

    def near(self, q, k: int = 1, far: float = 1e15) -> tuple[np.ndarray, np.ndarray]:
        """물음마다 가까운 k개의 (거리, 번호). far 안에 없으면 거리는 inf, 번호는 점의 수. k가 1이면 한 줄로 준다."""
        q = np.ascontiguousarray(q, "f4")
        dist, which = np.empty((len(q), k), "f4"), np.empty((len(q), k), "i4")
        library().nearest_points(len(self.p), self.p.shape[1], ptr(self.p), len(q), ptr(q), k, C.c_float(far), ptr(dist), ptr(which), os.cpu_count())
        dist = np.where(dist > 1e29, np.inf, dist).astype(float)
        return (dist[:, 0], which[:, 0]) if k == 1 else (dist, which)


def gather(img: np.ndarray, reach: int, tone: float, space: float) -> np.ndarray:
    """넓은 면으로 모으기. 둘레 reach 화소 안에서 값의 차이가 tone쯤인 것끼리만 섞어, 경계는 두고 잔무늬를 없앤다."""
    img = np.ascontiguousarray(img, "f4")
    out = np.empty_like(img)
    library().gather(img.shape[1], img.shape[0], img.size // (img.shape[0] * img.shape[1]), ptr(img), ptr(out), reach, C.c_float(tone), C.c_float(space), os.cpu_count())
    return out


class Light:
    """장면 하나. 엔진은 장면을 하나만 기억하므로 새로 만들면 앞의 것은 지워진다."""

    def __init__(self):
        self.lib, self.keep = library(), []          # keep: 엔진이 읽는 동안 배열이 사라지지 않게

    def materials(self, table: np.ndarray) -> None:
        """재질표를 넣는다. 앞서 넣은 모양과 자리는 모두 지워지므로 맨 먼저 부른다."""
        self.lib.set_materials(len(table), ptr(table))

    def recolor(self, table: np.ndarray) -> None:
        """넣어 둔 모양과 자리는 두고 재질표만 갈아 끼운다. 재질의 수와 차례가 같아야 한다."""
        self.lib.change_materials(len(table), ptr(table))

    def mesh(self, tris, ids, values, round=None) -> int:
        """모양 하나를 넣고 번호를 받는다. values = 면마다 네 값(살갗이면 기름기, 모공, 잔금, 0),
        round = 면마다 꼭짓점 셋의 방향과 색(18칸). 둥근 몸에 쓴다."""
        tris, ids, values = np.ascontiguousarray(tris, "f4"), np.ascontiguousarray(ids, "i4"), np.ascontiguousarray(values, "f4")
        bend = ptr(np.ascontiguousarray(round, "f4")) if round is not None else None
        return self.lib.add_mesh(len(ids), ptr(tris), ptr(ids), ptr(values), bend)

    def strands(self, ends, ids) -> int:
        """털과 실. ends = 토막마다 (시작 3, 끝 3, 시작 굵기, 끝 굵기)."""
        ends = np.ascontiguousarray(ends, "f4")
        return self.lib.add_strands(len(ends), ptr(ends), ptr(np.ascontiguousarray(ids, "i4")))

    def copies(self, mesh, at) -> None:
        """모양을 심는다. at = 심을 곳마다 (x, y, z, 돌린 각, 크기, 0~1 무작위 수)."""
        self.lib.set_copies(len(mesh), ptr(np.ascontiguousarray(mesh, "i4")), ptr(np.ascontiguousarray(at, "f4")))

    def sun(self, toward, strength, radius: float) -> None:
        self.lib.set_sun(ptr(np.float32(toward)), ptr(np.float32(strength)), C.c_float(radius))

    def sky(self, image: np.ndarray) -> None:
        self.keep.append(image)
        self.lib.set_sky(image.shape[1], image.shape[0], ptr(image), C.c_float(0))

    def paint(self, color: np.ndarray, high: np.ndarray, bounds) -> None:
        """겉면 그림 한 장(8비트 색과 높낮이). 재질표의 paint가 넣은 차례를 가리킨다. bounds = 덮는 x0, x1, z0, z1과 옆면이 시작되는 자리."""
        self.keep += [color, high]
        self.lib.add_paint(color.shape[1], color.shape[0], ptr(color), ptr(high), ptr(np.float32(bounds)))

    def night(self, on: float, lamps) -> None:
        """on = 방에 불이 켜진 정도(0~1), lamps = 가로등마다 (x, y, z, 빨강, 초록, 파랑의 세기)."""
        lamps = np.float32(lamps).reshape(-1, 6)
        self.lib.set_night(C.c_float(on), len(lamps), ptr(lamps))

    def render(self, camera, width: int, height: int, rays: int, bounces: int = 5, lens: float = 0.0, focus: float = 1.0, haze: float = 0.0) -> np.ndarray:
        out = np.zeros((height, width, CELLS), "f4")
        self.lib.render(width, height, ptr(np.float32(camera)), C.c_float(lens), C.c_float(focus), C.c_float(haze), rays, 0, bounces, os.cpu_count(), ptr(out))
        return out

    def calm(self, cells: np.ndarray, strength: float = 2.5, levels: int = 4) -> np.ndarray:
        """점 줄이기. 색 3칸을 돌려준다."""
        cells = np.ascontiguousarray(cells, "f4")
        out = np.zeros(cells.shape[:2] + (3,), "f4")
        self.lib.calm(cells.shape[1], cells.shape[0], ptr(cells), ptr(out), C.c_float(strength), levels, os.cpu_count())
        return out

    def clouds(self, rays: np.ndarray, sun, hours: float) -> np.ndarray:
        """시선마다 (구름에 가려진 정도, 해를 받은 정도)."""
        noise = np.random.default_rng(4).random((64, 64, 64)).astype("f4")
        rays, out = np.ascontiguousarray(rays, "f4"), np.zeros(rays.shape[:2] + (2,), "f4")
        self.lib.clouds(rays.shape[1], rays.shape[0], ptr(rays), ptr(noise), ptr(np.float32(sun)), C.c_float(hours), ptr(out), os.cpu_count())
        return out
