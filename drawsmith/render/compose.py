"""그림 파일 렌더 (ARCHITECTURE.md D-04, D-07). `drawsmith render` 본체.

픽셀 = 렌더(그림 파일). 렌더 레이어는 셋이다.
- 잉크: 보이는 선 레이어. 레이어마다 따로 긋고(`order` 오름차순, 브러시 패스는 `render/brush.py`),
  그림 파일의 `layers` 순서대로 투과율을 곱해 합친다. 국소성과 이미지 회귀는 이 값으로 판정한다.
- 라벨: `labels`의 글자. 번들 폰트로 그린 덮임 비율.
- 종이: `render/paper.py`.
합성: 종이 위에 잉크, 그 위에 라벨을 얹는다. 결과는 8비트 RGB다.

보일 레이어는 기본이 그림 파일의 `visible`이고, `layers` 인자를 주면 그것만 보인다 (순서는 그림 파일 순서).
지우개 획(`render/eraser.py`)은 레이어 안에서 선과 함께 `order` 순서대로 처리해, 자기보다 먼저 그은 선만 지운다.
지운 자국(`mark`)은 보이는 레이어를 대상으로 하는 지우개 획만 종이에 남긴다.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from drawsmith.drawing.document import DrawingError
from drawsmith.render import eraser
from drawsmith.render.brush import BrushError, check_brush, expand_stroke
from drawsmith.render.paper import paper_rgb
from drawsmith.render.raster import InkCanvas

ROOT = Path(__file__).resolve().parent.parent.parent
FONT_PATH = ROOT / "data" / "fonts" / "NotoSansKR-Regular.otf"

INK_RGB = (52 / 255, 48 / 255, 56 / 255)
"""잉크 색 (흑연). 크로키 시제품 구조선 색과 같다."""

INK_OPACITY = 0.98
"""잉크 농도 1에서도 종이가 2% 비친다 (시제품과 같음)."""

LABEL_RGB = (70 / 255, 50 / 255, 45 / 255)
LABEL_OPACITY = 230 / 255
LABEL_SIZE_PX = 24
"""라벨 글자 크기 (px). `at`은 글자 왼쪽 위(어센더 기준)다."""


@dataclass
class Rendered:
    ink: np.ndarray
    """잉크 농도 (h, w), 0~1."""
    label: np.ndarray
    """라벨 덮임 (h, w), 0~1."""
    image: np.ndarray
    """합성 결과 (h, w, 3) uint8."""
    layers: list[str]
    strokes: int
    passes: int
    erasers: int = 0
    """적용한 지우개 획 수 (보이는 레이어 하나당 한 번)."""
    timings: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def visible_layers(doc: dict, layers: list[str] | None = None) -> list[str]:
    """렌더할 레이어 ID (그림 파일 순서). 없는 ID를 주면 DrawingError (where = --layers)."""
    ids = [layer["id"] for layer in doc["layers"]]
    if layers is None:
        return [layer["id"] for layer in doc["layers"] if layer["visible"]]
    unknown = [lid for lid in layers if lid not in ids]
    if unknown:
        raise DrawingError(f"없는 레이어입니다: {', '.join(unknown)} (있는 레이어: {', '.join(ids) or '없음'})",
                           "--layers")
    return [lid for lid in ids if lid in layers]


def check_brushes(doc: dict) -> None:
    """모든 선의 브러시 키를 검사한다 (숨긴 레이어 포함). 틀리면 DrawingError (where = 브러시 키 경로)."""
    for i, s in enumerate(doc["strokes"]):
        try:
            check_brush(s.get("brush"), f"strokes[{i}].brush")
        except BrushError as exc:
            raise DrawingError(exc.message, exc.path) from None


def render(doc: dict, layers: list[str] | None = None) -> Rendered:
    """검사를 마친 그림 파일(dict)을 렌더한다."""
    timings: dict[str, float] = {}
    t = time.perf_counter()
    check_brushes(doc)
    shown = visible_layers(doc, layers)
    w, h = doc["canvas"]["width"], doc["canvas"]["height"]
    warnings = []
    timings["check"] = time.perf_counter() - t

    t = time.perf_counter()
    ink, n_strokes, n_passes, n_erasers = _ink(doc, shown, w, h)
    timings["ink"] = time.perf_counter() - t

    t = time.perf_counter()
    label = label_coverage(doc["labels"], w, h)
    timings["labels"] = time.perf_counter() - t

    t = time.perf_counter()
    paper = paper_rgb(w, h, doc["canvas"]["paper"])
    shown_erasers = [e for e in doc["erasers"] if any(lid in shown for lid in e["layers"])]
    paper = eraser.apply_marks(paper, eraser.mark_coverage(shown_erasers, w, h))
    timings["paper"] = time.perf_counter() - t

    t = time.perf_counter()
    image = composite(paper, ink, label)
    timings["compose"] = time.perf_counter() - t
    return Rendered(ink, label, image, shown, n_strokes, n_passes, n_erasers, timings, warnings)


def render_ink(doc: dict, layers: list[str] | None = None) -> np.ndarray:
    """잉크 레이어만 (국소성, 이미지 회귀용)."""
    check_brushes(doc)
    shown = visible_layers(doc, layers)
    return _ink(doc, shown, doc["canvas"]["width"], doc["canvas"]["height"])[0]


def _ink(doc, shown, w, h):
    by_layer = {lid: [] for lid in shown}
    for s in doc["strokes"]:
        if s["layer"] in by_layer:
            by_layer[s["layer"]].append((s["order"], False, s))
    for e in doc["erasers"]:
        for lid in e["layers"]:
            if lid in by_layer:
                by_layer[lid].append((e["order"], True, e))
    transmittance = np.ones((h, w), dtype=np.float64)
    n_strokes = n_passes = n_erasers = 0
    for lid in shown:
        canvas = InkCanvas(w, h)
        for _, is_eraser, item in sorted(by_layer[lid], key=lambda x: x[0]):
            if is_eraser:
                eraser.erase(canvas, item)
                n_erasers += 1
                continue
            for points, widths, alphas in stroke_passes(item):
                canvas.draw(points, widths, alphas)
                n_passes += 1
            n_strokes += 1
        transmittance *= canvas.transmittance
    return 1.0 - transmittance, n_strokes, n_passes, n_erasers


def stroke_passes(s):
    """선 하나를 브러시로 푼 패스 목록 [(points, widths, alphas), ...]. 렌더와 출처 조회(`render/trace.py`)가 같이 쓴다."""
    p = np.asarray(s["points"], dtype=np.float64)
    n = len(p)
    widths = np.broadcast_to(np.asarray(s["width"], dtype=np.float64), (n,))
    alphas = np.broadcast_to(np.asarray(s.get("alpha", 1.0), dtype=np.float64), (n,))
    return expand_stroke(s["id"], p, widths, alphas, s.get("brush"))


def label_coverage(labels, width: int, height: int) -> np.ndarray:
    """라벨 글자 덮임 (h, w), 0~1."""
    mask = Image.new("L", (width, height), 0)
    if labels:
        font = ImageFont.truetype(str(FONT_PATH), LABEL_SIZE_PX)
        d = ImageDraw.Draw(mask)
        for lab in labels:
            d.text((float(lab["at"][0]), float(lab["at"][1])), lab["text"], font=font, fill=255, anchor="la")
    return np.asarray(mask, dtype=np.float64) / 255.0


def composite(paper: np.ndarray, ink: np.ndarray, label: np.ndarray) -> np.ndarray:
    """종이 위에 잉크, 그 위에 라벨. 8비트 RGB (반값은 짝수 쪽으로 반올림)."""
    a = (ink * INK_OPACITY)[:, :, None]
    out = paper * (1.0 - a) + np.array(INK_RGB) * a
    b = (label * LABEL_OPACITY)[:, :, None]
    out = out * (1.0 - b) + np.array(LABEL_RGB) * b
    return np.round(np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8)


def image_digest(image: np.ndarray) -> str:
    h = hashlib.sha256(f"{image.shape}|{image.dtype.str}|".encode())
    h.update(np.ascontiguousarray(image).tobytes())
    return h.hexdigest()


def save(image: np.ndarray, path) -> None:
    """RGB PNG로 쓴다. 폴더가 없으면 만든다. 종이 결 때문에 압축이 잘 안 돼 빠른 압축(1)을 쓴다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(image)).save(path, compress_level=1)
