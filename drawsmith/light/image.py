"""그림 배열 다루기: 흐리기, 크기 바꾸기, 자리마다 읽기, 저장. numpy와 Pillow만 쓴다."""
from __future__ import annotations

import numpy as np
from PIL import Image


def blur(img: np.ndarray, sigma, edge: str = "reflect") -> np.ndarray:
    """가우시안 흐림. sigma = 하나 또는 (세로, 가로), edge = 가장자리를 이어 가는 법(np.pad의 mode, 축마다 줄 수 있음)."""
    sigma = (sigma, sigma) if np.isscalar(sigma) else sigma
    edge = (edge, edge) if isinstance(edge, str) else edge
    out = np.asarray(img)
    out = out if out.dtype.kind == "f" else out.astype("f4")
    for axis in (0, 1):
        r = int(np.ceil(4 * sigma[axis]))
        if sigma[axis] < 0.05 or r < 1:
            continue
        k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma[axis]) ** 2)
        k = (k / k.sum()).astype(out.dtype)
        n = out.shape[axis]
        long = np.pad(out, [(r, r) if a == axis else (0, 0) for a in range(out.ndim)], mode=edge[axis] if n > r else "edge")
        cut = lambda i: long[(slice(None),) * axis + (slice(i, i + n),)]
        out = k[r] * cut(r)
        for i in range(r):                       # 양쪽이 같은 무게라 짝지어 더한다
            out = out + k[i] * (cut(i) + cut(2 * r - i))
    return out


def resize(img: np.ndarray, width: int, height: int, smooth: bool = True) -> np.ndarray:
    """크기 바꾸기. smooth면 3차 곡선으로 늘리고, 아니면 덮인 칸의 평균으로 줄인다."""
    img = np.asarray(img, "f4")
    how = Image.Resampling.BICUBIC if smooth else Image.Resampling.BOX
    flat = img.reshape(img.shape[0], img.shape[1], -1)
    out = np.stack([np.asarray(Image.fromarray(flat[..., c]).resize((width, height), how)) for c in range(flat.shape[2])], -1)
    return out.reshape((height, width) + img.shape[2:])


def wide(img: np.ndarray, sigma: float) -> np.ndarray:
    """넓은 흐림은 작게 줄여 셈하고 다시 늘린다."""
    k = int(sigma // 3)
    h, w = img.shape[:2]
    if k < 2 or min(h, w) < 8 * k:
        return blur(img, sigma)
    return resize(blur(resize(img, w // k, h // k, smooth=False), sigma / k), w, h)


def read(img: np.ndarray, x: np.ndarray, y: np.ndarray, wrap_x: bool = False) -> np.ndarray:
    """화소 자리(x, y)의 값을 둘레 넷에서 이어 읽는다. 자리 0은 첫 화소의 가운데."""
    h, w = img.shape[:2]
    y = np.clip(y, 0, h - 1)
    x = x % w if wrap_x else np.clip(x, 0, w - 1)
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    s, t = x - i, y - j
    if img.ndim == 3:
        s, t = s[..., None], t[..., None]
    i = i % w
    a, b = (i + 1) % w if wrap_x else np.minimum(i + 1, w - 1), np.minimum(j + 1, h - 1)
    return (img[j, i] * (1 - s) + img[j, a] * s) * (1 - t) + (img[b, i] * (1 - s) + img[b, a] * s) * t


def middle(img: np.ndarray) -> np.ndarray:
    """둘레 아홉 칸의 가운데 값. 혼자 튀는 점을 없앤다."""
    p = np.pad(img, 1, mode="edge")
    h, w = img.shape
    return np.median(np.stack([p[a:a + h, b:b + w] for a in range(3) for b in range(3)]), axis=0).astype(img.dtype)


def save(path: str, img: np.ndarray) -> None:
    """8비트 빨강·초록·파랑 그림을 저장한다. 형식은 이름 끝(.png, .jpg)으로 정한다."""
    more = {"quality": 95, "subsampling": 0} if str(path).lower().endswith((".jpg", ".jpeg")) else {}
    Image.fromarray(np.ascontiguousarray(img, "u1")).save(path, **more)
