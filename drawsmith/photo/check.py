"""검사: 맞춘 모델이 사진에서 얼마나 어긋나는지 재고, 여러 쪽에서 본 그림을 만든다 (ARCHITECTURE.md D-33)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from drawsmith.light.image import resize

from . import raster
from .files import photo
from .fit import load
from .model import State

FONT = Path(__file__).resolve().parents[2] / "data" / "fonts" / "NotoSansKR-Regular.otf"
TALL = 760
"""칸 하나의 높이(px)."""
SEEN, MADE = (40, 230, 90), (255, 60, 170)
"""사진에서 잰 선의 색과 모델 윤곽의 색."""


def restore(plan_path, npz) -> tuple[dict, State, dict]:
    """저장해 둔 결과를 계획의 처음 상태 위에 되살린다."""
    plan, s, targets = load(plan_path)
    with np.load(npz, allow_pickle=False) as z:
        kept, s.bend = json.loads(str(z["state"])), z["bend"]
    s.view.update(kept["camera"])
    s.hold.update(kept["handles"])
    s.mix[:] = 0
    for k, v in kept["shapes"].items():
        s.mix[s.m.shape_names.index(k)] = v
    return plan, s, targets


def table(s: State, targets: dict, used: set) -> list[dict]:
    """견줄 것마다 어긋남(px)의 평균과 큰 쪽 5% 자리, 모델 단위로 바꾼 평균, 통과 여부."""
    p, out = s.pixels(s.posed()), []
    for name, t in targets.items():
        q = t.pairs(s, p, 1200, room=60, lean=8)
        row = {"name": name, "limit": t.limit, "used": name in used, "guess": bool(t.guess)}
        if q is None:
            out.append({**row, "mean": None, "worst": None, "unit": None, "ok": False})
            continue
        # 거리는 선을 가로지르는 쪽만 잰다. 선을 따라 미끄러진 것은 어긋남이 아니다
        at = (p[q.ids, :2] * q.mix[..., None]).sum(1)
        far = np.abs(((q.goal - at) * q.way).sum(1)) if t.points is None else np.repeat(np.linalg.norm((q.goal - at)[::2], axis=1), 2)
        far = np.where(q.far > 30, q.far, far)
        mean = float((far * q.share).sum() / q.share.sum())
        o = np.argsort(far)
        worst = float(far[o][min(np.searchsorted(np.cumsum(q.share[o]) / q.share.sum(), 0.95), len(o) - 1)])
        out.append({**row, "mean": round(mean, 2), "worst": round(worst, 2), "unit": round(mean / s.view["scale"], 4), "ok": mean <= t.limit})
    return out


def gray(s: State, p: np.ndarray, w: int, h: int) -> np.ndarray:
    """회색 모델. 왼쪽 위에서 빛을 준다. 빈 곳은 -1."""
    q = s.pixels(p)
    k = 2
    depth, face = raster.cover(q * [k, k, 1], s.m.faces, w * k, h * k)
    side = lambda v: np.stack([v[:, 0], -v[:, 1], -v[:, 2] * s.view["scale"]], 1)
    v = side(q)
    f = s.m.faces
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    vn = np.stack([np.bincount(f.ravel(), np.repeat(n[:, i], 3), len(p)) for i in range(3)], 1)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    on = face >= 0
    tri = f[face[on]]
    y, x = np.nonzero(on)
    a, b, c = (q[tri[:, i], :2] * k for i in range(3))
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    u = ((x - a[:, 0]) * (c[:, 1] - a[:, 1]) - (y - a[:, 1]) * (c[:, 0] - a[:, 0])) / area
    t = ((b[:, 0] - a[:, 0]) * (y - a[:, 1]) - (b[:, 1] - a[:, 1]) * (x - a[:, 0])) / area
    m = vn[tri[:, 0]] * (1 - u - t)[:, None] + vn[tri[:, 1]] * u[:, None] + vn[tri[:, 2]] * t[:, None]
    m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)
    m *= np.where(m[:, 2:] < 0, -1, 1)
    key = np.clip(m @ (np.array([-0.55, 0.6, 0.58]) / 1.0), 0, None)
    tone = np.full(face.shape, 246.0, "f4")
    tone[on] = 38 + 168 * np.clip(key, 0, 1) + 26 * np.clip(m[:, 0], 0, 1)
    return np.repeat(resize(tone, w, h, smooth=False)[..., None], 3, 2)


def turned(s: State, yaw: float, w: int, h: int, spread: float) -> np.ndarray:
    """같은 모델을 곧게 선 카메라로 다른 쪽에서 본다."""
    t = s.copy()
    p = t.posed()
    t.view.update(yaw=yaw, pitch=0.0, roll=0.0, distance=0.0, x=0.0, y=0.0, scale=1.0)
    q = t.pixels(p)[:, :2]
    k = min(w / np.ptp(q[:, 0]), h / np.ptp(q[:, 1])) * spread
    c = (q.max(0) + q.min(0)) / 2 * k
    t.view.update(scale=k, x=w / 2 - c[0], y=h / 2 - c[1])
    return gray(t, p, w, h)


def sheet(plan: dict, s: State, targets: dict, rows: list[dict], path) -> None:
    """사진 | 겹친 선 | 같은 각도의 회색 모델 | 정면 | 옆 | 뒤, 그리고 어긋남 표."""
    img = photo(plan["photo"])
    spots = np.concatenate([t.goal for t in targets.values()])
    lo, hi = spots.min(0), spots.max(0)
    room = 0.12 * (hi - lo).max() + 8
    lo = np.maximum(np.floor(lo - room), 0).astype(int)
    hi = np.minimum(np.ceil(hi + room), [img.shape[1], img.shape[0]]).astype(int)
    k = TALL / (hi[1] - lo[1])
    w = int(round((hi[0] - lo[0]) * k))
    crop = np.asarray(Image.fromarray(img[lo[1]:hi[1], lo[0]:hi[0]]).resize((w, TALL), Image.Resampling.LANCZOS))
    near = s.copy()
    near.view.update(scale=s.view["scale"] * k, x=(s.view["x"] - lo[0] + 0.5) * k - 0.5, y=(s.view["y"] - lo[1] + 0.5) * k - 0.5)
    p = s.posed()
    model = gray(near, p, w, TALL)
    over = Image.fromarray((crop * 0.72 + 0.28 * model).clip(0, 255).astype("u1"))
    d = ImageDraw.Draw(over)
    q = s.pixels(p)
    put = lambda a: (np.asarray(a) - lo + 0.5) * k - 0.5
    for t in targets.values():
        if t.points is not None:
            for a, b in zip(put(t.goal), put(q[t.points, :2])):
                d.line([tuple(a), tuple(b)], fill=MADE, width=2)
                d.ellipse([*(a - 4), *(a + 4)], outline=SEEN, width=2)
                d.ellipse([*(b - 2), *(b + 2)], fill=MADE)
            continue
        got = t.pairs(s, q, 1200, room=60, lean=8)
        if got is not None:
            for x, y in put((q[got.ids, :2] * got.mix[..., None]).sum(1)):
                d.ellipse([x - 1.5, y - 1.5, x + 1.5, y + 1.5], fill=MADE)
        g = [tuple(v) for v in put(t.goal)]
        d.line(g + g[:1] if t.closed else g, fill=SEEN, width=2)
    side = int(TALL * 0.8)
    cells = [("사진", crop), ("초록 = 사진, 분홍 = 모델", over), ("같은 각도", model)]
    cells += [(n, turned(s, y, side, TALL, 0.92)) for n, y in (("정면", 0), ("옆", 90 if s.view["yaw"] >= 0 else -90), ("뒤", 180))]
    font, small = ImageFont.truetype(str(FONT), 26), ImageFont.truetype(str(FONT), 21)
    wide = sum(np.asarray(c).shape[1] for _, c in cells) + 12 * (len(cells) - 1)
    lines = max(1, int(np.ceil(len(rows) / 3)))
    out = Image.new("RGB", (wide, TALL + 60 + 34 * lines), (250, 250, 250))
    d, x = ImageDraw.Draw(out), 0
    for name, c in cells:
        out.paste(c if isinstance(c, Image.Image) else Image.fromarray(np.clip(c, 0, 255).astype("u1")), (x, 40))
        d.text((x + 8, 2), name, font=font, fill=(20, 20, 20))
        x += np.asarray(c).shape[1] + 12
    for i, r in enumerate(rows):
        got = "보이지 않음" if r["mean"] is None else f"평균 {r['mean']:.1f}px, 큰 곳 {r['worst']:.1f}px"
        note = ("" if r["used"] else " (맞출 때 안 씀)") + (" (짐작한 선)" if r["guess"] else "")
        d.text((12 + (i // lines) * (wide // 3), TALL + 50 + 34 * (i % lines)), f"{'통과' if r['ok'] else '어긋남'}  {r['name']}: {got}{note}", font=small,
               fill=(30, 120, 60) if r["ok"] else (200, 30, 40))
    out.save(path, **({"quality": 92} if str(path).lower().endswith((".jpg", ".jpeg")) else {}))


def check(plan_path, npz, image=None) -> dict:
    plan, s, targets = restore(plan_path, npz)
    used = {k for d in plan.get("steps", []) for k in d.get("to", targets)}
    rows = table(s, targets, used)
    if image:
        sheet(plan, s, targets, rows, image)
    return {"results": rows, "passed": sum(r["ok"] for r in rows), "failed": sum(not r["ok"] for r in rows)}
