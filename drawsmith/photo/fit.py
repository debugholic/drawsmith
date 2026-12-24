"""맞추기: 모델의 값을 사진에서 잰 것에 맞춘다 (ARCHITECTURE.md D-33).

단계마다 풀어 둔 값만 움직인다. 멀리 있으면 먼저 여기저기 던져 보고(search), 가까워지면 짝을 새로 지어 가며 최소제곱으로 좁힌다.
같은 입력이면 같은 답이다. 던져 보는 난수의 씨는 단계 이름에서 나온다.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from typing import Callable

import numpy as np

from .files import PhotoError, beside, known, read
from .model import VIEW, Model, State
from .sight import SIGHT
from .target import Target

PLAN = "drawsmith.fit-plan/1"
FAR = 40.0
"""던져 볼 때 이보다 먼 어긋남(px)은 다 같이 이만큼으로 친다."""
TURN = 10.0
"""던져 볼 때 윤곽의 방향이 직각으로 어긋난 것을 이만큼(px)의 거리로 친다."""


@dataclass
class Knob:
    """움직일 값 하나. put(상태, 값)이 넣고 get(상태)이 읽는다."""
    name: str
    now: float
    lo: float
    hi: float
    ease: float
    put: Callable
    get: Callable


class Free:
    """정해진 곳만 부드럽게 휘는 힘. 크기가 다른 둥근 덩이들을 섞고, mirror면 x = 0에서 좌우가 같이 간다."""

    def __init__(self, d: dict, m: Model, where: str):
        known(d, {"weight", "at", "radius", "soft", "mirror", "stiff", "knots"}, where)
        w = m.weight(d.get("weight"), where).copy()
        if "at" in d:
            far = m.points - np.asarray(d["at"], float)
            if d.get("mirror"):
                far[:, 0] = np.abs(m.points[:, 0]) - abs(d["at"][0])
            t = np.clip(1 - np.linalg.norm(far, axis=1) / float(d["radius"]), 0, 1)
            w *= np.clip(t * 3, 0, 1) ** 2 * (3 - 2 * np.clip(t * 3, 0, 1))      # 가운데 2/3는 온전히, 가장자리는 스며들게
        self.m, self.w, self.soft = m, w, np.atleast_1d(np.asarray(d.get("soft", m.span * 0.05), float))
        self.mirror, self.stiff = bool(d.get("mirror")), float(d.get("stiff", 0.02))
        on = np.nonzero(w > 0.02)[0]
        if not len(on):
            raise PhotoError("휠 점이 없습니다.", where)
        c = self._fold(m.points[on])
        pick, far = [0], np.linalg.norm(c - c[0], axis=1)
        for _ in range(min(int(d.get("knots", 80)), len(c)) - 1):
            pick.append(int(far.argmax()))
            far = np.minimum(far, np.linalg.norm(c - c[pick[-1]], axis=1))
        self.knots = c[pick]
        self.gram = np.zeros((len(self.soft) * len(pick),) * 2)
        for i, r in enumerate(self.soft):
            s = slice(i * len(pick), (i + 1) * len(pick))
            self.gram[s, s] = self._bump(self.knots, r)
        self.gram += 1e-6 * np.eye(len(self.gram))

    def _fold(self, p: np.ndarray) -> np.ndarray:
        return np.c_[np.abs(p[:, 0]), p[:, 1:]] if self.mirror else p

    def _bump(self, p: np.ndarray, r: float) -> np.ndarray:
        return np.exp(-((p[:, None] - self.knots[None]) ** 2).sum(-1) / r ** 2)

    def basis(self, ids=slice(None)) -> tuple[np.ndarray, np.ndarray]:
        """점마다 덩이의 몫. 앞은 x로 휘는 몫, 뒤는 y와 z로 휘는 몫. mirror면 x는 가운데에서 0이고 좌우가 반대다."""
        p, w = self.m.points[ids], self.w[ids][:, None]
        if not self.mirror:
            k = np.concatenate([self._bump(p, r) for r in self.soft], 1) * w
            return k, k
        a, b = self._fold(p), self._fold(p) * [-1, 1, 1]
        near, over = (np.concatenate([self._bump(q, r) for r in self.soft], 1) * w for q in (a, b))
        return (near - over) * np.sign(p[:, :1]), near + over

    def push(self, c: np.ndarray, ids=slice(None)) -> np.ndarray:
        x, yz = self.basis(ids)
        return np.c_[x @ c[:, 0], yz @ c[:, 1:]]


def knobs(step: dict, s: State, where: str) -> list[Knob]:
    """단계가 풀어 둔 값들."""
    move, out, m = step.get("move", {}), [], s.m
    known(move, {"camera", "handles", "shapes", "free"}, f"{where}.move")

    def limits(r, now, w):
        if isinstance(r, (int, float)):
            return now - r, now + r
        if len(r) != 2 or not r[0] < r[1]:
            raise PhotoError("움직일 폭은 숫자 하나(지금 값에서 앞뒤로)나 [작은 값, 큰 값]입니다.", w)
        return float(r[0]), float(r[1])

    for k, r in move.get("camera", {}).items():
        if k not in VIEW:
            raise PhotoError(f"카메라에 없는 값입니다: {k}", f"{where}.move.camera")
        lo, hi = limits(r, s.view[k], f"{where}.move.camera.{k}")
        out.append(Knob(k, s.view[k], lo, hi, 1e-4, lambda t, v, k=k: t.view.__setitem__(k, v), lambda t, k=k: t.view[k]))
    for k, r in move.get("handles", {}).items():
        if k not in s.hold:
            raise PhotoError(f"없는 손잡이입니다: {k}", f"{where}.move.handles")
        lo, hi = limits(r, s.hold[k], f"{where}.move.handles.{k}")
        out.append(Knob(k, s.hold[k], lo, hi, float(step.get("ease", 3e-3)), lambda t, v, k=k: t.hold.__setitem__(k, v), lambda t, k=k: t.hold[k]))
    for i, d in enumerate(move.get("shapes", [])):
        w = f"{where}.move.shapes[{i}]"
        known(d, {"names", "range", "tie", "ease"}, w)
        group = {}
        a, b = d.get("tie", ["", ""])
        for j in m.named(d["names"], w):                     # 이름 끝만 다른 좌우 짝은 한 값으로 움직인다
            n = m.shape_names[j]
            group.setdefault(n[:-len(b)] + a if b and n.endswith(b) else n, []).append(j)
        for n, js in group.items():
            lo, hi = limits(d["range"], s.mix[js[0]], w)
            out.append(Knob(n, float(s.mix[js[0]]), lo, hi, float(d.get("ease", 0.01)), lambda t, v, js=js: t.mix.__setitem__(js, v), lambda t, j=js[0]: float(t.mix[j])))
    return out


def cost(s: State, goals: list[tuple[Target, float]], size: int, cap: float = FAR, lean: float = 0.0) -> float:
    p, total = s.pixels(s.posed()), 0.0
    for t, w in goals:
        q = t.pairs(s, p, size, room=cap, lean=lean)
        far = np.full(1, cap) if q is None else np.minimum(q.gap, cap)
        total += w * float((far ** 2 * (1 if q is None else q.share)).sum()) / t.limit ** 2
    return total


def search(s: State, ks: list[Knob], goals, rounds: int, seed: int) -> State:
    """처음 값과 폭 안의 다른 두 곳에서 따로 찾아 보고, 가장 나은 곳에서 이어 찾는다. 한 곳의 그럴듯한 오답에 갇히지 않게 한다."""
    n, rng = len(ks), np.random.default_rng(seed)
    lo, wide = np.array([k.lo for k in ks]), np.array([k.hi - k.lo for k in ks])
    x0 = np.clip((np.array([k.now for k in ks]) - lo) / wide, 0, 1)

    def at(x):
        t = s.copy()
        for k, v in zip(ks, lo + np.clip(x, 0, 1) * wide):
            k.put(t, float(v))
        return t

    toll = lambda x: cost(at(x), goals, 160, lean=TURN) + 10 * float(((x - np.clip(x, 0, 1)) ** 2).sum())
    starts = [x0, rng.uniform(0.15, 0.85, n), rng.uniform(0.15, 0.85, n)]
    found = [gather(toll, x, 0.25, max(rounds // 4, 1), rng) for x in starts]
    return at(gather(toll, min(found, key=lambda v: v[1])[0], 0.12, max(rounds // 4, 1), rng)[0])


def gather(toll: Callable, x0: np.ndarray, sig: float, rounds: int, rng) -> tuple[np.ndarray, float]:
    """값을 여러 벌 던져 보고 좋은 쪽으로 모아 간다 (CMA-ES). sig = 처음 던지는 너비(폭의 몫)."""
    n = len(x0)
    lam = 8 + 3 * int(np.log(n) * 2)
    mu = lam // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    eff = 1 / (w ** 2).sum()
    cc, cs = (4 + eff / n) / (n + 4 + 2 * eff / n), (eff + 2) / (n + eff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + eff)
    cm = min(1 - c1, 2 * (eff - 2 + 1 / eff) / ((n + 2) ** 2 + eff))
    damp, chi = 1 + cs + 2 * max(0, np.sqrt((eff - 1) / (n + 1)) - 1), np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    mean, cov, pc, ps = x0.copy(), np.eye(n), np.zeros(n), np.zeros(n)
    best, top = x0, toll(x0)
    for g in range(rounds):
        val, vec = np.linalg.eigh(cov)
        root = np.sqrt(np.maximum(val, 1e-12))
        z = rng.standard_normal((lam, n))
        x = mean + sig * (z * root) @ vec.T
        f = np.array([toll(v) for v in x])
        o = np.argsort(f, kind="stable")
        if f[o[0]] < top:
            best, top = x[o[0]], f[o[0]]
        old, y = mean, (x[o[:mu]] - mean) / sig
        mean = old + sig * w @ y
        step = (mean - old) / sig
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * eff) * vec @ ((vec.T @ step) / root)
        on = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * g + 2)) < (1.4 + 2 / (n + 1)) * chi
        pc = (1 - cc) * pc + on * np.sqrt(cc * (2 - cc) * eff) * step
        cov = (1 - c1 - cm) * cov + c1 * np.outer(pc, pc) + cm * (y.T * w) @ y
        cov = (cov + cov.T) / 2
        sig = min(sig * np.exp(cs / damp * (np.linalg.norm(ps) / chi - 1)), 0.5)
        if sig * root.max() < 2e-4:
            break
    return best, float(top)


def refine(s: State, ks: list[Knob], free: Free | None, goals, rounds: int) -> State:
    """짝을 짓고 최소제곱으로 한 걸음, 다시 짝을 짓는다. 어긋남이 가장 작던 때를 남긴다."""
    x0 = np.array([k.now for k in ks])
    wide = np.array([k.hi - k.lo for k in ks])
    x = x0.copy()
    base = s.bend
    c = np.zeros((len(free.gram), 3)) if free else None

    def at(x, c):
        t = s.copy()
        for k, v in zip(ks, x):
            k.put(t, float(v))
        if free:
            t.bend = base + free.push(c)
        return t

    now, best, damp = at(x, c), None, 1e-3
    for r in range(rounds + 1):
        p = now.pixels(now.posed())
        found = [(t, w, t.pairs(now, p, 700, room=30, lean=8)) for t, w in goals]
        found = [(t, w, q) for t, w, q in found if q is not None]
        if not found:
            raise PhotoError("모델이 사진의 선 둘레에 보이지 않습니다. camera의 처음 값을 고치거나 search를 켜십시오.")
        err = sum(w * float((np.minimum(q.far, FAR) ** 2 * q.share).sum()) / t.limit ** 2 for t, w, q in found) + 1e3 * (len(goals) - len(found))
        ease = sum(k.ease * ((v - a) / (b / 4)) ** 2 for k, v, a, b in zip(ks, x, x0, wide))
        if free:
            ease += free.stiff * (now.view["scale"] / found[0][0].limit) ** 2 * float(np.einsum("ik,ij,jk->", c, free.gram, c))
        if best is None or err + ease < best[0]:
            best, damp = (err + ease, now, x.copy(), None if c is None else c.copy()), max(damp / 3, 1e-4)
        else:
            damp *= 4
        if r == rounds:
            break
        ids, mix, goal, way, w = (np.concatenate(v) for v in zip(*[
            (q.ids, q.mix, q.goal, q.way, np.sqrt(a * q.share) / t.limit / (1 + (q.far / max(3 * np.median(q.far), 2 * t.limit)) ** 2)) for t, a, q in found]))
        some, tri = np.unique(ids, return_inverse=True)
        tri = tri.reshape(ids.shape)
        meet = lambda px: ((px[tri] * mix[..., None]).sum(1) * way).sum(1)
        look = lambda t, nudge=None: t.pixels(t.posed(some, nudge))[:, :2]
        zero = look(now)
        gap = ((goal * way).sum(1) - meet(zero)) * w
        rows, rhs, cols = [], [gap], []
        for i, k in enumerate(ks):
            h = max(wide[i] * 1e-3, 1e-6)
            t = now.copy()
            k.put(t, float(x[i] + h))
            cols.append(meet((look(t) - zero) / h) * w)
        J = np.stack(cols, 1) if cols else np.zeros((len(gap), 0))
        pull = np.sqrt([k.ease for k in ks]) / (wide / 4) if ks else np.zeros(0)
        n, m = len(ks), 0 if c is None else c.size
        if free:
            bx, by = free.basis(some)
            e = 1e-4 * now.m.span
            for a in range(3):
                d = (look(now, np.eye(3)[a] * e) - zero) / e
                b = bx if a == 0 else by
                part = np.zeros((len(gap), b.shape[1]))
                for v in range(3):
                    part += (b[tri[:, v]] * (mix[:, v] * (d[tri[:, v]] * way).sum(1))[:, None])
                J = np.c_[J, part * w[:, None]]
            stiff = np.sqrt(free.stiff) * now.view["scale"] / found[0][0].limit
            root = np.linalg.cholesky(free.gram).T * stiff
        A = J.T @ J
        b = J.T @ gap
        A[np.arange(n), np.arange(n)] += pull ** 2
        b[:n] += pull ** 2 * (x0 - x)
        if m:
            g = root.T @ root
            for a in range(3):
                q = slice(n + a * len(g), n + (a + 1) * len(g))
                A[q, q] += g
                b[q] -= g @ c[:, a]
        A[np.diag_indices(len(A))] += damp * np.maximum(np.diag(A), 1e-9)
        d = np.linalg.solve(A, b)
        x = np.clip(x + np.clip(d[:n], -wide / 4, wide / 4), [k.lo for k in ks], [k.hi for k in ks]) if n else x
        if m:
            c = c + d[n:].reshape(3, -1).T
        now = at(x, c)
    return best[1]


def load(plan_path) -> tuple[dict, State, dict[str, Target]]:
    """맞추기 계획 파일 → 계획, 처음 상태, 견줄 것들."""
    plan = known(read(plan_path, PLAN), {"format", "model", "sight", "camera", "pivot", "handles", "start", "targets", "steps", "limit"}, "맞추기 계획")
    sight = read(beside(plan_path, plan["sight"]), SIGHT)
    m = Model(beside(plan_path, plan["model"]), plan.get("handles"), plan.get("pivot"))
    s = State(m, known(plan.get("camera", {}), set(VIEW), "camera"))
    start = known(plan.get("start", {}), {"handles", "shapes"}, "start")
    s.hold.update(known(start.get("handles", {}), set(s.hold), "start.handles"))
    for k, v in start.get("shapes", {}).items():
        s.mix[m.named([k], "start.shapes")] = v
    targets = {k: Target(k, d, m, sight, float(plan.get("limit", 1.5))) for k, d in plan.get("targets", {}).items()}
    if not targets:
        raise PhotoError("견줄 것이 없습니다.", "targets")
    return {**plan, "photo": sight["photo"]}, s, targets


def fit(plan_path) -> tuple[dict, dict]:
    """맞추기 계획 파일 → 저장할 배열과 알림."""
    plan, s, targets = load(plan_path)
    log, warn = [], []
    for i, d in enumerate(plan.get("steps", [])):
        where = f"steps[{i}]"
        known(d, {"name", "move", "to", "search", "rounds", "ease"}, where)
        to = d.get("to", list(targets))
        to = {k: 1.0 for k in to} if isinstance(to, list) else to
        miss = [k for k in to if k not in targets]
        if miss:
            raise PhotoError(f"targets에 없습니다: {', '.join(miss)}", f"{where}.to")
        goals = [(targets[k], targets[k].weight * float(w)) for k, w in to.items()]
        name, before = d.get("name", str(i)), cost(s, goals, 700)
        ks = knobs(d, s, where)
        free = Free(d["move"]["free"], s.m, f"{where}.move.free") if "free" in d.get("move", {}) else None
        if not ks and not free:
            raise PhotoError("움직일 값이 없습니다.", f"{where}.move")
        if d.get("search"):
            if not ks:
                raise PhotoError("free만으로는 search를 할 수 없습니다.", where)
            seed = int.from_bytes(hashlib.blake2b(name.encode(), digest_size=8).digest(), "big")
            s = search(s, ks, goals, int(d["search"]), seed)
            ks = [replace(k, now=k.get(s)) for k in ks]
        s = refine(s, ks, free, goals, int(d.get("rounds", 10)))
        after = cost(s, goals, 700)
        log.append({"step": name, "before": round(before, 3), "after": round(after, 3)})
        for k in ks:
            v = k.get(s)
            if k.name not in ("x", "y") and min(v - k.lo, k.hi - v) < 1e-3 * (k.hi - k.lo) and v != 0:
                warn.append(f"{name}: {k.name}이(가) 폭의 끝({v:.3g})에 닿았습니다. 폭이 좁거나 모델이 맞지 않습니다.")
    arrays = {"points": s.posed(), "rest": s.rest(), "bend": s.bend, "faces": s.m.faces, "state": np.array(json.dumps(s.dump(), ensure_ascii=False)),
              "weights": s.m.weights, "weight_names": np.array(s.m.weight_names or [""])[:len(s.m.weight_names)]}
    return arrays, {"steps": log, **s.dump(), "warnings": warn}

