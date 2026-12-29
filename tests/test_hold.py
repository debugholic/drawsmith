"""손으로 자루를 감아쥐는 자세 (D-55). 시험 손은 상자 하나와 원기둥 마디 열다섯이다."""
import base64
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from drawsmith import cli
from drawsmith.figure import hold
from drawsmith.figure.figure import FigureError

LONG, THICK, ROD = (4.0, 2.6, 2.2), 0.8, 1.4
SPEC = {
    "format": "drawsmith.hold/1", "unit": 1.0,
    "handle": {"at": [30, 5, 12], "along": [0, 0, -1], "radius": ROD},
    "fingers": [{"bones": [f"f{k}{j}" for j in range(3)], "values": [f"v{k}{j}" for j in range(3)], "spread": f"s{k}", "thick": THICK} for k in range(4)],
    "thumb": {"bones": ["t0", "t1", "t2"], "values": ["u0", "u1", "u2"], "natural": [20, 20, 20], "limits": [[-20, 60], [0, 70], [0, 70]], "starts": [[0, 20, 20], [30, 20, 20]], "thick": 0.8},
    "palm": ["root"], "natural": [48, 60, 40], "limits": [[0, 95], [10, 110], [0, 85]],
    "reach": {"chain": "arm", "bend": "elbow", "end": "wrist"}}


def tube(a, b, r, n=10, m=6):
    d = hold.unit(b - a)
    u = hold.unit(np.cross(d, [0.3, 0.5, 0.8]))
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.cos(t)[:, None] * u + np.sin(t)[:, None] * np.cross(d, u)
    v = np.concatenate([a + (b - a) * s + ring * r for s in np.linspace(0, 1, m)])
    i = np.arange(n * (m - 1))
    j = i // n * n + (i + 1) % n
    return v, np.concatenate([np.c_[i, j, j + n], np.c_[i, j + n, i + n]])


def toy() -> dict:
    """편 왼손. 손가락은 -x로 뻗고 검지에서 새끼까지 -z로 늘어서며 손바닥은 아래(-y)를 본다."""
    bones, vs, ts, own = [{"name": "root", "parent": 0, "head": [8, 0, 0], "tail": [0, 0, 0]}], [], [], []

    def add(name, parent, a, b, value, axis, side=None):
        bend = [{"axis": axis, "angle": {"value": value}}] + ([{"axis": [0, 1, 0], "angle": {"value": side}}] if side else [])
        bones.append({"name": name, "parent": parent, "head": list(a), "tail": list(b), "bend": bend})
        v, t = tube(a, b, 0.8)
        ts.append(t + sum(map(len, vs)))
        vs.append(v)
        own.append(np.full(len(v), len(bones)))

    x, z = np.meshgrid(np.linspace(0, 8, 9), np.linspace(-6, 1, 8))
    flat = np.c_[x.ravel(), np.full(x.size, -1.0), z.ravel()]
    i = np.array([r * 9 + c for r in range(7) for c in range(8)])
    vs.append(flat), ts.append(np.concatenate([np.c_[i, i + 1, i + 10], np.c_[i, i + 10, i + 9]])), own.append(np.ones(len(flat), int))
    for k in range(4):
        a, parent = np.array([0, 0, -1.8 * k]), 1
        for j, n in enumerate(LONG):
            b = a - [n, 0, 0]
            add(f"f{k}{j}", parent, a, b, f"v{k}{j}", [0, 0, 1], f"s{k}" if j == 0 else None)
            a, parent = b, len(bones)
    a, parent = np.array([5.0, -1, 2]), 1
    for j in range(3):
        b = a + np.array([-0.8, -0.6, 0.35]) * (3.4, 2.8, 2.4)[j]
        add(f"t{j}", parent, a, b, f"u{j}", list(hold.unit(np.array([-0.3, 0.2, 1.0]))))
        a, parent = b, len(bones)
    v, t, own = np.concatenate(vs), np.concatenate(ts), np.concatenate(own)
    pack = lambda x, kind: base64.b64encode(x.astype(kind).tobytes()).decode()
    return {"K": 1, "V": pack(v, np.float32), "I": pack(t, np.uint32), "tris": len(t), "BI": pack(own, np.uint8), "BW": pack(np.ones(len(own)), np.float32), "bones": bones}


def turn(p) -> np.ndarray:
    a = np.radians([p.get("rotations", {}).get("wrist", {}).get(k, 0) for k in ("flex", "abduct", "twist")])
    return hold._axis_angle(np.array([0, 0, 1.0]), a[0]) @ hold._axis_angle(np.array([0, 1.0, 0]), a[1]) @ hold._axis_angle(np.array([1.0, 0, 0]), a[2])


class Holding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh, cls.pose = toy(), {"format": "drawsmith.pose/1", "ik": {"arm": {"target": [20.0, 10.0, 0.0]}}, "rotations": {}, "values": {}}
        free = hold.Hand(cls.mesh, SPEC)
        at = lambda p: np.array(p["ik"]["arm"]["target"], float)
        cls.body = staticmethod(lambda p: free.skin(free.turns(p["values"])) @ turn(p).T + at(p))
        cls.new, cls.info = hold.hold(cls.mesh, cls.pose, SPEC, lambda p: {"wrist": (at(p), turn(p))}, cls.body)

    def test_rod_stays_outside_and_every_finger_touches(self):
        self.assertLess(self.info["deep"], 0.3)
        self.assertTrue(all(abs(v) < 0.5 for k, v in self.info["touch"].items() if k != "thumb"), self.info)

    def test_rod_lies_where_it_was_asked(self):
        self.assertLess(self.info["off"], 0.3)
        self.assertLess(self.info["angle"], 4)

    def test_values_keep_their_limits_and_the_old_pose_is_untouched(self):
        for f in SPEC["fingers"]:
            for name, (low, high) in zip(f["values"], SPEC["limits"]):
                self.assertTrue(low - 0.01 <= self.new["values"][name] <= high + 0.01)
        self.assertEqual(self.pose["values"], {})

    def test_finger_trapped_inside_the_rod_comes_out(self):
        hand = hold.Hand(self.mesh, SPEC)
        line = [hand.joints(hand.turns({}), f)[0] for f in (hand.fingers[0], hand.fingers[-1])]
        wrap = hold.Wrap(hand, SPEC, {}, line[1] - line[0])
        x = hold.fold(wrap)
        deep = lambda x: float(-wrap.gap(x)[0].min())
        tries = [np.r_[x[:7], a, x[8:]] for a in np.linspace(0, 95, 20)]                     # 가운뎃손가락을 자루 속으로 굽힌다
        stuck = max(tries, key=deep)
        self.assertGreater(deep(stuck), hold.STUCK)
        r = wrap(stuck)
        cost, out = hold.free(wrap, float(r @ r) / 2, stuck)
        self.assertLess(deep(out), 0.3)
        self.assertLess(cost, float(r @ r) / 2)

    def test_solver_stops_at_the_limits(self):
        cost, x = hold.solve(lambda x: np.array([x[0] - 5, x[1] + x[0] - 1, (x[1] - 3) * 0.1]), np.zeros(2), np.array([-1.0, -2]), np.array([2.0, 9]), np.ones(2))
        self.assertAlmostEqual(x[0], 2, 4)
        self.assertAlmostEqual(x[1], (-1 + 0.03) / 1.01, 3)

    def test_says_what_is_wrong(self):
        with self.assertRaises(FigureError):
            hold.Hand(self.mesh, {**SPEC, "palm": ["none"]})
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "h.json"
            f.write_text(json.dumps({**SPEC, "handle": {"at": [0, 0, 0]}}), encoding="utf-8")
            with self.assertRaises(FigureError):
                hold.read(f)
            self.assertEqual(cli.main(["hold", d, str(f), "--with", str(f), "-o", str(Path(d) / "o.json"), "--json"]), 1)


if __name__ == "__main__":
    unittest.main()
