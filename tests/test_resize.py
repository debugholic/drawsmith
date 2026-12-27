"""몸을 치수에 맞추기와 재기 (D-37). 몸은 원기둥과 구부린 관으로 지어 바른 답을 안다."""
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np

from drawsmith import cli
from drawsmith.figure import resize


def tube(a, b, r, n=48, m=60):
    """a에서 b까지 가는 뚜껑 없는 관."""
    a, b = np.array(a, float), np.array(b, float)
    u = (b - a) / np.linalg.norm(b - a)
    e = np.cross(u, [0, 0, 1.0])
    e /= np.linalg.norm(e)
    f = np.cross(u, e)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.cos(t)[:, None] * e + np.sin(t)[:, None] * f
    v = np.concatenate([a + (b - a) * s + ring * r for s in np.linspace(0, 1, m)])
    i, j = np.meshgrid(np.arange(m - 1), np.arange(n), indexing="ij")
    p, q = (i * n + j).ravel(), (i * n + (j + 1) % n).ravel()
    return v, np.concatenate([np.stack([p, q, q + n], 1), np.stack([p, q + n, p + n], 1)])


class ResizeTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        v, t, lab = [], [], []
        for k, (a, b, r) in enumerate((((0, 0, 0), (0, 100, 0), 12), ((20, 90, 0), (40, 30, 0), 5), ((-20, 90, 0), (-40, 30, 0), 5))):
            x, y = tube(a, b, r)
            t.append(y + sum(map(len, v)))
            v.append(x)
            lab.append(np.full(len(x), k, "u1"))
        self.v = np.concatenate(v) / 10
        np.savez(self.dir / "m.npz", body_V=self.v.astype("f4"), body_J=np.concatenate(lab), body_T=np.concatenate(t))
        j = {}
        for s, side in ((1, "left"), (-1, "right")):
            j |= {f"p.{side}": [2.0 * s, 9, 0], f"q.{side}": [3.0 * s, 6, 0], f"r.{side}": [4.0 * s, 3, 0]}
        self.body = self.put("m.json", {"format": "drawsmith.figure/1", "arrays": "m.npz", "joints": j, "parts": [{"name": "body"}], "camera": {}})
        self.spec = {"format": "drawsmith.resize/1", "unit": 10,
                     "rows": [{"joints": ["p", "q", "r"], "sides": {"left": [1], "right": [2]}, "at": [[0, 1], [0.5, {"tape": 40}], [1, 1]]}],
                     "middle": {"at": [[0, 1], [50, {"tape": 90}], [100, 1]]}}

    def put(self, name, d):
        (self.dir / name).write_text(json.dumps(d), encoding="utf-8")
        return str(self.dir / name)

    def run_cli(self, *args):
        out = StringIO()
        with redirect_stdout(out), redirect_stderr(StringIO()):
            code = cli.main([*args, "--json"])
        return code, json.loads(out.getvalue())

    def gauge(self, body, *tests):
        return self.run_cli("gauge", body, "--with", self.put("g.json", {"format": "drawsmith.gauge/1", "unit": 10, "tests": list(tests)}), "--sheet", str(self.dir / "s.png"))

    def test_tape_goes_round_one_tube_only(self):
        meta, z = resize.load(self.body)
        net = resize.Net(z["body_T"], len(z["body_V"]))
        self.assertAlmostEqual(net.tape(z["body_V"] * 10.0, [0, 60, 0], [0, 1, 0]), 2 * np.pi * 12, delta=0.3)
        self.assertAlmostEqual(net.tape(z["body_V"] * 10.0, [30, 60, 0], [20, -60, 0]), 2 * np.pi * 5, delta=0.2)

    def test_resize_reaches_the_asked_girths(self):
        code, r = self.run_cli("resize", self.body, "--to", self.put("t.json", self.spec), "-o", str(self.dir / "n.json"))
        self.assertEqual(code, 0)
        for want, got in r["tapes"].values():
            self.assertAlmostEqual(got / want, 1, delta=0.01)
        code, r = self.gauge(str(self.dir / "n.json"), {"name": "a", "tape": {"joints": ["p.left", "r.left"], "at": 0.5}, "min": 39, "max": 41},
                             {"name": "b", "tape": {"level": 50}, "min": 89, "max": 91})
        self.assertEqual((code, r["failed"]), (0, 0))
        self.assertTrue((self.dir / "s.png").exists())

    def test_nodes_leave_no_corner(self):
        x = np.linspace(0, 10, 1001)
        rough = np.abs(np.diff(np.interp(x, [0, 5, 10], [1, 2, 1]), 2)).max()
        self.assertLess(np.abs(np.diff(resize.table([[0, 1], [5, 2], [10, 1]], x), 2)).max(), rough / 10)

    def test_ridges_rise_along_the_path_only(self):
        spec = {"format": "drawsmith.resize/1", "unit": 10, "ridges": [{"path": [[8, 40, 9], [8, 70, 9]], "high": 0.6, "wide": 2}]}
        code, _ = self.run_cli("resize", self.body, "--to", self.put("t.json", spec), "-o", str(self.dir / "n.json"))
        self.assertEqual(code, 0)
        new = np.load(self.dir / "n.npz")["body_V"] * 10.0
        out = np.linalg.norm(new[:, [0, 2]], axis=1) - np.linalg.norm(self.v[:, [0, 2]] * 10, axis=1)
        x, y, z = self.v.T * 10
        body = np.abs(np.hypot(x, z) - 12) < .1
        on = body & (np.abs(y - 55) < 6) & (np.hypot(np.abs(x) - 8, z - 9) < .8)
        self.assertGreater(out[on & (x > 0)].min(), 0.35)
        self.assertGreater(out[on & (x < 0)].min(), 0.35)                    # 양쪽에 함께 선다
        self.assertLess(out[body].max(), 0.65)
        self.assertLess(np.abs(out[body & ((z < 0) | (y < 30) | (y > 80))]).max(), 0.02)

    def test_stretch_carries_the_face_along(self):
        self.spec["stretch"] = {"by": 3, "between": [60, 80]}
        v, t = tube((0, 70, 0), (0, 110, 0), 8, 12, 8)
        self.put("f.mesh.json", {"vertices": v.tolist(), "faces": t.tolist()})
        face = self.put("f.json", {"file": "f.mesh.json", "eyes": [{"center": [0, 95, 8], "radius": 1}], "locks": {"center": [0, 100, 0]}})
        code, r = self.run_cli("resize", self.body, "--to", self.put("t.json", {**self.spec, "follow": {"below": [70, 80]}}), "--face", face, "-o", str(self.dir / "n.json"))
        self.assertEqual(code, 0)
        new, mesh = resize.thing(r["face"])
        self.assertEqual((new["eyes"][0]["center"][1], new["locks"]["center"][1]), (98, 103))
        self.assertAlmostEqual(max(p[1] for p in mesh["vertices"]), 113, delta=0.01)

    def test_gauge_catches_tilt_and_missing_points(self):
        meta = json.loads(Path(self.body).read_text())
        meta["joints"]["p.left"][1] += 0.2
        bent = self.put("b.json", meta)
        t = {"name": "a", "apart": ["p.left", "p.right"], "axis": "y", "max": 0.6, "fix": "x"}
        self.assertEqual(self.gauge(self.body, t)[0], 0)
        code, r = self.gauge(bent, t)
        self.assertEqual((code, r["tests"][0]["value"], r["tests"][0]["fix"]), (4, 2.0, "x"))
        self.assertEqual(self.gauge(self.body, {"name": "a", "apart": ["nope", "p.left"]})[0], 1)
        self.assertEqual(self.gauge(self.body, {"name": "a", "apart": ["mark:8", "p.left"]})[0], 1)

    def test_swell_finds_a_broken_ridge(self):
        x = np.arange(0, 30, 0.25)
        smooth = 90 - 0.02 * x ** 2
        broken = smooth + 1.2 * np.exp(-((x - 19) / 1.6) ** 2)
        got = []
        for y in (smooth, broken):
            g = resize.Gauge.__new__(resize.Gauge)
            g.v = np.concatenate([np.stack([s * x, y, 0 * x], 1) for s in (1, -1)])
            g.f = np.empty((0, 3))
            got.append(g.measure({"swell": {"between": [9, 25]}}, ""))
        self.assertLess(got[0], 0.35)
        self.assertGreater(got[1], got[0] + 0.3)


if __name__ == "__main__":
    unittest.main()
