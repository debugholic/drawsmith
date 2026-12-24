"""사진에 맞추기 (D-33). 사진은 값을 아는 덩어리를 회색으로 칠해 만든다."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from drawsmith.photo import raster
from drawsmith.photo.check import gray
from drawsmith.photo.line import nearest, outward, spread
from drawsmith.photo.model import Model, State
from drawsmith.photo.sight import path, snap
from tests.test_figure import run as call
from tests.test_light import ball


def run(*argv):
    """명령을 부르고 종료 코드와 JSON 답을 돌려준다."""
    code, out = call(*argv, "--json")
    return code, json.loads(out.splitlines()[-1])


W, H = 320, 300
TRUE = {"yaw": 28.0, "pitch": 6.0, "roll": -5.0, "scale": 62.0, "x": 165.0, "y": 150.0, "distance": 14.0}


def lump() -> dict:
    """앞으로 혹이 솟고 위로 손잡이가 달린 공. 모양 둘(넓게, 높게)과 무게 하나를 갖는다."""
    m = ball(48, 64)
    p = np.array(m["vertices"], float)
    f = np.array([t for q in m["faces"] for t in ([q] if len(q) == 3 else [[q[0], q[1], q[2]], [q[0], q[2], q[3]]])])
    p = p / np.linalg.norm(p, axis=1).max()
    near = np.exp(-((p - [0, 0.1, 1]) ** 2).sum(1) / 0.08)
    lift = np.clip((p[:, 1] - 0.55) / 0.35, 0, 1)
    p = p * [1.1, 1.3, 1.2] + near[:, None] * [0, 0, 0.55] + lift[:, None] * [0, 0.7, 0]
    return {"points": p, "faces": f, "shapes": np.stack([p * [1, 0, 0], p * [0, 1, 0]]), "shape_names": np.array(["wide", "tall"]),
            "weights": lift[:, None], "weight_names": np.array(["top"])}


HANDLES = {"tip": {"kind": "turn", "at": [0, 0.8, 0], "axis": [0, 0, 1], "weight": "top"}}


class PhotoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = d = Path(cls.tmp.name)
        cls.mesh = lump()
        np.savez(d / "model.npz", **cls.mesh)
        s = State(Model(d / "model.npz", HANDLES), TRUE)
        s.mix[:] = [0.12, -0.08]
        s.hold["tip"] = 18.0
        cls.truth = s
        img = gray(s, s.posed(), W, H)
        img[img > 240] = 120
        Image.fromarray(img.clip(0, 255).astype("u1")).save(d / "photo.png")
        depth, face = raster.cover(s.pixels(s.posed()), s.m.faces, W, H)
        at, _, _, _ = raster.edges(depth, face, 1e9)
        c = at.mean(0)
        o = at[np.argsort(np.arctan2(*(at - c).T[::-1]), kind="stable")]
        cls.outline = o
        cls.spots = {f"p{i}": int(i) for i in cls._seen(s, depth)}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @staticmethod
    def _seen(s, depth):
        q = s.pixels(s.posed())
        x, y = np.round(q[:, 0]).astype(int), np.round(q[:, 1]).astype(int)
        on = np.nonzero(q[:, 2] < depth[y.clip(0, H - 1), x.clip(0, W - 1)] + 0.02)[0]
        return on[np.linspace(0, len(on) - 1, 14).astype(int)]

    def write(self, name: str, d: dict) -> Path:
        p = self.dir / name
        p.write_text(json.dumps(d), encoding="utf-8")
        return p

    def top(self) -> np.ndarray:
        """윤곽의 위쪽만 이은 열린 선."""
        o = self.outline
        o = np.roll(o, -int(o[:, 1].argmax()), 0)            # 맨 아래에서 시작하면 위쪽이 끊기지 않는다
        return o[o[:, 1] < 100]

    def sight(self) -> Path:
        rough = spread(self.outline[::9], 14, True) + np.random.default_rng(3).uniform(-2.5, 2.5, (len(spread(self.outline[::9], 14, True)), 2))
        q = self.truth.pixels(self.truth.posed())
        plan = self.write("sight-plan.json", {"format": "drawsmith.sight-plan/1", "photo": "photo.png",
                                              "lines": {"all": {"points": rough.tolist(), "closed": True, "reach": 7},
                                                        "top": {"points": spread(self.top(), 10).tolist(), "reach": 5}},
                                              "points": {k: q[i, :2].tolist() for k, i in self.spots.items()}})
        code, r = run("photo", "measure", plan, "-o", self.dir / "sight.json")
        self.assertEqual((code, r["warnings"]), (0, []))
        return self.dir / "sight.json"

    def plan(self, **more) -> dict:
        return {"format": "drawsmith.fit-plan/1", "model": "model.npz", "sight": "sight.json", "handles": HANDLES, "limit": 1.0,
                "camera": {"yaw": 5, "scale": 50, "x": 150, "y": 160, "distance": 14},
                "targets": {"all": {"line": "all", "on": "outline"}, "top": {"line": "top", "on": "outline"}, "spots": {"points": self.spots}}, **more}

    def test_path_takes_strong_ridge_and_closes(self):
        g = np.zeros((40, 21))
        want = (10 + 4 * np.sin(np.arange(40) / 40 * 2 * np.pi)).round().astype(int)
        g[np.arange(40), want] = 1
        g[20, 0] = 1.5                                       # 혼자 튀는 칸에는 끌려가지 않는다
        np.testing.assert_array_equal(path(g, 0.06, True), want)

    def test_snap_finds_edge_within_half_pixel(self):
        y, x = np.mgrid[:120, :120]
        img = np.repeat((np.hypot(x - 60, y - 60) < 40).astype("f4")[..., None], 3, 2)
        a = np.linspace(0, 2 * np.pi, 13)[:-1]
        p, sure = snap(img, np.stack([60 + 43 * np.cos(a), 60 + 43 * np.sin(a)], 1), 7, True)
        self.assertLess(np.abs(np.hypot(*(p - 60).T) - 39.7).max(), 0.8)
        self.assertGreater(sure.min(), 0.8)

    def test_outward_points_away_from_inside(self):
        p = np.array([[0, 0], [10, 0], [20, 0]], float)
        np.testing.assert_allclose(outward(p, False, [10, 5]), [[0, -1]] * 3, atol=1e-9)
        np.testing.assert_allclose(outward(p, False, [10, -5]), [[0, 1]] * 3, atol=1e-9)
        self.assertIsNone(outward(p))
        for ring in (self.outline, self.outline[::-1]):
            q = spread(ring, 6, True)
            self.assertGreater(((outward(q, True) * (q - q.mean(0))).sum(1) > 0).mean(), 0.95)

    def test_edges_are_where_front_hides_back(self):
        p = np.array([[2, 2, 5], [30, 2, 5], [2, 30, 5], [30, 30, 5], [10, 10, 1], [20, 10, 1], [10, 20, 1]], float)
        f = np.array([[0, 1, 2], [1, 3, 2], [4, 5, 6]])
        depth, face = raster.cover(p, f, 40, 40)
        at, _, tri, void = raster.edges(depth, face, 1.0)
        self.assertEqual(set(tri[~void]), {2})
        self.assertTrue(((at[~void] >= 9) & (at[~void] <= 21)).all())
        self.assertNotIn(2, set(tri[void]))

    def test_fit_recovers_known_values(self):
        self.sight()
        plan = self.write("fit.json", self.plan(steps=[
            {"name": "camera", "move": {"camera": {"yaw": [-60, 60], "pitch": [-20, 20], "roll": [-20, 20], "scale": [40, 90], "x": 40, "y": 40}}, "to": ["spots"], "search": 12},
            {"name": "all", "move": {"camera": {"yaw": 15, "pitch": 15, "roll": 15, "scale": 20, "x": 15, "y": 15},
                                     "handles": {"tip": [-40, 40]}, "shapes": [{"names": ["*"], "range": [-0.4, 0.4], "ease": 1e-4}]}, "rounds": 20}]))
        code, r = run("photo", "fit", plan, "-o", self.dir / "a.npz")
        self.assertEqual(code, 0)
        self.assertAlmostEqual(r["camera"]["yaw"], TRUE["yaw"], delta=1.5)
        self.assertAlmostEqual(r["camera"]["pitch"], TRUE["pitch"], delta=1.5)
        self.assertAlmostEqual(r["handles"]["tip"], 18, delta=2.5)
        self.assertAlmostEqual(r["shapes"]["wide"], 0.12, delta=0.03)
        code, c = run("photo", "check", plan, self.dir / "a.npz", "-o", self.dir / "a.png")
        self.assertEqual((code, c["failed"]), (0, 0), c)
        self.assertTrue((self.dir / "a.png").exists())
        run("photo", "fit", plan, "-o", self.dir / "b.npz")
        with np.load(self.dir / "a.npz") as a, np.load(self.dir / "b.npz") as b:
            np.testing.assert_array_equal(a["points"], b["points"])

    def test_free_bend_is_mirrored_and_stays_in_place(self):
        self.sight()
        true = {"handles": {"tip": 18}, "shapes": {"wide": 0.12}}
        plan = self.write("free.json", self.plan(camera=TRUE, start=true, steps=[
            {"name": "bend", "move": {"free": {"at": [0, 1.4, 0], "radius": 1.6, "soft": [0.8, 0.4], "mirror": True}}, "to": ["top"], "rounds": 8}]))
        code, r = run("photo", "fit", plan, "-o", self.dir / "f.npz")
        self.assertEqual(code, 0)
        self.assertLess(r["steps"][0]["after"], r["steps"][0]["before"] * 0.1)
        with np.load(self.dir / "f.npz") as z:
            bend, p = z["bend"], self.mesh["points"]
        self.assertEqual(np.abs(bend[np.linalg.norm(p - [0, 1.4, 0], axis=1) > 1.6]).max(), 0)
        j, far = nearest(p * [-1, 1, 1], p)
        on = far < 1e-6
        self.assertGreater(on.sum(), 1000)
        np.testing.assert_allclose(bend[on] * [-1, 1, 1], bend[j[on]], atol=1e-6)

    def test_check_reports_misfit(self):
        self.sight()
        plan = self.write("off.json", self.plan(camera={**TRUE, "x": 172}, steps=[
            {"name": "s", "move": {"shapes": [{"names": ["tall"], "range": [-0.01, 0.01]}]}, "to": ["spots"], "rounds": 1}]))
        run("photo", "fit", plan, "-o", self.dir / "o.npz")
        code, c = run("photo", "check", plan, self.dir / "o.npz")
        self.assertEqual(code, 4)
        rows = {r["name"]: r for r in c["results"]}
        self.assertFalse(rows["all"]["ok"] or rows["spots"]["ok"])
        self.assertEqual((rows["all"]["used"], rows["spots"]["used"]), (False, True))
        self.assertGreater(rows["spots"]["mean"], 4)

    def test_errors_point_to_place(self):
        self.sight()
        for change, where in (({"targets": {"a": {"line": "none"}}}, "targets.a"), ({"handles": {"tip": {"kind": "twist"}}}, "handles.tip"),
                              ({"steps": [{"move": {"camera": {"zoom": 3}}}]}, "steps[0].move.camera"), ({"steps": [{"move": {}}]}, "steps[0].move")):
            code, r = run("photo", "fit", self.write("bad.json", {**self.plan(), **change}), "-o", self.dir / "x.npz")
            self.assertEqual((code, r["where"]), (1, where))

    def test_look_draws_grid(self):
        code, r = run("photo", "look", self.dir / "photo.png", "--box", 100, 50, 200, 150, "--size", 800, "-o", self.dir / "l.png")
        self.assertEqual((code, r["zoom"], r["grid"]), (0, 8.0, 10))


if __name__ == "__main__":
    unittest.main()
