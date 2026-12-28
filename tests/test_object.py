"""여섯 가지 짓는 법으로 만든 사물 (ARCHITECTURE.md D-38)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from drawsmith.light import object as thing
from drawsmith.light.engine import LightError
from drawsmith.light.scene import Scene


def made(part: dict, **more) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """부분 하나의 (꼭짓점, 방향, 색). 단위는 파일의 단위 그대로."""
    d = thing.check({"format": thing.FORMAT, "unit": 1, "parts": [{"material": "clay", **part}], **more}, "시험")
    tri, _, bend = thing.shapes(d, "시험")["clay"]
    return tri, bend[:, :9].reshape(-1, 3, 3), bend[:, 9:].reshape(-1, 3, 3)


def volume(tri: np.ndarray) -> float:
    return float(np.einsum("ij,ij->", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6)


CLOSED = {"turn": {"make": "turn", "line": [[0, 2], [0, 2], [1, 2], [1, 2], [1, 0], [1, 0], [0, 0]]},
          "tube": {"make": "tube", "path": [[0, 0, 0], [0, 0, 1], [0, 0, 2]], "size": [[0, 2, 2]]},
          "sheet": {"make": "sheet", "path": [[0, 0, 0], [1, 0, 0], [2, 0, 0]], "size": [[0, 3, 0.5]]},
          "box": {"make": "box", "size": [1, 2, 3], "round": 0}}


class Shapes(unittest.TestCase):
    def test_volume(self):
        for name, want in (("turn", 2 * np.pi), ("tube", 2 * np.pi), ("sheet", 3), ("box", 6)):
            with self.subTest(name):
                self.assertAlmostEqual(volume(made(CLOSED[name])[0]), want, delta=want * 0.01)      # 새는 곳 없이 막히고 면이 바깥을 본다

    def test_normals_look_out(self):
        for name, part in CLOSED.items():
            with self.subTest(name):
                tri, n, _ = made(part)
                face = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
                self.assertGreater((n * face[:, None]).sum(-1).min(), 0)
                self.assertLess(np.abs(np.linalg.norm(n, axis=-1) - 1).max(), 1e-6)

    def test_corner_only_where_written_twice(self):
        spread = lambda line: np.linalg.norm(np.diff(thing.smooth(line, 0.02), 2, axis=0), axis=1).max()
        self.assertLess(spread([[0, 0], [1, 0], [1, 1]]), 0.01)
        self.assertGreater(spread([[0, 0], [1, 0], [1, 0], [1, 1]]), 0.015)
        _, n, _ = made(CLOSED["turn"])
        flat = np.abs(n[..., 2])
        self.assertTrue(((flat < 0.01) | (flat > 0.99)).all())                                    # 뚜껑과 옆면의 방향이 섞이지 않는다

    def test_round_box_stays_inside(self):
        tri, _, _ = made({"make": "box", "size": [2, 2, 2], "round": 0.5})
        p = tri.reshape(-1, 3)
        np.testing.assert_allclose([p.min(0), p.max(0)], [[-1] * 3, [1] * 3], atol=1e-6)
        self.assertLess(np.linalg.norm(p, axis=1).max(), np.sqrt(3) * 0.5 + 0.5 + 1e-6)

    def test_ribs(self):
        tri, _, _ = made({**CLOSED["tube"], "ribs": [5, 0.2, 1]})
        a = np.arctan2(tri[..., 1], tri[..., 0]).ravel()
        r = np.hypot(tri[..., 0], tri[..., 1]).ravel()
        side = r > 0.5
        self.assertAlmostEqual(r.max(), 1, places=2)
        self.assertAlmostEqual(r[side].min(), 0.8, places=2)
        top = np.sort(np.unique(np.round(a[side & (r > 0.995)], 1)))
        self.assertGreaterEqual((np.diff(top) > 0.8).sum(), 4)                                     # 봉우리 다섯

    def test_place_copies_and_rest(self):
        part = {"make": "box", "size": [1, 1, 1], "at": [0, 0, 5], "copies": [{}, {"at": [3, 0, 1]}]}
        tri, _, _ = made(part, rest=True)
        self.assertAlmostEqual(tri[..., 2].min(), 0)
        self.assertAlmostEqual(tri[..., 2].max(), 2)
        self.assertAlmostEqual(np.ptp(tri[..., 0]), 4)
        tri, _, _ = made({"make": "box", "size": [4, 1, 1], "turn": [0, 0, 90]})
        self.assertAlmostEqual(np.ptp(tri[..., 1]), 4)


class Colors(unittest.TestCase):
    def test_along(self):
        tri, _, c = made({**CLOSED["box"], "tint": [{"along": "z", "stops": [[0, [1, 0, 0]], [1, [0, 0, 1]]]}]})
        high = (tri[..., 2] + 1.5) / 3
        np.testing.assert_allclose(c[..., 2], high, atol=0.01)

    def test_spots(self):
        part = {**CLOSED["tube"], "tint": [{"spots": 30, "size": [0.1, 0.4], "color": [0, 0, 0]}], "seed": 3}
        c = made(part)[2]
        self.assertTrue(0.01 < (c < 0.1).mean() < 0.5)
        np.testing.assert_array_equal(c, made(part)[2])                                           # 같은 파일이면 같은 무늬

    def test_stops_do_not_overshoot(self):
        v = thing.stops([[0, 0], [0.4, 0], [0.5, 1], [1, 1]], np.linspace(0, 1, 200))
        self.assertGreaterEqual(v.min(), 0)
        self.assertLessEqual(v.max(), 1 + 1e-12)


class Nap(unittest.TestCase):
    def test_nap_lies_along_the_length(self):
        part = {"make": "tube", "material": "fur", "path": [[0, 0, 0], [0, 0, 10]], "size": [[0, 2, 2], [1, 2, 2]], "nap": "length"}
        lies: dict = {}
        with_nap = thing.shapes({"parts": [part]}, "t", lies)
        go = lies["fur"][:, 3:6]
        side = np.abs(with_nap["fur"][0][:, :, :2]).max((1, 2)) > 0.005
        self.assertGreater(np.median(np.abs(go[side, 2]) / np.linalg.norm(go[side], axis=1)), 0.95)
        bare = thing.shapes({"parts": [{k: v for k, v in part.items() if k != "nap"}]}, "t")
        np.testing.assert_array_equal(with_nap["fur"][0], bare["fur"][0])                          # 모양은 그대로다


class Gather(unittest.TestCase):
    def setUp(self):
        a = np.linspace(-1.2, 1.2, 13)
        self.part = {"make": "gather", "inner": np.stack([np.sin(a), 0 * a, np.cos(a)], 1).tolist(), "outer": np.stack([10 * np.sin(a), 0 * a, 10 * np.cos(a)], 1).tolist(),
                     "out": [0, -1, 0], "folds": 6, "lift": 1, "deep": 1, "sink": 2}

    def test_folds_rise_and_end_inside(self):
        v = made(self.part)[0].reshape(-1, 3)
        far = np.hypot(v[:, 0], v[:, 2])
        self.assertLess(v[(far > 4) & (far < 6), 1].max(), 0)                                      # 가운데는 모두 솟고
        self.assertGreater(v[far > 9.5, 1].min(), 0)                                               # 바깥 끝은 밑으로 들어간다

    def test_as_many_ridges_as_written(self):
        for folds, want in ((6, 6), ([1.4, 0.6, 1.2, 0.8], 4)):
            rows = thing.gather({**self.part, "folds": folds, "sink": 0}, 0.03)[0][0]
            y = -rows[len(rows) // 4, 8:-8, 1]
            y = np.convolve(y, np.ones(15) / 15, "valid")
            low = (y[1:-1] < y[:-2]) & (y[1:-1] <= y[2:])
            deep = [i for i in np.flatnonzero(low) if y[max(i - 40, 0):i + 40].max() - y[i + 1] > 0.15]
            self.assertEqual(len(deep), want - 1, folds)

    def test_loops_must_match(self):
        with self.assertRaises(LightError):
            made({**self.part, "inner": self.part["inner"][:-1]})


class Flow(unittest.TestCase):
    ROWS = [{"at": [0, 0, 10], "size": [4, 4]}, {"at": [0, 0, 5], "size": [5, 5]}, {"at": [0, 6, 0], "size": [6, 6]}]

    def rows(self, **more) -> np.ndarray:
        return thing.flow({"make": "flow", "rows": self.ROWS, "folds": 6, "deep": [[0, 0], [1, 0]], **more}, 0.1)[0][0]

    def test_passes_the_written_rows(self):
        p = self.rows()
        np.testing.assert_allclose(np.hypot(p[0, :, 0], p[0, :, 1]), 4, atol=0.01)
        np.testing.assert_allclose(np.hypot(p[-1, :, 0], p[-1, :, 1] - 6), 6, atol=0.01)
        np.testing.assert_allclose(p[:, 0], p[:, -1])                                              # 한 바퀴 돌면 이어진다
        far = np.hypot(*self.rows(deep=[[0, 1], [1, 1]])[0, :, :2].T)
        self.assertLess(far.min(), 3.5)                                                            # 골은 안으로 패고
        self.assertLess(far.max(), 4.05)                                                           # 등은 적은 줄을 넘지 않는다

    def test_hem_and_tips(self):
        high = self.rows(hem=[[0, 0.5], [0.5, 1], [1, 0.5]])[-1, :, 2]
        self.assertGreater(high[0], high[len(high) // 2] + 3)
        end = self.rows(tips=[0.5, 0.2])[-1, :, 2]
        low = (end[1:-1] < end[:-2]) & (end[1:-1] <= end[2:])
        self.assertEqual(int(low.sum()), 6)                                                        # 주름마다 뾰족한 끝 하나

    def test_around_folds_run_sideways(self):
        p = self.rows(deep=[[0, 1], [1, 1]], around=True, folds=3)
        far = np.hypot(p[0, :, 0], p[0, :, 1])                                                     # 첫 줄은 위에서 아래로 간다
        self.assertGreater(np.abs(np.diff(p[0, :, 2])).sum(), 8)
        self.assertGreater(np.ptp(far - np.linspace(far[0], far[-1], len(far))), 0.3)

    def test_errors(self):
        for more in ({"rows": self.ROWS[:1]}, {"rows": [{"at": [0, 0, 1], "size": [1, 1], "wide": 2}, self.ROWS[1]]}):
            with self.assertRaises(LightError):
                made({"make": "flow", "rows": self.ROWS, **more})


class Files(unittest.TestCase):
    def test_errors_name_the_place(self):
        for part, where in (({"make": "blob"}, "parts[0]"), ({"make": "turn"}, "parts[0].line"), ({"make": "box", "size": [1, 2]}, "parts[0]"),
                            ({"make": "box", "size": [1, 1, 1], "cup": 1}, "parts[0]"), ({"make": "turn", "line": [[-1, 0], [1, 1]]}, "parts[0]")):
            with self.subTest(part), self.assertRaises(LightError) as e:
                made(part)
            self.assertIn(where, e.exception.where)

    def test_scene(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "a.json").write_text(json.dumps({"format": thing.FORMAT, "materials": {"glaze": {"color": [0.6, 0.6, 0.6]}, "rim": {"rough": 0.2}},
                                                 "parts": [{"material": "glaze", **CLOSED["box"]}]}))
            scene = {"format": "drawsmith.scene/1", "size": [40, 40], "camera": {"at": [0, -0.2, 0.05], "look": [0, 0, 0.01], "view": 20}, "sky": {"even": 1},
                     "things": [{"use": "object", "file": "a.json"}], "materials": {"rim": {"rough": 0.9}}}
            (d / "s.json").write_text(json.dumps(scene))
            s = Scene(d / "s.json")
            self.assertEqual(s.mats["rim"]["rough"], 0.9)                                          # 장면에 적은 것이 이긴다
            w, h, camera = s.view(1, (0, 0, 1, 1))
            s.load()
            shares, names = s.shares(w, h, camera, 4)
            self.assertEqual(names, ["glaze"])
            self.assertGreater(shares[20, 20, 0], 0.99)

    def test_cut(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "a.json").write_text(json.dumps({"format": thing.FORMAT, "unit": 1, "materials": {"glaze": {}, "rim": {}},
                                                 "parts": [{"material": "glaze", **CLOSED["tube"]}, {"material": "rim", **CLOSED["tube"], "at": [9, 0, 0]}]}))

            def left(*cut):
                scene = {"format": "drawsmith.scene/1", "size": [40, 40], "camera": {"at": [0, -9, 1], "look": [0, 0, 1], "view": 20}, "sky": {"even": 1},
                         "things": [{"use": "object", "file": "a.json"}], "cut": list(cut)}
                (d / "s.json").write_text(json.dumps(scene))
                s = Scene(d / "s.json")
                s.load()
                return {m: v[0] for i in s.made for part in s.made[i][0] for m, v in part.items() if not isinstance(v, np.ndarray)}

            half = left({"part": "gl*", "at": [0, 0, 1], "off": [0, 0, -1]})
            self.assertGreater(half["glaze"].mean(1)[:, 2].min(), 0.99)
            self.assertLess(half["rim"].mean(1)[:, 2].min(), 0.2)
            self.assertNotIn("rim", left({"part": "rim"}))
            for bad in ({"part": "cup"}, {"part": "rim", "at": [0, 0, 0]}, {"part": "rim", "much": 1}):
                with self.assertRaises(LightError):
                    left(bad)


if __name__ == "__main__":
    unittest.main()
