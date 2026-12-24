"""비례 바꾸기 (ARCHITECTURE.md D-40). 토막 셋과 덩어리 하나로 확인한다."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from drawsmith.light.engine import LightError
from drawsmith.light.scene import Scene
from drawsmith.light.warp import FORMAT, Warp

JOINTS = {"a": [0, 1, 0], "b": [0, 1.5, 0], "c": [0, 1.8, 0], "g": [0, 0.1, 0]}
SPEC = {"format": FORMAT, "joints": "body.json", "start": "a", "ground": "g",
        "groups": {"up": {"long": 0.6, "wide": 0.8, "reach": 0.1}, "down": {"long": 0.5, "wide": 0.5, "reach": 0.1}},
        "bones": [{"from": "a", "to": "b", "group": "up"}, {"from": "a", "to": "g", "group": "down"}],
        "whole": [{"at": "b", "scale": 1, "center": "c", "size": [0.2, 0.2, 0.25]}],
        "parts": [{"materials": ["top.*"], "groups": ["up"], "whole": False}, {"materials": ["*"]}]}


class Bend(unittest.TestCase):
    def setUp(self):
        self.box = tempfile.TemporaryDirectory()
        self.addCleanup(self.box.cleanup)
        self.dir = Path(self.box.name)
        self.write("body.json", {"joints": JOINTS})

    def write(self, name, d) -> Path:
        (self.dir / name).write_text(json.dumps(d), encoding="utf-8")
        return self.dir / name

    def made(self, **more) -> Warp:
        return Warp(self.write("w.json", {**SPEC, **more}))

    def test_bones_shrink_and_ground_stays(self):
        w = self.made()
        self.assertAlmostEqual(w.to["b"][2] - w.to["a"][2], 0.3)
        self.assertAlmostEqual(w.to["a"][2] - w.to["g"][2], 0.45)
        low = w("skin", np.array([[0, 0, 0.0], [0.05, 0, 0.5]]))
        np.testing.assert_allclose(low[0, :3], 0, atol=1e-3)                        # 땅에 닿은 점은 땅에 남는다
        self.assertAlmostEqual(low[1, 0], 0.025, delta=1e-3)                         # 굵기는 wide만큼
        self.assertAlmostEqual(low[1, 12], 0.5, delta=0.01)

    def test_whole_keeps_shape(self):
        p = np.array([[0, 0, 1.9], [0.1, 0, 1.9], [0, 0.1, 2.0]])
        q = self.made()("skin", p)[:, :3]
        np.testing.assert_allclose(q - q[0], p - p[0], atol=2e-3)

    def test_parts_choose_bones(self):
        w, p = self.made(), np.array([[0.05, 0, 0.6]])
        self.assertAlmostEqual(w("top.cloth", p)[0, 0], 0.04, delta=1e-3)            # 같은 자리라도 옷은 위 토막만 따른다
        self.assertAlmostEqual(w("skin", p)[0, 0], 0.025, delta=1e-3)
        w = self.made(parts=[{"side": 0.1, "groups": ["up"], "whole": False}, {"groups": ["down"], "whole": False}])
        q = w("skin", np.array([[0.05, 0, 1.2], [0.15, 0, 1.2]]))
        np.testing.assert_allclose(q[:, 0], [0.025, 0.12], atol=1e-3)

    def test_outside_grid_moves_along(self):
        p = np.array([[0, 0, 3.0], [0, 0, 3.5]])
        q = self.made()("skin", p)
        self.assertAlmostEqual(q[1, 2] - q[0, 2], 0.5, delta=1e-3)

    def test_faces_and_threads(self):
        w = self.made()
        tri = np.array([[[0.05, 0, 0.5], [0.05, 0.02, 0.5], [0.05, 0, 0.52]]])
        bend = np.concatenate([np.tile([1.0, 0, 0], 3), np.ones(9)])[None]
        s = w.shapes([{"skin": (tri, np.zeros((1, 4)), bend)}, {"down": np.array([[0, 0, 0.5, 0, 0, 0.6, 0.002, 0.001]])}])
        got, _, more = s[0]["skin"]
        face = np.cross(got[0, 1] - got[0, 0], got[0, 2] - got[0, 0])
        np.testing.assert_allclose(more[0, :3], face / np.linalg.norm(face), atol=0.02)
        np.testing.assert_array_equal(more[0, 9:], 1)
        np.testing.assert_allclose(s[1]["down"][0, 6:], [0.001, 0.0005], atol=1e-4)
        self.assertEqual(bend[0, 0], 1)                                              # 받은 것은 그대로

    def test_points_between(self):
        w = self.made(points=[{"name": "m", "from": "a", "to": "b", "part": 0.5, "move": [0, 0.1, 0]}])
        np.testing.assert_allclose(w.at["m"], [0, 0.1, 1.25])

    def test_errors(self):
        for more in ({"joints": "none.json"}, {"start": "z"}, {"extra": 1}, {"ground": "c"},
                     {"bones": [{"from": "b", "to": "c", "group": "up"}]}, {"bones": [{"from": "a", "to": "b", "group": "z"}]}):
            with self.subTest(more), self.assertRaises(LightError):
                self.made(**more)
        with self.assertRaises(LightError):
            self.made(parts=[{"materials": ["top.*"]}])("skin", np.zeros((1, 3)))

    def test_scene(self):
        self.write("w.json", SPEC)
        self.write("thing.json", {"format": "drawsmith.object/1", "unit": 1, "materials": {"clay": {"color": [0.5, 0.5, 0.5]}},
                                  "parts": [{"make": "box", "material": "clay", "size": [0.1, 0.1, 0.1], "round": 0, "at": [0, 0, 0.5]}]})
        d = {"format": "drawsmith.scene/1", "camera": {"at": [0, -3, 1], "look": [0, 0, 1]}, "sky": {"even": 1}, "warp": "w.json",
             "things": [{"use": "object", "file": "thing.json"}, {"use": "object", "file": "thing.json", "warp": False}]}
        s = Scene(self.write("s.json", d))
        wide = [np.ptp(s.put(t, "things")[0][0]["clay"][0][..., 0]) for t in d["things"]]
        np.testing.assert_allclose(wide, [0.05, 0.1], atol=2e-3)


if __name__ == "__main__":
    unittest.main()
