"""생김새 파일 → 입체 모양 (D-36). 네모판 하나와 결 셋으로 셈만 본다."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from drawsmith import cli
from drawsmith.figure import blend


def grid(n=9):
    x, y = np.meshgrid(np.linspace(-4, 4, n), np.linspace(-4, 4, n))
    v = np.stack([x.ravel(), y.ravel(), 0.1 * x.ravel() ** 2], -1)
    i = np.arange(n * n).reshape(n, n)
    return v, np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)


class BlendTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        v, q = grid()
        ways = np.stack([v * [0.1, 0, 0], v * [0, 0.1, 0], v * [0.05, 0.05, 0]])
        np.savez(self.dir / "base.npz", V=v, Q=q, ID=ways)
        self.mould = {"format": blend.MOULD, "shapes": "base.npz", "marks": [36, 44, 4, 76, 40],
                      "rulers": {"wide": {"x": {"1": 1, "0": -1}}, "tall": {"y": {"3": 1, "2": -1}}}}
        self.write(self.mould, "mould.json")

    def write(self, d, name="person.json"):
        (self.dir / name).write_text(json.dumps(d), encoding="utf-8")
        return self.dir / name

    def person(self, **more):
        return self.write({"format": blend.FORMAT, "mould": "mould.json", "own": 0, **more})

    def test_want_is_met_and_the_rest_stays(self):
        mesh, _, info = blend.blend(self.person(want={"wide": 1.0, "tall": 0.0}))
        self.assertAlmostEqual(info["got"]["wide"], 1.0, delta=0.1)
        self.assertAlmostEqual(info["got"]["tall"], 0.0, delta=0.1)
        x = np.array(mesh["vertices"])[:, 0]
        self.assertGreater(np.ptp(x), 8)

    def test_no_want_and_no_own_is_the_base(self):
        mesh, _, _ = blend.blend(self.person())
        np.testing.assert_allclose(mesh["vertices"], grid()[0], atol=1e-4)

    def test_same_seed_same_shape(self):
        a, b, c = (blend.blend(self.person(own=0.5, seed=s))[0]["vertices"] for s in (3, 3, 4))
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_points_are_measured_but_are_not_marks(self):
        """points는 자만 댄다. 내놓는 기준점에는 끼지 않는다."""
        self.write({**self.mould, "points": [72, 80], "rulers": {**self.mould["rulers"], "top": {"x": {"6": 1, "5": -1}}}}, "mould.json")
        _, thing, info = blend.blend(self.person(want={"top": 1.0}))
        self.assertEqual(thing["marks"], self.mould["marks"])
        self.assertAlmostEqual(info["got"]["top"], 1.0, delta=0.1)

    def test_far_want_is_told(self):
        _, _, info = blend.blend(self.person(want={"wide": 9}))
        self.assertIn("wide", info["missed"])

    def test_beside_tells_how_far_apart_two_shapes_are(self):
        me = self.person(want={"wide": 1.0, "tall": 0.0})
        self.write({"format": blend.FORMAT, "mould": "mould.json", "own": 0, "want": {"wide": -1.0, "tall": 0.0}}, "other.json")
        got = blend.beside(me, [me, self.dir / "other.json"])
        self.assertEqual(got[str(me)]["apart"], 0)
        self.assertAlmostEqual(got[str(self.dir / "other.json")]["apart"], 2 ** 0.5, delta=0.15)
        self.assertEqual(got[str(self.dir / "other.json")]["alike"], ["tall"])

    def test_person_stands_on_the_basic_one(self):
        self.write({"format": blend.FORMAT, "mould": "mould.json", "own": 0, "want": {"wide": 1.0, "tall": 2.0}, "thing": {"skin": "tan", "unit": 2}}, "basic.json")
        me = self.write({"format": blend.FORMAT, "on": "basic.json", "want": {"wide": -0.4, "tall": 1.0}, "thing": {"skin": "pale"}}, "me.json")
        d = blend.person(me)
        self.assertAlmostEqual(d["want"]["wide"], 0.6)
        self.assertEqual(d["want"]["tall"], blend.WIDEST)
        self.assertEqual((d["own"], d["thing"]), (0, {"skin": "pale", "unit": 2}))
        self.write({"format": blend.FORMAT, "mould": "mould.json", "own": 0, "want": d["want"]}, "plain.json")
        a, b = (np.array(blend.blend(self.dir / f)[0]["vertices"]) for f in ("me.json", "plain.json"))
        self.assertLess(np.abs(a - b).max(), 1e-3)
        self.write({"format": blend.FORMAT, "on": "me.json"}, "third.json")
        with self.assertRaises(blend.BlendError):
            blend.blend(self.dir / "third.json")

    def test_more_rulers_and_a_broken_finish(self):
        self.write({"rulers": {"lean": {"x": {"0": 1}}}}, "more.json")
        self.assertIn("lean", blend.blend(self.person(rulers="more.json"))[2]["got"])
        self.write({"rulers": {}, "format": "other"}, "bad.json")
        with self.assertRaises(blend.BlendError):
            blend.blend(self.person(reface="bad.json"))

    def test_nudge_mirrors(self):
        mesh, _, _ = blend.blend(self.person(nudge=[{"at": [0, 1], "move": [0.5, 0, 0], "size": 0.5}]))
        v = np.array(mesh["vertices"])
        self.assertAlmostEqual(v[44, 0], 4.5, places=2)
        self.assertAlmostEqual(v[36, 0], -4.5, places=2)

    def test_join_takes_the_other_body_below(self):
        v, q = grid()
        self.write({"format": "drawsmith.mesh/1", "vertices": (v + [0, 0, 3]).tolist(), "faces": q.tolist()}, "low.json")
        mesh, _, _ = blend.blend(self.person(join={"to": "low.json", "within": [-9, 9], "band": [-1, 1]}))
        z = np.array(mesh["vertices"])[:, 2] - v[:, 2]
        self.assertGreater(z[4], 1)
        self.assertAlmostEqual(z[76], 0, places=3)

    def test_command_and_mistakes(self):
        out = self.dir / "a.json"
        self.assertEqual(cli.main(["blend", str(self.person(thing={"skin": "tan"})), "-o", str(out)]), 0)
        thing = json.loads(out.with_suffix(".thing.json").read_text(encoding="utf-8"))
        self.assertEqual((thing["use"], thing["skin"], thing["marks"]), ("mesh", "tan", self.mould["marks"]))
        for bad in ({"want": {"deep": 1}}, {"wants": {}}, {"nudge": [{"at": [0]}]}, {"join": {"to": "none.json", "within": [0, 1], "band": [0, 1]}}):
            with self.assertRaises(blend.BlendError):
                blend.blend(self.person(**bad))
