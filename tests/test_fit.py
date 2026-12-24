"""입힌 옷 재기와 가봉 (D-46). 앞이 열린 조끼에 비뚤게 자른 밑단과 비뚤게 단 덧댐을 두고, 재서 찾고 옷본에 되옮긴다."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from drawsmith.cloth import garment
from drawsmith.cloth.figure import Figure
from drawsmith.cloth.drape import drape
from drawsmith.cloth.fit import FORMAT, Fit, check, hull
from drawsmith.cloth.garment import GarmentError
from drawsmith.cloth.mark import sides
from drawsmith.cloth.pattern import sew
from drawsmith.cloth.wear import led
from drawsmith.cloth.worn import Worn
from tests.test_cloth import RIG, body
from tests.test_figure import run
from tests.test_tailor import OPEN

LEAN = np.radians(-14)


def tilted(x: float, y: float) -> list:
    """덧댐의 가운데에서 14도 돌린 자리."""
    c, s = np.cos(LEAN), np.sin(LEAN)
    return [.11 + c * x - s * y, 1.12 + s * x + c * y]


CROOKED = copy.deepcopy(OPEN)
CROOKED["fabric"] = "jersey"
CROOKED["panels"]["front"]["edges"]["hem"] = [[0.01, 1.0], [0.21, 0.95]]
CROOKED["panels"]["front"]["edges"]["open"] = [[0.01, 1.44], [0.01, 1.0]]
CROOKED["patches"] = [{"panel": "front", "top": [tilted(-.035, .04), tilted(.035, .04)], "bottom": [tilted(-.035, -.04), tilted(.035, -.04)], "rows": [{"in": 0.002}], "stiff": 4}]
CROOKED["hold"] = [{"panel": k, "along": "shoulder", "wide": 0.03, "pin": True} for k in ("front", "back")]      # 둥근 몸에는 어깨가 없어 흘러내린다
LEVEL, FLAT = {"do": "level", "max": 4, "why": "입구는 수평이다"}, {"do": "flat", "along": ["front.hem"], "max": .02}
UPRIGHT = {"do": "upright", "along": "front.open", "max": 3, "from": 1.05, "to": 1.3, "apart": [[1.0, .13], [1.4, .13]], "even": .02}


def checks(*items) -> dict:
    return {"format": FORMAT, "items": list(items)}


class Reading(unittest.TestCase):
    def bad(self, d) -> str:
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / "c.json").write_text(json.dumps(d))
            with self.assertRaises(GarmentError) as e:
                check(Path(t) / "c.json")
        return e.exception.where

    def test_mistakes_are_named(self):
        self.assertEqual(self.bad({"format": "drawsmith.tailor/1"}), "format")
        self.assertEqual(self.bad(checks(LEVEL, {"do": "pretty"})), "items[1]")
        self.assertEqual(self.bad(checks({"do": "level"})), "items[0].max")
        self.assertEqual(self.bad(checks({**LEVEL, "colour": 1})), "items[0]")

    def test_hull(self):
        inside = np.random.default_rng(1).uniform(.1, .9, (50, 2))
        self.assertAlmostEqual(hull(np.r_[[[0, 0], [1, 0], [1, 1], [0, 1]], inside]), 4)


class Fitting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        for name, d in (("rig", RIG), ("body", body()), ("vest", CROOKED)):
            (cls.dir / f"{name}.json").write_text(json.dumps(d))
        code, out = run("wear", str(cls.dir / "vest.json"), "--on", str(cls.dir / "body.json"), "-o", str(cls.dir / "vest.npz"))
        if code:
            raise AssertionError(out)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def fit(self, garment_: str, *items, more=()) -> tuple[int, list]:
        (self.dir / "checks.json").write_text(json.dumps(checks(*items)))
        code, out = run("fit", str(self.dir / garment_), "--worn", str(self.dir / "vest.npz"), "--on", str(self.dir / "body.json"), "--with", str(self.dir / "checks.json"), *more, "--json")
        return code, json.loads(out)["checks"]

    def measure(self) -> Fit:
        g = garment.read(self.dir / "marked.json")
        return Fit(g, Worn(dict(np.load(self.dir / "vest.npz"))), Figure(self.dir / "body.json", g["rig"]))

    def test_crooked_patch_is_found_and_marked_straight(self):
        code, rows = self.fit("vest.json", LEVEL, more=("--mark", str(self.dir / "marked.json")))
        self.assertEqual(code, 1)
        self.assertEqual([r["ok"] for r in rows], [False, False])
        self.assertEqual(rows[0]["why"], "입구는 수평이다")
        self.assertGreater(min(r["value"] for r in rows), 8)
        code, rows = self.fit("marked.json", LEVEL)                       # 같은 옷 위에서 새 자리를 재면 바르다
        self.assertEqual(code, 0, rows)
        was, now = (np.array(json.loads((self.dir / k).read_text())["patches"][0]["top"]) for k in ("vest.json", "marked.json"))
        self.assertAlmostEqual(np.linalg.norm(was[1] - was[0]), np.linalg.norm(now[1] - now[0]), 3)

    def test_slanted_hem_is_marked_level(self):
        code, rows = self.fit("vest.json", FLAT, more=("--mark", str(self.dir / "marked.json")))
        self.assertEqual(code, 1)
        self.assertGreater(rows[0]["value"], .035)
        f, d = self.measure(), json.loads((self.dir / "marked.json").read_text())["panels"]["front"]["edges"]
        self.assertLess(np.ptp(f.at(0, d["hem"])[:, 2]), .012)
        self.assertEqual(d["hem"][0], d["open"][-1])                      # 이웃한 끝과 이어져 있다
        self.assertEqual(d["hem"][-1], d["side"][0])
        half = str(self.dir / "half.json")
        self.fit("vest.json", FLAT, more=("--mark", half, "--part", "0.5"))
        half = json.loads(Path(half).read_text())["panels"]["front"]["edges"]["open"][-1][1]
        self.assertAlmostEqual(half, (1.0 + d["open"][-1][1]) / 2, 3)

    def test_open_edges_are_set_apart(self):
        self.fit("vest.json", UPRIGHT, more=("--mark", str(self.dir / "marked.json")))
        f, d = self.measure(), json.loads((self.dir / "marked.json").read_text())["panels"]["front"]["edges"]["open"]
        x = sides(f, "front", np.linspace(*[np.array(p) for p in (d[0], d[-1])], 9)[4:8])[0][:, 0]                  # 좌우의 평균
        self.assertLess(np.abs(x - .065).max(), .01)

    def test_hands_lead_the_cloth_and_let_go(self):
        n, h = 9, .02
        u, v = (a.reshape(-1) * h for a in np.meshgrid(np.arange(n), np.arange(n), indexing="ij"))
        x = np.c_[u, v, np.full(n * n, .012)]
        i = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).reshape(-1)
        t = np.r_[np.c_[i, i + n, i + 1], np.c_[i + 1, i + n, i + n + 1]]
        lo, size = np.array([-.3, -.3, -.05, .01]), (80, 80, 20)
        flat = np.broadcast_to(lo[2] + .01 * np.arange(20) - .005, size).copy()                                    # 평평한 상 위의 천 한 장
        work = {"weight": .3, "stretch": 300, "shear": 30, "stiff": 1e-5, "friction": .1, "crease": 0, "seconds": 3, "space": h, "thick": .002}
        lead = np.where(v < .1, u + .06, np.nan)
        end = [drape(x, t, np.c_[u, v][t], np.zeros(n * n, int), np.ones((len(t), 2)), (lo, size, flat), work, k)[0] for k in (None, lead)]
        self.assertLess(np.abs(end[0][:, 0] - u).mean(), .005)
        self.assertAlmostEqual((end[1][:, 0] - u).mean(), .05, delta=.02)      # 손을 뗀 뒤에도 옮긴 자리에 머문다

    def test_hands_know_where_each_side_goes(self):
        d = copy.deepcopy(CROOKED)
        d["hold"] = [{"panel": "front", "along": "open", "wide": .02, "apart": [[1.0, .1], [1.4, .14]]}]
        (self.dir / "led.json").write_text(json.dumps(d))
        s = sew(garment.read(self.dir / "led.json"), .03)
        x = led(garment.read(self.dir / "led.json"), s)
        for p, ids in zip(s.panels, s.ids):
            on = np.isfinite(x[ids])
            self.assertEqual(on.any(), p.name.startswith("front"))
            if on.any():
                side = -1 if p.name.endswith("~") else 1
                self.assertTrue(((x[ids][on] * side > .049) & (x[ids][on] * side < .095)).all())

    def test_open_edge_rolls_outward(self):
        (self.dir / "turn.json").write_text(json.dumps({"format": "drawsmith.tailor/1", "steps": [{"do": "turn", "along": "front.open", "from": 1.2, "wide": .05, "angle": 90}]}))
        code, out = run("tailor", str(self.dir / "vest.npz"), "--with", str(self.dir / "turn.json"), "-o", str(self.dir / "turned.npz"))
        self.assertEqual(code, 0, out)
        was, now = (Worn(dict(np.load(self.dir / f"{k}.npz"))) for k in ("vest", "turned"))
        for key in ("front.open", "front~.open"):
            i = was.edges[key]
            away = ((now.x[i] - was.x[i]) * was.normals[i]).sum(1)[np.argsort(was.x[i, 2])]
            self.assertGreater(away[-3:].mean(), .012)                    # 위는 밖으로 젖혀지고
            self.assertLess(np.abs(away[:4]).max(), .001)                 # 아래는 그대로다
        l = lambda w: np.linalg.norm(w.x[w.t[:, 0]] - w.x[w.t[:, 1]], axis=1)
        self.assertLess(np.percentile(np.abs(l(now) / l(was) - 1), 99), .15)      # 말되 늘이지 않는다

    def test_room_around_the_body(self):
        code, rows = self.fit("vest.json", {"do": "ease", "panels": ["front", "back"], "open": "front.open", "at": [1.15], "min": 0, "max": .5})
        self.assertEqual(code, 0, rows)
        code, rows = self.fit("vest.json", {"do": "girth", "along": ["front.hem", "back.hem"], "min": 0.05, "max": 1})
        self.assertEqual(code, 0, rows)
        self.assertEqual(self.fit("vest.json", {"do": "girth", "along": ["front.hem", "back.hem"], "max": 0.02})[0], 1)
        code, rows = self.fit("vest.json", {"do": "around", "along": ["back.neck"], "up": 0, "max": .001, "why": "뜬다"})
        self.assertEqual((code, rows[0]["ok"]), (1, False))

    def test_what_pokes_through_is_found(self):
        limit = {"do": "clear", "max": .008}
        self.assertEqual(self.fit("vest.json", limit)[0], 0)
        z = dict(np.load(self.dir / "vest.npz"))
        for k in [k for k in z if k.startswith("tri:")]:
            z[k] = z[k] * np.array([.8, .8, 1], "f4")                            # 살 속으로 오그라든 옷
        w = Worn(dict(np.load(self.dir / "vest.npz")))
        rim = w.x[np.unique(np.concatenate(list(w.edges.values())))]
        far = np.linalg.norm(w.x[:, None] - rim[None], axis=2).min(1)
        i = int(far.argmax())                                                 # 옷의 끝에서 가장 먼 자리
        n = w.normals[i]
        side = np.cross(n, [0, 0, 1])
        for name, out in (("inside", -.01), ("outside", .015)):                 # 천의 안과 밖에 놓인 신발의 겉 한 조각
            p = w.x[i] + n * out + np.array([[0, 0, 0], side * .004, [0, 0, .004]])
            np.savez(self.dir / f"{name}.npz", **{"tri:upper": p[None].astype("f4"), "round:upper": np.tile(n, 3)[None].astype("f4")})
        self.assertEqual(self.fit("vest.json", limit, more=("--over", str(self.dir / "inside.npz")))[0], 0)
        code, rows = self.fit("vest.json", limit, more=("--over", str(self.dir / "outside.npz")))
        self.assertEqual((code, [r["ok"] for r in rows]), (1, [True, False]))
        self.assertAlmostEqual(rows[1]["value"], .015, delta=.003)
        good = (self.dir / "vest.npz").read_bytes()
        try:
            np.savez(self.dir / "vest.npz", **z)
            code, rows = self.fit("vest.json", limit)
        finally:
            (self.dir / "vest.npz").write_bytes(good)
        self.assertEqual((code, rows[0]["ok"]), (1, False))


if __name__ == "__main__":
    unittest.main()
