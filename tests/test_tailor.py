"""입힌 옷의 손질 (D-45). 앞이 열린 조끼 하나를 입혀 늘어뜨리고, 바래게 하고, 깃을 달고, 속의 색을 비춘다."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from drawsmith.cloth import tailor
from drawsmith.cloth.crease import crease
from drawsmith.cloth.fade import fade
from drawsmith.cloth.garment import GarmentError
from drawsmith.cloth.hang import cover
from drawsmith.cloth.worn import Worn
from tests.test_cloth import RIG, VEST, body
from tests.test_figure import run

OPEN = copy.deepcopy(VEST)
"""앞이 열린 가죽 조끼."""
OPEN["fabric"] = "leather"
OPEN["panels"]["front"].pop("fold")
OPEN["panels"]["front"]["edges"]["neck"] = [[0.07, 1.5], [0.05, 1.45], [0.01, 1.44]]
OPEN["panels"]["front"]["edges"]["hem"] = [[0.01, 0.95], [0.21, 0.95]]
OPEN["panels"]["front"]["edges"]["open"] = [[0.01, 1.44], [0.01, 0.95]]
OPEN["panels"]["front"]["outline"].append("open")
OPEN.update(hold=[], ridges=[], stitches=[], patches=[], studs=[])
HANG = {"do": "hang", "held": 1.35, "free": 1.25, "seconds": 0.3, "extra": [[0.95, 0], [1.1, 0.03], [1.25, 0]]}
FADE = {"do": "fade", "areas": [{"panel": "front", "high": [[1.0, 0], [1.1, 0.8], [1.2, 0.8], [1.3, 0]], "across": [[0, 0], [0.5, 1], [1, 0]]}],
        "folds": {"high": [[0.95, 1], [1.4, 1]]}}
COLLAR = {"do": "collar", "along": ["front.neck", "back.neck"], "stand": 0.03, "leaf": 0.035, "seconds": 0.6}
CORE = {"do": "core", "materials": ["fabric"], "skin": [0.003, 0.003, 0.003], "core": [0.1, 0.04, 0.02]}


def steps(*s, **more) -> dict:
    return {"format": tailor.FORMAT, "rig": "rig.json", "steps": list(s), **more}


class Sleeve:
    """곧은 소매 하나와 그 속의 팔: 조각 하나를 둥글게 말아 안쪽에서 꿰맨 통."""
    LONG, ROUND = 0.5, 0.36

    def __init__(self):
        m, n = 63, 45
        s, y = np.meshgrid(np.linspace(0, self.ROUND, n + 1), np.linspace(0, self.LONG, m), indexing="xy")
        a, r = s / self.ROUND * 2 * np.pi, self.ROUND / 2 / np.pi
        x = np.stack([-r * np.cos(a), -r * np.sin(a), y], -1)
        i = np.arange(m * (n + 1)).reshape(m, n + 1)
        q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
        t = np.r_[q[:, [0, 1, 2]], q[:, [0, 2, 3]]]
        sheet = np.stack([s, y], -1).reshape(-1, 2)
        way = np.stack([-np.cos(a), -np.sin(a), 0 * a], -1).reshape(-1, 3)
        tone = np.c_[sheet + [2, 1], np.zeros(len(sheet))]
        self.arrays = {"drape_x": x.reshape(-1, 3), "drape_t": t, "drape_s": sheet[t], "drape_p": np.zeros(len(t), int),
                       "sewn": np.array(json.dumps({"panels": ["sleeve"], "edges": {}})), "materials": np.array("{}"),
                       "tri:fabric": x.reshape(-1, 3)[t].astype("f4"), "round:fabric": np.concatenate([way[t].reshape(-1, 9), tone[t].reshape(-1, 9)], 1).astype("f4")}

    def joint(self, name: str) -> np.ndarray:
        return np.array([0, 0, {"shoulder.left": self.LONG, "elbow.left": self.LONG * .5, "wrist.left": 0.}[name]])

    def field(self, lo, hi, memory) -> tuple:
        size = np.ceil((hi - lo) / .01).astype(int) + 1
        x, y, _ = np.meshgrid(*(lo[k] + .01 * np.arange(size[k]) for k in range(3)), indexing="ij")
        return np.r_[lo, .01], size, np.float32(np.hypot(x, y) - .042)


class Reading(unittest.TestCase):
    def bad(self, d) -> str:
        with self.assertRaises(GarmentError) as e:
            tailor.check(d)
        return e.exception.where

    def test_mistakes_are_named(self):
        self.assertEqual(self.bad({"format": "drawsmith.garment/1"}), "format")
        self.assertEqual(self.bad(steps({"do": "wash"})), "steps[0]")
        self.assertEqual(self.bad(steps(FADE, {**CORE, "colour": 1})), "steps[1]")
        self.assertEqual(self.bad(steps({**HANG, "free": 1.4})), "steps[0]")
        self.assertEqual(self.bad(steps({**FADE, "areas": [{"panel": "front"}]})), "steps[0].areas[0].high")


class Tailor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        for name, d in (("rig", RIG), ("body", body()), ("knit", {**VEST, "stitches": [], "studs": [], "patches": []}), ("open", OPEN)):
            (cls.dir / f"{name}.json").write_text(json.dumps(d))
        for name in ("knit", "open"):
            code, out = run("wear", str(cls.dir / f"{name}.json"), "--on", str(cls.dir / "body.json"), "-o", str(cls.dir / f"{name}.npz"))
            if code:
                raise AssertionError(out)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def tailor(self, worn: str, d: dict, *more) -> tuple[int, dict, dict]:
        (self.dir / "do.json").write_text(json.dumps(d))
        code, out = run("tailor", str(self.dir / f"{worn}.npz"), "--with", str(self.dir / "do.json"), *more, "-o", str(self.dir / "done.npz"), "--json")
        return code, json.loads(out), dict(np.load(self.dir / "done.npz")) if code == 0 else {}

    def on(self) -> tuple:
        return "--on", str(self.dir / "body.json")

    def test_hang_moves_only_what_is_let_go(self):
        code, out, z = self.tailor("knit", steps(HANG), *self.on())
        self.assertEqual(code, 0, out)
        was = np.load(self.dir / "knit.npz")["drape_x"]
        moved = np.linalg.norm(z["drape_x"] - was, axis=1)
        self.assertLess(moved[was[:, 2] > 1.38].max(), 0.002)
        self.assertGreater(moved[was[:, 2] < 1.15].max(), 0.003)
        self.assertLess(moved.max(), 0.08)
        self.assertTrue(np.isfinite(z["tri:fabric"]).all())
        self.assertEqual({k: (v == self.tailor("knit", steps(HANG), *self.on())[2][k]).all() for k, v in z.items() if k == "drape_x"}, {"drape_x": True})

    def test_cloth_covers_what_pokes_through(self):
        w = Worn(dict(np.load(self.dir / "knit.npz")))
        i = np.argmin(np.linalg.norm(w.x - w.x[np.abs(w.x[:, 2] - 1.15) < 0.02][0], axis=1))
        p, n = w.x[i], w.normals[i]
        over = [{"tri:lace": np.tile(p + n * 0.004, (3, 1))[None]}]
        y = cover(w, w.x, over, np.zeros(0, int), np.ones(len(w.x), bool))
        self.assertGreater(((y[i] - p) @ n), 0.0055)
        self.assertLess(np.abs(y - w.x)[np.linalg.norm(w.x - p, axis=1) > 0.1 * 4].max(initial=0), 1e-9)

    def test_fade_wears_where_it_is_told(self):
        a = dict(np.load(self.dir / "knit.npz"))
        was, before = Worn(a).corners("fabric"), a["round:fabric"][:, 9:].reshape(-1, 3, 3)[..., 2]
        code, out, z = self.tailor("knit", steps({k: v for k, v in FADE.items() if k != "folds"}))
        self.assertEqual(code, 0, out)
        worn = z["round:fabric"][:, 9:].reshape(-1, 3, 3)[..., 2]
        front = np.isin(was["panel"], [i for i, k in enumerate(json.loads(str(z["sewn"]))["panels"]) if k.startswith("front")])[:, None]
        middle = front & (np.abs(was["height"] - 1.15) < 0.03) & (np.abs(was["across"] - 0.5) < 0.1)
        self.assertGreater(worn[middle].mean(), 0.35)
        self.assertLess(np.abs(worn - before)[~front[:, 0]].mean(), 0.05)

    def test_folds_wear_on_the_ridge(self):
        w = Worn(dict(np.load(self.dir / "knit.npz")))
        wave = np.sin(w.x[:, 2] * 2 * np.pi / 0.18)
        w.reshape(w.x + w.normals * 0.012 * wave[:, None])
        before = w.arrays["round:fabric"][:, [11, 14, 17]].mean(1)
        fade(w, {"folds": FADE["folds"]})
        gain = w.arrays["round:fabric"][:, [11, 14, 17]].mean(1) - before
        z = w.arrays["tri:fabric"][..., 2].mean(1)
        high, body_ = np.sin(z * 2 * np.pi / 0.18), (z > 1.05) & (z < 1.3)
        self.assertGreater(gain[body_ & (high > 0.9)].mean(), gain[body_ & (high < -0.9)].mean() + 0.04)

    def test_bending_leaves_creases_at_the_joint(self):
        arm = Sleeve()
        w = Worn(dict(arm.arrays))
        out = crease(w, {"tubes": [{"panels": ["sleeve"], "along": ["shoulder", "elbow", "wrist"], "side": "left", "acts": [{"flex": [95]}]}], "stiff": .4}, arm)
        self.assertGreater(out["high"][1], 0.8)                              # 1 mm쯤 솟은 접힘이 있고
        press, y = w.arrays["press:fabric"], w.corners("fabric")["height"]
        near, far = np.abs(y - .25) < .06, np.abs(y - .25) > .15
        self.assertGreater(np.abs(press[:, 3:][near]).mean(), 3 * np.abs(press[:, 3:][far]).mean())      # 굽은 자리에 모인다
        lit = w.arrays["tri:fabric"].reshape(-1, 3)
        self.assertGreater(np.abs(np.linalg.norm(lit[:, :2], axis=1) - Sleeve.ROUND / 2 / np.pi).max(), 0.0008)
        before = w.arrays["round:fabric"][:, [11, 14, 17]].copy()
        fade(w, {"grain": 0, "folds": {"high": [[0, 1], [1, 1]]}})
        gain, top = w.arrays["round:fabric"][:, [11, 14, 17]] - before, press[:, :3]
        self.assertGreater(gain[top > .2].mean(), gain[top < .01].mean() + .08)                            # 접힌 등만 희어진다

    def test_sitting_many_times_leaves_many_faint_folds(self):
        arm = Sleeve()
        lit = {}
        for times in (1, 4):
            w = Worn(dict(arm.arrays))
            crease(w, {"tubes": [{"panels": ["sleeve"], "along": ["shoulder", "elbow", "wrist"], "side": "left", "acts": [{"flex": [95], "times": times, "vary": 9}]}]}, arm)
            press = w.arrays["press:fabric"]
            lit[times] = (press[:, :3] > .05).mean()
            self.assertLess(np.abs(press[:, 3:]).max(), .0145 * .31)         # 겹쳐도 접힘 하나보다 높지 않다
        self.assertGreater(lit[4], 1.5 * lit[1])

    def test_acts_are_known(self):
        code, out, _ = self.tailor("knit", steps({"do": "crease", "tubes": [{"panels": ["front"], "along": ["shoulder"], "acts": [{"flex": [9], "time": 3}]}]}), *self.on())
        self.assertEqual((code, out["where"]), (1, "steps[0].tubes.acts"))

    def test_layered_cloth_does_not_fold(self):
        arm, tall = Sleeve(), {"high": [[0, 1], [1, 1]]}
        tube = {"panels": ["sleeve"], "along": ["shoulder", "elbow", "wrist"], "side": "left", "acts": [{"flex": [95]}]}
        whole, patched = Worn(dict(arm.arrays)), Worn(dict(arm.arrays))
        q = whole.corners("fabric")
        lo, hi = q["sheet"].min() - .01, q["sheet"].max() + .01
        crease(whole, {"tubes": [tube], "straight": .03}, arm)
        crease(patched, {"tubes": [tube | {"layered": [{"panel": "sleeve", "inside": [[lo, .2], [hi, .2], [hi, .3], [lo, .3]]}]}], "straight": .03}, arm)
        at = np.abs(q["height"] - .25) < .035                                # 덧댄 자리의 한가운데
        self.assertGreater(np.abs(whole.arrays["press:fabric"][:, 3:][at]).max(), 1e-3)
        self.assertLess(np.abs(patched.arrays["press:fabric"][:, 3:][at]).max(), 1e-3)

    def test_acts_name_every_joint(self):
        arm = Sleeve()
        with self.assertRaises(GarmentError) as e:
            crease(Worn(dict(arm.arrays)), {"tubes": [{"panels": ["sleeve"], "along": ["shoulder", "elbow", "wrist"], "side": "left", "acts": [{"flex": [95, 10]}]}]}, arm)
        self.assertEqual(e.exception.where, "acts.flex")

    def test_collar_is_one_folded_sheet(self):
        code, out, z = self.tailor("open", steps(COLLAR), *self.on())
        self.assertEqual(code, 0, out)
        new = z["tri:fabric"][len(np.load(self.dir / "open.npz")["tri:fabric"]):].reshape(-1, 3)
        self.assertGreater(len(new), 3000)
        self.assertGreater(out["steps"][0]["high"], 20)                      # 섰다가 (mm)
        self.assertLess(out["steps"][0]["high"], 45)                         # 접혀 내려온다. 접히지 않으면 60을 넘는다
        self.assertTrue(len(z["ends:thread-gold"]))

    def test_collar_needs_an_open_front(self):
        code, out, _ = self.tailor("knit", steps(COLLAR), *self.on())
        self.assertEqual((code, out["where"]), (1, "along"))

    def test_core_shows_only_where_it_is_worn_or_bent(self):
        code, out, z = self.tailor("open", steps(COLLAR, CORE), *self.on())
        self.assertEqual(code, 0, out)
        red = (z["round:fabric"][:, 9:].reshape(-1, 3, 3) * [0.1, 0.04, 0.02])[..., 0].mean(1)
        self.assertLess(np.median(red), 0.006)                               # 평평한 면은 겉의 색
        self.assertGreater(red.max(), 0.03)
        self.assertEqual(self.tailor("knit", steps(CORE))[1]["where"], "core.materials")

    def test_wrong_files(self):
        self.assertEqual(self.tailor("open", steps(COLLAR))[1]["where"], "--on")
        self.assertEqual(self.tailor("open", steps(CORE, look={"silk": {}}))[1]["where"], "look")
        self.assertEqual(self.tailor("none", steps(CORE))[0], 1)


if __name__ == "__main__":
    unittest.main()
