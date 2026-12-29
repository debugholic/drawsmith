"""입힌 옷의 손질 (D-45). 앞이 열린 조끼 하나를 입혀 늘어뜨리고, 바래게 하고, 깃을 달고, 속의 색을 비춘다."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from drawsmith.cloth import tailor
from drawsmith.cloth.collar import Skin
from drawsmith.cloth.crease import crease
from drawsmith.cloth.fade import fade
from drawsmith.cloth.garment import GarmentError
from drawsmith.cloth.hang import cover, firm, folded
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


HENLEY = copy.deepcopy(VEST)
"""앞이 조금 트인 셔츠. 트인 자리(slit)는 목둘레와 다른 가장자리다."""
HENLEY["panels"]["front"]["edges"].update(neck=[[0.07, 1.5], [0.04, 1.45], [0.005, 1.44]], slit=[[0.005, 1.44], [0, 1.36]])
HENLEY["panels"]["front"]["outline"].append("slit")
HENLEY.update(hold=[], ridges=[], stitches=[], patches=[], studs=[])
BAND = {"do": "band", "along": ["front.neck", "back.neck"], "high": 0.016}
PLACKET = {"do": "placket", "panel": "front", "slit": "slit", "low": 1.3, "wide": 0.028, "buttons": [1.42, 1.38, 1.34], "open": 1}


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
        for name, d in (("rig", RIG), ("body", body()), ("knit", {**VEST, "stitches": [], "studs": [], "patches": []}), ("open", OPEN), ("henley", HENLEY)):
            (cls.dir / f"{name}.json").write_text(json.dumps(d))
        for name in ("knit", "open", "henley"):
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

    def test_seam_falls_straight_and_folds_die_before_it(self):
        w = Worn(dict(np.load(self.dir / "knit.npz")))
        wave = np.c_[np.sin(w.x[:, 2] * 2 * np.pi / .12) * .012, np.zeros((len(w.x), 2))]
        y = w.x + wave
        got = y + firm(w, {"along": ["front.side"], "hold": 1, "wide": .03}, y)
        far = np.linalg.norm(w.x[:, None] - w.x[np.concatenate([v for k, v in w.edges.items() if k.startswith("front.side")])][None], axis=2).min(1)
        left = np.abs(got - w.x)[:, 0]
        self.assertLess(left[far < .005].mean(), .4 * np.abs(wave[far < .005, 0]).mean())
        self.assertGreater(left[far > .1].mean(), .8 * np.abs(wave[far > .1, 0]).mean())
        with self.assertRaises(GarmentError) as e:
            firm(w, {"along": ["front.none"]}, y)
        self.assertEqual(e.exception.where, "hang.firm.along")

    def test_turned_up_hem_bends_only_roundly(self):
        w = Worn(dict(np.load(self.dir / "knit.npz")))
        i = np.concatenate([v for k, v in w.edges.items() if "hem" in k])
        far = np.linalg.norm(w.x[:, None] - w.x[i][None], axis=2).min(1)
        y = w.x + np.random.default_rng(3).normal(0, .004, w.x.shape)
        got = folded(w, {"along": ["front.hem", "back.hem"], "wide": .06, "round": .08}, y)
        self.assertLess(np.abs(got - w.x)[far < .03].mean(), .6 * np.abs(y - w.x)[far < .03].mean())
        self.assertLess(np.abs(got - y)[far > .1].max(), 1e-9)

    def test_seam_wears_in_a_thin_broken_line(self):
        w = Worn(dict(np.load(self.dir / "knit.npz")))
        before = w.arrays["round:fabric"][:, [11, 14, 17]].astype(float)
        c = w.corners("fabric")
        fade(w, {"seams": [{"panel": "front", "edge": "outer", "high": [[.9, 1], [1.4, 1]], "wide": .004}]})
        gain = w.arrays["round:fabric"][:, [11, 14, 17]] - before
        front = np.isin(c["panel"], [i for i, k in enumerate(w.panels) if k.startswith("front")])[:, None] & (np.abs(c["height"] - 1.15) < .1)
        near, away = front & (c["outer"] < .012), front & (c["outer"] > .05)
        self.assertGreater(gain[near].mean(), gain[away].mean() + .02)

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

    def test_share_makes_the_same_folds_shallower(self):
        arm, lit = Sleeve(), {}
        for share in (1, .4):
            w = Worn(dict(arm.arrays))
            crease(w, {"tubes": [{"panels": ["sleeve"], "along": ["shoulder", "elbow", "wrist"], "side": "left", "acts": [{"flex": [95]}]}], "share": share}, arm)
            lit[share] = np.abs(w.arrays["press:fabric"][:, 3:]).ravel()
        self.assertAlmostEqual(lit[.4].max() / lit[1].max(), .4, delta=.05)
        self.assertGreater(np.corrcoef(lit[.4], lit[1])[0, 1], .95)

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

    def test_collar_can_carry_its_own_name(self):
        code, out, z = self.tailor("open", steps(COLLAR | {"material": "leaf", "like": "fabric"}), *self.on())
        self.assertEqual(code, 0, out)
        self.assertGreater(len(z["tri:leaf"]), 1000)
        self.assertEqual(len(z["tri:fabric"]), len(np.load(self.dir / "open.npz")["tri:fabric"]))
        self.assertEqual(self.tailor("open", steps(COLLAR | {"material": "leaf"}), *self.on())[0], 1)

    def test_collar_needs_an_open_front(self):
        code, out, _ = self.tailor("knit", steps(COLLAR), *self.on())
        self.assertEqual((code, out["where"]), (1, "along"))

    def test_band_reaches_the_end_of_the_placket(self):
        code, out, z = self.tailor("henley", steps(PLACKET, BAND), *self.on())
        self.assertEqual(code, 0, out)
        was = np.load(self.dir / "henley.npz")
        new = z["tri:fabric"][len(was["tri:fabric"]):]
        ring, strips = new[-out["steps"][1]["triangles"]:].reshape(-1, 3), new[:-out["steps"][1]["triangles"]].reshape(-1, 3)
        self.assertEqual(out["steps"][0]["buttons"], 3)
        front = lambda p: p[(p[:, 1] < 0) & (np.abs(p[:, 0]) < .03)]
        for s in (-1, 1):                                                    # 앞트임 띠의 앞 끝까지 온다. 목둘레에서 끝나면 띠의 폭만큼 모자란다
            self.assertLess((front(ring)[:, 0] * s).min() if s > 0 else -(front(ring)[:, 0]).max(), .006)
        low = strips[strips[:, 2] < strips[:, 2].min() + .01]                # 여민 아래에서는 두 겹이 한 폭으로 겹친다
        self.assertLess(np.ptp(low[:, 0]), .034)
        self.assertIn("tri:trim-shell", z)
        alone = self.tailor("henley", steps(BAND), *self.on())[1]["steps"][0]["long"]
        self.assertGreater(out["steps"][1]["long"], alone + .5)

    def test_band_and_placket_say_what_is_missing(self):
        self.assertEqual(self.tailor("henley", steps(BAND))[1]["where"], "--on")
        self.assertEqual(self.tailor("henley", steps({**PLACKET, "slit": "gap"}))[1]["where"], "placket.slit")
        self.assertEqual(self.tailor("henley", steps({**BAND, "material": "silk"}), *self.on())[1]["where"], "band.material")

    def test_strip_lies_on_the_cloth_and_the_next_one_on_it(self):
        band = {"do": "strip", "along": ["front.neck", "front.open"], "wide": 0.03, "material": "band", "color": [0.4, 0.1, 0.1]}
        strap = {"do": "strip", "path": [[0.125, -0.05, 1.4], [0.09, -0.1, 1.25], [0.04, -0.13, 1.1]], "wide": 0.04, "material": "strap", "lift": 0.002}
        w = Worn(dict(np.load(self.dir / "open.npz")))
        around = 0.42 / np.pi                                                 # 떨어진 모양은 컴퓨터마다 조금 달라, 옷본을 둥근 통에 그대로 두른다
        u, high = w.sheet[..., 0].ravel(), w.sheet[..., 1].ravel()
        part = np.repeat(w.part, 3)
        u, front = np.where(part == w.panels.index("front~"), -u, u), np.where(part == w.panels.index("back"), 1, -1)
        w.x[w.t.ravel()] = np.stack([around * np.sin(u / around), front * around * np.cos(u / around), high], 1)
        np.savez(self.dir / "round.npz", **{**w.arrays, "drape_x": np.float32(w.x)})
        code, out, z = self.tailor("round", steps(band, strap))
        self.assertEqual(code, 0, out)
        self.assertEqual(json.loads(str(z["materials"]))["band"]["color"], [0.4, 0.1, 0.1])
        cloth = Skin(w.x, w.normals, 8)
        for name in ("band", "strap"):
            p, n = z[f"tri:{name}"].reshape(-1, 3).astype(float), z[f"round:{name}"][:, :9].reshape(-1, 3)
            m, far = cloth.above(p)
            top = (m * n).sum(1) > .8                                         # 겉쪽 면은 천 위에 있고 멀리 뜨지 않는다
            self.assertGreater(np.percentile(far[top], 1), .001)
            self.assertLess(np.percentile(far[top], 95), .015)
        self.assertEqual(self.tailor("round", steps({**band, "along": ["front.none"]}))[1]["where"], "strip.along")
        self.assertEqual(self.tailor("round", steps({**band, "path": strap["path"]}))[1]["where"], "strip")
        self.assertEqual(self.tailor("round", steps({**band, "like": "silk"}))[1]["where"], "strip.like")

    def test_tucked_cloth_goes_inside_and_blouses_over(self):
        a = np.linspace(0, 2 * np.pi, 120, endpoint=False)
        ring = np.c_[.142 * np.sin(a), -.100 * np.cos(a), np.full(120, 1.05)]
        i = np.arange(120)
        t = np.stack([i, np.roll(i, -1), i + 120], 1)
        x = np.r_[ring, ring - [0, 0, .04]]
        np.savez(self.dir / "waist.npz", **{"format": np.load(self.dir / "knit.npz")["format"], "tri:fabric": x[t].astype("f4"), "round:fabric": np.zeros((120, 18), "f4"), "materials": np.array("{}"), "drape_x": x, "drape_t": t,
                                           "drape_s": np.zeros((120, 3, 2)), "drape_p": np.zeros(120, int), "sewn": np.array(json.dumps({"panels": ["skirt"], "edges": {"skirt.top": i.tolist()}}))})
        code, out, z = self.tailor("knit", steps({"do": "tuck", "into": ["skirt.top"]}), *self.on(), "--over", str(self.dir / "waist.npz"))
        self.assertEqual(code, 0, out)
        p = z["tri:fabric"].reshape(-1, 3)
        far = np.hypot(p[:, 0] / .142, p[:, 1] / .100)
        self.assertGreater(p[:, 2].min(), 1.05 - .03)                         # 속에 들어간 자락은 잘라 낸다
        self.assertLess(far[p[:, 2] < 1.048].max(), 1)
        self.assertGreater(np.median(far[(p[:, 2] > 1.07) & (p[:, 2] < 1.09)]), 1.02)
        self.assertEqual(self.tailor("knit", steps({"do": "tuck", "into": ["skirt.low"]}), *self.on(), "--over", str(self.dir / "waist.npz"))[1]["where"], "tuck.into")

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
