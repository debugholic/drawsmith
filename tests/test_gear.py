"""몸과 옷에 맞추어 짓는 띠, 매단 것, 보호대, 장화와 그에 눌리고 끼운 옷 (D-56)."""
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import numpy as np

from drawsmith import cli
from drawsmith.cloth import gear, hang, stuff
from drawsmith.cloth.boot import boot
from drawsmith.cloth.garment import GarmentError
from drawsmith.cloth.worn import Worn
from drawsmith.light import engine
from drawsmith.light import object as thing
from tests.test_object import volume
from tests.test_tailor import Sleeve

COLORS = {k: {"color": [0.1, 0.1, 0.1]} for k in ("belt", "brass", "hole", "boot", "sole")}
STICK = {"format": thing.FORMAT, "unit": 0.01, "materials": {"steel": {"color": [0.4, 0.4, 0.4]}}, "parts": [
    {"make": "loft", "material": "steel", "rows": [[0, 1, 2], [40, 1, 2]]},
    {"make": "box", "material": "steel", "size": [1, 1, 1], "at": [0, 5, 10], "turn": [10, 20, 30], "copies": [{}, {"at": [0, 0, 20], "turn": [0, 0, 90]}]}]}
FOOT = {"above": "knee", "hinge": "ankle", "heel": "heel", "toe": "toe", "ball": ["ball"]}


def skin(rows) -> tuple[np.ndarray, np.ndarray]:
    """둘레의 줄들을 이은 겉(m). 줄마다 점의 수가 같다."""
    p = np.asarray(rows, float) / 100
    m, n = p.shape[:2]
    i = np.arange((m - 1) * n)
    j = i // n * n + (i + 1) % n
    return p.reshape(-1, 3), np.concatenate([np.c_[i, j, j + n], np.c_[i, j + n, i + n]])


class Leg:
    """한쪽 다리와 발. 앞은 -y다."""

    def __init__(self):
        a, rows = np.linspace(0, 2 * np.pi, 48, endpoint=False), []
        ring = lambda c, u, v, x, y: np.array(c) + np.cos(a)[:, None] * np.array(u, float) * x + np.sin(a)[:, None] * np.array(v, float) * y
        for h in np.linspace(55, 9, 47):
            r = np.interp(h, [9, 30, 55], [3.6, 5.6, 5.4])
            rows.append(ring([0, 0, h], [1, 0, 0], [0, 1, 0], r, r))
        for t in np.radians(np.linspace(0, 90, 14)[1:]):
            rows.append(ring([0, -2 * np.sin(t), 9 - 5 * np.sin(t)], [1, 0, 0], [0, np.cos(t), np.sin(t)], 3.6 + 0.4 * np.sin(t), 3.6 + 0.4 * np.sin(t)))
        for y in np.linspace(-2.5, -20, 36):
            k = np.sqrt(max(1 - max((-y - 15) / 5.1, 0)**2, 0.01))
            rows.append(ring([0, y, 4 - 2 * min((-y - 2) / 14, 1)], [1, 0, 0], [0, 0, 1], 4.2 * k, (4 - 2 * min((-y - 2) / 14, 1)) * 0.98 * k))
        v, t = skin(rows)
        low = (v[:, 2] < 0.08) & (v[:, 1] > -0.03)
        v[low, 1] += 0.025 * (1 - v[low, 2] / 0.08)
        self.parts, self.rig = {"body": (v, t)}, {}
        self.joints = {"knee": [0, 0, 0.52], "ankle": [0, 0, 0.09], "heel": [0, 0.055, 0.02], "toe": [0, -0.2, 0.02], "ball": [0, -0.13, 0.02]}

    def joint(self, name):
        return np.array(self.joints[name], float)


class Post:
    """기둥 하나를 감싼 천 (반지름 15 cm)."""

    def __init__(self, r=0.15):
        a, z = np.meshgrid(np.linspace(0, 2 * np.pi, 120, endpoint=False), np.linspace(0.8, 1.2, 80))
        rows = np.stack([r * np.cos(a), r * np.sin(a), z], -1) * 100
        self.v, self.t = skin(rows)

    def arrays(self) -> dict:
        n = len(self.t)
        way = self.v[self.t] * [1, 1, 0] / np.linalg.norm(self.v[self.t][..., :2], axis=2, keepdims=True)
        return {"format": np.array("drawsmith.worn/1"), "drape_x": self.v, "drape_t": self.t, "drape_s": np.zeros((n, 3, 2)), "drape_p": np.zeros(n, int), "sewn": np.array(json.dumps({"panels": ["body"], "edges": {}})),
                "materials": np.array("{}"), "tri:fabric": self.v[self.t].astype("f4"), "round:fabric": np.concatenate([way.reshape(n, 9), np.zeros((n, 9))], 1).astype("f4")}


BELT = {"make": "band", "name": "belt", "material": "belt", "at": [0, 0, 100], "wide": 4, "thick": 0.36, "sink": 0.3}


def spec(*parts) -> dict:
    return {"format": gear.FORMAT, "rig": "rig.json", "materials": COLORS, "parts": list(parts)}


class Placing(unittest.TestCase):
    def test_turns_are_read_back(self):
        for d in ([10, 20, 30], [-70, 5, 160], [30, 90, 0], [40, -90, 10]):
            np.testing.assert_allclose(thing.spin(thing.unspin(thing.spin(d))), thing.spin(d), atol=1e-6)

    def test_placed_file_is_the_same_thing_moved(self):
        r, at = thing.spin([35, -20, 70]), np.array([3.0, 4, 5])
        a = thing.shapes(STICK, "a")["steel"][0] * 100
        b = thing.shapes({**STICK, "parts": thing.placed(STICK, r, at, 0.01)}, "b")["steel"][0] * 100
        np.testing.assert_allclose(b, a @ r.T + at, atol=1e-3)
        with self.assertRaises(Exception):
            thing.placed({**STICK, "unit": 1}, r, at, 0.01)


class Bands(unittest.TestCase):
    def setUp(self):
        self.cloth = Post().v * 100

    def test_belt_lies_on_the_cloth(self):
        r = np.array(gear.Band(self.cloth, BELT, "").strip(np.linspace(-np.pi, np.pi, 90))["rows"])
        far = np.linalg.norm(r[..., :2], axis=2)
        self.assertAlmostEqual(far.max(), 15 - 0.3 + 0.36, delta=0.06)
        self.assertAlmostEqual(np.ptp(r[..., 2]), 4, delta=0.01)
        with self.assertRaises(GarmentError):
            gear.Band(self.cloth, {**BELT, "at": [0, 0, 300]}, "")

    def test_buckle_sits_in_front_and_the_tail_ends_where_it_is_told(self):
        b = gear.Band(self.cloth, BELT, "")
        tail, frame, *_ = gear.buckle(b, {"angle": 0, "material": "brass", "hole": "hole", "tail": 14, "holes": [4, 8], "keeper": 6})
        p = np.array(frame["path"])
        self.assertLess(p[:, 1].max(), -14)
        self.assertLess(abs(p[:, 0].mean()), 0.3)
        end = np.array(tail["rows"])[8, -1]
        self.assertAlmostEqual(np.arctan2(end[0], -end[1]) * 14.7, 14, delta=0.4)

    def test_strap_reaches_the_near_side(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "s.json").write_text(json.dumps(STICK), encoding="utf-8")
            to = gear.Put({"file": "s.json", "at": [25, 0, 105], "along": [0, 0, -1], "face": [1, 0, 0]}, Path(d))
        b = gear.Band(self.cloth, BELT, "")
        path = np.array(gear.strap(b, to, {"angle": 90, "at": [1, 0, 15], "material": "belt"})[0]["path"])
        np.testing.assert_allclose(path[-1], [24, 0, 90], atol=0.01)
        self.assertGreater(path[1, 0], 14.5)

    def test_guard_wraps_the_limb(self):
        a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        arm = Leg()
        arm.parts = {"body": skin([np.c_[60 + 4 * np.cos(a), 4 * np.sin(a), np.full(40, z)] for z in np.linspace(130, 100, 61)])}
        arm.joints = {"elbow": [0.6, 0, 1.28], "wrist": [0.6, 0, 1.02]}
        shell, belt = gear.guard(arm, {"material": "belt", "from": "elbow", "to": "wrist", "straps": [0.5], "gap": 0.1, "thick": 0.3})
        far = np.linalg.norm(np.array(shell["rows"])[5:-5, :, :2] - [60, 0], axis=2)
        self.assertLess(np.abs(far - 4.4).max(), 0.08)
        self.assertGreater(np.linalg.norm(np.array(belt["rows"])[..., :2] - [60, 0], axis=2).max(), 4.55)


    def test_guard_leaves_out_the_folded_upper_limb(self):
        a, arm, rows = np.linspace(0, 2 * np.pi, 40, endpoint=False), Leg(), []
        turn = np.r_[np.zeros(40), np.linspace(0, 150, 8), np.full(40, 150)]              # 윗마디에서 150도 접혀 올라온 아랫마디
        at = np.cumsum(np.c_[np.sin(np.radians(turn)), 0 * turn, -np.cos(np.radians(turn))] * 0.65, 0) + [40, 0, 130]
        for c, k in zip(at, np.radians(turn)):
            rows.append(c + 4 * (np.cos(a)[:, None] * [np.cos(k), 0, np.sin(k)] + np.sin(a)[:, None] * [0, 1, 0]))
        v, t = skin(rows)
        web = [[i * 40 + k, (88 - i) * 40 + k, (88 - i) * 40 + k + 1] for i in range(28, 40) for k in range(39)]                  # 접힌 안쪽의 살은 서로 이어져 있다
        arm.parts = {"body": (v, np.r_[t, web])}
        arm.joints = {"shoulder": at[0] / 100, "elbow": at[44] / 100, "wrist": at[-1] / 100}
        part = {"material": "belt", "from": "elbow", "to": "wrist", "between": [0.3, 0.9]}
        ring = lambda: np.array(gear.guard(arm, part)[0]["rows"])[2]
        most = lambda: np.linalg.norm(ring()[:, None] - ring()[None], axis=2).max()
        loose = most()
        arm.rig = {"tube": {"joints": ["shoulder", "elbow", "wrist"]}}
        self.assertLess(most(), 9.6)
        self.assertGreater(loose, 11)


class FirstUse(unittest.TestCase):
    def test_threads_translate_the_library_once(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict("os.environ", {"DRAW_WORK": tmp}):
            with ThreadPoolExecutor(4) as pool:                                        # 장화 두 짝을 함께 짓는 처음 쓰는 기계
                made = set(pool.map(engine.build, [hang.SOURCE] * 4))
            self.assertEqual([p.name for p in made], [p.name for p in (Path(tmp) / "light").iterdir()])


class Boots(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.leg = Leg()
        with ThreadPoolExecutor() as pool:
            cls.parts, cls.straight = pool.map(lambda k: boot(cls.leg, {"make": "boot", "material": "boot", "sole": "sole", "welt": "sole", "joints": FOOT, "high": 42, "slump": k}), (0.062, 0))
        cls.skin = np.array(cls.parts[0]["rows"])

    def test_boot_holds_the_foot(self):
        v, p = self.leg.parts["body"][0] * 100, self.skin.reshape(-1, 3)
        self.assertLess(p[:, 1].min(), v[:, 1].min())
        self.assertGreater(p[:, 0].max(), 5.5)
        self.assertAlmostEqual(self.skin[0, :, 2].mean(), 42, delta=1)
        low = min(np.array(q["rows"])[..., 2].min() for q in self.parts)
        self.assertLess(low, -0.3)

    def test_slack_leather_folds(self):
        bumps = lambda s: np.abs(np.diff(s[100:300:10], 2, axis=0)).mean()
        self.assertGreater(bumps(self.skin), 1.5 * bumps(np.array(self.straight[0]["rows"])))

    def test_says_what_is_wrong(self):
        for bad in ({"joints": {"above": "knee"}}, {"high": 20}, {"high": 90}):
            with self.assertRaises(GarmentError):
                boot(self.leg, {"make": "boot", "material": "boot", "joints": FOOT, **bad})


class Pressed(unittest.TestCase):
    def test_belt_sinks_the_cloth_and_puffs_beside_it(self):
        w = Worn(Post().arrays())
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "g.json").write_text(json.dumps(spec(BELT)), encoding="utf-8")
            stuff.press(w, {"gear": "g.json", "deep": 0.01, "soft": 0.03, "puff": 0.003}, Path(d), [])
        r, z = np.linalg.norm(w.x[:, :2], axis=1), w.x[:, 2]
        self.assertAlmostEqual(r[np.abs(z - 1) < 0.015].mean(), 0.14, delta=0.001)
        self.assertGreater(r.max(), 0.152)
        self.assertAlmostEqual(r[np.abs(z - 1) > 0.09].mean(), 0.15, delta=0.0005)
        near = np.linalg.norm(w.arrays["tri:fabric"].reshape(-1, 3)[:, :2], axis=1).min()
        self.assertAlmostEqual(near, 0.14, delta=0.002)


class Trouser(Sleeve):
    """장화 위로 내려온 통 하나와 그 속의 다리."""
    LONG, ROUND = 0.6, 0.5

    def __init__(self):
        super().__init__()
        self.parts = {}

    def lifted(self):
        return {}


class Stuffed(unittest.TestCase):
    def test_hem_goes_into_the_shaft(self):
        s = Trouser()
        a = np.linspace(0, 2 * np.pi, 97)
        shaft = [np.c_[6.5 * np.cos(a), 6.5 * np.sin(a), z - 0.8 * np.sin(a)] for z in np.linspace(30, 0, 60)]
        with tempfile.TemporaryDirectory() as d:
            net = {"make": "net", "material": "boot", "rows": np.round(shaft, 3).tolist()}
            (Path(d) / "b.json").write_text(json.dumps({"format": thing.FORMAT, "unit": 0.01, "parts": [net]}), encoding="utf-8")
            w = Worn(s.arrays)
            info = stuff.stuff(w, {"into": "b.json", "top": 0.55, "flare": 0.1, "seconds": 0.5}, s, Path(d))
        r = np.linalg.norm(w.x[:, :2], axis=1)
        self.assertLess(r[w.x[:, 2] < 0.26].max(), 0.065)
        self.assertGreater(r[(w.x[:, 2] > 0.4) & (w.x[:, 2] < 0.5)].mean(), 0.068)
        self.assertAlmostEqual(info["hems"][0]["shaft"], 2 * np.pi * 5.95, delta=0.8)


class Command(unittest.TestCase):
    def test_gear_writes_a_thing(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            post = Post()
            (d / "rig.json").write_text(json.dumps({"unit": 0.01}), encoding="utf-8")
            (d / "s.json").write_text(json.dumps(STICK), encoding="utf-8")
            v = np.stack([post.v[:, 0], post.v[:, 2], -post.v[:, 1]], 1) * 100
            (d / "b.json").write_text(json.dumps({"vertices": v.tolist(), "faces": post.t.tolist(), "joints": {}}), encoding="utf-8")
            np.savez(d / "c.npz", **post.arrays())
            g = spec({**BELT, "buckle": {"material": "brass"}}, {"make": "put", "name": "stick", "file": "s.json", "at": [25, 0, 110], "along": [0, 0, -1], "face": [1, 0, 0]},
                     {"make": "hang", "material": "belt", "from": "belt", "to": "stick", "angle": 90, "at": [1, 0, 15], "stud": "brass"})
            (d / "g.json").write_text(json.dumps(g), encoding="utf-8")
            args = ["gear", str(d / "g.json"), "--on", str(d / "b.json"), "--over", str(d / "c.npz"), "-o", str(d / "o.json"), "--json"]
            self.assertEqual(cli.main(args), 0)
            made = thing.shapes(thing.read(d / "o.json"), "o")
            self.assertEqual(set(made), {"belt", "brass", "steel"})
            g["parts"][2]["to"] = "sword"
            (d / "g.json").write_text(json.dumps(g), encoding="utf-8")
            self.assertEqual(cli.main(args), 1)


class Loft(unittest.TestCase):
    def test_loft_is_closed_and_keeps_its_size(self):
        d = {"format": thing.FORMAT, "unit": 1, "parts": [{"make": "loft", "material": "m", "rows": [[0, 1, 2], [0, 1, 2], [5, 1, 2], [5, 1, 2]]}]}
        self.assertAlmostEqual(volume(thing.shapes(d, "")["m"][0]), np.pi * 2 * 5, delta=0.2)
        d["parts"][0]["edge"] = [0.01, 0.01]
        self.assertAlmostEqual(volume(thing.shapes(d, "")["m"][0]), 40, delta=1.5)


if __name__ == "__main__":
    unittest.main()
