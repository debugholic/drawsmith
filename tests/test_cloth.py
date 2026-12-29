"""옷 입히기 (D-32). 몸은 길쭉한 공이고, 거친 천으로 조끼 하나를 입힌다."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from drawsmith.cloth import garment, line, mesh, pattern
from drawsmith.cloth.figure import Figure, coil_place, tube_place
from drawsmith.cloth.garment import GarmentError
from tests.test_figure import run
from tests.test_light import SCENE, ball


def side(y: float) -> list:
    return [[0, y], [0.21, y]]


UNIT = 0.25
RIG = {"format": "drawsmith.rig/1", "unit": UNIT, "trunk": {"joint": "tip", "reach": 0.02, "drop": 0.13, "half": 0.3}}
VEST = {"format": "drawsmith.garment/1", "rig": "rig.json", "fabric": "jersey", "size": 0.03, "seconds": 1.0,
        "panels": {k: {"on": "trunk", "roof": "shoulder", "face": k, "fold": True, "outer": ["side"],
                       "edges": {"hem": side(0.95), "side": [[0.21, 0.95], [0.21, 1.25]], "armhole": [[0.21, 1.25], [0.17, 1.35], [0.17, 1.46]],
                                 "shoulder": [[0.17, 1.46], [0.07, 1.5]], "neck": [[0.07, 1.5], [0.04, 1.45], [0, 1.44]]},
                       "outline": ["hem", "side", "armhole", "shoulder", "neck"]} for k in ("front", "back")},
        "seams": [["front.side", "back.side"], ["front.shoulder", "back.shoulder"]],
        "hold": [{"panel": "front", "along": "hem", "wide": 0.02, "stiff": 2}],
        "ridges": [{"panel": "front", "along": "neck", "high": 0.001, "wide": 0.018, "rib": 0.0023}, {"panel": "front", "along": "side", "open": True, "wide": 0.007}],
        "stitches": [{"panel": "front", "along": "hem", "at": [0.0165, 0.02], "thread": "white"}],
        "patches": [{"panel": "front", "side": "left", "top": [[0.05, 1.3], [0.12, 1.3]], "bottom": [[0.05, 1.22], [0.12, 1.22]], "rows": [{"in": 0.002}]}],
        "studs": [{"panel": "front", "at": [[0.0, 1.38]], "kind": "button"}]}


def body() -> dict:
    m = ball(24, 32)
    m["vertices"] = [[x * 0.16 / UNIT, (1.22 + y * 0.3) / UNIT, z * 0.11 / UNIT] for x, y, z in m["vertices"]]
    m["faces"] = [t for f in m["faces"] for t in ([f] if len(f) == 3 else [[f[0], f[1], f[2]], [f[0], f[2], f[3]]])]
    m["joints"] = {"tip": [0.17 / UNIT, 1.4 / UNIT, 0]}
    return m


class Reading(unittest.TestCase):
    def bad(self, change) -> str:
        d = copy.deepcopy(VEST)
        change(d)
        with self.assertRaises(GarmentError) as e:
            pattern.sew(garment.check(d), 0.05)
        return e.exception.where

    def test_mistakes_are_named(self):
        self.assertEqual(self.bad(lambda d: d.update(fabric="silk")), "fabric")
        self.assertEqual(self.bad(lambda d: d["stitches"][0].update(colour="red")), "stitches[0]")
        self.assertEqual(self.bad(lambda d: d["studs"][0].pop("at")), "studs[0].at")
        self.assertEqual(self.bad(lambda d: d["seams"].append(["front.side", "back.cuff"])), "seams[2]")
        self.assertEqual(self.bad(lambda d: d["panels"]["front"]["edges"].update(hem=side(0.90))), "panels.front")
        self.assertEqual(self.bad(lambda d: d["seams"].append(["front.hem", "back.shoulder"])), "seams[2]")

    def test_seams_close_the_garment(self):
        s = pattern.sew(garment.check(VEST), 0.03)
        e, _, count = mesh.edges(s.faces, s.count)
        self.assertLessEqual(count.max(), 2)
        rim = e[count == 1]                                         # 목, 소매 구멍 둘, 밑단: 네 고리
        near = {}
        for a, b in rim.tolist():
            near.setdefault(a, []).append(b)
            near.setdefault(b, []).append(a)
        self.assertEqual({len(v) for v in near.values()}, {2})
        loops, left = 0, set(near)
        while left:
            loops, go = loops + 1, [left.pop()]
            while go:
                go += [b for b in near[go.pop()] if b in left and not left.discard(b)]
        self.assertEqual(loops, 4)


class Surface(unittest.TestCase):
    def test_iron_flattens_ridges_down_the_cloth_but_keeps_folds_across(self):
        n = 60
        u, v = np.meshgrid(np.linspace(0, 0.3, n), np.linspace(0, 0.3, n))
        i = np.arange(n * n).reshape(n, n)
        t = np.concatenate([np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:]], -1).reshape(-1, 3), np.stack([i[:-1, :-1], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 3)])
        flat = np.c_[u.ravel(), v.ravel()]
        middle = (np.abs(flat - 0.15) < 0.08).all(1)
        left = []
        for a in (0, 1):
            x = np.c_[flat, 0.004 * np.sin(flat[:, a] * 2 * np.pi / 0.05)]
            left.append(np.abs(mesh.iron(x, t, flat[t], np.zeros(len(x), bool), 0.085)[middle, 2]).max() / 0.004)
        self.assertLess(left[0], 0.2)
        self.assertGreater(left[1], 0.85)

    def test_inside(self):
        square = np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]])
        self.assertEqual(line.inside(square, np.array([[0.5, 0.5], [1.5, 0.5], [0.5, -0.1]])).tolist(), [True, False, False])


class Stance(unittest.TestCase):
    def test_lifting_takes_off_only_the_last_limb(self):
        a = np.linspace(0, 2 * np.pi, 16, endpoint=False)

        def pipe(x: float, r: float, low: float, high: float) -> tuple:
            z = np.linspace(low, high, 41)
            i = np.arange(41 * 16).reshape(41, 16)
            q = np.stack([i[:-1], np.roll(i, -1, 1)[:-1], np.roll(i, -1, 1)[1:], i[1:]], -1).reshape(-1, 4)
            return np.array([[x + r * np.cos(t), r * np.sin(t), h] for h in z for t in a]), np.r_[q[:, :3], q[:, [0, 2, 3]]]

        pipes, v, t = [pipe(0, .15, .6, 1.5), pipe(.2, .04, .7, 1.4), pipe(-.2, .04, .7, 1.4)], [], []
        for x, f in pipes:
            t.append(f + sum(map(len, v)))
            v.append(x)
        f = Figure.__new__(Figure)
        f.rig, f.parts = {"tube": {"joints": ["a.left", "b.left", "c.left"]}}, {"body": (np.concatenate(v), np.concatenate(t))}
        f.joints = {f"{k}.{s}": np.array([x, 0, z]) for k, z in (("a", 1.4), ("b", 1.1), ("c", .8)) for s, x in (("left", .2), ("right", -.2))}
        x = f.lifted()["body"][0]
        limb = np.abs(x[:, 0]) > .155
        self.assertGreater(x[limb, 2].min(), 1.0)
        self.assertEqual((~limb).sum(), 41 * 16)

    def test_lifting_a_bent_limb_leaves_what_the_hand_rests_on(self):
        a, side, v, t = np.linspace(0, 2 * np.pi, 16, endpoint=False), np.array([0, 1, 0]), [], []
        joints = {"a": [.2, 0, 1.5], "b": [.4, 0, 1.3], "c": [.195, 0, 1.32]}
        path = {"trunk": [[0, 0, .6], [0, 0, 1.6]], "left": [joints["a"], joints["b"], joints["c"], [.19, 0, 1.32]]}
        for name, p in path.items():
            p, r = np.array(p, float), .15 if name == "trunk" else .04
            far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
            line_ = np.stack([np.interp(np.linspace(0, far[-1], 81), far, p[:, k]) for k in range(3)], 1)
            way = np.gradient(line_, axis=0)
            out = np.cross(side, way / np.linalg.norm(way, axis=1)[:, None])
            i = np.arange(81 * 16).reshape(81, 16)
            q = np.stack([i[:-1], np.roll(i, -1, 1)[:-1], np.roll(i, -1, 1)[1:], i[1:]], -1).reshape(-1, 4)
            t.append(np.r_[q[:, :3], q[:, [0, 2, 3]]] + sum(map(len, v)))
            v.append((line_[:, None] + r * (np.cos(a)[None, :, None] * out[:, None] + np.sin(a)[None, :, None] * side)).reshape(-1, 3))
        t = np.concatenate(t)
        f = Figure.__new__(Figure)
        f.rig, f.parts = {"tube": {"joints": ["a.left", "b.left", "c.left"], "other": ["a.left", "b.left", "c.left"]}}, {"body": (np.concatenate(v), t)}
        f.joints = {f"{k}.left": np.array(x) for k, x in joints.items()}
        x = f.lifted()["body"][0]
        kept = {tuple(p) for p in np.round(x, 6)}
        self.assertTrue(all(tuple(p) in kept for p in np.round(v[0], 6)))        # 손을 얹은 몸은 그대로다
        rings = [sum(tuple(p) in kept for p in ring) for ring in np.round(v[1], 6).reshape(81, 16, 3)]
        self.assertEqual(rings[:35], [16] * 35)                                   # 윗마디는 남고
        self.assertEqual(rings[65:], [0] * 16)                                    # 손은 걷힌다

    def test_leaning_pair_is_put_back_without_changing_its_width(self):
        a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        zs = np.linspace(0, 1, 101)
        v = np.array([[side * 0.1 + 0.03 * np.sin(np.pi * z) + 0.06 * np.cos(t), 0.06 * np.sin(t), z] for side in (1, -1) for z in zs for t in a])
        f = Figure.__new__(Figure)
        f.rig, f.parts = {"fork": {"reach": [0.2]}}, {"body": (v, None)}
        f.even(np.array([0.1, 0, 0.9]))
        w = f.parts["body"][0].reshape(2, 101, 40, 3)[:, 10:85]
        self.assertLess(np.abs(w[0, :, :, 0].max(1) + w[1, :, :, 0].min(1)).max(), 0.002)
        self.assertAlmostEqual(float(np.ptp(w[0, :, :, 0], axis=1).min()), 0.12, places=6)


class Tube(unittest.TestCase):
    """굽은 관절에 두른 통은 처음부터 끝까지 관절을 품는다."""
    LEFT = {"a": [0.2, 0, 1.4], "b": [0.24, 0, 1.12], "c": [0.26, -0.03, 0.9]}
    RIGHT = {"d": [-0.2, 0.02, 1.4], "e": [-0.24, 0, 1.12], "f": [-0.22, -0.12, 0.93]}

    def rings(self, rig: dict, mirror: bool) -> list:
        """관절마다 그 높이의 옷본 줄이 놓인 자리에서 관절까지의 거리."""
        fig = SimpleNamespace(rig={"tube": {"start": 0, **rig}}, joint=lambda k: np.array({**self.LEFT, **self.RIGHT}[k]))
        x, y = np.meshgrid(np.linspace(-0.12, 0.12, 41), np.linspace(-0.6, 0, 121))
        q = np.stack([x.ravel(), y.ravel()], 1)
        edge = np.array([[0.12, -0.6], [0.12, 0]])
        box = np.concatenate([np.stack([np.full(121, s * 0.12), np.linspace(-0.6, 0, 121)], 1) for s in (-1, 1)])
        p = SimpleNamespace(points=q, mirror=mirror, outline=box, edges={"under": edge}, data={"outer": ["under"]})
        out = tube_place(p, fig) * ([-1, 1, 1] if mirror else [1, 1, 1])
        rows = out.reshape(121, 41, 3)[:, :-1]
        return [np.linalg.norm(rows.mean(1) - v, axis=1).min() for v in (self.RIGHT if mirror else self.LEFT).values()]

    def test_goes_through_every_joint(self):
        self.assertLess(max(self.rings({"joints": ["a", "b", "c"]}, False)), 0.012)

    def test_other_side_follows_its_own_joints(self):
        self.assertGreater(max(self.rings({"joints": ["a", "b", "c"]}, True)), 0.04)
        self.assertLess(max(self.rings({"joints": ["a", "b", "c"], "other": ["d", "e", "f"]}, True)), 0.012)


def post(high: float = 0.6, wide: float = 0.06) -> tuple:
    """감을 기둥. 높이 0에서 high까지 둥근 통."""
    a, z = np.meshgrid(np.linspace(0, 2 * np.pi, 48, endpoint=False), np.linspace(0, high, 31))
    v = np.c_[wide * np.cos(a.ravel()), wide * np.sin(a.ravel()), z.ravel()]
    i = np.arange(30 * 48)
    j = i // 48 * 48 + (i % 48 + 1) % 48
    return v, np.r_[np.c_[i, j, j + 48], np.c_[i, j + 48, i + 48]]


class Coil(unittest.TestCase):
    """긴 천을 기둥에 감는다."""
    WIND = {"turns": 1.5, "gather": 0.05, "folds": 3, "step": 0.02}

    def band(self, long: float) -> dict:
        ends = {"low": [[0, 0], [long, 0]], "end": [[long, 0], [long, 0.15]], "top": [[long, 0.15], [0, 0.15]], "start": [[0, 0.15], [0, 0]]}
        return {**VEST, "fabric": "jersey", "seconds": 0.4, "seams": [], "hold": [], "ridges": [], "stitches": [], "patches": [], "studs": [],
                "panels": {"wrap": {"on": "coil", "wind": self.WIND, "edges": ends, "outline": list(ends)}}}

    def place(self, long: float) -> np.ndarray:
        s = pattern.sew(garment.check(self.band(long)), 0.02)
        self.assertEqual([p.name for p in s.panels], ["wrap"])               # 감는 천에는 거울 짝이 없다
        fig = SimpleNamespace(rig={"coil": {"joint": "tip", "reach": 0.1}}, parts={"post": post()}, joint=lambda k: np.array([0, 0, 0.4]))
        return coil_place(s.panels[0], fig)

    def test_goes_round_outside_the_post(self):
        x = self.place(0.9)
        self.assertGreater(np.hypot(x[:, 0], x[:, 1]).min(), 0.06)
        self.assertEqual(len(np.unique(np.floor(np.arctan2(x[:, 1], x[:, 0]) / (np.pi / 4)))), 8)
        self.assertAlmostEqual(np.ptp(x[:, 2]), self.WIND["gather"], delta=0.005)

    def test_short_cloth_is_named(self):
        with self.assertRaises(GarmentError) as e:
            self.place(0.4)
        self.assertEqual(e.exception.where, "panels.wrap")

    def test_needs_the_way_it_is_wound(self):
        d = self.band(0.9)
        d["panels"]["wrap"]["wind"] = {"turns": 1}
        with self.assertRaises(GarmentError) as e:
            garment.check(d)
        self.assertEqual(e.exception.where, "panels.wrap.wind.gather")

    def test_points_no_face_uses_are_not_skin(self):
        """면에 쓰이지 않는 점이 섞여 있어도 살갗에서 떨어진 자리는 바깥으로 읽힌다."""
        v, t = post()
        clean, mixed = Figure.__new__(Figure), Figure.__new__(Figure)
        clean.fork = mixed.fork = None
        clean.under = mixed.under = []
        clean.parts, mixed.parts = {"post": (v, t)}, {"post": (np.r_[v, np.full((40, 3), [0.12, 0, 0.3])], t)}
        a, b = (f.field([-0.2, -0.2, 0.1], [0.2, 0.2, 0.5], {}) for f in (clean, mixed))
        for p, q in zip(a, b):
            np.testing.assert_array_equal(np.asarray(p), np.asarray(q))

    def test_wound_cloth_stays_on_the_post(self):
        with tempfile.TemporaryDirectory() as k:
            k = Path(k)
            v, t = post()
            (k / "rig.json").write_text(json.dumps({"format": "drawsmith.rig/1", "unit": 1, "coil": {"joint": "tip", "reach": 0.1}}))
            (k / "post.json").write_text(json.dumps({"vertices": np.c_[v[:, 0], v[:, 2], -v[:, 1]].tolist(), "faces": t.tolist(), "joints": {"tip": [0, 0.4, 0]}}))
            (k / "wrap.json").write_text(json.dumps(self.band(0.9)))
            code, out = run("wear", str(k / "wrap.json"), "--on", str(k / "post.json"), "-o", str(k / "wrap.npz"), "--json")
            self.assertEqual(code, 0, out)
            x = np.load(k / "wrap.npz")["drape_x"]
            self.assertLess(np.hypot(x[:, 0], x[:, 1]).max(), 0.2)
            self.assertLess(x[:, 2].max(), 0.5)


class Wear(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        (cls.dir / "vest.json").write_text(json.dumps(VEST))
        (cls.dir / "rig.json").write_text(json.dumps(RIG))
        (cls.dir / "body.json").write_text(json.dumps(body()))
        cls.code, cls.out = run("wear", str(cls.dir / "vest.json"), "--on", str(cls.dir / "body.json"), "-o", str(cls.dir / "vest.npz"), "--json")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_vest_stays_on(self):
        self.assertEqual(self.code, 0, self.out)
        info = json.loads(self.out)
        self.assertEqual(info["inside"], 0)
        z = np.load(self.dir / "vest.npz")
        self.assertGreater(z["drape_x"][:, 2].min(), 0.8)           # 흘러내리지 않는다
        for k in ("tri:fabric", "tri:trim-zinc", "ends:thread-white", "ends:thread-gold"):
            self.assertTrue(len(z[k]) and np.isfinite(z[k]).all(), k)

    def test_same_file_same_cloth(self):
        run("wear", str(self.dir / "vest.json"), "--on", str(self.dir / "body.json"), "-o", str(self.dir / "again.npz"))
        a, b = np.load(self.dir / "vest.npz"), np.load(self.dir / "again.npz")
        self.assertEqual(a.files, b.files)
        for k in a.files:
            self.assertTrue((a[k] == b[k]).all(), k)

    def test_second_layer_lies_outside_the_first(self):
        code, out = run("wear", str(self.dir / "vest.json"), "--on", str(self.dir / "body.json"), "--over", str(self.dir / "vest.npz"), "-o", str(self.dir / "over.npz"))
        self.assertEqual(code, 0, out)
        a, b = (np.load(self.dir / f"{k}.npz")["drape_x"] for k in ("vest", "over"))
        wide = lambda x: np.hypot(*x[np.abs(x[:, 2] - 1.22) < 0.05, :2].T).mean()
        self.assertGreater(wide(b), wide(a) + 0.002)

    def test_worn_cloth_follows_the_body(self):
        """몸을 통째로 돌리고 옮기면 옷도 그대로 따라간다. 점이 짝이 맞지 않는 몸은 거절한다."""
        a = np.radians(20)
        r, to = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]), np.array([0.1, 0, 0.2])
        b = body()
        b["vertices"] = (np.array(b["vertices"]) @ r.T + to).tolist()
        b["joints"] = {k: (r @ np.array(v) + to).tolist() for k, v in b["joints"].items()}
        (self.dir / "turned.json").write_text(json.dumps(b))
        give = ["wear", str(self.dir / "vest.json"), "--on", str(self.dir / "turned.json"), "--from", str(self.dir / "vest.npz")]
        code, out = run(*give, "--was", str(self.dir / "body.json"), "--still", "-o", str(self.dir / "moved.npz"))
        self.assertEqual(code, 0, out)
        z, w = np.load(self.dir / "vest.npz"), np.load(self.dir / "moved.npz")
        m = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]])
        turn, shift = m @ r @ m.T, m @ to * UNIT
        for k in ("drape_x", "tri:fabric"):
            np.testing.assert_allclose(w[k].reshape(-1, 3), z[k].reshape(-1, 3) @ turn.T + shift, atol=1e-4)
        np.testing.assert_allclose(w["round:fabric"][:, :3], z["round:fabric"][:, :3] @ turn.T, atol=0.02)
        code, out = run(*give, "--was", str(self.dir / "body.json"), "-o", str(self.dir / "again.npz"))
        self.assertEqual(code, 0, out)
        code, out = run(*give, "-o", "x.npz", "--json")
        self.assertEqual((code, json.loads(out)["where"]), (1, "--from"))

    def test_only_cloth_facing_the_same_way_hides_what_is_under(self):
        """살 바로 곁을 지나도 등을 돌린 천은 살을 덮은 것이 아니다."""
        y, x = np.mgrid[0:11, 0:11]
        v = np.c_[x.ravel() * 0.01, 0 * x.ravel(), y.ravel() * 0.01].astype(float)
        k = (y[:-1, :-1] * 11 + x[:-1, :-1]).ravel()
        t = np.r_[np.c_[k, k + 1, k + 12], np.c_[k, k + 12, k + 11]]
        figure = Figure.__new__(Figure)
        figure.parts, figure.fork = {"body": (v, t)}, None
        over = v + [0, -0.005, 0]
        self.assertLess(len(figure.bare([(over, t)])), len(t))
        self.assertEqual(len(figure.bare([(over, t[:, ::-1])])), len(t))
        self.assertEqual(len(figure.bare([(v + [0, 0.01, 0], t)])), len(t))             # 천 위에 얹힌 살도 덮인 것이 아니다

    def test_scene_draws_it(self):
        s = {**SCENE, "camera": {"at": [0, -3, 1.3], "look": [0, 0, 1.2], "view": 14}, "things": [{"use": "garment", "file": "vest.npz", "body": "concrete", "skin": "tan", "between": [0.9, 1.45]}],
             "materials": {"vest.fabric": {"color": [0.5, 0.02, 0.02], "dark": [0.5, 0.02, 0.02]}}}
        (self.dir / "s.json").write_text(json.dumps(s))
        code, out = run("light", str(self.dir / "s.json"), "-o", str(self.dir / "s.png"))
        self.assertEqual(code, 0, out)
        from PIL import Image
        r, _, b = np.asarray(Image.open(self.dir / "s.png").convert("RGB")).astype(int)[28, 32]
        self.assertGreater(r, b + 40)

    def test_wrong_files(self):
        code, out = run("wear", str(self.dir / "vest.json"), "--on", str(self.dir / "none.json"), "-o", "x.npz", "--json")
        self.assertEqual((code, json.loads(out)["ok"]), (1, False))
        s = {**SCENE, "things": [{"use": "garment", "file": "body.json"}]}
        (self.dir / "t.json").write_text(json.dumps(s))
        self.assertEqual(run("light", str(self.dir / "t.json"), "-o", "x.png")[0], 1)


if __name__ == "__main__":
    unittest.main()
