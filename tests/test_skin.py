"""바깥선 맞추기, 흠 찾기, 잔물결 펴기 (D-59). 몸은 관으로 지어 바른 답을 알고, 흠은 일부러 심는다."""
import json
import shutil
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from drawsmith import cli
from drawsmith.figure import figure as fg
from tests.test_resize import tube

SIDES = (("left", 1), ("right", -1))


class SkinTest(unittest.TestCase):
    """두 다리처럼 선 관 한 쌍. 길이의 단위는 cm이고 파일에는 10으로 나누어 적는다."""

    def setUp(self, around=72, rows=90):
        self.dir = Path(tempfile.mkdtemp())
        v, t = tube((10, 0, 0), (10, 60, 0), 6, around, rows)
        v[:, 0] += 0.03 * (v[:, 1] - 30)                                       # 곧기만 한 관은 결이 없어 좌우를 가리지 못한다
        self.v = np.concatenate([v, v * [-1, 1, 1]])
        self.t = np.concatenate([t[:, ::-1], t + len(v)]) if self.inward(v, t) else np.concatenate([t, t[:, ::-1] + len(v)])
        self.half = len(v)
        self.joints = {f"{k}.{s}": [m * x, y, 0.0] for s, m in SIDES for k, x, y in (("hip", 11, 60), ("knee", 10, 30), ("ankle", 9, 0))}
        self.spec = {"format": "drawsmith.flaws/1", "unit": 10, "bones": [[f"{a}.{s}", f"{b}.{s}"] for s, _ in SIDES for a, b in (("hip", "knee"), ("knee", "ankle"))],
                     "limbs": [[f"hip.{s}", f"ankle.{s}"] for s, _ in SIDES]}

    @staticmethod
    def inward(v, t):
        c = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
        return (c * (v[t].mean(1) - [10, 30, 0]) * [1, 0, 1]).sum() < 0

    def put(self, name, d):
        (self.dir / name).write_text(json.dumps(d), encoding="utf-8")
        return str(self.dir / name)

    def body(self, name, v, joints=None):
        np.savez(self.dir / f"{name}.npz", body_V=(v / 10).astype("f4"), body_T=self.t, body_J=np.zeros(len(v), "u1"))
        return self.put(f"{name}.json", {"format": "drawsmith.figure/1", "arrays": f"{name}.npz", "joints": {k: (np.array(p) / 10).tolist() for k, p in (joints or self.joints).items()},
                                         "parts": [{"name": "body"}], "camera": {}})

    def read(self, path):
        with np.load(Path(path).with_suffix(".npz")) as z:
            return z["body_V"].astype(float) * 10

    def run_cli(self, *args):
        out = StringIO()
        with redirect_stdout(out), redirect_stderr(StringIO()):
            code = cli.main([*map(str, args), "--json"])
        return code, json.loads(out.getvalue())

    def find(self, v, *more, joints=None, **spec):
        code, r = self.run_cli("flaws", self.body("b", v, joints), "--with", self.put("f.json", self.spec | spec), *more)
        self.assertEqual(code, 4 if r["flaws"] else 0)
        return {x["kind"] for x in r["flaws"]}, r

    def swell(self, high, wide, at=(16, 30, 0)):
        """왼 다리의 바깥쪽을 살짝 부풀린다(음수면 누른다)."""
        d = np.exp(-(np.linalg.norm(self.v - at, axis=1) / wide) ** 2) * high
        return self.v + d[:, None] * [1, 0, 0]

    def comb(self, wave, high):
        """왼 다리에 가로로 난 빗살."""
        o = self.v - [10, 0, 0]
        o[:, 1] = 0
        w = np.sin(2 * np.pi * self.v[:, 1] / wave) * high * (np.arange(len(self.v)) < self.half) * (np.abs(self.v[:, 1] - 30) < 20)
        return self.v + o / np.linalg.norm(o, axis=1, keepdims=True) * w[:, None]

    # ---- 흠 찾기
    def test_a_clean_body_has_no_flaws_and_says_what_was_not_looked_at(self):
        kinds, r = self.find(self.v)
        self.assertEqual(kinds, set())
        self.assertTrue(any("움직임" in m for m in r["missed"]))

    def test_planted_flaws_are_found(self):
        self.assertIn("bump", self.find(self.swell(-0.8, 1.2))[0])
        self.assertIn("ripple", self.find(self.comb(1.6, 0.06))[0])
        self.assertIn("mirror", self.find(self.swell(1.0, 9))[0])
        flat = self.v.copy()
        flat[:, 0] = np.where((np.abs(flat[:, 1] - 30) < 12) & (flat[:, 0] > 0), np.minimum(flat[:, 0], 11.5), flat[:, 0])
        self.assertIn("flat", self.find(flat)[0])

    def test_a_deep_narrow_fold_is_a_crease_not_a_ripple(self):
        self.setUp(150, 240)
        g = np.clip(1 - np.abs(self.v[:, 1] - 30) / 0.4, 0, 1) * (self.v[:, 0] > 0) / 6
        kinds, _ = self.find(self.v - (self.v - [10, 30, 0]) * [1, 0, 1] * g[:, None], limits={"crease": 10})
        self.assertIn("crease", kinds)
        self.assertNotIn("ripple", kinds)

    def test_a_flaw_is_named_by_joint_side_and_height(self):
        row = next(x for x in self.find(self.swell(-0.8, 1.2))[1]["flaws"] if x["kind"] == "bump")
        self.assertEqual((row["joint"], row["side"]), ("knee.left", "왼쪽"))
        self.assertAlmostEqual(row["at"][1], 30, delta=2)

    def test_bones_must_stay_inside_and_keep_their_length(self):
        kinds, _ = self.find(self.v, joints=self.joints | {"knee.left": [18.0, 30, 0]})
        self.assertTrue({"bone", "length"} <= kinds)

    def test_moved_bodies_are_compared_with_the_standing_one(self):
        c, s = np.cos(0.5), np.sin(0.5)
        turn = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        joints = {k: (turn @ p).tolist() for k, p in self.joints.items()}
        self.assertEqual(self.find(self.v, "--pose", self.body("m", self.v @ turn.T, joints))[0], set())   # 통째로 돌리는 것은 흠이 아니다
        thin = self.v.copy()
        k = 1 - 0.4 * np.exp(-((thin[:, 1] - 30) / 9) ** 2)
        side = np.sign(thin[:, 0]) * 10
        thin[:, 0], thin[:, 2] = side + (thin[:, 0] - side) * k, thin[:, 2] * k
        self.assertIn("girth", self.find(self.v, "--pose", self.body("m", thin @ turn.T, joints))[0])

    def test_joints_left_at_rest_are_reported_not_measured(self):
        c, s = np.cos(0.5), np.sin(0.5)
        kinds, r = self.find(self.v, "--pose", self.body("m", self.v @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]]).T))
        self.assertNotIn("bone", kinds)
        self.assertTrue(any("뼈대" in m for m in r["missed"]))

    # ---- 잔물결 펴기
    def iron(self, v, *more, **spec):
        out = self.dir / "new.json"
        code, r = self.run_cli("iron", self.body("b", v), "--with", self.put("i.json", {"format": "drawsmith.iron/1", "unit": 10, "wave": 3} | spec), "-o", out, *more)
        self.assertEqual(code, 0, r)
        return self.read(out), r

    def inner(self):
        return np.abs(self.v[:, 1] - 30) < 14

    def test_short_waves_go_and_wide_relief_stays(self):
        m = self.inner()
        got, r = self.iron(self.comb(1.6, 0.06))
        self.assertLess(np.abs(got - self.v)[m].max(), 0.015)
        self.assertLess(r["after"]["turn"], r["before"]["turn"] / 3)
        wide = self.comb(12, 0.4)
        self.assertLess(np.abs(self.iron(wide)[0] - wide)[m].max(), 0.03)

    def test_only_the_named_area_moves(self):
        rough = self.comb(1.6, 0.06)
        got, _ = self.iron(rough, areas=[{"at": "knee.left", "r": 10}])
        far = np.linalg.norm(rough - [10, 30, 0], axis=1) > 10.5
        np.testing.assert_allclose(got[far], rough[far], atol=1e-5)
        self.assertLess(np.abs(got - self.v)[(np.abs(self.v[:, 1] - 30) < 1) & (self.v[:, 0] > 0)].max(), 0.012)
        got, _ = self.iron(rough, keep=[{"at": "knee.left", "r": 10}])
        near = np.linalg.norm(rough - [10, 30, 0], axis=1) < 6.5
        np.testing.assert_allclose(got[near], rough[near], atol=2e-3)

    def test_the_moved_body_is_ironed_too(self):
        turn = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
        moved = self.body("m", self.comb(1.6, 0.06) @ turn.T)
        _, r = self.iron(self.comb(1.6, 0.06), "--pose", moved)
        got = self.read(r["also"][0]) @ turn
        self.assertLess(np.abs(got - self.v)[self.inner()].max(), 0.015)

    def test_long_thin_triangles_are_linked_again(self):
        from drawsmith.figure.iron import link

        v = np.array([[0, 0, 0], [4, 0, 0], [2, 0.5, 0], [2, -0.5, 0]], float)      # 가운데의 긴 변을 짧은 변으로
        got = link(v, np.array([[0, 1, 2], [1, 0, 3]]), np.ones(4, bool))
        self.assertTrue(all({2, 3} <= set(t) for t in got.tolist()))
        n = np.cross(v[got[:, 1]] - v[got[:, 0]], v[got[:, 2]] - v[got[:, 0]])
        self.assertTrue((n[:, 2] > 0).all())                                   # 뒤집히지 않는다
        same = link(v, np.array([[0, 1, 2], [1, 0, 3]]), np.zeros(4, bool))
        self.assertEqual(same.tolist(), [[0, 1, 2], [1, 0, 3]])

    def test_a_sudden_change_of_mesh_is_split_and_the_skin_stays(self):
        dense = np.where(self.v[:, 1] < 30, 15 + self.v[:, 1] / 2, 30 + (self.v[:, 1] - 30) * 2.5)      # 위아래로 촘촘하다가 갑자기 성겨지는 다리
        self.v = np.stack([self.v[:, 0], dense, self.v[:, 2]], 1)
        turn = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
        old, moved = len(self.v), self.body("m", self.v @ turn.T)
        _, r = self.iron(self.v, "--pose", moved, split=[{"at": [10, 33, 0], "r": 9}])
        with np.load(self.dir / "new.npz") as z:
            v, t, j = z["body_V"].astype(float) * 10, z["body_T"].astype(int), z["body_J"]
        self.assertGreater(len(v), old)
        self.assertEqual(len(v), len(j))
        side = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
        self.assertEqual(len(np.unique(side, axis=0)), len(side))              # 어느 변도 두 세모가 같은 쪽으로 쓰지 않는다
        rim = lambda e: len(e) - 2 * (np.unique(np.sort(e, 1), axis=0, return_counts=True)[1] == 2).sum()
        self.assertEqual(rim(side), rim(np.concatenate([self.t[:, [0, 1]], self.t[:, [1, 2]], self.t[:, [2, 0]]])))      # 새로 벌어진 틈이 없다
        far = np.linalg.norm(np.stack([v[old:, 0] - np.sign(v[old:, 0]) * np.interp(v[old:, 1], [15, 30, 105], [9.1, 10, 10.9]), v[old:, 2]], 1), axis=1)
        self.assertLess(np.abs(far - 6).max(), 0.35)                           # 새 점도 둥근 살결 위에 있다
        np.testing.assert_allclose(self.read(r["also"][0]) @ turn, v, atol=0.02)      # 움직인 몸도 같은 자리가 나뉜다

    def test_iron_refuses_to_overwrite_and_unknown_joints(self):
        b = self.body("b", self.v)
        self.assertEqual(self.run_cli("iron", b, "-o", b)[0], 1)
        s = self.put("i.json", {"format": "drawsmith.iron/1", "areas": [{"at": "elbow", "r": 2}]})
        self.assertEqual(self.run_cli("iron", b, "--with", s, "-o", self.dir / "n.json")[0], 1)

    # ---- 바깥선
    def sheet(self, wide):
        """앞과 옆에서 본 다리. 화소 8이 1cm."""
        im = Image.new("RGB", (640, 560), (235, 235, 235))
        d = ImageDraw.Draw(im)
        for x in (160 - 80, 160 + 80):
            tilt = 0.03 * 30 * 8 * (1 if x > 160 else -1)
            d.polygon([(x - wide * 8 + tilt, 40), (x + wide * 8 + tilt, 40), (x + wide * 8 - tilt, 520), (x - wide * 8 - tilt, 520)], fill=(90, 90, 100))
        d.rectangle([480 - wide * 8, 40, 480 + wide * 8, 520], fill=(90, 90, 100))
        im.save(self.dir / "s.png")
        rim = [[0, 0, 320, 70], [0, 490, 320, 560]], [[320, 0, 640, 70], [320, 490, 640, 560]]
        return self.put("c.json", {"format": "drawsmith.contour/1", "unit": 10, "image": "s.png", "within": 0.3, "reach": 3, "turns": 3, "mirror": True, "views": [
            {"name": "앞", "yaw": 0, "box": [0, 0, 320, 560], "center": 160, "floor": 520, "scale": 80, "skip": rim[0]},
            {"name": "옆", "yaw": -90, "box": [320, 0, 640, 560], "center": 480, "floor": 520, "scale": 80, "skip": rim[1]}]})

    def test_contour_measures_and_fits(self):
        b = self.body("b", self.v)
        code, r = self.run_cli("contour", b, "--with", self.sheet(6))
        self.assertEqual((code, r["failed"]), (0, 0))
        self.assertLess(max(x["median"] for x in r["before"]), 0.1)
        s = self.sheet(7.2)
        self.assertEqual(self.run_cli("contour", b, "--with", s)[0], 4)
        code, r = self.run_cli("contour", b, "--with", s, "-o", self.dir / "n.json", "--sheet", self.dir / "o.png")
        self.assertLess(max(x["median"] for x in r["after"]), 0.2)
        v = self.read(self.dir / "n.json")
        m = (np.abs(v[:, 1] - 30) < 10) & (v[:, 0] > 0)
        self.assertAlmostEqual(np.ptp(v[m, 2]) / 2, 7.2, delta=0.3)
        self.assertEqual(len(v), len(self.v))
        self.assertTrue((self.dir / "o.png").exists())


class BendTest(unittest.TestCase):
    """허벅지는 아래로, 굽힘 축은 +x인 무릎. 앞(z)으로 튀어나온 것이 바르게 굽은 쪽이다."""

    def side(self, z):
        p = np.array([[0, 2.0, 0], [0, 1.0, z], [0, 0, 0]])
        axis = np.eye(3)
        axis[:, 0] = [-1, 0, 0]
        want = np.cross([0, -1.0, 0], axis[:, 0])
        self.assertLess(want[2], 0)                                            # 아래에서 굽는 쪽의 부호를 못박는다
        return fg.bend_side(p, [np.eye(3)] * 3, [axis] * 3, 0, 1, 2)[2]

    def test_a_slightly_overstretched_knee_keeps_its_side(self):
        self.assertLess(self.side(-0.5), 0)                                    # 굽는 쪽
        self.assertLess(self.side(0.05), 0)                                    # 반대로 살짝 젖혀짐: 굽는 쪽으로 본다
        self.assertGreater(self.side(0.5), 0)                                  # 많이 어긋나면 적힌 자리를 따른다


@unittest.skipUnless(shutil.which("node"), "node가 없음")
class SupportTest(unittest.TestCase):
    """engine/checks.js의 받침을 직접 부른다. 발끝은 뒤에, 무릎은 앞에 있다."""

    def deep(self, knee):
        """받침이 앞으로 어디까지 가는가. knee는 무릎의 높이."""
        src = (Path(fg.__file__).parent.parent / "engine" / "checks.js").read_text(encoding="utf-8")
        code = """const D = {mass: {}, ranges: new Proxy({}, {get: () => ({})})}, IDX = {}, S = {P: []}, SIDES = ['left', 'right'], R2D = 180 / Math.PI, put = (n, p) => { IDX[n] = S.P.length; S.P.push(p); };
          for (const [s, x] of [['left', 0.4], ['right', -0.4]]) { for (const [n, z] of [['heel', -1.6], ['ball_big', -1.8], ['ball_small', -1.8], ['toe', -2]]) put(n + '.' + s, [x, 0, z]);
            put('knee.' + s, [x, KNEE, 0.2]); put('wrist.' + s, [x, 3, 0]); put('hand_tip.' + s, [x, 2, 0]); }
          """.replace("KNEE", str(knee)) + src + "\nconsole.log(JSON.stringify(support().hull));"
        r = subprocess.run(["node", "-"], input=code, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr[-500:])
        return max(p[1] for p in json.loads(r.stdout))

    def test_kneeling_knees_carry_the_body(self):
        self.assertAlmostEqual(self.deep(0.2), 0.2)                            # 바닥에 꿇은 무릎
        self.assertLess(self.deep(1.8), -1)                                    # 든 무릎은 받치지 않는다


class NormalTest(unittest.TestCase):
    """촘촘한 세모와 성긴 세모가 맞닿아도 구의 법선은 구의 방향이다."""

    def test_uneven_triangles_do_not_tilt_the_normals(self):
        from drawsmith.figure.sketch import vertex_normals
        up, round_ = np.r_[0.01, 0.05, 0.1, 0.15, 0.8, 1.5, 2.2, 3.1], np.arange(24) / 24 * 2 * np.pi
        v = np.array([[np.sin(a) * np.cos(b), np.cos(a), np.sin(a) * np.sin(b)] for a in up for b in round_]) * 0.02
        t = np.array([f for i in range(len(up) - 1) for j in range(24) for a, b, c, d in [(24 * i + j, 24 * i + (j + 1) % 24, 24 * i + 24 + (j + 1) % 24, 24 * i + 24 + j)] for f in ((a, b, c), (a, c, d))])
        inside = slice(24, -24)
        turn = np.degrees(np.arccos(np.clip((vertex_normals(v, t)[inside] * v[inside] / 0.02).sum(1), -1, 1)))
        self.assertLess(turn.max(), 0.1)


@unittest.skipUnless(shutil.which("node"), "node가 없음")
class ScapulaTest(unittest.TestCase):
    """engine/solver.js의 어깨뼈와 engine/flesh.js의 미끄러지는 살갗. 가슴 하나에 쇄골과 팔만 달린 몸이다. 오른팔은 왼팔의 거울이다."""

    BODY = """const D = {scapula: ON, root: [0, 0, 0]}, N = ['chest'], PAR = [-1], OFF = [[0, 0, 0]], CH = {}, IDX = {}, FR = [];
      for (const [s, x] of [['left', 1], ['right', -1]]) for (const [n, o] of [['clavicle', [0.1, 0.5, 0.1]], ['shoulder', [0.6, 0.1, -0.2]], ['elbow', [0.1, -1, 0]], ['wrist', [0.05, -0.9, 0.05]]]) {
        PAR.push(n === 'clavicle' ? 0 : N.length - 1); N.push(n + '.' + s); OFF.push([x * o[0], o[1], o[2]]); }
      N.forEach((n, i) => { IDX[n] = i; FR.push([[1, 0, 0], [0, 1, 0], [0, 0, 1]]); });
      for (const s of ['left', 'right']) CH['arm.' + s] = ['shoulder', 'elbow', 'wrist'].map(n => IDX[n + '.' + s]);
      """

    def js(self, code, *parts, on=True):
        at = Path(fg.__file__).parent.parent / "engine"
        src = self.BODY.replace("ON", "{ac: [-0.1, 0.14, -0.06]}" if on else "null") + "\n".join((at / f).read_text(encoding="utf-8") for f in ("solver.js", *parts)) + "\n" + code
        r = subprocess.run(["node", "-"], input=src, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        return json.loads(r.stdout)

    def pose(self, q, on=True):
        got = self.js(f"const S = solve({json.dumps(q)}); console.log(JSON.stringify({{P: Object.fromEntries(N.map((n, i) => [n, S.P[i]])), scap: S.scap, reach: S.reach}}));", on=on)
        return {k: np.array(p) for k, p in got["P"].items()}, got["scap"]

    def lift(self, deg, forward=False):
        """팔을 deg도 들고 쇄골도 따라 올린 자세"""
        up = max(0, deg - 30) / 5
        return {"rotations": {f"{n}.{s}": {k: v * (x if k == "abduct" else 1) for k, v in r.items()} for s, x in SIDES
                              for n, r in (("clavicle", {"abduct": up}), ("shoulder", {"flex": -deg} if forward else {"abduct": deg - up}))}}

    def test_the_scapula_keeps_both_lengths_and_rests_when_the_arm_hangs(self):
        still, scap = self.pose({"rotations": {}})
        old, none = self.pose({"rotations": {}}, on=False)
        for k in still:
            np.testing.assert_allclose(still[k], old[k], atol=1e-9)            # 팔을 내린 몸은 그대로
        self.assertEqual(none, {})
        far = lambda p, scap, s: (np.linalg.norm(np.array(scap[s]["ac"]) - p[f"clavicle.{s}"]), np.linalg.norm(p[f"shoulder.{s}"] - np.array(scap[s]["ac"])))
        reach = {"rotations": {}, "ik": {f"arm.{s}": {"target": [x * 0.7, 1.2, 1.5], "pole": [x, -1, 0]} for s, x in SIDES}}
        for q in (self.lift(90), self.lift(160), self.lift(90, True), reach):
            p, got = self.pose(q)
            fixed, _ = self.pose(q, on=False)
            for s, x in SIDES:
                (a, b), (a0, b0) = far(p, got, s), far(still, scap, s)
                self.assertAlmostEqual(a, a0, 6)                               # 쇄골
                self.assertLess(abs(b - b0), 0.013)                            # 위팔뼈의 머리는 오목면 위에서 조금만 미끄러진다
                self.assertAlmostEqual(np.linalg.norm(p[f"elbow.{s}"] - p[f"shoulder.{s}"]), np.linalg.norm(still[f"elbow.{s}"] - still[f"shoulder.{s}"]), 6)
                self.assertGreater(np.linalg.norm(p[f"shoulder.{s}"] - fixed[f"shoulder.{s}"]), 0.01)   # 쇄골과 한 뼈일 때와 다르다
            np.testing.assert_allclose(p["shoulder.left"] * [-1, 1, 1], p["shoulder.right"], atol=1e-9)
        for s, x in SIDES:
            np.testing.assert_allclose(p[f"wrist.{s}"], reach["ik"][f"arm.{s}"]["target"], atol=2e-3)   # 어깨가 옮겨도 손은 잡은 자리에

    def test_sliding_skin_stays_on_the_body(self):
        got = self.js("""const b64s = a => Buffer.from(a.buffer).toString('base64'), n = 21, U = [], uv = [], T = [], X = new Float32Array(3 * n * n), P = [];
          for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { const k = i * n + j, x = (i / 10 - 1) * 0.7, y = (j / 10 - 1) * 0.7, in_ = i && j && i < 20 && j < 20; U.push(k); uv.push(x, y); X.set([x, y, Math.sqrt(4 - x * x - y * y)], 3 * k); P.push(in_ ? 1000 : 0, 0);
            if (i < 20 && j < 20) T.push(k, k + n, k + n + 1, k, k + n + 1, k + 1); }
          const s = slideLoad({U: b64s(Uint32Array.from(U)), T: b64s(Uint16Array.from(T)), uv: b64s(Float32Array.from(uv)), P: b64s(Int16Array.from(P)), m: 1e-4}, 1), A = X.slice(), B = X.slice();
          slideSkin(s, [0], A); slideSkin(s, [0.5], B); const mid = 3 * (10 * n + 10);
          console.log(JSON.stringify({same: A.every((v, i) => v === X[i]), move: B[mid] - X[mid], off: Math.max(...U.map(k => Math.abs(Math.hypot(B[3*k], B[3*k+1], B[3*k+2]) - 2)))}));""".replace("const b64s", "const b64 = (s, T) => { const u = Uint8Array.from(Buffer.from(s, 'base64')); return new T(u.buffer); }, b64s", 1), "flesh.js")
        self.assertTrue(got["same"])                                           # 미끄러질 몫이 없으면 그대로
        self.assertAlmostEqual(got["move"], 0.05, 3)                           # 적은 몫의 절반만큼 옮긴다
        self.assertLess(got["off"], 1e-3)                                      # 옮긴 점도 구의 겉에 있다


    def test_raised_arm_skin_is_ironed_more_when_lean(self):
        got = self.js("""const n = 21, I = [], W = new Uint8Array(n * n), X = new Float32Array(3 * n * n), st = [0], J = [], G = [];
          for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { const k = i * n + j, q = [[i-1, j], [i+1, j], [i, j-1], [i, j+1]].filter(a => a[0] >= 0 && a[0] < n && a[1] >= 0 && a[1] < n); I.push(k); W[k] = Math.hypot(i - 10, j - 10) < 7 ? 255 : 0; X.set([i / 10, j / 10, j === 10 ? -0.05 : 0], 3 * k); for (const a of q) { J.push(a[0] * n + a[1]); G.push(1 / q.length); } st.push(J.length); }
          const nbr = {S: st, J, G}; globalThis.MUSC = 2.2; globalThis.musNbr = () => nbr; const o = {I, W, its: 45, step: 0.6}, Y = X.slice(), Z = X.slice(); fleshIron(Y, o, 1); fleshIron(Z, o, 0); const few = {...o, its: 5, w: null, low: {more: 3, at: [2.2, 1]}}, dip = m => { globalThis.MUSC = m; const Q = X.slice(); fleshIron(Q, few, 1); return Q[3 * (10 * n + 10) + 2]; }, low = [2.2, 1.6, 1].map(dip);
          console.log(JSON.stringify({low, groove: Y[3 * (10 * n + 10) + 2], far: Y[3 * (1 * n + 10) + 2], same: Z.every((v, i) => v === X[i])}));""".replace("const n = 21", "const b64 = (s, T) => { const u = Uint8Array.from(Buffer.from(s, 'base64')); return new T(u.buffer); }, b64s = a => Buffer.from(a.buffer).toString('base64'); const n = 21", 1), "flesh.js")
        self.assertGreater(got["groove"], -0.02)                               # 접힌 골은 얕아지고
        self.assertAlmostEqual(got["far"], -0.05, 6)                           # 고를 자리 밖은 그대로
        self.assertTrue(got["same"])                                           # 팔을 내리면 아무 일도 없다
        self.assertLess(got["low"][0], got["low"][1] - 1e-4); self.assertLess(got["low"][1], got["low"][2] - 1e-4)   # 근육이 적을수록 더 편다


@unittest.skipUnless(shutil.which("node"), "node가 없음")
class LayerTest(unittest.TestCase):
    """engine/shape.js가 마지막에 얹는 겹: 움직인 점만 적은 꼴, 체형에 따른 무게, 메운 구멍."""

    def js(self, code):
        at = Path(fg.__file__).parent.parent / "engine"
        src = """const b64 = (s, T) => { const b = Buffer.from(s, 'base64'); return new T(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); }, b64s = a => Buffer.from(a.buffer).toString('base64');
          const mv = (R, v) => R.map(r => r[0] * v[0] + r[1] * v[1] + r[2] * v[2]); let MESH = null, TURN = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]; const boneT = () => ({TS: [{R: TURN}]});
          """ + "\n".join((at / f).read_text(encoding="utf-8") for f in ("muscle.js", "shape.js")) + "\n" + code
        r = subprocess.run(["node", "-"], input=src, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        return json.loads(r.stdout)

    def test_a_layer_may_list_only_the_points_that_move(self):
        got = self.js("""MESH = {count: 3}; const r = musFew({q: 0.5, I: b64s(Uint32Array.from([1, 4])), V: b64s(Int16Array.from([2, 4, 6, -2, 0, 8]))}, 2); console.log(JSON.stringify([[...r.D], [...r.F]]));""")
        self.assertEqual(got, [[0, 0, 0, 1, 2, 3, 0, 0, 0], [0, 0, 0, -1, 0, 4]])

    def test_a_layer_fades_with_thin_muscle_and_with_fat(self):
        got = self.js("""const B = {c: -0.5, m: 1.25, f: 1 / 0.7, top: 1}, w = (m, f) => { MUSC = m; FAT = f; return scW(B); };
          console.log(JSON.stringify([w(2.2, 0.85), w(3.3, 0.75), w(1, 0.85), w(4.2, 1.7), w(2.2, 1.35)]));""")
        np.testing.assert_allclose(got, [1, 1, 0, 0, 0.5], atol=1e-9)          # 근육이 아주 커도 살이 덮으면 거둔다

    def test_filled_holes_follow_their_rim(self):
        got = self.js("""const T = (...a) => Float32Array.from(a); MESH = {count: 5, total: 5, K: 1, BI: new Uint8Array(5), BW: new Float32Array(5).fill(1), V: new Float32Array(15)};
          MUS = {fine: {P: new Uint32Array(0), fill: [{I: Uint32Array.from([4]), J: Uint32Array.from([0, 1, 2, 3]), W: T(0.25, 0.25, 0.25, 0.25), D: T(0, 0, 0.5)}]}};
          const X = T(1, 0, 0, 0, 1, 0, -1, 0, 0, 0, -1, 0, 9, 9, 9), Y = X.map((v, i) => i % 3 === 2 && i < 12 ? v + 2 : v); fillHoles(X); TURN = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]; fillHoles(Y);
          console.log(JSON.stringify([[...X].slice(12), [...Y].slice(12), [...X].slice(0, 12)]));""")
        np.testing.assert_allclose(got[0], [0, 0, 0.5], atol=1e-6)             # 둘레의 가운데에서 적힌 만큼 솟는다
        np.testing.assert_allclose(got[1], [0.5, 0, 2], atol=1e-6)             # 둘레가 옮기면 따라가고, 솟은 쪽은 뼈가 돈 대로 돈다
        self.assertEqual(got[2], [1, 0, 0, 0, 1, 0, -1, 0, 0, 0, -1, 0])


if __name__ == "__main__":
    unittest.main()
