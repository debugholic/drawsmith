"""몸 메시 자세와 윤곽선 (D-24). 시험 메시는 뚜껑 있는 원기둥 하나, 뼈 둘이다."""
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests.test_figure import FIX, run

SEG, RINGS, R = 16, 9, 0.3   # 원기둥: y 0~2, 고리 9개(0.25 간격)


def write(p: Path, obj) -> Path:
    p.write_text(json.dumps(obj) if not isinstance(obj, str) else obj, encoding="utf-8")
    return p


def cylinder(folder: Path) -> dict:
    vs = []
    for i in range(RINGS):
        y = 2.0 * i / (RINGS - 1)
        for k in range(SEG):
            a = 2 * math.pi * k / SEG
            vs.append((R * math.sin(a), y, R * math.cos(a)))
    bottom, top = len(vs), len(vs) + 1
    vs += [(0, 0, 0), (0, 2, 0)]
    fs = []
    for i in range(RINGS - 1):
        for k in range(SEG):
            a, b = i * SEG + k, i * SEG + (k + 1) % SEG
            fs.append((a, b, b + SEG, a + SEG))             # 바깥에서 보아 반시계 (법선 바깥)
    for k in range(SEG):
        fs.append((bottom, (k + 1) % SEG, k))
        fs.append((top, (RINGS - 1) * SEG + k, (RINGS - 1) * SEG + (k + 1) % SEG))
    lines = ["# 시험 원기둥", "g other", "v 9 9 9"]               # 묶음 밖 정점 하나 (번호 밀림 확인)
    lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in vs]
    lines.append("g body")
    lines += ["f " + " ".join(f"{v + 2}/1" for v in f) for f in fs]
    write(folder / "c.obj", "\n".join(lines) + "\n")
    off = 1  # 묶음 밖 정점 때문에 메시 번호가 1 밀림
    mid = [4 * SEG + k + off for k in range(SEG)]
    write(folder / "c.skel", {"joints": {"a____head": [bottom + off], "a____tail": mid, "b____tail": [top + off]},
                              "bones": {"a": {"head": "a____head", "tail": "a____tail", "parent": None},
                                        "b": {"head": "a____tail", "tail": "b____tail", "parent": "a"}}})
    wa, wb = [], []
    for i in range(RINGS):
        for k in range(SEG):
            v = i * SEG + k + off
            if i < 4:
                wa.append([v, 1.0])
            elif i > 4:
                wb.append([v, 1.0])
            else:
                wa.append([v, 0.5]); wb.append([v, 0.5])
    wa.append([bottom + off, 1.0]); wb.append([top + off, 1.0])
    write(folder / "c.w", {"weights": {"a": wa, "b": wb}})
    # 변형 목표: 위 끝 뚜껑 가운데를 x로 0.2 (가중치 0.5면 0.1)
    write(folder / "c.target", f"# 시험\n{top + off} 0.2 0 0\n")
    return {"format": "drawsmith.bodymesh/1", "mesh": {"obj": "c.obj", "groups": ["body"]},
            "rig": {"skeleton": "c.skel", "weights": "c.w"},
            "place": {"joint": "spine", "at": "a____head", "unit": 1.0}}


class BodyMeshTest(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.tmp = Path(self._t.name)
        self.spec = cylinder(self.tmp)

    def tearDown(self):
        self._t.cleanup()

    def body(self, spec, *extra):
        p = write(self.tmp / "b.json", spec)
        code, out = run("body", FIX / "stick.skeleton.json", FIX / "stick.pose.json", p, "--scale", 100,
                        "--origin", 300, 900, "--view", "front", "-o", self.tmp / "m.json", "--json", *extra)
        self.assertEqual(code, 0, out)
        return json.loads(out), json.loads((self.tmp / "m.json").read_text())

    def joints(self):
        _, out = run("skeleton", FIX / "stick.skeleton.json", FIX / "stick.pose.json", "--json")
        return {j["name"]: np.array(j["position"]) for j in json.loads(out)["joints"]}

    def test_place_only(self):
        info, m = self.body(self.spec)
        self.assertEqual(m["format"], "drawsmith.mesh/1")
        self.assertEqual(len(m["vertices"]), RINGS * SEG + 2)       # 묶음 밖 정점은 빠짐
        self.assertEqual(len(m["faces"]), (RINGS - 1) * SEG + 2 * SEG)
        V = np.array(m["vertices"])
        J = self.joints()
        np.testing.assert_allclose(V[RINGS * SEG], J["spine"], atol=1e-6)   # 아래 뚜껑 가운데 = spine
        np.testing.assert_allclose(V[RINGS * SEG + 1] - V[RINGS * SEG], [0, 2, 0], atol=1e-6)
        self.assertEqual(m["bones"], ["a", "b"])
        self.assertEqual(m["camera"]["origin"], [300.0, 900.0])
        self.assertEqual(info["aimed"], 0)

    def test_aim_and_scale_and_target(self):
        spec = dict(self.spec, aim=[{"bone": "b", "dir": {"sub": ["arm.left.c", "arm.left.b"]}}])
        _, m = self.body(spec)
        V = np.array(m["vertices"])
        J = self.joints()
        d = J["arm.left.c"] - J["arm.left.b"]
        mid = V[4 * SEG:5 * SEG].mean(0)
        got = V[RINGS * SEG + 1] - mid
        np.testing.assert_allclose(got / np.linalg.norm(got), d / np.linalg.norm(d), atol=1e-6)
        self.assertAlmostEqual(float(np.linalg.norm(got)), 1.0, places=6)
        spec["scale"] = [{"bone": "b", "factor": 2.0}]
        _, m2 = self.body(spec)
        got2 = np.array(m2["vertices"])[RINGS * SEG + 1] - np.array(m2["vertices"])[4 * SEG:5 * SEG].mean(0)
        self.assertAlmostEqual(float(np.linalg.norm(got2)), 2.0, places=5)
        spec = dict(self.spec, targets=[{"file": "c.target", "weight": 0.5}])
        _, m3 = self.body(spec)
        self.assertAlmostEqual(np.array(m3["vertices"])[RINGS * SEG + 1][0] - self.joints()["spine"][0], 0.1, places=6)

    def test_roll_turns_front_side_to_bend(self):
        # 굽힘 안쪽 방향(roll)을 주면 뼈의 쉼 자세 앞면(+z)이 그쪽을 본다. 팔꿈치가 반대로 접혀 보이는 일을 막는다.
        front = [i * SEG + off for i in range(6, RINGS) for off in (0,)]   # k=0 이 +z 쪽 정점
        for roll in ([0, 1, 0], [0, -1, 0]):
            spec = dict(self.spec, aim=[{"bone": "b", "dir": [1, 0, 0], "roll": list(map(float, roll))}])
            _, m = self.body(spec)
            V = np.array(m["vertices"])
            axis = V[4 * SEG:5 * SEG].mean(0)
            side = V[front] - axis
            self.assertTrue(np.all(np.sign(side[:, 1]) == roll[1]), side[:, 1])
            self.assertTrue(np.all(np.abs(side[:, 2]) < 1e-6))

    def test_bend_turns_unaimed_bone_by_pose_value(self):
        # bend: 맞추지 않는 뼈(손가락 등)를 제 머리 관절에서 축 둘레로 굽힘. 각도는 숫자나 자세 rotations 값 × factor.
        top = RINGS * SEG + 1
        _, m0 = self.body(self.spec)
        V0 = np.array(m0["vertices"]); piv = V0[4 * SEG:5 * SEG].mean(0)
        for ang, want in ((90, [-1, 0, 0]), ({"pose": ["arm.left.a", "flex"]}, None)):
            spec = dict(self.spec, bend=[{"bone": "b", "axis": [0, 0, 1], "angle": ang, "factor": 1.5 if want is None else 1.0}])
            info, m = self.body(spec)
            got = np.array(m["vertices"])[top] - piv
            self.assertAlmostEqual(float(np.linalg.norm(got)), 1.0, places=6)
            a = np.radians(30.0)   # flex 20 × 1.5
            np.testing.assert_allclose(got, want if want else [-np.sin(a), np.cos(a), 0], atol=1e-6)
            self.assertEqual(info["bent"], ["b"])
            np.testing.assert_allclose(np.array(m["vertices"])[RINGS * SEG], V0[RINGS * SEG], atol=1e-9)
        p = write(self.tmp / "b.json", dict(self.spec, bend=[{"bone": "b", "axis": [0, 0, 1], "angle": {"pose": ["x", "bend"]}}]))
        code, out = run("body", FIX / "stick.skeleton.json", FIX / "stick.pose.json", p, "-o", self.tmp / "m.json", "--json")
        self.assertNotEqual(code, 0); self.assertIn("bend[0].angle", out)

    def test_bend_angle_from_pose_values(self):
        # {"value": 이름}: 자세 파일 values 값, 없으면 default (손가락마다 다른 굽힘)
        top = RINGS * SEG + 1
        _, m0 = self.body(self.spec)
        piv = np.array(m0["vertices"])[4 * SEG:5 * SEG].mean(0)
        pose = json.loads((FIX / "stick.pose.json").read_text())
        spec = dict(self.spec, bend=[{"bone": "b", "axis": [0, 0, 1], "angle": {"value": "hand.x", "default": {"pose": ["arm.left.a", "flex"]}}}])
        b = write(self.tmp / "b.json", spec)
        for vals, deg in (({"hand.x": 90}, 90.0), (None, 20.0)):
            pp = dict(pose, **({"values": vals} if vals else {}))
            pf = write(self.tmp / "p.json", pp)
            code, out = run("body", FIX / "stick.skeleton.json", pf, b, "-o", self.tmp / "m.json", "--json")
            self.assertEqual(code, 0, out)
            got = np.array(json.loads((self.tmp / "m.json").read_text())["vertices"])[top] - piv
            a = np.radians(deg)
            np.testing.assert_allclose(got, [-np.sin(a), np.cos(a), 0], atol=1e-6)
        pf = write(self.tmp / "p.json", dict(pose, values={"hand.x": "a"}))
        code, out = run("body", FIX / "stick.skeleton.json", pf, b, "-o", self.tmp / "m.json", "--json")
        self.assertNotEqual(code, 0); self.assertIn("values", out)

    def test_bend_angle_add_mul_and_pose_default(self):
        # {"add"}·{"mul"}: 합과 곱, {"pose", "default"}: 자세에 그 값이 없으면 default
        from drawsmith.figure.bodymesh import bend_angle, BodyMeshError
        ang = {"hand_tip.left": {"flex": 30}}
        self.assertEqual(bend_angle({"add": [5, {"mul": [0.5, {"pose": ["hand_tip.left", "flex"]}]}]}, ang, "a"), 20.0)
        self.assertEqual(bend_angle({"pose": ["hand_tip.right", "flex"], "default": 12}, ang, "a"), 12.0)
        self.assertEqual(bend_angle({"value": "hand.left.spread", "default": {"mul": [-1, 4]}}, ang, "a", {}), -4.0)
        with self.assertRaises(BodyMeshError):
            bend_angle({"mul": ["x", 2]}, ang, "a")
        # {"max"}·{"min"}: 발가락처럼 굽힘(+)과 젖힘(−)을 마디마다 다르게 나눌 때
        v = {"value": "foot.left.toes"}
        self.assertEqual(bend_angle({"max": [0, v]}, ang, "a", {"foot.left.toes": -30}), 0.0)
        self.assertEqual(bend_angle({"min": [0, v]}, ang, "a", {"foot.left.toes": -30}), -30.0)
        self.assertEqual(bend_angle({"add": [{"mul": [0.5, {"max": [0, v]}]}, {"min": [0, v]}]}, ang, "a", {"foot.left.toes": 40}), 20.0)

    def test_two_bends_on_one_bone_apply_in_order(self):
        # 한 뼈에 bend 둘 (벌림 다음 굽힘): 적힌 차례대로 돌림. 같은 축이면 각도가 더해진 것과 같음.
        top = RINGS * SEG + 1
        _, m0 = self.body(self.spec)
        piv = np.array(m0["vertices"])[4 * SEG:5 * SEG].mean(0)
        spec = dict(self.spec, bend=[{"bone": "b", "axis": [0, 0, 1], "angle": 30}, {"bone": "b", "axis": [0, 0, 1], "angle": 60}])
        _, m = self.body(spec)
        np.testing.assert_allclose(np.array(m["vertices"])[top] - piv, [-1, 0, 0], atol=1e-6)
        spec = dict(self.spec, bend=[{"bone": "b", "axis": [0, 0, 1], "angle": 90}, {"bone": "b", "axis": [1, 0, 0], "angle": 90}])
        _, m = self.body(spec)   # 두 번째 축은 첫 bend로 돈 뼈와 함께 돈 축: x → +y, 그래서 끝 -x → +z
        np.testing.assert_allclose(np.array(m["vertices"])[top] - piv, [0, 0, 1], atol=1e-6)

    def test_keep_on_bend_bone(self):
        # keep은 bend 뼈에도 쓸 수 있음 (손가락 마디). 굽힌 뒤 마디 둘레 정점이 관절에서 덜 오그라듦.
        spec = dict(self.spec, bend=[{"bone": "b", "axis": [0, 0, 1], "angle": 120}])
        _, m = self.body(spec)
        _, mk = self.body(dict(spec, keep=[{"bone": "b"}]))
        self.assertFalse(np.allclose(np.array(m["vertices"]), np.array(mk["vertices"])))
        p = write(self.tmp / "k.json", dict(self.spec, keep=[{"bone": "b"}]))
        code, out = run("body", FIX / "stick.skeleton.json", FIX / "stick.pose.json", p, "-o", self.tmp / "m.json", "--json")
        self.assertNotEqual(code, 0); self.assertIn("bend", out)

    def test_reweight_moves_weight_inside_ellipsoid(self):
        # reweight: 타원체 안 정점의 주는 뼈 가중치 일부를 받는 뼈로 (견갑 자리 등 살이 쇄골을 따라오게). 합은 그대로.
        from drawsmith.figure.bodymesh import reweight, BodyMeshError
        V = np.array([[0, 0, 0], [0.5, 0, 0], [2, 0, 0]], dtype=float)
        bones = {"a": {"head": "j0", "tail": "j1"}, "b": {"head": "j1", "tail": "j2"}}
        joints = {"j0": np.zeros(3), "j1": np.array([0, 1.0, 0]), "j2": np.array([0, 2.0, 0])}
        wts = {"a": [[0, 1.0], [1, 1.0], [2, 1.0]]}
        it = {"bone": "b", "from": ["a"], "center": [{"bone": "a", "t": 0}], "radius": [1, 1, 1], "share": 0.5}
        out = reweight([(it, "r[0]")], wts, V, joints, bones)
        a = dict((int(i), w) for i, w in out["a"]); b = dict((int(i), w) for i, w in out["b"])
        self.assertAlmostEqual(b[0], 0.5); self.assertAlmostEqual(a[0], 0.5)            # 가운데: share 만큼
        self.assertAlmostEqual(b[1], 0.25); self.assertAlmostEqual(a[1] + b[1], 1.0)    # 반 거리: 부드럽게 줄어듦
        self.assertNotIn(2, b); self.assertAlmostEqual(a[2], 1.0)                       # 밖: 그대로
        out = reweight([(dict(it, offset=[1, 0, 0]), "r[0].right")], wts, V, joints, bones)
        self.assertEqual(len(out["b"]), 0)                                         # 오른쪽 항목은 x를 뒤집음 → 중심 -1, 닿는 정점 없음
        with self.assertRaises(BodyMeshError):
            reweight([(dict(it, share=2), "r[0]")], wts, V, joints, bones)

    def test_helper_bone_moves_reweighted_vertices(self):
        # helpers: 골격에 없는 도움 뼈. 가중치는 reweight로 받고 aim으로 움직인다 (광배근 자리를 위팔과 따로).
        helper = {"bone": "h", "parent": "a", "head": "a____tail", "tail": "b____tail"}
        rw = {"bone": "h", "from": ["b"], "center": [{"bone": "b", "t": 1}], "radius": [1, 0.6, 1], "share": 1.0}
        _, m0 = self.body(dict(self.spec, helpers=[helper], reweight=[rw]))
        _, m1 = self.body(self.spec)
        np.testing.assert_allclose(m0["vertices"], m1["vertices"], atol=1e-6)    # aim이 없으면 부모(a)를 따라 그대로
        self.assertEqual(m0["bones"], ["a", "b", "h"])
        info, m2 = self.body(dict(self.spec, helpers=[helper], reweight=[rw], aim=[{"bone": "h", "dir": [1, 0, 0]}]))
        V = np.array(m2["vertices"])
        top = V[RINGS * SEG + 1] - V[4 * SEG:5 * SEG].mean(0)
        np.testing.assert_allclose(top / np.linalg.norm(top), [1, 0, 0], atol=1e-6)   # 위 뚜껑은 도움 뼈를 따라 옆으로
        np.testing.assert_allclose(V[5 * SEG:6 * SEG].mean(0)[0], V[RINGS * SEG][0], atol=1e-6)  # 타원체 밖 고리는 b(곧음) 그대로
        for bad in ({"parent": "zz"}, {"head": "nope"}, {"bone": "a"}):
            p = write(self.tmp / "bad.json", dict(self.spec, helpers=[dict(helper, **bad)]))
            code, out = run("body", FIX / "stick.skeleton.json", FIX / "stick.pose.json", p, "-o", self.tmp / "x.json", "--json")
            self.assertEqual(code, 1, out)
            self.assertIn("helpers[0]", out)

    def test_at_and_stretch_put_bone_on_joints(self):
        # at: 뼈 머리를 관절 자리로 옮김, stretch: 뼈 끝이 그 점에 닿게 뼈 방향으로만 늘림 (메시와 골격 비례가 달라도 관절이 맞음)
        J = self.joints()
        spec = dict(self.spec, aim=[{"bone": "b", "dir": [1, 0, 0], "at": "arm.left.b",
                                     "stretch": {"add": ["arm.left.b", [2, 0, 0]]}}])
        _, m = self.body(spec)
        V = np.array(m["vertices"])
        np.testing.assert_allclose(V[RINGS * SEG + 1], J["arm.left.b"] + [2, 0, 0], atol=1e-6)   # 위 뚜껑 = 끝 점
        ring = V[5 * SEG:6 * SEG]                                                               # b에만 붙은 고리 (쉼 y 1.25)
        np.testing.assert_allclose(ring.mean(0), J["arm.left.b"] + [0.5, 0, 0], atol=1e-6)    # 0.25 × 2배
        self.assertAlmostEqual(float(np.linalg.norm(ring[0] - ring.mean(0))), R, places=6)     # 굵기는 그대로
        a_ring = V[2 * SEG:3 * SEG].mean(0)                                                     # a는 그대로 (늘림이 부모에 안 감)
        np.testing.assert_allclose(a_ring - V[RINGS * SEG], [0, 0.5, 0], atol=1e-6)
        # tail: 뼈 a를 a____head→b____tail(길이 2)로 보고 길이 4로 늘이면 b에 붙은 위 뚜껑도 따라 멀어짐
        spec = dict(self.spec, aim=[{"bone": "a", "dir": [0, 1, 0], "tail": "b____tail",
                                     "stretch": {"add": ["spine", [0, 4, 0]]}}])
        _, m = self.body(spec)
        V = np.array(m["vertices"])
        np.testing.assert_allclose(V[2 * SEG:3 * SEG].mean(0) - V[RINGS * SEG], [0, 1.0, 0], atol=1e-6)  # 0.5 × 2배

    def test_stretch_volume_and_girth_set_thickness(self):
        # volume 1: 길이 2배면 굵기 1/√2배 (부피 지킴). girth: 굵기에 곱함. 둘 다 stretch 없이 쓰면 오류
        J = self.joints()
        aim = {"bone": "b", "dir": [1, 0, 0], "at": "arm.left.b", "stretch": {"add": ["arm.left.b", [2, 0, 0]]}}
        for extra, want in (({"volume": 1}, R / np.sqrt(2)), ({"girth": 1.5}, R * 1.5), ({"volume": 2, "girth": 2}, R)):
            _, m = self.body(dict(self.spec, aim=[dict(aim, **extra)]))
            ring = np.array(m["vertices"])[5 * SEG:6 * SEG]
            np.testing.assert_allclose(ring.mean(0), J["arm.left.b"] + [0.5, 0, 0], atol=1e-6)   # 길이 방향은 그대로 2배
            self.assertAlmostEqual(float(np.linalg.norm(ring[0] - ring.mean(0))), want, places=6, msg=str(extra))
        for bad in ({"volume": 3}, {"girth": 0.2}, {"volume": True}):
            p = write(self.tmp / "bad.json", dict(self.spec, aim=[dict(aim, **bad)]))
            code, out = run("body", FIX / "stick.skeleton.json", FIX / "stick.pose.json", p, "-o", self.tmp / "x.json", "--json")
            self.assertEqual(code, 1, out)
            self.assertIn("aim[0]", out)
        p = write(self.tmp / "bad.json", dict(self.spec, aim=[{"bone": "b", "dir": [1, 0, 0], "volume": 1}]))
        code, out = run("body", FIX / "stick.skeleton.json", FIX / "stick.pose.json", p, "-o", self.tmp / "x.json", "--json")
        self.assertEqual(code, 1, out)

    def test_keep_holds_thickness_at_bend(self):
        # keep: 크게 굽힌 관절의 섞임 고리(가중치 반반)가 오그라들지 않고 쉬는 굵기(둥근 고리)를 지킨다
        spec = dict(self.spec, aim=[{"bone": "b", "dir": [0.766, -0.643, 0.0]}])   # 130° 굽힘

        def ring_r(m):
            ring = np.array(m["vertices"])[4 * SEG:5 * SEG]
            return np.linalg.norm(ring - ring.mean(0), axis=1)

        info, m = self.body(spec)
        self.assertLess(ring_r(m).min(), 0.5 * R)                     # 선형 스키닝만: 안쪽이 반 넘게 눌림
        info, m2 = self.body(dict(spec, keep=[{"bone": "b"}]))
        np.testing.assert_allclose(ring_r(m2), R, atol=1e-6)          # 지킴: 고리가 그대로 둥긂
        self.assertEqual(info["kept"], ["b"])
        V1, V2 = np.array(m["vertices"]), np.array(m2["vertices"])
        np.testing.assert_allclose(V2[:4 * SEG], V1[:4 * SEG], atol=1e-12)   # 섞임 밖은 그대로
        np.testing.assert_allclose(V2[5 * SEG:], V1[5 * SEG:], atol=1e-12)
        straight = dict(self.spec, aim=[{"bone": "b", "dir": [0.0, 1.0, 0.0]}], keep=[{"bone": "b"}])
        _, m3 = self.body(straight)
        _, m4 = self.body(dict(straight, keep=[]))
        np.testing.assert_allclose(np.array(m3["vertices"]), np.array(m4["vertices"]), atol=1e-12)   # 안 굽히면 그대로
        _, out = run("body", FIX / "stick.skeleton.json", FIX / "stick.pose.json",
                     write(self.tmp / "e.json", dict(self.spec, keep=[{"bone": "b"}])), "-o", self.tmp / "x.json", "--json")
        self.assertIn("aim", out)                                       # aim 없는 뼈는 keep 못 함

    def test_keep_where_limits_to_ellipsoid(self):
        # where: keep 고침을 타원체 안 정점에만 (가운데 전부, 밖은 0)
        spec = dict(self.spec, aim=[{"bone": "b", "dir": [0.766, -0.643, 0.0]}])
        _, lin = self.body(spec)
        _, full = self.body(dict(spec, keep=[{"bone": "b"}]))
        far = {"center": [{"bone": "b", "t": 0}], "offset": [50, 0, 0], "radius": [1, 1, 1]}
        _, m = self.body(dict(spec, keep=[{"bone": "b", "where": far}]))
        np.testing.assert_allclose(np.array(m["vertices"]), np.array(lin["vertices"]), atol=1e-12)
        big = {"center": [{"bone": "b", "t": 0}], "radius": [1000, 1000, 1000]}
        _, m = self.body(dict(spec, keep=[{"bone": "b", "where": big}]))
        np.testing.assert_allclose(np.array(m["vertices"]), np.array(full["vertices"]), atol=1e-4)
        p = write(self.tmp / "bad.json", dict(spec, keep=[{"bone": "b", "where": {"center": [{"bone": "b"}], "radius": [0, 1, 1]}}]))
        code, out = run("body", FIX / "stick.skeleton.json", FIX / "stick.pose.json", p, "-o", self.tmp / "x.json", "--json")
        self.assertEqual(code, 1, out)
        self.assertIn("keep[0].where", out)

    def test_keep_axis_scales_by_rotation_axis(self):
        # axis: 관절이 그 축 둘레로 도는 몫만큼만 고친다 (도는 축과 나란하면 전부, 수직이면 0)
        spec = dict(self.spec, aim=[{"bone": "b", "dir": [0.766, -0.643, 0.0]}])
        _, lin = self.body(spec)
        _, full = self.body(dict(spec, keep=[{"bone": "b"}]))
        _, m = self.body(dict(spec, keep=[{"bone": "b", "axis": [0, 0, 2]}]))
        np.testing.assert_allclose(np.array(m["vertices"]), np.array(full["vertices"]), atol=1e-9)
        _, m = self.body(dict(spec, keep=[{"bone": "b", "axis": [1, 0, 0]}]))
        np.testing.assert_allclose(np.array(m["vertices"]), np.array(lin["vertices"]), atol=1e-9)
        p = write(self.tmp / "bad.json", dict(spec, keep=[{"bone": "b", "axis": [0, 0, 0]}]))
        code, out = run("body", FIX / "stick.skeleton.json", FIX / "stick.pose.json", p, "-o", self.tmp / "x.json", "--json")
        self.assertEqual(code, 1, out)
        self.assertIn("keep[0].axis", out)

    def test_correct_adds_shape_by_bone_direction(self):
        # correct: 뼈가 열쇠 방향을 가리키면 그 모양을 (부모 뼈를 따라) 더하고, 쉬는 방향이면 더하지 않는다
        spec = dict(self.spec, aim=[{"bone": "b", "dir": [0.766, -0.643, 0.0]}])
        _, base = self.body(spec)
        (self.tmp / "c1.target").write_text("146 1.0 0 0\n")
        (self.tmp / "c2.target").write_text("146 2.0 0 0\n")
        key = lambda f, d=(0.766, -0.643, 0.0): {"bone": "b", "parent": "a", "sigma": 10, "keys": [{"dir": list(d), "file": f}]}
        _, m1 = self.body(dict(spec, correct=[key("c1.target")]))
        _, m2 = self.body(dict(spec, correct=[key("c2.target")]))
        d1 = np.array(m1["vertices"]) - np.array(base["vertices"])
        d2 = np.array(m2["vertices"]) - np.array(base["vertices"])
        moved = np.where(np.linalg.norm(d1, axis=1) > 1e-9)[0]
        self.assertEqual(len(moved), 1)
        self.assertGreater(abs(d1[moved[0], 0]), 1e-3)
        np.testing.assert_allclose(d2, 2 * d1, atol=1e-6)
        _, far = self.body(dict(spec, correct=[key("c1.target", (0.0, 0.0, 1.0))]))   # 먼 방향 열쇠: 거의 안 더함
        self.assertLess(np.abs(np.array(far["vertices"]) - np.array(base["vertices"])).max(), 1e-3 * abs(d1[moved[0], 0]))
        p = write(self.tmp / "bad.json", dict(spec, correct=[dict(key("c1.target"), sigma=0)]))
        code, out = run("body", FIX / "stick.skeleton.json", FIX / "stick.pose.json", p, "-o", self.tmp / "x.json", "--json")
        self.assertEqual(code, 1, out)
        self.assertIn("correct[0].sigma", out)

    def test_aim_twist_fraction(self):
        # twist: roll까지 도는 각도의 그 몫만 돈다 (0이면 방향만, 1이면 roll 전부)
        base = {"bone": "b", "dir": [0.766, -0.643, 0.0]}
        _, none = self.body(dict(self.spec, aim=[base]))
        _, full = self.body(dict(self.spec, aim=[dict(base, roll=[0, 0, -1])]))
        _, zero = self.body(dict(self.spec, aim=[dict(base, roll=[0, 0, -1], twist=0)]))
        _, half = self.body(dict(self.spec, aim=[dict(base, roll=[0, 0, -1], twist=0.5)]))
        V = lambda m: np.array(m["vertices"])
        np.testing.assert_allclose(V(zero), V(none), atol=1e-9)
        self.assertGreater(np.abs(V(full) - V(none)).max(), 1e-3)
        self.assertGreater(np.abs(V(half) - V(none)).max(), 1e-3)
        self.assertGreater(np.abs(V(half) - V(full)).max(), 1e-3)
        p = write(self.tmp / "bad.json", dict(self.spec, aim=[dict(base, twist=0.5)]))
        code, out = run("body", FIX / "stick.skeleton.json", FIX / "stick.pose.json", p, "-o", self.tmp / "x.json", "--json")
        self.assertEqual(code, 1, out)
        self.assertIn("aim[0].twist", out)

    def test_aim_roll_along(self):
        # along: roll을 뼈를 따라 나눈다. 머리 쪽(t ≤ t0)은 돌지 않고 꼬리 쪽(t ≥ t1)은 다 돌며, 부모 뼈 살은 그대로
        base = {"bone": "b", "dir": [0.766, -0.643, 0.0]}
        _, none = self.body(dict(self.spec, aim=[base]))
        _, full = self.body(dict(self.spec, aim=[dict(base, roll=[0, 0, -1])]))
        _, part = self.body(dict(self.spec, aim=[dict(base, roll=[0, 0, -1], along=[0.3, 0.9])]))
        V = lambda m: np.array(m["vertices"])
        ring = lambda i: slice(i * SEG, (i + 1) * SEG)   # 뼈 b: 고리 4(t=0) ~ 고리 8(t=1)
        for i in (2, 4, 5):   # 부모 뼈 살, 섞임 고리, t = 0.25
            np.testing.assert_allclose(V(part)[ring(i)], V(none)[ring(i)], atol=1e-9)
        np.testing.assert_allclose(V(part)[ring(RINGS - 1)], V(full)[ring(RINGS - 1)], atol=1e-9)
        for i in (6, 7):      # 사이: 어느 쪽과도 다르고, 뼈 축에서 떨어진 거리는 그대로 (축 둘레로만 돎)
            self.assertGreater(np.abs(V(part)[ring(i)] - V(none)[ring(i)]).max(), 1e-3)
            self.assertGreater(np.abs(V(part)[ring(i)] - V(full)[ring(i)]).max(), 1e-3)
            c = V(none)[ring(i)].mean(0)
            np.testing.assert_allclose(np.linalg.norm(V(part)[ring(i)] - c, axis=1), np.linalg.norm(V(none)[ring(i)] - c, axis=1), atol=1e-6)
        for bad in (dict(base, along=[0.3, 0.9]), dict(base, roll=[0, 0, -1], along=[0.9, 0.3]), dict(base, roll=[0, 0, -1], along=[0.3])):
            p = write(self.tmp / "bad.json", dict(self.spec, aim=[bad]))
            code, out = run("body", FIX / "stick.skeleton.json", FIX / "stick.pose.json", p, "-o", self.tmp / "x.json", "--json")
            self.assertEqual(code, 1, out)
            self.assertIn("aim[0].along", out)

    def test_correct_weights(self):
        from drawsmith.figure.bodymesh import correct_weights
        up, side, fwd = np.array([0, 1.0, 0]), np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
        w = correct_weights(side, -up, [side, fwd], 20)
        self.assertAlmostEqual(w[0] / w.sum(), 1.0, places=2)
        self.assertLess(w.sum(), 1.0 + 1e-12)
        w = correct_weights(-up, -up, [side], 20)   # 쉬는 방향이면 0에 가까움
        self.assertLess(w[0], 0.01)

    def test_keep_where_offset_mirrors_on_right(self):
        # keep where는 "keep[i].right.where" 이름으로 와도 오른쪽에서 offset x를 뒤집는다
        from drawsmith.figure.bodymesh import ellipsoid
        V = np.array([[1.0, 0, 0], [-1.0, 0, 0]])
        it = {"center": [{"bone": "b", "t": 0}], "offset": [1, 0, 0], "radius": [0.5, 0.5, 0.5]}
        bones, joints = {"b": {"head": "h", "tail": "t"}}, {"h": np.zeros(3), "t": np.array([0, 1.0, 0])}
        left = ellipsoid(it, "keep[0].left.where", V, joints, bones)
        right = ellipsoid(it, "keep[0].right.where", V, joints, bones)
        self.assertEqual((left[0], left[1]), (1.0, 0.0))
        self.assertEqual((right[0], right[1]), (0.0, 1.0))

    def test_side_expansion_and_errors(self):
        spec = dict(self.spec, sides={"left": "a", "right": "b"},
                    aim=[{"bone": "{S}", "dir": {"sub": ["arm.left.c", "arm.left.b"]}}])
        info, _ = self.body(spec)
        self.assertEqual(info["aimed"], 2)
        p = write(self.tmp / "bad.json", dict(self.spec, oops=1))
        code, out = run("body", FIX / "stick.skeleton.json", FIX / "stick.pose.json", p, "-o", self.tmp / "x.json", "--json")
        self.assertEqual(code, 1)
        self.assertIn("모르는 키", json.loads(out)["error"])
        p = write(self.tmp / "bad2.json", dict(self.spec, aim=[{"bone": "zz", "dir": [0, 1, 0]}]))
        code, out = run("body", FIX / "stick.skeleton.json", FIX / "stick.pose.json", p, "-o", self.tmp / "x.json", "--json")
        self.assertEqual(json.loads(out)["where"], "aim[0].bone")
        p = write(self.tmp / "bad3.json", dict(self.spec, rig={"skeleton": "nope", "weights": "c.w"}))
        code, out = run("body", FIX / "stick.skeleton.json", FIX / "stick.pose.json", p, "-o", self.tmp / "x.json", "--json")
        self.assertEqual(json.loads(out)["where"], "rig.skeleton")

    def outline(self, name="o.json", *extra):
        code, out = run("outline", self.tmp / "m.json", "-o", self.tmp / name, "--json", *extra)
        self.assertEqual(code, 0, out)
        return json.loads(out), json.loads((self.tmp / name).read_text())

    def test_outline_straight_cylinder(self):
        self.body(self.spec)
        info, o = self.outline()
        items = {p["id"]: p for p in o["polygons"]}
        self.assertEqual(o["camera"]["origin"], [300.0, 900.0])
        sil = np.array(items["silhouette"]["points"])
        self.assertAlmostEqual(sil[:, 0].max() - sil[:, 0].min(), 2 * R * 100, delta=3)
        self.assertAlmostEqual(sil[:, 1].max() - sil[:, 1].min(), 200, delta=8)   # pitch -5라 뚜껑이 조금 보임
        lines = [p for p in o["polygons"] if p["id"].startswith("line/")]
        allp = np.concatenate([np.array(p["points"]) for p in lines])
        self.assertAlmostEqual(np.ptp(allp[:, 0]), 2 * R * 100, delta=3)        # 윤곽 모서리가 실루엣을 덮음
        self.assertAlmostEqual(np.ptp(allp[:, 1]), np.ptp(sil[:, 1]), delta=4)
        self.assertTrue(all(p["kind"] == "outer" for p in lines))
        self.assertEqual(info["lines"], len(lines))
        # 결정성
        self.outline("o2.json")
        self.assertEqual((self.tmp / "o.json").read_bytes(), (self.tmp / "o2.json").read_bytes())

    def test_outline_overlap_line(self):
        # 아래 뼈를 앞으로 꺾으면(카메라 쪽) 위 토막이 아래 토막 앞을 지나며 겹침 선이 생긴다
        spec = dict(self.spec, aim=[{"bone": "b", "dir": [0.0, -0.2, 1.0]}])
        self.body(spec)
        _, o = self.outline()
        inner = [p for p in o["polygons"] if p.get("kind") == "inner"]
        self.assertTrue(inner, [p["kind"] for p in o["polygons"]])

    def test_open_lines_in_polygon_file_and_curve(self):
        from drawsmith.geometry import clip
        self.body(self.spec)
        _, o = self.outline()
        ids = [i for i, _ in clip.read_polygons(o)]
        self.assertEqual(ids, [p["id"] for p in o["polygons"] if p.get("closed", True)])   # 영역으로는 닫힌 것만
        o["polygons"].append({"id": "line/open", "points": [[0, 0], [10, 5]], "closed": False, "kind": "inner"})
        write(self.tmp / "o.json", o)
        self.assertNotIn("line/open", [i for i, _ in clip.read_polygons(o)])
        open_id = "line/open"
        plan = write(self.tmp / "plan.json", {"format": "drawsmith.curves/1", "lines": {"a": f"o.json#{open_id}"},
                                               "curves": [{"id": "contour/a", "line": "a", "smooth": 2}]})
        code, out = run("curve", plan, "-o", self.tmp / "s.json", "--json")
        self.assertEqual(code, 0, out)
        self.assertEqual(json.loads(out)["report"][0]["id"], "contour/a")


if __name__ == "__main__":
    unittest.main()
