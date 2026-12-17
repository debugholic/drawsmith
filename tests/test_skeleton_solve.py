"""골격 계산 검사 (t16, ARCHITECTURE.md D-03 계산 방법, AC "동세 곡선", AC "시점별 단축").

고정 데이터 `tests/fixtures/stick.*.json`은 막대 골격이다. 체형 값이 아니다.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from drawsmith import cli
from drawsmith.core.spline import Spline3
from drawsmith.skeleton import schema
from drawsmith.skeleton.ik import two_bone
from drawsmith.skeleton.schema import SkeletonError
from drawsmith.skeleton.solve import _local_matrix, local_angles, place_on_curve, solve

FIXTURES = Path(__file__).parent / "fixtures"
SKELETON = json.loads((FIXTURES / "stick.skeleton.json").read_text(encoding="utf-8"))
POSE = json.loads((FIXTURES / "stick.pose.json").read_text(encoding="utf-8"))
ROOT = Path(__file__).resolve().parent.parent


def pose(**edit) -> dict:
    p = {"format": "drawsmith.pose/1"}
    p.update(copy.deepcopy(edit))
    return p


def bend(amount: float, height: float = 2.0) -> list:
    """뿌리 (0, 4, 0)에서 위로 가며 앞(+z)으로 휘는 곡선."""
    return [[0, 4, 0], [0, 4 + height / 2, amount], [0, 4 + height, 0]]


ON_CURVE = 1e-4
"""곡선 위 판정 허용치. 곡선을 20001점으로 찍으므로 표본 간격의 절반(약 5e-5)까지는 오차가 난다."""


def on_spline(points, curve_points) -> float:
    """점들과 곡선 사이 가장 먼 거리 (촘촘한 표본 기준)."""
    dense = Spline3(np.array(curve_points, float)).at(np.linspace(0, 1, 20001))
    return max(float(np.min(np.linalg.norm(dense - p, axis=1))) for p in points)


class SolveTest(unittest.TestCase):
    def setUp(self):
        self.sk = schema.parse_skeleton(copy.deepcopy(SKELETON))
        self.i = self.sk.index

    def run_pose(self, data):
        return solve(self.sk, schema.parse_pose(data, self.sk))

    def placed(self, data):
        return place_on_curve(schema.parse_pose(data, self.sk).curves[0], self.sk).points

    def assert_bone_lengths(self, solved):
        for i, p in enumerate(self.sk.parents):
            if p >= 0:
                self.assertAlmostEqual(np.linalg.norm(solved.positions[i] - solved.positions[p]),
                                       np.linalg.norm(self.sk.offsets[i]), places=9, msg=self.sk.names[i])

    def assert_rigid_child(self, solved, child):
        """부모가 돌면 자식 뼈도 같이 돈다: 부모 회전 좌표에서 자식 오프셋이 기준 자세 그대로."""
        p = self.sk.parents[child]
        local = solved.rotations[p].T @ (solved.positions[child] - solved.positions[p])
        np.testing.assert_allclose(local, self.sk.offsets[child], atol=1e-9)

    def test_empty_pose_is_rest_pose(self):
        s = self.run_pose(pose())
        np.testing.assert_allclose(s.positions, self.sk.rest_positions(), atol=1e-12)
        np.testing.assert_allclose(s.rotations, np.broadcast_to(np.eye(3), s.rotations.shape), atol=1e-12)
        self.assertEqual(s.warnings, ())

    def test_fixture_pose_keeps_bones_and_rotations_orthonormal(self):
        s = self.run_pose(POSE)
        self.assert_bone_lengths(s)
        for R in s.rotations:
            np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(R), 1.0, places=12)

    def test_curve_change_moves_joints_onto_new_curve(self):
        """AC "동세 곡선": 곡선만 바꾸면 곡선 관절이 새 곡선 위에 오고, 붙은 팔은 꺾이지 않고 따라온다."""
        for amount in (0.0, 0.3, 0.8, -0.6):
            with self.subTest(bend=amount):
                data = pose(curves=[{"id": "g", "points": bend(amount), "joints": ["root", "spine", "top"]}])
                s = self.run_pose(data)
                trio = s.positions[[0, 1, 2]]
                self.assertLess(on_spline(trio, bend(amount)), ON_CURVE)
                np.testing.assert_allclose(trio, self.placed(data), atol=1e-12)
                self.assert_bone_lengths(s)
                self.assert_rigid_child(s, self.i["arm.left.a"])

    def test_curve_shape_without_root_follows_parent(self):
        data = pose(curves=[{"id": "arm", "points": [[3, 3, 0], [3.4, 2, 0.4], [3, 1, 0.8]],
                             "joints": ["arm.left.a", "arm.left.b", "arm.left.c"]}])
        s = self.run_pose(data)
        js = [self.i[n] for n in ("arm.left.a", "arm.left.b", "arm.left.c")]
        placed = self.placed(data)
        np.testing.assert_allclose(s.positions[js[0]], self.sk.rest_positions()[js[0]], atol=1e-12)
        np.testing.assert_allclose(s.positions[js] - s.positions[js[0]], placed - placed[0], atol=1e-9)
        self.assertTrue(any("부모에서 이어진 자리" in w for w in s.warnings))

    def test_curve_child_to_parent_order(self):
        pts = [[0, 6, 0], [0.3, 5, 0], [0, 4, 0]]
        s = self.run_pose(pose(curves=[{"id": "g", "points": pts, "joints": ["top", "spine", "root"]}]))
        self.assertLess(on_spline(s.positions[[0, 1, 2]], pts), ON_CURVE)
        np.testing.assert_allclose(s.positions[2], [0, 6, 0], atol=1e-9)

    def test_curve_short_and_long_warn(self):
        joints = ["root", "spine", "top"]
        short = self.run_pose(pose(curves=[{"id": "g", "points": bend(0, 1.2), "joints": joints}]))
        self.assertTrue(any("짧아" in w for w in short.warnings))
        self.assert_bone_lengths(short)
        long = self.run_pose(pose(curves=[{"id": "g", "points": bend(0, 3.0), "joints": joints}]))
        self.assertTrue(any("길어" in w and "1.0000" in w for w in long.warnings))

    def test_two_branch_curve_fits_first_branch_exactly(self):
        data = pose(curves=[{"id": "t", "points": [[0, 6.2, 0.3], [0, 5, 0], [1, 5.2, 0.2]],
                             "joints": ["top", "spine", "arm.left.a"]}])
        s = self.run_pose(data)
        pl = self.placed(data)
        d_top = s.positions[self.i["top"]] - s.positions[self.i["spine"]]
        want = pl[0] - pl[1]
        np.testing.assert_allclose(d_top / np.linalg.norm(d_top), want / np.linalg.norm(want), atol=1e-9)
        self.assert_bone_lengths(s)

    def test_curve_joint_uses_twist_only(self):
        c = [{"id": "g", "points": bend(0.4), "joints": ["root", "spine", "top"]}]
        base = self.run_pose(pose(curves=c))
        s = self.run_pose(pose(curves=c, rotations={"spine": {"flex": 30, "twist": 90}}))
        np.testing.assert_allclose(s.positions[[0, 1, 2]], base.positions[[0, 1, 2]], atol=1e-12)
        self.assertTrue(any("flex" in w and "spine" in w for w in s.warnings))
        a = self.i["arm.left.a"]
        moved = s.positions[a] - s.positions[1]
        before = base.positions[a] - base.positions[1]
        axis = s.positions[2] - s.positions[1]
        axis /= np.linalg.norm(axis)
        self.assertAlmostEqual(float(np.dot(moved, axis)), float(np.dot(before, axis)), places=9)
        self.assertGreater(float(np.dot(np.cross(before, moved), axis)), 0.0)

    def test_ik_reaches_target_with_pole_side(self):
        for pole in ([0, 0, 1], [0, 0, -1]):
            with self.subTest(pole=pole):
                s = self.run_pose(pose(ik={"leg.left": {"target": [0.6, 1.0, 0.5], "pole": pole}}))
                a, b, c = (self.i[n] for n in ("leg.left.a", "leg.left.b", "leg.left.c"))
                np.testing.assert_allclose(s.positions[c], [0.6, 1.0, 0.5], atol=1e-9)
                self.assertLess(s.ik["leg.left"]["distance"], 1e-9)
                self.assert_bone_lengths(s)
                u = s.positions[c] - s.positions[a]
                u /= np.linalg.norm(u)
                side = s.positions[b] - s.positions[a]
                side -= np.dot(side, u) * u
                self.assertGreater(float(np.dot(side, pole)), 0.0)
                self.assertEqual(s.warnings, ())

    def test_ik_hinge_bends_mid_joint_on_its_flex_axis_only(self):
        a, b, c = (self.i[n] for n in ("leg.left.a", "leg.left.b", "leg.left.c"))
        for pole in ([0, 0, 1], [0, 0, -1], [1, 0, 0.3]):
            for twist in (0, 40):
                with self.subTest(pole=pole, twist=twist):
                    plain = self.run_pose(pose(ik={"leg.left": {"target": [0.6, 1.0, 0.5], "pole": pole}},
                                               rotations={"leg.left.a": {"twist": twist}}))
                    s = self.run_pose(pose(ik={"leg.left": {"target": [0.6, 1.0, 0.5], "pole": pole, "hinge": True}},
                                           rotations={"leg.left.a": {"twist": twist}}))
                    np.testing.assert_allclose(s.positions, plain.positions, atol=1e-9)
                    for W in s.rotations:
                        np.testing.assert_allclose(W @ W.T, np.eye(3), atol=1e-9)
                    g = local_angles(s.rotations[a].T @ s.rotations[b], self.sk.frames[b])
                    self.assertAlmostEqual(g["abduct"], 0.0, places=6)
                    self.assertAlmostEqual(g["twist"], 0.0, places=6)
                    self.assertGreater(g["flex"], 0.0)
                    self.assert_rigid_child(s, b)
                    self.assertEqual(any("경첩" in w for w in s.warnings), twist != 0)

    def test_ik_unreachable_warns_and_points_at_target(self):
        target = np.array([0.5, -5.0, 0.0])
        s = self.run_pose(pose(ik={"leg.left": {"target": target.tolist(), "pole": [0, 0, 1]}}))
        a, c = self.i["leg.left.a"], self.i["leg.left.c"]
        self.assertTrue(any("닿지 않습니다" in w for w in s.warnings))
        d = s.positions[c] - s.positions[a]
        want = target - s.positions[a]
        np.testing.assert_allclose(d / np.linalg.norm(d), want / np.linalg.norm(want), atol=1e-9)
        self.assertAlmostEqual(float(np.linalg.norm(d)), 3.5 * 0.9995, places=9)
        self.assertGreater(s.ik["leg.left"]["distance"], 1.0)

    def test_ik_follows_rotated_parent(self):
        """뿌리 관절이 돌아 사슬 뿌리 자리가 바뀌어도 IK 끝은 목표에 닿는다."""
        s = self.run_pose(pose(rotations={"root": {"twist": 40, "flex": 10}},
                               ik={"leg.left": {"target": [0.3, 1.0, 0.8], "pole": [0, 0, 1]}}))
        np.testing.assert_allclose(s.positions[self.i["leg.left.c"]], [0.3, 1.0, 0.8], atol=1e-9)

    def test_ik_root_twist_keeps_target(self):
        s = self.run_pose(pose(ik={"leg.left": {"target": [0.6, 1.0, 0.5], "pole": [0, 0, 1]}},
                               rotations={"leg.left.a": {"twist": 25}}))
        np.testing.assert_allclose(s.positions[self.i["leg.left.c"]], [0.6, 1.0, 0.5], atol=1e-9)

    def test_ik_root_with_curve_child_is_rejected(self):
        data = copy.deepcopy(SKELETON)
        data["joints"].append({"name": "leg.left.x", "parent": "leg.left.a", "length": 0.3,
                               "direction": [1, 0, 0]})
        sk = schema.parse_skeleton(data)
        p = pose(curves=[{"id": "c", "points": [[0.5, 4, 0], [0.8, 4, 0]], "joints": ["leg.left.a", "leg.left.x"]}],
                 ik={"leg.left": {"target": [0.6, 1, 0.5], "pole": [0, 0, 1]}})
        with self.assertRaises(SkeletonError) as cm:
            schema.parse_pose(p, sk)
        self.assertEqual(cm.exception.where, 'ik["leg.left"]')

    def test_rotations_forward_kinematics(self):
        s = self.run_pose(pose(rotations={"arm.left.b": {"flex": 90}}))
        b, c = self.i["arm.left.b"], self.i["arm.left.c"]
        # flex_axis +x, 뼈 -y: +x 축으로 90° 돌면 -y가 -z로 간다.
        np.testing.assert_allclose(s.positions[c] - s.positions[b], [0, 0, -1], atol=1e-12)

    def test_overrides_change_only_given_axis(self):
        s = self.run_pose(pose(rotations={"arm.left.b": {"flex": 30, "abduct": 12, "twist": 10}},
                               overrides={"arm.left.b": {"flex": 50}}))
        b = self.i["arm.left.b"]
        L = s.rotations[self.sk.parents[b]].T @ s.rotations[b]
        got = local_angles(L, self.sk.frames[b])
        for axis, want in (("flex", 50), ("abduct", 12), ("twist", 10)):
            self.assertAlmostEqual(got[axis], want, places=9, msg=axis)

    def test_override_after_ik_warns_distance(self):
        s = self.run_pose(pose(ik={"leg.left": {"target": [0.6, 1.0, 0.5], "pole": [0, 0, 1]}},
                               overrides={"leg.left.b": {"flex": 10}}))
        self.assertGreater(s.ik["leg.left"]["distance"], 1e-3)
        self.assertTrue(any("overrides" in w and "leg.left" in w for w in s.warnings))

    def test_local_angles_round_trip(self):
        rng = np.random.default_rng(16)
        for frame in self.sk.frames:
            for flex, abduct, twist in rng.uniform([-170, -85, -170], [170, 85, 170], (20, 3)):
                got = local_angles(_local_matrix(frame, {"flex": flex, "abduct": abduct, "twist": twist}), frame)
                self.assertAlmostEqual(got["flex"], flex, places=7)
                self.assertAlmostEqual(got["abduct"], abduct, places=7)
                self.assertAlmostEqual(got["twist"], twist, places=7)

    def test_local_angles_gimbal_lock_rebuilds_same_rotation(self):
        frame = self.sk.frames[self.i["arm.left.b"]]
        for abduct in (90, -90):
            L = _local_matrix(frame, {"flex": 30, "abduct": abduct, "twist": 20})
            got = local_angles(L, frame)
            self.assertEqual(got["twist"], 0.0)
            np.testing.assert_allclose(_local_matrix(frame, got), L, atol=1e-9)

    def test_same_input_same_values(self):
        a, b = self.run_pose(POSE), self.run_pose(POSE)
        self.assertEqual(a.positions.tobytes(), b.positions.tobytes())
        self.assertEqual(a.rotations.tobytes(), b.rotations.tobytes())
        self.assertEqual(a.warnings, b.warnings)


class TwoBoneTest(unittest.TestCase):
    def test_lengths_and_fold_limit(self):
        sol = two_bone([0, 0, 0], [0.1, 0, 0], 2.0, 1.0, [0, 1, 0], [1, 0, 0])
        self.assertAlmostEqual(np.linalg.norm(sol.mid), 2.0, places=12)
        self.assertAlmostEqual(np.linalg.norm(sol.end - sol.mid), 1.0, places=12)
        self.assertTrue(any("너무 가깝" in n for n in sol.notes))

    def test_pole_parallel_uses_fallback(self):
        sol = two_bone([0, 0, 0], [0, -2, 0], 1.5, 1.5, [0, -1, 0], [0, 0, 1])
        self.assertGreater(sol.mid[2], 0.0)
        self.assertTrue(any("pole" in n for n in sol.notes))

    def test_target_at_root(self):
        sol = two_bone([0, 0, 0], [0, 0, 0], 1.0, 1.0, [0, 0, 1], [0, -1, 0])
        self.assertTrue(all(math.isfinite(v) for v in sol.mid))
        self.assertTrue(any("같은 위치" in n for n in sol.notes))


class SkeletonCliTest(unittest.TestCase):
    BODY = str(FIXTURES / "stick.skeleton.json")
    POSE_FILE = str(FIXTURES / "stick.pose.json")

    def run_cli(self, *argv) -> tuple[int, dict]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = cli.main(["skeleton", *argv, "--json"])
        return code, json.loads(out.getvalue())

    def joint(self, result, name):
        return next(j for j in result["joints"] if j["name"] == name)

    def bone(self, result, to):
        return next(b for b in result["bones"] if b["to"] == to)

    def test_json_report(self):
        code, r = self.run_cli(self.BODY, self.POSE_FILE)
        self.assertEqual(code, 0)
        self.assertTrue(r["ok"])
        self.assertEqual(r["camera"]["view"], "front")
        self.assertEqual(r["camera"]["pitch"], -5)
        self.assertEqual(len(r["joints"]), 9)
        self.assertEqual(len(r["bones"]), 8)
        self.assertEqual(set(self.joint(r, "root")), {"name", "position", "screen", "depth", "pixel"})
        self.assertLess(r["ik"]["leg.left"]["distance"], 1e-6)
        self.assertTrue(r["warnings"])
        # 정면: 인물 왼쪽(+x) 관절이 화면 오른쪽(기본 목표점 픽셀 x 0보다 큼).
        self.assertGreater(self.joint(r, "arm.left.a")["pixel"][0], 0)
        for j in r["joints"]:
            self.assertEqual(j["pixel"], [round(v * 1024) / 1024 for v in j["pixel"]])

    def test_foreshortening_differs_by_view(self):
        """AC "시점별 단축": 같은 자세에서 앞으로 나온 정강이의 단축 비율이 시점마다 다르다."""
        ratios = {}
        for view in ("front", "three_quarter_left", "side_left"):
            code, r = self.run_cli(self.BODY, self.POSE_FILE, "--view", view)
            self.assertEqual(code, 0)
            self.assertEqual(r["camera"]["view"], view)
            self.assertEqual(r["camera"]["pitch"], -5)
            ratios[view] = self.bone(r, "leg.left.b")["foreshortening"]
            self.assertAlmostEqual(self.bone(r, "leg.left.b")["length"], 2.0, places=6)
        self.assertEqual(len(set(ratios.values())), 3, ratios)

    def test_scale_and_origin(self):
        _, a = self.run_cli(self.BODY, self.POSE_FILE)
        _, b = self.run_cli(self.BODY, self.POSE_FILE, "--scale", "100", "--origin", "0", "0")
        ja, jb = self.joint(a, "top"), self.joint(b, "top")
        self.assertAlmostEqual(jb["pixel"][0], ja["screen"][0] * 100, delta=1 / 1024)
        self.assertAlmostEqual(jb["pixel"][1], -ja["screen"][1] * 100, delta=1 / 1024)

    def test_errors(self):
        with tempfile.TemporaryDirectory() as d:
            bad_pose = Path(d, "p.json")
            bad_pose.write_text(json.dumps({"format": "drawsmith.pose/1", "rotations": {"ghost": {"flex": 1}}}),
                                encoding="utf-8")
            cam_pose = Path(d, "c.json")
            cam_pose.write_text(json.dumps({"format": "drawsmith.pose/1", "camera": {"view": "far"}}),
                                encoding="utf-8")
            cases = [
                ((str(Path(d, "none.json")), self.POSE_FILE), ""),
                ((self.BODY, str(bad_pose)), 'rotations["ghost"]'),
                ((self.BODY, str(cam_pose)), "camera"),
                ((self.BODY, self.POSE_FILE, "--view", "far"), "--view"),
                ((self.BODY, self.POSE_FILE, "--scale", "0"), "--scale"),
            ]
            for argv, where in cases:
                with self.subTest(where=where):
                    code, r = self.run_cli(*argv)
                    self.assertEqual(code, 1)
                    self.assertFalse(r["ok"])
                    self.assertEqual(r["where"], where)

    def test_separate_processes_same_output(self):
        env = dict(os.environ, PYTHONPATH=str(ROOT))
        outs = [subprocess.run([sys.executable, "-m", "drawsmith", "skeleton", self.BODY, self.POSE_FILE,
                                "--view", "three_quarter_right", "--json"],
                               capture_output=True, text=True, env=env, check=True).stdout for _ in range(2)]
        self.assertEqual(outs[0], outs[1])


if __name__ == "__main__":
    unittest.main()
