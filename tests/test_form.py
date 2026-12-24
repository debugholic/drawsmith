"""다른 몸 얹기 검사 (D-42): 격자 섞기, 뼈의 움직임, 허리 뒤의 오목한 곳. 장난감 몸통(세로 관)으로 engine/form.js를 직접 부른다."""
from __future__ import annotations

import json
import shutil
import subprocess
import unittest
from pathlib import Path

ENGINE = Path(__file__).resolve().parent.parent / "drawsmith" / "engine"
SETUP = """
const D = {ranges: {}, names: ['pelvis', 'waist', 'chest', 'neck']}, N = D.names, IDX = {}; N.forEach((n, i) => IDX[n] = i);
const R2D = 180 / Math.PI, sub = (a, b) => a.map((v, i) => v - b[i]), add = (a, b) => a.map((v, i) => v + b[i]), mul = (a, k) => a.map(v => v * k);
const norm = a => Math.hypot(...a), unit = a => mul(a, 1 / norm(a)), mv = (M, v) => M.map(r => r[0] * v[0] + r[1] * v[1] + r[2] * v[2]);
const tr = M => M[0].map((_, i) => M.map(r => r[i])), mm = (A, B) => A.map(r => tr(B).map(c => r[0] * c[0] + r[1] * c[1] + r[2] * c[2]));
const turnX = deg => { const c = Math.cos(deg / R2D), s = Math.sin(deg / R2D); return [[1, 0, 0], [0, c, -s], [0, s, c]]; };
const MESH = {}, V = [], I = [], ROWS = 41, AROUND = 24;   // 뒤쪽 허리가 0.2만큼 파인 관
for (let r = 0; r < ROWS; r++) for (let a = 0; a < AROUND; a++) { const y = r * 0.05, t = 2 * Math.PI * a / AROUND, back = Math.max(0, -Math.cos(t));
  V.push(0.4 * Math.sin(t), y, (0.4 - 0.2 * back * Math.exp(-(((y - 1) / 0.25) ** 2))) * Math.cos(t)); if (r) { const p = r * AROUND + a, q = r * AROUND + (a + 1) % AROUND; I.push(p, q, p - AROUND, q, q - AROUND, p - AROUND); } }
MESH.count = V.length / 3; MESH.I = I; MESH.PJ = new Uint8Array(MESH.count); MESH.V = Float32Array.from(V);
"""


@unittest.skipUnless(shutil.which("node"), "node가 없음")
class FormTest(unittest.TestCase):
    def js(self, code):
        src = SETUP + (ENGINE / "form.js").read_text(encoding="utf-8") + "\nconsole.log(JSON.stringify((() => {" + code + "})()));"
        out = subprocess.run(["node", "-"], input=src, capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr[-500:])
        return json.loads(out.stdout)

    def test_fine_points_keep_the_remainder(self):
        got = self.js("""globalThis.b64 = (s, T) => T.from(s); const F = formData({fine: [1], cells: [{q: 0.5, V: [2, 2, 2, 4, 4, 4], low: [125, 0, -125]}]}); return Array.from(F.cells[0].V);""")
        self.assertEqual(got, [1, 1, 1, 2.25, 2, 1.75])

    def test_mix_between_cells(self):
        got = self.js("""const c = v => ({V: Float32Array.of(v), P: [[v, 0, 0]], hands: {}}), F = {joints: ['pelvis'], muscle: [0, 1], fat: [0, 2], cells: [c(0), c(4), c(8), c(12)]};
          return [formMix(F, 0, 0), formMix(F, 0.5, 1), formMix(F, 9, 9)].map(m => [m.V[0], m.P.pelvis[0]]);""")
        self.assertEqual(got, [[0, 0], [6, 6], [12, 12]])   # 범위 밖은 끝 칸

    def test_motion_is_relative_to_standing(self):
        got = self.js("""const A = {R: turnX(20), t: [1, 2, 3]}, B = {R: turnX(65), t: [0, 1, 0]}, X = after(B, A), p = [0.3, 0.2, 0.1];
          const same = after(A, A), go = (T, v) => add(mv(T.R, v), T.t); return [go(same, p), sub(go(X, go(A, p)), go(B, p))];""")
        for a, b in zip(got[0], [0.3, 0.2, 0.1]):
            self.assertAlmostEqual(a, b, places=9)
        self.assertLess(max(map(abs, got[1])), 1e-9)

    def test_hollow_fills_only_when_bent_forward(self):
        got = self.js("""FORM = {V: MESH.V, P: {pelvis: [0, 0.3, 0], neck: [0, 2, 0]}}; const at = 20 * AROUND + AROUND / 2, far = 4 * AROUND, rest = {R: turnX(0)};
          return [0, 30, 90, -40].map(d => { const V = formRest([null, rest, null, {R: turnX(d)}]); return [V[3 * at + 2], V[3 * far + 2]]; });""")
        still, half, full, back = got
        self.assertAlmostEqual(still[0], -0.2, places=5)
        self.assertAlmostEqual(back[0], -0.2, places=5)   # 뒤로 젖히면 그대로
        self.assertLess(half[0], still[0] - 0.01)
        self.assertLess(full[0], half[0] - 0.01)
        self.assertGreater(full[0], -0.41)                # 둘레보다 더 부풀지 않음
        self.assertAlmostEqual(full[1], still[1], places=3)   # 앞쪽은 그대로

    def test_soft_keeps_standing_and_irons_wrinkles(self):
        got = self.js("""const SIDES = [], n = MESH.count, Q = [], E = [], W = new Float32Array(n).fill(1), nb = new Uint16Array(n), deg = new Float32Array(n), seen = {};
          for (let r = 0; r < ROWS; r++) for (let a = 0; a < AROUND; a++) { const p = r * AROUND + a, q = r * AROUND + (a + 1) % AROUND; nb[p] = q; E.push(p, q); if (r) { E.push(p, p - AROUND); Q.push(p - AROUND, q - AROUND, q, p); } }
          for (const i of E) deg[i]++; MESH.soft = {n, its: 16, E, Q, nb, W, deg}; const more = n + E.length / 2 + Q.length / 4, grow = X => { const Y = new Float32Array(3 * more); Y.set(X); return Y; };
          globalThis.SIDES = SIDES; const rest = grow(MESH.V), a = rest.slice(), b = rest.slice(), k = 3 * (20 * AROUND) + 2; b[k] += 0.1; formSoft(a, rest); formSoft(b, rest); let e = 0; for (let i = 0; i < 3 * n; i++) e = Math.max(e, Math.abs(a[i] - rest[i])); return [e, b[k] - rest[k]];""")
        self.assertLess(got[0], 1e-6)     # 선 자세는 그대로
        self.assertLess(got[1], 0.04)     # 혼자 튀어나온 점은 둘레로 돌아감


if __name__ == "__main__":
    unittest.main()
