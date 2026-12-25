// ---------- 벡터·행렬 ----------
const add = (a, b) => [a[0]+b[0], a[1]+b[1], a[2]+b[2]], sub = (a, b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
const mul = (a, s) => [a[0]*s, a[1]*s, a[2]*s], dot = (a, b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
const norm = a => Math.hypot(a[0], a[1], a[2]), unit = a => mul(a, 1 / norm(a));
const reject = (v, ax) => sub(v, mul(ax, dot(v, ax)));
const mv = (M, v) => [M[0][0]*v[0]+M[0][1]*v[1]+M[0][2]*v[2], M[1][0]*v[0]+M[1][1]*v[1]+M[1][2]*v[2], M[2][0]*v[0]+M[2][1]*v[1]+M[2][2]*v[2]];
const mm = (A, B) => A.map(r => [0,1,2].map(j => r[0]*B[0][j]+r[1]*B[1][j]+r[2]*B[2][j]));
const tr = A => [0,1,2].map(i => [0,1,2].map(j => A[j][i]));
const I3 = () => [[1,0,0],[0,1,0],[0,0,1]];
const R2D = 180 / Math.PI;
function axisAngle(axis, deg) {
  const n = norm(axis); const [x, y, z] = mul(axis, 1 / n); const h = deg / R2D / 2;
  const w = Math.cos(h), s = Math.sin(h), X = x*s, Y = y*s, Z = z*s;
  return [[1-2*(Y*Y+Z*Z), 2*(X*Y-w*Z), 2*(X*Z+w*Y)], [2*(X*Y+w*Z), 1-2*(X*X+Z*Z), 2*(Y*Z-w*X)], [2*(X*Z-w*Y), 2*(Y*Z+w*X), 1-2*(X*X+Y*Y)]];
}
const anat = (f, a, t) => mm(mm(axisAngle([1,0,0], f), axisAngle([0,0,1], a)), axisAngle([0,1,0], t));
const localMatrix = (F, g) => mm(mm(F, anat(g.flex||0, g.abduct||0, g.twist||0)), tr(F));
function localAngles(L, F) {
  const R = mm(mm(tr(F), L), F); const sb = Math.max(-1, Math.min(1, -R[0][1])); const ab = Math.asin(sb);
  let fl, tw;
  if (Math.sqrt(Math.max(0, 1 - sb*sb)) > 1e-9) { fl = Math.atan2(R[2][1], R[1][1]); tw = Math.atan2(R[0][2], R[0][0]); }
  else { tw = 0; fl = Math.atan2(-R[1][2], R[1][0] * sb); }
  return {flex: fl*R2D, abduct: ab*R2D, twist: tw*R2D};
}
function rotBetween(v, d, hint) {
  v = unit(v); let ax = cross(v, d); const s = norm(ax), c = dot(v, d);
  if (s < 1e-12) {
    if (c > 0) return I3();
    ax = reject(hint, v);
    if (norm(ax) < 1e-9) ax = reject(Math.abs(v[0]) < 0.9 ? [1,0,0] : [0,0,1], v);
    return axisAngle(ax, 180);
  }
  return axisAngle(ax, Math.atan2(s, c) * R2D);
}
// ---------- 곡선 (구심 Catmull-Rom, 호 길이) ----------
function Spline(P) {
  const S = P.length - 1, E = [sub(mul(P[0], 2), P[1]), ...P, sub(mul(P[S], 2), P[S-1])];
  const kn = [0]; for (let i = 0; i < E.length - 1; i++) kn.push(kn[i] + Math.pow(norm(sub(E[i+1], E[i])), 0.5));
  const ev = u => {
    const i = Math.min(Math.max(Math.floor(u), 0), S - 1), f = u - i;
    const t0 = kn[i], t1 = kn[i+1], t2 = kn[i+2], t3 = kn[i+3], p0 = E[i], p1 = E[i+1], p2 = E[i+2], p3 = E[i+3];
    const t = t1 + f * (t2 - t1), L = (a, b, ta, tb) => add(mul(a, (tb - t) / (tb - ta)), mul(b, (t - ta) / (tb - ta)));
    const a1 = L(p0, p1, t0, t1), a2 = L(p1, p2, t1, t2), a3 = L(p2, p3, t2, t3), b1 = L(a1, a2, t0, t2), b2 = L(a2, a3, t1, t3);
    return L(b1, b2, t1, t2);
  };
  const n = 64, U = [], Ss = [0]; let prev = null;
  for (let k = 0; k <= S * n; k++) { const u = k / n, p = ev(u); U.push(u); if (prev) Ss.push(Ss[Ss.length-1] + norm(sub(p, prev))); prev = p; }
  const len = Ss[Ss.length - 1];
  const uAt = s => { const x = s * len; let lo = 0, hi = Ss.length - 1; while (hi - lo > 1) { const m = (lo + hi) >> 1; if (Ss[m] <= x) lo = m; else hi = m; } const w = Ss[hi] - Ss[lo]; return U[lo] + (w > 0 ? (x - Ss[lo]) / w : 0) * (U[hi] - U[lo]); };
  return {len, at: s => ev(uAt(s)), tangent: s => { const u = uAt(s), h = 1e-4; return unit(sub(ev(Math.min(u + h, S)), ev(Math.max(u - h, 0)))); }};
}
function placeOnCurve(cv) {
  const sp = Spline(cv.points), js = cv.joints.map(j => IDX[j]);
  const bones = js.slice(1).map((b, k) => norm(OFF[PAR[b] === js[k] ? b : js[k]]));
  const G = 4096, grid = [], pts = [];
  for (let i = 0; i < G; i++) { grid.push(i / (G - 1)); pts.push(sp.at(i / (G - 1))); }
  const out = [pts[0]]; let k = 0, sPrev = 0, short = false; const endDir = sp.tangent(1);
  for (const L of bones) {
    const p = out[out.length - 1];
    if (!short) {
      let j = -1; for (let q = k; q < G; q++) if (norm(sub(pts[q], p)) >= L) { j = q; break; }
      if (j >= 0) {
        let lo = j > k ? grid[j-1] : sPrev, hi = grid[j];
        for (let it = 0; it < 50; it++) { const m = (lo + hi) / 2; if (norm(sub(sp.at(m), p)) < L) lo = m; else hi = m; }
        sPrev = hi; out.push(sp.at(hi)); k = Math.max(j - 1, 0); continue;
      }
      short = true;
    }
    out.push(add(p, mul(endDir, L)));
  }
  return {js, points: out};
}
function twoBone(root, target, l1, l2, pole, fb) {
  const v = sub(target, root), dist = norm(v); const u = dist < 1e-9 ? unit(fb) : mul(v, 1 / dist);
  let d = Math.min(Math.max(dist, Math.abs(l1 - l2) * 1.0005), (l1 + l2) * 0.9995); d = Math.max(d, 1e-9);
  let w = reject(pole, u);
  if (norm(w) < 1e-6) { w = reject(fb, u); if (norm(w) < 1e-6) w = reject(Math.abs(u[0]) < 0.9 ? [1,0,0] : [0,0,1], u); }
  w = unit(w);
  const a = (l1*l1 + d*d - l2*l2) / (2*d), h = Math.sqrt(Math.max(l1*l1 - a*a, 0));
  return {mid: add(add(root, mul(u, a)), mul(w, h)), end: add(root, mul(u, d)), normal: unit(cross(w, u)), reach: dist <= (l1 + l2) * 0.9995};
}
function hingeFrame(bone, axis, d, n) {   // 경첩 사슬 뿌리: 뼈 방향 → d, 가운데 관절 굽힘 축 → 굽힘 평면 법선 n
  const o = unit(bone), a = unit(reject(axis, o)), L = [o, a, cross(o, a)], Wd = [d, n, cross(d, n)];
  return [0,1,2].map(r => [0,1,2].map(c => Wd[0][r]*L[0][c] + Wd[1][r]*L[1][c] + Wd[2][r]*L[2][c]));
}
function aim(Wp, cons, twist, F) {
  const [c1, d1] = cons[0];
  let W = mm(rotBetween(mv(Wp, OFF[c1]), d1, mv(Wp, [F[0][0], F[1][0], F[2][0]])), Wp);
  if (cons.length > 1) {
    const [c2, d2] = cons[1]; const a = reject(mv(W, OFF[c2]), d1), b = reject(d2, d1);
    if (norm(a) > 1e-9 && norm(b) > 1e-9) W = mm(axisAngle(d1, Math.atan2(dot(cross(a, b), d1), dot(a, b)) * R2D), W);
  } else if (twist) W = mm(axisAngle(d1, twist), W);
  return W;
}
function solve(pose) {
  const n = N.length, P = [], W = [], aims = {}; let rootPos = D.root;
  for (const cv of pose.curves || []) {
    const pl = placeOnCurve(cv), js = pl.js;
    for (let k = 1; k < js.length; k++) {
      const a = js[k-1], b = js[k], [p, c] = PAR[b] === a ? [a, b] : [b, a];
      const d = sub(pl.points[js.indexOf(c)], pl.points[js.indexOf(p)]);
      (aims[p] = aims[p] || []).push([c, unit(d)]);
    }
    if (js.includes(0)) rootPos = pl.points[js.indexOf(0)];
  }
  const ikRoots = {}; for (const [nm, ch] of Object.entries(CH)) if (pose.ik && pose.ik[nm]) ikRoots[ch[0]] = nm;
  const ikAims = {}, reach = {};
  for (let i = 0; i < n; i++) {
    const p = PAR[i], Wp = p < 0 ? I3() : W[p];
    P[i] = p < 0 ? rootPos : add(P[p], mv(Wp, OFF[i]));
    const g = (pose.rotations || {})[N[i]] || {}; let cons = aims[i];
    if (i in ikRoots) {
      const nm = ikRoots[i], [, m, e] = CH[nm], spec = pose.ik[nm];
      const s = twoBone(P[i], spec.target, norm(OFF[m]), norm(OFF[e]), spec.pole, mv(Wp, OFF[m]));
      cons = [[m, unit(sub(s.mid, P[i]))]]; ikAims[m] = [e, unit(sub(s.end, s.mid))]; reach[nm] = s.reach;
      if (spec.hinge) { W[i] = hingeFrame(OFF[m], [FR[m][0][0], FR[m][1][0], FR[m][2][0]], cons[0][1], s.normal); continue; }
    } else if (i in ikAims) cons = [ikAims[i]];
    W[i] = cons ? aim(Wp, cons, g.twist || 0, FR[i]) : mm(Wp, localMatrix(FR[i], g));
  }
  return {P, W, reach, arch: archBend(pose, P, W)};
}
// 발등: 자세 values의 foot.<쪽>.arch (도, + 발끝 쪽으로 폄, − 발등 쪽). 발목뼈들이 나눠 움직이는 자리를 한 축으로 보고 발볼·발끝 관절을 그 둘레로 돌림. 살은 skin.js archSkin이 발을 따라 나눠 휨
const ARCH_AT = 0.45, ARCH_LOW = 0.4;   // 축의 자리: 발목에서 발볼까지의 앞뒤 몫, 발목에서 발볼 높이까지의 위아래 몫
function archBend(pose, P, W) {
  const out = {};
  for (const s of ['left', 'right']) {
    const deg = (pose.values || {})['foot.' + s + '.arch'], k = IDX['ankle.' + s], big = IDX['ball_big.' + s], small = IDX['ball_small.' + s]; if (!deg || k === undefined || big === undefined || small === undefined) continue;
    const b = mul(add(OFF[big], OFF[small]), 0.5), ax = mv(W[k], unit([b[2], 0, -b[0]])), piv = add(P[k], mv(W[k], [b[0] * ARCH_AT, b[1] * ARCH_LOW, b[2] * ARCH_AT])), Q = axisAngle(ax, deg), flat = {};
    for (const q of ['ball_big', 'ball_small', 'toe']) { const i = IDX[q + '.' + s]; if (i === undefined) continue; flat[N[i]] = P[i]; P[i] = add(piv, mv(Q, sub(P[i], piv))); W[i] = mm(Q, W[i]); }
    out[s] = {deg, ax, piv, flat};   // flat: 휘기 전의 자리 (발 뼈의 방향은 이것으로 정함)
  }
  return out;
}
