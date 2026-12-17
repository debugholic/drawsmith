// ---------- 근육·지방 층 (뼈 → 근육 → 살) ----------
// 근육 가닥은 양 끝이 관절에 붙어 그 관절을 따라감. 살은 쉬는 자세에서 가까운 가닥에 묶여 가닥을 따라가고,
// 가닥이 줄면 두꺼워지고 늘면 얇아짐. 그 위를 고르게 편 뒤 쉬는 살결을 다시 얹고, 근육 사이 골과 지방층을 더함.
// 근육 자리·두께·지방 분포는 mesh.json의 muscle 자료에서만 옴.
let MUS = null, MUSC = 1, FAT = 1;
function musLoad(m) {
  if (!m) return null;
  const f = (s, T) => b64(s, T);
  const M = {names: m.names, rest: m.rest, thick: m.thick, its: m.its, n: m.n,
    EV: f(m.EV, Uint16Array), EK: f(m.EK, Uint16Array), EW: f(m.EW, Float32Array), ET: f(m.ET, Float32Array), ER: f(m.ER, Float32Array), EA: f(m.EA, Float32Array), EG: f(m.EG, Float32Array), ED: m.ED ? f(m.ED, Float32Array) : null,
    m: f(m.m, Float32Array), sheets: m.sheets.map(s => ({its: s.its, M: f(s.M, Float32Array)})), edge: {its: m.edge.its, M: f(m.edge.M, Float32Array)},
    E: f(m.E, Uint16Array), mush: {its: m.mush.its, nb: f(m.mush.nb, Uint16Array), D: f(m.mush.D, Float32Array)},
    defm: m.defm ? f(m.defm, Float32Array) : new Float32Array(MESH.count).fill(1), groove: {d: m.groove.d, M: f(m.groove.M, Float32Array)}, fat: {d: m.fat.d, M: f(m.fat.M, Float32Array)}};
  M.strands = m.strands.map(s => { const a0 = sub(s.bp, s.ap), L0 = norm(a0); return {...s, a0: mul(a0, 1 / L0), L0}; });
  const n = MESH.count; M.deg = new Float32Array(n); for (let e = 0; e < M.E.length; e += 2) { M.deg[M.E[e]]++; M.deg[M.E[e + 1]]++; }
  M.tmp = new Float32Array(3 * n); M.acc = new Float32Array(3 * n); M.D = new Float32Array(3 * n); M.N = new Float32Array(3 * n); M.S = new Float32Array(3 * n);
  return M;
}
function musQ(R) {
  const w = Math.sqrt(Math.max(0, 1 + R[0][0] + R[1][1] + R[2][2])) / 2;
  if (w > 1e-6) return [w, (R[2][1] - R[1][2]) / (4 * w), (R[0][2] - R[2][0]) / (4 * w), (R[1][0] - R[0][1]) / (4 * w)];
  let i = 0; if (R[1][1] > R[i][i]) i = 1; if (R[2][2] > R[i][i]) i = 2; const j = (i + 1) % 3, k = (i + 2) % 3, v = [0, 0, 0];
  v[i] = Math.sqrt(1 + R[i][i] - R[j][j] - R[k][k]) / 2; v[j] = (R[j][i] + R[i][j]) / (4 * v[i]); v[k] = (R[k][i] + R[i][k]) / (4 * v[i]);
  return [(R[k][j] - R[j][k]) / (4 * v[i]), v[0], v[1], v[2]];
}
function musQRot(q, v) {   // 사원수로 벡터 돌림
  const [w, x, y, z] = q, tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)];
}
function musRotBetween(a, b, v) {   // a를 b로 돌리는 가장 짧은 돌림을 v에
  const c = cross(a, b), d = dot(a, b), s2 = dot(c, c), f = s2 > 1e-12 ? (1 - d) / s2 : 0.5;
  const kv = cross(c, v); return add(add(v, kv), mul(cross(c, kv), f));
}
function musJoint(j) {   // 이 관절의 쉬는 자세 대비 돌림과 자리
  const i = IDX[j], r = MUS.rest[j], R = mm(S.W[i], tr(r.R)); return {P: S.P[i], R, p0: r.p, q: musQ(R)};
}
// 가장자리 무게 평균으로 고르게 (self 0.5 + 이웃 평균 0.5) 또는 마스크 몫만큼 이웃 평균 쪽으로
function musSmooth(X, its, mask) {
  const E = MUS.E, deg = MUS.deg, S_ = MUS.S, n = MESH.count;
  for (let it = 0; it < its; it++) {
    S_.fill(0);
    for (let e = 0; e < E.length; e += 2) { const a = 3 * E[e], b = 3 * E[e + 1]; S_[a] += X[b]; S_[a+1] += X[b+1]; S_[a+2] += X[b+2]; S_[b] += X[a]; S_[b+1] += X[a+1]; S_[b+2] += X[a+2]; }
    for (let i = 0; i < n; i++) { const d = deg[i] || 1, g = mask ? mask[i] : 0.5; if (!g) continue;
      for (let c = 0; c < 3; c++) { const k = 3 * i + c; X[k] += g * (S_[k] / d - X[k]); } }
  }
}
function musNormals(X, N) {
  N.fill(0); const I = MESH.I;
  for (let t = 0; t < I.length; t += 3) { const a = 3 * I[t], b = 3 * I[t+1], c = 3 * I[t+2];
    const ux = X[b] - X[a], uy = X[b+1] - X[a+1], uz = X[b+2] - X[a+2], vx = X[c] - X[a], vy = X[c+1] - X[a+1], vz = X[c+2] - X[a+2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    for (const p of [a, b, c]) { N[p] += nx; N[p+1] += ny; N[p+2] += nz; } }
  for (let i = 0; i < N.length; i += 3) { const l = Math.hypot(N[i], N[i+1], N[i+2]) || 1; N[i] /= l; N[i+1] /= l; N[i+2] /= l; }
}
const TIGHT_ITS = 4, TIGHT_WIDE = 30, TIGHT_GAIN = 0.8;
function musMush(V) {
  const M = MUS, n = MESH.count, Sm = M.tmp; Sm.set(V); musSmooth(Sm, M.mush.its, null); musNormals(Sm, M.N);
  const nb = M.mush.nb, MD = M.mush.D, N = M.N; (M.Ns || (M.Ns = new Float32Array(3 * n))).set(N);   // 편 면의 법선: 골·지방·굴곡은 이 방향으로
  for (let i = 0; i < n; i++) {
    const p = 3 * i, q = 3 * nb[i], nx = N[p], ny = N[p+1], nz = N[p+2];
    let tx = Sm[q] - Sm[p], ty = Sm[q+1] - Sm[p+1], tz = Sm[q+2] - Sm[p+2]; const dn = tx*nx + ty*ny + tz*nz; tx -= dn*nx; ty -= dn*ny; tz -= dn*nz;
    const tl = Math.hypot(tx, ty, tz) || 1; tx /= tl; ty /= tl; tz /= tl; const bx = ny*tz - nz*ty, by = nz*tx - nx*tz, bz = nx*ty - ny*tx;
    const d0 = MD[p], d1 = MD[p+1], d2 = MD[p+2];
    V[p] = Sm[p] + d0*tx + d1*bx + d2*nx; V[p+1] = Sm[p+1] + d0*ty + d1*by + d2*ny; V[p+2] = Sm[p+2] + d0*tz + d1*bz + d2*nz;
  }
}
function muscleLayer(V) {   // V: 뼈로 옮긴 살 (제자리에서 고침)
  if (!MUS) return V;
  const n = MESH.count, M = MUS, acc = M.acc, D = M.D; acc.fill(0);
  // 1. 가닥마다 지금 양 끝
  const SS = M.strands.map(s => {
    const A = musJoint(s.a), B = musJoint(s.b), o = add(A.P, mv(A.R, sub(s.ap, A.p0))), e = add(B.P, mv(B.R, sub(s.bp, B.p0)));
    let qa = A.q, qb = B.q; if (qa[0]*qb[0] + qa[1]*qb[1] + qa[2]*qb[2] + qa[3]*qb[3] < 0) qb = qb.map(x => -x);
    const ab = sub(e, o), L = norm(ab), a = mul(ab, 1 / L), kk = L / s.L0;
    return {o, a, L, kk, qa, qb, sv: 1 + s.vol * (Math.pow(kk, -0.5) - 1), kf: Math.min(1.6, Math.max(0.3, Math.pow(kk, -1.5)))};
  });
  // 2. 살을 가닥에 맞춰 옮기고 근육 두께를 더함
  const th = M.thick * MUSC, bul = M.tmp, Bd = M.Bd || (M.Bd = new Float32Array(n)); bul.fill(0); Bd.fill(0);
  for (let e = 0; e < M.n; e++) {
    const vi = M.EV[e], k = M.EK[e], s = M.strands[k], g = SS[k], t = M.ET[e], w = M.EW[e];
    const u = t * t * (3 - 2 * t); let q0 = g.qa, q1 = g.qb, d = q0[0]*q1[0] + q0[1]*q1[1] + q0[2]*q1[2] + q0[3]*q1[3], q;
    d = Math.max(-1, Math.min(1, d)); const ang = Math.acos(d);
    if (ang < 1e-6) q = q0.map((x, i) => x * (1 - u) + q1[i] * u); else { const s0 = Math.sin((1 - u) * ang) / Math.sin(ang), s1 = Math.sin(u * ang) / Math.sin(ang); q = q0.map((x, i) => s0 * x + s1 * q1[i]); }
    const ql = Math.hypot(...q); q = q.map(x => x / ql);
    const rp = [M.ER[3*e], M.ER[3*e+1], M.ER[3*e+2]], qa0 = musQRot(q, s.a0), rr = musRotBetween(qa0, g.a, musQRot(q, rp));
    const sc = 1 + (g.sv - 1) * Math.sin(Math.PI * t), along = t * g.L + M.EA[e];
    for (let c = 0; c < 3; c++) acc[3*vi+c] += w * (g.o[c] + along * g.a[c] + sc * rr[c]);
    const rl = norm(rr) || 1, bw = M.EG[e] * g.kf * th / rl;
    for (let c = 0; c < 3; c++) bul[3*vi+c] += bw * rr[c];
    Bd[vi] += (M.ED ? M.ED[e] : M.EG[e]) * g.kf * th;   // 드러나는 세기는 근육마다 따로
  }
  // 3. 근육이 옮긴 몫(D)만 고르게 펴서 뼈 살 위에 더함
  for (let i = 0; i < n; i++) { const m = M.m[i]; for (let c = 0; c < 3; c++) { const k = 3*i+c; D[k] = (acc[k] - V[k]) * m + bul[k]; } }
  // 지방이 적을수록 살이 근육에 붙음: 근육 두께(B)에서 잔 굴곡(조금 편 것 - 많이 편 것)만 골라 법선 쪽으로 더함
  const tight = Math.max(0, Math.min(1, (1 - FAT) / 0.6)), Bs = M.Bs || (M.Bs = new Float32Array(3 * n)), Bh = M.Bh || (M.Bh = new Float32Array(3 * n));
  if (tight > 0) { for (let i = 0; i < n; i++) { const k = 3 * i; Bs[k] = Bs[k+1] = Bs[k+2] = Bd[i]; }
    musSmooth(Bs, TIGHT_ITS, null); Bh.set(Bs); musSmooth(Bh, TIGHT_WIDE, null); }
  musSmooth(D, M.its, null);
  for (const sh of M.sheets) musSmooth(D, sh.its, sh.M);   // 넓은 근육은 한 판으로
  musSmooth(D, M.edge.its, M.edge.M);                     // 근육 사이 경계
  for (let k = 0; k < 3 * n; k++) V[k] += D[k];
  musMush(V);   // 살 전체를 고르게 펴고 쉬는 살결을 다시 얹음
  if (tight > 0) { const N = M.Ns, dm = M.defm, g = tight * TIGHT_GAIN;
    for (let i = 0; i < n; i++) { const s = g * dm[i] * (Bs[3*i] - Bh[3*i]); V[3*i] += s * N[3*i]; V[3*i+1] += s * N[3*i+1]; V[3*i+2] += s * N[3*i+2]; } }
  // 5. 근육 사이 골 (근육 많고 지방 적을수록 깊게), 6. 지방층
  const N = M.Ns, def = Math.max(0, Math.min(2, 1 + 0.8 * (MUSC - 1) - 0.8 * (FAT - 1)));
  if (def > 0) { const G = M.groove.M, gd = M.groove.d * def; for (let i = 0; i < n; i++) { const s = gd * G[i]; V[3*i] -= s * N[3*i]; V[3*i+1] -= s * N[3*i+1]; V[3*i+2] -= s * N[3*i+2]; } }
  if (FAT !== 1) { const Fm = M.fat.M, fd = M.fat.d * (FAT - 1); for (let i = 0; i < n; i++) { const s = fd * Fm[i]; V[3*i] += s * N[3*i]; V[3*i+1] += s * N[3*i+1]; V[3*i+2] += s * N[3*i+2]; } }
  return V;
}
