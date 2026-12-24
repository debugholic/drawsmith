// ---------- 몸 메시 (bodymesh.pose와 같은 계산) ----------
let MESH = null;
const b64 = (s, T) => { const bin = atob(s), u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return new T(u.buffer); };
function rotBetweenPy(a, b) {
  a = unit(a); b = unit(b); const v = cross(a, b), c = dot(a, b), s = norm(v);
  if (s < 1e-12) { if (c > 0) return I3(); return axisAngle(cross(a, Math.abs(a[0]) < 0.9 ? [1,0,0] : [0,1,0]), 180); }
  return axisAngle(v, Math.atan2(s, c) * R2D);
}
// 발가락 저절로: 값을 정하지 않은 쪽은, 발끝이 바닥에 닿는 만큼 발가락을 젖혀 바닥에 붙임. 발볼이 조금 떠 있어도 발끝이 닿으면 꺾이고, 발끝이 바닥에서 떨어지면 폄
const AUTO = {}, TOE_BACK = 70, TOE_PAD = 0.09;   // TOE_BACK: 발가락 뿌리 관절이 젖혀지는 한도 (도). TOE_PAD: 뒤꿈치를 들면 발볼 관절은 살 두께만큼 떠도 살은 바닥에 닿아 있음
const TOE0 = {};   // 쉬는 발: 발끝(t)과 발볼(b)이 바닥에서 뜬 높이, 발가락 기울기(p)
function toeRest() { for (const sd of SIDES) { const o = n => OFF[IDX[n + '.' + sd]], b = mul(add(o('ball_big'), o('ball_small')), 0.5), g = Math.min(...['heel', 'ball_big', 'ball_small'].map(q => o(q)[1])), v = sub(o('toe'), b); TOE0[sd] = {t: o('toe')[1] - g, b: b[1] - g, p: Math.atan2(v[1], Math.hypot(v[0], v[2])) * R2D}; } }
toeRest();
function autoToes() {
  const P = n => S.P[IDX[n]];
  let g = Infinity; for (const sd of SIDES) for (const q of ['heel', 'ball_big', 'ball_small']) g = Math.min(g, P(q + '.' + sd)[1]);
  for (const sd of SIDES) { const k = 'foot.' + sd + '.toes', T = TOE0[sd];
    const b = mul(add(P('ball_big.' + sd), P('ball_small.' + sd)), 0.5), v = sub(P('toe.' + sd), b), pitch = Math.atan2(v[1], Math.hypot(v[0], v[2])) * R2D;
    const want = Math.min(T.p, Math.asin(Math.max(-1, Math.min(1, (T.t - Math.max(T.b, b[1] - g - TOE_PAD)) / (norm(v) || 1)))) * R2D);   // 발끝이 바닥에 얹히는 기울기 (발볼이 높을수록 가파름)
    AUTO[k] = Math.max(-TOE_BACK, Math.min(0, pitch - want)); }
}
function boneT() {
  autoToes();
  const off = S.P[0], T = [{R: I3(), t: [0,0,0]}], TS = [T[0]], J = n => S.P[IDX[n]];
  const T0 = [T[0]], TS0 = [T[0]], AL = [null];   // along(roll을 뼈를 따라 나눔)이 있는 뼈: 돌기 전 자세(T0·TS0)와 축·각도·머리 자리(AL). 나머지 뼈는 T·TS와 같음
  const ml = (x, y) => typeof x === 'number' ? (typeof y === 'number' ? x * y : y.map(v => v * x)) : typeof y === 'number' ? x.map(v => v * y) : x.map((v, i) => v * y[i]);
  const ex = e => typeof e === 'number' ? e : typeof e === 'string' ? J(e) : Array.isArray(e) ? e : e.sub ? sub(ex(e.sub[0]), ex(e.sub[1])) : e.add ? e.add.map(ex).reduce((a, b) => typeof a === 'number' ? a + b : add(a, b))
    : e.mid ? mul(add(ex(e.mid[0]), ex(e.mid[1])), 0.5) : e.mul ? ml(ex(e.mul[0]), ex(e.mul[1])) : e.unit ? unit(ex(e.unit)) : e.neg ? mul(ex(e.neg), -1)
    : e.cross ? cross(ex(e.cross[0]), ex(e.cross[1])) : e.reject ? reject(ex(e.reject[0]), unit(ex(e.reject[1]))) : mv(S.W[IDX[e.turn[0]]], ex(e.turn[1]));
  const about = (A, ph, X) => ({R: mm(A, X.R), t: add(mv(A, sub(X.t, ph)), ph)});
  for (const b of MESH.bones) {
    let X = T[b.parent]; const h = add(b.head, off), tl = add(b.tail, off);
    if (b.bend) {   // 손가락 등: 부모를 따른 뒤 제 머리 관절에서 축 둘레로 (drawsmith bodymesh bend와 같음)
      for (const bd of b.bend) {   // 여럿이면 적힌 순서대로 (벌림 다음 굽힘)
        const deg = bendAngle(bd.angle) * bd.factor;
        if (deg) X = about(axisAngle(mv(X.R, bd.axis), deg), add(mv(X.R, h), X.t), X);
      }
      T.push(X); TS.push(X); T0.push(X); TS0.push(X); AL.push(null); continue;
    }
    const ph = add(mv(X.R, h), X.t), cur = mv(X.R, sub(tl, h)), d = ex(b.dir);
    if (norm(cur) > 1e-12) X = about(rotBetweenPy(cur, d), ph, X);
    let al = null;
    if (b.roll) {
      const ax = unit(d), f = reject(mv(X.R, [0,0,1]), ax), g = reject(ex(b.roll), ax);
      if (norm(f) > 1e-9 && norm(g) > 1e-9) { const ang = Math.atan2(dot(cross(f, g), ax), dot(f, g)) * R2D * (b.twist ?? 1); X = about(axisAngle(ax, ang), ph, X); if (b.along && Math.abs(ang) > 1e-9) al = {ax, ang}; }
    }
    if (b.at) X = {R: X.R, t: add(X.t, sub(ex(b.at), add(mv(X.R, h), X.t)))};
    let XS = X;
    if (b.stretch) { const L0 = norm(sub(tl, h)); if (L0 > 1e-12) { const a0 = mul(sub(tl, h), 1 / L0), k = norm(sub(ex(b.stretch), add(mv(X.R, h), X.t))) / L0;
      const q = (b.girth ?? 1) * (k > 1e-9 ? Math.pow(k, -(b.volume ?? 0) / 2) : 1);   // 굵기: girth × k^(-volume/2)
      const Sm = [0,1,2].map(i => [0,1,2].map(j => (i === j ? q : 0) + (k - q) * a0[i] * a0[j]));
      XS = {R: mm(X.R, Sm), t: add(mv(X.R, sub(h, mv(Sm, h))), X.t)}; } }
    T.push(X); TS.push(XS);
    if (al) { al.piv = add(mv(X.R, h), X.t); const U = axisAngle(al.ax, -al.ang); T0.push(about(U, al.piv, X)); TS0.push(about(U, al.piv, XS)); } else { T0.push(X); TS0.push(XS); }
    AL.push(al);
  }
  return {T, TS, T0, TS0, AL};
}
function rodr(k, a, u) { const c = Math.cos(a), s = Math.sin(a), kd = dot(k, u); return add(add(mul(u, c), mul(cross(k, u), s)), mul(k, kd * (1 - c))); }
// bend 각도 (drawsmith bodymesh.bend_angle과 같은 문법): 숫자, {pose, default}, {value, default}, {add}, {mul}
function bendAngle(a) {
  if (typeof a === 'number') return a;
  if (a.add) return a.add.reduce((t, x) => t + bendAngle(x), 0);
  if (a.mul) return a.mul[0] * bendAngle(a.mul[1]);
  if (a.max) return Math.max(...a.max.map(bendAngle));
  if (a.min) return Math.min(...a.min.map(bendAngle));
  if (a.value !== undefined) { const v = (pose.values || {})[a.value]; return v !== undefined ? v : AUTO[a.value] !== undefined ? AUTO[a.value] : bendAngle(a.default ?? 0); }
  const r = (pose.rotations || {})[a.pose[0]] || {}; return r[a.pose[1]] !== undefined ? r[a.pose[1]] : bendAngle(a.default ?? 0);
}
function skin(out) {
  const G = FORM ? formT() : boneT(), {T, TS, T0, TS0, AL} = G, off = FORM ? [0, 0, 0] : S.P[0], headOf = FORM ? formHead : k => add(MESH.bones[k - 1].head, off), n = MESH.count, V = FORM ? formRest(T) : MESH.V, BI = MESH.BI, BW = MESH.BW, HW = MESH.HW, K = MESH.K;
  MESH.boneT = T;   // 근육 층이 몸 메시 뼈의 굽힘을 읽음 (muscle.js musPose)
  const Rf = TS.map(x => [x.R[0][0], x.R[0][1], x.R[0][2], x.R[1][0], x.R[1][1], x.R[1][2], x.R[2][0], x.R[2][1], x.R[2][2], x.t[0], x.t[1], x.t[2]]);
  const sb = MESH.scale, Th = T[sb.bone], piv = add(mv(Th.R, headOf(sb.bone)), Th.t), kk = sb.factor - 1;
  for (let i = 0; i < n; i++) {
    const x = V[3*i] + off[0], y = V[3*i+1] + off[1], z = V[3*i+2] + off[2]; let ox = 0, oy = 0, oz = 0;
    for (let k = 0; k < K; k++) { const w = BW[K*i+k]; if (!w) continue; const r = Rf[BI[K*i+k]];
      ox += w * (r[0]*x + r[1]*y + r[2]*z + r[9]); oy += w * (r[3]*x + r[4]*y + r[5]*z + r[10]); oz += w * (r[6]*x + r[7]*y + r[8]*z + r[11]); }
    out[3*i] = ox; out[3*i+1] = oy; out[3*i+2] = oz;
  }
  // along: roll을 뼈를 따라 나눔 (drawsmith bodymesh.along_delta와 같은 계산). 다 돈 자리에서 정점마다 되돌릴 몫(B)만큼 뼈 축 둘레로 되돌림
  MESH.rolled = [];   // 이번 자세에서 뼈를 따라 나눈 돌림들: 근육 층이 살을 넓게 펼 때 풀었다가 다시 돌림 (muscle.js musRoll)
  for (const az of MESH.along || []) {
    const g = AL[az.b]; if (!g) continue; const X = TS[az.b], a = -g.ang / R2D;
    if (az.RI) MESH.rolled.push({ax: g.ax, piv: g.piv, ang: g.ang / R2D, I: az.RI, F: az.RF});
    for (let j = 0; j < az.I.length; j++) {
      const i = az.I[j], w = az.W[j], u = sub(add(mv(X.R, [V[3*i] + off[0], V[3*i+1] + off[1], V[3*i+2] + off[2]]), X.t), g.piv), r = rodr(g.ax, a * az.B[j], u);
      out[3*i] += w * (r[0] - u[0]); out[3*i+1] += w * (r[1] - u[1]); out[3*i+2] += w * (r[2] - u[2]);
    }
  }
  // keep: 크게 굽힌 관절의 섞임 정점을 관절 둘레로 돌려 섞음 (drawsmith bodymesh.keep_delta와 같은 계산). 이 뼈는 돌기 전 자세로 봄
  for (const kz of MESH.keep || []) {
    const Xp = TS[kz.p], Xc = TS0[kz.c], Rr = mm(T0[kz.c].R, tr(T[kz.p].R));
    const piv = add(mv(T[kz.c].R, headOf(kz.c)), T[kz.c].t);
    const th = Math.acos(Math.max(-1, Math.min(1, (Rr[0][0] + Rr[1][1] + Rr[2][2] - 1) / 2)));
    let ax = [Rr[2][1] - Rr[1][2], Rr[0][2] - Rr[2][0], Rr[1][0] - Rr[0][1]]; const an = norm(ax);
    if (th < 1e-9 || an < 1e-12) continue; ax = mul(ax, 1 / an);
    const g = kz.A ? Math.abs(dot(ax, mv((FORM ? G.abs.T : T)[kz.p].R, kz.A))) : 1;   // axis: 이 축 둘레로 도는 몫만큼만
    for (let j = 0; j < kz.I.length; j++) {
      const i = kz.I[j], f = kz.F[j], v = [V[3*i] + off[0], V[3*i+1] + off[1], V[3*i+2] + off[2]];
      const a = add(mv(Xp.R, v), Xp.t), c = add(mv(Xc.R, v), Xc.t), u = sub(a, piv), rest = sub(sub(c, piv), mv(Rr, u));
      const lin = add(mul(a, 1 - f), mul(c, f)), sl = add(add(piv, rodr(ax, f * th, u)), mul(rest, f));
      const q = (kz.M ? kz.M[j] : 1) * g;   // where: 타원체 안만
      out[3*i] += q * (sl[0] - lin[0]); out[3*i+1] += q * (sl[1] - lin[1]); out[3*i+2] += q * (sl[2] - lin[2]);
    }
  }
  // correct: 크게 든 자세에서 다듬어 둔 모양을 뼈 방향에 따라 섞음 (drawsmith bodymesh correct와 같은 계산)
  for (const cz of MESH.correct || []) {
    const sg = cz.s * Math.PI / 180, share = B => {   // 이 뼈 놓임에서 다듬은 모양마다의 몫
      const Rp = cz.p ? B.T[cz.p].R : I3(), Rc = cz.c ? B.T0[cz.c].R : I3(), rel = unit(mv(tr(Rp), mv(Rc, cz.r))), g = d => Math.exp(-Math.pow(Math.acos(Math.max(-1, Math.min(1, dot(rel, d)))) / sg, 2));
      const gs = cz.K.map(k => g(k.d)), tot = Math.max(1, gs.reduce((a, b) => a + b, 0) + g(cz.r)); return {Rp, q: gs.map(v => v / tot)}; };
    const now = share(FORM ? G.abs.raw : G), rest = FORM ? share(FORM.A0.raw).q : null, Rp = now.Rp;   // 다른 몸은 선 자세에 이미 든 몫을 뺌
    cz.K.forEach((k, j) => {
      const q = now.q[j] - (rest ? rest[j] : 0); if (Math.abs(q) <= 1e-6) return;
      for (let a = 0; a < k.I.length; a++) {
        const i = k.I[a], v = mv(Rp, [k.D[3*a], k.D[3*a+1], k.D[3*a+2]]);
        out[3*i] += q * v[0]; out[3*i+1] += q * v[1]; out[3*i+2] += q * v[2];
      }
    });
  }
  if (FORM && MESH.soft) formSoft(out, V);
  for (let i = 0; i < n; i++) {
    const s = 1 + kk * HW[i];
    out[3*i] = piv[0] + (out[3*i] - piv[0]) * s; out[3*i+1] = piv[1] + (out[3*i+1] - piv[1]) * s; out[3*i+2] = piv[2] + (out[3*i+2] - piv[2]) * s;
  }
  return out;
}
// 몸 자료(mesh.json) 읽기
function meshLoad(m) {
    MESH = {count: m.count, K: m.K || 6, bones: m.bones, scale: m.scale, keep: (m.keep || []).map(z => ({p: z.p, c: z.c, I: b64(z.I, Uint16Array), F: b64(z.F, Float32Array), M: z.M ? b64(z.M, Float32Array) : null, A: z.A || null})), along: (m.along || []).map(z => ({b: z.b, I: b64(z.I, Uint16Array), B: b64(z.B, Float32Array), W: b64(z.W, Float32Array), RI: z.RI && b64(z.RI, Uint16Array), RF: z.RF && b64(z.RF, Float32Array)})), correct: (m.correct || []).map(z => ({p: z.p, c: z.c, r: z.r, s: z.s, K: z.K.map(k => ({d: k.d, I: b64(k.I, Uint16Array), D: b64(k.D, Float32Array)}))})), V: b64(m.V, Float32Array), I: b64(m.I, Uint16Array), BI: b64(m.BI, Uint8Array), BW: b64(m.BW, Float32Array), HW: b64(m.HW, Float32Array), PJ: b64(m.PJ, Uint8Array)};
    if (m.soft) { const z = m.soft, u = k => b64(z[k], Uint16Array), E = u('E'), deg = new Float32Array(z.n); for (const i of E) deg[i]++; MESH.soft = {n: z.n, its: z.its, E, deg, Q: u('Q'), nb: u('nb'), W: b64(z.W, Float32Array)}; }   // 살 고르기 자료 (form.js formSoft)
    MESH.extra = {lm: m.landmarks || {}, vid: m.vid ? b64(m.vid, Uint16Array) : null, unit: m.unit || 1};   // 당기기 붓: 표시 정점, 원래 정점 번호, 몸 단위
}
function meshFine() {   // 잘게 나눈 자리의 새 정점은 원래 정점 뒤에. 관절 번호는 첫 부모를 따름
  const FN = MUS && MUS.fine ? MUS.fine : null, n = MESH.count; MESH.total = n + (FN ? FN.n : 0);
  if (FN) { const PJ = new Uint8Array(MESH.total); PJ.set(MESH.PJ); for (let j = 0; j < FN.n; j++) PJ[n + j] = PJ[FN.P[2*j]]; MESH.PJ = PJ; }
}
// 지금 자세(S)의 몸 살 전체를 X에: 뼈로 옮김 → 근육·체지방 → 맞닿음 → 잘게 나누기 → 겉모양 → 고르기. 편집기와 그림 도구가 함께 씀
// 돌려줌: 살찐 몸에서 팔을 벌려 그린 뼈대 (없으면 null)
function bodyShape(X) {
  let V = skin(X.subarray(0, 3 * MESH.count)); const B = MESH.base || (MESH.base = new Float32Array(3 * MESH.count)), S0 = S; B.set(V); V = muscleLayer(V);   // B: 뼈로만 옮긴 살 (근육·살을 얹기 전). 맞닿은 살이 물러날 자리
  const So = armsOut(V); if (So) { S = So; V = skin(X.subarray(0, 3 * MESH.count)); B.set(V); V = muscleLayer(V); }   // 살찐 몸에서 팔이 살에 묻히면, 팔을 그만큼 벌린 뼈대로 살만 다시 (자세 값은 그대로)
  contact(V, B); musFine(X); scPost(X); musPolish(X); S = S0; return So;
}
