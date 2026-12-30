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
    AUTO[k] = onPoint(sd) ? 0 : Math.max(-TOE_BACK, Math.min(0, pitch - want)); }   // 발끝으로 서면 발가락은 발등에 이어 곧게
}
// 발등을 휜 발을 따라 살을 옮김: 발목 앞에서 0, 발볼에서 다 휘게 발 길이를 따라 나눔 (발바닥의 오목한 곳과 발등이 둥글게 이어짐)
const restHead = k => FORM ? formHead(k) : MESH.bones[k - 1].head;   // 쉬는 자세에서 뼈 머리의 자리
function toeFlesh(sd) {   // 쉬는 발에서 가장 앞에 있는 발가락 살의 자리 (발목 기준). 몸 메시가 없으면 null
  if (!MESH || !MESH.V) return null; const Z = MESH.tips && MESH.tips.V === MESH.V ? MESH.tips : (MESH.tips = {V: MESH.V}); if (Z[sd] !== undefined) return Z[sd];
  const X = sd === 'left' ? 'L' : 'R', foot = MESH.bones.findIndex(b => b.name === 'foot.' + X) + 1, own = new Set(MESH.bones.flatMap((b, k) => b.name.startsWith('toe') && b.name.endsWith('.' + X) ? [k + 1] : [])); if (!foot || !own.size) return Z[sd] = null;
  const A = restHead(foot), b = mul(add(OFF[IDX['ball_big.' + sd]], OFF[IDX['ball_small.' + sd]]), 0.5), L = Math.hypot(b[0], b[2]), B = restHead(MESH.bones.findIndex(q => q.name === 'toe2-1.' + X) + 1), dx = B[0] - A[0], dz = B[2] - A[2], l = Math.hypot(dx, dz); let far = 0, y = 0;
  for (let i = 0; i < MESH.count; i++) { let w = 0; for (let k = MESH.K * i; k < MESH.K * (i + 1); k++) if (own.has(MESH.BI[k])) w += MESH.BW[k]; if (w < 0.5) continue; const t = ((MESH.V[3*i] - A[0]) * dx + (MESH.V[3*i+2] - A[2]) * dz) / l; if (t > far) { far = t; y = MESH.V[3*i+1] - A[1]; } }
  return Z[sd] = far ? [b[0] / L * far, y, b[2] / L * far] : null;
}
const ARCH_FROM = 0.05, ARCH_TO = 0.85;
function archZones(V, off, headOf) {
  const Z = MESH.arch && MESH.arch.V === V ? MESH.arch : (MESH.arch = {V}), at = n => MESH.bones.findIndex(b => b.name === n) + 1;
  for (const [sd, X] of [['left', 'L'], ['right', 'R']]) { if (Z[sd]) continue;
    const foot = at('foot.' + X), toe = at('toe2-1.' + X), I = [], F = [], K = MESH.K; if (!foot || !toe) { Z[sd] = {I, F}; continue; }
    const own = new Set(MESH.bones.flatMap((b, k) => k + 1 === foot || b.name.startsWith('toe') && b.name.endsWith('.' + X) ? [k + 1] : [])), A = headOf(foot), B = headOf(toe), dx = B[0] - A[0], dz = B[2] - A[2], L = dx * dx + dz * dz;
    for (let i = 0; i < MESH.count; i++) { let w = 0; for (let k = K * i; k < K * i + K; k++) if (own.has(MESH.BI[k])) w += MESH.BW[k]; if (!(w > 0)) continue;
      const t = Math.max(0, Math.min(1, (((V[3*i] + off[0] - A[0]) * dx + (V[3*i+2] + off[2] - A[2]) * dz) / L - ARCH_FROM) / (ARCH_TO - ARCH_FROM))), f = w * t * t * (3 - 2 * t); if (f > 1e-4) { I.push(i); F.push(f); } }
    Z[sd] = {I, F}; }
  return Z;
}
function archSkin(out, V, off, headOf) {
  if (!S.arch || !Object.keys(S.arch).length) return; const Z = archZones(V, off, headOf);
  for (const [sd, g] of Object.entries(S.arch)) Z[sd].I.forEach((i, j) => { const u = [out[3*i] - g.piv[0], out[3*i+1] - g.piv[1], out[3*i+2] - g.piv[2]], r = rodr(g.ax, g.deg * Z[sd].F[j] / R2D, u); for (let k = 0; k < 3; k++) out[3*i+k] = g.piv[k] + r[k]; });
}
// 까치발: 뒤꿈치를 들면 발볼 줄이 비스듬해 새끼발가락 쪽이 뜸. 발가락마다 발볼·발가락 배·발끝을 재서 뜬 만큼 내려, 앞꿈치와 다섯 발가락이 모두 바닥에 닿게 함 (뜬 높이는 발허리로 가며 스러짐)
const TF_DEG = [8, 25], TF_AIR = [0.08, 0.2], TF_BACK = 0.34, TF_REACH = 0.62, TF_TIP = 0.82, TF_PRESS = 0.012, TF_CUT = 7, TF_FULL = 1.4;   // 발가락을 젖힌 각도에 따라 켜짐, 다른 발보다 이만큼 높으면 꺼짐, 발볼 뒤로 스러지는 길이, 발끝으로 보는 자리, 바닥에 눌리는 살(3mm), 발가락 두께를 재는 칸, 두께를 되살리는 한도
// 발의 크기: 길이로 적은 발의 값들은 여성 몸의 발에서 잰 것이라, 다른 크기의 발(feet.js)에서는 이만큼 곱함
const footSize = () => MESH.size || 1;
function toeRays(V) {   // 쉬는 발에서 정점마다 발가락 줄의 몫(R)과 줄을 따라간 자리(U: 0 발볼, 1 발가락 배)
  const Z = MESH.rays && MESH.rays.V === V ? MESH.rays : (MESH.rays = {V}), sz = footSize(); if (Z.left) return Z;
  for (const [sd, X] of [['left', 'L'], ['right', 'R']]) {
    const at = n => MESH.bones.findIndex(b => b.name === n + '.' + X) + 1, foot = at('foot'), K = MESH.K, I = [], R = [], U = [], main = [], ray = {}, last = {};
    MESH.bones.forEach((b, k) => { const m = /^toe(\d)-(\d)\.(.)$/.exec(b.name); if (m && m[3] === X) { ray[k + 1] = +m[1] - 1; last[m[1] - 1] = k + 1; } });
    if (!foot || Object.keys(last).length < 5) { Z[sd] = null; continue; }
    const A = restHead(foot), H = [1, 2, 3, 4, 5].map(j => restHead(at('toe' + j + '-1'))), dx = H[1][0] - A[0], dz = H[1][2] - A[2], l = Math.hypot(dx, dz), f = [dx / l, dz / l], along = (x, z, p) => (x - p[0]) * f[0] + (z - p[2]) * f[1], across = (x, z) => (x - A[0]) * f[1] - (z - A[2]) * f[0], C = H.map(h => across(h[0], h[2])), sg = Math.sign(C[4] - C[0]);
    const far = [0, 0, 0, 0, 0], low = Array(5).fill(Infinity), pad = [0, 0, 0, 0, 0];
    for (let i = 0; i < MESH.count; i++) {
      const r = [0, 0, 0, 0, 0]; let w = 0, wf = 0; for (let k = K * i; k < K * i + K; k++) { const b = MESH.BI[k], q = MESH.BW[k]; if (!q) continue; if (b === foot) wf += q; else if (ray[b] !== undefined) { r[ray[b]] += q; w += q; } }
      if (w + wf < 0.02) continue; const x = V[3*i], y = V[3*i+1], z = V[3*i+2];
      if (wf) { const c = across(x, z) * sg; let j = 0; while (j < 3 && c > C[j+1] * sg) j++; const t = Math.max(0, Math.min(1, (c - C[j] * sg) / ((C[j+1] - C[j]) * sg))); r[j] += wf * (1 - t); r[j+1] += wf * t; }
      const u = H.map(h => along(x, z, h)); if (Math.max(...u) < -TF_REACH * sz) continue;
      const m = r.indexOf(Math.max(...r)); if (w > 0.5) { far[m] = Math.max(far[m], u[m]); if (u[m] > 0.04 * sz && y < low[m]) { let b = 0, q = 0; for (let k = K * i; k < K * i + K; k++) if (MESH.BW[k] > q) { q = MESH.BW[k]; b = MESH.BI[k]; } if (b === last[m]) { low[m] = y; pad[m] = u[m]; } } }
      I.push(i); R.push(r); U.push(u); main.push(w + wf > 0.5 ? m : -1); }
    const tip = pad.map((p, j) => Math.max(p + 0.02 * sz, p + (far[j] - p) * TF_TIP)), rise = Array(5).fill(Infinity); I.forEach((i, n) => { const m = main[n]; if (m >= 0 && U[n][m] >= tip[m]) rise[m] = Math.min(rise[m], V[3*i+1] - low[m]); });
    const end = far.map(v => v + 1e-3), thick = toeThick({I, U, main, end}, V);
    Z[sd] = {I, R, U, main, pad, tip, end, thick, rise: rise.map(v => v < Infinity ? Math.max(0, v) : 0)}; }
  return Z;
}
function toeThick({I, U, main, end}, X) {   // 발가락마다 길이를 따라 나눈 칸의 두께 (비면 0)
  const hi = Array.from({length: 5}, () => Array(TF_CUT).fill(-Infinity)), lo = hi.map(a => a.map(() => Infinity));
  I.forEach((i, n) => { const m = main[n]; if (m < 0 || U[n][m] < 0) return; const c = Math.min(TF_CUT - 1, Math.floor(U[n][m] / end[m] * TF_CUT)), y = X[3*i+1]; hi[m][c] = Math.max(hi[m][c], y); lo[m][c] = Math.min(lo[m][c], y); });
  return hi.map((a, m) => a.map((v, c) => v > lo[m][c] ? v - lo[m][c] : 0));
}
// 발볼 둘레에 한 번 더 나눈 점(soft.P: 두 끝, 메시의 맨 뒤): 옮겨 간 두 끝 사이에 놓되, 두 끝의 접평면 쪽으로 당겨 둥글게 이음. 힘줄처럼 두 끝만으로 이을 수 없는 높낮이는 쉬는 살 V에서 재어 얹음
function footFine(out, V) {
  const So = MESH.soft, P = So && So.P; if (!P || !P.length) return; const n0 = So.from;
  if (!So.at) { const own = new Set(P), I = MESH.I;  So.ring = new Uint16Array(I.length); let m = 0; for (let t = 0; t < I.length; t += 3) if (own.has(I[t]) || own.has(I[t+1]) || own.has(I[t+2]) || I[t] >= n0) { So.ring[m++] = I[t]; So.ring[m++] = I[t+1]; So.ring[m++] = I[t+2]; } So.ring = So.ring.slice(0, m); So.at = Uint16Array.from(new Set(So.ring)); So.N = new Float32Array(3 * MESH.count); So.R = new Float32Array(3 * MESH.count); So.H = new Float32Array(1.5 * P.length); So.D = new Float32Array(1.5 * P.length); }
  // 두 끝을 잇는 방향과 법선으로 세운 틀에서 잰 어긋남. 자세를 잡은 뒤 같은 틀에 얹되, 접혀 좁아진 만큼 낮춤
  const {R, N, H} = So, gap = (X, j) => { const a = 3 * P[2*j], b = 3 * P[2*j+1]; return Math.hypot(X[a] - X[b], X[a+1] - X[b+1], X[a+2] - X[b+2]); }, frame = (X, j) => { const a = 3 * P[2*j], b = 3 * P[2*j+1], o = 3 * (n0 + j), z = [N[o], N[o+1], N[o+2]], x = unit(reject([X[b] - X[a], X[b+1] - X[a+1], X[b+2] - X[a+2]], z)); return [x, cross(z, x), z]; };
  R.set(V); footMid(R, So); for (let j = 0; j < H.length / 3; j++) { const o = 3 * (n0 + j), d = [V[o] - R[o], V[o+1] - R[o+1], V[o+2] - R[o+2]], f = frame(R, j); for (let k = 0; k < 3; k++) H[3*j+k] = dot(d, f[k]); }
  footMid(out, So); const D = So.D; for (let j = 0; j < H.length / 3; j++) { const f = frame(out, j), q = Math.min(1, gap(out, j) / gap(R, j)); for (let c = 0; c < 3; c++) D[3*j+c] = q * (H[3*j] * f[0][c] + H[3*j+1] * f[1][c] + H[3*j+2] * f[2][c]); }
  for (let i = 0; i < D.length; i++) out[3*n0+i] += D[i];
}
function footMid(out, {P, at, ring, N, from: n0}) {
  const mid = pull => { for (let j = 0; j < P.length; j += 2) { const a = 3 * P[j], b = 3 * P[j+1], o = 3 * (n0 + j / 2); let x = (out[a] + out[b]) / 2, y = (out[a+1] + out[b+1]) / 2, z = (out[a+2] + out[b+2]) / 2;
    if (pull) { let dx = 0, dy = 0, dz = 0; for (const i of [a, b]) { const h = 0.25 * ((out[i] - x) * N[i] + (out[i+1] - y) * N[i+1] + (out[i+2] - z) * N[i+2]); dx += h * N[i]; dy += h * N[i+1]; dz += h * N[i+2]; } x += dx; y += dy; z += dz; }
    out[o] = x; out[o+1] = y; out[o+2] = z; } };
  mid(false); for (const i of at) N[3*i] = N[3*i+1] = N[3*i+2] = 0;
  for (let t = 0; t < ring.length; t += 3) { const a = 3 * ring[t], b = 3 * ring[t+1], c = 3 * ring[t+2], ux = out[b] - out[a], uy = out[b+1] - out[a+1], uz = out[b+2] - out[a+2], vx = out[c] - out[a], vy = out[c+1] - out[a+1], vz = out[c+2] - out[a+2], x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx; for (const i of [a, b, c]) { N[i] += x; N[i+1] += y; N[i+2] += z; } }
  for (const i of at) { const l = Math.hypot(N[3*i], N[3*i+1], N[3*i+2]) || 1; N[3*i] /= l; N[3*i+1] /= l; N[3*i+2] /= l; }
  mid(true);
}
// 발가락을 젖힐 때: 관절 줄 하나에서 꺾지 않고, 발볼 뒤에서 발가락 뿌리까지 둥글게 휨 (발허리뼈 머리를 감아 도는 살). 발가락 줄마다 제 관절을 가운데로 봄
const TB_FROM = -0.21, TB_TO = -0.05, TB_AX = -0.03, TB_TOP = 0.8, TB_LEAN = [-0.5, 1.4], TB_CUT = 32;   // 휘기 시작하는 자리와 다 휜 자리 (발가락 뿌리에서 뒤로. 발허리뼈 머리는 물갈퀴보다 2~3cm 뒤), 축의 높이, 발등 쪽으로 넓어지는 몫 (뒤, 앞)
const TB_PAD = [0.025, -0.12, 0.06];   // 발볼 살이 뒤아래로 도톰하게 밀리는 만큼, 가운데 자리, 너비 (까치발 사진에 맞춤)
const TB_TUCK = [0.030, -0.28, 0.085];   // 발가락이 젖혀지면 발바닥의 힘줄이 당겨져 발볼 바로 뒤가 오목해짐: 깊이, 가운데 자리, 너비
// 디딘 발의 발가락은 바닥과 나란히 눕는 각도까지 휨 (정한 값이 조금 모자라거나 넘쳐도). 공중의 발은 정한 값대로
const toeOn = set => Math.max(0, Math.min(1, (set - TF_DEG[0]) / (TF_DEG[1] - TF_DEG[0])));
function toeDown(sd, set) {
  const y = n => S.P[IDX[n]][1], ball = q => Math.min(y('ball_big.' + q), y('ball_small.' + q)), g = Math.min(...SIDES.map(q => Math.min(ball(q), y('heel.' + q))));
  return toeOn(set) * Math.max(0, Math.min(1, (TF_AIR[1] - (ball(sd) - g)) / (TF_AIR[1] - TF_AIR[0])));
}
function toeFlat(sd, R) {   // 쉬는 발바닥이 바닥과 나란해지는 각도
  const A = S.arch && S.arch[sd], u = mv(tr(A ? mm(axisAngle(A.ax, A.deg), R) : R), [0, 1, 0]); return Math.max(0, Math.min(TOE_BACK + 15, Math.atan2(-u[2], u[1]) * R2D));
}
function toeBend(out, V, off, T) {
  for (const [sd, X] of [['left', 'L'], ['right', 'R']]) { const k = 'foot.' + sd + '.toes', set = -((pose.values || {})[k] ?? AUTO[k] ?? 0); if (!(set > 0.5)) continue;
    const z = toeRays(MESH.V)[sd], foot = MESH.bones.findIndex(b => b.name === 'foot.' + X) + 1, F = T[foot], sz = footSize(); if (!z) continue;
    const deg = set + (toeFlat(sd, F.R) - set) * toeDown(sd, set);
    const H = [1, 2, 3, 4, 5].map(j => restHead(MESH.bones.findIndex(b => b.name === 'toe' + j + '-1.' + X) + 1)), st = 1 / TB_CUT, C = [0], D = [0], th = t => { t = Math.max(0, Math.min(1, t)); return deg / R2D * t * t * (3 - 2 * t); };
    for (let c = 0; c < TB_CUT; c++) { const a = th((c + 0.5) / TB_CUT); C.push(C[c] + Math.cos(a) * st); D.push(D[c] + Math.sin(a) * st); }
    z.I.forEach((i, n) => { const r = z.R[n], w = r[0] + r[1] + r[2] + r[3] + r[4]; if (w < 0.5) return; let hy = 0, hz = 0; for (let m = 0; m < 5; m++) { hy += r[m] * H[m][1] / w; hz += r[m] * H[m][2] / w;  }
      hy += TB_AX * sz;
      const s = (V[3*i+2] - hz) / sz, e0 = (s - TB_PAD[1]) / TB_PAD[2], low = Math.max(0, Math.min(1, (hy - V[3*i+1]) / sz / 0.05)), e1 = (s - TB_TUCK[1]) / TB_TUCK[2], pad = ((Math.abs(e0) > 3 ? 0 : TB_PAD[0] * Math.exp(-e0 * e0 / 2)) - (Math.abs(e1) > 3 ? 0 : TB_TUCK[0] * Math.exp(-e1 * e1 / 2))) * Math.min(1, deg / 50) * Math.min(1, (w - 0.5) / 0.3) * low * low * (3 - 2 * low), h = (V[3*i+1] - hy) / sz - pad;
      const wide = TB_TOP * Math.max(0, Math.min(0.17, h)), from = TB_FROM - wide * TB_LEAN[0], L = TB_TO - from + wide * TB_LEAN[1];   // 발등 쪽 살은 더 길게 나누어 휘어 접힌 줄이 서지 않음
      const e = Math.max(0, Math.min(1, (s + 0.2) / 0.1)), k = e * e * (3 - 2 * e), p = add(mv(F.R, [V[3*i] + off[0], V[3*i+1] + off[1], V[3*i+2] + off[2]]), F.t), put = b => { const move = mv(F.R, b); for (let j = 0; j < 3; j++) out[3*i+j] += (p[j] - out[3*i+j]) * k + move[j]; };
      if (s <= from) { put([0, -pad * sz, 0]); return; }   // 휘기 시작하는 자리의 앞뒤가 같은 셈이어야 턱이 서지 않음
      const q = (s - from) / L, a = th(q); let c, d;
      if (q >= 1) { c = C[TB_CUT] + (q - 1) * Math.cos(a); d = D[TB_CUT] + (q - 1) * Math.sin(a); } else { const x = q / st, e = Math.min(TB_CUT - 1, Math.floor(x)); c = C[e] + (C[e+1] - C[e]) * (x - e); d = D[e] + (D[e+1] - D[e]) * (x - e); }
      c = from + c * L; d *= L;
      // 발등은 발목과 섞인 살 위에 휜 만큼만 더하고, 발가락 쪽은 발에 붙은 자리에서 새로 셈함 (발가락 뼈가 이미 돌려 놓은 살이라)
      put([0, hy + sz * (d + h * Math.cos(a)) - V[3*i+1], hz + sz * (c - h * Math.sin(a)) - V[3*i+2]]); }); }
}
const X0 = (X, n) => { const y = new Float32Array(n); for (let i = 0; i < n; i++) y[i] = X[3*i+1]; return y; };
// 몸무게를 실은 새끼발가락: 옆으로 조금 퍼지고, 뿌리 밑의 빈틈이 살로 메워져 바닥에 닿음 (까치발에서만)
const LT_WIDE = 0.14, LT_FILL = 0.8, LT_SPAN = [-0.1, 0.045], LT_CUT = 14;
function littleToe(z, out, base, s) {
  const b0 = LT_SPAN[0] * footSize(), b2 = LT_SPAN[1] * footSize(), b1 = z.end[4], bin = u => Math.max(0, Math.min(LT_CUT - 1.001, (u - b0) / (b1 - b0) * LT_CUT - 0.5)), lo = Array(LT_CUT).fill(Infinity), hi = Array(LT_CUT).fill(-Infinity), cx = Array(LT_CUT).fill(0), cz = Array(LT_CUT).fill(0), cn = Array(LT_CUT).fill(0), side = [0, 0];
  z.I.forEach((i, n) => { const u = z.U[n][4]; if (z.main[n] !== 4 || u < b0) return; const c = Math.round(bin(u)); lo[c] = Math.min(lo[c], out[3*i+1]); hi[c] = Math.max(hi[c], out[3*i+1]); cx[c] += out[3*i]; cz[c] += out[3*i+2]; cn[c]++; });
  const ok = cn.map((n, c) => n > 3 ? c : -1).filter(c => c >= 0); if (ok.length < 4) return;
  const fill = A => A.map((v, c) => cn[c] > 3 ? v : A[ok.reduce((p, q) => Math.abs(q - c) < Math.abs(p - c) ? q : p)]), soft = A => { let B = A; for (let k = 0; k < 2; k++) B = B.map((v, c) => (B[Math.max(0, c-1)] + 2 * v + B[Math.min(LT_CUT-1, c+1)]) / 4); return B; };
  const L = soft(fill(lo)), H = soft(fill(hi)), X = soft(fill(cx.map((v, c) => v / cn[c]))), Z = soft(fill(cz.map((v, c) => v / cn[c])));
  const a = ok[0], b = ok[ok.length-1], dx = X[b] - X[a], dz = Z[b] - Z[a], l = Math.hypot(dx, dz) || 1; side[0] = -dz / l; side[1] = dx / l;
  z.I.forEach((i, n) => { const u = z.U[n][4], w = z.R[n][4]; if (!w || u <= b0) return; const g = Math.min(1, (u - b0) / (b2 - b0)), k = s * w * g * g * (3 - 2 * g), t = bin(u), c = Math.floor(t), at = A => A[c] + (A[c+1] - A[c]) * (t - c), low = at(L), high = at(H), y = out[3*i+1];
    const q = Math.max(0, Math.min(1, (high - y) / Math.max(1e-6, high - low))), p = ((out[3*i] - at(X)) * side[0] + (out[3*i+2] - at(Z)) * side[1]) * LT_WIDE * k;
    out[3*i+1] = y - k * LT_FILL * Math.max(0, low - base) * q * q * (3 - 2 * q); if (z.wide) { out[3*i] += side[0] * p; out[3*i+2] += side[1] * p; } });
}
// 까치발의 엄지등: 발볼에서 휘며 뿌리에 접힌 골이 서면 엄지가 길고 납작해 보임. 발톱 뒤부터 발등까지 한 줄로 비스듬히 올라가게 채움 (까치발 사진에서 잰 높이)
const BT_RISE = [[1.9, 1.72], [2.5, 2.15], [3.1, 2.5], [3.9, 2.8], [4.4, 2.95], [4.8, 3.05]], BT_CM = 25.7, BT_CUT = 48, BT_END = 6.6;   // cm: 발끝에서 뒤로 간 거리, 바닥에서의 높이
// 젖힌 엄지뿌리의 등에서 남는 살이 접힘: 꺾이는 자리에 깊은 골 하나, 발가락 쪽으로 갈수록 얕고 짧은 골. 골 사이의 살은 도톰하게 밀려 오름
const BT_FOLD = [[5.20, 0.25, 1.9, 0.08], [4.50, 0.24, 1.7, -0.06], [3.90, 0.09, 1.2, 0.12]], BT_SLIT = 0.18;   // cm: 발끝에서 뒤로 간 자리, 깊이, 옆으로 뻗은 반너비, 기울기. 골의 반너비
const footCm = () => BT_CM / footSize();   // 여성 발의 크기로 되돌린 cm
function toeFold(z, out, along, across, s) {   // along, across: 점마다 발끝에서 뒤로, 옆으로 간 거리(cm). 살의 법선을 따라 옮겨야 골이 옆면까지 감김
  const So = MESH.soft; if (!So || !So.ring) return; const {ring, N} = So; for (const i of So.at) N[3*i] = N[3*i+1] = N[3*i+2] = 0;
  for (let t = 0; t < ring.length; t += 3) { const p = [0, 1, 2].map(k => [0, 1, 2].map(c => out[3*ring[t+k]+c])), n = cross(sub(p[1], p[0]), sub(p[2], p[0])); for (let k = 0; k < 3; k++) for (let c = 0; c < 3; c++) N[3*ring[t+k]+c] += n[c]; }
  let mid = 0, c = 0; z.I.forEach((i, n) => { const o = along(i), l = Math.hypot(N[3*i], N[3*i+1], N[3*i+2]); if (z.R[n][0] > 0.75 && o > 3.8 && o < 5 && N[3*i+1] > 0.85 * l) { mid += across(i); c++; } }); mid /= c || 1;   // 등의 가운데
  const move = []; z.I.forEach((i, n) => { const r = z.R[n][0]; if (r < 0.05 || !So.link.has(i)) return; const o = along(i), x = across(i) - mid, l = Math.hypot(N[3*i], N[3*i+1], N[3*i+2]) || 1, up = Math.max(0, Math.min(1, (N[3*i+1] / l + 0.1) / 0.5));
    let h = 0; for (const [at, deep, half, lean] of BT_FOLD) { const u = (o - at - lean * x + 0.10 * x * x) / BT_SLIT; h += deep * Math.exp(-Math.pow(Math.abs(x) / half, 3)) * (0.45 * Math.exp(-u * u / 6) - Math.exp(-u * u)); }
    if (Math.abs(h) > 1e-4) move.push([i, h * s * up * Math.min(1, r / 0.5) / footCm() / l]); });
  for (const [i, d] of move) for (let k = 0; k < 3; k++) out[3*i+k] += d * N[3*i+k];
}
// 젖힌 엄지뿌리의 접힌 골에 빨래판처럼 서는 잔주름을 폄: 이웃한 점의 가운데로 조금씩 당김 (잘게 나눈 메시에서만)
const BT_CALM = 28;
function toeCalm(z, out, near, s) {
  const So = MESH.soft; if (!So || !So.ring) return; const on = new Map();
  if (!So.link) { So.link = new Map(); for (let t = 0; t < So.ring.length; t += 3) for (let k = 0; k < 3; k++) { const i = So.ring[t+k]; if (!So.link.has(i)) So.link.set(i, new Set()); So.link.get(i).add(So.ring[t+(k+1)%3]).add(So.ring[t+(k+2)%3]); } for (const [i, L] of So.link) So.link.set(i, [...L]); }
  z.I.forEach((i, n) => { const w = near(i) * Math.min(1, z.R[n][0] / 0.4); if (w > 0.01 && So.link.has(i)) on.set(i, w); });
  for (let c = 0; c < BT_CALM; c++) { const to = []; for (const [i, w] of on) { const L = So.link.get(i), m = [0, 0, 0]; for (const j of L) for (let k = 0; k < 3; k++) m[k] += out[3*j+k] / L.length; to.push([i, m.map((v, k) => (v - out[3*i+k]) * w * s * 0.6)]); } for (const [i, d] of to) for (let k = 0; k < 3; k++) out[3*i+k] += d[k]; }
}
// 젖힌 엄지를 당기는 긴엄지폄근의 힘줄은 관절의 오목한 데를 따라 눕지 않고, 엄지 등에서 발등으로 팽팽하게 건너가며 솟음
const BT_BOW = [[3.1, 2.5], [3.9, 2.8], [4.4, 3.0], [4.8, 3.15], [5.2, 3.28]], BT_WIDE = 1.0;   // cm: 힘줄의 등 높이 (힘을 뺀 까치발이라 접힌 골 위로 살짝만), 반너비
function bigToe(z, out, base, s) {
  const sz = footSize(), cm = footCm();
  const mid = (a, b) => { const p = [0, 0]; let c = 0; z.I.forEach((i, n) => { const u = z.U[n][0]; if (z.main[n] === 0 && u >= a && u <= b) { p[0] += out[3*i]; p[1] += out[3*i+2]; c++; } }); return c ? [p[0] / c, p[1] / c] : null; };
  const a = mid(-0.02 * sz, 0.04 * sz), b = mid(z.end[0] * 0.75, 1); if (!a || !b) return;
  const l = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, d = [(b[0] - a[0]) / l, (b[1] - a[1]) / l], x = i => (out[3*i] * d[0] + out[3*i+2] * d[1]) * cm;
  let tip = -Infinity; z.I.forEach((i, n) => { if (z.main[n] === 0 && z.U[n][0] > 0.05 * sz) tip = Math.max(tip, x(i)); });
  toeCalm(z, out, i => { const o = tip - x(i), g = (v, a, b) => { const t = Math.max(0, Math.min(1, (v - a) / (b - a))); return t * t * (3 - 2 * t); }; return g(o, 2.9, 3.7) * g(o, 6.4, 5.4) * g((out[3*i+1] - base) * cm, 1.3, 2.1); }, s);
  const top = Array(BT_CUT).fill(0), bin = o => o / BT_END * BT_CUT - 0.5;
  z.I.forEach((i, n) => { if (z.R[n][0] < 0.75) return; const c = Math.round(bin(tip - x(i))); for (let k = c - 1; k <= c + 1; k++) if (k >= 0 && k < BT_CUT) top[k] = Math.max(top[k], (out[3*i+1] - base) * cm); });
  const want = (R, o) => { if (o <= R[0][0]) return 0; for (let k = 1; k < R.length; k++) if (o <= R[k][0]) return R[k-1][1] + (R[k][1] - R[k-1][1]) * (o - R[k-1][0]) / (R[k][0] - R[k-1][0]); return R[R.length-1][1]; };
  const soft = (A, m = 6) => { for (let k = 0; k < m; k++) A = A.map((v, c) => (A[Math.max(0, c-1)] + 2 * v + A[Math.min(BT_CUT-1, c+1)]) / 4); return A; }, lack = R => soft(top.map((t, c) => Math.max(0, want(R, (c + 0.5) / BT_CUT * BT_END) - t)), 14);
  const up = lack(BT_RISE), bow = lack(BT_BOW).map((v, c) => Math.max(0, v - up[c]));
  z.I.forEach((i, n) => { const r = z.R[n][0], o = tip - x(i); if (r < 0.05 || o < 0 || o > BT_END) return; const t = Math.max(0, Math.min(BT_CUT - 1.001, bin(o))), c = Math.floor(t), at = A => A[c] + (A[c+1] - A[c]) * (t - c), y = (out[3*i+1] - base) * cm, q = Math.max(0, Math.min(1, (y / Math.max(0.5, at(top)) - 0.25) / 0.6));
    const f = Math.min(1, (BT_END - o) / 1.8), e = f * f * (3 - 2 * f), side = (((out[3*i] - a[0]) * d[1] - (out[3*i+2] - a[1]) * d[0]) * cm) / BT_WIDE;   // 발등 쪽 끝에서 스러지지 않으면 긴 발가락의 뿌리에 턱이 섬. side: 힘줄 줄에서 옆으로 떨어진 거리
    out[3*i+1] += s * e * (at(up) * r * r * (3 - 2 * r) + at(bow) * Math.exp(-side * side) * Math.min(1, r / 0.5)) * q * q * (3 - 2 * q) / cm; });
  toeFold(z, out, i => tip - x(i), i => ((out[3*i] - a[0]) * d[1] - (out[3*i+2] - a[1]) * d[0]) * cm, s);
}
function toeFloor(out, V) {   // out: 다 지은 살 (제자리에서 고침), V: 쉬는 살
  const Q = SIDES.map(sd => { const k = 'foot.' + sd + '.toes', v = (pose.values || {})[k] ?? AUTO[k] ?? 0; return {sd, on: Math.max(0, Math.min(1, (-v - TF_DEG[0]) / (TF_DEG[1] - TF_DEG[0])))}; }); if (!Q.some(q => q.on)) return; const Z = toeRays(V);
  for (const q of Q) { q.z = Z[q.sd]; q.low = Infinity; if (q.z) for (const i of q.z.I) q.low = Math.min(q.low, out[3*i+1]); q.heel = S.P[IDX['heel.' + q.sd]] ? S.P[IDX['heel.' + q.sd]][1] : Infinity; }
  const sz = footSize(), n0 = MESH.count, FN = MESH.total > n0 && MUS && MUS.fine, was = FN ? X0(out, n0) : null;
  const g = Math.min(...Q.map(q => Math.min(q.low, q.heel - 0.03)));
  for (const {sd, on, z, low} of Q) { if (!on || !z) continue; const s = on * Math.max(0, Math.min(1, (TF_AIR[1] - (low - g)) / (TF_AIR[1] - TF_AIR[0]))); if (!s) continue;
    const ball = Array(5).fill(Infinity), pad = Array(5).fill(Infinity), tip = Array(5).fill(Infinity);
    z.I.forEach((i, n) => { const m = z.main[n]; if (m < 0) return; const u = z.U[n][m], y = out[3*i+1]; if (u < 0.03 * sz && u > -0.14 * sz) ball[m] = Math.min(ball[m], y); if (Math.abs(u - z.pad[m]) < 0.05 * sz) pad[m] = Math.min(pad[m], y); if (u >= z.tip[m]) tip[m] = Math.min(tip[m], y); });
    const d0 = ball.map(y => y < Infinity ? y - low : 0), d1 = pad.map((y, m) => y < Infinity ? y - low : d0[m]), d2 = tip.map((y, m) => y < Infinity ? Math.max(0, y - low - z.rise[m]) : d1[m]);
    const drop = (m, u) => { if (u <= 0) { const t = Math.max(0, 1 + u / (TF_BACK * sz)); return d0[m] * t * t * (3 - 2 * t); } if (u < z.pad[m]) { const t = u / z.pad[m]; return d0[m] + (d1[m] - d0[m]) * t * t * (3 - 2 * t); } return d1[m] + (d2[m] - d1[m]) * Math.min(1, (u - z.pad[m]) / (z.tip[m] - z.pad[m])); };
    z.I.forEach((i, n) => { let d = 0; for (let m = 0; m < 5; m++) if (z.R[n][m]) d += z.R[n][m] * drop(m, z.U[n][m]); out[3*i+1] -= s * d; });
    let base = Infinity; for (const i of z.I) base = Math.min(base, out[3*i+1]); base += TF_PRESS * sz * s;   // 몸무게에 눌린 살: 바닥에 닿은 데가 납작해짐
    z.I.forEach((i, n) => { const h = out[3*i+1] - base, r = TF_PRESS * sz; if (h < r && Math.max(...z.U[n]) > -0.2 * sz) out[3*i+1] = base + (h <= -r ? 0 : (h + r) * (h + r) / (4 * r)) * s + (1 - s) * h; });
    const now = toeThick(z, out), full = z.thick.map((a, m) => a.map((v, c) => v && now[m][c] ? Math.max(1, Math.min(TF_FULL, v / now[m][c])) : 1));   // 바닥에 맞추며 얇아진 발가락은 쉬는 발의 두께로
    z.I.forEach((i, n) => { let f = 0; for (let m = 0; m < 5; m++) { const u = z.U[n][m]; if (!z.R[n][m] || u <= 0) continue; const t = Math.max(0, Math.min(TF_CUT - 1, u / z.end[m] * TF_CUT - 0.5)), c = Math.min(TF_CUT - 2, Math.floor(t)), k = Math.min(1, u / (0.4 * z.pad[m])); f += z.R[n][m] * k * k * (3 - 2 * k) * (full[m][c] + (full[m][c+1] - full[m][c]) * (t - c) - 1); }
      const h = out[3*i+1] - base; if (f && h > 0) out[3*i+1] = base + h * (1 + s * f); });
    z.wide = !FN; littleToe(z, out, base, s); if (!FN) bigToe(z, out, base, s); }
  if (FN) { const D = new Float32Array(MESH.total); for (let i = 0; i < n0; i++) D[i] = out[3*i+1] - was[i]; for (let j = 0; j < FN.n; j++) { const d = D[n0+j] = (D[FN.P[2*j]] + D[FN.P[2*j+1]]) / 2; if (d) out[3*(n0+j)+1] += d; } }   // 잘게 나눈 자리는 두 부모의 몫을 나눠 받음
}
function boneT() {
  autoToes();
  const off = S.P[0], T = [{R: I3(), t: [0,0,0]}], TS = [T[0]], flat = Object.assign({}, ...Object.values(S.arch || {}).map(a => a.flat)), J = n => flat[n] || S.P[IDX[n]];   // flat: 발등을 휘기 전의 발볼
  const T0 = [T[0]], TS0 = [T[0]], AL = [null], FW = {};   // FW: 아래팔 비틀림 (armSpread). along(roll을 뼈를 따라 나눔)이 있는 뼈: 돌기 전 자세(T0·TS0)와 축·각도·머리 자리(AL). 나머지 뼈는 T·TS와 같음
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
      if (norm(f) > 1e-9 && norm(g) > 1e-9) { const ang = Math.atan2(dot(cross(f, g), ax), dot(f, g)) * R2D * (b.twist ?? 1); X = about(axisAngle(ax, ang), ph, X); if (/^lowerarm02/.test(b.name)) FW[T.length] = {ax, ang}; if (b.along && Math.abs(ang) > 1e-9) al = {ax, ang}; }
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
  return {T, TS, T0, TS0, AL, FW};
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
// ---------- 팔의 비틀림 나누기 ----------
// 뼈마다 정해 둔 몫대로만 돌리면 위팔의 돌림은 어깨 쪽 절반에, 아래팔의 돌림은 손목 바로 앞에 몰려 살이 나선으로 감겨 보임.
// 팔을 어깨 위로 들면 위팔의 돌림을 팔꿈치 가까이까지(팔을 폈을 때), 아래팔의 돌림을 팔꿈치에서 손목까지 고르게 나눔. 내린 팔은 몸 자료에 정한 그대로.
const SPREAD = {lift: [95, 130], ang: [20, 50], bend: [25, 60], end: 0.88, ease: 0.12};   // 몸통 아래쪽에서 이만큼 들었을 때부터 / 위팔: 이만큼 돌았을 때부터 / 팔꿈치를 이만큼 굽히면 안 함 (이두가 굽는 쪽을 따라야 함) / 다 도는 자리 / 양 끝을 둥글리는 폭
const even = x => { const e = SPREAD.ease, h = 1 / (1 - e), t = Math.max(0, Math.min(1, x)); return t < e ? h * t * t / (2 * e) : t > 1 - e ? 1 - h * (1 - t) * (1 - t) / (2 * e) : h * (t - e / 2); };   // 고른 기울기, 양 끝만 둥글게
function armRest() {   // 쉬는 몸에서 점마다: 위팔·아래팔을 따라 간 자리와 뼈 몫. 몸마다 한 번 (다른 몸을 얹었으면 그 몸이 선 자세에서)
  if (MESH.arms && MESH.arms.of === (FORM || MESH)) return MESH.arms;
  const Bn = MESH.bones, at = n => Bn.findIndex(b => b.name === n) + 1, V = FORM ? FORM.V : MESH.V, K = MESH.K, o = MESH.arms = {of: FORM || MESH, up: {}, fore: []}, hd = k => FORM ? formHead(k) : Bn[k-1].head, tl = k => FORM ? formTail(k) : Bn[k-1].tail;
  const under = g => { const u = new Set(); Bn.forEach((b, k) => { let p = b.parent; while (p && p !== g) p = Bn[p-1].parent; if (p) u.add(k + 1); }); return u; };
  for (const X of ['L', 'R']) {
    const u = at('upperarm01.' + X), l = at('lowerarm01.' + X), m = at('lowerarm02.' + X); if (!u || !l || !m) continue;
    const uh = hd(u), fh = hd(l), ua = sub(fh, uh), fa = sub(tl(m), fh), un = under(m), U = {I: [], t: [], W: [], b0: null}, F = {s: X === 'L' ? '.left' : '.right', l, m, I: [], t: [], got: [], in: []};
    for (let i = 0; i < MESH.count; i++) { let wu = 0, wl = 0, wm = 0; for (let k = K * i; k < K * i + K; k++) { const w = MESH.BW[k], b = MESH.BI[k]; if (b === u) wu += w; else if (b === l) wl += w; else if (b === m || un.has(b)) wm += w; }
      const v = [V[3*i], V[3*i+1], V[3*i+2]];
      if (wu > 0) { U.I.push(i); U.W.push(wu); U.t.push(dot(sub(v, uh), ua) / dot(ua, ua)); }
      const t = dot(sub(v, fh), fa) / dot(fa, fa); if (wl + wm > 0.01 && t > 0 && t < 1.15) { F.I.push(i); F.t.push(t); F.got.push(wm); F.in.push(wl + wm); } }
    o.up[u] = U; o.fore.push(F);
  }
  return o;
}
const armEase = (x, [p, q]) => { const t = Math.max(0, Math.min(1, (x - p) / (q - p))); return t * t * (3 - 2 * t); };
function armRaised(s) {   // 팔을 든 몫 (0~1)
  const a = unit(sub(S.P[IDX['elbow' + s]], S.P[IDX['shoulder' + s]])), up = unit(sub(S.P[IDX.neck], S.P[IDX.chest])); return armEase(Math.acos(Math.max(-1, Math.min(1, -dot(a, up)))) * R2D, SPREAD.lift);
}
function armWide(az, ang) {   // 위팔의 돌림을 넓게 나눈 몫. 필요 없으면 null
  const U = armRest().up[az.b], sp = MESH.bones[az.b-1].along; if (!U || !sp) return null;
  const s = MESH.bones[az.b-1].name.endsWith('.L') ? '.left' : '.right', a = unit(sub(S.P[IDX['elbow' + s]], S.P[IDX['shoulder' + s]])), b = unit(sub(S.P[IDX['wrist' + s]], S.P[IDX['elbow' + s]])), bend = Math.acos(Math.max(-1, Math.min(1, dot(a, b)))) * R2D;
  const k = armRaised(s) * armEase(Math.abs(ang), SPREAD.ang) * (1 - armEase(bend, SPREAD.bend)); if (k < 1e-3) return null;
  if (!U.b0) { const q = new Float32Array(MESH.count); az.I.forEach((i, j) => { q[i] = az.B[j]; }); U.b0 = U.I.map(i => q[i]); }   // 몸 자료에 적힌, 되돌릴 몫
  const n = U.I.length, B = new Float32Array(n), d = new Float32Array(MESH.count);
  for (let j = 0; j < n; j++) { const b0 = U.b0[j], b1 = 1 - even((U.t[j] - sp[0]) / (SPREAD.end - sp[0])); B[j] = b0 + k * (b1 - b0); d[U.I[j]] = U.W[j] * (B[j] - b0); }
  return {I: U.I, B, W: U.W, RF: az.RF && az.RF.map((f, j) => f - d[az.RI[j]])};
}
function foreTwist(out, G, T, headOf) {   // 아래팔: 뼈 몫대로 돈 살을, 팔꿈치에서 손목까지 고르게 돈 자리로
  for (const F of armRest().fore) { const g = G.FW && G.FW[F.m]; if (!g || Math.abs(g.ang) < 0.5) continue; const up = armRaised(F.s); if (!up) continue;
    const pv = add(mv(T[F.l].R, headOf(F.l)), T[F.l].t), a = g.ang / R2D;
    for (let j = 0; j < F.I.length; j++) { const q = up * a * F.in[j] * (even(F.t[j] / 1.02) - F.got[j] / F.in[j]); if (Math.abs(q) < 1e-4) continue; const i = 3 * F.I[j], r = rodr(g.ax, q, [out[i] - pv[0], out[i+1] - pv[1], out[i+2] - pv[2]]); out[i] = pv[0] + r[0]; out[i+1] = pv[1] + r[1]; out[i+2] = pv[2] + r[2]; } }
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
    const wd = armWide(az, g.ang), I = wd ? wd.I : az.I, B = wd ? wd.B : az.B, W = wd ? wd.W : az.W;
    if (az.RI) MESH.rolled.push({ax: g.ax, piv: g.piv, ang: g.ang / R2D, I: az.RI, F: wd ? wd.RF : az.RF});
    for (let j = 0; j < I.length; j++) {
      const i = I[j], w = W[j], u = sub(add(mv(X.R, [V[3*i] + off[0], V[3*i+1] + off[1], V[3*i+2] + off[2]]), X.t), g.piv), r = rodr(g.ax, a * B[j], u);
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
  foreTwist(out, G, T, headOf);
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
  toeBend(out, V, off, T);
  archSkin(out, V, off, headOf);
  if ((FORM || MESH.size) && MESH.soft) formSoft(out, V);   // MESH.size: 다시 지은 발 (feet.js)
  if (MESH.push) MESH.push(out);   // 다시 지은 발: 발목에서 몸의 살을 따름 (feet.js)
  footFine(out, V);
  for (let i = 0; i < n; i++) {
    const s = 1 + kk * HW[i];
    out[3*i] = piv[0] + (out[3*i] - piv[0]) * s; out[3*i+1] = piv[1] + (out[3*i+1] - piv[1]) * s; out[3*i+2] = piv[2] + (out[3*i+2] - piv[2]) * s;
  }
  return out;
}
// 살 고르기 자료 (form.js formSoft)
function softLoad(z) {
  const u = k => b64(z[k], Uint16Array), E = u('E'), deg = new Float32Array(z.n); for (const i of E) deg[i]++;
  return {n: z.n, its: z.its, E, deg, Q: u('Q'), nb: u('nb'), W: b64(z.W, Float32Array), P: z.P ? u('P') : null, from: z.from};
}
// 몸 자료(mesh.json) 읽기
function meshLoad(m) {
    MESH = {count: m.count, K: m.K || 6, bones: m.bones, scale: m.scale, keep: (m.keep || []).map(z => ({p: z.p, c: z.c, I: b64(z.I, Uint16Array), F: b64(z.F, Float32Array), M: z.M ? b64(z.M, Float32Array) : null, A: z.A || null})), along: (m.along || []).map(z => ({b: z.b, I: b64(z.I, Uint16Array), B: b64(z.B, Float32Array), W: b64(z.W, Float32Array), RI: z.RI && b64(z.RI, Uint16Array), RF: z.RF && b64(z.RF, Float32Array)})), correct: (m.correct || []).map(z => ({p: z.p, c: z.c, r: z.r, s: z.s, K: z.K.map(k => ({d: k.d, I: b64(k.I, Uint16Array), D: b64(k.D, Float32Array)}))})), V: b64(m.V, Float32Array), I: b64(m.I, Uint16Array), BI: b64(m.BI, Uint8Array), BW: b64(m.BW, Float32Array), HW: b64(m.HW, Float32Array), PJ: b64(m.PJ, Uint8Array)};
    if (m.soft) MESH.soft = softLoad(m.soft); if (m.size) MESH.size = m.size;   // 발가락 셈의 길이 (footSize)
    feetLoad(m.feet);
    MESH.extra = {lm: m.landmarks || {}, vid: m.vid ? b64(m.vid, Uint16Array) : null, unit: m.unit || 1};   // 당기기 붓: 표시 정점, 원래 정점 번호, 몸 단위
}
function meshFine() {   // 잘게 나눈 자리의 새 정점은 원래 정점 뒤에. 관절 번호는 첫 부모를 따름
  const FN = MUS && MUS.fine ? MUS.fine : null, n = MESH.count; MESH.total = n + (FN ? FN.n : 0); MESH.all = MESH.total + (MESH.feet ? MESH.feet.count : 0);
  if (FN || MESH.feet) { const PJ = new Uint8Array(MESH.all); PJ.set(MESH.PJ); for (let j = 0; FN && j < FN.n; j++) PJ[n + j] = PJ[FN.P[2*j]]; if (MESH.feet) PJ.set(MESH.feet.PJ, MESH.total); MESH.PJ = PJ; }
}
// 지금 자세(S)의 몸 살 전체를 X에: 뼈로 옮김 → 근육·체지방 → 맞닿음 → 잘게 나누기 → 겉모양 → 고르기. 편집기와 그림 도구가 함께 씀
// 돌려줌: 살찐 몸에서 팔을 벌려 그린 뼈대 (없으면 null)
function bodyShape(X) {
  let V = skin(X.subarray(0, 3 * MESH.count)); const B = MESH.base || (MESH.base = new Float32Array(3 * MESH.count)), S0 = S; B.set(V); V = muscleLayer(V);   // B: 뼈로만 옮긴 살 (근육·살을 얹기 전). 맞닿은 살이 물러날 자리
  const So = armsOut(V); if (So) { S = So; V = skin(X.subarray(0, 3 * MESH.count)); B.set(V); V = muscleLayer(V); }   // 살찐 몸에서 팔이 살에 묻히면, 팔을 그만큼 벌린 뼈대로 살만 다시 (자세 값은 그대로)
  contact(V, B); musFine(X); scPost(X); musPolish(X); scPost(X, true); fleshShape(X); fillHoles(X); toeFloor(X, MESH.V); feetShape(X); S = S0; return So;
}
