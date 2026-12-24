// ---------- 다른 몸 얹기 ----------
// 같은 메시를 쓰는 다른 몸(FORM)을 이 뼈대로 움직임. 그 몸이 서 있는 모습을 쉬는 자세로 삼고, 뼈마다 「선 자세에서 지금 자세까지의 움직임」만 얹음:
// 뼈의 놓임(boneT)은 원래 몸의 계산 그대로이고, 지금 놓임 × 선 자세 놓임의 역을 그 몸에 곱하므로 선 자세에서는 그 몸 그대로 나옴.
// 자료: {joints: 관절 이름들, muscle: [값…], fat: [값…], cells: [{m, f, q, V: 정점(int16 × q), P: 관절 자리, hands: {뼈 번호: {head, tail, axes}}}]}
let FORM = null;   // {V, P, hands, S0: 선 자세, A0: 그때 뼈 놓임, pose: 선 자세 파일}
let FORMS = null;  // 지금 고른 몸의 격자
const TRUNK = ['pelvis', 'waist', 'chest', 'neck', 'head', 'head_top'].filter(n => IDX[n] !== undefined);
const inv3 = A => { const [a, b, c] = A[0], [d, e, f] = A[1], [g, h, i] = A[2], q = 1 / (a * (e*i - f*h) - b * (d*i - f*g) + c * (d*h - e*g));
  return [[(e*i - f*h) * q, (c*h - b*i) * q, (b*f - c*e) * q], [(f*g - d*i) * q, (a*i - c*g) * q, (c*d - a*f) * q], [(d*h - e*g) * q, (b*g - a*h) * q, (a*e - b*d) * q]]; };
const after = (X, X0) => { const R = mm(X.R, inv3(X0.R)); return {R, t: sub(X.t, mv(R, X0.t))}; };   // X · X0⁻¹
function formData(m) {   // form_*.json → 격자. m.fine: 더 잘게 적은 점의 번호, 칸의 low: 그 점들의 나머지 (q의 1/250). 발톱처럼 매끈한 면은 q(0.05mm) 간격에도 계단이 보임
  const at = m.fine ? b64(m.fine, Uint16Array) : [];
  return {...m, cells: m.cells.map(c => { const q = b64(c.V, Int16Array), V = new Float32Array(q.length); for (let i = 0; i < q.length; i++) V[i] = q[i] * c.q; const low = c.low && b64(c.low, Int8Array); if (low) at.forEach((p, k) => { for (let a = 0; a < 3; a++) V[3*p+a] += low[3*k+a] * c.q / 250; }); return {...c, V}; })};
}
function formMix(F, muscle, fat) {   // 근육량·체지방 → 이웃한 네 칸을 섞은 몸
  const at = (L, v) => { v = Math.max(L[0], Math.min(L[L.length-1], v)); let k = 0; while (k < L.length - 2 && v > L[k+1]) k++; return [k, (v - L[k]) / (L[k+1] - L[k])]; };
  const [i, a] = at(F.muscle, muscle), [j, b] = at(F.fat, fat), w = F.fat.length, C = [[i, j, (1-a)*(1-b)], [i+1, j, a*(1-b)], [i, j+1, (1-a)*b], [i+1, j+1, a*b]].filter(c => c[2] > 1e-6).map(([x, y, k]) => [F.cells[x*w + y], k]);
  const mix = get => { const o = get(C[0][0]).map(() => 0); for (const [c, k] of C) get(c).forEach((v, n) => { o[n] += k * v; }); return o; };
  const V = new Float32Array(C[0][0].V.length); for (const [c, k] of C) for (let n = 0; n < V.length; n++) V[n] += k * c.V[n];
  const P = {}; F.joints.forEach((n, k) => { P[n] = mix(c => c.P[k]); });
  const hands = {}; for (const [b, h] of Object.entries(C[0][0].hands)) hands[b] = {head: mix(c => c.hands[b].head), tail: mix(c => c.hands[b].tail), axes: h.axes.map((_, k) => unit(mix(c => c.hands[b].axes[k])))};
  return {V, P, hands};
}
// 뼈대를 이 몸에 맞춤: 뼈 길이(OFF)를 바꾸고, 관절이 모두 제자리에 오는 선 자세를 만듦
function formSet(F) {
  const P = F.P, d = (a, b) => sub(P[b], P[a]), set = (n, v) => { const o = OFF[IDX[n]]; o[0] = v[0]; o[1] = v[1]; o[2] = v[2]; }, keepS = S;
  for (let k = 1; k < TRUNK.length; k++) set(TRUNK[k], [0, norm(d(TRUNK[k-1], TRUNK[k])), 0]);
  for (const c of Object.values(CH)) for (const [a, b] of [[0, 1], [1, 2]]) set(N[c[b]], [0, -norm(d(N[c[a]], N[c[b]])), 0]);
  const ik = {}; for (const [nm, c] of Object.entries(CH)) ik[nm] = {target: P[N[c[2]]].slice(), pole: add(sub(P[N[c[1]]], mul(add(P[N[c[0]]], P[N[c[2]]]), 0.5)), [0, 0, nm.startsWith('arm') ? -0.02 : 0.02]), hinge: true};
  const stand = {format: 'drawsmith.pose/1', camera: {view: 'three_quarter_left'}, curves: [{id: 'gesture', points: TRUNK.map(n => P[n].slice()), joints: TRUNK.slice()}], ik, rotations: {'hand_tip.left': {flex: 0}, 'hand_tip.right': {flex: 0}}};
  const from = (p, n) => set(n, mv(tr(S.W[IDX[p]]), d(p, n)));
  S = solve(stand); for (const s of SIDES) { from('chest', 'clavicle.' + s); from('pelvis', 'hip.' + s); } S = solve(stand); for (const s of SIDES) from('clavicle.' + s, 'shoulder.' + s); S = solve(stand);
  for (const s of SIDES) {   // 발목은 발끝이 향하는 쪽으로 세워, 0도가 평평한 발이 되게
    const k = IDX['ankle.' + s], f = sub(mul(add(P['ball_big.' + s], P['ball_small.' + s]), 0.5), P['ankle.' + s]), yaw = axisAngle([0, 1, 0], Math.atan2(f[0], f[2]) * R2D);
    stand.rotations['ankle.' + s] = localAngles(mm(tr(S.W[PAR[k]]), yaw), FR[k]); }
  S = solve(stand); for (const s of SIDES) { for (const n of ['heel', 'ball_big', 'ball_small', 'toe']) from('ankle.' + s, n + '.' + s); from('wrist.' + s, 'hand_tip.' + s); }
  toeRest(); const S0 = S = solve(stand), g = MESH.rest || (MESH.rest = MESH.bones), y0 = [0, 1, 2, 3, 4, 5].map(k => D.restY[k]), y1 = TRUNK.map(n => P[n][1] - P.pelvis[1]);
  const high = y => { let k = 0; while (k < y0.length - 2 && y > y0[k+1]) k++; return y1[k] + (y - y0[k]) * (y1[k+1] - y1[k]) / (y0[k+1] - y0[k]); };   // 몸통 뼈의 높이는 관절 사이의 같은 자리로
  MESH.bones = g.map((b, k) => { const h = F.hands[k + 1]; if (h) return {...b, head: h.head, tail: h.tail, bend: b.bend.map((e, j) => ({...e, axis: h.axes[j]}))};
    return b.at ? b : {...b, head: [b.head[0], high(b.head[1]), b.head[2]], tail: [b.tail[0], high(b.tail[1]), b.tail[2]]}; });
  MESH.V = F.V; FORM = {...F, S0, stand}; FORM.A0 = formAbs(); S = keepS; MESH.restE = null; CON = null; return FORM;
}
function formAbs() {   // 원래 몸 기준 뼈 놓임. 손가락·발가락은 formT가 따로 셈
  const keep = MESH.bones; MESH.bones = keep.map(b => b.bend ? {...b, bend: []} : b);
  const X = boneT(), o = S.P[0], g = L => L.map(x => ({R: x.R, t: add(x.t, mv(x.R, o))})); MESH.bones = keep;
  return {T: g(X.T), TS: g(X.TS), AL: X.AL, raw: X};
}
function formT() {   // 선 자세에서 지금 자세까지의 움직임. boneT와 같은 꼴
  const A = formAbs(), B = FORM.A0, T = [], TS = [], T0 = [], TS0 = [], AL = [];
  A.T.forEach((X, k) => {
    const b = k && MESH.bones[k - 1];
    if (b && b.bend) { let Y = T[b.parent]; for (const e of b.bend) { const deg = bendAngle(e.angle) * e.factor; if (!deg) continue; const Q = axisAngle(mv(Y.R, e.axis), deg), p = add(mv(Y.R, b.head), Y.t); Y = {R: mm(Q, Y.R), t: add(mv(Q, sub(Y.t, p)), p)}; }
      T.push(Y); TS.push(Y); T0.push(Y); TS0.push(Y); AL.push(null); return; }
    const Y = after(X, B.T[k]), Z = after(A.TS[k], B.TS[k]); T.push(Y); TS.push(Z);
    const g = A.AL[k] || B.AL[k]; if (!g) { T0.push(Y); TS0.push(Z); AL.push(null); return; }
    const ang = (((A.AL[k] ? A.AL[k].ang : 0) - (B.AL[k] ? B.AL[k].ang : 0)) % 360 + 540) % 360 - 180, h = MESH.bones[k - 1].head, ax = A.AL[k] ? A.AL[k].ax : unit(mv(Y.R, g.ax)), piv = add(mv(X.R, h), X.t), U = axisAngle(ax, -ang), un = Q => ({R: mm(U, Q.R), t: add(mv(U, sub(Q.t, piv)), piv)});
    T0.push(un(Y)); TS0.push(un(Z)); AL.push(Math.abs(ang) > 1e-9 ? {ax, ang, piv} : null);
  });
  const FW = {}; for (const [k, g] of Object.entries(A.raw.FW)) FW[k] = {ax: g.ax, ang: ((g.ang - (B.raw.FW[k] ? B.raw.FW[k].ang : 0)) % 360 + 540) % 360 - 180};   // 선 자세에서 더 돈 몫만
  return {T, TS, T0, TS0, AL, FW, abs: A};
}
// 허리 뒤의 오목한 곳(선 자세에서 엉덩이와 등 사이): 몸통을 앞으로 말면 척추가 펴지며 메워짐. 정점마다 메울 깊이를 선 자세의 옆 윤곽에서 읽어 둠
function formHollow(F) {
  const NX = 9, NY = 48, DX = 0.07, V = F.V, y0 = F.P.pelvis[1] - 0.5, y1 = F.P.neck[1] - 0.25, dy = (y1 - y0) / (NY - 1), Z = Array.from({length: NX}, () => new Float32Array(NY).fill(Infinity)), on = i => MESH.PJ[i] <= 2 && V[3*i+1] > y0 && V[3*i+1] < y1;
  for (let i = 0; i < MESH.count; i++) if (on(i)) { const c = Math.min(NX - 1, Math.round(Math.abs(V[3*i]) / DX)), r = Math.round((V[3*i+1] - y0) / dy); Z[c][r] = Math.min(Z[c][r], V[3*i+2]); }
  for (let c = 1; c < NX - 1; c++) for (let r = 0; r < NY; r++) if (Z[c][r] === Infinity && Z[c+1][r] < Infinity) Z[c][r] = Math.min(Z[c-1][r], Z[c+1][r]);   // 사이에 낀 빈 칸은 옆 칸의 것
  let G = Z.map(z => { const P = []; z.forEach((v, r) => { if (v < Infinity) { while (P.length > 1) { const a = P[P.length-2], b = P[P.length-1]; if ((b[1] - a[1]) * (r - b[0]) >= (v - b[1]) * (b[0] - a[0])) P.pop(); else break; } P.push([r, v]); } });   // 뒤쪽 볼록 껍질
    if (!P.length) return Array.from(z, () => ({z: Infinity, d: 0})); return Array.from(z, (v, r) => { let k = 0; while (k < P.length - 2 && r > P[k+1][0]) k++; const a = P[k], b = P[k+1] || a, h = b[0] > a[0] ? a[1] + (b[1] - a[1]) * Math.max(0, Math.min(1, (r - a[0]) / (b[0] - a[0]))) : a[1]; return {z: v, d: v < Infinity ? Math.max(0, v - h) : 0}; }); });
  let H = G.map(g => g.map(q => q.d)); for (let t = 0; t < 6; t++) H = H.map((h, c) => h.map((_, r) => { let s = 0, w = 0; for (const [i, j, k] of [[0, 0, 2], [1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1]]) { const p = H[Math.abs(Math.min(NX - 1, c + i))], x = p && p[Math.max(0, Math.min(NY - 1, r + j))]; s += k * x; w += k; } return s / w; }));
  const ease = (x, a, b) => { const t = Math.max(0, Math.min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); }, back = G.map(g => g.map(q => q.z)), D = new Float32Array(MESH.count);
  for (let i = 0; i < D.length; i++) if (on(i)) { const u = Math.min(NX - 1.001, Math.abs(V[3*i]) / DX), v = Math.min(NY - 1.001, (V[3*i+1] - y0) / dy), a = u | 0, b = v | 0, p = u - a, q = v - b, mix = A => (1-p) * ((1-q) * A[a][b] + q * A[a][b+1]) + p * ((1-q) * A[a+1][b] + q * A[a+1][b+1]), z = mix(back);
    if (z < 9) D[i] = mix(H) * (1 - ease(V[3*i+2] - z, 0.1, 0.5)) * (1 - ease(Math.abs(V[3*i]), 0.3, 0.58)); }
  const T = MESH.I, sum = new Float32Array(D.length), cnt = new Float32Array(D.length);   // 이웃끼리 고르게: 옆구리에서 갑자기 끊기면 잔주름이 짐
  for (let t = 0; t < 40; t++) { sum.fill(0); cnt.fill(0); for (let k = 0; k < T.length; k += 3) for (let j = 0; j < 3; j++) { const a = T[k + j], b = T[k + (j + 1) % 3]; sum[a] += D[b]; cnt[a]++; sum[b] += D[a]; cnt[b]++; } for (let i = 0; i < D.length; i++) if (cnt[i]) D[i] = (D[i] + sum[i] / cnt[i]) / 2; }
  return D;
}
const TRUNK_FULL = 60;   // 골반에서 가슴까지 이만큼(도) 말리면 다 메워짐
function formRest(T) {   // 이 자세에서 뼈로 옮기기 전의 살
  const R = mm(tr(T[1].R), T[3].R), a = Math.atan2(R[2][1], R[1][1]) * R2D, t = Math.max(0, Math.min(1, a / TRUNK_FULL)); if (t < 1e-3) return MESH.V;
  const D = FORM.hollow || (FORM.hollow = formHollow(FORM)), V = FORM.bent || (FORM.bent = new Float32Array(FORM.V.length)); V.set(FORM.V); for (let i = 0; i < D.length; i++) V[3*i+2] -= FILL * t * D[i]; return V;
}
const FILL = 0.9;
const boneNow = () => FORM ? {T: formT().T, off: [0, 0, 0]} : {T: boneT().T, off: S.P[0]};   // 지금 뼈 놓임과 뼈 자리에 더할 값 (손가락 셈)
const formHead = k => { const b = MESH.bones[k - 1], X = FORM.A0.T[k]; return b.bend ? b.head : add(mv(X.R, b.head), X.t); };   // 선 자세에서 뼈 머리의 자리
const formTail = k => { const b = MESH.bones[k - 1], X = FORM.A0.T[k]; return b.bend ? b.tail : add(mv(X.R, b.tail), X.t); };
// 살 고르기: 뼈가 끌고 온 살은 팔을 들거나 다리를 접은 관절 둘레에서 구겨지고 꺼짐. 넓게 편 면 위에 선 자세의 살결을 다시 얹어 폄 (muscle.js musMush와 같은 셈).
// 잘게 나누기 전의 굵은 점(MESH.soft.n개, 메시의 앞쪽)에서 옮길 몫을 셈하고, 모서리·면의 점에는 그 몫을 나눠 줌. 선 자세에서는 옮길 몫이 0
function softSmooth(X, its) {
  const {E, n} = MESH.soft, S_ = new Float32Array(3 * n), deg = MESH.soft.deg;
  for (let t = 0; t < its; t++) { S_.fill(0);
    for (let e = 0; e < E.length; e += 2) { const a = 3 * E[e], b = 3 * E[e+1]; S_[a] += X[b]; S_[a+1] += X[b+1]; S_[a+2] += X[b+2]; S_[b] += X[a]; S_[b+1] += X[a+1]; S_[b+2] += X[a+2]; }
    for (let i = 0; i < n; i++) { const d = deg[i] || 1; for (let k = 3 * i; k < 3 * i + 3; k++) X[k] = 0.5 * (X[k] + S_[k] / d); } }
  return X;
}
function softFrames(B) {   // 편 면(B)의 점마다 옆·위·바깥 세 방향
  const {Q, nb, n} = MESH.soft, N_ = new Float32Array(3 * n), F = new Float32Array(9 * n);
  for (let q = 0; q < Q.length; q += 4) { const [a, b, c, d] = [3*Q[q], 3*Q[q+1], 3*Q[q+2], 3*Q[q+3]], ux = B[c]-B[a], uy = B[c+1]-B[a+1], uz = B[c+2]-B[a+2], vx = B[d]-B[b], vy = B[d+1]-B[b+1], vz = B[d+2]-B[b+2], x = uy*vz-uz*vy, y = uz*vx-ux*vz, z = ux*vy-uy*vx;
    for (const p of [a, b, c, d]) { N_[p] += x; N_[p+1] += y; N_[p+2] += z; } }
  for (let i = 0; i < n; i++) { const p = 3 * i, q = 3 * nb[i], l = Math.hypot(N_[p], N_[p+1], N_[p+2]) || 1, nx = N_[p] / l, ny = N_[p+1] / l, nz = N_[p+2] / l;
    let tx = B[q] - B[p], ty = B[q+1] - B[p+1], tz = B[q+2] - B[p+2]; const dn = tx*nx + ty*ny + tz*nz; tx -= dn*nx; ty -= dn*ny; tz -= dn*nz; const tl = Math.hypot(tx, ty, tz) || 1; tx /= tl; ty /= tl; tz /= tl;
    F.set([tx, ty, tz, ny*tz - nz*ty, nz*tx - nx*tz, nx*ty - ny*tx, nx, ny, nz], 9 * i); }
  return F;
}
function softFold(V) {   // 팔꿈치·무릎은 접힌 만큼 덜 폄 (접힌 관이 둥글게 깎이지 않게). muscle.js musFoldW와 같은 값
  const {W, n} = MESH.soft, out = Float32Array.from(W);
  for (const [a, b, c] of [['shoulder', 'elbow', 'wrist'], ['hip', 'knee', 'ankle']]) for (const s of SIDES) {
    const ia = IDX[a + '.' + s], ib = IDX[b + '.' + s], A = S.P[ia], B = S.P[ib], C = S.P[IDX[c + '.' + s]], u = sub(B, A), v = sub(C, B), g = Math.acos(Math.max(-1, Math.min(1, dot(u, v) / (norm(u) * norm(v) || 1)))) * R2D, t = Math.max(0, Math.min(1, (g - 20) / 70)), f = t * t * (3 - 2 * t), r = 0.8 * Math.min(norm(u), norm(v)); if (!f) continue;
    for (let i = 0; i < n; i++) { if (MESH.PJ[i] !== ia && MESH.PJ[i] !== ib) continue; const q = Math.max(0, 1 - Math.hypot(V[3*i] - B[0], V[3*i+1] - B[1], V[3*i+2] - B[2]) / r); out[i] *= 1 - f * q * q * (3 - 2 * q); } }
  return out;
}
const CREASE = {shoulder: [1.15, 1.9, 0.75], wrist: [1.02, 1.3, 0.24]}, CREASE_ITS = 30;   // 관절마다 [펴기 시작하는 눌림, 다 펴는 눌림, 둘레의 반지름]
function softCrease(out, rest, D) {   // 팔을 들면 어깨와 목 사이의 살이, 손목을 젖히면 손등 쪽 살이 눌려 겹침: 결 길이가 줄어든 만큼 그 둘레를 이웃 평균으로 펴서 둥글게 이음
  const {E, n, deg} = MESH.soft, L0 = new Float32Array(n), L1 = new Float32Array(n), X = new Float32Array(3 * n); for (let i = 0; i < 3 * n; i++) X[i] = out[i] + D[i];
  for (let e = 0; e < E.length; e += 2) { const i = E[e], j = E[e+1], a = 3 * i, b = 3 * j, l0 = Math.hypot(rest[a] - rest[b], rest[a+1] - rest[b+1], rest[a+2] - rest[b+2]), l1 = Math.hypot(X[a] - X[b], X[a+1] - X[b+1], X[a+2] - X[b+2]); L0[i] += l0; L0[j] += l0; L1[i] += l1; L1[j] += l1; }
  const M = new Float32Array(3 * n), T_ = Object.entries(CREASE).flatMap(([j, c]) => SIDES.map(s => ({p: S.P[IDX[j + '.' + s]], c}))); let on = false;
  for (let i = 0; i < n; i++) for (const {p, c} of T_) { const r = Math.hypot(X[3*i] - p[0], X[3*i+1] - p[1], X[3*i+2] - p[2]) / c[2]; if (r >= 1) continue;
    const t = Math.max(0, Math.min(1, (L0[i] / (L1[i] || 1e-9) - c[0]) / (c[1] - c[0]))), w = t * t * (3 - 2 * t) * Math.min(1, 3 * (1 - r)); if (w > M[3*i]) { on = true; M[3*i] = w; } }
  if (!on) return; softSmooth(M, 4); const S_ = new Float32Array(3 * n), J = []; for (let i = 0; i < n; i++) if (M[3*i] > 1e-3) J.push(i);
  for (let t = 0; t < CREASE_ITS; t++) { S_.fill(0); for (let e = 0; e < E.length; e += 2) { const i = E[e], j = E[e+1]; if (!(M[3*i] > 1e-3) && !(M[3*j] > 1e-3)) continue; for (let k = 0; k < 3; k++) { S_[3*i+k] += X[3*j+k]; S_[3*j+k] += X[3*i+k]; } }
    for (const i of J) { const g = 0.5 * Math.min(1, 1.6 * M[3*i]); for (let k = 3 * i; k < 3 * i + 3; k++) X[k] += g * (S_[k] / deg[i] - X[k]); } }
  for (const i of J) for (let k = 3 * i; k < 3 * i + 3; k++) D[k] = X[k] - out[k];
}
function formSoft(out, rest) {   // out: 뼈로 옮긴 살 (제자리에서 고침), rest: 옮기기 전의 살
  const So = MESH.soft, n = So.n, B0 = softSmooth(rest.slice(0, 3 * n), So.its), F0 = softFrames(B0), B = softSmooth(out.slice(0, 3 * n), So.its), F = softFrames(B), W = softFold(out), D = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) { const p = 3 * i, q = 9 * i, x = rest[p] - B0[p], y = rest[p+1] - B0[p+1], z = rest[p+2] - B0[p+2], a = x*F0[q] + y*F0[q+1] + z*F0[q+2], b = x*F0[q+3] + y*F0[q+4] + z*F0[q+5], c = x*F0[q+6] + y*F0[q+7] + z*F0[q+8];
    for (let k = 0; k < 3; k++) D[p+k] = W[i] * (B[p+k] + a * F[q+k] + b * F[q+3+k] + c * F[q+6+k] - out[p+k]); }
  softCrease(out, rest, D);
  const add3 = (i, L, s) => { for (let k = 0; k < 3; k++) { let v = 0; for (const j of L) v += D[3*j+k]; out[3*i+k] += v * s; } }, {E, Q} = So;
  for (let i = 0; i < 3 * n; i++) out[i] += D[i]; for (let e = 0; e < E.length; e += 2) add3(n + e / 2, [E[e], E[e+1]], 0.5); for (let q = 0; q < Q.length; q += 4) add3(n + E.length / 2 + q / 4, [Q[q], Q[q+1], Q[q+2], Q[q+3]], 0.25);
}
