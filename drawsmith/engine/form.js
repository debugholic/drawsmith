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
function formData(m) {   // form_*.json → 격자
  return {...m, cells: m.cells.map(c => { const q = b64(c.V, Int16Array), V = new Float32Array(q.length); for (let i = 0; i < q.length; i++) V[i] = q[i] * c.q; return {...c, V}; })};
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
  return {T, TS, T0, TS0, AL, abs: A};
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
