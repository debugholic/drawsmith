// ---------- 맞닿음: 살끼리 파고들지 않게 ----------
// 뼈로 옮기고 근육·살을 얹은 몸은 굽힌 마디 안쪽과 팔다리·몸통 사이에서 살이 서로를 뚫고 들어감 (팔이 몸에 묻히고, 모은 두 다리가 하나로 뭉침).
// (1) 접힘 면: 굽는 마디(팔꿈치·무릎)마다 두 뼈 사이를 반으로 가르는 면을 두고, 마디 위쪽 살과 아래쪽 살이 그 면을 넘지 못하게 함.
// (2) 팔다리 굵기: 팔다리 마디마다 뼈 둘레 굵기를 재 둠 (뼈를 따라·둘레로 칸을 나눔).
//   · 몸통 살이 팔다리와 겹치거나 팔다리를 덮으면, 그 살을 제가 붙은 자리(근육·살을 얹기 전, 뼈로만 옮긴 살갗) 쪽으로 팔다리를 다 지날 때까지 물림. 팔다리도 조금 눌림.
//     살은 붙은 자리로 눌려 들어가는 것이 맞음: 옆구리 살은 갈비 쪽으로, 뱃살은 배 쪽으로. 팔다리 뼈에서 바깥으로 밀면 뼈 건너편 살이 반대로 가서 찢어지고,
//     팔이 살 속에 다 묻힌 때(팔 둘레에 몸통 살이 하나도 안 걸림)를 알아채지 못함.
//     쉬는 자세보다 뼈대가 가까워진 자리만 봄: 선 자세에서 허벅지 위를 덮은 뱃살처럼 원래 겹쳐 있는 살은 그대로 둠.
//   · 팔다리끼리는 두 뼈 사이에 가르는 면을 두고 서로 그 면까지만 (모은 허벅지가 납작하게 맞닿음). 손·발·머리는 단단한 것으로 보고 옮기지 않음.
// 원래 붙어 있는 자리(겨드랑이·사타구니)는 살갗을 따라 잰 거리로도 가려 뺌: 팔다리 살에서 가까운 몸통 살은 밀지 않음.
// 숙인 배는 여기서 다루지 않음: 근육 층이 눌린 만큼 살을 두껍게 해서 밖으로 내보냄 (허리에 면을 두면 걸린 살이 판처럼 펴져 챙이 생김).
let CON = null, CONTACT = true;
const CON_NT = 12, CON_NP = 16, CON_T0 = -0.25, CON_T1 = 1.25;   // 굵기 칸: 뼈를 따라 12칸 (마디 앞뒤로 뼈 길이의 1/4씩 더), 둘레 16칸
const CON_END = 0.15;        // 칸 양 끝에서 이만큼에 걸쳐 미는 힘이 사라짐 (끝에서 턱이 지지 않게)
const CON_ROOT = 0.2;        // 몸통 살은 팔다리가 시작하는 자리에서 이만큼(뼈 길이의 몫) 지나야 온전히 밀림 (어깨·엉덩이 둘레 살은 뼈를 둘러싼 것이 제자리)
const CON_JOIN = 0.1;        // 마디가 이어지는 관절(팔꿈치·무릎·손목)에서는 힘을 줄이지 않고 이만큼(뼈 길이의 몫) 서로 넘겨 밂 (두 마디 사이에 안 밀린 살이 뿔처럼 남지 않게)
const CON_J0 = 0.12, CON_J1 = 0.45;   // 팔다리 살에서 살갗을 따라 이 거리 안의 몸통 살은 밀지 않고, 이 거리부터 온전히 밂
const CON_COVER = 1.5;       // 팔다리를 덮은 몸통 살이 팔다리 굵기의 이 배수보다 두꺼우면 밀지 않음 (1배까지는 온전히 밀고, 그 사이는 차츰 덜)
const CON_NEAR = 0.15;       // 붙은 자리가 쉬는 자세보다 팔다리 뼈에 이만큼 가까워지면 온전히 밂 (그보다 덜 가까워졌으면 그만큼 덜)
const CON_DEEP = 0.6;        // 붙은 자리까지 물러나도 겹치면 (자세가 뼈대째 파고든 것) 팔다리 굵기의 이 몫까지만 더 물림. 팔다리끼리도 굵기의 이 몫까지만 물러남
const CON_NSMOOTH = 8;       // 얹은 살이 없는 몸에서 살이 물러나는 방향(살갗의 안쪽)을 둘레와 고르는 횟수
const CON_SPREAD = 6;        // 밀린 자리 둘레로 번지는 고리 수
const CON_GAP = 0.004;       // 맞닿은 두 살 사이에 남기는 틈 (두 면이 한 자리에 겹쳐 얼룩지지 않게)
const CON_FOLD_MIN = 3;      // 마디가 이만큼(도)도 안 굽었으면 접힘 면을 보지 않음
const CON_DENT = 0.35;       // 몸통과 팔다리가 겹친 깊이 가운데 팔다리가 눌리는 몫 (나머지는 몸통이 밀려 들어감)
const CON_WAVE_J = 0.3;      // 굽는 마디에서 이만큼 안은 온전히, 두 배까지 차츰 덜 폄
const CON_WAVE = 0.02;       // 이만큼 넘게 밀린 자리는 살결까지 폄
const CON_EVEN = 30, CON_EVEN2 = 6, CON_EVEN0 = 1.5, CON_EVEN1 = 3.5;   // 살찐 몸은 팔이 옆구리·엉덩이 살에 깊이 묻혀, 점마다 크게 밀면 살이 구겨짐: 민 몫을 둘레와 고르는 횟수 (체지방 CON_EVEN0부터 늘어 CON_EVEN1에서 다)
const CON_SIDES = ['left', 'right'];
function conInit() {
  const n = MESH.count, PJ = MESH.PJ, C = {n, D: new Float32Array(3 * n), H: new Uint8Array(n), S: new Float32Array(3 * n), N: new Float32Array(3 * n), M: new Float32Array(n)};
  // 모서리 목록 (밀린 값을 둘레로 번지게 하고, 살갗을 따라 거리를 재는 데 씀)
  if (MUS) { C.E = MUS.E; C.deg = MUS.deg; } else { const seen = new Set(), L = [], I = MESH.I;
    for (let t = 0; t < I.length; t += 3) for (let k = 0; k < 3; k++) { const a = I[t + k], b = I[t + (k + 1) % 3], key = a < b ? a * n + b : b * n + a; if (!seen.has(key)) { seen.add(key); L.push(a, b); } }
    C.E = Uint32Array.from(L); C.deg = new Float32Array(n); for (const v of L) C.deg[v]++; }
  const {V: R, P: P0} = restEval(), E = C.E;
  // 팔다리 마디: 뼈(관절 둘), 그 살(관절에 딸린 정점), 종류
  const part = new Int16Array(n).fill(-1); C.segs = [];   // part: 정점이 딸린 팔다리 마디 번호, 몸통 -1, 머리·목 -2, 발 -3
  for (const sd of CON_SIDES) for (const [a, b, kind, limb] of [['shoulder', 'elbow', 'arm', 'A'], ['elbow', 'wrist', 'arm', 'A'], ['wrist', 'hand_tip', 'hand', 'A'], ['hip', 'knee', 'leg', 'L'], ['knee', 'ankle', 'leg', 'L']]) {
    const ja = IDX[a + '.' + sd], jb = IDX[b + '.' + sd]; if (ja === undefined || jb === undefined) continue;
    const own = []; for (let i = 0; i < n; i++) if (PJ[i] === ja) { own.push(i); part[i] = C.segs.length; }
    C.segs.push({a: ja, b: jb, kind, limb: limb + sd, own: Uint16Array.from(own), R: new Float32Array(CON_NT * CON_NP), G: new Float32Array(CON_NT * CON_NP), T: new Float32Array(CON_NT * CON_NP), F: null, rmax: 0, t0: 0, t1: 1, hit: 0, root: a === 'shoulder' || a === 'hip', cont: kind !== 'hand'}); }   // root: 몸통에서 나오는 첫 마디, cont: 끝에 다음 마디가 이어짐
  for (let i = 0; i < n; i++) if (part[i] < 0) { const nm = N[PJ[i]]; part[i] = /^(head|neck)/.test(nm) ? -2 : /^(ankle|toe|ball|heel)/.test(nm) ? -3 : -1; }
  // 팔·다리마다, 그 살에서 살갗을 따라 잰 거리 (CON_J1까지만 알면 됨)
  const EL = new Float32Array(E.length / 2); for (let e = 0; e < E.length; e += 2) { const a = 3 * E[e], b = 3 * E[e + 1]; EL[e / 2] = Math.hypot(R[a] - R[b], R[a+1] - R[b+1], R[a+2] - R[b+2]); }
  const GD = {};
  for (const lb of new Set(C.segs.map(g => g.limb))) { const d = GD[lb] = new Float32Array(n).fill(1e9); for (let i = 0; i < n; i++) if (part[i] >= 0 && C.segs[part[i]].limb === lb) d[i] = 0;
    for (let it = 0; it < 200; it++) { let ch = 0;
      for (let e = 0; e < E.length; e += 2) { const a = E[e], b = E[e + 1], l = EL[e / 2]; if (d[a] + l < d[b] && d[a] < CON_J1) { d[b] = d[a] + l; ch++; } else if (d[b] + l < d[a] && d[b] < CON_J1) { d[a] = d[b] + l; ch++; } }
      if (!ch) break; } }
  // 마디마다 밀어 넣을 수 있는 몸통 살(무게: 팔다리 살에서 먼 만큼)과, 그 마디를 누르는 단단한 살(머리·발)
  for (const g of C.segs) { const d = GD[g.limb], ti = [], tw = [], td = [], ri = [], F0 = conFrame(P0[g.a], P0[g.b]);
    for (let i = 0; i < n; i++) { if (part[i] === -1) { let w = Math.max(0, Math.min(1, (d[i] - CON_J0) / (CON_J1 - CON_J0))); w = w * w * (3 - 2 * w); if (w > 0) { ti.push(i); tw.push(w); td.push(conAxisDist(F0, R, i)); } }
      else if (part[i] < -1 && g.kind !== 'hand') ri.push(i); }
    g.ti = Uint16Array.from(ti); g.tw = Float32Array.from(tw); g.td = Float32Array.from(td); g.ri = Uint16Array.from(ri); }   // td: 쉬는 자세에서 그 살이 이 뼈에서 떨어진 거리
  // 서로 다른 팔·다리의 마디 짝 [밀리는 쪽, 미는 쪽]. 손은 밀리지 않음
  C.pairs = []; for (const A of C.segs) for (const B of C.segs) if (A.limb !== B.limb && A.kind !== 'hand') C.pairs.push([A, B]);
  // 접힘 면: [마디, 아래 뼈가 오는 관절, 위 뼈가 가는 관절, 아래쪽 살, 위쪽 살]
  const F = [];
  for (const sd of CON_SIDES) F.push(['elbow.' + sd, 'shoulder.' + sd, 'wrist.' + sd, ['shoulder.' + sd], ['elbow.' + sd, 'wrist.' + sd]], ['knee.' + sd, 'hip.' + sd, 'ankle.' + sd, ['hip.' + sd], ['knee.' + sd, 'ankle.' + sd]]);
  C.folds = [];
  for (const [j, a, b, lo, hi] of F) { if ([j, a, b].some(x => IDX[x] === undefined)) continue;
    const J = P0[IDX[j]], m = unit(add(unit(sub(J, P0[IDX[a]])), unit(sub(P0[IDX[b]], J)))), I = [], B = [], G = [];
    const los = new Set(lo.map(x => IDX[x])), his = new Set(hi.map(x => IDX[x]));
    for (let i = 0; i < n; i++) { const sg = his.has(PJ[i]) ? 1 : los.has(PJ[i]) ? -1 : 0; if (!sg) continue;
      I.push(i); G.push(sg); B.push(Math.min(0, sg * ((R[3*i] - J[0]) * m[0] + (R[3*i+1] - J[1]) * m[1] + (R[3*i+2] - J[2]) * m[2]))); }   // 쉬는 자세에서 이미 면 너머에 있던 살은 그 자리까지는 둠
    C.folds.push({j: IDX[j], a: IDX[a], b: IDX[b], I: Uint16Array.from(I), G: Int8Array.from(G), B: Float32Array.from(B)}); }
  return C;
}
// 쉬는 자세의 몸: 팔을 조금 벌린 뼈대(돌림 없음)로 살을 옮긴 것과 그때의 관절 자리. 맞닿음의 '원래 붙은 자리'와 근육 층의 '눌리기 전 넓이'가 이것을 기준으로 봄
function restEval() {
  if (MESH.restE) return MESH.restE; if (FORM) return MESH.restE = {V: FORM.V, P: FORM.S0.P.map(p => p.slice())};   // 다른 몸은 서 있는 모습이 쉬는 자세
  const kS = S, kP = pose, kR = MESH.rolled, far = (rot, j) => { pose = {rotations: rot}; S = solve(pose); return Math.abs(S.P[IDX[j]][0] - S.P[0][0]); }, rot = {};
  for (const sd of CON_SIDES) for (const [j, e, a] of [['shoulder.' + sd, 'elbow.' + sd, 45]]) {   // 다리는 그대로: 선 자세가 곧 쉬는 자세 (허벅지와 아랫배가 원래 겹친 만큼은 밀지 않음)
    if (IDX[j] === undefined || IDX[e] === undefined) continue;
    rot[j] = {abduct: a}; const d1 = far(rot, e); rot[j] = {abduct: -a}; if (far(rot, e) < d1) rot[j] = {abduct: a}; }
  pose = {rotations: rot}; S = solve(pose); const V = skin(new Float32Array(3 * MESH.count)), P = S.P.map(p => p.slice()); S = kS; pose = kP; MESH.rolled = kR;   // skin이 남긴 이번 자세의 돌림 목록도 되돌림
  return MESH.restE = {V, P};
}
function conFrame(A, B) {   // 뼈 축과 그 둘레의 두 방향
  const d = sub(B, A), L = norm(d) || 1, u = mul(d, 1 / L), e1 = unit(cross(u, Math.abs(u[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0]));
  return {A, L, u, e1, e2: cross(u, e1)};
}
function conAxisDist(F, V, i) {   // 정점에서 뼈(두 관절 사이 토막)까지의 거리
  const A = F.A, u = F.u, x = V[3*i] - A[0], y = V[3*i+1] - A[1], z = V[3*i+2] - A[2], h = Math.max(0, Math.min(F.L, x * u[0] + y * u[1] + z * u[2]));
  return Math.hypot(x - h * u[0], y - h * u[1], z - h * u[2]);
}
function conAt(g, V, i) {   // 정점이 이 마디의 어디에 있나: 뼈를 따른 자리 t, 둘레 각 p, 뼈에서 떨어진 거리 d와 그 방향 (칸 밖이면 null)
  const F = g.F, A = F.A, u = F.u, x = V[3*i] - A[0], y = V[3*i+1] - A[1], z = V[3*i+2] - A[2], h = x * u[0] + y * u[1] + z * u[2], t = h / F.L;
  if (t < CON_T0 || t > CON_T1) return null;
  const rx = x - h * u[0], ry = y - h * u[1], rz = z - h * u[2], d = Math.hypot(rx, ry, rz);
  return {t, d, rx, ry, rz, p: conAng(F, rx, ry, rz)};
}
const conAng = (F, x, y, z) => Math.atan2(x * F.e2[0] + y * F.e2[1] + z * F.e2[2], x * F.e1[0] + y * F.e1[1] + z * F.e1[2]);   // 뼈 둘레 방향의 각
const conBin = (t, p) => Math.min(CON_NT - 1, Math.max(0, Math.floor((t - CON_T0) / (CON_T1 - CON_T0) * CON_NT))) * CON_NP + Math.min(CON_NP - 1, Math.floor((p + Math.PI) / (2 * Math.PI) * CON_NP));
function conProfile(g, V) {   // 이 마디의 굵기를 칸마다 잼 (그 칸에 든 살 가운데 뼈에서 가장 먼 거리). 빈 칸은 이웃으로 메우고 한 번 고름. 살이 놓인 범위(t0~t1)도 적어 둠
  const R = g.R, T = g.T, NT = CON_NT, NP = CON_NP; R.fill(0); let t0 = 9, t1 = -9;
  for (const i of g.own) { const h = conAt(g, V, i); if (!h) continue; const k = conBin(h.t, h.p); if (h.d > R[k]) R[k] = h.d; if (h.t < t0) t0 = h.t; if (h.t > t1) t1 = h.t; }
  g.t0 = Math.max(CON_T0, t0); g.t1 = Math.min(CON_T1, t1);
  const nb = (X, t, p) => { let s = 0, c = 0; for (const [dt, dp] of [[0, 1], [0, -1], [1, 0], [-1, 0]]) { const tt = t + dt; if (tt < 0 || tt >= NT) continue; const v = X[tt * NP + (p + dp + NP) % NP]; if (v > 0) { s += v; c++; } } return c ? s / c : 0; };
  for (let it = 0; it < 4; it++) { T.set(R); let left = 0; for (let t = 0; t < NT; t++) for (let p = 0; p < NP; p++) if (!T[t * NP + p]) { const v = nb(T, t, p); if (v) R[t * NP + p] = v; else left++; } if (!left) break; }
  T.set(R); let mx = 0; for (let t = 0; t < NT; t++) for (let p = 0; p < NP; p++) { const k = t * NP + p; if (!T[k]) continue; const v = nb(T, t, p); R[k] = v ? 0.5 * T[k] + 0.5 * Math.max(T[k], v) : T[k]; if (R[k] > mx) mx = R[k]; }
  g.rmax = mx;
}
function conLook(X, t, p) {   // 칸 값을 그 자리에서 읽음 (칸 가운데 사이를 곧게 이음, 둘레는 한 바퀴 이어짐)
  const NT = CON_NT, NP = CON_NP, ft = Math.max(0, Math.min(NT - 1, (t - CON_T0) / (CON_T1 - CON_T0) * NT - 0.5)), fp = (p + Math.PI) / (2 * Math.PI) * NP - 0.5 + NP;
  const t0 = Math.floor(ft), t1 = Math.min(NT - 1, t0 + 1), wt = ft - t0, p0 = Math.floor(fp), wp = fp - p0, a = p0 % NP, b = (p0 + 1) % NP;
  return (1 - wt) * ((1 - wp) * X[t0 * NP + a] + wp * X[t0 * NP + b]) + wt * ((1 - wp) * X[t1 * NP + a] + wp * X[t1 * NP + b]);
}
function conNormals(C, V) {   // 살갗이 바라보는 쪽 (둘레와 고른 것. 길이는 맞추지 않음)
  const N = C.N, A = C.S, I = MESH.I, E = C.E, n = C.n; N.fill(0);
  for (let t = 0; t < I.length; t += 3) { const a = 3 * I[t], b = 3 * I[t+1], c = 3 * I[t+2];
    const ux = V[b] - V[a], uy = V[b+1] - V[a+1], uz = V[b+2] - V[a+2], vx = V[c] - V[a], vy = V[c+1] - V[a+1], vz = V[c+2] - V[a+2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    N[a] += nx; N[a+1] += ny; N[a+2] += nz; N[b] += nx; N[b+1] += ny; N[b+2] += nz; N[c] += nx; N[c+1] += ny; N[c+2] += nz; }
  for (let it = 0; it < CON_NSMOOTH; it++) { A.set(N);
    for (let e = 0; e < E.length; e += 2) { const a = 3 * E[e], b = 3 * E[e + 1]; A[a] += N[b]; A[a+1] += N[b+1]; A[a+2] += N[b+2]; A[b] += N[a]; A[b+1] += N[a+1]; A[b+2] += N[a+2]; }
    for (let k = 0; k < 3 * n; k += 3) { const l = Math.hypot(A[k], A[k+1], A[k+2]) || 1; N[k] = A[k] / l; N[k+1] = A[k+1] / l; N[k+2] = A[k+2] / l; } }
  return N;
}
function conSpread(C, V) {   // 밀린 값(D)을 둘레 살로 번지게 한 뒤 더함: 밀린 자리(H)는 그대로 두고 나머지는 이웃 평균
  const D = C.D, H = C.H, E = C.E, deg = C.deg, A = C.S, n = C.n;
  for (let it = 0; it < CON_SPREAD; it++) { A.fill(0);
    for (let e = 0; e < E.length; e += 2) { const a = 3 * E[e], b = 3 * E[e + 1]; A[a] += D[b]; A[a+1] += D[b+1]; A[a+2] += D[b+2]; A[b] += D[a]; A[b+1] += D[a+1]; A[b+2] += D[a+2]; }
    for (let i = 0; i < n; i++) { if (H[i]) continue; const d = deg[i] || 1; D[3*i] = A[3*i] / d; D[3*i+1] = A[3*i+1] / d; D[3*i+2] = A[3*i+2] / d; } }
  for (let k = 0; k < 3 * n; k++) V[k] += D[k];
}
function conEven(C, V, VI, its) {   // 맞닿음이 옮긴 몫(V - VI)을 이웃과 고르게 한 뒤 다시 얹음: 넓게 눌린 자국만 남고 구김은 사라짐. 손·발·머리는 옮기지 않으므로 0으로 붙듦
  const n = C.n, E = C.E, deg = C.deg, D = C.D, A = C.S; if (!C.hold) { C.hold = new Uint8Array(n); for (let i = 0; i < n; i++) if (/^(head|neck|wrist|ankle|toe|ball|heel|hand)/.test(N[MESH.PJ[i]])) C.hold[i] = 1; }
  for (let k = 0; k < 3 * n; k++) D[k] = V[k] - VI[k];
  for (let it = 0; it < its; it++) { A.fill(0);
    for (let e = 0; e < E.length; e += 2) { const a = 3 * E[e], b = 3 * E[e + 1]; A[a] += D[b]; A[a+1] += D[b+1]; A[a+2] += D[b+2]; A[b] += D[a]; A[b+1] += D[a+1]; A[b+2] += D[a+2]; }
    for (let i = 0; i < n; i++) { if (C.hold[i]) continue; const d = deg[i] || 1; for (let c = 0; c < 3; c++) { const k = 3 * i + c; D[k] += 0.5 * (A[k] / d - D[k]); } } }
  for (let k = 0; k < 3 * n; k++) V[k] = VI[k] + D[k];
  // 크게 옮긴 자리의 살결도 폄: 폈다가 되밀어 (굵기는 그대로) 팔꿈치 안쪽처럼 좁게 눌린 물결만 없앰
  const W = C.M; for (let i = 0; i < n; i++) W[i] = C.hold[i] ? 0 : Math.min(1, Math.hypot(D[3*i], D[3*i+1], D[3*i+2]) / CON_WAVE);
  for (const f of C.folds) { const J = S.P[f.j], m = unit(add(unit(sub(J, S.P[f.a])), unit(sub(S.P[f.b], J)))), I = f.I;   // 굽는 마디 둘레는 맞닿지 않아도: 두꺼운 살이 촘촘히 눌린 줄 위에 얹혀 물결이 섬
    for (let k = 0; k < I.length; k++) { const i = I[k]; if (C.hold[i]) continue; const h = Math.abs((V[3*i] - J[0]) * m[0] + (V[3*i+1] - J[1]) * m[1] + (V[3*i+2] - J[2]) * m[2]), w = Math.max(0, Math.min(1, 2 - h / CON_WAVE_J)); if (w > W[i]) W[i] = w; } }
  for (let it = 0; it < 2 * its; it++) { const g = it % 2 ? -0.52 : 0.5; A.fill(0);
    for (let e = 0; e < E.length; e += 2) { const a = 3 * E[e], b = 3 * E[e + 1]; A[a] += V[b]; A[a+1] += V[b+1]; A[a+2] += V[b+2]; A[b] += V[a]; A[b+1] += V[a+1]; A[b+2] += V[a+2]; }
    for (let i = 0; i < n; i++) { const w = g * W[i]; if (!w) continue; const d = deg[i] || 1; for (let c = 0; c < 3; c++) { const k = 3 * i + c; V[k] += w * (A[k] / d - V[k]); } } }
}
// 살찐 몸은 옆구리·엉덩이가 넓어져, 마른 몸에 맞춘 팔 자세 그대로면 손이 살 속에 묻힘 → 묻힌 만큼 어깨에서 팔을 바깥으로 벌린 뼈대를 돌려줌 (없으면 null).
// 화면의 살에만 씀: 저장하는 자세 값과 손잡이는 그대로. V: 근육·살까지 얹은 몸 (맞닿음 전)
const OUT_F0 = 1.8, OUT_F1 = 3, OUT_MAX = 24, OUT_SKIP = 0.75, OUT_BAND = 0.1, OUT_IN = 0.85;   // 체지방 OUT_F0부터 OUT_F1까지 차츰. 가장 많이 벌리는 각(도). 이보다 깊이 든 손은 배 위에 얹은 것 등으로 보고 둠. 견주는 띠의 반 높이. 팔 굵기 가운데 살 밖에 두는 몫
function armsOut(V) {
  if (!CONTACT || !MESH || !MUS) return null; let f = Math.max(0, Math.min(1, (FAT - OUT_F0) / (OUT_F1 - OUT_F0))); if (!f) return null; f = f * f * (3 - 2 * f);
  const C = CON || (CON = conInit()), P = S.P.slice(), W = S.W.slice(); let any = false;
  for (const sd of CON_SIDES) { const js = IDX['shoulder.' + sd], jo = IDX['shoulder.' + (sd === 'left' ? 'right' : 'left')]; if (js === undefined || jo === undefined) continue;
    const sh = S.P[js], lat = unit(sub(sh, S.P[jo])), segs = C.segs.filter(g => g.limb === 'A' + sd); let th = 0, at = null;
    for (const g of segs) { const A = S.P[g.a], F = conFrame(A, S.P[g.b]), T = C.segs.filter(q => q.kind === 'leg'); let r = 0; for (const i of g.own) r += conAxisDist(F, V, i); r = g.own.length ? r / g.own.length : 0;
      for (const t of g.kind === 'hand' ? [0.15, 0.5] : g.root ? [0.8, 1] : [0.35, 0.7, 1]) { const q = add(A, mul(F.u, t * F.L)), d = sub(q, sh), out = dot(d, lat), down = Math.sqrt(Math.max(1e-6, dot(d, d) - out * out)); if (down < 0.4) continue;
        const u = unit(reject(d, lat)), w = cross(lat, u); let E = -1e9;   // u: 팔이 내려가는 쪽, w: 앞뒤
        const see = i => { const x = V[3*i] - q[0], y = V[3*i+1] - q[1], z = V[3*i+2] - q[2]; if (Math.abs(x * u[0] + y * u[1] + z * u[2]) > OUT_BAND || Math.abs(x * w[0] + y * w[1] + z * w[2]) > r) return; const e = x * lat[0] + y * lat[1] + z * lat[2]; if (e > E) E = e; };
        for (const i of g.ti) see(i); for (const q2 of T) for (const i of q2.own) see(i);
        const need = E + OUT_IN * r; if (need <= 0 || need > OUT_SKIP) continue; const a = Math.atan2(need, down) * R2D; if (a > th) { th = a; at = d; } } }
    if (!(th > 0.2)) continue; any = true; const R = axisAngle(unit(cross(at, lat)), f * Math.min(OUT_MAX, th)), has = new Set([js]);
    for (let i = js; i < P.length; i++) { if (i !== js && !has.has(PAR[i])) continue; has.add(i); W[i] = mm(R, S.W[i]); if (i !== js) P[i] = add(sh, mv(R, sub(S.P[i], sh))); } }
  return any ? {...S, P, W} : null;
}
function contact(V, B) {   // 살찐 몸은 넓게 한 번 민 뒤, 남은 겹침(살에 묻힌 손 등)을 한 번 더 좁게 밂
  const f = CONTACT && MESH && MUS ? Math.max(0, Math.min(1, (FAT - CON_EVEN0) / (CON_EVEN1 - CON_EVEN0))) : 0; if (!B) B = V;
  conPass(V, B, Math.round(CON_EVEN * f)); if (f > 0) conPass(V, B, Math.round(CON_EVEN2 * f)); return V;
}
function conPass(V, B, even) {   // V: 근육·살까지 얹은 몸 (제자리에서 고침), B: 뼈로만 옮긴 몸 (없으면 V와 같다고 봄)
  if (!CONTACT || !MESH) return V; const C = CON || (CON = conInit()), D = C.D, H = C.H, M = C.M; let hit = 0;
  const VI = even ? (C.VI || (C.VI = new Float32Array(3 * C.n))) : null; if (even) VI.set(V);
  // 1. 접힘 면
  D.fill(0); H.fill(0);
  for (const f of C.folds) { const J = S.P[f.j], ap = unit(sub(J, S.P[f.a])), ac = unit(sub(S.P[f.b], J)), c = dot(ap, ac);
    if (c > Math.cos(CON_FOLD_MIN / R2D) || c < -0.9) continue; const m = unit(add(ap, ac)), I = f.I, G = f.G, B = f.B;
    for (let k = 0; k < I.length; k++) { const i = I[k], sg = G[k], h = (V[3*i] - J[0]) * m[0] + (V[3*i+1] - J[1]) * m[1] + (V[3*i+2] - J[2]) * m[2], v = B[k] - sg * h;
      if (v <= 0) continue;   // 제 쪽에 있음
      const up = sg * (v + CON_GAP); D[3*i] += up * m[0]; D[3*i+1] += up * m[1]; D[3*i+2] += up * m[2]; H[i] = 1; hit++; } }
  if (hit) conSpread(C, V);
  // 2. 팔다리 굵기: 먼저 모든 마디의 굵기를 같은 몸에서 잼
  for (const g of C.segs) { g.F = conFrame(S.P[g.a], S.P[g.b]); conProfile(g, V); g.G.fill(0); g.hit = 0; }
  D.fill(0); H.fill(0); M.fill(0); hit = 0;
  const put = (i, x, y, z, m) => { if (m > M[i]) { M[i] = m; D[3*i] = x; D[3*i+1] = y; D[3*i+2] = z; H[i] = 1; hit++; } };   // 한 살을 여러 마디가 밀면 가장 크게 미는 것만
  // 2a. 몸통 살: 팔다리와 겹치거나 팔다리를 덮었으면 붙은 자리 쪽으로, 팔다리를 다 지날 때까지
  const NV = conNormals(C, V); if (!B) B = V;
  for (const g of C.segs) { const ti = g.ti, tw = g.tw, td = g.td, F = g.F, A = F.A, u = F.u, rm = g.rmax, ta = g.root ? Math.max(0, g.t0) : g.t0 - CON_JOIN, tb = g.cont ? g.t1 + CON_JOIN : g.t1, dent = g.kind === 'hand' ? 0 : CON_DENT; if (!(rm > 0)) continue;
    for (let k = 0; k < ti.length; k++) { const i = ti[k]; let w = (td[k] - conAxisDist(F, B, i)) / CON_NEAR; if (w <= 0) continue; w = Math.min(1, w); w = w * w * (3 - 2 * w);
      const x = V[3*i] - A[0], y = V[3*i+1] - A[1], z = V[3*i+2] - A[2], hh = x * u[0] + y * u[1] + z * u[2], t = hh / F.L; if (t <= ta || t >= tb) continue;
      const rx = x - hh * u[0], ry = y - hh * u[1], rz = z - hh * u[2], r2 = rx * rx + ry * ry + rz * rz;
      let dx = B[3*i] - V[3*i], dy = B[3*i+1] - V[3*i+1], dz = B[3*i+2] - V[3*i+2], len = Math.hypot(dx, dy, dz);
      if (len < 1e-4) { dx = -NV[3*i]; dy = -NV[3*i+1]; dz = -NV[3*i+2]; len = 0; } else { dx /= len; dy /= len; dz /= len; }
      const du = dx * u[0] + dy * u[1] + dz * u[2]; dx -= du * u[0]; dy -= du * u[1]; dz -= du * u[2];
      const c = Math.hypot(dx, dy, dz); if (c < 0.3) continue; dx /= c; dy /= c; dz /= c; len *= c;   // 물러나는 방향이 뼈와 나란하면 (마디 끝을 덮은 살) 보지 않음
      if (r2 > (rm + len) * (rm + len)) continue;
      const rd = rx * dx + ry * dy + rz * dz; let Rr = rm, s = 0, p = 0, cov = 0;
      for (let it = 0; it < 3; it++) { const q = rd * rd - (r2 - Rr * Rr); if (q <= 0) { s = 0; break; } const sq = Math.sqrt(q); s = sq - rd; cov = -rd - sq; if (s <= 0 || cov >= len) { s = 0; break; }   // s: 팔다리를 지나 나가는 자리. 붙은 자리에 닿기 전에 팔다리를 만나야 함 (살 속에 든 팔다리)
        p = conAng(F, rx + s * dx, ry + s * dy, rz + s * dz); if (it < 2) Rr = conLook(g.R, t, p); }
      if (s <= 0) continue; const f = tw[k] * w * Math.min(1, g.root ? (t - ta) / CON_ROOT : 1, g.cont ? 1 : (tb - t) / CON_END, (CON_COVER * Rr - cov) / (0.5 * Rr)); if (f <= 0) continue;   // cov: 팔다리를 덮은 살의 두께. 너무 깊이 묻혔으면 (자세가 뼈대째 파고든 것) 풀지 않음: 살을 다 걷어 내면 몸에 골짜기가 파임
      const dn = dent * Math.min(s, Rr), mv = Math.min(s - dn + CON_GAP, len + CON_DEEP * Rr) * f; put(i, mv * dx, mv * dy, mv * dz, mv);
      if (dn > 0) { const q = conBin(t, p); if (dn * f > g.G[q]) g.G[q] = dn * f; g.hit++; } } }
  // 2b. 머리·발이 팔다리 속에 들었으면 그 팔다리가 눌림
  for (const g of C.segs) { const ri = g.ri, F = g.F, A = F.A, u = F.u, r2m = g.rmax * g.rmax;
    for (let k = 0; k < ri.length; k++) { const i = ri[k], x = V[3*i] - A[0], y = V[3*i+1] - A[1], z = V[3*i+2] - A[2], hh = x * u[0] + y * u[1] + z * u[2], t = hh / F.L;
      if (t <= g.t0 || t >= g.t1) continue; const rx = x - hh * u[0], ry = y - hh * u[1], rz = z - hh * u[2], d2 = rx * rx + ry * ry + rz * rz; if (d2 >= r2m) continue;
      const p = conAng(F, rx, ry, rz), pen = (conLook(g.R, t, p) - Math.sqrt(d2)) * Math.min(1, (t - g.t0) / CON_END, (g.t1 - t) / CON_END); if (pen <= 0) continue;
      const q = conBin(t, p); if (pen > g.G[q]) g.G[q] = pen; g.hit++; } }
  // 2c. 팔다리끼리: 두 뼈에서 가장 가까운 두 점 사이에 가르는 면을 두고, 그 면을 넘은 살을 면까지 (서로 절반씩 물러남. 손은 물러나지 않음)
  for (const [A, B] of C.pairs) { const FA = A.F, FB = B.F, ma = add(FA.A, mul(FA.u, 0.5 * FA.L)), mb = add(FB.A, mul(FB.u, 0.5 * FB.L));
    if (norm(sub(ma, mb)) - 0.75 * (FA.L + FB.L) > A.rmax + B.rmax || !(A.rmax > 0) || !(B.rmax > 0)) continue;
    const ua = FA.u, ub = FB.u, PA = FA.A, PB = FB.A, share = B.kind === 'hand' ? 1 : 0.5, lim = A.rmax + B.rmax;
    for (const i of A.own) { const vx = V[3*i], vy = V[3*i+1], vz = V[3*i+2];
      const hb = (vx - PB[0]) * ub[0] + (vy - PB[1]) * ub[1] + (vz - PB[2]) * ub[2], tb = hb / FB.L; if (tb <= B.t0 || tb >= B.t1) continue;
      const cb = Math.max(0, Math.min(FB.L, hb)), bx = PB[0] + cb * ub[0], by = PB[1] + cb * ub[1], bz = PB[2] + cb * ub[2];
      const ha = (vx - PA[0]) * ua[0] + (vy - PA[1]) * ua[1] + (vz - PA[2]) * ua[2], ca = Math.max(0, Math.min(FA.L, ha)), ax = PA[0] + ca * ua[0], ay = PA[1] + ca * ua[1], az = PA[2] + ca * ua[2];
      let nx = bx - ax, ny = by - ay, nz = bz - az; const dist = Math.hypot(nx, ny, nz); if (dist < 1e-4 || dist >= lim) continue; nx /= dist; ny /= dist; nz /= dist;
      const na = nx * ua[0] + ny * ua[1] + nz * ua[2], nb = nx * ub[0] + ny * ub[1] + nz * ub[2];
      const rA = conLook(A.R, ha / FA.L, conAng(FA, nx - na * ua[0], ny - na * ua[1], nz - na * ua[2])), rB = conLook(B.R, tb, conAng(FB, nb * ub[0] - nx, nb * ub[1] - ny, nb * ub[2] - nz));
      const ov = rA + rB - dist; if (ov <= 0) continue;
      const h = (vx - ax) * nx + (vy - ay) * ny + (vz - az) * nz, over = h - (rA - share * ov - 0.5 * CON_GAP); if (over <= 0) continue;
      // 미는 쪽 팔다리의 너비 안에 든 살만 (굵은 다리에 가는 팔이 닿았을 때 다리가 넓게 납작해지지 않게)
      let mx = ub[1] * nz - ub[2] * ny, my = ub[2] * nx - ub[0] * nz, mz = ub[0] * ny - ub[1] * nx; const ml = Math.hypot(mx, my, mz); if (ml < 1e-6) continue; mx /= ml; my /= ml; mz /= ml;
      const q = Math.abs((vx - bx) * mx + (vy - by) * my + (vz - bz) * mz), rs = Math.max(conLook(B.R, tb, conAng(FB, mx, my, mz)), conLook(B.R, tb, conAng(FB, -mx, -my, -mz))) || 1e-6;
      const f = Math.max(0, Math.min(1, (1.3 * rs - q) / (0.3 * rs))) * Math.min(1, (tb - B.t0) / CON_END, (B.t1 - tb) / CON_END); if (f <= 0) continue;
      const mv = Math.min(over, CON_DEEP * Math.min(rA, rB)) * f * Math.max(0, Math.min(1, dist / (CON_DEEP * rA) - 0.5)); if (mv > 0) put(i, -mv * nx, -mv * ny, -mv * nz, mv); } }   // 뼈대째 깊이 겹친 자세는 다 풀지 않음: 굵기의 CON_DEEP까지만 물리고, 두 뼈가 거의 겹쳤으면 (가르는 면의 방향이 흔들림) 밀지 않음
  if (hit) conSpread(C, V);
  // 3. 눌린 팔다리: 칸마다 눌린 깊이를 이웃 칸으로 조금 번지게 한 뒤 그 마디의 살을 뼈 쪽으로
  for (const g of C.segs) { if (!g.hit) continue; const G = g.G, T = g.T, NT = CON_NT, NP = CON_NP; T.set(G);
    for (let t = 0; t < NT; t++) for (let p = 0; p < NP; p++) { let s = 0, c = 0; for (const [dt, dp] of [[0, 1], [0, -1], [1, 0], [-1, 0]]) { const tt = t + dt; if (tt < 0 || tt >= NT) continue; s += T[tt * NP + (p + dp + NP) % NP]; c++; } G[t * NP + p] = Math.max(T[t * NP + p], 0.5 * T[t * NP + p] + 0.5 * s / c); }
    for (const i of g.own) { const h = conAt(g, V, i); if (!h) continue; const dn = Math.min(conLook(G, h.t, h.p), 0.6 * h.d); if (dn <= 0) continue; const s = dn / (h.d || 1e-6); V[3*i] -= s * h.rx; V[3*i+1] -= s * h.ry; V[3*i+2] -= s * h.rz; } }
  if (even) conEven(C, V, VI, even);
  return V;
}
