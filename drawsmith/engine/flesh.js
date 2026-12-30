// ---------- 살의 부피 ----------
// 관절을 움직였을 때 살이 부피를 지키며 밀리고 이어지는 모양. 몸속을 칸으로 채워 미리 푼 자세(flesh.json)들을 지금 관절의 방향에 맞춰 섞음.
// 팔을 든 어깨와 위팔의 둘레, 겨드랑이의 앞뒤 근육 줄기, 접힌 무릎과 팔꿈치에서 옆으로 퍼지는 살, 굽힌 무릎 위로 차오르는 허벅지.
// 푼 자세마다: q 관절의 방향, D 엔진의 살에서 옮길 만큼(점마다 뼈가 돈 만큼 되돌려 잰 것). 선 자세의 몸은 바뀌지 않음.
// 살갗의 자리(slide): 살은 그대로 두고 살갗만 그 면을 따라 미끄러짐. 팔을 들면 겨드랑이의 몇 cm 안에 몰리던 늘어남을 가슴·등·옆구리의 살갗과 나눔.
//   옮긴 거리를 섞으면 푼 자세 사이에서 금이 가므로, 둘레를 원판에 펼친 자리(uv)를 섞고 지금 겉모양의 그 자리에 얹음: 점은 언제나 겉모양 위에 있음.
// 자료: {n, groups: [{kind: arm·elbow·leg·trunk, side, rest, near: [쉬는 몫의 시작, 끝], I, S: [{q, m(D의 크기)}], D, slide: {U 점, T 세모, uv, m, P 푼 자세마다 원판에서 옮긴 만큼}}]}
let FLESH = null, FLESH_ON = true;
const fleshSpan = {arm: 1, elbow: 90, leg: 1, trunk: 45};
function fleshAt(kind, s) {   // 관절의 방향을 수로: 팔은 가슴에서 본 위팔의 방향, 팔꿈치는 굽힌 각, 다리는 골반에서 본 허벅지의 방향과 무릎의 각, 몸통은 허리와 가슴이 돈 만큼
  const P = n => S.P[IDX[n + '.' + s]], bent = (a, b, c) => Math.acos(Math.max(-1, Math.min(1, dot(unit(sub(P(b), P(a))), unit(sub(P(c), P(b))))))) * R2D;
  if (kind === 'arm') return mv(tr(S.W[IDX.chest]), unit(sub(P('elbow'), P('shoulder'))));
  if (kind === 'elbow') return [bent('shoulder', 'elbow', 'wrist') / fleshSpan.elbow];
  if (kind === 'leg') return [...mv(tr(S.W[IDX.pelvis]), unit(sub(P('knee'), P('hip')))), bent('hip', 'knee', 'ankle') / 75];
  const R = mm(tr(S.W[IDX.pelvis]), S.W[IDX.chest]), a = Math.acos(Math.max(-1, Math.min(1, (R[0][0] + R[1][1] + R[2][2] - 1) / 2))), v = [R[2][1] - R[1][2], R[0][2] - R[2][0], R[1][0] - R[0][1]], k = Math.sin(a) > 1e-6 ? a / (2 * Math.sin(a)) * R2D / fleshSpan.trunk : 0; return mul(v, k);
}
const fleshGap = (a, b) => { let d = 0; for (let k = 0; k < a.length; k++) d += (a[k] - b[k]) ** 2; return Math.sqrt(d); };
function fleshSolve(A) {   // 작은 정사각 행렬 뒤집기
  const n = A.length, M = A.map((r, i) => [...r, ...r.map((_, j) => i === j ? 1 : 0)]);
  for (let c = 0; c < n; c++) { let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r; [M[c], M[p]] = [M[p], M[c]]; const d = M[c][c]; for (let j = 0; j < 2 * n; j++) M[c][j] /= d;
    for (let r = 0; r < n; r++) if (r !== c && M[r][c]) { const f = M[r][c]; for (let j = c; j < 2 * n; j++) M[r][j] -= f * M[c][j]; } }
  return M.map(r => r.slice(n));
}
function fleshLoad(m) {
  FLESH = !m ? null : {n: m.n, groups: m.groups.map(g => { const Q = [g.rest, ...g.S.map(s => s.q)], n = Q.length, A = Q.map((a, i) => [...Q.map(b => fleshGap(a, b)), 1]); A.push([...Array(n).fill(1), 0]);   // 방향 사이의 거리로 잇는 보간: 푼 자세에서는 그 자세가 그대로, 몫의 합은 1
    const I = b64(g.I, Uint32Array), D = b64(g.D, Int16Array); return {...g, Q, inv: fleshSolve(A), I, slide: g.slide ? slideLoad(g.slide, g.S.length) : null, D: g.S.map((s, k) => D.subarray(3 * k * I.length, 3 * (k + 1) * I.length)), iron: (g.iron || []).map(o => ({...o, I: b64(o.I, Uint32Array), W: b64(o.W, Uint8Array)}))}; })};
}
function fleshWeights(g) {   // 푼 자세마다의 몫
  const q = fleshAt(g.kind, g.side), n = g.Q.length, r = [...g.Q.map(b => fleshGap(q, b)), 1], near = ease3((r[0] - g.near[0]) / (g.near[1] - g.near[0])); if (near <= 0) return null;
  let w = g.S.map((_, k) => { let s = 0; for (let j = 0; j <= n; j++) s += g.inv[k + 1][j] * r[j]; return s; }), a = w.reduce((s, v) => s + Math.abs(v), 0); if (a > 1.3) w = w.map(v => v * 1.3 / a);   // 푼 자세들 바깥에서 지나치지 않게
  return w.map(v => v * near);
}
function slideLoad(o, ns) {   // 원판을 칸으로 나눠 자리마다 어느 세모인지 빨리 찾게
  const U = b64(o.U, Uint32Array), T = b64(o.T, Uint16Array), uv = b64(o.uv, Float32Array), P = b64(o.P, Int16Array), n = 72, C = Array.from({length: n * n}, () => []), at = v => Math.max(0, Math.min(n - 1, Math.floor((v + 1) / 2 * n)));
  for (let t = 0; t < T.length; t += 3) { const x = [0, 1, 2].map(k => uv[2*T[t+k]]), y = [0, 1, 2].map(k => uv[2*T[t+k]+1]); for (let a = at(Math.min(...x)); a <= at(Math.max(...x)); a++) for (let b = at(Math.min(...y)); b <= at(Math.max(...y)); b++) C[a * n + b].push(t); }
  return {U, T, uv, m: o.m, P: Array.from({length: ns}, (_, k) => P.subarray(2 * k * U.length, 2 * (k + 1) * U.length)), n, at, C: C.map(c => Uint32Array.from(c)), X: new Float32Array(3 * U.length), N: new Float32Array(3 * U.length)};
}
function slideSkin(s, w, X) {
  const {U, T, uv, X: Y, N: M} = s, n = U.length; for (let i = 0; i < n; i++) { const j = 3 * U[i]; Y[3*i] = X[j]; Y[3*i+1] = X[j+1]; Y[3*i+2] = X[j+2]; } M.fill(0);
  for (let t = 0; t < T.length; t += 3) { const a = 3*T[t], b = 3*T[t+1], c = 3*T[t+2], ux = Y[b]-Y[a], uy = Y[b+1]-Y[a+1], uz = Y[b+2]-Y[a+2], vx = Y[c]-Y[a], vy = Y[c+1]-Y[a+1], vz = Y[c+2]-Y[a+2], p = uy*vz-uz*vy, q = uz*vx-ux*vz, r = ux*vy-uy*vx; for (const k of [a, b, c]) { M[k] += p; M[k+1] += q; M[k+2] += r; } }
  for (let i = 0; i < n; i++) { const l = Math.hypot(M[3*i], M[3*i+1], M[3*i+2]) || 1; M[3*i] /= l; M[3*i+1] /= l; M[3*i+2] /= l; }
  for (let i = 0; i < n; i++) { let du = 0, dv = 0; for (let k = 0; k < w.length; k++) if (w[k]) { du += w[k] * s.P[k][2*i]; dv += w[k] * s.P[k][2*i+1]; } du *= s.m; dv *= s.m; if (Math.abs(du) + Math.abs(dv) < 1e-7) continue;
    let u = uv[2*i] + du, v = uv[2*i+1] + dv; const l = Math.hypot(u, v); if (l > 1) { u /= l; v /= l; }
    let best = -1e9, bt = -1, b1 = 0, b2 = 0; for (const t of s.C[s.at(u) * s.n + s.at(v)]) { const a = 2*T[t], b = 2*T[t+1], c = 2*T[t+2], ax = uv[a], ay = uv[a+1], ex = uv[b]-ax, ey = uv[b+1]-ay, fx = uv[c]-ax, fy = uv[c+1]-ay, d = ex*fy-ey*fx; if (!d) continue; const px = u-ax, py = v-ay, w1 = (px*fy-py*fx)/d, w2 = (ex*py-ey*px)/d, m = Math.min(w1, w2, 1-w1-w2); if (m > best) { best = m; bt = t; b1 = w1; b2 = w2; if (m >= 0) break; } }
    if (bt < 0) continue; b1 = Math.max(0, b1); b2 = Math.max(0, b2); let b0 = Math.max(0, 1 - b1 - b2); const e = b0 + b1 + b2, W = [b0 / e, b1 / e, b2 / e], V = [3*T[bt], 3*T[bt+1], 3*T[bt+2]]; let x = 0, y = 0, z = 0, qx = 0, qy = 0, qz = 0;
    for (let k = 0; k < 3; k++) { x += W[k] * Y[V[k]]; y += W[k] * Y[V[k]+1]; z += W[k] * Y[V[k]+2]; }
    for (let k = 0; k < 3; k++) { const j = V[k], h = W[k] * ((x - Y[j]) * M[j] + (y - Y[j+1]) * M[j+1] + (z - Y[j+2]) * M[j+2]); qx += h * M[j]; qy += h * M[j+1]; qz += h * M[j+2]; }   // 큰 세모 안도 둥글게
    const j = 3 * U[i]; X[j] = x - 0.75 * qx; X[j+1] = y - 0.75 * qy; X[j+2] = z - 0.75 * qz; }
}
const ease3 = t => { t = Math.max(0, Math.min(1, t)); return t * t * (3 - 2 * t); };
function fleshTurn(R) {   // 회전 → 사원수
  const t = R[0][0] + R[1][1] + R[2][2]; let q;
  if (t > 0) { const s = Math.sqrt(t + 1) * 2; q = [s / 4, (R[2][1] - R[1][2]) / s, (R[0][2] - R[2][0]) / s, (R[1][0] - R[0][1]) / s]; }
  else { const i = R[0][0] > R[1][1] && R[0][0] > R[2][2] ? 0 : R[1][1] > R[2][2] ? 1 : 2, j = (i + 1) % 3, k = (i + 2) % 3, s = Math.sqrt(Math.max(1e-12, 1 + R[i][i] - R[j][j] - R[k][k])) * 2; q = [0, 0, 0, 0]; q[0] = (R[k][j] - R[j][k]) / s; q[i + 1] = s / 4; q[j + 1] = (R[j][i] + R[i][j]) / s; q[k + 1] = (R[k][i] + R[i][k]) / s; }
  return q;
}
function fleshFrames() {   // 점마다 뼈들이 돌린 만큼 (잘게 나눈 점은 두 부모의 가운데)
  const n = MESH.count, K = MESH.K, FP = MUS && MUS.fine ? MUS.fine.P : [], Q = new Float32Array(4 * MESH.total), T = boneT().T.map(t => fleshTurn(t.R));
  const put = (i, x, y, z, w) => { const l = Math.hypot(x, y, z, w) || 1; Q[4*i] = x / l; Q[4*i+1] = y / l; Q[4*i+2] = z / l; Q[4*i+3] = w / l; };
  for (let i = 0; i < n; i++) { let a = 0, b = 0, c = 0, d = 0, h = null; for (let k = 0; k < K; k++) { let w = MESH.BW[K*i+k]; if (!w) continue; const t = T[MESH.BI[K*i+k]]; if (!h) h = t; else if (h[0]*t[0] + h[1]*t[1] + h[2]*t[2] + h[3]*t[3] < 0) w = -w; a += w * t[0]; b += w * t[1]; c += w * t[2]; d += w * t[3]; } put(i, a, b, c, d); }
  for (let j = 0; j < FP.length / 2; j++) { const a = 4 * FP[2*j], b = 4 * FP[2*j+1], s = Q[a]*Q[b] + Q[a+1]*Q[b+1] + Q[a+2]*Q[b+2] + Q[a+3]*Q[b+3] < 0 ? -1 : 1; put(n + j, Q[a] + s*Q[b], Q[a+1] + s*Q[b+1], Q[a+2] + s*Q[b+2], Q[a+3] + s*Q[b+3]); }
  return Q;
}
function fleshIron(X, o, on) {   // 팔을 들거나 뻗어 접힌 옆구리와 겨드랑이 뒤를 그 자세에서 편다. 팔을 내리면 아무 일도 없다
  const {S, J, G} = musNbr(), {I, W} = o, n = I.length, Y = new Float32Array(3 * n); if (!o.w) o.w = Float32Array.from(W, v => v / 255);
  const all = o.its * (1 + (o.low ? o.low.more * Math.max(0, Math.min(1, (o.low.at[0] - MUSC) / (o.low.at[0] - o.low.at[1]))) : 0));   // low: 살을 푼 근육량(at[0])보다 근육이 적은 몸은 at[1]까지 more배 더 편다
  for (let it = 0; it < all; it++) { const f = o.step * on * Math.min(1, all - it);
    for (let k = 0; k < n; k++) { const i = I[k]; let x = 0, y = 0, z = 0; for (let e = S[i]; e < S[i+1]; e++) { const j = 3 * J[e], g = G[e]; x += g * X[j]; y += g * X[j+1]; z += g * X[j+2]; } const h = f * o.w[k]; Y[3*k] = h * (x - X[3*i]); Y[3*k+1] = h * (y - X[3*i+1]); Y[3*k+2] = h * (z - X[3*i+2]); }
    for (let k = 0; k < n; k++) { const i = 3 * I[k]; X[i] += Y[3*k]; X[i+1] += Y[3*k+1]; X[i+2] += Y[3*k+2]; } }
}
function fleshShape(X) {
  if (!FLESH || !FLESH_ON || FLESH.n !== MESH.total) return; let A = null; const slid = [];
  for (const g of FLESH.groups) { const w = fleshWeights(g); if (!w) continue; if (g.slide) slid.push([g.slide, w]); if (!A) A = FLESH.buf || (FLESH.buf = new Float32Array(3 * MESH.total)), A.fill(0);
    g.S.forEach((s, k) => { if (Math.abs(w[k]) < 1e-3) return; const I = g.I, D = g.D[k], f = w[k] * s.m; for (let j = 0; j < I.length; j++) { const i = 3 * I[j]; A[i] += f * D[3*j]; A[i+1] += f * D[3*j+1]; A[i+2] += f * D[3*j+2]; } }); }
  if (!A) return; const Q = fleshFrames();
  for (let i = 0; i < MESH.total; i++) { const x = A[3*i], y = A[3*i+1], z = A[3*i+2]; if (!x && !y && !z) continue; const w = Q[4*i], a = Q[4*i+1], b = Q[4*i+2], c = Q[4*i+3], u = 2 * (b*z - c*y), v = 2 * (c*x - a*z), t = 2 * (a*y - b*x);
    X[3*i] += x + w*u + b*t - c*v; X[3*i+1] += y + w*v + c*u - a*t; X[3*i+2] += z + w*t + a*v - b*u; }
  for (const [o, w] of slid) slideSkin(o, w, X);
  for (const g of FLESH.groups) for (const o of g.iron) { const u = fleshAt('arm', g.side), a = o.by === 'back' ? Math.asin(Math.max(-1, Math.min(1, -u[2]))) : Math.acos(Math.max(-1, Math.min(1, -u[1]))), on = ease3((a * R2D - o.from[0]) / (o.from[1] - o.from[0])); if (on > 0) fleshIron(X, o, on); }   // up: 팔을 든 각, back: 뒤로 뺀 각
}
