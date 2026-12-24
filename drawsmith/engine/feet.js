// ---------- 다시 지은 발 ----------
// 몸 메시의 발은 간격이 1cm라 발톱, 마디의 주름, 까치발에서 접히는 살이 서지 않음. 몸 꾸러미에 feet.json이 있으면 발목 아래를 촘촘한 발로 바꿔 끼움.
// 발은 저만의 메시(점, 뼈의 몫, 발가락 뼈의 자리)이고, 뼈로 옮기는 셈과 발가락 셈은 몸과 같은 것(skin.js)을 그대로 씀. 근육과 지방은 얹지 않음.
// 발목에서는 몸의 살에 이음. drift: 다 지은 몸의 살을 따르는 몫 (root: 굵은 점마다 몸의 정점).
// 이음매 둘레에서 남는 차이는 mix만큼 몸의 살에 맞춤 (at: 발의 점마다 몸에서 같은 자리의 점 넷).
// 자료: {size, count, K, V, BI, BW, PJ, I, soft, bones: {뼈 번호: {head, tail, axes}}, toe: {관절: 발목에서 잰 옆과 앞}, keep, at, mix, drift, root, hide, low, T, nail, fold}
function feetLoad(m) {
  if (!m) return; const f = (k, T) => b64(m[k], T), F = {size: m.size, count: m.count, total: m.count, K: m.K, scale: MESH.scale, along: [], correct: [], V: f('V', Float32Array), BI: f('BI', Uint8Array), BW: f('BW', Float32Array), PJ: f('PJ', Uint8Array), HW: new Float32Array(m.count), I: f('I', Uint16Array),
    keep: m.keep.map(z => ({p: z.p, c: z.c, I: b64(z.I, Uint16Array), F: b64(z.F, Float32Array), M: b64(z.M, Float32Array), A: z.A || null})),
    soft: softLoad(m.soft), at: f('at', Uint32Array), mix: f('mix', Float32Array), drift: f('drift', Float32Array), root: f('root', Uint16Array), hide: f('hide', Uint32Array), low: f('low', Uint16Array), T: f('T', Uint32Array), nail: f('nail', Float32Array), fold: f('fold', Float32Array)};
  F.bones = MESH.bones.map((b, k) => { const h = m.bones[k + 1]; return h ? {...b, head: h.head, tail: h.tail, bend: b.bend.map((e, j) => ({...e, axis: h.axes[j]}))} : b; });
  F.X = new Float32Array(3 * F.count); F.D = new Float32Array(3 * F.count); MESH.feet = F;
  for (const [n, p] of Object.entries(m.toe)) { const o = OFF[IDX[n]]; o[0] = p[0]; o[2] = p[1]; } toeRest();   // 발끝 관절은 새 발의 끝으로 (높이는 그대로)
}
// 발의 점은 몸의 점(MESH.total개) 뒤에 옴. MESH.all: 둘을 더한 개수
function feetTris(T) {   // 몸의 면에서 옛 발을 들어내고 새 발의 면을 이음. low: 들어낼 자리의 원래 정점
  const F = MESH.feet; if (!F) return T; const on = new Uint8Array(MESH.total), P = MUS && MUS.fine ? MUS.fine.P : [], n = MESH.count; for (const i of F.low) on[i] = 1; for (let j = 0; j < P.length / 2; j++) on[n+j] = on[P[2*j]] | on[P[2*j+1]];
  const out = new Uint32Array(T.length + F.T.length); let m = 0; for (let t = 0; t < T.length; t += 3) if (!on[T[t]] && !on[T[t+1]] && !on[T[t+2]]) { out[m++] = T[t]; out[m++] = T[t+1]; out[m++] = T[t+2]; } out.set(F.T, m); return out.slice(0, m + F.T.length);
}
function feetShape(X) {
  const F = MESH.feet; if (!F) return; const body = MESH, mus = MUS, out = F.X, n = body.total, {P, from} = F.soft, D = F.D, at = F.at, mix = F.mix;
  // 발목과 뒤꿈치: 다 지은 몸의 살 위에, 쉬는 자세에서 새 발이 몸과 다른 만큼(발뼈를 따라 돌림)을 얹음. 뼈로만 옮긴 살은 꺾인 발목에서 구겨져 있어 그대로 쓰면 이음매에 턱이 섬
  F.push = o => {
    const {n: nc, E, Q} = F.soft, V = F.V, V0 = body.V, R = F.root, feet = ['L', 'R'].map(x => F.boneT[F.bones.findIndex(b => b.name === 'foot.' + x) + 1].R);
    const put = (i, L) => { const w = F.drift[i]; if (!w) return; const p = [0, 0, 0], d = [V[3*i], V[3*i+1], V[3*i+2]]; for (const j of L) for (let k = 0; k < 3; k++) { p[k] += X[3*R[j]+k] / L.length; d[k] -= V0[3*R[j]+k] / L.length; }
      const q = mv(feet[V[3*i] > 0 ? 0 : 1], d); for (let k = 0; k < 3; k++) o[3*i+k] += w * (p[k] + q[k] - o[3*i+k]); };
    for (let i = 0; i < nc; i++) put(i, [i]); for (let e = 0; e < E.length; e += 2) put(nc + e / 2, [E[e], E[e+1]]); for (let q = 0; q < Q.length; q += 4) put(nc + E.length / 2 + q / 4, [Q[q], Q[q+1], Q[q+2], Q[q+3]]);
  };
  MESH = F; MUS = null; try { skin(out); toeFloor(out, F.V); } finally { MESH = body; MUS = mus; }
  for (let i = 0; i < from; i++) { const q = mix[i]; for (let k = 0; k < 3; k++) D[3*i+k] = q ? q * ((X[3*at[4*i]+k] + X[3*at[4*i+1]+k] + X[3*at[4*i+2]+k] + X[3*at[4*i+3]+k]) / 4 - out[3*i+k]) : 0; }
  for (let j = 0; j < P.length / 2; j++) for (let k = 0; k < 3; k++) D[3*(from+j)+k] = (D[3*P[2*j]+k] + D[3*P[2*j+1]+k]) / 2;
  for (let i = 0; i < 3 * F.count; i++) X[3*n+i] = out[i] + D[i];
  const a = 3 * F.at[4 * mix.indexOf(1)]; for (const i of F.hide) for (let k = 0; k < 3; k++) X[3*i+k] = X[a+k];   // 가려진 옛 발의 점은 발목으로 모아 바닥 높이를 재는 데 끼지 않게
}
