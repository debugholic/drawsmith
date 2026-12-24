// ---------- 팔의 꼬임 풀기, 머리 비켜 가기 ----------
// 편집기가 팔을 끌 때와 drawsmith figure가 자세를 읽을 때 함께 씀. 지금 자세(pose)의 팔 ik와 팔꿈치·손목 돌림만 고침
function limOf(n, ax) {   // 이 관절·축의 범위 [lo, hi] (몸 기준), 없으면 null
  const [b, s] = n.split('.'), L = LIM[b]; if (!L) return null;
  if (ax === 'flex') return L.flex; if (ax === 'abduct') return L.abL || (L.hinge ? [-L.hinge, L.hinge] : null); if (ax === 'twist') return L.twL || null; return null;
}
const sgn = n => n.endsWith('.right') ? -1 : 1;
const armOver = side => { const r = shoulderROM('shoulder.' + side); return r.over + r.twOver; };   // 어깨가 범위를 넘은 만큼
// 위팔의 꼬임: 어깨뼈에서 팔이 뻗은 쪽으로 곧장 온 살에 견주어 위팔이 제 축으로 돈 각도. 크게 돌면 어깨의 살이 행주처럼 짜임
const WRING = {max: 50, bad: 100};   // max: 이 각도까지는 살이 고르게 돎. bad: 이보다 돌면 어깨가 짜여 보임 (사람의 어깨도 여기까지 못 돎)
function armWring(side, B = boneT()) { const k = MESH.bones.findIndex(b => b.name === 'upperarm01.' + (side === 'left' ? 'L' : 'R')) + 1; return k && B.AL[k] ? B.AL[k].ang : 0; }
// 머리와 팔: 머리는 가운데에서 방향마다 겉까지 간 거리(몸 메시에서 한 번 잼)로, 위팔·아래팔·손은 굵기 있는 줄로 보고 가장 깊이 파고든 만큼을 잼 (1 = 25.7cm)
const HEADC = {tol: 0.03, nu: 24, nv: 12, limb: [['shoulder', 'elbow', 0.15], ['elbow', 'wrist', 0.12], ['wrist', 'hand_tip', 0.05]]};
function headForm() {   // 머리 관절의 틀에서 잰 머리 겉. 몸마다 한 번
  const of = FORM || MESH; if (MESH.headR && MESH.headR.of === of) return MESH.headR;
  const b = MESH.bones.findIndex(q => q.name === 'head') + 1, {T, off} = boneNow(), V = MESH.V, K = MESH.K, X = T[b], W = tr(S.W[IDX.head]), P0 = S.P[IDX.head], pts = [];
  for (let i = 0; i < MESH.count; i++) { let w = 0; for (let k = K * i; k < K * i + K; k++) if (MESH.BI[k] === b) w += MESH.BW[k]; if (w > 0.6) pts.push(mv(W, sub(add(mv(X.R, add([V[3*i], V[3*i+1], V[3*i+2]], off)), X.t), P0))); }
  const lo = [0, 1, 2].map(a => Math.min(...pts.map(p => p[a]))), hi = [0, 1, 2].map(a => Math.max(...pts.map(p => p[a]))), c = mul(add(lo, hi), 0.5), {nu, nv} = HEADC, R = new Float32Array(nu * nv);
  for (const p of pts) { const [k] = headCell(sub(p, c)); R[k] = Math.max(R[k], norm(sub(p, c))); }
  const top = Math.max(...R); for (let t = 0; t < 4; t++) for (let k = 0; k < R.length; k++) if (!R[k]) { const v = (k / nu) | 0, u = k % nu, q = [[u + 1, v], [u + nu - 1, v], [u, v + 1], [u, v - 1]].filter(([, y]) => y >= 0 && y < nv).map(([x, y]) => R[y * nu + x % nu]).filter(r => r > 0); if (q.length) R[k] = q.reduce((a, r) => a + r, 0) / q.length; }
  return MESH.headR = {of, c, R, top};
}
function headCell(d) { const l = norm(d) || 1, {nu, nv} = HEADC, u = Math.min(nu - 1, Math.floor((Math.atan2(d[0], d[2]) / (2 * Math.PI) + 0.5) * nu)), v = Math.min(nv - 1, Math.floor(Math.acos(Math.max(-1, Math.min(1, d[1] / l))) / Math.PI * nv)); return [v * nu + u, l]; }
function headPen(side) {
  if (!MESH || !MESH.V) return {d: 0, n: [0, 0, 1]};
  const H = headForm(), W = S.W[IDX.head], c = add(S.P[IDX.head], mv(W, H.c)), Wt = tr(W); let best = {d: 0, n: [0, 0, 1]};
  for (const [f, t, rad] of HEADC.limb) { const p = S.P[IDX[f + '.' + side]], q = S.P[IDX[t + '.' + side]];
    for (let k = f === 'shoulder' ? 6 : 0; k <= 16; k++) { const v = sub(add(p, mul(sub(q, p), k / 16)), c), l = norm(v); if (l > H.top + rad) continue; const d = H.R[headCell(mv(Wt, v))[0]] + rad - l; if (d > best.d) best = {d, n: l > 1e-6 ? mul(v, 1 / l) : [0, 0, 1]}; } }
  return best;
}
// 팔이 머리를 파고들면 비켜 감: 먼저 팔꿈치만 어깨와 손을 잇는 줄 둘레로 돌려 보고, 그래도 닿으면 손을 머리 겉으로 밀어냄. ok: 이만큼까지는 닿아 있어도 됨 (머리에 손을 얹은 자세)
function clearHead(side, ok = 0, most = 120) {
  const nm = 'arm.' + side, sp = pose.ik && pose.ik[nm]; if (!sp) return false; S = solve(pose); ok = Math.max(ok, HEADC.tol); let h = headPen(side); if (h.d <= ok) return false;
  const sh = () => armOver(side), o0 = sh();
  for (let it = 0; it < 4 && h.d > ok; it++) {
    const pole = sp.pole.slice(), r0 = S.P[IDX['shoulder.' + side]], ax = unit(sub(S.P[IDX['wrist.' + side]], r0)); let best = [h.d, 0];
    for (let d = 8; d <= most && best[0] > ok; d += 8) for (const g of [1, -1]) { sp.pole = mv(axisAngle(ax, g * d), pole); S = solve(pose); const c = headPen(side).d; if (c < best[0] - 0.004 && sh() <= Math.max(0.5, o0)) best = [c, g * d]; }
    sp.pole = best[1] ? mv(axisAngle(ax, best[1]), pole) : pole; S = solve(pose); h = headPen(side); if (h.d <= ok) break;
    sp.target = add(S.P[IDX['wrist.' + side]], mul(h.n, 1.3 * (h.d - ok) + 0.01)); S = solve(pose); h = headPen(side);
  }
  return true;
}
// 손의 자리는 그대로 두고 어깨와 손을 잇는 줄 둘레로 팔꿈치를 돌려 풂. 손의 방향은 아래팔 비틀림과 손목이 범위 안에서 되받음.
// 팔꿈치를 돌릴 각도마다 꼬임, 어깨 범위, 머리에 파고듦, 아래팔이 되받지 못하는 몫, 옮기는 거리를 함께 재어 가장 나은 데로. most: 한 번에 돌릴 수 있는 끝
function unwring(side, most = 180) {
  const nm = 'arm.' + side, sp = pose.ik && pose.ik[nm], el = 'elbow.' + side, wr = 'wrist.' + side; if (!MESH || !sp || !sp.hinge) return false;
  S = solve(pose); if (Math.abs(armWring(side)) <= WRING.max + 1) return false;
  const keep = clone(pose), W0 = S.W[IDX[wr]], ax = unit(sub(S.P[IDX[wr]], S.P[IDX['shoulder.' + side]])), sg = side === 'right' ? -1 : 1, ov0 = armOver(side), pen0 = headPen(side).d, TL = limOf(el, 'twist'), tw0 = (keep.rotations[el] || {}).twist || 0;
  const half = v => ((v + 180) % 360 + 360) % 360 - 180, back = () => localAngles(mm(tr(S.W[IDX[el]]), W0), FR[IDX[wr]]);
  const at = d => { pose = clone(keep); pose.ik[nm].pole = mv(axisAngle(ax, d), keep.ik[nm].pole); S = solve(pose); };
  const cost = d => { at(d); const w = Math.max(0, Math.abs(armWring(side)) - WRING.max) / 20, t = sg * half(tw0 + back().twist), f = TL ? Math.max(0, TL[0] - t, t - TL[1]) / 45 : 0;
    return w * w + Math.max(0, armOver(side) - Math.max(0.5, ov0)) / 4 + Math.max(0, headPen(side).d - Math.max(HEADC.tol, pen0)) * 100 + f * f + Math.abs(d) / 180; };
  const step = most > 40 ? 10 : most / 3; let best = [cost(0), 0]; for (let d = step; d <= most + 1e-6; d += step) for (const g of [1, -1]) { const c = cost(g * d); if (c < best[0] - 1e-3) best = [c, g * d]; }
  for (let q = step / 2; q > 0.7; q /= 2) for (const g of [1, -1]) { const d = best[1] + g * q; if (Math.abs(d) > most) continue; const c = cost(d); if (c < best[0]) { best = [c, d]; break; } }
  if (Math.abs(best[1]) < 0.5) { pose = keep; S = solve(pose); return false; }
  at(best[1]); pose.rotations = pose.rotations || {}; const er = pose.rotations[el] = pose.rotations[el] || {};
  const cl = (n, a, v) => { const L = limOf(n, a), s = a === 'flex' ? 1 : sg, x = keep.rotations[n] && keep.rotations[n][a] || 0; return L ? s * Math.max(Math.min(L[0], s * x), Math.min(Math.max(L[1], s * x), s * v)) : v; };
  let tw = er.twist || 0, g;
  for (let k = 0; k < 4; k++) { g = back(); tw = cl(el, 'twist', half(tw + g.twist)); er.twist = tw; S = solve(pose); }
  if (Math.abs(g.twist) < 2) pose.rotations[wr] = {flex: cl(wr, 'flex', g.flex), abduct: cl(wr, 'abduct', g.abduct), twist: 0};
  S = solve(pose); return true;
}
