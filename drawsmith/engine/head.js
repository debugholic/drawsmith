// ---------- 머리 메시 (고를 수 있음) ----------
// 몸 메시의 머리 대신 따로 만든 머리(스캔 얼굴 등)를 그림. build.py --head로 준 head.json이 있을 때만.
// 자료: 선 자세(머리가 안 돈)에서 본 정점 P와, 정점마다 몸 살에서 가장 가까운 자리(삼각형 I와 몫 W, 그때의 자리 B).
// 그릴 때는 P를 머리 뼈를 따라 돌리고, 묶인 자리의 몸 살이 뼈보다 더 움직인 만큼(목 굽힘·근육·체지방)을 더함.
// 목 둘레 띠(F = 1)는 그 움직임을 그대로 받아 몸 살에 꼭 붙고, 그 밖은 조금 펴서 받음. N은 빛 받는 방향을 몸 살에서 가져올 몫. G는 받는 몫 (눈알 0, 눈꺼풀 가까이는 적게).
// 몸 메시의 머리 정점(hide)만으로 된 삼각형은 안 그림. 몸 셈(맞닿음 등)에는 그대로 있음.
let HEAD = null, HAIR = null;
const headBytes = (s, T) => { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return new T(u.buffer); };
function headData(m) {   // head.json → HEAD
  const n = m.n, f = headBytes;
  const back = a => { const q = f(a, Int16Array), o = new Float32Array(3 * n); for (let i = 0; i < 3 * n; i++) o[i] = q[i] / m.q + m.o[i % 3]; return o; };
  const w = f(m.W, Uint8Array), W = new Float32Array(3 * n); for (let i = 0; i < n; i++) { const a = w[2*i] / 255, b = w[2*i+1] / 255; W[3*i] = 1 - a - b; W[3*i+1] = a; W[3*i+2] = b; }
  const P0 = back(m.P), FC = (m.faces || []).map(a => { const d = f(a.D, Int16Array); return {name: a.name, e: a.e, D: d.some(v => v) ? Float32Array.from(d, v => v / m.q) : null}; });
  const H = {n, j: m.j, P: P0, L: P0.slice(), FC, eyes: (m.eyes || []).map(e => f(e, Uint16Array)), dv: m.dv || 0, B: back(m.B), T: f(m.T, Uint16Array), I: f(m.I, Uint16Array), W, G: Float32Array.from(f(m.G, Uint8Array), v => v / 255), F: f(m.F, Uint8Array), N: m.N ? Float32Array.from(f(m.N, Uint8Array), v => v / 255) : null, C: Float32Array.from(f(m.C, Uint8Array), v => v / 255), S: f(m.S, Uint8Array), A: m.A ? Float32Array.from(f(m.A, Uint8Array), v => 0.22 + 0.78 * v / 255) : null, its: m.its || 0, D: new Float32Array(3 * n), E: new Float32Array(3 * n), Y: new Float32Array(3 * n), hide: f(m.hide, Uint16Array)};
  const nb = Array.from({length: n}, () => new Set()); for (let t = 0; t < H.T.length; t += 3) { const a = H.T[t], b = H.T[t+1], c = H.T[t+2]; nb[a].add(b).add(c); nb[b].add(a).add(c); nb[c].add(a).add(b); }
  H.s = new Uint32Array(n + 1); for (let i = 0; i < n; i++) H.s[i+1] = H.s[i] + nb[i].size; H.nb = new Uint16Array(H.s[n]); for (let i = 0, k = 0; i < n; i++) for (const j of nb[i]) H.nb[k++] = j;
  HEAD = H; faceShape();
}
function headTris(T0) {   // 몸 삼각형에서 머리를 뺀 것 (잘게 나눈 정점은 두 부모가 다 머리면 머리)
  const nt = MESH.total, hid = new Uint8Array(nt), FP = MUS && MUS.fine ? MUS.fine.P : null, T1 = []; for (const i of HEAD.hide) hid[i] = 1;
  for (let j = MESH.count; FP && j < nt; j++) hid[j] = hid[FP[2*(j-MESH.count)]] & hid[FP[2*(j-MESH.count)+1]];
  for (let t = 0; t < T0.length; t += 3) if (!(hid[T0[t]] && hid[T0[t+1]] && hid[T0[t+2]])) T1.push(T0[t], T0[t+1], T0[t+2]);
  return Uint32Array.from(T1);
}
function headUpdate(X) {   // X: 몸 정점 (다 셈한 뒤)
  const H = HEAD; if (!H) return; faceShape(); const n = H.n, R = S.W[IDX['head']], o = S.P[IDX['head']], [jx, jy, jz] = H.j, {L: P, B, I, W, D, E, F, G, s, nb} = H, Y = H.Y;
  const r00 = R[0][0], r01 = R[0][1], r02 = R[0][2], r10 = R[1][0], r11 = R[1][1], r12 = R[1][2], r20 = R[2][0], r21 = R[2][1], r22 = R[2][2];
  for (let i = 0; i < n; i++) { const p = 3 * i, a = 3 * I[p], b = 3 * I[p+1], c = 3 * I[p+2], wa = W[p], wb = W[p+1], wc = W[p+2], x = B[p] - jx, y = B[p+1] - jy, z = B[p+2] - jz;
    D[p] = wa * X[a] + wb * X[b] + wc * X[c] - (o[0] + r00 * x + r01 * y + r02 * z);
    D[p+1] = wa * X[a+1] + wb * X[b+1] + wc * X[c+1] - (o[1] + r10 * x + r11 * y + r12 * z);
    D[p+2] = wa * X[a+2] + wb * X[b+2] + wc * X[c+2] - (o[2] + r20 * x + r21 * y + r22 * z); }
  // 몸 메시의 머리는 목이 굽으면 뼈대의 머리 관절에서 통째로 조금 비켜 남: 머리뼈 쪽 정점들로 그 옮김(m)과 작은 돌림(w)을 재어 새 머리 전체를 함께 옮기고, 나머지만 살의 움직임으로 봄
  if (!H.R) H.R = Uint16Array.from({length: n}, (_, i) => i).filter(i => i % 3 === 0 && H.S[i] && B[3*i+1] > jy);
  const m = [0, 0, 0], c = [0, 0, 0], q = H.q || (H.q = new Float32Array(3 * n)), nr = H.R.length;
  for (let i = 0; i < n; i++) { const p = 3 * i, x = P[p] - jx, y = P[p+1] - jy, z = P[p+2] - jz; q[p] = r00 * x + r01 * y + r02 * z; q[p+1] = r10 * x + r11 * y + r12 * z; q[p+2] = r20 * x + r21 * y + r22 * z; }
  for (const i of H.R) for (let k = 0; k < 3; k++) { m[k] += D[3*i+k] / nr; c[k] += q[3*i+k] / nr; }
  const M = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], v = [0, 0, 0];   // D - m = w × (q - c)의 최소제곱
  for (const i of H.R) { const p = 3 * i, x = q[p] - c[0], y = q[p+1] - c[1], z = q[p+2] - c[2], a = D[p] - m[0], b = D[p+1] - m[1], d = D[p+2] - m[2];
    M[0][0] += y*y + z*z; M[1][1] += x*x + z*z; M[2][2] += x*x + y*y; M[0][1] -= x*y; M[0][2] -= x*z; M[1][2] -= y*z; v[0] += y*d - z*b; v[1] += z*a - x*d; v[2] += x*b - y*a; }
  M[1][0] = M[0][1]; M[2][0] = M[0][2]; M[2][1] = M[1][2]; const det = dot(M[0], cross(M[1], M[2])), w = det > 1e-12 ? [dot(v, cross(M[1], M[2])) / det, dot(v, cross(M[2], M[0])) / det, dot(v, cross(M[0], M[1])) / det] : [0, 0, 0];
  if (HAIR) { const W2 = [[1, -w[2], w[1]], [w[2], 1, -w[0]], [-w[1], w[0], 1]]; HAIR.A = mm(W2, R); HAIR.t = sub(add(add(o, m), c), mv(W2, c)); }   // 머리카락도 같은 옮김: 자리 = o + m + c + (1 + w×)(R p - c)
  for (let i = 0; i < n; i++) { const p = 3 * i, x = q[p] - c[0], y = q[p+1] - c[1], z = q[p+2] - c[2], a = m[0] + w[1]*z - w[2]*y, b = m[1] + w[2]*x - w[0]*z, d = m[2] + w[0]*y - w[1]*x;
    q[p] += o[0] + a; q[p+1] += o[1] + b; q[p+2] += o[2] + d; D[p] -= a; D[p+1] -= b; D[p+2] -= d; }
  for (let it = 0; it < H.its; it++) {
    for (let i = 0; i < n; i++) { const p = 3 * i, k0 = s[i], k1 = s[i+1]; if (F[i] || k1 === k0) { E[p] = D[p]; E[p+1] = D[p+1]; E[p+2] = D[p+2]; continue; }
      let x = 0, y = 0, z = 0; for (let k = k0; k < k1; k++) { const u = 3 * nb[k]; x += D[u]; y += D[u+1]; z += D[u+2]; } const d = 0.5 / (k1 - k0); E[p] = 0.5 * D[p] + d * x; E[p+1] = 0.5 * D[p+1] + d * y; E[p+2] = 0.5 * D[p+2] + d * z; }
    D.set(E); }
  for (let i = 0; i < n; i++) { const p = 3 * i, g = G[i]; Y[p] = q[p] + g * D[p]; Y[p+1] = q[p+1] + g * D[p+1]; Y[p+2] = q[p+2] + g * D[p+2]; }
}
// 얼굴 고르기와 표정: 얼굴마다의 옮김(faces) + 부위별 움직임(expr.json의 shapes, 자세 values의 face.<이름> 0~100) + 눈알 돌림(face.gazeX 왼쪽 +, face.gazeY 위 +, 도)
let FACE = 0, EXPR = null;
const faceV = k => +((pose.values || {})['face.' + k] || 0);
function exprData(m) { EXPR = {};
  for (const [k, a] of Object.entries(m.shapes)) EXPR[k] = {I: headBytes(a.I, Uint16Array), D: Float32Array.from(headBytes(a.D, Int16Array), v => v / m.q)}; }
const GAZE_X = 35, GAZE_Y = [-30, 25];   // 눈알이 도는 끝 (좌우, 아래·위)
function faceShape() {   // 머리 정점의 지금 모양 L (선 자세 좌표). 값이 그대로면 다시 안 셈
  const H = HEAD, gx = Math.max(-GAZE_X, Math.min(GAZE_X, faceV('gazeX'))), gy = Math.max(GAZE_Y[0], Math.min(GAZE_Y[1], faceV('gazeY'))), W = {};
  if (EXPR) { for (const k of Object.keys(EXPR)) { const v = faceV(k); if (v) W[k] = v / 100; }
    const ad = (k, v) => { if (EXPR[k] && v > 0) W[k] = (W[k] || 0) + v; };   // 눈꺼풀이 눈알을 따라감
    for (const s of ['L', 'R']) { ad('eyeLookUp_' + s, gy / GAZE_Y[1]); ad('eyeLookDown_' + s, gy / GAZE_Y[0]); const o = s === 'L' ? gx : -gx; ad('eyeLookOut_' + s, o / GAZE_X); ad('eyeLookIn_' + s, -o / GAZE_X); } }
  const key = FACE + JSON.stringify([gx, gy, W]); if (key === H.key) return; H.key = key;
  const L = H.L, A = H.FC[FACE]; L.set(H.P); if (A && A.D) for (let i = 0; i < L.length; i++) L[i] += A.D[i];
  H.eyes.forEach((ix, e) => { if (!A) return; const c = A.e[e], sd = e ? -1 : 1, y = (gx + sd * H.dv) * Math.PI / 180, x = -gy * Math.PI / 180, cy = Math.cos(y), sy = Math.sin(y), cx = Math.cos(x), sx = Math.sin(x);
    for (const i of ix) { const p = 3 * i, a = L[p] - c[0], b0 = L[p+1] - c[1], d0 = L[p+2] - c[2], b = b0 * cx - d0 * sx, d = b0 * sx + d0 * cx; L[p] = c[0] + a * cy + d * sy; L[p+1] = c[1] + b; L[p+2] = c[2] - a * sy + d * cy; } });
  for (const [k, w] of Object.entries(W)) { const {I, D} = EXPR[k]; for (let j = 0; j < I.length; j++) { const p = 3 * I[j]; L[p] += w * D[3*j]; L[p+1] += w * D[3*j+1]; L[p+2] += w * D[3*j+2]; } }
  hairFollow();
}
function hairFollow() {   // 가닥마다 뿌리에서 가장 가까운 머리 정점이 움직인 만큼 옮김
  const H = HEAD; if (!HAIR || !H) return; const {R, X0, X} = HAIR;
  for (let i = 0; i < R.length; i++) { const p = 3 * i, q = 3 * R[i]; X[p] = X0[p] + H.L[q] - H.P[q]; X[p+1] = X0[p+1] + H.L[q+1] - H.P[q+1]; X[p+2] = X0[p+2] + H.L[q+2] - H.P[q+2]; }
  HAIR.moved = true;
}
// 표정 단추 (부위별 움직임 값). 이름 끝에 _L·_R이 없으면 양쪽
const FACES_SET = {
  '무표정': {},
  '포효': {jawOpen: 88, mouthStretch: 45, mouthUpperUp: 62, mouthLowerDown: 60, browDown: 92, noseSneer: 70, eyeSquint: 55, cheekSquint: 60},
  '웃음': {mouthSmile: 72, cheekSquint: 45, eyeSquint: 25, mouthUpperUp: 22, jawOpen: 10, mouthDimple: 15},
  '찡그림': {browDown: 85, eyeSquint: 50, noseSneer: 45, mouthFrown: 50, mouthPress: 35},
  '놀람': {browInnerUp: 85, browOuterUp: 85, eyeWide: 85, jawOpen: 38, mouthFunnel: 15},
  '이 악물기': {browDown: 80, noseSneer: 55, mouthStretch: 55, mouthUpperUp: 45, mouthLowerDown: 75, eyeSquint: 55, cheekSquint: 50, jawOpen: 4},
  '집중': {browDown: 45, eyeSquint: 30, mouthPress: 30}};
const FACE_KO = [['눈썹', {browDown: '눈썹 내리기', browInnerUp: '눈썹 안쪽 올리기', browOuterUp: '눈썹 바깥 올리기'}], ['눈', {eyeBlink: '눈 감기', eyeSquint: '눈 가늘게', eyeWide: '눈 크게'}], ['볼과 코', {cheekSquint: '광대 올리기', cheekRaiser: '볼 올리기', cheekPuff: '볼 부풀리기', noseSneer: '콧등 찡그리기'}],
  ['입', {mouthSmile: '입꼬리 올리기', mouthFrown: '입꼬리 내리기', mouthStretch: '입 옆으로 당기기', mouthDimple: '입꼬리 누르기', mouthPress: '입술 누르기', mouthUpperUp: '윗입술 올리기', mouthLowerDown: '아랫입술 내리기', mouthPucker: '입 오므리기', mouthFunnel: '입 동그랗게', mouthRollUpper: '윗입술 말기', mouthRollLower: '아랫입술 말기', mouthShrugUpper: '윗입술 밀어 올리기', mouthShrugLower: '아랫입술 밀어 올리기', mouthLeft: '입 왼쪽으로', mouthRight: '입 오른쪽으로'}],
  ['턱', {jawOpen: '턱 벌리기', mouthClose: '턱 벌린 채 입 다물기', jawForward: '턱 내밀기', jawLeft: '턱 왼쪽으로', jawRight: '턱 오른쪽으로'}]];
const faceKeys = (k, sd) => EXPR[k] ? [k] : (sd === 'L' ? ['_L'] : sd === 'R' ? ['_R'] : ['_L', '_R']).map(s => k + s);
function setFace(k, v) { const V = pose.values || (pose.values = {}); if (v) V['face.' + k] = v; else delete V['face.' + k]; if (!Object.keys(V).length) delete pose.values; }
// ---------- 머리카락 (고를 수 있음, build.py --hair) ----------
// 자료: 가닥 묶음 groups (seg 마디짜리 세모 기둥 + 끝점, 선 자세 좌표)와 머리 정점마다 두피가 어두워지는 몫 shade. 머리를 따라 통째로 움직임.
function hairData(m) {   // hair.json → HAIR. X0은 머리 관절에서 잰 자리, 그린 자리 = A X + t
  const pos = [], col = [], idx = [], roots = [], f = headBytes; let b0 = 0;
  for (const g of m.groups) { const V = f(g.V, Int16Array), RT = f(g.I, Uint16Array), k = 3 * g.seg + 1;
    for (let s = 0; s < g.n; s++) { const h = Math.sin((s + 1) * 12.9898) * 43758.5453, v = 0.8 + 0.4 * (h - Math.floor(h));   // 가닥마다 밝기를 조금 달리
      for (let i = 0; i < k; i++) { roots.push(RT[s]); const p = 3 * (s * k + i); for (let c = 0; c < 3; c++) { pos.push(V[p+c] / m.q + m.o[c] - m.j[c]); col.push(Math.min(1, m.color[c] * v * (0.8 + 0.45 * Math.min(1, Math.floor(i / 3) / g.seg)))); } }
      const b = b0 + s * k; for (let j = 0; j < g.seg; j++) for (let e = 0; e < 3; e++) { const a = b + 3*j + e, a2 = b + 3*j + (e + 1) % 3; if (j < g.seg - 1) idx.push(a, a2, a + 3, a2, a2 + 3, a + 3); else idx.push(a, a2, b + k - 1); } }
    b0 += g.n * k; }
  HAIR = {groups: m.groups.map(g => ({name: g.name, n: g.n, seg: g.seg})), X0: Float32Array.from(pos), X: Float32Array.from(pos), R: Uint16Array.from(roots), T: Uint32Array.from(idx), C: Float32Array.from(col), A: I3(), t: [0, 0, 0]};
  HEAD.K = Float32Array.from(f(m.shade, Uint8Array), v => v / 255); HEAD.kc = m.color; hairFollow();
}
