// ---------- 머리 메시 (고를 수 있음) ----------
// 몸 메시의 머리 대신 따로 만든 머리(스캔 얼굴 등)를 그림. build.py --head로 준 head.json이 있을 때만.
// 자료: 선 자세(머리가 안 돈)에서 본 정점 P와, 정점마다 몸 살에서 가장 가까운 자리(삼각형 I와 몫 W, 그때의 자리 B).
// 그릴 때는 P를 머리 뼈를 따라 돌리고, 묶인 자리의 몸 살이 뼈보다 더 움직인 만큼(목 굽힘·근육·체지방)을 더함.
// 목 둘레 띠(F = 1)는 그 움직임을 그대로 받아 몸 살에 꼭 붙고, 그 밖은 조금 펴서 받음. N은 빛 받는 방향을 몸 살에서 가져올 몫. G는 받는 몫 (눈알 0, 눈꺼풀 가까이는 적게).
// 몸 메시의 머리 정점(hide)만으로 된 삼각형은 안 그림. 몸 셈(맞닿음 등)에는 그대로 있음.
let HEAD = null, headMesh = null;
const headBytes = (s, T) => { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return new T(u.buffer); };
async function headLoad(url) {
  const r = await fetch(url); if (!r.ok) throw new Error('머리 메시 ' + r.status); const m = await r.json(), n = m.n, f = headBytes;
  const back = a => { const q = f(a, Int16Array), o = new Float32Array(3 * n); for (let i = 0; i < 3 * n; i++) o[i] = q[i] / m.q + m.o[i % 3]; return o; };
  const w = f(m.W, Uint8Array), W = new Float32Array(3 * n); for (let i = 0; i < n; i++) { const a = w[2*i] / 255, b = w[2*i+1] / 255; W[3*i] = 1 - a - b; W[3*i+1] = a; W[3*i+2] = b; }
  const H = {n, j: m.j, P: back(m.P), B: back(m.B), T: f(m.T, Uint16Array), I: f(m.I, Uint16Array), W, G: Float32Array.from(f(m.G, Uint8Array), v => v / 255), F: f(m.F, Uint8Array), N: m.N ? Float32Array.from(f(m.N, Uint8Array), v => v / 255) : null, C: Float32Array.from(f(m.C, Uint8Array), v => v / 255), S: f(m.S, Uint8Array), its: m.its || 0, D: new Float32Array(3 * n), E: new Float32Array(3 * n)};
  const nb = Array.from({length: n}, () => new Set()); for (let t = 0; t < H.T.length; t += 3) { const a = H.T[t], b = H.T[t+1], c = H.T[t+2]; nb[a].add(b).add(c); nb[b].add(a).add(c); nb[c].add(a).add(b); }
  H.s = new Uint32Array(n + 1); for (let i = 0; i < n; i++) H.s[i+1] = H.s[i] + nb[i].size; H.nb = new Uint16Array(H.s[n]); for (let i = 0, k = 0; i < n; i++) for (const j of nb[i]) H.nb[k++] = j;
  // 몸 메시에서 머리 삼각형 빼기 (잘게 나눈 정점은 두 부모가 다 머리면 머리)
  const nt = MESH.total, hid = new Uint8Array(nt), FP = MUS && MUS.fine ? MUS.fine.P : null; for (const i of f(m.hide, Uint16Array)) hid[i] = 1;
  for (let j = MESH.count; FP && j < nt; j++) hid[j] = hid[FP[2*(j-MESH.count)]] & hid[FP[2*(j-MESH.count)+1]];
  const T0 = geo.index.array, T1 = []; for (let t = 0; t < T0.length; t += 3) if (!(hid[T0[t]] && hid[T0[t+1]] && hid[T0[t+2]])) T1.push(T0[t], T0[t+1], T0[t+2]);
  geo.setIndex(new THREE.BufferAttribute(Uint32Array.from(T1), 1));
  const g = new THREE.BufferGeometry(), at = (a, c) => g.setAttribute(a, new THREE.BufferAttribute(new Float32Array(c * n), c)); at('position', 3); at('color', 3); g.setIndex(new THREE.BufferAttribute(H.T, 1));
  for (const [k, a] of Object.entries(geo.attributes)) if (k.startsWith('musTex')) { const c = a.itemSize, o = new Float32Array(c * n);   // 몸과 같은 결·밝기를 받게 (목에서 색이 갈리지 않게)
    for (let i = 0; i < n; i++) for (let v = 0; v < c; v++) o[c*i+v] = W[3*i] * a.array[c*H.I[3*i]+v] + W[3*i+1] * a.array[c*H.I[3*i+1]+v] + W[3*i+2] * a.array[c*H.I[3*i+2]+v]; g.setAttribute(k, new THREE.BufferAttribute(o, c)); }
  HEAD = H; headMesh = new THREE.Mesh(g, body.material); headMesh.visible = body.visible; scene.add(headMesh); update();
}
function headUpdate(X) {   // X: 몸 정점 (다 셈한 뒤)
  const H = HEAD; if (!H) return; const n = H.n, R = S.W[IDX['head']], o = S.P[IDX['head']], [jx, jy, jz] = H.j, {P, B, I, W, D, E, F, G, s, nb} = H, Y = headMesh.geometry.attributes.position.array;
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
  hairUpdate(R, o, m, w, c);
  for (let i = 0; i < n; i++) { const p = 3 * i, x = q[p] - c[0], y = q[p+1] - c[1], z = q[p+2] - c[2], a = m[0] + w[1]*z - w[2]*y, b = m[1] + w[2]*x - w[0]*z, d = m[2] + w[0]*y - w[1]*x;
    q[p] += o[0] + a; q[p+1] += o[1] + b; q[p+2] += o[2] + d; D[p] -= a; D[p+1] -= b; D[p+2] -= d; }
  for (let it = 0; it < H.its; it++) {
    for (let i = 0; i < n; i++) { const p = 3 * i, k0 = s[i], k1 = s[i+1]; if (F[i] || k1 === k0) { E[p] = D[p]; E[p+1] = D[p+1]; E[p+2] = D[p+2]; continue; }
      let x = 0, y = 0, z = 0; for (let k = k0; k < k1; k++) { const u = 3 * nb[k]; x += D[u]; y += D[u+1]; z += D[u+2]; } const d = 0.5 / (k1 - k0); E[p] = 0.5 * D[p] + d * x; E[p+1] = 0.5 * D[p+1] + d * y; E[p+2] = 0.5 * D[p+2] + d * z; }
    D.set(E); }
  for (let i = 0; i < n; i++) { const p = 3 * i, g = G[i]; Y[p] = q[p] + g * D[p]; Y[p+1] = q[p+1] + g * D[p+1]; Y[p+2] = q[p+2] + g * D[p+2]; }
  const g = headMesh.geometry; g.attributes.position.needsUpdate = true; g.computeVertexNormals(); g.computeBoundingSphere();
}
function headNormals() {   // 몸 메시 법선까지 셈한 뒤: 이음매 띠(N)는 몸 살의 법선을 받아 이은 자리의 밝기가 갈리지 않게
  const H = HEAD; if (!H || !H.N) return; const A = geo.attributes.normal.array, Z = headMesh.geometry.attributes.normal.array, {I, W, N} = H;
  for (let i = 0; i < H.n; i++) { const w = N[i]; if (!w) continue; const p = 3 * i; let x = 0, y = 0, z = 0; for (let k = 0; k < 3; k++) { const q = 3 * I[p+k], u = W[p+k]; x += u * A[q]; y += u * A[q+1]; z += u * A[q+2]; }
    x = w * x + (1 - w) * Z[p]; y = w * y + (1 - w) * Z[p+1]; z = w * z + (1 - w) * Z[p+2]; const l = Math.hypot(x, y, z) || 1; Z[p] = x / l; Z[p+1] = y / l; Z[p+2] = z / l; }
  headMesh.geometry.attributes.normal.needsUpdate = true;
}
function headPaint(col) {   // col(정점의 관절 번호) → 색. 눈은 제 색 그대로
  const H = HEAD; if (!H) return; const c = headMesh.geometry.attributes.color.array;
  for (let i = 0; i < H.n; i++) { const k = H.S[i] ? col(MESH.PJ[H.I[3*i]]) : null; const h = k && H.K && hairOn ? H.K[i] : 0; for (let v = 0; v < 3; v++) c[3*i+v] = !k ? H.C[3*i+v] : h ? k[v] + h * (H.kc[v] - k[v]) : k[v]; }
  headMesh.geometry.attributes.color.needsUpdate = true;
}
// ---------- 머리카락 (고를 수 있음, build.py --hair) ----------
// 자료: 가닥 묶음 groups (seg 마디짜리 세모 기둥 + 끝점, 선 자세 좌표)와 머리 정점마다 두피가 어두워지는 몫 shade. 머리를 따라 통째로 움직임.
let hairMesh = null, hairOn = true;
async function hairLoad(url) {
  const r = await fetch(url); if (!r.ok) throw new Error('머리카락 ' + r.status); const m = await r.json(), pos = [], col = [], idx = [], out = [], f = headBytes; let b0 = 0;
  for (const g of m.groups) { const V = f(g.V, Int16Array), k = 3 * g.seg + 1;
    for (let s = 0; s < g.n; s++) { const h = Math.sin((s + 1) * 12.9898) * 43758.5453, v = 0.8 + 0.4 * (h - Math.floor(h));   // 가닥마다 밝기를 조금 달리
      for (let i = 0; i < k; i++) { const p = 3 * (s * k + i); for (let c = 0; c < 3; c++) { pos.push(V[p+c] / m.q + m.o[c] - m.j[c]); col.push(Math.min(1, m.color[c] * v * (0.8 + 0.45 * Math.min(1, Math.floor(i / 3) / g.seg)))); } }
      const b = b0 + s * k; for (let j = 0; j < g.seg; j++) for (let e = 0; e < 3; e++) { const a = b + 3*j + e, a2 = b + 3*j + (e + 1) % 3; if (j < g.seg - 1) idx.push(a, a2, a + 3, a2, a2 + 3, a + 3); else idx.push(a, a2, b + k - 1); } }
    b0 += g.n * k; }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(Float32Array.from(pos), 3)); g.setAttribute('color', new THREE.BufferAttribute(Float32Array.from(col), 3)); g.setIndex(new THREE.BufferAttribute(Uint32Array.from(idx), 1)); g.computeVertexNormals();
  // 법선: 가닥 제 면과 머리 바깥쪽을 반씩 (가닥마다 번쩍거리지 않고 머리 덩어리의 밝고 어두움이 보이게)
  const N = g.attributes.normal.array; for (let i = 0; i < N.length; i += 3) { const x = pos[i], y = pos[i+1] - 0.12, z = pos[i+2] - 0.05, l = Math.hypot(x, y, z) || 1, a = N[i] + 1.1 * x / l, b = N[i+1] + 1.1 * y / l, c = N[i+2] + 1.1 * z / l, q = Math.hypot(a, b, c) || 1; N[i] = a / q; N[i+1] = b / q; N[i+2] = c / q; }
  hairMesh = new THREE.Mesh(g, new THREE.MeshStandardMaterial({vertexColors: true, roughness: .62, metalness: 0, side: THREE.DoubleSide})); hairMesh.matrixAutoUpdate = false; hairMesh.frustumCulled = false;
  HEAD.K = Float32Array.from(f(m.shade, Uint8Array), v => v / 255); HEAD.kc = m.color; scene.add(hairMesh); $('t_hair').hidden = false; hairShow(hairOn);
}
function hairShow(on) { hairOn = on; if (hairMesh) hairMesh.visible = on && body.visible; update(); }
function hairUpdate(R, o, m, w, c) {   // 머리와 같은 옮김: q = R(p - j), 자리 = q + o + m + w × (q - c)
  if (!hairMesh) return; const W = [[1, -w[2], w[1]], [w[2], 1, -w[0]], [-w[1], w[0], 1]], A = mm(W, R), t = sub(add(add(o, m), c), mv(W, c));
  hairMesh.matrix.set(A[0][0], A[0][1], A[0][2], t[0], A[1][0], A[1][1], A[1][2], t[1], A[2][0], A[2][1], A[2][2], t[2], 0, 0, 0, 1); hairMesh.matrixWorldNeedsUpdate = true;
}
