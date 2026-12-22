// ---------- 머리·머리카락·표정 화면 (셈은 엔진 head.js) ----------
let headMesh = null, hairMesh = null, hairOn = true;
const getJson = async (url, what) => { const r = await fetch(url); if (!r.ok) throw new Error(what + ' ' + r.status); return r.json(); };
async function headLoad(url) {
  headData(await getJson(url, '머리 메시')); const H = HEAD, n = H.n, W = H.W;
  geo.setIndex(new THREE.BufferAttribute(headTris(geo.index.array), 1));
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(H.Y, 3)); g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(3 * n), 3)); g.setIndex(new THREE.BufferAttribute(H.T, 1));
  for (const [k, a] of Object.entries(geo.attributes)) if (k.startsWith('musTex')) { const c = a.itemSize, o = new Float32Array(c * n);   // 몸과 같은 결·밝기를 받게 (목에서 색이 갈리지 않게)
    for (let i = 0; i < n; i++) for (let v = 0; v < c; v++) o[c*i+v] = W[3*i] * a.array[c*H.I[3*i]+v] + W[3*i+1] * a.array[c*H.I[3*i+1]+v] + W[3*i+2] * a.array[c*H.I[3*i+2]+v]; g.setAttribute(k, new THREE.BufferAttribute(o, c)); }
  headMesh = new THREE.Mesh(g, body.material); headMesh.visible = body.visible; scene.add(headMesh); update();
}
function headView() {   // 셈한 자리를 화면에
  if (!headMesh) return; const g = headMesh.geometry; g.attributes.position.needsUpdate = true; g.computeVertexNormals(); g.computeBoundingSphere(); headNormals();
  if (hairMesh) { const {A, t} = HAIR; hairMesh.matrix.set(A[0][0], A[0][1], A[0][2], t[0], A[1][0], A[1][1], A[1][2], t[1], A[2][0], A[2][1], A[2][2], t[2], 0, 0, 0, 1); hairMesh.matrixWorldNeedsUpdate = true; if (HAIR.moved) { hairMesh.geometry.attributes.position.needsUpdate = true; HAIR.moved = false; } }
}
function headNormals() {   // 몸 메시 법선까지 셈한 뒤: 이음매 띠(N)는 몸 살의 법선을 받아 이은 자리의 밝기가 갈리지 않게
  const H = HEAD; if (!H || !H.N) return; const A = geo.attributes.normal.array, Z = headMesh.geometry.attributes.normal.array, {I, W, N} = H;
  for (let i = 0; i < H.n; i++) { const w = N[i]; if (!w) continue; const p = 3 * i; let x = 0, y = 0, z = 0; for (let k = 0; k < 3; k++) { const q = 3 * I[p+k], u = W[p+k]; x += u * A[q]; y += u * A[q+1]; z += u * A[q+2]; }
    x = w * x + (1 - w) * Z[p]; y = w * y + (1 - w) * Z[p+1]; z = w * z + (1 - w) * Z[p+2]; const l = Math.hypot(x, y, z) || 1; Z[p] = x / l; Z[p+1] = y / l; Z[p+2] = z / l; }
  headMesh.geometry.attributes.normal.needsUpdate = true;
}
function headPaint(col) {   // col(정점의 관절 번호) → 색. 눈은 제 색 그대로
  const H = HEAD; if (!H) return; const c = headMesh.geometry.attributes.color.array;
  for (let i = 0; i < H.n; i++) { const k = H.S[i] ? col(MESH.PJ[H.I[3*i]]) : null; const h = k && H.K && hairOn ? H.K[i] : 0, a = H.A ? H.A[i] : 1; for (let v = 0; v < 3; v++) c[3*i+v] = !k ? H.C[3*i+v] : a * (h ? k[v] + h * (H.kc[v] - k[v]) : k[v]); }   // A: 콧구멍·귓속처럼 빛이 덜 드는 자리
  headMesh.geometry.attributes.color.needsUpdate = true;
}
// ---------- 머리카락 (고를 수 있음, build.py --hair) ----------
// 자료: 가닥 묶음 groups (seg 마디짜리 세모 기둥 + 끝점, 선 자세 좌표)와 머리 정점마다 두피가 어두워지는 몫 shade. 머리를 따라 통째로 움직임.
async function exprLoad(url) { exprData(await getJson(url, '표정')); facePanel(); update(); }
const faceShow = () => { headUpdate(geo.attributes.position.array); headView(); need = true; };   // 표정만 바뀌면 몸은 다시 안 셈
function facePanel() {
  const box = $('facebox'); if (!box || !EXPR) return; box.hidden = false; const side = () => $('fc_side').value;
  $('fc_type').innerHTML = HEAD.FC.length > 1 ? HEAD.FC.map((a, i) => `<button data-i="${i}" class="${i === FACE ? 'on' : ''}">${a.name}</button>`).join('') : '';
  for (const b of $('fc_type').children) b.onclick = () => { FACE = +b.dataset.i; for (const o of $('fc_type').children) o.classList.toggle('on', o === b); faceShow(); };
  $('fc_set').innerHTML = Object.keys(FACES_SET).map(k => `<button data-k="${k}">${k}</button>`).join('');
  for (const b of $('fc_set').children) b.onclick = () => { push(); for (const k of Object.keys(pose.values || {})) if (k.startsWith('face.') && !k.startsWith('face.gaze')) delete pose.values[k];
    for (const [k, v] of Object.entries(FACES_SET[b.dataset.k])) for (const q of faceKeys(k)) setFace(q, v); faceShow(); faceSliders(); };
  const row = (id, label, lo, hi) => `<div class="sl"><span>${label}</span><input type="range" data-k="${id}" min="${lo}" max="${hi}" step="1" value="0" aria-label="${label}"><output>0</output></div>`;
  $('fc_gaze').innerHTML = row('gazeX', '눈동자 좌우 (왼쪽 +)', -GAZE_X, GAZE_X) + row('gazeY', '눈동자 위아래 (위 +)', GAZE_Y[0], GAZE_Y[1]);
  $('fc_rows').innerHTML = FACE_KO.map(([t, g]) => `<p class="hint" style="margin:8px 0 2px">${t}</p>` + Object.entries(g).filter(([k]) => EXPR[k] || EXPR[k + '_L']).map(([k, l]) => row(k, l, 0, 100)).join('')).join('');
  for (const el of box.querySelectorAll('input[type=range]')) { const k = el.dataset.k, gz = k.startsWith('gaze'); el.onpointerdown = () => push(); el.onkeydown = e => { if (/^(Arrow|Page|Home|End)/.test(e.key) && !e.repeat) push(); };
    el.oninput = () => { for (const q of gz ? [k] : faceKeys(k, side())) setFace(q, +el.value); el.nextElementSibling.textContent = el.value; faceShow(); }; }
  $('fc_side').onchange = faceSliders; faceSliders();
}
function faceSliders() {   // 막대를 자세 값에 맞춤
  const box = $('facebox'); if (!box || !EXPR) return;
  for (const el of box.querySelectorAll('input[type=range]')) { const k = el.dataset.k, q = k.startsWith('gaze') ? [k] : faceKeys(k, $('fc_side').value), v = Math.max(...q.map(faceV).map(x => k.startsWith('gaze') ? x : Math.max(0, x))); el.value = v; el.nextElementSibling.textContent = Math.round(v); }
}
async function hairLoad(url) {
  hairData(await getJson(url, '머리카락'));
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(HAIR.X, 3)); g.setAttribute('color', new THREE.BufferAttribute(HAIR.C, 3)); g.setIndex(new THREE.BufferAttribute(HAIR.T, 1)); g.computeVertexNormals();
  // 법선: 가닥 제 면과 머리 바깥쪽을 반씩 (가닥마다 번쩍거리지 않고 머리 덩어리의 밝고 어두움이 보이게)
  const N = g.attributes.normal.array; for (let i = 0; i < N.length; i += 3) { const x = HAIR.X0[i], y = HAIR.X0[i+1] - 0.12, z = HAIR.X0[i+2] - 0.05, l = Math.hypot(x, y, z) || 1, a = N[i] + 1.1 * x / l, b = N[i+1] + 1.1 * y / l, c = N[i+2] + 1.1 * z / l, q = Math.hypot(a, b, c) || 1; N[i] = a / q; N[i+1] = b / q; N[i+2] = c / q; }
  hairMesh = new THREE.Mesh(g, new THREE.MeshStandardMaterial({vertexColors: true, roughness: .62, metalness: 0, side: THREE.DoubleSide})); hairMesh.matrixAutoUpdate = false; hairMesh.frustumCulled = false;
  scene.add(hairMesh); $('t_hair').hidden = false; hairShow(hairOn);
}
function hairShow(on) { hairOn = on; if (hairMesh) hairMesh.visible = on && body.visible; update(); }
