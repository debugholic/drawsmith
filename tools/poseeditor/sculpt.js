// ---------- 메시 당기기 붓 ----------
// 몸을 끌면 붓 둘레 정점이 부드럽게 따라옴. 당긴 값은 쉬는 자세 기준으로 두고, 근육 층을 얹은 뒤 뼈 회전을 따라 더함 (자세를 바꿔도 따라감).
// 근육 층 앞에 넣으면 살 고르기가 당긴 모양을 지워 버려서 뒤에 더함. 몸 파일에 넣으면 근육 자료가 그 모양을 바탕으로 다시 계산됨.
// 저장하면 원래 정점 번호와 몸 단위로 된 target 줄 글이 나옴 (몸 파일 targets에 넣는 형식).
let SC = null, SC_V0 = null, SC_PAR = null, scOn = false, scDrag = null, scUndo = [], scMir = null, SC_BASE = null;
const scKey = () => { if (!MESH) return ''; let h = 0; for (let i = 0; i < 3 * MESH.count; i++) h += SC_V0[i] * (i % 7 + 1);
  let b = 0; const BS = [MUS && MUS.base, ...((MUS && MUS.bases) || [])].filter(B => B), BD = BS.length ? BS[0].D : null; for (const B of BS) for (let i = 0; i < 3 * MESH.count; i++) b += B.D[i] * (i % 5 + 1);
  return 'sculpt_' + MESH.count + '_' + h.toFixed(3) + (BD ? '_base' + b.toFixed(3) : ''); };   // 몸 메시가 바뀌면 다른 열쇠, 기본 겉모양이 들어간 몸은 그 위에 당긴 값만 따로 (기본 겉모양에 당긴 값을 넣고 나면 옛 당긴 값이 두 번 얹히지 않게 기본 겉모양도 열쇠에 넣음)
function sculptInit() {
  if (!MESH || SC) return;
  const nb = MESH.count, nt = MESH.total, FP = MUS && MUS.fine ? MUS.fine.P : null;
  SC = new Float32Array(3 * nt); SC_V0 = new Float32Array(3 * nt); SC_V0.set(MESH.V);
  SC_PAR = new Int32Array(nt); for (let i = 0; i < nb; i++) SC_PAR[i] = i;
  for (let j = 0; j < nt - nb; j++) { const a = FP[2*j], b = FP[2*j+1], k = nb + j; SC_PAR[k] = SC_PAR[a]; for (let c = 0; c < 3; c++) SC_V0[3*k+c] = 0.5 * (SC_V0[3*a+c] + SC_V0[3*b+c]); }   // 잘게 나눈 정점: 두 부모 가운데 (부모가 먼저 나눈 정점일 수도 있어 차례로), 뼈는 맨 처음 원래 정점을 따름
  // 좌우 짝: 원래 정점은 쉬는 자세에서 x를 뒤집은 자리에 가장 가까운 정점, 잘게 나눈 정점은 두 부모의 짝으로 된 정점
  const V = MESH.V, cell = 0.05, grid = new Map(), key = (x, y, z) => Math.floor(x / cell) + ',' + Math.floor(y / cell) + ',' + Math.floor(z / cell);
  for (let i = 0; i < nb; i++) { const k = key(V[3*i], V[3*i+1], V[3*i+2]); if (!grid.has(k)) grid.set(k, []); grid.get(k).push(i); }
  scMir = new Int32Array(nt).fill(-1);
  for (let i = 0; i < nb; i++) {
    const x = -V[3*i], y = V[3*i+1], z = V[3*i+2], cx = Math.floor(x / cell), cy = Math.floor(y / cell), cz = Math.floor(z / cell); let bd = 0.01, bj = -1;
    for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) for (let c = -1; c <= 1; c++) for (const j of grid.get((cx + a) + ',' + (cy + b) + ',' + (cz + c)) || []) {
      const d = Math.hypot(V[3*j] - x, V[3*j+1] - y, V[3*j+2] - z); if (d < bd) { bd = d; bj = j; } }
    scMir[i] = bj;
  }
  if (FP) { const pk = (a, b) => a < b ? a * 65536 + b : b * 65536 + a, byP = new Map();
    for (let j = 0; j < nt - nb; j++) byP.set(pk(FP[2*j], FP[2*j+1]), nb + j);
    for (let j = 0; j < nt - nb; j++) { const a = scMir[FP[2*j]], b = scMir[FP[2*j+1]]; if (a >= 0 && b >= 0) scMir[nb + j] = byP.get(pk(a, b)) ?? -1; } }
  try { const t = localStorage.getItem(scKey()); if (t) { scRead(t, true); setMsg('지난번에 당긴 메시를 불러왔습니다'); } } catch {}
}
function scApply() { update(); }
const SC_NIP_FILL = 150;   // 젖꼭지 자리 메우는 횟수
function scBases() {   // 근육 자료에 든 기본 겉모양들 (쉬는 자세 기준 정점 옮김, 저마다 근육량·체지방에 따른 무게): 잘게 나눈 정점은 두 부모 가운데
  if (!MUS || !MESH) return []; if (SC_BASE) return SC_BASE;
  const nb = MESH.count, nt = MESH.total, FP = MUS.fine ? MUS.fine.P : null;
  SC_BASE = [MUS.base, ...(MUS.bases || [])].filter(B => B).map(B => { const X = new Float32Array(3 * nt); X.set(B.D.subarray(0, 3 * nb));
    // 젖꼭지는 맨 마지막에 몸 메시 그대로 얹음: 겉모양이 젖꼭지 둘레에서 따로 움직인 몫(둘레만 꺼지거나 솟아 생긴 분화구·원뿔)은 둘레 값으로 메워 통째로 실어 감
    if (MUS.ride) musSmooth(X, SC_NIP_FILL, MUS.ride.M);
    if (B.F && B.F.length === 3 * (nt - nb)) X.set(B.F, 3 * nb);   // F: 잘게 나눈 정점의 값까지 실어 온 겉모양 (뱃살이 접혀 겹치는 자리처럼 원래 메시 간격보다 좁게 꺾이는 모양)
    else for (let j = 0; FP && j < nt - nb; j++) for (let c = 0; c < 3; c++) X[3*(nb+j)+c] = 0.5 * (X[3*FP[2*j]+c] + X[3*FP[2*j+1]+c]);
    return {B, X}; });
  return SC_BASE;
}
const scW = B => Math.max(0, Math.min(1, B.c + B.m * (MUSC - 1) + B.f * (1 - FAT)));
function scPost(X) {   // 근육 층·잘게 나누기 다음 (잘게 나눈 정점도 제 값으로 부드럽게): 쉬는 자세 기준 당긴 값을 뼈 회전으로 돌려 더함
  const BL = [MUS && MUS.base, ...((MUS && MUS.bases) || [])].some(B => B && scW(B) > 0) ? scBases().map(o => ({X: o.X, w: scW(o.B)})).filter(o => o.w > 0) : [];
  if (BL.length && !SC) sculptInit();
  if (!SC) return; let TS = null; const RC = new Map();
  for (let i = 0; i < MESH.total; i++) { let x = SC[3*i], y = SC[3*i+1], z = SC[3*i+2]; for (const o of BL) { x += o.w * o.X[3*i]; y += o.w * o.X[3*i+1]; z += o.w * o.X[3*i+2]; } if (!x && !y && !z) continue;
    if (!TS) TS = boneT().TS; const pi = SC_PAR[i]; let R = RC.get(pi); if (!R) { R = scRot(pi, TS); RC.set(pi, R); }
    X[3*i] += R[0][0]*x + R[0][1]*y + R[0][2]*z; X[3*i+1] += R[1][0]*x + R[1][1]*y + R[1][2]*z; X[3*i+2] += R[2][0]*x + R[2][1]*y + R[2][2]*z; }
}
function scText() {
  const ex = MESH.extra || {}, vid = ex.vid, u = ex.unit || 1, L = ['# drawsmith 편집기 메시 당기기 (몸 단위)'];
  for (let i = 0; i < MESH.count; i++) { const x = SC[3*i], y = SC[3*i+1], z = SC[3*i+2]; if (Math.abs(x) + Math.abs(y) + Math.abs(z) < 1e-6) continue;
    L.push(`${vid ? vid[i] : i} ${(x * u).toFixed(5)} ${(y * u).toFixed(5)} ${(z * u).toFixed(5)}`); }
  return L.join('\n') + '\n';
}
function scRead(t, quiet) {
  const ex = MESH.extra || {}, vid = ex.vid, u = ex.unit || 1, inv = new Map(); if (vid) vid.forEach((v, i) => inv.set(v, i));
  SC.fill(0); let k = 0;
  for (const line of t.split('\n')) { const p = line.trim().split(/\s+/); if (p.length !== 4 || line.startsWith('#')) continue;
    const i = vid ? inv.get(+p[0]) : +p[0]; if (i === undefined || i < 0 || i >= MESH.count) continue;
    SC[3*i] = +p[1] / u; SC[3*i+1] = +p[2] / u; SC[3*i+2] = +p[3] / u; k++; }
  const FP = MUS && MUS.fine ? MUS.fine.P : null, nb = MESH.count;
  for (let j = 0; FP && j < MESH.total - nb; j++) for (let c = 0; c < 3; c++) SC[3*(nb+j)+c] = 0.5 * (SC[3*FP[2*j]+c] + SC[3*FP[2*j+1]+c]);
  scApply(); if (!quiet) setMsg(`당긴 값 ${k}개 정점을 불러왔습니다`);
}
function scStore() { try { localStorage.setItem(scKey(), scText()); } catch {} }
const scSm = (a, b, v) => { const t = Math.max(0, Math.min(1, (v - a) / (b - a))); return t * t * (3 - 2 * t); };
function scLock(i) {   // 젖꼭지 고정: 젖꼭지 표시 정점 둘레(쉬는 자세 거리)는 안 움직임
  if (!$('sc_nip').checked) return 1; const lm = (MESH.extra || {}).lm || {}; let f = 1;
  for (const [k, j] of Object.entries(lm)) { if (!k.startsWith('nipple')) continue;
    const d = Math.hypot(SC_V0[3*i] - SC_V0[3*j], SC_V0[3*i+1] - SC_V0[3*j+1], SC_V0[3*i+2] - SC_V0[3*j+2]); f = Math.min(f, scSm(0.05, 0.1, d)); }
  return f;
}
function scRot(i, TS) {   // 이 정점을 움직이는 뼈 회전의 섞음 (세계 → 쉬는 자세로 되돌릴 때 전치로 씀)
  const K = MESH.K, R = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let k = 0; k < K; k++) { const w = MESH.BW[K*i+k]; if (!w) continue; const r = TS[MESH.BI[K*i+k]].R; for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) R[a][b] += w * r[a][b]; }
  return R;
}
stage.addEventListener('pointerdown', e => {
  if (!scOn || !MESH || !body || e.button === 2 || e.target !== cvs) return;
  const q = ndc(e); ray.setFromCamera(q.v, cam); const hit = ray.intersectObject(body)[0]; if (!hit) return;
  e.stopPropagation(); e.preventDefault(); sculptInit();
  const X = geo.attributes.position.array, Nn = geo.attributes.normal.array, p = hit.point, r = +$('sc_r').value, n = MESH.count, sel = [], TS = boneT().TS;
  const f = hit.face, vi = f.a, nt = MESH.total, RC = new Map();
  for (let i = 0; i < nt; i++) { const d = Math.hypot(X[3*i] - p.x, X[3*i+1] - p.y, X[3*i+2] - p.z); if (d >= r) continue;
    const w = Math.pow(1 - (d / r) * (d / r), 2) * scLock(i); if (w <= 1e-4) continue;
    const rot = k => { const pk = SC_PAR[k]; let R = RC.get(pk); if (!R) { R = scRot(pk, TS); RC.set(pk, R); } return R; };
    const j = scMir[i]; sel.push([i, w, rot(i), j, j >= 0 && j !== i ? rot(j) : null]); }
  const cn = new THREE.Vector3(); cam.getWorldDirection(cn); const up = new THREE.Vector3(0, 1, 0).applyQuaternion(cam.quaternion);
  scUndo.push(SC.slice()); if (scUndo.length > 40) scUndo.shift();
  scDrag = {sel, plane: new THREE.Plane().setFromNormalAndCoplanarPoint(cn, p), last: p.clone(), nrm: [Nn[3*vi], Nn[3*vi+1], Nn[3*vi+2]], up: [up.x, up.y, up.z]};
  orbit.enabled = false; cvs.setPointerCapture(e.pointerId);
}, true);
stage.addEventListener('pointermove', e => {
  if (!scDrag) return; e.stopPropagation(); const q = ndc(e); ray.setFromCamera(q.v, cam); const hit = new THREE.Vector3();
  if (!ray.ray.intersectPlane(scDrag.plane, hit)) return;
  let dw = [hit.x - scDrag.last.x, hit.y - scDrag.last.y, hit.z - scDrag.last.z]; scDrag.last = hit;
  const s = +$('sc_s').value;
  if ($('sc_mode').value === 'puff') { const a = dot(dw, scDrag.up); dw = mul(scDrag.nrm, a); }   // 부풀리기: 화면 위로 끌면 겉면 바깥으로
  const mir = $('sc_mir').checked, X = geo.attributes.position.array;
  // 끄는 동안은 화면의 정점만 바로 옮김 (전체 다시 계산은 놓을 때 한 번)
  const mv = (R, k, d) => { X[3*k] += R[0][0]*d[0] + R[0][1]*d[1] + R[0][2]*d[2]; X[3*k+1] += R[1][0]*d[0] + R[1][1]*d[1] + R[1][2]*d[2]; X[3*k+2] += R[2][0]*d[0] + R[2][1]*d[1] + R[2][2]*d[2]; };
  for (const [i, w, R, j, Rj] of scDrag.sel) {
    const q = s * w, d = [q * (R[0][0]*dw[0] + R[1][0]*dw[1] + R[2][0]*dw[2]), q * (R[0][1]*dw[0] + R[1][1]*dw[1] + R[2][1]*dw[2]), q * (R[0][2]*dw[0] + R[1][2]*dw[1] + R[2][2]*dw[2])];
    SC[3*i] += d[0]; SC[3*i+1] += d[1]; SC[3*i+2] += d[2]; mv(R, i, d);
    if (mir && Rj) { const dm = [-d[0], d[1], d[2]]; SC[3*j] += dm[0]; SC[3*j+1] += dm[1]; SC[3*j+2] += dm[2]; mv(Rj, j, dm); }
  }
  musRoundUp(X); geo.attributes.position.needsUpdate = true; geo.computeVertexNormals(); musRoundNr(geo.attributes.normal.array); need = true;
}, true);
const scUp = e => { if (!scDrag) return; e.stopPropagation(); scDrag = null; orbit.enabled = true; scApply(); scStore(); };
stage.addEventListener('pointerup', scUp, true); stage.addEventListener('pointercancel', scUp, true);
$('t_sculpt').onclick = () => { scOn = !scOn; $('t_sculpt').classList.toggle('on', scOn); $('scbox').hidden = !scOn; if (scOn) { sculptInit(); hidden = true; select(null); } need = true; };
$('sc_undo').onclick = () => { if (!scUndo.length) return; SC.set(scUndo.pop()); scApply(); scStore(); };
$('sc_clear').onclick = () => { if (!SC) return; scUndo.push(SC.slice()); SC.fill(0); scApply(); scStore(); setMsg('당긴 메시를 모두 되돌렸습니다'); };
for (const id of ['sc_r', 'sc_s']) { const el = $(id), o = $(id + '_o'); el.addEventListener('input', () => o.textContent = (+el.value).toFixed(2)); }
$('sc_save').onclick = async () => {
  if (!SC) return; const t = scText(), n = t.split('\n').length - 2;
  if (db) { try { await db.doc('poses/sculpt_main').set({sculpt: t, key: scKey(), updated: new Date().toISOString()}); setMsg(`당긴 값(${n}개 정점)을 저장했습니다`); return; } catch (e) { setMsg('저장하지 못했습니다: ' + String(e && e.message || e).slice(0, 60)); } }
  const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([t], {type: 'text/plain'})); a.download = 'sculpt.target'; a.click(); setMsg(`당긴 값(${n}개 정점)을 파일로 내려받았습니다`);
};
$('sc_load').onchange = async e => { const f = e.target.files[0]; if (!f) return; sculptInit(); scUndo.push(SC.slice()); scRead(await f.text()); scStore(); e.target.value = ''; };
if (window.__pe) window.__pe.sculpt = {get SC() { return SC; }, text: () => SC && scText(), read: t => { sculptInit(); scRead(t); }};
