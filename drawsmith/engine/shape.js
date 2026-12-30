// ---------- 겉모양 얹기 ----------
// 근육 자료에 든 겉모양(base·bases)과 당긴 값(SC, 편집기 붓)을 쉬는 자세 기준으로 두고 뼈 회전을 따라 더함.
let SC = null, SC_V0 = null, SC_PAR = null, SC_BASE = null;
function shapeInit() {
  const nb = MESH.count, nt = MESH.total, FP = MUS && MUS.fine ? MUS.fine.P : null;
  SC = new Float32Array(3 * nt); SC_V0 = new Float32Array(3 * nt); SC_V0.set(MESH.V);
  SC_PAR = new Int32Array(nt); for (let i = 0; i < nb; i++) SC_PAR[i] = i;
  for (let j = 0; j < nt - nb; j++) { const a = FP[2*j], b = FP[2*j+1], k = nb + j; SC_PAR[k] = SC_PAR[a]; for (let c = 0; c < 3; c++) SC_V0[3*k+c] = 0.5 * (SC_V0[3*a+c] + SC_V0[3*b+c]); }   // 잘게 나눈 정점: 두 부모 가운데 (부모가 먼저 나눈 정점일 수도 있어 차례로), 뼈는 맨 처음 원래 정점을 따름
}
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
const scW = B => Math.max(0, Math.min(1, Math.min(B.top || 1e9, B.c + B.m * (MUSC - 1)) + B.f * (1 - FAT)));   // top: 근육량 쪽 무게의 윗막음. 없으면 근육이 아주 클 때 체지방으로 거두는 몫을 이김
function scPost(X, last = false) {   // 근육 층·잘게 나누기 다음 (잘게 나눈 정점도 제 값으로 부드럽게): 쉬는 자세 기준 당긴 값을 뼈 회전으로 돌려 더함
  // last: 마지막 고르기까지 끝난 살에 얹는 겉모양 (bases의 last. 고르기가 남긴 잔물결을 펴는 겹). 당긴 값과 나머지 겉모양은 고르기 앞에서 얹음
  const on = B => B && !!B.last === last && scW(B) > 0, BL = [MUS && MUS.base, ...((MUS && MUS.bases) || [])].some(on) ? scBases().filter(o => on(o.B)).map(o => ({X: o.X, w: scW(o.B)})) : [];
  if (last && !BL.length) return;
  if (BL.length && !SC) (typeof sculptInit === 'function' ? sculptInit : shapeInit)();   // 편집기에서는 지난번에 당긴 값까지 불러옴
  if (!SC) return; let TS = null; const RC = new Map();
  for (let i = 0; i < MESH.total; i++) { let x = 0, y = 0, z = 0; if (!last) { x = SC[3*i]; y = SC[3*i+1]; z = SC[3*i+2]; } for (const o of BL) { x += o.w * o.X[3*i]; y += o.w * o.X[3*i+1]; z += o.w * o.X[3*i+2]; } if (!x && !y && !z) continue;
    if (!TS) TS = boneT().TS; const pi = SC_PAR[i]; let R = RC.get(pi); if (!R) { R = scRot(pi, TS); RC.set(pi, R); }
    X[3*i] += R[0][0]*x + R[0][1]*y + R[0][2]*z; X[3*i+1] += R[1][0]*x + R[1][1]*y + R[1][2]*z; X[3*i+2] += R[2][0]*x + R[2][1]*y + R[2][2]*z; }
}
function scRot(i, TS) {   // 이 정점을 움직이는 뼈 회전의 섞음 (세계 → 쉬는 자세로 되돌릴 때 전치로 씀)
  const K = MESH.K, R = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let k = 0; k < K; k++) { const w = MESH.BW[K*i+k]; if (!w) continue; const r = TS[MESH.BI[K*i+k]].R; for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) R[a][b] += w * r[a][b]; }
  return R;
}
// 구멍을 메운 자리 (자료 fine.fill): 안쪽 점(I)을 어느 자세에서나 둘레 점(J)의 살을 이어 놓음. 점마다 둘레의 몫 W(더하면 1)로 섞고, 선 자세에서 모자라던 만큼(D)을 뼈가 돈 대로 더함.
// 메운 점은 근육과 살의 자료가 없어 따로 움직이면 자세마다 흉터가 섬
function fillHoles(X) {
  const L = MUS && MUS.fine ? MUS.fine.fill : null; if (!L || !L.length) return; if (!SC_PAR || SC_PAR.length !== MESH.total) (typeof sculptInit === 'function' ? sculptInit : shapeInit)(); const TS = boneT().TS, RC = new Map();
  for (const {I, J, W, D} of L) { const Y = new Float32Array(3 * J.length); for (let k = 0; k < J.length; k++) for (let c = 0; c < 3; c++) Y[3*k+c] = X[3*J[k]+c];
    for (let i = 0; i < I.length; i++) { let x = 0, y = 0, z = 0; for (let k = 0, o = i * J.length; k < J.length; k++) { const w = W[o+k]; x += w * Y[3*k]; y += w * Y[3*k+1]; z += w * Y[3*k+2]; }
      const p = SC_PAR[I[i]]; let R = RC.get(p); if (!R) { R = scRot(p, TS); RC.set(p, R); } const d = mv(R, [D[3*i], D[3*i+1], D[3*i+2]]), q = 3 * I[i]; X[q] = x + d[0]; X[q+1] = y + d[1]; X[q+2] = z + d[2]; } }
}
