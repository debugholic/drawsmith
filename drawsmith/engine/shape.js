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
const scW = B => Math.max(0, Math.min(1, B.c + B.m * (MUSC - 1) + B.f * (1 - FAT)));
function scPost(X) {   // 근육 층·잘게 나누기 다음 (잘게 나눈 정점도 제 값으로 부드럽게): 쉬는 자세 기준 당긴 값을 뼈 회전으로 돌려 더함
  const BL = [MUS && MUS.base, ...((MUS && MUS.bases) || [])].some(B => B && scW(B) > 0) ? scBases().map(o => ({X: o.X, w: scW(o.B)})).filter(o => o.w > 0) : [];
  if (BL.length && !SC) (typeof sculptInit === 'function' ? sculptInit : shapeInit)();   // 편집기에서는 지난번에 당긴 값까지 불러옴
  if (!SC) return; let TS = null; const RC = new Map();
  for (let i = 0; i < MESH.total; i++) { let x = SC[3*i], y = SC[3*i+1], z = SC[3*i+2]; for (const o of BL) { x += o.w * o.X[3*i]; y += o.w * o.X[3*i+1]; z += o.w * o.X[3*i+2]; } if (!x && !y && !z) continue;
    if (!TS) TS = boneT().TS; const pi = SC_PAR[i]; let R = RC.get(pi); if (!R) { R = scRot(pi, TS); RC.set(pi, R); }
    X[3*i] += R[0][0]*x + R[0][1]*y + R[0][2]*z; X[3*i+1] += R[1][0]*x + R[1][1]*y + R[1][2]*z; X[3*i+2] += R[2][0]*x + R[2][1]*y + R[2][2]*z; }
}
function scRot(i, TS) {   // 이 정점을 움직이는 뼈 회전의 섞음 (세계 → 쉬는 자세로 되돌릴 때 전치로 씀)
  const K = MESH.K, R = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let k = 0; k < K; k++) { const w = MESH.BW[K*i+k]; if (!w) continue; const r = TS[MESH.BI[K*i+k]].R; for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) R[a][b] += w * r[a][b]; }
  return R;
}
