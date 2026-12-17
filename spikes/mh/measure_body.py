"""몸 메시 점검 (spike): 서 있는 기준 자세에서 무릎 치우침, 어깨 윗선 기울기, 가슴 돌출, 가슴 아래 꺾임을 잰다.
usage: python measure_body.py <골격 체형 파일> <서 있는 자세 파일> <몸 파일> [--style 화풍 파일]
단위는 골격 단위(H). 기준값은 아트 담당 규칙이 정하고, 여기서는 재기만 한다."""
import argparse, json, subprocess, sys, math, os, tempfile, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("skeleton_body"); ap.add_argument("pose"); ap.add_argument("body"); ap.add_argument("--style")
A = ap.parse_args()
D = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
tmp = os.path.join(tempfile.mkdtemp(), "m")
env = dict(os.environ, PYTHONPATH=D); py = sys.executable
body, pose = A.body, A.pose
arg = [A.skeleton_body, pose]; st = (["--style", A.style] if A.style else []) + ["--scale", "100", "--origin", "0", "0"]
subprocess.run([py, '-m', 'drawsmith', 'body', *arg, body, *st, '-o', tmp + 'm.json'], env=env, check=True, capture_output=True)
subprocess.run([py, '-m', 'drawsmith', 'skeleton', *arg, *st, '-o', tmp + 's.json'], env=env, check=True, capture_output=True)
MJ = json.load(open(tmp + 'm.json')); V = np.array(MJ['vertices']); BN = MJ['bones']; TB = np.array([BN[i].split('.')[0].rstrip('0123456789') in ('spine', 'neck', 'clavicle', 'shoulder', 'upperarm', 'breast') for i in MJ['vertex_bone']]); J = {j['name']: np.array(j['position']) for j in json.load(open(tmp + 's.json'))['joints']}
g = V[:, 1].min(); V[:, 1] -= g
for k in J: J[k] = J[k] - [0, g, 0]
out = {}
# 무릎 치우침 (왼쪽, 몸 바깥 +x)
hip, kn, an = J['hip.left'], J['knee.left'], J['ankle.left']
t = (kn[1] - hip[1]) / (an[1] - hip[1]); line_x = hip[0] + t * (an[0] - hip[0])
sel = V[(abs(V[:, 1] - kn[1]) < 0.08) & (V[:, 0] > 0.05)]
out['knee_offset_H'] = round(float(sel[:, 0].mean() - line_x), 3)
# 어깨 기울기: 앞에서 본 윗선, x 0.25H → 어깨 관절 x
def top(x): s = V[TB & (abs(V[:, 0] - x) < 0.02)]; s = s[s[:, 1] > J['chest'][1]]; return s[:, 1].max()
xs = J['shoulder.left'][0]; xx = np.arange(0.3, xs + 0.15 + 1e-9, 0.025); yy = np.array([top(x) for x in xx])
out['shoulder_slope_deg'] = round(math.degrees(-math.atan(np.polyfit(xx, yy, 1)[0])), 1)   # 목 옆(0.3H)~어깨 끝(관절+0.15H) 윗선 직선 맞춤
# 가슴 돌출: 가슴 띠 앞 끝 - 배 띠 앞 끝
front = lambda a, b: V[(V[:, 1] > a) & (V[:, 1] < b) & (abs(V[:, 0]) < 0.6)][:, 2].max()
out['chest_proj_H'] = round(float(front(4.7, 5.3) - front(4.0, 4.4)), 3)
# 가슴 아래 꺾임: 젖꼭지 줄(x 0.2~0.45)에서 옆 윤곽 z(y), 가장 나온 곳과 0.15H 아래의 차 (클수록 처진 둔덕)
col = V[(V[:, 0] > 0.2) & (V[:, 0] < 0.45) & (V[:, 1] > 4.3) & (V[:, 1] < 5.4)]
ys = np.arange(4.3, 5.4, 0.025); zs = np.array([col[abs(col[:, 1] - y) < 0.0125][:, 2].max() if (abs(col[:, 1] - y) < 0.0125).any() else np.nan for y in ys])
i = np.nanargmax(zs); yb = ys[i] - 0.15; zb = zs[np.argmin(abs(ys - yb))]
out['pec_peak_y_H'] = round(float(ys[i]), 2); out['pec_undercut_H'] = round(float(zs[i] - zb), 3)
print(json.dumps(out, ensure_ascii=False))
for f in ('m.json', 's.json'): os.remove(tmp + f)
