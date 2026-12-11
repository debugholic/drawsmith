import numpy as np, time
from PIL import Image
W,H=600,900
rng=np.random.default_rng(0)
# 20 round-cone-ish capsules roughly forming a figure
P=[]
def cap(a,b,r1,r2): P.append((np.array(a,float),np.array(b,float),r1,r2))
cap([0,4.6,0],[0,3.4,0.05],0.55,0.45)   # ribcage-ish
cap([0,3.4,0.05],[0,2.6,0],0.42,0.5)    # waist->pelvis
cap([0,6.6,0],[0,6.0,0.05],0.42,0.36)   # head
cap([0,5.6,0],[0,5.2,0],0.18,0.2)       # neck
for s in (-1,1):
    cap([0.85*s,5.0,0],[1.1*s,3.8,0.3],0.22,0.17); cap([1.1*s,3.8,0.3],[1.2*s,2.9,0.6],0.17,0.11)
    cap([0.5*s,2.5,0],[0.6*s,0.6,0.2],0.34,0.22); cap([0.6*s,0.6,0.2],[0.6*s,-1.0,0],0.23,0.13)
def sdf(p):
    k=0.25; d=None
    for a,b,r1,r2 in P:
        ba=b-a; pa=p-a; h=np.clip((pa@ba)/(ba@ba),0,1)
        di=np.linalg.norm(pa-h[:,None]*ba,axis=1)-(r1+(r2-r1)*h)
        if d is None: d=di
        else:
            hh=np.clip(0.5+0.5*(di-d)/k,0,1); d=di*(1-hh)+d*hh-k*hh*(1-hh)
    return d
cam=np.array([3.0,3.0,12.0]); tgt=np.array([0,2.8,0])
f=tgt-cam; f/=np.linalg.norm(f); r=np.cross(f,[0,1,0]); r/=np.linalg.norm(r); u=np.cross(r,f)
ys,xs=np.mgrid[0:H,0:W]; fov=0.42
dx=(xs-W/2)/H*2*np.tan(fov); dy=-(ys-H/2)/H*2*np.tan(fov)
D=(f+dx[...,None]*r+dy[...,None]*u).reshape(-1,3); D/=np.linalg.norm(D,axis=1)[:,None]
t=np.full(len(D),8.0); act=np.arange(len(D)); hit=np.zeros(len(D),bool)
t0=time.time()
for i in range(80):
    p=cam+D[act]*t[act,None]; d=sdf(p)
    t[act]+=d; h=d<1e-3; hit[act[h]]=True
    act=act[(~h)&(t[act]<20)]
    if len(act)==0: break
dt=time.time()-t0
depth=np.where(hit,t,0).reshape(H,W)
print(f"{W}x{H} steps={i+1} time={dt:.2f}s hit={hit.mean():.3f}")
m=hit.reshape(H,W)
# contour = silhouette + depth discontinuity
e=np.zeros_like(m)
e[1:,:]|=m[1:,:]!=m[:-1,:]; e[:,1:]|=m[:,1:]!=m[:,:-1]
Image.fromarray(np.where(e,0,255).astype(np.uint8)).save('/tmp/sdfbench/sil.png')
d1=time.time(); sdf(cam+D[:1]*10); 
