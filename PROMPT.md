import numpy as np, cv2, json, struct, os
from scipy.interpolate import PchipInterpolator as P1
src=cv2.imread('src.png')
H,W=src.shape[:2]
def poly(*pts):
    m=np.zeros((H,W),np.uint8)
    for p in pts: cv2.fillPoly(m,[np.array(p,np.int32)],255)
    return m
def ell(cx,cy,a,b):
    m=np.zeros((H,W),np.uint8); cv2.ellipse(m,(cx,cy),(a,b),0,0,360,255,-1); return m
allm=np.zeros((H,W),np.uint8)
cv2.rectangle(allm,(225,60),(815,1455),255,-1)
def bgmodel():
    out=np.zeros((H,W,3),np.float32)
    xs=np.r_[20:200,840:1004]
    for y in range(H):
        for c in range(3):
            out[y,:,c]=np.polyval(np.polyfit(xs,src[y,xs,c].astype(float),2),np.arange(W))
    return cv2.GaussianBlur(out,(1,15),0)
diff=np.linalg.norm(src.astype(np.float32)-bgmodel(),axis=2)
fg=((diff>26)*255).astype(np.uint8)
fg=cv2.morphologyEx(fg,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
lett=poly([(234,792),(250,762),(268,780),(280,745),(318,745),(345,768),(420,775),(520,780),(640,775),(680,768),(716,748),(748,755),(752,778),(785,766),(805,810),(790,830),(775,865),(740,878),(700,868),(665,893),(610,885),(575,915),(535,900),(520,880),(460,897),(420,880),(380,872),(330,878),(305,850),(270,838),(240,832)])
cheese=poly([(251,950),(266,925),(330,905),(420,884),(515,877),(610,884),(690,900),(762,935),(778,968),(762,975),(745,958),(660,975),(580,1010),(535,1045),(505,1045),(445,1005),(360,968),(285,945),(266,963),(252,962)])
tom=poly([(309,690),(318,668),(350,652),(420,640),(510,635),(610,641),(680,655),(716,675),(721,690),(720,730),(690,752),(620,771),(520,776),(420,766),(350,748),(312,724)])
ket=poly([(294,1192),(310,1170),(350,1155),(420,1148),(600,1148),(680,1156),(722,1175),(737,1198),(720,1226),(660,1252),(580,1276),(500,1278),(440,1272),(400,1250),(340,1235),(305,1215)])
masks={
 'topbun':poly([(255,80),(780,80),(780,325),(255,325)])&fg,
 'mustard':poly([(262,348),(760,348),(760,415),(262,415)])&fg,
 'pickle0':poly([(253,425),(432,425),(432,528),(253,528)])&fg,
 'pickle1':poly([(434,430),(605,430),(605,540),(434,540)])&fg,
 'pickle2':poly([(604,425),(788,425),(788,522),(604,522)])&fg,
 'onion0':poly([(268,538),(500,538),(503,590),(500,638),(268,638)])&fg,
 'onion1':poly([(505,534),(763,534),(763,638),(505,638),(501,590)])&fg,
 'tomato':tom&fg,
 'lettuce':lett&~tom&fg,
 'cheese':cheese&~lett&fg,
 'patty':poly([(258,965),(770,965),(770,1165),(258,1165)])&fg&~cv2.dilate(cheese,np.ones((5,5),np.uint8)),
 'ketchup':ket&fg&~cv2.dilate(cv2.imread('src.png',0)*0+poly([(258,1100),(300,1130),(360,1150),(450,1160),(515,1163),(600,1152),(700,1135),(770,1100),(770,1000),(258,1000)]),np.ones((3,3),np.uint8)),
 'botbun':poly([(255,1225),(770,1225),(770,1450),(255,1450)])&fg&~cv2.dilate(ket,np.ones((7,7),np.uint8)),
}
for k,(cx,cy,a,b) in enumerate([(388,578,116,35),(631,575,127,36)]):
    m=cv2.ellipse(np.zeros((H,W),np.uint8),(cx,cy),(a,b),0,0,360,255,-1)
    m|=np.roll(m,20,0)
    m&=~cv2.ellipse(np.zeros((H,W),np.uint8),(cx,cy+3),(a-24,b-11),0,0,360,255,-1)
    masks['onion%d'%k]=m
for k in masks:
    if not k.startswith('onion'):
        cs,_=cv2.findContours(masks[k],cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(masks[k],cs,-1,255,-1)
dist={k:cv2.distanceTransform(v,cv2.DIST_L2,5).astype(np.float32) for k,v in masks.items()}
def samp(img,u,v):
    return cv2.remap(img,u.astype(np.float32),v.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
def rot(a):
    a=np.radians(a); return np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
MZ=np.diag([1,1,-1]);MX=np.diag([-1,1,1])
RADIAL=[np.eye(3),MZ,rot(55),rot(-55),rot(55)@MZ,rot(-55)@MZ,rot(110),rot(-110),rot(180),rot(25),rot(-25),rot(150),rot(-150)]
QUAD=[np.eye(3),MZ,MX,MX@MZ]
def grid(f,nu,nv):
    U,V=np.meshgrid(np.linspace(0,1,nu),np.linspace(0,1,nv))
    return f(U,V),U,V
def normals(f,U,V,flip):
    e=1e-4
    a=f(np.clip(U+e,0,1),V)-f(np.clip(U-e,0,1),V)
    V2=np.clip(V,2e-3,1-2e-3)
    a=f(U+e,V2)-f(U-e,V2)
    b=f(U,V2+e)-f(U,V2-e)
    n=np.cross(a,b)*flip
    return n/(np.linalg.norm(n,axis=-1,keepdims=True)+1e-12)
def bake(f,flip,size,key,origin,s,trs,axis=(0,0,0),tint=1.0,thr=0.10):
    tw,th=size; c=np.sqrt(1-s*s); view=np.array([0,s,c])
    U,V=np.meshgrid((np.arange(tw)+.5)/tw,(np.arange(th)+.5)/th)
    Pm=f(U,V); N=normals(f,U,V,flip)
    out=np.zeros((th,tw,3),np.float32); rem=np.ones((th,tw),np.float32)
    ax=np.array(axis,float)
    for T in trs:
        q=(Pm-ax)@T.T+ax; n=N@T.T
        u=origin[0]+q[...,0]; v=origin[1]-(q[...,1]*c-q[...,2]*s)
        w=np.clip((n@view-thr)/.22,0,1)*np.clip((samp(dist[key],u,v)-.8)/3,0,1)
        take=np.minimum(rem,w.astype(np.float32))
        out+=samp(src,u,v)*take[...,None]; rem-=take
    have=1-rem
    out=out/np.maximum(have,1e-3)[...,None]
    out=np.clip(out*tint,0,255).astype(np.uint8)
    hole=((have<.06)*255).astype(np.uint8)
    if hole.all():
        out[:]=np.median(src[masks[key]>0],axis=0)
    elif hole.any():
        out=cv2.inpaint(out,hole,6,cv2.INPAINT_TELEA)
    return out
def part(f,flip,nu,nv,tex):
    Pm,U,V=grid(f,nu,nv)
    N=normals(f,U,V,flip)
    idx=np.arange(nu*nv).reshape(nv,nu)
    a,b,c,d=idx[:-1,:-1],idx[:-1,1:],idx[1:,1:],idx[1:,:-1]
    tri=np.concatenate([np.stack([a,b,c],-1).reshape(-1,3),np.stack([a,c,d],-1).reshape(-1,3)])
    if flip<0: tri=tri[:,::-1]
    return dict(p=Pm.reshape(-1,3).astype(np.float32),n=N.reshape(-1,3).astype(np.float32),uv=np.stack([U,V],-1).reshape(-1,2).astype(np.float32),i=tri.astype(np.uint32),t=tex)
def surf(f,flip,nu,nv,size,key,origin,s,trs=RADIAL,**kw):
    return part(f,flip,nu,nv,bake(f,flip,size,key,origin,s,trs,**kw))
def xyz(x,y,z): return np.stack([x,y,z],-1)
def rev(rf,yf,wob=None):
    def f(U,V):
        a=U*2*np.pi; r=rf(V,a); y=yf(V,a)
        return xyz(r*np.sin(a),y,r*np.cos(a))
    return f
def noise(x,y,z,k,seed):
    r=np.random.default_rng(seed); o=0
    for _ in range(7):
        d=r.normal(size=3); d/=np.linalg.norm(d); o=o+np.sin((x*d[0]+y*d[1]+z*d[2])*k*r.uniform(.7,1.4)+r.uniform(0,7))
    return o/3
def prof(ts,rs): return P1(ts,rs)
layers={}

o=(515,299);s=-.08
hp=prof([0,.07,.29,.5,.69,.86,.95,1],[250,257,245,229,204,148,86,0])
def dome(U,V):
    a=U*2*np.pi; t=1-V
    t2=1-V**1.6
    r=np.clip(hp(t2),0,None)
    return xyz(r*np.sin(a),217*t2,r*np.cos(a))
top=surf(dome,-1,121,61,(1536,512),'topbun',o,s,thr=.0)
U,V=np.meshgrid((np.arange(1536)+.5)/1536,(np.arange(512)+.5)/512)
Q=dome(U,V)
cap=samp(src,515+Q[...,0]*.72,188+Q[...,2]*.52).astype(np.float32)
wt=np.clip((1-V**1.6-.7)/.2,0,1)[...,None]
top['t']=(top['t']*(1-wt)+cap*wt).astype(np.uint8)

ob=(513,1289);sb=.22
def bface(rad,y,amp,seed):
    def f(U,V):
        a=U*2*np.pi; r=rad*V; x=r*np.sin(a); z=r*np.cos(a)
        return xyz(x,y+amp*noise(x,0*x,z,.11,seed)*(1-V**6),z)
    return f
crumb=bake(bface(242,0,2,1),1,(768,128),'botbun',ob,sb,RADIAL,thr=.05)
def disk_tex(rad,key,o,s,y=0,trs=RADIAL,size=768,tint=1.0):
    g=(np.arange(size)+.5)/size*2-1
    X,Z=np.meshgrid(g*rad,g*rad)
    def f(U,V): return xyz((U*2-1)*rad,y+0*U,(V*2-1)*rad)
    return bake(f,-1,(size,size),key,o,s,trs,tint=tint,thr=.05)
def disk(rad,yf,nr,na,tex,flip=1,planar=None):
    f=lambda U,V: xyz(rad*V*np.sin(U*2*np.pi),yf(rad*V*np.sin(U*2*np.pi),rad*V*np.cos(U*2*np.pi),V),rad*V*np.cos(U*2*np.pi))
    d=part(f,flip,na,nr,tex)
    pr=planar or rad
    d['uv']=np.stack([d['p'][:,0]/pr*.5+.5,d['p'][:,2]/pr*.5+.5],-1).astype(np.float32)
    return d
topface=disk_tex(244,'botbun',ob,sb,tint=1.0)
under=cv2.GaussianBlur((topface*np.array([.86,.92,1.0])).astype(np.uint8),(3,3),0)
ub=disk(251,lambda x,z,V: 4*(1-V**2)+2.5*noise(x,0*x,z,.13,3)*(1-V**4),50,121,under,1)
layers['1_top_bun']=([top,ub],o,s)

mp=[(282,381),(318,368),(350,378),(381,391),(410,381),(441,368),(475,378),(510,392),(540,383),(568,371),(596,381),(625,394),(655,384),(683,372),(712,377),(740,387)]
mu=np.array([p[0] for p in mp]);mv=np.array([p[1] for p in mp]);om=(515,381);sm=.36
zf=P1(mu,-(381-mv)/sm*1.0)
def must(U,V):
    t=U
    u=282+458*t; x=u-515; z=zf(u)
    dz=(zf(np.clip(u+1,282,740))-zf(np.clip(u-1,282,740)))/2
    tl=np.sqrt(1+dz*dz); nx,nz=-dz/tl,1/tl
    cap=np.minimum(1,np.minimum(t,1-t)*458/20)
    rr=(17.5+1.2*np.sin(t*23)+3*np.exp(-((t-.01)/.05)**2))*np.sqrt(np.clip(1-(1-cap)**2,0,1))
    ext=np.where(t<.5,-1,1)*(1-cap)*0
    a=V*2*np.pi
    return xyz(x+ext+rr*np.cos(a)*nx,rr*np.sin(a),z+rr*np.cos(a)*nz)
TUBE=[np.eye(3),MZ,np.diag([1,-1,1]),np.diag([1,-1,-1])]
def mustbake():
    size=(1024,256); c=np.sqrt(1-sm*sm)
    U,V=np.meshgrid((np.arange(size[0])+.5)/size[0],(np.arange(size[1])+.5)/size[1])
    Pm=must(U,V); u0=282+458*U
    cz=zf(u0); center=xyz(u0-515,0*U,cz); d=Pm-center
    out=np.zeros(U.shape+(3,),np.float32); rem=np.ones(U.shape,np.float32)
    N=d/(np.linalg.norm(d,axis=-1,keepdims=True)+1e-9)
    for T in TUBE:
        q=center+d@T.T; n=N@T.T
        u=om[0]+q[...,0]; v=om[1]-(q[...,1]*c-q[...,2]*sm)
        w=np.clip((n@np.array([0,sm,c])-.05)/.25,0,1)*np.clip((samp(dist['mustard'],u,v)-1)/3,0,1)
        take=np.minimum(rem,w.astype(np.float32)); out+=samp(src,u,v)*take[...,None]; rem-=take
    have=1-rem; out=np.clip(out/np.maximum(have,1e-3)[...,None],0,255).astype(np.uint8)
    return cv2.inpaint(out,((have<.05)*255).astype(np.uint8),7,cv2.INPAINT_TELEA)
layers['2_mustard']=([part(must,1,241,33,mustbake())],om,sm)

sp=.38
pk=[]
for k,(cx,cy,R) in enumerate([(342,464,83),(522,470,82),(695,462,86)]):
    key='pickle%d'%k; o=(cx,cy)
    cr=lambda a:1+.028*np.sin(19*a)
    topy=lambda x,z:2.2*np.sin((x+.35*z)/6.5)
    def side(U,V,R=R):
        a=U*2*np.pi; r=R*cr(a)*(1+.012*np.sin(V*np.pi)); x=r*np.sin(a); z=r*np.cos(a)
        return xyz(x,topy(x,z)*(1-V)-27*V,z)
    def face(U,V,R=R):
        a=U*2*np.pi; r=R*cr(a)*V; x=r*np.sin(a); z=r*np.cos(a)
        return xyz(x,topy(x,z),z)
    tt=disk_tex(R*1.03,key,o,sp,size=384)
    f=part(face,-1,153,24,tt); f['uv']=(f['p'][:,[0,2]]/(R*1.03)*.5+.5).astype(np.float32)
    w=surf(side,-1,229,8,(768,96),key,o,sp)
    bt=disk(R,lambda x,z,V:-27+0*x,6,153,(tt*.8).astype(np.uint8),1,planar=R*1.03)
    bt['p'][:,[0,2]]*=cr(np.arctan2(bt['p'][:,0],bt['p'][:,2]))[:,None].astype(np.float32)
    pk.append(([f,w,bt],o,sp))
layers['3_pickles']=pk
on=[]
for k,(cx,cy,R) in enumerate([(387,578,115),(631,575,126)]):
    key='onion%d'%k; o=(cx,cy)
    def ring(U,V,R=R):
        a=U*2*np.pi; t=V*2*np.pi; hw,hh=12.5,11
        ct,st=np.cos(t),np.sin(t)
        r=R-hw+hw*np.sign(ct)*np.abs(ct)**.6
        return xyz(r*np.sin(a),-hh+hh*np.sign(st)*np.abs(st)**.6,r*np.cos(a))
    on.append(([surf(ring,1,145,41,(1024,192),key,o,.3,thr=.02)],o,.3))
layers['4_onion_rings']=on

o=(515,689);s=.25;R=205
tt=disk_tex(R,'tomato',o,s)
tf=disk(R-3,lambda x,z,V:1.5*noise(x,0*x,z,.07,5)*(1-V**8),30,145,tt,-1,planar=R)
tp=prof([0,.08,.25,.75,.92,1],[R-3,R,R+1,R,R-3,R-9])
def tside(U,V):
    a=U*2*np.pi; r=tp(V); return xyz(r*np.sin(a),-40*V,r*np.cos(a))
tw=surf(tside,-1,145,14,(1536,128),'tomato',o,s)
tb=disk(R-9,lambda x,z,V:-40+0*x,8,145,(tt*.85).astype(np.uint8),1,planar=R)
layers['5_tomato']=([tf,tw,tb],o,s)

o=(520,822);s=.35;c=np.sqrt(1-s*s)
def ly(x,z,q,a):
    edge=12*np.sin(17*a+1.6*np.sin(3*a))+6*np.sin(31*a+1)
    return -14*(1-q**2)+edge*q**3.2+7*np.sin(x/31+z/47)*q+3.5*noise(x,0*x,z,.07,9)
aa=np.linspace(0,2*np.pi,721)
def radius(a):
    best=0
    for r in np.arange(150,320,1.5):
        x=r*np.sin(a); z=r*np.cos(a)
        u=int(o[0]+x); v=int(o[1]-(ly(x,z,1,a)*c-z*s))
        if 0<=u<W and 0<=v<H and lett[v,u]: best=r
    return best
rr=np.array([radius(a) for a in aa])
base=283/np.sqrt(np.sin(aa)**2+(np.cos(aa)/.92)**2)
front=np.cos(aa)>-.15
rr=np.where(front&(rr>210),rr,base*(1+.035*np.sin(13*aa)+.018*np.sin(29*aa)))
rr=np.convolve(np.r_[rr[-6:-1],rr,rr[1:6]],np.ones(7)/7,'same')[5:-5]
def leaf(off):
    def f(U,V):
        a=U*2*np.pi; R=np.interp(a,aa,rr); r=R*V; x=r*np.sin(a); z=r*np.cos(a)
        return xyz(x,ly(x,z,V,a)+off,z)
    return f
def smooth(U,V):
    a=U*2*np.pi; R=np.interp(a,aa,rr); r=R*V; x=r*np.sin(a); z=r*np.cos(a)
    return xyz(x,-14*(1-V**2),z)
lt=part(leaf(0),-1,241,44,bake(smooth,-1,(1536,512),'lettuce',o,s,[np.eye(3),MZ,rot(35),rot(-35),rot(35)@MZ,rot(-35)@MZ,MX,MX@MZ],thr=.0))
lb=part(leaf(-2),1,241,44,np.clip(lt['t']*np.array([1.02,1.06,1.04]),0,255).astype(np.uint8))
layers['6_lettuce']=([lt,lb],o,s)

o=(513,920);s=.34;D=262
def cxz(U,V):
    a=U*2-1; b=V*2-1
    p=8
    q=np.maximum(np.abs(a),np.abs(b))
    n=(np.abs(a)**p+np.abs(b)**p)**(1/p)
    k=q/np.maximum(n,1e-9)*1.02
    a=a*k;b=b*k
    return (a-b)/2*D,(a+b)/2*D
def drop(x,z):
    r=np.sqrt(x*x+z*z)/D
    return -48*np.clip((r-.6)/.4,0,1)**2+2*noise(x,0*x,z,.025,11)
def ctop(off):
    def f(U,V):
        x,z=cxz(U,V); return xyz(x,drop(x,z)+off,z)
    return f
ct=surf(ctop(0),-1,97,97,(768,768),'cheese',o,s,QUAD,thr=.0)
def cedge(U,V):
    k=(U*4)%4; i=np.floor(k); t=k-i
    a=np.select([i==0,i==1,i==2,i==3],[t,1+0*t,1-t,0*t],0*t)
    b=np.select([i==0,i==1,i==2,i==3],[0*t,t,1+0*t,1-t],0*t)
    a=np.where(U>=1,0,a); b=np.where(U>=1,0,b)
    x,z=cxz(a,b); g=1+.006*np.sin(V*np.pi)
    return xyz(x*g,drop(x,z)-13*V,z*g)
ce=surf(cedge,1,385,4,(1536,48),'cheese',o,s,QUAD,thr=.0)
cb=part(ctop(-13),1,97,97,(ct['t']*.85).astype(np.uint8))
layers['7_cheese']=([ct,ce,cb],o,s)

o=(514,1035);s=.25;R=247
pp=prof([0,.1,.3,.55,.8,1],[232,245,251,250,238,212])
def bump(p,amp):
    return amp*(noise(p[...,0],p[...,1],p[...,2],.19,21)+.6*noise(p[...,0],p[...,1],p[...,2],.42,22))
def pside(U,V):
    a=U*2*np.pi; r=pp(V)*(1+.012*np.sin(5*a+1)); x=r*np.sin(a); z=r*np.cos(a); y=-78*V
    b=bump(xyz(x,y,z),4.2)
    return xyz(x+b*np.sin(a),y,z+b*np.cos(a))
def pface(y0,sign):
    def f(U,V):
        a=U*2*np.pi; r0=(pp(0) if sign>0 else pp(1))*(1+.012*np.sin(5*a+1)); r=r0*V; x=r*np.sin(a); z=r*np.cos(a)
        b=bump(xyz(x,0*x+y0,z),4.2)
        e=np.clip((V-.93)/.07,0,1)
        return xyz(x+b*np.sin(a)*e,y0+sign*bump(xyz(x,0*x,z),2.6)*(1-e),z+b*np.cos(a)*e)
    return f
ps=surf(pside,-1,241,30,(1536,192),'patty',o,s,thr=.0)
pt=disk_tex(250,'patty',o,s,size=768)
ptop=part(pface(0,1),-1,241,60,pt); ptop['uv']=(ptop['p'][:,[0,2]]/250*.5+.5).astype(np.float32)
pbot=part(pface(-78,-1),1,181,30,(pt*.75).astype(np.uint8)); pbot['uv']=(pbot['p'][:,[0,2]]/250*.5+.5).astype(np.float32)
layers['8_patty']=([ps,ptop,pbot],o,s)

o=(515,1210);s=.25
def kh(x,z):
    r=np.sqrt(x*x+z*z); a=np.arctan2(x,z)
    R=217*(1+.018*np.sin(5*a+2)+.012*np.sin(9*a))
    q=r/R
    def tube(c,w,h): return h*np.sqrt(np.clip(1-((r-c)/w)**2,0,1))
    wrap=(a/(2*np.pi))%1
    y=np.maximum.reduce([tube(R-27,27,30),tube(128+14*wrap,25,23),tube(66+12*wrap,23,19),tube(0,30,30),8*np.clip((1-q)*14,0,1)])
    return y-6,R
def kf(U,V):
    a=U*2*np.pi
    R=217*(1+.018*np.sin(5*a+2)+.012*np.sin(9*a))
    t=np.clip(V/.92,0,1); e=np.clip((V-.92)/.08,0,1)
    r=(R-7)*t+7*np.sin(e*np.pi/2)
    x=r*np.sin(a); z=r*np.cos(a); y,_=kh((R-7)*t*np.sin(a),(R-7)*t*np.cos(a))
    return xyz(x,y*(1-e)+(y*(np.cos(e*np.pi/2))-12*(1-np.cos(e*np.pi/2)))*e,z)
k1=surf(kf,-1,181,101,(1536,512),'ketchup',o,s,thr=-.05)
k2=disk(216,lambda x,z,V:-12+0*x,6,241,(np.ones((8,8,3))*np.median(src[masks['ketchup']>0],axis=0)*.7).astype(np.uint8),1)
layers['9_ketchup']=([k1,k2],o,s)

o=ob;s=sb
bp=prof([0,.04,.1,.3,.6,.8,.93,1],[242,249,252,252,241,221,200,170])
def bside(U,V):
    a=U*2*np.pi; r=bp(V); return xyz(r*np.sin(a),-117*V,r*np.cos(a))
bs=surf(bside,-1,145,40,(1536,256),'botbun',o,s,thr=.0)
bt=disk(242,lambda x,z,V:2*noise(x,0*x,z,.12,31)*(1-V**6),50,145,topface,-1,planar=244)
bb=disk(170,lambda x,z,V:-117+0*x,8,145,(bs['t'][-40:].mean((0,1))*np.ones((8,8,3))*.9).astype(np.uint8),1)
layers['10_bottom_bun']=([bt,bs,bb],o,s)

SC=0.004
def glb(path,nodes):
    bin=bytearray(); J=dict(asset={'version':'2.0','generator':'burger'},scene=0,scenes=[{'nodes':[]}],nodes=[],meshes=[],materials=[],textures=[],images=[],samplers=[{'magFilter':9729,'minFilter':9987,'wrapS':33071,'wrapT':33071}],accessors=[],bufferViews=[],extensionsUsed=['KHR_materials_unlit'])
    def view(b,target=None):
        while len(bin)%4: bin.append(0)
        v={'buffer':0,'byteOffset':len(bin),'byteLength':len(b)}
        if target: v['target']=target
        bin.extend(b); J['bufferViews'].append(v); return len(J['bufferViews'])-1
    def acc(a,typ,ct,target,mm=False):
        d={'bufferView':view(a.tobytes(),target),'componentType':ct,'count':len(a) if typ!='SCALAR' else a.size,'type':typ}
        if mm: d['min']=a.min(0).tolist(); d['max']=a.max(0).tolist()
        J['accessors'].append(d); return len(J['accessors'])-1
    for name,parts,t,q in nodes:
        prims=[]
        for p in parts:
            jp=cv2.imencode('.jpg',p['t'],[cv2.IMWRITE_JPEG_QUALITY,87])[1].tobytes()
            J['images'].append({'bufferView':view(jp),'mimeType':'image/jpeg'})
            J['textures'].append({'source':len(J['images'])-1,'sampler':0})
            J['materials'].append({'name':name,'doubleSided':True,'pbrMetallicRoughness':{'baseColorTexture':{'index':len(J['textures'])-1},'metallicFactor':0,'roughnessFactor':.6},'extensions':{'KHR_materials_unlit':{}}})
            prims.append({'attributes':{'POSITION':acc((p['p']*SC).astype(np.float32),'VEC3',5126,34962,True),'NORMAL':acc(p['n'],'VEC3',5126,34962),'TEXCOORD_0':acc(p['uv'],'VEC2',5126,34962)},'indices':acc(p['i'].ravel(),'SCALAR',5125,34963),'material':len(J['materials'])-1})
        J['meshes'].append({'name':name,'primitives':prims})
        J['nodes'].append({'name':name,'mesh':len(J['meshes'])-1,'translation':[float(x) for x in t],'rotation':q})
        J['scenes'][0]['nodes'].append(len(J['nodes'])-1)
    while len(bin)%4: bin.append(0)
    J['buffers']=[{'byteLength':len(bin)}]
    js=json.dumps(J,separators=(',',':')).encode(); js+=b' '*(-len(js)%4)
    with open(path,'wb') as f:
        f.write(struct.pack('<III',0x46546C67,2,28+len(js)+len(bin))+struct.pack('<II',len(js),0x4E4F534A)+js+struct.pack('<II',len(bin),0x4E4942)+bin)
os.makedirs('out/models',exist_ok=True)
CAM=np.degrees(np.arcsin(.25))
full=[];scene=[]
for name,v in layers.items():
    items=v if isinstance(v,list) else [v]
    mid=np.mean([i[1] for i in items],axis=0)
    solo=[]
    for k,(parts,o,s) in enumerate(items):
        nm=name if len(items)==1 else '%s_%d'%(name,k+1)
        ys=np.concatenate([p['p'][:,1] for p in parts])
        solo.append((nm,parts,[(o[0]-mid[0])*SC,0,0],[0,0,0,1]))
        d=np.radians(np.degrees(np.arcsin(s))-CAM)
        T=np.array([(o[0]-515)*SC,(1445-o[1])/np.cos(np.radians(CAM))*SC,0])
        q=[float(np.sin(d/2)),0,0,float(np.cos(d/2))]
        full.append((nm,parts,T,q)); scene.append((parts,T,d))
    glb('out/models/%s.glb'%name[0:],solo)
glb('out/models/burger_exploded.glb',full)

def render(angle_y,elev,w,h,px,ss=2):
    W2,H2=w*ss,h*ss
    bgm=cv2.resize(np.clip(bgclean,0,255).astype(np.uint8),(W2,H2))
    img=bgm.copy(); zb=np.full((H2,W2),-1e18)
    e=np.radians(elev); Ry=rot(angle_y)
    Rx=np.array([[1,0,0],[0,np.cos(e),-np.sin(e)],[0,np.sin(e),np.cos(e)]])
    for parts,T,d in scene:
        Rn=np.array([[1,0,0],[0,np.cos(d),-np.sin(d)],[0,np.sin(d),np.cos(d)]])
        for p in parts:
            q=((p['p']*SC)@Rn.T+T)/SC
            q=q@Ry.T@Rx.T
            sx=(px[0]+q[:,0])*ss; sy=(px[1]-q[:,1])*ss; sz=q[:,2]
            tex=p['t'].astype(np.float32); th,tw=tex.shape[:2]
            tri=p['i']
            X=sx[tri];Y=sy[tri];Z=sz[tri];UV=p['uv'][tri]
            for X_,Y_,Z_,uv in zip(X,Y,Z,UV):
                x0=max(int(X_.min()),0);x1=min(int(X_.max())+1,W2-1);y0=max(int(Y_.min()),0);y1=min(int(Y_.max())+1,H2-1)
                if x1<x0 or y1<y0: continue
                den=(Y_[1]-Y_[2])*(X_[0]-X_[2])+(X_[2]-X_[1])*(Y_[0]-Y_[2])
                if abs(den)<1e-9: continue
                gx,gy=np.meshgrid(np.arange(x0,x1+1),np.arange(y0,y1+1))
                l0=((Y_[1]-Y_[2])*(gx-X_[2])+(X_[2]-X_[1])*(gy-Y_[2]))/den
                l1=((Y_[2]-Y_[0])*(gx-X_[2])+(X_[0]-X_[2])*(gy-Y_[2]))/den
                l2=1-l0-l1
                m=(l0>=-1e-4)&(l1>=-1e-4)&(l2>=-1e-4)
                if not m.any(): continue
                z=l0*Z_[0]+l1*Z_[1]+l2*Z_[2]
                m&=z>zb[y0:y1+1,x0:x1+1]
                if not m.any(): continue
                u=l0[m]*uv[0,0]+l1[m]*uv[1,0]+l2[m]*uv[2,0]
                v=l0[m]*uv[0,1]+l1[m]*uv[1,1]+l2[m]*uv[2,1]
                iu=np.clip((u*tw).astype(int),0,tw-1); iv=np.clip((v*th).astype(int),0,th-1)
                zb[gy[m],gx[m]]=z[m]; img[gy[m],gx[m]]=tex[iv,iu]
    return cv2.resize(img,(w,h),interpolation=cv2.INTER_AREA)
bgclean=bgmodel()
c=np.cos(np.radians(CAM))
front=render(0,CAM,1024,1536,(515,1445))
cv2.imwrite('out/render_front.png',front)
side=render(38,22,1024,1536,(515,1430),1)
cv2.imwrite('out/render_angle.png',side)
cv2.imwrite('zoom.jpg',np.hstack([src[760:1460,200:830],front[760:1460,200:830],side[760:1460,200:830]]))
cv2.imwrite('cmp.jpg',np.hstack([src,front,side]))

back=render(180,CAM,1024,1536,(515,1445),1)
turn=render(95,30,1024,1536,(515,1420),1)
cv2.imwrite('back.jpg',np.hstack([back,turn]))
