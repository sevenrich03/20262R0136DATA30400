"""Tune on 4,200 OOF rows. Perform all product-competition operations inside one partition."""
from layout import *
from scipy.optimize import minimize
from scipy.special import logsumexp
cat,tr,te,y=load()
fit,dev,val=split()
def data(part,slice_,nc=64):
    p=Path(part)
    def get(key):return np.load(p/(key+'.npy'),mmap_mode='r')[slice_,:nc].copy()
    c=get('short')
    rk=get('rank_scores')
    d=get('d_scores')
    e=get('joint64')
    assert len(c)==len(e) and c.shape==e.shape and np.isfinite(e).all()
    def std(x):return (x-x.mean(1,keepdims=True))/np.maximum(x.std(1,keepdims=True),.001)
    return c,np.stack([rk[:,:,0],rk[:,:,1],30*d,e,std(rk[:,:,0]),std(rk[:,:,1]),std(d),std(e)],-1)
def calibrate(x,c,t):
    lab=(c==t[:,None])
    hit=lab.any(1)
    p=x[hit].astype('d')
    p-=p.mean(axis=1,keepdims=True)
    y1=lab[hit].astype('d')
    def func(w):
        sc=p@w; logp=sc-logsumexp(sc,axis=1,keepdims=True)
        return -logp[y1>0].mean()+.005*w.dot(w),np.einsum('nk,nkd->d',np.exp(logp)-y1,p)/len(p)+.01*w
    return minimize(func,np.ones(x.shape[-1])*.2,method='L-BFGS-B',jac=True,bounds=[(0,3)]*x.shape[-1]).x
def compete(c,s,method='bp',power=.85,temp=1.0,steps=5):
    assert len(c)==len(s)
    if method=='none':return s
    w=np.exp(np.clip((s-s.max(1,keepdims=True))/temp,-50,0))
    col=lambda v:np.bincount(c.ravel(),weights=v.ravel(),minlength=50000)[c]
    adj=np.ones_like(w)
    if method=='bp':
        for _ in range(steps):
            p=w*adj
            ratio=w/(.004+np.maximum(0,p.sum(1,keepdims=True)-p))
            adj=1/(1+np.maximum(0,col(ratio)-ratio))
    if method=='cap':
        for _ in range(steps):
            p=w*adj;p/=(p.sum(1,keepdims=True)+1e-12)
            adj=adj/np.maximum(1,col(p))
    if method=='ds':
        p=w/w.sum(1,keepdims=True)
        adj=1/(.025+col(p))
    return s+power*temp*np.log(np.maximum(adj,1e-12))
def sort(c,s):return np.take_along_axis(c,np.argsort(-s,axis=1,kind='stable'),axis=1)
def hit(c,s,t):
    return int((sort(c,s)[:,:10]==t[:,None]).any(1).sum())
def stats(c,s,t):
    return recall(sort(c,s),t,ks=[1,5,10,40,64])
def tune():
    c,x=data('split',slice(0,4200)); t=y[dev]
    # Score each development row with weights estimated on the other folds.
    score=np.zeros(c.shape)
    for rows in np.array_split(np.random.default_rng(222).permutation(len(t)),3):
        j=np.setdiff1d(np.arange(len(t)),rows)
        score[rows]=x[rows]@calibrate(x[j],c[j],t[j])
    coef=calibrate(x,c,t)
    log('dev weights',coef.round(4).tolist())
    log('dev LTR',recall(c,t))
    log('dev CE',stats(c,x[:,:,3],t))
    log('dev fused',stats(c,score,t))
    # Predeclare families and prefer a conservative fit for near ties.
    results=[]
    for m,p in [('none',0),('bp',.7),('bp',1.),('cap',.8),('ds',.30),('ds',.55)]:
        st=compete(c,score,m,p)
        n=hit(c,st,t)
        results.append((m,p,n))
    log('dev competition, hits',results)
    top=max(t[2] for t in results)
    pick=next(a for a in results if a[2]>=top-3)
    conf={'weights':coef.tolist(),'method':pick[0],'power':pick[1],'k':64,'num_dev':len(t),'oof_hits':results}
    Path('settings.json').write_text(json.dumps(conf,indent=2))
    log('FROZEN',pick)
def report(which):
    conf=json.loads(Path('settings.json').read_text())
    steps=slice(4200,6000) if which=='split' else slice(None)
    c,x=data(which,steps);t=y[val]
    assert c.shape==(1800,64) and len(t)==len(c)
    z=x@np.array(conf['weights'])
    sc=compete(c,z,conf['method'],conf['power'])
    out={}
    for s,v in [('LTR',c),('CE',sort(c,x[:,:,3])),('raw',sort(c,z)),('calibrated',sort(c,sc))]:
        h=(v[:,:10]==t[:,None]).any(1)
        out[s]=[int(h.sum()),len(h),float(h.mean())]
        if which=='split':out[s].extend([float(h[1::2].mean()),float(h[::2].mean())])
        log(which,s,recall(v,t,ks=[1,10,40,64]),'hits',h.sum())
    (Path(which)/'heldout.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    if sys.argv[1]=='tune':tune()
    else:report(sys.argv[1])
