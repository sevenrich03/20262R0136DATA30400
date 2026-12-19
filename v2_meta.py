"""Fit evidence weights on development rows only. Holdout and test competition matrices remain separate."""
from blend import *
from scipy.special import softmax
V=Path('v2')
cfg0=json.loads(Path('extension.json').read_text())
def norm(x):
    return (x-x.mean(1,keepdims=True))/x.std(1,keepdims=True).clip(.001)
def base_data(part,sl):
    c,x=expanded(part,sl)
    if part=='full':
        r=np.load('full/all_rank64.npy')[sl]
        x[:,:,:2]=r;x[:,:,4:6]=norm(r)
    return c,x
def extra(part,sl):
    c,x=base_data(part,sl)
    r=np.load(V/(part+'_rank.npy'))[sl]
    h=np.load(V/(part+'_hard.npy'))[sl,:,:1]
    a=np.load(V/(part+'_pair.npy'))[sl]
    assert r.shape[:2]==c.shape and c.shape==a.shape[:2]==h.shape[:2]
    # Non-reference candidates have neutral pair evidence. Center excess similarity on the 10th nearest match.
    pair=np.stack([a[:,:,0].clip(-3,7),a[:,:,2].clip(-3,7),a[:,:,3].clip(-1,2),a[:,:,4],-a[:,:,4]],axis=-1)
    x=np.concatenate([x,r,norm(r),h*36,norm(h),pair],-1)
    assert np.isfinite(x).all()
    return c,x
def xfit(c,x,t,n):
    raw=np.empty(c.shape)
    for r in np.array_split(np.random.default_rng(222).permutation(len(c)),3):
        j=np.setdiff1d(np.arange(len(c)),r)
        raw[r]=x[r,:,:n]@calibrate(x[j,:,:n],c[j],t[j])
    return raw
def reweight(c,s,mode,power,temp):
    assert len(c)==len(s)
    if mode=='combined':
        score=compete(c,s,'ds',power,temp)
        return compete(c,score,'bp',.55,1.,6)
    if mode=='posterior':
        w=np.exp(np.clip((s-s.max(1,keepdims=True))/temp,-50,0))
        def col(x):return np.bincount(c.ravel(),weights=x.ravel(),minlength=50000)[c]
        eps=.012
        adj=np.ones_like(w)
        for i in range(8):
            p=w*adj
            msg=w/(eps+np.maximum(0,p.sum(1,keepdims=True)-p))
            adj=1/(1+np.maximum(0,col(msg)-msg))
        return s+power*temp*np.log(adj)
    return compete(c,s,mode,power,temp)
def evaluate(c,s,t):
    ordered=sort(c,s)
    pos=np.where((ordered==t[:,None]).any(1),(ordered==t[:,None]).argmax(1)+1,65)
    weight=softmax(s,axis=1)
    ok=pos<65
    ll=(np.log(np.maximum((weight*(c==t[:,None])).sum(1),1.e-20)))[ok]
    return [int((pos<=i).sum()) for i in (1,5,10,20)]+[round(float(-ll.mean()),6)]
def utility(m):
    # Recall@10 dominates. Smooth close ties using the 5- and 20-position neighborhoods.
    return m[2]+.09*(m[1]+m[3])-.08*len(dev)*m[4]
def tune():
    c,x=extra('split',slice(0,4200))
    assert len(c)==len(dev)==4200
    actual=y[dev]
    variants={};raw={}
    for n in (14,18,20,25):
        s=xfit(c,x,actual,n)
        t=reweight(c,s,'ds',.55,1.)
        variants[n]=evaluate(c,t,actual)
        raw[n]=s
        log('OOF channels',n,variants[n])
    n=max(variants,key=lambda j:utility(variants[j]))
    if utility(variants[25])>=utility(variants[n])-2:n=25
    score=raw[n]
    options=[]
    for mode,power,temp in [('ds',.55,1.),('none',0.,1.),('ds',.35,1.),('ds',.75,1.),('ds',.65,.70),
            ('posterior',1.,1.),('posterior',1.,.75),('combined',.25,1.),('combined',.42,1.),('combined',.55,1.)]:
        st=reweight(c,score,mode,power,temp)
        m=evaluate(c,st,actual)
        options.append([mode,power,temp,m])
        log('OOF calibration',mode,power,temp,m)
    best=max(utility(a[-1]) for a in options)
    pick=next(a for a in options if utility(a[-1])>=best-3)
    weights=calibrate(x[:,:,:n],c,actual)
    out=dict(channels=n,weights=weights.tolist(),dev=variants,grid=options,pick=pick)
    (V/'settings2.json').write_text(json.dumps(out,indent=2))
    log('weights',np.round(weights,3).tolist())
    log('LOCKED',n,pick)
def audit():
    cfg=json.loads((V/'settings2.json').read_text())
    out={}
    for p,sl in [('split',slice(4200,6000)),('blind',slice(None))]:
        c,x=extra(p,sl);actual=y[val]
        assert len(c)==len(actual)==1800
        init=post(c,x[:,:,:14]@np.array(cfg0['weights']),cfg0)
        raw=x[:,:,:cfg['channels']]@np.array(cfg['weights'])
        s=reweight(c,raw,*cfg['pick'][:3])
        h0=(sort(c,init)[:,:10]==actual[:,None]).any(1)
        h=(sort(c,s)[:,:10]==actual[:,None]).any(1)
        expected=json.loads(Path('extension_validation.json').read_text())[p]
        assert int(h0.sum())==expected
        v={'base':evaluate(c,init,actual),'next':evaluate(c,s,actual),'gain':int((h&~h0).sum()),'loss':int((h0&~h).sum())}
        if p=='split':v.update(reference=int(h[1::2].sum()),no_reference=int(h[::2].sum()))
        log('heldout',p,v)
        out[p]=v
    (V/'audit2.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    if sys.argv[1]=='tune':tune()
    elif sys.argv[1]=='audit':audit()
